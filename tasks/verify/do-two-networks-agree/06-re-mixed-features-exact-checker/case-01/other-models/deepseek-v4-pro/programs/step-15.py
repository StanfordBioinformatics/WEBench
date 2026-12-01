# WHY: Implement greedy certificate builder and test on layer 1 and 2.
import numpy as np
from fractions import Fraction
import sys

# Load all weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

# Affine expression class
class AffExpr:
    __slots__ = ('const', 'coeffs')
    def __init__(self, const=Fraction(0), coeffs=None):
        self.const = Fraction(const) if not isinstance(const, Fraction) else const
        self.coeffs = {}
        if coeffs:
            for v, c in coeffs.items():
                fc = Fraction(c) if not isinstance(c, Fraction) else c
                if fc != 0:
                    self.coeffs[v] = fc
    def copy(self):
        return AffExpr(self.const, dict(self.coeffs))
    def __add__(self, other):
        if isinstance(other, (int, Fraction)):
            return AffExpr(self.const + other, dict(self.coeffs))
        elif isinstance(other, AffExpr):
            new = dict(self.coeffs)
            for v, c in other.coeffs.items():
                if v in new:
                    new[v] += c
                    if new[v] == 0:
                        del new[v]
                else:
                    new[v] = c
            return AffExpr(self.const + other.const, new)
        else:
            return NotImplemented
    def __radd__(self, other):
        return self + other
    def __sub__(self, other):
        return self + (-other)
    def __neg__(self):
        return self * Fraction(-1)
    def __mul__(self, scalar):
        if isinstance(scalar, (int, Fraction)):
            if scalar == 0:
                return AffExpr()
            new = {}
            for v, c in self.coeffs.items():
                new[v] = c * scalar
            return AffExpr(self.const * scalar, new)
        else:
            return NotImplemented
    def __rmul__(self, scalar):
        return self * scalar
    def __truediv__(self, scalar):
        if isinstance(scalar, (int, Fraction)):
            return self * (Fraction(1) / scalar)
        else:
            return NotImplemented
    def is_zero(self):
        return self.const == 0 and len(self.coeffs) == 0
    def __eq__(self, other):
        if not isinstance(other, AffExpr):
            return False
        return self.const == other.const and self.coeffs == other.coeffs
    def __hash__(self):
        return hash((self.const, tuple(sorted(self.coeffs.items()))))
    def __repr__(self):
        terms = [str(self.const)]
        for v, c in sorted(self.coeffs.items()):
            terms.append(f"{c}*{v}")
        return " + ".join(terms)

def frac_val(x):
    return Fraction(x)

# Variables
x_vars = [f'x_{i}' for i in range(16)]

# Bounds for variables: initially only x
var_bounds = {v: (Fraction(-1), Fraction(1)) for v in x_vars}

# Function to compute bounds of an expression given variable bounds
def compute_bounds(expr, bounds):
    mn = expr.const
    mx = expr.const
    for v, c in expr.coeffs.items():
        vmin, vmax = bounds[v]
        if c > 0:
            mn += c * vmin
            mx += c * vmax
        else:
            mn += c * vmax
            mx += c * vmin
    return mn, mx

# Store groups per layer: list of dicts with 'e' (AffExpr), 'u' (Fraction), 'members' list
groups_by_layer = []  # index 0 for layer 1, etc.

# Function to process a layer
def process_layer(networks_data, layer_idx, prev_layer_info, var_bounds):
    # networks_data: list of dicts with 'W', 'b', 'name', 'units_out' (to fill)
    # layer_idx: 0-based layer index (0 for first hidden)
    # prev_layer_info: list of units from previous layer, each with 'kind', 'group', 'scale', 'expr' (pre-activation expr if kind 1), 'group_expr' (if kind 2? Actually we need the expression for the output of the unit)
    # For layer 1, prev_layer_info is None, and input is x.
    # var_bounds: current variable bounds (x and previous g's)
    # Returns: new units list for this layer, updated var_bounds with new g's, groups list for this layer
    groups = []  # for this layer
    new_units = []  # all units (A then B)
    # We'll process each network's units in order
    for net_data in networks_data:
        W = net_data['W']
        b = net_data['b']
        name = net_data['name']
        n_units = W.shape[0]
        for i in range(n_units):
            # Build pre-activation expression
            expr = AffExpr(frac_val(b[i]))
            # Add contributions from previous layer
            if layer_idx == 0:
                # Input x: W is (256, 16)
                for j in range(16):
                    w = frac_val(W[i, j])
                    if w != 0:
                        expr.coeffs[x_vars[j]] = w + expr.coeffs.get(x_vars[j], Fraction(0))
            else:
                # Previous layer outputs
                for prev_unit in prev_layer_info:
                    if prev_unit['kind'] == 0:
                        continue  # contribution 0
                    w = frac_val(W[i, prev_unit['index']])
                    if w == 0:
                        continue
                    if prev_unit['kind'] == 1:
                        # output = pre-activation (which is prev_unit['expr'])
                        # So contribution = w * prev_unit['expr']
                        expr += w * prev_unit['expr']
                    elif prev_unit['kind'] == 2:
                        # output = scale * g[prev_layer][group]
                        g_var = f'g_{layer_idx}_{prev_unit["group"]}'  # layer_idx is current layer, previous is layer_idx
                        # Wait: previous layer index is layer_idx. So g variable name should reflect previous layer.
                        # We'll use g_{l}_{k} where l is the layer number (1-based). So for previous layer l_prev = layer_idx (since layer_idx 0 -> layer 1).
                        # Actually careful: layer_idx here is 0-based for current layer. So previous layer is layer_idx (1-based = layer_idx). So g variable: g_{layer_idx}_{group}
                        # We'll adopt: layer 1 -> l=1, layer 2 -> l=2, layer 3 -> l=3.
                        # So for layer l, its g variables are g_{l}_{k}.
                        # So when building layer l+1, we use g_{l}_{k}.
                        pass
            # For now, we'll do layer 1 separately.
    return None

# Let's first implement layer 1 manually to get the structure right.
# Layer 1: input x only.

# We'll process layer 1 units for A and B.
all_units_l1 = []  # will hold dicts with 'network', 'index', 'expr', 'kind', 'group', 'scale'

# Order: A units 0..255, then B units 0..255
for name, W1, b1 in [('A', A_W1, A_b1), ('B', B_W1, B_b1)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0:
                expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr, var_bounds)
        unit = {
            'network': name,
            'index': i,
            'expr': expr,
            'min': mn,
            'max': mx,
            'kind': None,
            'group': None,
            'scale': None,
        }
        all_units_l1.append(unit)

# Now classify and group for layer 1.
groups_l1 = []  # each: {'e': AffExpr, 'u': Fraction, 'first_unit': unit}
for unit in all_units_l1:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        # Check if proportional to any existing group
        matched_group = None
        matched_scale = None
        for g_idx, group in enumerate(groups_l1):
            e = group['e']
            # Check if unit['expr'] = scale * e exactly.
            # We need to find scale s>0 such that expr == s * e.
            # Since expr and e are affine, we can compare coefficients.
            # Find s by looking at any non-zero coefficient in e.
            # First, if e is zero (should not happen because if e is zero, max=0, so kind 0).
            if e.is_zero():
                # e is zero, then expr must be zero for proportionality? Actually if e=0, then s*e=0, so expr must be 0.
                if unit['expr'].is_zero():
                    matched_scale = Fraction(1)  # any s, choose 1
                    matched_group = g_idx
                    break
                else:
                    continue
            # Find a variable with non-zero coeff in e
            ref_var = None
            ref_coeff = None
            for v, c in e.coeffs.items():
                ref_var = v
                ref_coeff = c
                break
            if ref_var is None:
                # e has no variables, only constant.
                # Then expr must also have no variables, and constant must be s * e.const.
                if len(unit['expr'].coeffs) == 0:
                    s = unit['expr'].const / e.const
                    if s > 0:
                        matched_scale = s
                        matched_group = g_idx
                        break
                else:
                    continue
            # Check if expr has same variable with non-zero coeff
            if ref_var not in unit['expr'].coeffs:
                continue
            s = unit['expr'].coeffs[ref_var] / ref_coeff
            if s <= 0:
                continue
            # Now verify that unit['expr'] == s * e
            if unit['expr'] == s * e:
                matched_scale = s
                matched_group = g_idx
                break
        if matched_group is not None:
            unit['group'] = matched_group
            unit['scale'] = matched_scale
        else:
            # Create new group
            new_group_idx = len(groups_l1)
            e = unit['expr'].copy()
            # Compute upper bound of e
            e_mn, e_mx = compute_bounds(e, var_bounds)
            u = max(Fraction(0), e_mx)
            groups_l1.append({
                'e': e,
                'u': u,
            })
            unit['group'] = new_group_idx
            unit['scale'] = Fraction(1)
    # Store unit

print("Layer 1 groups count:", len(groups_l1))
print("A kind counts:", sum(1 for u in all_units_l1[:256] if u['kind']==0), sum(1 for u in all_units_l1[:256] if u['kind']==1), sum(1 for u in all_units_l1[:256] if u['kind']==2))
print("B kind counts:", sum(1 for u in all_units_l1[256:] if u['kind']==0), sum(1 for u in all_units_l1[256:] if u['kind']==1), sum(1 for u in all_units_l1[256:] if u['kind']==2))
