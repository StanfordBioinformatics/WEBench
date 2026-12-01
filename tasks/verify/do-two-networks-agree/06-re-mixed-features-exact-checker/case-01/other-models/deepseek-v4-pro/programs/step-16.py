# WHY: Build complete certificate for all layers. Use exact rational arithmetic.
import numpy as np
from fractions import Fraction
import sys

# Load weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

# AffExpr class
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

# x variables
x_vars = [f'x_{i}' for i in range(16)]

# var_bounds: global dict variable -> (min, max) as Fractions
var_bounds = {v: (Fraction(-1), Fraction(1)) for v in x_vars}

def compute_bounds(expr):
    mn = expr.const
    mx = expr.const
    for v, c in expr.coeffs.items():
        vmin, vmax = var_bounds[v]
        if c > 0:
            mn += c * vmin
            mx += c * vmax
        else:
            mn += c * vmax
            mx += c * vmin
    return mn, mx

# Function to check proportionality: e1 == s * e2, s>0
def is_proportional(e1, e2):
    # returns s such that e1 == s * e2, or None
    if e2.is_zero():
        if e1.is_zero():
            return Fraction(1)
        return None
    # Find a variable with non-zero coeff in e2
    ref_var = None
    ref_coeff = None
    for v, c in e2.coeffs.items():
        ref_var = v
        ref_coeff = c
        break
    if ref_var is None:
        # e2 has only constant
        if len(e1.coeffs) == 0:
            if e2.const == 0:
                return None  # would require division by zero
            s = e1.const / e2.const
            if s > 0:
                return s
        return None
    if ref_var not in e1.coeffs:
        return None
    s = e1.coeffs[ref_var] / ref_coeff
    if s <= 0:
        return None
    # Check full equality
    if e1 == s * e2:
        return s
    return None

# We'll store units for each layer per network.
# For layer 1, prev_units_A is None, we handle separately.

all_layers_A = []  # list of lists of unit dicts for layers 1,2,3 (A)
all_layers_B = []  # same for B
groups_by_layer = []  # list of lists of group dicts for layers 1,2,3

# Process layer 1
print("Processing layer 1...")
layer_units_A = []
layer_units_B = []
groups_l1 = []

for name, W1, b1, out_list in [('A', A_W1, A_b1, layer_units_A), ('B', B_W1, B_b1, layer_units_B)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0:
                expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        unit = {
            'index': i,
            'expr': expr,
            'min': mn,
            'max': mx,
            'kind': None,
            'group': None,
            'scale': None,
        }
        out_list.append(unit)

# Now assign kinds for all units in order: A then B
all_units_l1 = layer_units_A + layer_units_B
for unit in all_units_l1:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        # try to match to existing group
        matched = False
        for g_idx, group in enumerate(groups_l1):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                matched = True
                break
        if not matched:
            # create new group
            new_idx = len(groups_l1)
            e = unit['expr'].copy()
            # For the first unit, scale is 1, so e = expr.
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            # compute u = max(0, upper bound of e)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups_l1.append({'e': e, 'u': u})

print(f"Layer 1 groups: {len(groups_l1)}")
# Add g variables for layer 1 to var_bounds
for g_idx, group in enumerate(groups_l1):
    g_var = f"g_1_{g_idx}"
    var_bounds[g_var] = (Fraction(0), group['u'])

all_layers_A.append(layer_units_A)
all_layers_B.append(layer_units_B)
groups_by_layer.append(groups_l1)

# Process layer 2
print("Processing layer 2...")
layer_units_A2 = []
layer_units_B2 = []
groups_l2 = []

# Helper to build expr for a unit in layer l (l>=2)
def build_expr_l(l, W_row, b_val, prev_units, l_prev):
    expr = AffExpr(frac_val(b_val))
    for j, unit in enumerate(prev_units):
        w = frac_val(W_row[j])
        if w == 0:
            continue
        if unit['kind'] == 0:
            continue
        elif unit['kind'] == 1:
            expr += w * unit['expr']
        elif unit['kind'] == 2:
            g_var = f"g_{l_prev}_{unit['group']}"
            expr += w * frac_val(unit['scale']) * AffExpr(coeffs={g_var: Fraction(1)})
    return expr

# Process A layer 2
for i in range(256):
    expr = build_expr_l(2, A_W2[i], A_b2[i], layer_units_A, 1)
    mn, mx = compute_bounds(expr)
    unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
    layer_units_A2.append(unit)

# Process B layer 2
for i in range(256):
    expr = build_expr_l(2, B_W2[i], B_b2[i], layer_units_B, 1)
    mn, mx = compute_bounds(expr)
    unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
    layer_units_B2.append(unit)

# Classify and group for layer 2 (order A then B)
all_units_l2 = layer_units_A2 + layer_units_B2
for unit in all_units_l2:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        matched = False
        for g_idx, group in enumerate(groups_l2):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                matched = True
                break
        if not matched:
            new_idx = len(groups_l2)
            e = unit['expr'].copy()
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups_l2.append({'e': e, 'u': u})

print(f"Layer 2 groups: {len(groups_l2)}")
for g_idx, group in enumerate(groups_l2):
    g_var = f"g_2_{g_idx}"
    var_bounds[g_var] = (Fraction(0), group['u'])

all_layers_A.append(layer_units_A2)
all_layers_B.append(layer_units_B2)
groups_by_layer.append(groups_l2)

# Process layer 3
print("Processing layer 3...")
layer_units_A3 = []
layer_units_B3 = []
groups_l3 = []

for i in range(256):
    expr = build_expr_l(3, A_W3[i], A_b3[i], layer_units_A2, 2)
    mn, mx = compute_bounds(expr)
    unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
    layer_units_A3.append(unit)

for i in range(256):
    expr = build_expr_l(3, B_W3[i], B_b3[i], layer_units_B2, 2)
    mn, mx = compute_bounds(expr)
    unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
    layer_units_B3.append(unit)

all_units_l3 = layer_units_A3 + layer_units_B3
for unit in all_units_l3:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        matched = False
        for g_idx, group in enumerate(groups_l3):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                matched = True
                break
        if not matched:
            new_idx = len(groups_l3)
            e = unit['expr'].copy()
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups_l3.append({'e': e, 'u': u})

print(f"Layer 3 groups: {len(groups_l3)}")
for g_idx, group in enumerate(groups_l3):
    g_var = f"g_3_{g_idx}"
    var_bounds[g_var] = (Fraction(0), group['u'])

all_layers_A.append(layer_units_A3)
all_layers_B.append(layer_units_B3)
groups_by_layer.append(groups_l3)

# Now compute outputs
print("Computing outputs...")
def build_output(W4, b4, prev_units, l_prev):
    expr = AffExpr(frac_val(b4[0]))
    for j, unit in enumerate(prev_units):
        w = frac_val(W4[0, j])
        if w == 0:
            continue
        if unit['kind'] == 0:
            continue
        elif unit['kind'] == 1:
            expr += w * unit['expr']
        elif unit['kind'] == 2:
            g_var = f"g_{l_prev}_{unit['group']}"
            expr += w * frac_val(unit['scale']) * AffExpr(coeffs={g_var: Fraction(1)})
    return expr

y_A_expr = build_output(A_W4, A_b4, layer_units_A3, 3)
y_B_expr = build_output(B_W4, B_b4, layer_units_B3, 3)

print("y_A:", y_A_expr)
print("y_B:", y_B_expr)
print("Outputs equal:", y_A_expr == y_B_expr)
