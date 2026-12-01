# WHY: Compute the difference between y_A and y_B expressions to see mismatched terms.
import numpy as np
from fractions import Fraction

# The y_A_expr and y_B_expr are from the previous block (need to re-run? No, they are lost.)
# I'll recompute them quickly but with a function that returns the diff.

# Re-run the whole thing but only to get diff.
# Actually, let's just re-run the certificate building in a more systematic way and compute diff.
# I'll write a function to do the whole process and return the diff.

# (Abbreviated: copy the essential parts)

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

# Load weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

x_vars = [f'x_{i}' for i in range(16)]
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

def is_proportional(e1, e2):
    if e2.is_zero():
        if e1.is_zero():
            return Fraction(1)
        return None
    ref_var = None
    ref_coeff = None
    for v, c in e2.coeffs.items():
        ref_var = v
        ref_coeff = c
        break
    if ref_var is None:
        if len(e1.coeffs) == 0:
            if e2.const == 0:
                return None
            s = e1.const / e2.const
            if s > 0:
                return s
        return None
    if ref_var not in e1.coeffs:
        return None
    s = e1.coeffs[ref_var] / ref_coeff
    if s <= 0:
        return None
    if e1 == s * e2:
        return s
    return None

def build_expr(W_row, b_val, prev_units, l_prev):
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

def process_layer(prev_units_A, prev_units_B, W_A, b_A, W_B, b_B, l_prev):
    # prev_units_A, prev_units_B are lists of unit dicts for previous layer of A and B.
    # Returns layer_units_A, layer_units_B, groups for this layer.
    layer_units_A = []
    layer_units_B = []
    groups = []
    # Build expressions for A
    for i in range(W_A.shape[0]):
        expr = build_expr(W_A[i], b_A[i], prev_units_A, l_prev)
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        layer_units_A.append(unit)
    # Build expressions for B
    for i in range(W_B.shape[0]):
        expr = build_expr(W_B[i], b_B[i], prev_units_B, l_prev)
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        layer_units_B.append(unit)
    # Classify and group all units (A then B)
    all_units = layer_units_A + layer_units_B
    for unit in all_units:
        if unit['max'] <= 0:
            unit['kind'] = 0
        elif unit['min'] >= 0:
            unit['kind'] = 1
        else:
            unit['kind'] = 2
            matched = False
            for g_idx, group in enumerate(groups):
                s = is_proportional(unit['expr'], group['e'])
                if s is not None:
                    unit['group'] = g_idx
                    unit['scale'] = s
                    matched = True
                    break
            if not matched:
                new_idx = len(groups)
                e = unit['expr'].copy()
                unit['group'] = new_idx
                unit['scale'] = Fraction(1)
                e_mn, e_mx = compute_bounds(e)
                u = max(Fraction(0), e_mx)
                groups.append({'e': e, 'u': u})
    return layer_units_A, layer_units_B, groups

# Layer 1
layer_units_A1 = []
layer_units_B1 = []
groups1 = []
for name, W1, b1, out_list in [('A', A_W1, A_b1, layer_units_A1), ('B', B_W1, B_b1, layer_units_B1)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0:
                expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        out_list.append(unit)
all_units1 = layer_units_A1 + layer_units_B1
for unit in all_units1:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        matched = False
        for g_idx, group in enumerate(groups1):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                matched = True
                break
        if not matched:
            new_idx = len(groups1)
            e = unit['expr'].copy()
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups1.append({'e': e, 'u': u})
# Add g_1 variables to bounds
for g_idx, group in enumerate(groups1):
    var_bounds[f"g_1_{g_idx}"] = (Fraction(0), group['u'])

# Layer 2
layer_units_A2, layer_units_B2, groups2 = process_layer(layer_units_A1, layer_units_B1, A_W2, A_b2, B_W2, B_b2, 1)
for g_idx, group in enumerate(groups2):
    var_bounds[f"g_2_{g_idx}"] = (Fraction(0), group['u'])

# Layer 3
layer_units_A3, layer_units_B3, groups3 = process_layer(layer_units_A2, layer_units_B2, A_W3, A_b3, B_W3, B_b3, 2)
for g_idx, group in enumerate(groups3):
    var_bounds[f"g_3_{g_idx}"] = (Fraction(0), group['u'])

# Outputs
y_A_expr = build_expr(A_W4[0], A_b4[0], layer_units_A3, 3)
y_B_expr = build_expr(B_W4[0], B_b4[0], layer_units_B3, 3)

# Compute difference
diff = y_A_expr - y_B_expr
print("Difference y_A - y_B:")
print(diff)
print("Is difference zero?", diff.is_zero())
if not diff.is_zero():
    print("Non-zero terms:")
    for v, c in sorted(diff.coeffs.items()):
        print(f"  {c} * {v}")
    print(f"Constant diff: {diff.const}")
