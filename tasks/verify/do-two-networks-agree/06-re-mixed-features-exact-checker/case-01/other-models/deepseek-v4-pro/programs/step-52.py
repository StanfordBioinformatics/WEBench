# WHY: Optimize choice of first unit per group to minimize u, then recompute certificate.
import numpy as np
from fractions import Fraction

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

def frac_val(x):
    return Fraction(x)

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
    ref_var = None; ref_coeff = None
    for v, c in e2.coeffs.items():
        ref_var = v; ref_coeff = c; break
    if ref_var is None:
        if len(e1.coeffs) == 0:
            if e2.const == 0: return None
            s = e1.const / e2.const
            if s > 0: return s
        return None
    if ref_var not in e1.coeffs: return None
    s = e1.coeffs[ref_var] / ref_coeff
    if s <= 0: return None
    if e1 == s * e2: return s
    return None

# Build layer 1 units
layer_units_A1 = []; layer_units_B1 = []
for name, W1, b1, out_list in [('A', A_W1, A_b1, layer_units_A1), ('B', B_W1, B_b1, layer_units_B1)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0: expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'network': name, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        out_list.append(unit)

all_units1 = layer_units_A1 + layer_units_B1
# First pass: classify and form initial groups
groups1 = []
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
                group['units'].append(unit)
                matched = True
                break
        if not matched:
            new_idx = len(groups1)
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            groups1.append({'e': unit['expr'].copy(), 'units': [unit]})

# Now optimize first unit for each group to minimize u
for g_idx, group in enumerate(groups1):
    # Find unit with smallest max
    best_unit = None
    best_max = None
    for u in group['units']:
        # Compute max of its expression (already stored)
        if best_max is None or u['max'] < best_max:
            best_max = u['max']
            best_unit = u
    # Reassign group with best_unit as first
    new_e = best_unit['expr'].copy()
    # Update all units in group with new scales
    for u in group['units']:
        s = is_proportional(u['expr'], new_e)
        u['group'] = g_idx
        u['scale'] = s  # s>0 guaranteed
    group['e'] = new_e
    # Update u bound for g
    e_mn, e_mx = compute_bounds(new_e)
    group['u'] = max(Fraction(0), e_mx)

# Set var_bounds for g1
for g_idx, group in enumerate(groups1):
    var_bounds[f"g_1_{g_idx}"] = (Fraction(0), group['u'])

# Now rebuild layer 2 using the optimized groups
def build_expr(W_row, b_val, prev_units, l_prev):
    expr = AffExpr(frac_val(b_val))
    for j, unit in enumerate(prev_units):
        w = frac_val(W_row[j])
        if w == 0: continue
        if unit['kind'] == 0: continue
        elif unit['kind'] == 1:
            expr += w * unit['expr']
        elif unit['kind'] == 2:
            g_var = f"g_{l_prev}_{unit['group']}"
            expr += w * frac_val(unit['scale']) * AffExpr(coeffs={g_var: Fraction(1)})
    return expr

layer_units_A2 = []; layer_units_B2 = []
for i in range(256):
    expr = build_expr(A_W2[i], A_b2[i], layer_units_A1, 1)
    mn, mx = compute_bounds(expr)
    layer_units_A2.append({'index': i, 'network': 'A', 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None})
for i in range(256):
    expr = build_expr(B_W2[i], B_b2[i], layer_units_B1, 1)
    mn, mx = compute_bounds(expr)
    layer_units_B2.append({'index': i, 'network': 'B', 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None})

all_units2 = layer_units_A2 + layer_units_B2
groups2 = []
for unit in all_units2:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        matched = False
        for g_idx, group in enumerate(groups2):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                group['units'].append(unit)
                matched = True
                break
        if not matched:
            new_idx = len(groups2)
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            groups2.append({'e': unit['expr'].copy(), 'units': [unit]})

# Optimize first units for layer 2 groups
for g_idx, group in enumerate(groups2):
    best_unit = None
    best_max = None
    for u in group['units']:
        if best_max is None or u['max'] < best_max:
            best_max = u['max']
            best_unit = u
    new_e = best_unit['expr'].copy()
    for u in group['units']:
        s = is_proportional(u['expr'], new_e)
        u['group'] = g_idx
        u['scale'] = s
    group['e'] = new_e
    e_mn, e_mx = compute_bounds(new_e)
    group['u'] = max(Fraction(0), e_mx)

for g_idx, group in enumerate(groups2):
    var_bounds[f"g_2_{g_idx}"] = (Fraction(0), group['u'])

# Layer 3
layer_units_A3 = []; layer_units_B3 = []
for i in range(256):
    expr = build_expr(A_W3[i], A_b3[i], layer_units_A2, 2)
    mn, mx = compute_bounds(expr)
    layer_units_A3.append({'index': i, 'network': 'A', 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None})
for i in range(256):
    expr = build_expr(B_W3[i], B_b3[i], layer_units_B2, 2)
    mn, mx = compute_bounds(expr)
    layer_units_B3.append({'index': i, 'network': 'B', 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None})

all_units3 = layer_units_A3 + layer_units_B3
groups3 = []
for unit in all_units3:
    if unit['max'] <= 0:
        unit['kind'] = 0
    elif unit['min'] >= 0:
        unit['kind'] = 1
    else:
        unit['kind'] = 2
        matched = False
        for g_idx, group in enumerate(groups3):
            s = is_proportional(unit['expr'], group['e'])
            if s is not None:
                unit['group'] = g_idx
                unit['scale'] = s
                group['units'].append(unit)
                matched = True
                break
        if not matched:
            new_idx = len(groups3)
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            groups3.append({'e': unit['expr'].copy(), 'units': [unit]})

# Optimize first units for layer 3 groups
for g_idx, group in enumerate(groups3):
    best_unit = None
    best_max = None
    for u in group['units']:
        if best_max is None or u['max'] < best_max:
            best_max = u['max']
            best_unit = u
    new_e = best_unit['expr'].copy()
    for u in group['units']:
        s = is_proportional(u['expr'], new_e)
        u['group'] = g_idx
        u['scale'] = s
    group['e'] = new_e
    e_mn, e_mx = compute_bounds(new_e)
    group['u'] = max(Fraction(0), e_mx)

for g_idx, group in enumerate(groups3):
    var_bounds[f"g_3_{g_idx}"] = (Fraction(0), group['u'])

# Outputs
y_A_expr = build_expr(A_W4[0], A_b4[0], layer_units_A3, 3)
y_B_expr = build_expr(B_W4[0], B_b4[0], layer_units_B3, 3)
diff = y_A_expr - y_B_expr

print("Layer 1 kind counts A:", sum(1 for u in layer_units_A1 if u['kind']==0), sum(1 for u in layer_units_A1 if u['kind']==1), sum(1 for u in layer_units_A1 if u['kind']==2))
print("Layer 1 kind counts B:", sum(1 for u in layer_units_B1 if u['kind']==0), sum(1 for u in layer_units_B1 if u['kind']==1), sum(1 for u in layer_units_B1 if u['kind']==2))
print("Layer 1 groups:", len(groups1))
print("Layer 2 kind counts A:", sum(1 for u in layer_units_A2 if u['kind']==0), sum(1 for u in layer_units_A2 if u['kind']==1), sum(1 for u in layer_units_A2 if u['kind']==2))
print("Layer 2 kind counts B:", sum(1 for u in layer_units_B2 if u['kind']==0), sum(1 for u in layer_units_B2 if u['kind']==1), sum(1 for u in layer_units_B2 if u['kind']==2))
print("Layer 2 groups:", len(groups2))
print("Layer 3 kind counts A:", sum(1 for u in layer_units_A3 if u['kind']==0), sum(1 for u in layer_units_A3 if u['kind']==1), sum(1 for u in layer_units_A3 if u['kind']==2))
print("Layer 3 kind counts B:", sum(1 for u in layer_units_B3 if u['kind']==0), sum(1 for u in layer_units_B3 if u['kind']==1), sum(1 for u in layer_units_B3 if u['kind']==2))
print("Layer 3 groups:", len(groups3))
print("Diff zero?", diff.is_zero())
if not diff.is_zero():
    print("Diff terms count:", len(diff.coeffs))
    g1 = sum(1 for v in diff.coeffs if v.startswith('g_1'))
    g2 = sum(1 for v in diff.coeffs if v.startswith('g_2'))
    g3 = sum(1 for v in diff.coeffs if v.startswith('g_3'))
    print(f"Differing terms: g1: {g1}, g2: {g2}, g3: {g3}")
