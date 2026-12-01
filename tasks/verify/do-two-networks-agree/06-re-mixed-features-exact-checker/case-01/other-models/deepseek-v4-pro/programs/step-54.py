# WHY: Compute the sum of W4 * scale for each equivalence class in layer 3 to see if A-only groups have sum zero.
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

# Build layer 1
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

for g_idx, group in enumerate(groups1):
    var_bounds[f"g_1_{g_idx}"] = (Fraction(0), group['u'])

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

# Layer 2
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
                matched = True
                break
        if not matched:
            new_idx = len(groups2)
            e = unit['expr'].copy()
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups2.append({'e': e, 'u': u})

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
# Classify: kind 0 if max<=0; else kind 2 (for now)
for u in all_units3:
    if u['max'] <= 0:
        u['kind'] = 0
    else:
        u['kind'] = 2

# Build equivalence classes for layer 3
kind2_3 = [u for u in all_units3 if u['kind'] == 2]
n3 = len(kind2_3)
adj3 = [[] for _ in range(n3)]
for i in range(n3):
    for j in range(i+1, n3):
        if is_proportional(kind2_3[i]['expr'], kind2_3[j]['expr']) is not None:
            adj3[i].append(j); adj3[j].append(i)
visited3 = [False]*n3
components3 = []
for i in range(n3):
    if not visited3[i]:
        comp = []; stack = [i]; visited3[i] = True
        while stack:
            v = stack.pop(); comp.append(v)
            for nb in adj3[v]:
                if not visited3[nb]: visited3[nb] = True; stack.append(nb)
        components3.append(comp)

# For each component, compute total weighted sum for A and B using a consistent reference.
# Pick the first unit as reference.
print("Checking A-only groups for sum zero:")
for comp_idx, comp in enumerate(components3):
    nets = set(kind2_3[i]['network'] for i in comp)
    # Choose reference: first unit in comp
    ref_unit = kind2_3[comp[0]]
    ref_expr = ref_unit['expr']
    # Compute scales relative to ref
    sum_A = Fraction(0)
    sum_B = Fraction(0)
    for i in comp:
        u = kind2_3[i]
        s = is_proportional(u['expr'], ref_expr)
        if s is None:
            continue
        w4 = frac_val(A_W4[0, u['index']]) if u['network']=='A' else frac_val(B_W4[0, u['index']])
        contrib = w4 * s
        if u['network'] == 'A':
            sum_A += contrib
        else:
            sum_B += contrib
    if nets == {'A'}:
        if sum_A != 0:
            print(f"  A-only group {comp_idx}: sum_A = {sum_A} (non-zero)")
        else:
            print(f"  A-only group {comp_idx}: sum_A = 0 (good)")
    elif nets == {'B'}:
        if sum_B != 0:
            print(f"  B-only group {comp_idx}: sum_B = {sum_B} (non-zero)")
        else:
            print(f"  B-only group {comp_idx}: sum_B = 0 (good)")
    # else shared; we'll check equality
