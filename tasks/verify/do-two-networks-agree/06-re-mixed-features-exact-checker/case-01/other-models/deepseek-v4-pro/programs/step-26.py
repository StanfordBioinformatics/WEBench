# WHY: Analyze per-group contributions to output in layer 3 to see mismatches.
import numpy as np
from fractions import Fraction

# We need the grouping from previous runs. Let's re-run certificate building up to layer 3 and compute output coefficients per group.
# We'll do it quickly.

# Copy necessary classes/functions from earlier (abbreviated)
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

# Build layer 1
A1_units = []
B1_units = []
for name, W1, b1, out_list in [('A', A_W1, A_b1, A1_units), ('B', B_W1, B_b1, B1_units)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0:
                expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'network': name, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        out_list.append(unit)

all_l1 = A1_units + B1_units
for u in all_l1:
    if u['max'] <= 0: u['kind'] = 0
    elif u['min'] >= 0: u['kind'] = 1
    else: u['kind'] = 2

# Group layer 1 kind 2
kind2_l1 = [u for u in all_l1 if u['kind'] == 2]
n2 = len(kind2_l1)
adj = [[] for _ in range(n2)]
for i in range(n2):
    for j in range(i+1, n2):
        if is_proportional(kind2_l1[i]['expr'], kind2_l1[j]['expr']) is not None:
            adj[i].append(j); adj[j].append(i)
visited = [False]*n2
components1 = []
for i in range(n2):
    if not visited[i]:
        comp = []; stack = [i]; visited[i] = True
        while stack:
            v = stack.pop(); comp.append(v)
            for nb in adj[v]:
                if not visited[nb]: visited[nb] = True; stack.append(nb)
        components1.append(comp)

groups1 = []
for comp_idx, comp in enumerate(components1):
    rep = kind2_l1[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx; rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l1[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx; u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups1.append({'e': e, 'u': u_bound})
    var_bounds[f"g_1_{comp_idx}"] = (Fraction(0), u_bound)

def build_expr(W_row, b_val, prev_units, l_prev):
    expr = AffExpr(frac_val(b_val))
    for j, unit in enumerate(prev_units):
        w = frac_val(W_row[j])
        if w == 0: continue
        if unit['kind'] == 0: continue
        elif unit['kind'] == 1: expr += w * unit['expr']
        elif unit['kind'] == 2:
            g_var = f"g_{l_prev}_{unit['group']}"
            expr += w * frac_val(unit['scale']) * AffExpr(coeffs={g_var: Fraction(1)})
    return expr

# Layer 2
A2_units = []; B2_units = []
for i in range(256):
    A2_units.append({'index': i, 'network': 'A', 'expr': build_expr(A_W2[i], A_b2[i], A1_units, 1), 'min': None, 'max': None, 'kind': None, 'group': None, 'scale': None})
    B2_units.append({'index': i, 'network': 'B', 'expr': build_expr(B_W2[i], B_b2[i], B1_units, 1), 'min': None, 'max': None, 'kind': None, 'group': None, 'scale': None})
for u in A2_units+B2_units:
    u['min'], u['max'] = compute_bounds(u['expr'])

all_l2 = A2_units + B2_units
for u in all_l2:
    if u['max'] <= 0: u['kind'] = 0
    elif u['min'] >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_l2 = [u for u in all_l2 if u['kind'] == 2]
n2_l2 = len(kind2_l2)
adj2 = [[] for _ in range(n2_l2)]
for i in range(n2_l2):
    for j in range(i+1, n2_l2):
        if is_proportional(kind2_l2[i]['expr'], kind2_l2[j]['expr']) is not None:
            adj2[i].append(j); adj2[j].append(i)
visited2 = [False]*n2_l2
components2 = []
for i in range(n2_l2):
    if not visited2[i]:
        comp = []; stack = [i]; visited2[i] = True
        while stack:
            v = stack.pop(); comp.append(v)
            for nb in adj2[v]:
                if not visited2[nb]: visited2[nb] = True; stack.append(nb)
        components2.append(comp)

groups2 = []
for comp_idx, comp in enumerate(components2):
    rep = kind2_l2[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx; rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l2[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx; u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups2.append({'e': e, 'u': u_bound})
    var_bounds[f"g_2_{comp_idx}"] = (Fraction(0), u_bound)

# Layer 3
A3_units = []; B3_units = []
for i in range(256):
    A3_units.append({'index': i, 'network': 'A', 'expr': build_expr(A_W3[i], A_b3[i], A2_units, 2), 'min': None, 'max': None, 'kind': None, 'group': None, 'scale': None})
    B3_units.append({'index': i, 'network': 'B', 'expr': build_expr(B_W3[i], B_b3[i], B2_units, 2), 'min': None, 'max': None, 'kind': None, 'group': None, 'scale': None})
for u in A3_units+B3_units:
    u['min'], u['max'] = compute_bounds(u['expr'])

all_l3 = A3_units + B3_units
for u in all_l3:
    if u['max'] <= 0: u['kind'] = 0
    elif u['min'] >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_l3 = [u for u in all_l3 if u['kind'] == 2]
n2_l3 = len(kind2_l3)
adj3 = [[] for _ in range(n2_l3)]
for i in range(n2_l3):
    for j in range(i+1, n2_l3):
        if is_proportional(kind2_l3[i]['expr'], kind2_l3[j]['expr']) is not None:
            adj3[i].append(j); adj3[j].append(i)
visited3 = [False]*n2_l3
components3 = []
for i in range(n2_l3):
    if not visited3[i]:
        comp = []; stack = [i]; visited3[i] = True
        while stack:
            v = stack.pop(); comp.append(v)
            for nb in adj3[v]:
                if not visited3[nb]: visited3[nb] = True; stack.append(nb)
        components3.append(comp)

groups3 = []
for comp_idx, comp in enumerate(components3):
    rep = kind2_l3[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx; rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l3[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx; u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups3.append({'e': e, 'u': u_bound})
    var_bounds[f"g_3_{comp_idx}"] = (Fraction(0), u_bound)

# Now compute output contributions per group for layer 3
# y = W4 h3 + b4
# For a unit i in layer 3 with kind 2, group g, scale s, its contribution to output is W4[0,i] * s * g_3_g
# For kind 1, contribution is W4[0,i] * (its pre-activation expr)
# For kind 0, contribution 0.

# We'll compute the total coefficient for each g_3_g in A and B.
def output_coeffs(W4, b4, units, l_prev):
    coeffs_A = {}  # g variable -> total coefficient
    const = frac_val(b4[0])
    x_coeffs = {}
    for j, unit in enumerate(units):
        w = frac_val(W4[0, j])
        if w == 0: continue
        if unit['kind'] == 0: continue
        elif unit['kind'] == 1:
            const += w * unit['expr'].const
            for v, c in unit['expr'].coeffs.items():
                if v.startswith('g'):
                    coeffs_A[v] = coeffs_A.get(v, Fraction(0)) + w * c
                else:
                    x_coeffs[v] = x_coeffs.get(v, Fraction(0)) + w * c
        elif unit['kind'] == 2:
            g_var = f"g_{l_prev}_{unit['group']}"
            coeffs_A[g_var] = coeffs_A.get(g_var, Fraction(0)) + w * frac_val(unit['scale'])
    return const, x_coeffs, coeffs_A

const_A, x_A, g_A = output_coeffs(A_W4, A_b4, A3_units, 3)
const_B, x_B, g_B = output_coeffs(B_W4, B_b4, B3_units, 3)

# Compare
print("Constant diff:", const_A - const_B)
# x coefficients
x_diff = {}
for v in set(x_A.keys()) | set(x_B.keys()):
    c1 = x_A.get(v, Fraction(0))
    c2 = x_B.get(v, Fraction(0))
    if c1 != c2:
        x_diff[v] = c1 - c2
print("x coeff diff:", x_diff)
# g coefficients
g_diff = {}
for v in set(g_A.keys()) | set(g_B.keys()):
    c1 = g_A.get(v, Fraction(0))
    c2 = g_B.get(v, Fraction(0))
    if c1 != c2:
        g_diff[v] = c1 - c2
print("Number of differing g coefficients:", len(g_diff))
# Print a few
for i, (v, c) in enumerate(g_diff.items()):
    if i < 10:
        print(f"  {v}: {c}")
# Check if any g variable appears only in one network
only_A = set(g_A.keys()) - set(g_B.keys())
only_B = set(g_B.keys()) - set(g_A.keys())
print("Groups only in A:", len(only_A))
print("Groups only in B:", len(only_B))
