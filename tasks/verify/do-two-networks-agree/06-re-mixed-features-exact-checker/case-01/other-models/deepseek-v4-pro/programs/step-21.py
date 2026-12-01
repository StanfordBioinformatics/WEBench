# WHY: Improve grouping by computing equivalence classes under proportionality for all units together, per layer.
import numpy as np
from fractions import Fraction
import sys

# AffExpr class and helpers as before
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
    # returns s>0 such that e1 == s * e2, or None
    if e2.is_zero():
        if e1.is_zero():
            return Fraction(1)
        return None
    # pick first variable in e2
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

# Build expressions for layer 1 units (both networks)
def build_layer1_units(W1, b1, network):
    units = []
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0:
                expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        units.append({'index': i, 'network': network, 'expr': expr, 'min': mn, 'max': mx,
                      'kind': None, 'group': None, 'scale': None})
    return units

A1_units = build_layer1_units(A_W1, A_b1, 'A')
B1_units = build_layer1_units(B_W1, B_b1, 'B')
all_l1_units = A1_units + B1_units

# Classify kind 0/1/2 based on bounds
for u in all_l1_units:
    if u['max'] <= 0:
        u['kind'] = 0
    elif u['min'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

# Equivalence classes for kind 2 units
# We'll create a graph where edge if is_proportional(e1, e2) is not None.
# But proportionality is symmetric and transitive; we can just find connected components.
kind2_units = [u for u in all_l1_units if u['kind'] == 2]
n2 = len(kind2_units)
# Build adjacency list
adj = [[] for _ in range(n2)]
for i in range(n2):
    for j in range(i+1, n2):
        if is_proportional(kind2_units[i]['expr'], kind2_units[j]['expr']) is not None:
            adj[i].append(j)
            adj[j].append(i)

# Find connected components
visited = [False]*n2
components = []
for i in range(n2):
    if not visited[i]:
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj[v]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        components.append(comp)

print(f"Layer 1: {len(components)} equivalence classes among kind 2 units.")
print(f"Total kind 2 units: {n2}")
print(f"Classes sizes: min={min(len(c) for c in components)}, max={max(len(c) for c in components)}")

# Assign groups: each component gets a group index.
# For each component, pick the first unit as the representative, set its scale=1, e = its expr.
# For other units in component, scale = s where expr = s * e.
groups1 = []
for comp_idx, comp in enumerate(components):
    rep = kind2_units[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx
    rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_units[idx]
        s = is_proportional(u['expr'], e)
        # s must be not None because they are connected
        u['group'] = comp_idx
        u['scale'] = s
    # compute u = max(0, upper bound of e)
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups1.append({'e': e, 'u': u_bound})
    # add g variable to bounds
    g_var = f"g_1_{comp_idx}"
    var_bounds[g_var] = (Fraction(0), u_bound)

# Assign groups for kind 0 and 1 units (they don't need groups, just set to None)
# Now we have updated A1_units and B1_units with correct groups.
# Now build layer 2 units using these groups.

def build_expr_l(W_row, b_val, prev_units, l_prev):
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

A2_units = []
B2_units = []
for i in range(256):
    expr = build_expr_l(A_W2[i], A_b2[i], A1_units, 1)
    mn, mx = compute_bounds(expr)
    A2_units.append({'index': i, 'network': 'A', 'expr': expr, 'min': mn, 'max': mx,
                     'kind': None, 'group': None, 'scale': None})
for i in range(256):
    expr = build_expr_l(B_W2[i], B_b2[i], B1_units, 1)
    mn, mx = compute_bounds(expr)
    B2_units.append({'index': i, 'network': 'B', 'expr': expr, 'min': mn, 'max': mx,
                     'kind': None, 'group': None, 'scale': None})

all_l2_units = A2_units + B2_units
for u in all_l2_units:
    if u['max'] <= 0:
        u['kind'] = 0
    elif u['min'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

# Equivalence classes for layer 2 kind 2 units
kind2_l2 = [u for u in all_l2_units if u['kind'] == 2]
n2_l2 = len(kind2_l2)
adj2 = [[] for _ in range(n2_l2)]
for i in range(n2_l2):
    for j in range(i+1, n2_l2):
        if is_proportional(kind2_l2[i]['expr'], kind2_l2[j]['expr']) is not None:
            adj2[i].append(j)
            adj2[j].append(i)

visited2 = [False]*n2_l2
components2 = []
for i in range(n2_l2):
    if not visited2[i]:
        comp = []
        stack = [i]
        visited2[i] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj2[v]:
                if not visited2[nb]:
                    visited2[nb] = True
                    stack.append(nb)
        components2.append(comp)

print(f"Layer 2: {len(components2)} equivalence classes among kind 2 units (total {n2_l2})")

groups2 = []
for comp_idx, comp in enumerate(components2):
    rep = kind2_l2[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx
    rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l2[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx
        u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups2.append({'e': e, 'u': u_bound})
    g_var = f"g_2_{comp_idx}"
    var_bounds[g_var] = (Fraction(0), u_bound)

# Layer 3
A3_units = []
B3_units = []
for i in range(256):
    expr = build_expr_l(A_W3[i], A_b3[i], A2_units, 2)
    mn, mx = compute_bounds(expr)
    A3_units.append({'index': i, 'network': 'A', 'expr': expr, 'min': mn, 'max': mx,
                     'kind': None, 'group': None, 'scale': None})
for i in range(256):
    expr = build_expr_l(B_W3[i], B_b3[i], B2_units, 2)
    mn, mx = compute_bounds(expr)
    B3_units.append({'index': i, 'network': 'B', 'expr': expr, 'min': mn, 'max': mx,
                     'kind': None, 'group': None, 'scale': None})

all_l3_units = A3_units + B3_units
for u in all_l3_units:
    if u['max'] <= 0:
        u['kind'] = 0
    elif u['min'] >= 0:
        u['kind'] = 1
    else:
        u['kind'] = 2

kind2_l3 = [u for u in all_l3_units if u['kind'] == 2]
n2_l3 = len(kind2_l3)
adj3 = [[] for _ in range(n2_l3)]
for i in range(n2_l3):
    for j in range(i+1, n2_l3):
        if is_proportional(kind2_l3[i]['expr'], kind2_l3[j]['expr']) is not None:
            adj3[i].append(j)
            adj3[j].append(i)

visited3 = [False]*n2_l3
components3 = []
for i in range(n2_l3):
    if not visited3[i]:
        comp = []
        stack = [i]
        visited3[i] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj3[v]:
                if not visited3[nb]:
                    visited3[nb] = True
                    stack.append(nb)
        components3.append(comp)

print(f"Layer 3: {len(components3)} equivalence classes among kind 2 units (total {n2_l3})")

groups3 = []
for comp_idx, comp in enumerate(components3):
    rep = kind2_l3[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx
    rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l3[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx
        u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups3.append({'e': e, 'u': u_bound})
    g_var = f"g_3_{comp_idx}"
    var_bounds[g_var] = (Fraction(0), u_bound)

# Outputs
y_A_expr = build_expr_l(A_W4[0], A_b4[0], A3_units, 3)
y_B_expr = build_expr_l(B_W4[0], B_b4[0], B3_units, 3)

diff = y_A_expr - y_B_expr
print("Difference zero?", diff.is_zero())
if not diff.is_zero():
    print("Number of terms in diff:", len(diff.coeffs))
    # Print first few
    for v, c in list(sorted(diff.coeffs.items()))[:10]:
        print(f"  {c} * {v}")
