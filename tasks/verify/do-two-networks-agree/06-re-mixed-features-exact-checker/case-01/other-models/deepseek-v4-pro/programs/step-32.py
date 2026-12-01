# WHY: Analyze layer 1 unique groups and their outgoing weights in layer 2.
import numpy as np
from fractions import Fraction

# We'll use the all-kind-2 grouping from previous block to identify unique groups.
# We need to re-run that grouping quickly to get the group assignments.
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

A_W1 = W['A_W1']; A_b1 = W['A_b1']; B_W1 = W['B_W1']; B_b1 = W['B_b1']
A_W2 = W['A_W2']; B_W2 = W['B_W2']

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
A1_units = []; B1_units = []
for name, W1, b1, out_list in [('A', A_W1, A_b1, A1_units), ('B', B_W1, B_b1, B1_units)]:
    for i in range(256):
        expr = AffExpr(frac_val(b1[i]))
        for j in range(16):
            w = frac_val(W1[i, j])
            if w != 0: expr.coeffs[x_vars[j]] = w
        mn, mx = compute_bounds(expr)
        unit = {'index': i, 'network': name, 'expr': expr, 'min': mn, 'max': mx, 'kind': None, 'group': None, 'scale': None}
        out_list.append(unit)

all_l1 = A1_units + B1_units
for u in all_l1:
    if u['max'] <= 0: u['kind'] = 0
    else: u['kind'] = 2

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

# Identify unique groups (only A or only B)
unique_A_groups = []
unique_B_groups = []
shared_groups = []
for comp_idx, comp in enumerate(components1):
    nets = set(kind2_l1[i]['network'] for i in comp)
    if nets == {'A'}:
        unique_A_groups.append(comp_idx)
    elif nets == {'B'}:
        unique_B_groups.append(comp_idx)
    else:
        shared_groups.append(comp_idx)

print(f"Unique A groups: {len(unique_A_groups)}, Unique B groups: {len(unique_B_groups)}, Shared: {len(shared_groups)}")

# For unique A groups, check outgoing weights in A_W2
# For each such group, the units in A that belong to it. Sum absolute weights from those units to layer 2.
# We need the indices of A units in that group.
for g_idx in unique_A_groups:
    units_in_group = [kind2_l1[i] for i in components1[g_idx] if kind2_l1[i]['network'] == 'A']
    indices = [u['index'] for u in units_in_group]
    # Outgoing weights from these units to layer 2: columns in A_W2
    out_sum = sum(np.sum(np.abs(A_W2[:, idx])) for idx in indices)
    print(f"Group {g_idx} (A only): {len(indices)} units, total outgoing abs weight: {out_sum}")

for g_idx in unique_B_groups:
    units_in_group = [kind2_l1[i] for i in components1[g_idx] if kind2_l1[i]['network'] == 'B']
    indices = [u['index'] for u in units_in_group]
    out_sum = sum(np.sum(np.abs(B_W2[:, idx])) for idx in indices)
    print(f"Group {g_idx} (B only): {len(indices)} units, total outgoing abs weight: {out_sum}")
