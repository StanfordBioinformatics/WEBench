# WHY: Re-run grouping, treating units with min>=0 as kind 2 (with scale 1) to allow matching with proportional units.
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

# Build layer 1 units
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

# For layer 1, classify: if max <= 0 -> kind 0; else kind 2 (we will not use kind 1 for now)
all_l1 = A1_units + B1_units
for u in all_l1:
    if u['max'] <= 0:
        u['kind'] = 0
    else:
        u['kind'] = 2  # will be kind 2; includes always-active ones

# Group kind 2 units by proportionality
kind2_l1 = [u for u in all_l1 if u['kind'] == 2]
n2 = len(kind2_l1)
adj = [[] for _ in range(n2)]
for i in range(n2):
    for j in range(i+1, n2):
        if is_proportional(kind2_l1[i]['expr'], kind2_l1[j]['expr']) is not None:
            adj[i].append(j)
            adj[j].append(i)
visited = [False]*n2
components1 = []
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
        components1.append(comp)

print(f"Layer 1 kind 2 units: {n2}, groups: {len(components1)}")
# Check how many components have units from both networks
both = 0
only_A = 0
only_B = 0
for comp in components1:
    has_A = any(kind2_l1[i]['network'] == 'A' for i in comp)
    has_B = any(kind2_l1[i]['network'] == 'B' for i in comp)
    if has_A and has_B:
        both += 1
    elif has_A:
        only_A += 1
    else:
        only_B += 1
print(f"Groups with both: {both}, only A: {only_A}, only B: {only_B}")

# Assign groups
groups1 = []
for comp_idx, comp in enumerate(components1):
    rep = kind2_l1[comp[0]]
    e = rep['expr'].copy()
    rep['group'] = comp_idx
    rep['scale'] = Fraction(1)
    for idx in comp[1:]:
        u = kind2_l1[idx]
        s = is_proportional(u['expr'], e)
        u['group'] = comp_idx
        u['scale'] = s
    e_mn, e_mx = compute_bounds(e)
    u_bound = max(Fraction(0), e_mx)
    groups1.append({'e': e, 'u': u_bound})
    var_bounds[f"g_1_{comp_idx}"] = (Fraction(0), u_bound)

# Now, we need to handle kind 1? We didn't assign any kind 1. But some units have min >=0; they are now kind 2. That's fine because their e expression has lower bound >=0, so g = e. The check will verify that for the first unit, the lower bound of e might be negative? Wait: if a unit has min>=0, its pre-activation is always >=0. If we make it the first unit of a group, we set e = its expr. The lower bound of e is >=0. Then u = max(0, upper bound) = upper bound. g = relu(e). Since e is always >=0, g = e. That's fine. However, if we have a unit that is always active but we put it in a group where the first unit's e has min < 0, then for that unit, its pre-activation z = s * e. But since z is always >=0, and e can be negative, that forces s * e >=0 for all x where e might be negative. That's possible only if s is such that s*e >=0 whenever e<0, which would require s <=0, but we require s>0. So an always-active unit cannot be in a group where e can be negative. Therefore, always-active units must form groups where e has min>=0 (or they are the first unit and set the e). Our grouping by proportionality will put always-active units together if they are proportional. If an always-active unit is proportional to a sometimes-negative unit, they would have been in the same component, but is that possible? If e1 = s * e2, and e2 can be negative, then e1 can be negative too, unless s=0. So an always-active unit cannot be proportional to a sometimes-negative unit with positive scale. So our connected components should separate them naturally.

Thus, our grouping is still valid and covers all non-dead units.

Now we need to propagate to layer 2 and 3, but using the same philosophy: for each unit, if max <= 0 -> kind 0; else kind 2. Then group by proportionality. This will create groups that may include always-active units as kind 2.

Let's continue.
