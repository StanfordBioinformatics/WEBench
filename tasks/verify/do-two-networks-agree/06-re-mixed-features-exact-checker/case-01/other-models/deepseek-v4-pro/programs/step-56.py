# WHY: Build and solve full MILP for the difference y_A - y_B using group variables.
import numpy as np
from scipy.sparse import csr_matrix, vstack, hstack
from scipy.optimize import milp, LinearConstraint
from fractions import Fraction
import time

# Load weights
A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

# AffExpr class and helpers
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

# Build layer 1 groups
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
            groups1.append({'e': e, 'u': u, 'units': [unit]})
        else:
            groups1[unit['group']]['units'].append(unit)

for g_idx, group in enumerate(groups1):
    var_bounds[f"g_1_{g_idx}"] = (Fraction(0), group['u'])

# Now we have groups1 with e expressions and u bounds.

# Layer 2
layer_units_A2 = []; layer_units_B2 = []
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
            groups2.append({'e': e, 'u': u, 'units': [unit]})
        else:
            groups2[unit['group']]['units'].append(unit)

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
                matched = True
                break
        if not matched:
            new_idx = len(groups3)
            e = unit['expr'].copy()
            unit['group'] = new_idx
            unit['scale'] = Fraction(1)
            e_mn, e_mx = compute_bounds(e)
            u = max(Fraction(0), e_mx)
            groups3.append({'e': e, 'u': u, 'units': [unit]})
        else:
            groups3[unit['group']]['units'].append(unit)

for g_idx, group in enumerate(groups3):
    var_bounds[f"g_3_{g_idx}"] = (Fraction(0), group['u'])

# Output expressions
y_A_expr = build_expr(A_W4[0], A_b4[0], layer_units_A3, 3)
y_B_expr = build_expr(B_W4[0], B_b4[0], layer_units_B3, 3)

# Now we have all groups and their e expressions. Let's build the MILP.
# Variables ordering:
# x[0..15] (16)
# for each group k in layer 1: e1_k, g1_k (2*N1)
# layer 2: e2_k, g2_k (2*N2)
# layer 3: e3_k, g3_k (2*N3)
# delta for each group (binary): N1 + N2 + N3

N1 = len(groups1)
N2 = len(groups2)
N3 = len(groups3)
total_groups = N1 + N2 + N3
n_x = 16
n_cont = n_x + 2 * total_groups  # x, e, g for each group
n_bin = total_groups
n_total = n_cont + n_bin

# Index mapping: 
# x: 0..15
# for k in range(N1): e1_k at n_x + k, g1_k at n_x + N1 + k
# for k in range(N2): e2_k at n_x + 2*N1 + k, g2_k at n_x + 2*N1 + N2 + k
# for k in range(N3): e3_k at n_x + 2*(N1+N2) + k, g3_k at n_x + 2*(N1+N2) + N3 + k
# delta: after all cont, in same order as groups: delta1_k at n_cont + k, etc.

def get_e_idx(layer, k):
    # layer 1..3, k index within layer
    if layer == 1:
        return n_x + k
    elif layer == 2:
        return n_x + 2*N1 + k
    else:
        return n_x + 2*(N1+N2) + k

def get_g_idx(layer, k):
    if layer == 1:
        return n_x + N1 + k
    elif layer == 2:
        return n_x + 2*N1 + N2 + k
    else:
        return n_x + 2*(N1+N2) + N3 + k

def get_delta_idx(layer, k):
    if layer == 1:
        return n_cont + k
    elif layer == 2:
        return n_cont + N1 + k
    else:
        return n_cont + N1 + N2 + k

# Bounds
lb = np.zeros(n_total)
ub = np.zeros(n_total)

# x bounds
lb[:n_x] = -1.0
ub[:n_x] = 1.0

# For e and g, we'll set bounds based on the interval bounds we computed.
# e_k: bounds L_k, U_k from groups[]. We'll compute them from the group's e expression using current var_bounds (which are loose).
# g_k: bounds [0, u_k] where u_k is group['u'].

# Store L and U for each group
L_bounds = []
U_bounds = []
for groups in [groups1, groups2, groups3]:
    for group in groups:
        mn, mx = compute_bounds(group['e'])  # these use current var_bounds (loose)
        L_bounds.append(float(mn))
        U_bounds.append(float(mx))

# Set bounds for e and g
for layer, groups in enumerate([groups1, groups2, groups3], start=1):
    for k, group in enumerate(groups):
        idx_e = get_e_idx(layer, k)
        idx_g = get_g_idx(layer, k)
        # e bounds
        lb[idx_e] = L_bounds[len(L_bounds) - len(groups) + k]  # not correct indexing; we'll recompute separately.
# Actually, let's rebuild L_bounds correctly.
L_bounds = []
U_bounds = []
for groups in [groups1, groups2, groups3]:
    for group in groups:
        mn, mx = compute_bounds(group['e'])
        L_bounds.append(float(mn))
        U_bounds.append(float(mx))

for layer, groups in enumerate([groups1, groups2, groups3], start=1):
    for k, group in enumerate(groups):
        idx_e = get_e_idx(layer, k)
        idx_g = get_g_idx(layer, k)
        lb[idx_e] = L_bounds.pop(0)  # but we need to preserve order; better use index.
        ub[idx_e] = U_bounds.pop(0)
        lb[idx_g] = 0.0
        ub[idx_g] = float(group['u'])

# delta bounds
lb[n_cont:] = 0.0
ub[n_cont:] = 1.0

# Integrality
integrality = np.zeros(n_total, dtype=int)
integrality[n_cont:] = 1

# Build constraints.
# We'll build A_eq and b_eq for the defining equations of e_k.
# For each group k, we have: e_k - (affine expr in x and previous g's) = const.
# We'll create a row for each group.
eq_rows = []
eq_rhs = []
# We need to know the previous g's indices. We'll use the group's e expression which has coeffs for x_vars and g_1_*, g_2_*.
# We'll map variable names to indices.
var_to_idx = {}
for i in range(16):
    var_to_idx[f'x_{i}'] = i
for layer in [1,2,3]:
    for k in range([N1,N2,N3][layer-1]):
        var_to_idx[f'g_{layer}_{k}'] = get_g_idx(layer, k)

# Also we need to include e_k itself: coefficient 1.
for layer, groups in enumerate([groups1, groups2, groups3], start=1):
    for k, group in enumerate(groups):
        expr = group['e']
        row = np.zeros(n_total)
        row[get_e_idx(layer, k)] = 1.0  # e_k
        # add coeffs for variables in expr
        for v, c in expr.coeffs.items():
            if v in var_to_idx:
                row[var_to_idx[v]] += float(c)
            else:
                # v might be g of previous layer; should be in var_to_idx
                pass
        eq_rows.append(row)
        eq_rhs.append(float(expr.const))

A_eq = csr_matrix(eq_rows)
b_eq = np.array(eq_rhs)

# Now inequality constraints for ReLU for each group:
# g >= e -> e - g <= 0
# g >= 0 (already in bounds)
# g <= e - L*(1 - delta) -> g - e - L*delta <= -L
# g <= U*delta -> g - U*delta <= 0

ineq_rows = []
ineq_rhs = []
L_idx = 0
for layer, groups in enumerate([groups1, groups2, groups3], start=1):
    for k, group in enumerate(groups):
        idx_e = get_e_idx(layer, k)
        idx_g = get_g_idx(layer, k)
        idx_d = get_delta_idx(layer, k)
        L = L_bounds[L_idx]
        U = U_bounds[L_idx]
        L_idx += 1
        # e - g <= 0
        row1 = np.zeros(n_total)
        row1[idx_e] = 1.0
        row1[idx_g] = -1.0
        ineq_rows.append(row1)
        ineq_rhs.append(0.0)
        # g - e - L*delta <= -L
        row2 = np.zeros(n_total)
        row2[idx_g] = 1.0
        row2[idx_e] = -1.0
        row2[idx_d] = -L
        ineq_rows.append(row2)
        ineq_rhs.append(-L)
        # g - U*delta <= 0
        row3 = np.zeros(n_total)
        row3[idx_g] = 1.0
        row3[idx_d] = -U
        ineq_rows.append(row3)
        ineq_rhs.append(0.0)

A_ub = csr_matrix(ineq_rows)
b_ub = np.array(ineq_rhs)

# Objective: maximize y_A - y_B. y_A and y_B are linear expressions in x and g's.
# We'll compute the coefficients for each variable from y_A_expr and y_B_expr.
c = np.zeros(n_total)
# y_A coefficients:
for v, coeff in y_A_expr.coeffs.items():
    if v in var_to_idx:
        c[var_to_idx[v]] += float(coeff)
    elif v.startswith('x_'):
        c[var_to_idx[v]] += float(coeff)
# y_B coefficients: subtract
for v, coeff in y_B_expr.coeffs.items():
    if v in var_to_idx:
        c[var_to_idx[v]] -= float(coeff)
    elif v.startswith('x_'):
        c[var_to_idx[v]] -= float(coeff)
# constant difference not needed for optimization.

# We'll maximize diff, so minimize -c.
# Also add constant diff to the result later.
const_diff = float(y_A_expr.const - y_B_expr.const)

print(f"Total variables: {n_total}, binary: {n_bin}")
print("Building constraints done. Solving MILP...")
start = time.time()
res = milp(c=-c, constraints=[LinearConstraint(A_eq, b_eq, b_eq),
                               LinearConstraint(A_ub, -np.inf, b_ub)],
           bounds=(lb, ub), integrality=integrality,
           options={'time_limit': 300})  # 5 minutes
print("Status:", res.status, "message:", res.message)
if res.success:
    diff_max = -res.fun + const_diff
    print(f"Max diff = {diff_max}")
    x_opt = res.x[:16]
    print("x_opt:", x_opt)
else:
    print("MILP did not find optimal solution.")
print(f"Time: {time.time() - start:.2f}s")
