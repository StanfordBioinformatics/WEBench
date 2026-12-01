# WHY: Verify that the output expressions from my certificate builder produce the same values as the actual network at a random point.
import numpy as np
from fractions import Fraction
from collections import defaultdict

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
A_W3 = to_frac(W['A_W3']); A_b3 = to_frac(W['A_b3'])
A_W4 = to_frac(W['A_W4']); A_b4 = to_frac(W['A_b4'])

B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])
B_W3 = to_frac(W['B_W3']); B_b3 = to_frac(W['B_b3'])
B_W4 = to_frac(W['B_W4']); B_b4 = to_frac(W['B_b4'])

# Random point
np.random.seed(1234)
x_float = np.random.uniform(-1, 1, 16)
x = [Fraction.from_float(v) for v in x_float]
print("x:", [float(v) for v in x[:4]])

# Actual network forward
def relu(z):
    return z if z > 0 else Fraction(0,1)

def actual_forward(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = [relu(b1[i] + sum(W1[i][j]*x[j] for j in range(16))) for i in range(256)]
    h2 = [relu(b2[i] + sum(W2[i][j]*h1[j] for j in range(256))) for i in range(256)]
    h3 = [relu(b3[i] + sum(W3[i][j]*h2[j] for j in range(256))) for i in range(256)]
    y = b4[0] + sum(W4[0][j]*h3[j] for j in range(256))
    return y, h1, h2, h3

yA_actual, h1A_actual, h2A_actual, h3A_actual = actual_forward(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)

# Now build certificate using the grader simulator (GraderSim from earlier, fixed next_gid bug)
class VarManager:
    def __init__(self):
        self.intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
        self.num_vars = 16
    def add_g(self, e_const, e_coeffs):
        L = e_const; U = e_const
        for idx, coeff in e_coeffs.items():
            iv = self.intervals[idx]
            if coeff > 0: L += coeff * iv[0]; U += coeff * iv[1]
            else: L += coeff * iv[1]; U += coeff * iv[0]
        u = max(Fraction(0,1), U)
        var_idx = self.num_vars
        self.num_vars += 1
        self.intervals.append((Fraction(0,1), u))
        return var_idx, u

var_mgr = VarManager()
next_gid = [0]

def process_layer(l, A_W, A_b, B_W, B_b, A_prev, B_prev, is_first):
    group_map = {}
    group_gvar = {}
    group_first_info = {}
    
    A_units_out = []
    B_units_out = []
    
    def process_units(net, W, b, prev_units, is_A):
        units_out = []
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            if is_first:
                for j, w in enumerate(row):
                    if w != 0: pre_coeffs[j] = w
            else:
                for j, w in enumerate(row):
                    if w == 0: continue
                    u_prev = prev_units[j]
                    pre_const += w * u_prev[0]
                    for vidx, c in u_prev[1].items():
                        if vidx in pre_coeffs:
                            pre_coeffs[vidx] = pre_coeffs[vidx] + w * c
                        else:
                            pre_coeffs[vidx] = w * c
            L = pre_const
            U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_mgr.intervals[vidx]
                if c > 0: L += c * iv[0]; U += c * iv[1]
                else: L += c * iv[1]; U += c * iv[0]
            if U <= 0:
                kind = 0; out_const = Fraction(0,1); out_coeffs = {}
            elif L >= 0:
                kind = 1; out_const = pre_const; out_coeffs = pre_coeffs.copy()
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(var_mgr.num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0: pivot_idx = idx; pivot_val = val; break
                if pivot_idx is None:
                    kind = 0; out_const = Fraction(0,1); out_coeffs = {}
                else:
                    scale = abs(pivot_val)
                    new_e = tuple(v / scale for v in vec)
                    gid = None
                    for e_existing, egid in group_map.items():
                        match = True
                        for idx in range(len(new_e)):
                            v_existing = e_existing[idx] if idx < len(e_existing) else Fraction(0,1)
                            if new_e[idx] != v_existing:
                                match = False
                                break
                        if match:
                            gid = egid
                            break
                    if gid is None:
                        gid = next_gid[0]
                        next_gid[0] += 1
                        if gid > 511: raise ValueError("Too many groups")
                        group_map[new_e] = gid
                        e_const = pre_const / scale
                        e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                        var_idx, u = var_mgr.add_g(e_const, e_coeffs)
                        group_gvar[gid] = var_idx
                        group_first_info[gid] = (e_const, e_coeffs, scale)
                    out_const = Fraction(0,1)
                    out_coeffs = {group_gvar[gid]: scale}
            units_out.append((out_const, out_coeffs))
        return units_out
    
    A_units_out = process_units('A', A_W, A_b, A_prev, True)
    B_units_out = process_units('B', B_W, B_b, B_prev, False)
    return A_units_out, B_units_out, group_first_info, group_gvar

A1_out, B1_out, gfi1, ggv1 = process_layer(0, A_W1, A_b1, B_W1, B_b1, None, None, True)
A2_out, B2_out, gfi2, ggv2 = process_layer(1, A_W2, A_b2, B_W2, B_b2, A1_out, B1_out, False)
A3_out, B3_out, gfi3, ggv3 = process_layer(2, A_W3, A_b3, B_W3, B_b3, A2_out, B2_out, False)

# Now evaluate the certificate's output expression at the actual x and actual g values.
# First, compute actual g values from the actual network's hidden layers.
# For layer 1, we need the g values. g[l,k] = relu(e[l,k]) where e is from the first unit of that group.
# We can compute g directly: for each group, its g = output of the first unit / scale (since output = scale * g).
# But we need to identify the first unit for each group. Let's use the first unit's index and scale from group_first_info.
# Actually, we need to know which unit was the first in the group. We didn't store that. But we can recompute by scanning A1_out and B1_out in order.
# Since the first unit is the first one in A then B that got assigned to that group. We can record the index and network when creating the group.

# Let's modify the process_layer to record the first unit info.
# I'll write a simpler evaluator: just compute the output expression's value by plugging in x and the actual g values computed from the original network.
# The g values for a group are relu(e) where e = z_first / s_first. We can compute z_first from the original network's pre-activation of that first unit.
# But we don't know which unit was first. However, since all units in the group have the same e, we can just pick any unit in that group, compute its z_actual from the original network, and g = relu(z_actual / scale). That should be the same for all units in the group (if the grouping is correct). Let's test this.

# We'll build a mapping from gvar to a representative unit (net, layer, index) from our certificate.
# For each group, we can pick the first unit we encounter. Since we didn't store, let's just pick the first A unit that uses that gvar. 
# Actually, we have A1_out: for each unit, out_coeffs is {gvar: scale} for kind 2. So we can find the gvar and scale.
# For a given gvar, we can pick any unit that uses it, compute its actual pre-activation z_actual, then g_actual = relu(z_actual / scale). 
# But wait: the actual pre-activation z_actual is exactly the original network's pre-activation. Since the original network is ReLU, the unit's output is relu(z_actual). Our certificate says output = scale * g. So g = output / scale = relu(z_actual) / scale. But is that equal to relu(z_actual / scale)? Yes, because scale > 0, relu(z) = scale * relu(z/scale). So g = relu(z_actual / scale). So we can compute g from z_actual and scale.

# So we can evaluate the certificate's output expression by computing the actual z for each unit, and for kind 2 units, compute g = relu(z/scale), then treat g as the variable value. Then compute y = b4 + sum w_i * (0 for kind 0, z_i for kind 1, scale_i * g_i for kind 2). This should equal the actual y if the certificate is correct.

# Let's do this for network A at the random x.

# We need the pre-activation z for each unit in each layer. We have the actual h1, h2, h3. But z is the pre-activation before ReLU. We can recompute z from x and weights.

def compute_z(W1,b1,W2,b2,W3,b3,x):
    # returns z1, z2, z3 (lists of Fractions)
    z1 = []
    for i in range(256):
        val = b1[i] + sum(W1[i][j]*x[j] for j in range(16))
        z1.append(val)
    h1 = [relu(v) for v in z1]
    z2 = []
    for i in range(256):
        val = b2[i] + sum(W2[i][j]*h1[j] for j in range(256))
        z2.append(val)
    h2 = [relu(v) for v in z2]
    z3 = []
    for i in range(256):
        val = b3[i] + sum(W3[i][j]*h2[j] for j in range(256))
        z3.append(val)
    return z1, z2, z3

z1A, z2A, z3A = compute_z(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,x)

# Now, for each layer, we have the certificate's output expressions: (out_const, out_coeffs).
# For kind 0: out = 0.
# For kind 1: out = z (exact). We can verify that our out_const + sum out_coeffs * var equals z?
# For kind 2: out = scale * g, where g = relu(z/scale).
# Let's compute the certificate's output for a given unit and compare to actual relu(z).

def eval_unit_out(l, i, z_actual, out_expr, g_values):
    # out_expr = (const, coeffs)
    const, coeffs = out_expr
    # if kind 0, coeffs empty, const 0
    # if kind 1, const + sum coeffs * var should equal z_actual. Let's check.
    # if kind 2, const=0, coeffs={gvar: scale}. We need g_value for that gvar.
    # Compute value from expression:
    val = const
    for vidx, c in coeffs.items():
        if vidx < 16:
            val += c * x[vidx]
        else:
            val += c * g_values[vidx]
    return val

# We need g_values for all gvar. We'll compute them from the actual z's and scales.
# First, build a mapping from gvar to (layer, scale, some unit index) to compute g.
# We can use the first unit we find in A or B that uses that gvar.
gvar_info = {}  # gvar -> (layer, net, idx, scale)
for l, A_out, B_out in [(0, A1_out, B1_out), (1, A2_out, B2_out), (2, A3_out, B3_out)]:
    for idx, (const, coeffs) in enumerate(A_out):
        if coeffs:
            gvar = list(coeffs.keys())[0]
            scale = list(coeffs.values())[0]
            if gvar not in gvar_info:
                gvar_info[gvar] = (l, 'A', idx, scale)
    for idx, (const, coeffs) in enumerate(B_out):
        if coeffs:
            gvar = list(coeffs.keys())[0]
            scale = list(coeffs.values())[0]
            if gvar not in gvar_info:
                gvar_info[gvar] = (l, 'B', idx, scale)

# Compute g values
g_values = {}
for gvar, (l, net, idx, scale) in gvar_info.items():
    if net == 'A':
        if l == 0: z = z1A[idx]
        elif l == 1: z = z2A[idx]
        else: z = z3A[idx]
    else:
        # need B's z's
        z1B, z2B, z3B = compute_z(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,x)
        if l == 0: z = z1B[idx]
        elif l == 1: z = z2B[idx]
        else: z = z3B[idx]
    g = relu(z / scale)
    g_values[gvar] = g

# Now evaluate y from certificate
def compute_y(W4, b4, A_out, g_values):
    y = b4[0]
    for j, w in enumerate(W4[0]):
        if w == 0: continue
        const, coeffs = A_out[j]
        y += w * const
        for vidx, c in coeffs.items():
            if vidx < 16:
                y += w * c * x[vidx]
            else:
                y += w * c * g_values[vidx]
    return y

yA_cert = compute_y(A_W4, A_b4, A3_out, g_values)
print("yA actual:", yA_actual, "=", float(yA_actual))
print("yA cert  :", yA_cert, "=", float(yA_cert))
print("Match:", yA_actual == yA_cert)
