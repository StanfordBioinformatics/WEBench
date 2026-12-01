# WHY: Validate certificate builder by evaluating output at a random point using actual g values.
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

# Random point
np.random.seed(42)
x_float = np.random.uniform(-1, 1, 16)
x = [Fraction.from_float(v) for v in x_float]

# Actual network
def relu(z):
    return z if z > 0 else Fraction(0,1)
def actual_forward(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = [relu(b1[i] + sum(W1[i][j]*x[j] for j in range(16))) for i in range(256)]
    h2 = [relu(b2[i] + sum(W2[i][j]*h1[j] for j in range(256))) for i in range(256)]
    h3 = [relu(b3[i] + sum(W3[i][j]*h2[j] for j in range(256))) for i in range(256)]
    y = b4[0] + sum(W4[0][j]*h3[j] for j in range(256))
    return y, h1, h2, h3

y_act, h1_act, h2_act, h3_act = actual_forward(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)
print("Actual y:", float(y_act))

# Build certificate for A only (ignore B for this test)
var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

def process_layer_A(l, W, b, prev_out, is_first):
    global num_vars
    group_map = {}
    group_gvar = {}
    group_first_scale = {}
    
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
                u_const, u_coeffs = prev_out[j]
                pre_const += w * u_const
                for vidx, c in u_coeffs.items():
                    if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
                    else: pre_coeffs[vidx] = w * c
        L = pre_const; U = pre_const
        for vidx, c in pre_coeffs.items():
            iv = var_intervals[vidx]
            if c > 0: L += c * iv[0]; U += c * iv[1]
            else: L += c * iv[1]; U += c * iv[0]
        if U <= 0:
            kind = 0; out_const = Fraction(0,1); out_coeffs = {}
            scale = Fraction(1,1); group = -1
        elif L >= 0:
            kind = 1; out_const = pre_const; out_coeffs = pre_coeffs.copy()
            scale = Fraction(1,1); group = -1
        else:
            kind = 2
            vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
            pivot_idx = None; pivot_val = None
            for idx, val in enumerate(vec):
                if val != 0: pivot_idx = idx; pivot_val = val; break
            if pivot_idx is None:
                kind = 0; out_const = Fraction(0,1); out_coeffs = {}
                scale = Fraction(1,1); group = -1
            else:
                scale = abs(pivot_val)
                e_tuple = tuple(v / scale for v in vec)
                if e_tuple not in group_map:
                    gid = len(group_map)
                    group_map[e_tuple] = gid
                    # compute upper bound of e
                    e_const = pre_const / scale
                    e_coeffs = {}
                    U_e = e_const
                    for v, c in pre_coeffs.items():
                        coeff = c / scale
                        if coeff != 0:
                            e_coeffs[v] = coeff
                            iv = var_intervals[v]
                            if coeff > 0: U_e += coeff * iv[1]
                            else: U_e += coeff * iv[0]
                    u = max(Fraction(0,1), U_e)
                    gvar = num_vars
                    num_vars += 1
                    var_intervals.append((Fraction(0,1), u))
                    group_gvar[gid] = gvar
                    group_first_scale[gid] = scale
                else:
                    gid = group_map[e_tuple]
                group = gid
                out_const = Fraction(0,1)
                out_coeffs = {group_gvar[gid]: scale}
        units_out.append((out_const, out_coeffs))
    return units_out, group_first_scale, group_gvar

A1_out, gfs1, ggv1 = process_layer_A(0, A_W1, A_b1, None, True)
A2_out, gfs2, ggv2 = process_layer_A(1, A_W2, A_b2, A1_out, False)
A3_out, gfs3, ggv3 = process_layer_A(2, A_W3, A_b3, A2_out, False)

# Now evaluate the certificate's final expression at x using actual g values.
# Compute actual g values from actual network:
# For each layer 1 group, g = relu(z_first / scale_first). We need the first unit's z and scale.
# We don't know which unit was first. But we can just pick any unit in the group, say the one with smallest index in A.
# Let's build a mapping from gvar to (layer, A_index, scale) by scanning A1_out, A2_out, A3_out.
gvar_info = {}
for l, out_list in [(0, A1_out), (1, A2_out), (2, A3_out)]:
    for i, (const, coeffs) in enumerate(out_list):
        if coeffs:
            gvar = list(coeffs.keys())[0]
            scale = list(coeffs.values())[0]
            if gvar not in gvar_info:
                gvar_info[gvar] = (l, i, scale)

# Compute actual z for each layer A unit
z1_act = [A_b1[i] + sum(A_W1[i][j]*x[j] for j in range(16)) for i in range(256)]
z2_act = [A_b2[i] + sum(A_W2[i][j]*h1_act[j] for j in range(256)) for i in range(256)]
z3_act = [A_b3[i] + sum(A_W3[i][j]*h2_act[j] for j in range(256)) for i in range(256)]

g_values = {}
for gvar, (l, i, scale) in gvar_info.items():
    if l == 0: z = z1_act[i]
    elif l == 1: z = z2_act[i]
    else: z = z3_act[i]
    g = relu(z / scale)
    g_values[gvar] = g

# Evaluate y from certificate expression
def eval_y(W4, b4, out_list, x, g_values):
    y = b4[0]
    for i, w in enumerate(W4[0]):
        if w == 0: continue
        const, coeffs = out_list[i]
        y += w * const
        for vidx, c in coeffs.items():
            if vidx < 16:
                y += w * c * x[vidx]
            else:
                y += w * c * g_values[vidx]
    return y

y_cert = eval_y(A_W4, A_b4, A3_out, x, g_values)
print("Cert y:", float(y_cert))
print("Match:", y_act == y_cert)
