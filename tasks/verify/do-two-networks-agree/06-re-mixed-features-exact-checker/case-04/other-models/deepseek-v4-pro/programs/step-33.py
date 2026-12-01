# WHY: Compute the maximum possible difference |y_A - y_B| using the interval bounds of g variables.
import numpy as np
from fractions import Fraction as Frac
import math

arrays = {k: W[k] for k in W.keys()}
max_denom = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom: max_denom = d
M = max_denom

def to_int(val):
    if val == 0: return 0
    n, d = float(val).as_integer_ratio()
    return n * (M // d)

def mat_to_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_to_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1_i = mat_to_int(arrays['A_W1']); A_b1_i = vec_to_int(arrays['A_b1'])
A_W2_i = mat_to_int(arrays['A_W2']); A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3']); A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4']); A_b4_i = vec_to_int(arrays['A_b4'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3']); B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4']); B_b4_i = vec_to_int(arrays['B_b4'])

# We'll use the previously computed group_u1, group_u2, group_u3 from the last run.
# Since we can't access them, let's recompute quickly with the same logic but without grouping.
# Actually, we just need the maximum possible difference bound.
# We can compute an over-approximation of the output difference by using the fact that each hidden unit's output is between 0 and some U.
# Let's compute the layer-by-layer interval bounds for both networks, then compute the output interval for the difference.
# But the difference is not simply interval because of correlation.

# Instead, we can use the expressions we had for y_A and y_B in terms of g variables. The maximum difference given the g variable bounds is:
# max_diff = |c_A - c_B| + sum_i |a_i - b_i| + sum_k (max(0, coeff_A_gk - coeff_B_gk)*u_k + max(0, -(coeff_A_gk - coeff_B_gk))*u_k) ...
# Actually, for each g variable g in [0, u], the term (c_A - c_B) * g is bounded by max(0, diff) * u if diff > 0, or min(0, diff) * u if diff < 0? Wait: if diff = c_A - c_B, the contribution to the difference is diff * g. Since g in [0, u], the maximum of diff * g is max(0, diff * u) if diff > 0? Actually, if diff > 0, max is diff * u (at g = u). If diff < 0, max is 0 (at g = 0). So the maximum contribution is max(0, diff) * u. The minimum contribution (most negative) is min(0, diff) * u.
# So the maximum possible value of y_A - y_B is:
# const_diff + sum_i |coeff_x_i| + sum_k max(0, coeff_g_k) * u_k
# The minimum possible value (most negative) is:
# const_diff - sum_i |coeff_x_i| + sum_k min(0, coeff_g_k) * u_k

# We need the u bounds for all g variables. We can recompute the entire pipeline up to the point of computing u1, u2, u3, and also the output coefficients. But we already saw that our certificate had differences; we can use those expressions to compute the worst-case difference.

# Since we have the expressions for y_A and y_B as affine in x, g1, g2, g3, we can compute the maximum possible difference using the u bounds. Let's re-run the pipeline up to output and then compute these bounds.

# We'll do a simplified version: just propagate intervals for A and B separately, then the difference interval is [L_A - U_B, U_A - L_B]. That's a valid over-approximation.
# Let's compute that.

def interval_forward_network(Ws, bs):
    # Returns L, U for each layer pre-activation, and L_out, U_out for output.
    M = max_denom
    L1 = []; U1 = []
    for i in range(256):
        w = Ws[0][i]; b = bs[0][i]
        sum_abs = sum(abs(wj) for wj in w)
        L_int = b - sum_abs; U_int = b + sum_abs
        L1.append(Frac(L_int, M)); U1.append(Frac(U_int, M))
    # Layer 2: use relu bounds
    L2 = []; U2 = []
    for i in range(256):
        w = Ws[1][i]; b = bs[1][i]
        const = Frac(b, M)
        L_expr = const; U_expr = const
        for j in range(256):
            w_frac = Frac(w[j], M)
            if w_frac > 0:
                U_expr += w_frac * max(Frac(0,1), U1[j])
                L_expr += w_frac * 0
            elif w_frac < 0:
                U_expr += w_frac * 0
                L_expr += w_frac * max(Frac(0,1), U1[j])
        L2.append(L_expr); U2.append(U_expr)
    # Layer 3
    L3 = []; U3 = []
    for i in range(256):
        w = Ws[2][i]; b = bs[2][i]
        const = Frac(b, M)
        L_expr = const; U_expr = const
        for j in range(256):
            w_frac = Frac(w[j], M)
            if w_frac > 0:
                U_expr += w_frac * max(Frac(0,1), U2[j])
                L_expr += w_frac * 0
            elif w_frac < 0:
                U_expr += w_frac * 0
                L_expr += w_frac * max(Frac(0,1), U2[j])
        L3.append(L_expr); U3.append(U_expr)
    # Output
    w = Ws[3][0]; b = bs[3][0]
    const = Frac(b, M)
    L_out = const; U_out = const
    for j in range(256):
        w_frac = Frac(w[j], M)
        if w_frac > 0:
            U_out += w_frac * max(Frac(0,1), U3[j])
            L_out += w_frac * 0
        elif w_frac < 0:
            U_out += w_frac * 0
            L_out += w_frac * max(Frac(0,1), U3[j])
    return L_out, U_out

L_A_out, U_A_out = interval_forward_network([A_W1_i, A_W2_i, A_W3_i, A_W4_i], [A_b1_i, A_b2_i, A_b3_i, A_b4_i])
L_B_out, U_B_out = interval_forward_network([B_W1_i, B_W2_i, B_W3_i, B_W4_i], [B_b1_i, B_b2_i, B_b3_i, B_b4_i])

diff_L = L_A_out - U_B_out
diff_U = U_A_out - L_B_out
print(f"A output range: [{float(L_A_out):.6f}, {float(U_A_out):.6f}]")
print(f"B output range: [{float(L_B_out):.6f}, {float(U_B_out):.6f}]")
print(f"Diff range: [{float(diff_L):.6f}, {float(diff_U):.6f}]")
# The maximum absolute difference is max(|diff_L|, |diff_U|).
max_abs_diff = max(abs(diff_L), abs(diff_U))
print(f"Max possible |diff| by interval: {float(max_abs_diff):.6f}")
if max_abs_diff > 1:
    print("There might exist a point with |diff| > 1.")
else:
    print("Interval bound <= 1, but could be tight; need more precise check.")
