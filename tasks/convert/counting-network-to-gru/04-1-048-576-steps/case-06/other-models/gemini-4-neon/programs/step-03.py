# WHY: Compute exact power-of-two rescaling for all 42 hidden units and display the canonical source equations for every module.
import numpy as np
from fractions import Fraction

W_mat, U_mat, b_vec, V_mat, c_vec = W["W"], W["U"], W["b"], W["V"], W["c"]
n = W_mat.shape[0]

def fstr(x):
    f = Fraction(x).limit_denominator(1024)
    assert abs(float(f) - x) < 1e-12, f"Non-dyadic value {x}"
    return str(f)

# Let's determine exact power-of-2 scales s[i] such that canonical u_i = h_i / s[i]
# Wait: h_i = s[i] * u_i, so u_i = relu( sum_j (W[i,j]*s[j]/s[i]) u_j + (U[i]/s[i]) x + b[i]/s[i] )
# and y = sum_i (V[:, i] * s[i]) u_i + c.
s = np.ones(n)

# 1. h[12] = relu(0.0625) -> u_12 = 1 -> s[12] = 1/16
s[12] = 1/16
# 2. h[21] = relu(-8*h[12] + 0.5) -> u_21 = relu(-u_12 + 1) -> s[21] = 0.5
s[21] = 0.5
# 3. Delay line:
# h[34] = relu(4*x[2]) -> s[34] = 4
# h[26] = relu(-8*x[2]) -> s[26] = 8
# h[6] = relu(0.5*h[34]) = 2*u_34 -> s[6] = 2
# h[31] = relu(0.5*h[26]) = 4*u_26 -> s[31] = 4
# h[3] = relu(4*h[6]) = 8*u_6 -> s[3] = 8
# h[2] = relu(1*h[31]) = 4*u_31 -> s[2] = 4
s[34] = 4
s[26] = 8
s[6] = 2
s[31] = 4
s[3] = 8
s[2] = 4

# 4. Automaton (16 units): U[i, 0] is +/- 0.5 * s[i], so s[i] = 2 * |U[i, 0]|
auto_units = [1, 5, 9, 10, 11, 14, 17, 18, 22, 23, 29, 33, 35, 37, 38, 40]
for i in auto_units:
    s[i] = 2 * abs(U_mat[i, 0])

# 5. Counter 1: h[32], h[41]: check incoming weights from automaton
# For h[32]: 128*h[1] = 128 * s[1] * u_1. s[1] = 2*0.03125 = 1/16 -> 128/16 = 8!
# So s[32] = 8, s[41] = 8
s[32] = 8
s[41] = 8

# 6. Counter 2: h[8], h[16]: incoming 0.5*h[32] = 4*u_32 -> s[8] = 4, s[16] = 4
s[8] = 4
s[16] = 4

# 7. Remaining units: determine s[i] from their incoming weights from known units
# SCC 17, 19: h[7], h[28] (load gates for reg 1, driven by is_step1 = u_21 and x[2] = u_34/u_26)
# h[7] = relu(0.5*h[21] + 0.03125*h[26] - 0.25) = relu(0.25*u_21 + 0.25*u_26 - 0.25) -> s[7] = 0.25
# h[28] = relu(4*h[21] + 0.5*h[34] - 2) = relu(2*u_21 + 2*u_34 - 2) -> s[28] = 2
s[7] = 0.25
s[28] = 2

# SCC 16, 18: h[27], h[24] (reg 1 pos/neg)
# h[27] = relu(4*h[7] - 2*h[21] + h[27]) = relu(1*u_7 - 1*u_21 + h[27]) -> s[27] = 1
# h[24] = relu(-32*h[21] + h[24] + 8*h[28]) = relu(-16*u_21 + h[24] + 16*u_28) -> s[24] = 16
s[27] = 1
s[24] = 16

# SCC 8, 10: h[25], h[39] (load gates for reg 2, driven by u_32 and x_{t-1}[2])
# h[25] = relu(4*h[6] + 1*h[32] - 8) = relu(8*u_6 + 8*u_32 - 8) -> s[25] = 8
# h[39] = relu(2*h[31] + 1*h[32] - 8) = relu(8*u_31 + 8*u_32 - 8) -> s[39] = 8
s[25] = 8
s[39] = 8

# SCC 0, 9: h[0], h[36] (reg 2)
# h[0] = relu(h[0] + 0.0625*h[25] - 0.0625*h[32]) = relu(h[0] + 0.5*u_25 - 0.5*u_32) -> s[0] = 0.5
# h[36] = relu(-0.5*h[32] + h[36] + 0.5*h[39]) = relu(-4*u_32 + h[36] + 4*u_39) -> s[36] = 4
s[0] = 0.5
s[36] = 4

# SCC 5, 6: h[19], h[30] (load gates for reg 3, driven by u_8 and x_{t-1}[2])
# h[19] = relu(4*h[8] + 4*h[31] - 16) = relu(16*u_8 + 16*u_31 - 16) -> s[19] = 16
# h[30] = relu(8*h[6] + 4*h[8] - 16) = relu(16*u_6 + 16*u_8 - 16) -> s[30] = 16
s[19] = 16
s[30] = 16

# SCC 4, 3: h[20], h[15] (reg 3)
# h[20] = relu(-0.25*h[8] + 0.0625*h[19] + h[20]) = relu(-1*u_8 + 1*u_19 + h[20]) -> s[20] = 1
# h[15] = relu(-0.0625*h[8] + h[15] + 0.015625*h[30]) = relu(-0.25*u_8 + h[15] + 0.25*u_30) -> s[15] = 0.25
s[20] = 1
s[15] = 0.25

# SCC 2, 1: h[13], h[4] (gated readout!)
# h[13] = relu(8*h[1] + 0.125*h[2] + 0.0625*h[10] + 2*h[22] + 0.03125*h[23] - 0.5)
# Check: 8*s[1]=0.5, 0.125*s[2]=0.5, 0.0625*s[10]=0.5, 2*s[22]=0.5, 0.03125*s[23]=0.5 -> s[13] = 0.5!
# h[4] = relu(8*h[1] + 0.0625*h[3] + 0.0625*h[10] + 2*h[22] + 0.03125*h[23] - 0.5) -> s[4] = 0.5!
s[13] = 0.5
s[4] = 0.5

# Verify every s[i] is an exact power of 2
for i in range(n):
    k = np.log2(s[i])
    assert abs(k - round(k)) < 1e-12, f"s[{i}]={s[i]} not power of 2"

# Compute canonical matrices
W_c = (W_mat * s[None, :]) / s[:, None]
U_c = U_mat / s[:, None]
b_c = b_vec / s
V_c = V_mat * s[None, :]

# Check all entries are clean fractions!
print("Canonical W_c, U_c, b_c, V_c:")
for i in range(n):
    in_edges = [(j, fstr(W_c[i, j])) for j in range(n) if W_c[i, j] != 0]
    u_str = ", ".join(f"{fstr(U_c[i, k])}*x[{k}]" for k in range(3) if U_c[i, k] != 0)
    w_str = ", ".join(f"{w}*u[{j}]" for j, w in in_edges)
    v_str = ", ".join(f"y[{k}]+={fstr(V_c[k, i])}*u[{i}]" for k in range(4) if V_c[k, i] != 0)
    print(f"u[{i:2d}] (s={fstr(s[i]):>5s}) = relu( {w_str} | U: {u_str} | b: {fstr(b_c[i])} )")
    if v_str:
        print(f"                -> {v_str}")
