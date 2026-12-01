# WHY: Check the maximum possible error from ungated input in the candidate
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
n_src = 52

# Clean weights
def is_pow2(x):
    if x == 0: return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n_src):
    for j in range(n_src):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

log_s = {i: None for i in range(n_src)}
log_s[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and log_s[j2] is None:
            log_s[j2] = log_s[i] - d
            queue.append(j2)
        elif j2 == i and log_s[i2] is None:
            log_s[i2] = log_s[i] + d
            queue.append(i2)

log_s_arr = np.array([log_s[i] for i in range(n_src)])
s = 2.0 ** log_s_arr
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]

# For each unit, compute max absolute value of V_orig[:,i] * (U_orig[i] @ x + b_orig[i])
# over all allowed x: x0,x1 in {-1,1}, x2 in [-1,1] odd multiples of 1/128.
# We'll just check the extreme values of x2: -1 and 1.
# Since the expression is linear in x2, the max occurs at endpoints.
x0_vals = [-1, 1]
x1_vals = [-1, 1]
x2_vals = [-127/128, 127/128]  # approximate

max_err = np.zeros(4)
for i in range(n_src):
    if np.all(U_orig[i] == 0) and b_orig[i] == 0:
        continue
    v_i = V_orig[:, i]
    if np.all(v_i == 0):
        continue
    # max |v_i[out] * (U_i x + b_i)| over x
    max_abs_input = 0.0
    for x0 in x0_vals:
        for x1 in x1_vals:
            for x2 in x2_vals:
                x = np.array([x0, x1, x2])
                val = np.dot(U_orig[i], x) + b_orig[i]
                max_abs_input = max(max_abs_input, abs(val))
    for out in range(4):
        err = abs(v_i[out]) * max_abs_input
        if err > 1e-4:
            print(f"Unit {i:2d}, out {out}: V={v_i[out]:.6f}, max_input={max_abs_input:.6f}, error={err:.6f}")
        max_err[out] = max(max_err[out], err)

print("Max error per output:", max_err)
