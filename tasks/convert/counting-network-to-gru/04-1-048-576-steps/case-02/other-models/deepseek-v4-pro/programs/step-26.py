# WHY: Recompute original parameters correctly and analyze unit functions
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Compute scaling factors s_i from power-of-two edges
def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n):
    for j in range(n):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

# Build graph
x = {i: None for i in range(n)}
x[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and x[j2] is None:
            x[j2] = x[i] - d
            queue.append(j2)
        elif j2 == i and x[i2] is None:
            x[i2] = x[i] + d
            queue.append(i2)

x_int = np.array([x[i] for i in range(n)])
s = 2.0 ** x_int  # scaling factors

# Original parameters
W_orig = source_W * s[None, :] / s[:, None]  # W_orig[i,j] = W'[i,j] * s_j / s_i
U_orig = source_U / s[:, None]  # U_orig[i] = U'[i] / s_i
b_orig = source_b / s  # b_orig[i] = b'[i] / s_i
V_orig = source_V * s[None, :]  # V_orig[:,j] = V'[:,j] * s_j
c_orig = source_c

print("s:", s)
print("\nW_orig non-zero entries:")
for i in range(n):
    for j in range(n):
        if W_orig[i,j] != 0:
            print(f"  W_orig[{i},{j}] = {W_orig[i,j]}")
print("\nU_orig non-zero:")
for i in range(n):
    if np.any(U_orig[i] != 0):
        print(f"  U_orig[{i}] = {U_orig[i]}")
print("\nb_orig non-zero:")
for i in range(n):
    if b_orig[i] != 0:
        print(f"  b_orig[{i}] = {b_orig[i]}")
print("\nV_orig non-zero:")
for i in range(4):
    for j in range(n):
        if V_orig[i,j] != 0:
            print(f"  V_orig[{i},{j}] = {V_orig[i,j]}")
print("\nc_orig:", c_orig)

# Check if any W_orig values are not "nice"
print("\nW_orig unique values:", np.unique(W_orig[W_orig != 0]))
