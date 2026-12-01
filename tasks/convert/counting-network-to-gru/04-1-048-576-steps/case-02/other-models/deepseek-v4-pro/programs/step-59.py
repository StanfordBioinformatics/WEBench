# WHY: Recompute original clean network weights correctly and find max values
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Find s_i such that W_orig[i,j] = W'[i,j] * s_j / s_i are integers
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

# BFS to find s_i (as powers of 2)
log_s = {i: None for i in range(n)}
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

log_s_arr = np.array([log_s[i] for i in range(n)])
s = 2.0 ** log_s_arr  # s_i

# Clean weights
W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]
c_orig = source_c

print("Max abs W_orig:", np.max(np.abs(W_orig)))
print("Max abs U_orig:", np.max(np.abs(U_orig)))
print("Max abs b_orig:", np.max(np.abs(b_orig)))
print("Max abs V_orig:", np.max(np.abs(V_orig)))
print("Max abs c_orig:", np.max(np.abs(c_orig)))

# Also print unique values of U_orig
print("\nU_orig unique non-zero values:", np.unique(U_orig[U_orig != 0]))
print("b_orig unique non-zero values:", np.unique(b_orig[b_orig != 0]))
print("W_orig unique non-zero values:", np.unique(W_orig[W_orig != 0]))
print("V_orig unique non-zero values:", np.unique(V_orig[V_orig != 0]))
