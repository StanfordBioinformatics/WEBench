# WHY: Compute original weights and scaling factors for GRU construction
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52

# Compute s_i from power-of-two edges
def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n_src):
    for j in range(n_src):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

x = {i: None for i in range(n_src)}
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

x_int = np.array([x[i] for i in range(n_src)])
s = 2.0 ** x_int

W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]
c_orig = source_c

# Load pass 6 max states
data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state'][0]  # (4096, 52)
h_orig = states / s[None, :]
max_h_orig = np.max(np.abs(h_orig), axis=0)

print("Max original |h| for each unit:")
for i in range(n_src):
    print(f"  {i}: {max_h_orig[i]:.6f}")

# Also print V_orig max per column
print("\nV_orig max per column:")
for j in range(n_src):
    m = np.max(np.abs(V_orig[:, j]))
    if m > 0:
        print(f"  {j}: {m}")
