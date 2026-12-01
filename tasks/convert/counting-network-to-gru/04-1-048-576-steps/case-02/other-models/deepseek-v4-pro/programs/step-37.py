# WHY: Correctly compute incoming connections (sources) for each unit
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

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
s = 2.0 ** x_int
W_orig = source_W * s[None, :] / s[:, None]  # W_orig[i,j] = W_obf[i,j] * s_j / s_i

# Incoming to unit i: j such that W_orig[j,i] != 0
print("Incoming to each unit:")
for i in range(n):
    sources = []
    for j in range(n):
        if W_orig[j,i] != 0:
            sources.append((j, W_orig[j,i]))
    if sources:
        sources.sort(key=lambda x: x[0])
        print(f"  Unit {i:2d} receives from: {sources}")
    else:
        print(f"  Unit {i:2d} receives from: [] (no incoming)")

# Also print outgoing for unit 33
print("\nOutgoing from unit 33:")
for j in range(n):
    if W_orig[33,j] != 0:
        print(f"  33 -> {j}: {W_orig[33,j]}")
