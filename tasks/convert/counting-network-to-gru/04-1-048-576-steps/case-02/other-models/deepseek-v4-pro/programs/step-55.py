# WHY: Compute outgoing connections (which units receive from a given unit)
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
W_orig = source_W * s[None, :] / s[:, None]

# Outgoing from unit j: i such that W_orig[i,j] != 0
print("Outgoing connections for each unit:")
for j in range(n):
    targets = []
    for i in range(n):
        if W_orig[i,j] != 0:
            targets.append((i, W_orig[i,j]))
    if targets:
        targets.sort(key=lambda x: x[0])
        print(f"  Unit {j:2d} -> {targets}")
