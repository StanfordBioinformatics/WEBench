# WHY: Build and analyze the graph structure of original W
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Compute original W after scaling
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
t = 2.0 ** x_int

W_orig = np.zeros_like(source_W)
for i in range(n):
    for j in range(n):
        if source_W[i,j] != 0:
            W_orig[i,j] = source_W[i,j] * t[j] / t[i]

# Build adjacency list
adj = {i: [] for i in range(n)}
for i in range(n):
    for j in range(n):
        if W_orig[i,j] != 0:
            adj[i].append((j, W_orig[i,j]))

# Print edges by source unit
print("Edges grouped by source unit:")
for i in range(n):
    if adj[i]:
        targets = [(j, w) for j, w in adj[i]]
        # sort by target
        targets.sort(key=lambda x: x[0])
        print(f"  Unit {i:2d} -> {targets}")

# Also check U_orig and b_orig
U_orig = source_U * t[:, None]
b_orig = source_b * t
V_orig = source_V / t[None, :]

# Print non-zero U_orig
print("\nU_orig non-zero:")
for i in range(n):
    if np.any(U_orig[i] != 0):
        print(f"  Unit {i:2d}: U = {U_orig[i]}")

# Print non-zero b_orig
print("\nb_orig non-zero:")
for i in range(n):
    if b_orig[i] != 0:
        print(f"  Unit {i:2d}: b = {b_orig[i]}")

# Print non-zero V_orig
print("\nV_orig non-zero:")
for i in range(4):
    for j in range(n):
        if V_orig[i,j] != 0:
            print(f"  V_orig[{i},{j}] = {V_orig[i,j]}")
