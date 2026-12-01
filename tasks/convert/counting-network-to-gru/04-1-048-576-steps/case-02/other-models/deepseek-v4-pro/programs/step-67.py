# WHY: Compute dependency graph and find units that do not affect output
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Scaling factors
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
s = 2.0 ** log_s_arr

W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]

# Absorb unit 2
for j in [4, 16, 31, 36, 49]:
    b_orig[j] += W_orig[j, 2] * 2
W_orig[:, 2] = 0

# Build adjacency: unit i depends on j if W_orig[i,j] != 0
depends_on = {i: set() for i in range(n)}
for i in range(n):
    for j in range(n):
        if W_orig[i, j] != 0:
            depends_on[i].add(j)

# Also output units: those with non-zero V_orig
output_units = set()
for i in range(n):
    if np.any(V_orig[:, i] != 0):
        output_units.add(i)
print("Direct output units:", sorted(output_units))

# Backward reachability from output units
needed = set(output_units)
queue = list(output_units)
while queue:
    i = queue.pop()
    for j in depends_on.get(i, set()):
        if j not in needed:
            needed.add(j)
            queue.append(j)

print("All needed units:", sorted(needed))
print("Number of needed units:", len(needed))

# Units not needed:
unneeded = [i for i in range(n) if i not in needed and i != 2]  # exclude absorbed unit 2
print("Unneeded units (can be dropped):", unneeded)
