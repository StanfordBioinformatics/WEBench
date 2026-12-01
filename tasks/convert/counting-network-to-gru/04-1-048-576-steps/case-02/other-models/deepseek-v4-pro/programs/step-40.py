# WHY: Check for duplicate units in the unscaled source network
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
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]

# Check for identical rows in W_orig combined with U_orig and b_orig
# We need to compare the full incoming pattern: for each unit i, the vector of incoming weights from all other units.
# Actually, the incoming pattern is W_orig[i, :] (row i of W_orig), which are the weights from other units to i.
# Also the input weights U_orig[i, :] and bias b_orig[i].
# Let's form a matrix of shape (n, n + 3 + 1) for each unit's incoming characteristics.
features = np.concatenate([W_orig, U_orig, b_orig[:, None]], axis=1)
print("Features shape:", features.shape)

# Find units with identical rows
tolerance = 1e-10
for i in range(n):
    for j in range(i+1, n):
        if np.allclose(features[i], features[j], atol=tolerance):
            print(f"Units {i} and {j} have identical incoming features!")
            print(f"  W row {i}: {W_orig[i]}")
            print(f"  W row {j}: {W_orig[j]}")
            print(f"  U {i}: {U_orig[i]}, U {j}: {U_orig[j]}")
            print(f"  b {i}: {b_orig[i]}, b {j}: {b_orig[j]}")

# Also check if any unit has all-zero incoming and zero U, b (would be constant 0)
print("\nUnits with all-zero incoming, U, b:")
for i in range(n):
    if np.allclose(W_orig[i], 0) and np.allclose(U_orig[i], 0) and np.allclose(b_orig[i], 0):
        print(f"  Unit {i} is always zero")
