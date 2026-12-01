# WHY: Test feasibility of the linear system (equalities only) for layer 1 and 2.
import numpy as np
from scipy.optimize import linprog

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
n1, n2 = 256, 256
n_in = 16

abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
h1_high = np.maximum(0, z1_high)

pos_W2 = np.maximum(0, A_W2); neg_W2 = np.minimum(0, A_W2)
z2_high = A_b2 + pos_W2 @ h1_high
z2_low = A_b2 + neg_W2 @ h1_high

# Variables: x (16), z1 (256), h1 (256), z2 (256)
n_vars = 16 + 256 + 256 + 256
# Bounds
bounds = []
for i in range(16): bounds.append((-1.0, 1.0))
for j in range(n1): bounds.append((float(z1_low[j]), float(z1_high[j])))
for j in range(n1): bounds.append((0.0, float(h1_high[j])))
for j in range(n2): bounds.append((float(z2_low[j]), float(z2_high[j])))

# Equality constraints
A_eq_rows = []
b_eq_vals = []
# z1 = W1 x + b1
for j in range(n1):
    row = np.zeros(n_vars)
    row[16 + j] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b1[j]))
# z2 = W2 h1 + b2
for j in range(n2):
    row = np.zeros(n_vars)
    row[16 + 256 + j] = 1.0
    for k in range(n1): row[16 + k] = -A_W2[j, k]  # h1 is at 16 + k? Wait: x(16), z1(256), h1(256) -> h1 starts at 16+256 = 272. So row[272 + k] = -W2[j,k].
    A_eq_rows.append(row); b_eq_vals.append(float(A_b2[j]))

A_eq = np.array(A_eq_rows)
b_eq = np.array(b_eq_vals)

c = np.zeros(n_vars)
print("Solving feasibility LP (no ReLU constraints)...")
res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("Status:", res.status, "message:", res.message)
print("Success:", res.success)
if not res.success:
    # Try to find a feasible point by solving with different method?
    pass
