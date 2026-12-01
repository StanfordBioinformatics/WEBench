# WHY: Debug MILP feasibility by solving LP (relaxing integrality) for a small random objective.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

n_in = 16
n1, n2, n3 = 256, 256, 256

abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M1 = np.maximum(0, z1_high) + 1.0
h1_high = np.maximum(0, z1_high)

pos_W2 = np.maximum(0, A_W2)
neg_W2 = np.minimum(0, A_W2)
z2_high = A_b2 + pos_W2 @ h1_high
z2_low = A_b2 + neg_W2 @ h1_high
M2 = np.maximum(0, z2_high) + 1.0
h2_high = np.maximum(0, z2_high)

pos_W3 = np.maximum(0, A_W3)
neg_W3 = np.minimum(0, A_W3)
z3_high = A_b3 + pos_W3 @ h2_high
z3_low = A_b3 + neg_W3 @ h2_high
M3 = np.maximum(0, z3_high) + 1.0
h3_high = np.maximum(0, z3_high)

# Variables: continuous only (no binaries), just x, z1, h1, z2, h2, z3, h3.
# But ReLU needs binary; we can't relax and expect correctness. We'll just test if the linear constraints without ReLU exactness are feasible.
# We'll set up variables: x (16), z1 (256), h1 (256), z2 (256), h2 (256), z3 (256), h3 (256).
n_cont = 16 + 6*256
# We'll treat h as independent but with bounds [0, h_high] and also require h >= z, h >= 0. That's relaxation (no binary needed).
# We'll check feasibility of the linear system with these relaxed ReLU constraints.

lb = np.zeros(n_cont)
ub = np.zeros(n_cont)
lb[:16] = -1.0; ub[:16] = 1.0
for j in range(n1):
    lb[16 + j] = z1_low[j]; ub[16 + j] = z1_high[j]
    lb[16 + 256 + j] = 0.0; ub[16 + 256 + j] = h1_high[j]
for j in range(n2):
    lb[16 + 512 + j] = z2_low[j]; ub[16 + 512 + j] = z2_high[j]
    lb[16 + 768 + j] = 0.0; ub[16 + 768 + j] = h2_high[j]
for j in range(n3):
    lb[16 + 1024 + j] = z3_low[j]; ub[16 + 1024 + j] = z3_high[j]
    lb[16 + 1280 + j] = 0.0; ub[16 + 1280 + j] = h3_high[j]

# Equality constraints
A_eq_rows = []
b_eq_vals = []
# z1 = W1 x + b1
for j in range(n1):
    row = np.zeros(n_cont)
    row[16 + j] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(A_b1[j])
# z2 = W2 h1 + b2
for j in range(n2):
    row = np.zeros(n_cont)
    row[16 + 512 + j] = 1.0
    for k in range(n1): row[16 + 256 + k] = -A_W2[j, k]
    A_eq_rows.append(row); b_eq_vals.append(A_b2[j])
# z3 = W3 h2 + b3
for j in range(n3):
    row = np.zeros(n_cont)
    row[16 + 1024 + j] = 1.0
    for k in range(n2): row[16 + 768 + k] = -A_W3[j, k]
    A_eq_rows.append(row); b_eq_vals.append(A_b3[j])

A_eq = np.array(A_eq_rows)
b_eq = np.array(b_eq_vals)

# Inequality constraints: h >= z, h >= 0 (already bounds)
A_ub_rows = []
b_ub_vals = []
for j in range(n1):
    row = np.zeros(n_cont)
    row[16 + 256 + j] = 1.0
    row[16 + j] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
for j in range(n2):
    row = np.zeros(n_cont)
    row[16 + 768 + j] = 1.0
    row[16 + 512 + j] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
for j in range(n3):
    row = np.zeros(n_cont)
    row[16 + 1280 + j] = 1.0
    row[16 + 1024 + j] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)

A_ub = np.array(A_ub_rows)
b_ub = np.array(b_ub_vals)

# Objective: zero (just find feasible)
c = np.zeros(n_cont)
print("Solving feasibility LP...")
start = time.time()
res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(lb, ub), method='highs')
print("Status:", res.status, "message:", res.message)
if res.success:
    print("Feasible solution found.")
else:
    print("Infeasible.")
print(f"Time: {time.time() - start:.2f}s")
