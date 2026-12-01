# WHY: Formulate MILP to check if an A-only layer 2 unit is always dead (max pre-activation <= 0).
import numpy as np
from scipy.optimize import milp, LinearConstraint
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']

# First, compute interval bounds for z1 to get M values.
abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M = np.maximum(0, z1_high) + 1.0  # M_j for each layer 1 unit

# We'll set up variables: [x (16), z1 (256), h1 (256), delta (256)].
# Total continuous: 16+256+256 = 528, binary: 256.
n_x = 16
n_units = 256
n_cont = n_x + 2 * n_units  # x, z1, h1
n_bin = n_units
n_total = n_cont + n_bin

# Bounds for variables:
lb = np.zeros(n_total)
ub = np.zeros(n_total)

# x: bounds -1 to 1
lb[:n_x] = -1.0
ub[:n_x] = 1.0
# z1: free? Actually we can set bounds to z1_low, z1_high (they are exact interval bounds, so safe)
lb[n_x:n_x+n_units] = z1_low
ub[n_x:n_x+n_units] = z1_high
# h1: >= 0, and <= max(0, z1_high) which is h1_high = max(0, z1_high)
h1_high = np.maximum(0, z1_high)
lb[n_x+n_units:n_x+2*n_units] = 0.0
ub[n_x+n_units:n_x+2*n_units] = h1_high
# delta: binary 0/1
lb[n_cont:] = 0.0
ub[n_cont:] = 1.0

# Integrality: last n_bin variables are binary
integrality = np.zeros(n_total, dtype=int)
integrality[n_cont:] = 1  # binary

# Constraints: we will use LinearConstraint objects.
# We'll build sparse matrices? Scipy's milp accepts list of LinearConstraint.
# Let's build A_ub and b_ub, A_eq and b_eq.

# Equality constraints: z1_j - sum_i W1[j,i] x_i = b1[j]
# For each j: z1_j - sum_i W1[j,i] x_i = b1[j]
# We'll build A_eq as a list of lists.
A_eq_rows = []
b_eq_vals = []
for j in range(n_units):
    row = np.zeros(n_total)
    row[n_x + j] = 1.0  # z1_j
    # x_i coefficients
    for i in range(16):
        row[i] = -A_W1[j, i]
    # no h1 or delta
    A_eq_rows.append(row)
    b_eq_vals.append(A_b1[j])
A_eq = np.array(A_eq_rows)
b_eq = np.array(b_eq_vals)

# Inequality constraints for ReLU:
# h1_j >= z1_j  -> z1_j - h1_j <= 0
# h1_j >= 0 already in bounds.
# h1_j <= z1_j + M_j * (1 - delta_j)  -> h1_j - z1_j + M_j * delta_j <= M_j
# h1_j <= M_j * delta_j  -> h1_j - M_j * delta_j <= 0

A_ub_rows = []
b_ub_vals = []

# z1_j - h1_j <= 0
for j in range(n_units):
    row = np.zeros(n_total)
    row[n_x + j] = 1.0   # z1_j
    row[n_x + n_units + j] = -1.0  # -h1_j
    A_ub_rows.append(row)
    b_ub_vals.append(0.0)

# h1_j - z1_j + M_j * delta_j <= M_j
for j in range(n_units):
    row = np.zeros(n_total)
    row[n_x + j] = -1.0  # -z1_j
    row[n_x + n_units + j] = 1.0  # h1_j
    row[n_cont + j] = M[j]  # M_j * delta_j
    A_ub_rows.append(row)
    b_ub_vals.append(M[j])

# h1_j - M_j * delta_j <= 0
for j in range(n_units):
    row = np.zeros(n_total)
    row[n_x + n_units + j] = 1.0  # h1_j
    row[n_cont + j] = -M[j]  # -M_j * delta_j
    A_ub_rows.append(row)
    b_ub_vals.append(0.0)

A_ub = np.array(A_ub_rows)
b_ub = np.array(b_ub_vals)

# Objective: maximize z2_i for a specific layer 2 unit.
# We'll test unit i = 3 (A-only group 2).
i_test = 3
c = np.zeros(n_total)
# z2_i = sum_j W2[i,j] * h1_j + b2[i]. So objective coefficients for h1_j are W2[i,j].
for j in range(n_units):
    c[n_x + n_units + j] = -A_W2[i_test, j]  # negative because milp minimizes
# constant b2[i_test] doesn't affect argmin, but we add it to the result later.
# We'll minimize -z2, so objective = -z2.

# Solve
print(f"Solving MILP for A layer 2 unit {i_test}...")
start = time.time()
res = milp(c=c, constraints=[LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)],
           bounds=(lb, ub), integrality=integrality)
print("Status:", res.status, "message:", res.message)
if res.success:
    z2_max = -res.fun + A_b2[i_test]
    print(f"Max z2 = {z2_max}")
else:
    print("Failed")
print(f"Time: {time.time() - start:.2f}s")
