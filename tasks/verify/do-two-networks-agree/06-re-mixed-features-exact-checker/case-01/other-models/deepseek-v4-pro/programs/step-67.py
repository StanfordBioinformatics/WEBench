# WHY: Fix MILP to correctly compute max pre-activation of a given layer 3 unit.
import numpy as np
from scipy.optimize import milp, LinearConstraint
from scipy.sparse import csr_matrix
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

n_in = 16
n1, n2, n3 = 256, 256, 256

# Interval bounds for z1
abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
# Big-M for layer 1: must be >= max(z1_high, -z1_low)
M1 = np.maximum(z1_high, -z1_low) + 1.0

# h1 bounds
h1_high = np.maximum(0, z1_high)

# Interval bounds for z2
pos_W2 = np.maximum(0, A_W2); neg_W2 = np.minimum(0, A_W2)
z2_high = A_b2 + pos_W2 @ h1_high
z2_low = A_b2 + neg_W2 @ h1_high
M2 = np.maximum(z2_high, -z2_low) + 1.0

h2_high = np.maximum(0, z2_high)

# Interval bounds for z3
pos_W3 = np.maximum(0, A_W3); neg_W3 = np.minimum(0, A_W3)
z3_high = A_b3 + pos_W3 @ h2_high
z3_low = A_b3 + neg_W3 @ h2_high
M3 = np.maximum(z3_high, -z3_low) + 1.0

h3_high = np.maximum(0, z3_high)

# Variable indices
def idx_x(i): return i
def idx_z1(j): return 16 + j
def idx_h1(j): return 16 + 256 + j
def idx_z2(j): return 16 + 512 + j
def idx_h2(j): return 16 + 768 + j
def idx_z3(j): return 16 + 1024 + j
def idx_h3(j): return 16 + 1280 + j
def idx_d1(j): return n_cont + j
def idx_d2(j): return n_cont + 256 + j
def idx_d3(j): return n_cont + 512 + j

n_cont = 16 + 6*256
n_bin = 3*256
n_total = n_cont + n_bin

# Bounds
lb = np.zeros(n_total)
ub = np.zeros(n_total)
# x
lb[:16] = -1.0; ub[:16] = 1.0
# z1, h1
for j in range(n1):
    lb[idx_z1(j)] = float(z1_low[j]); ub[idx_z1(j)] = float(z1_high[j])
    lb[idx_h1(j)] = 0.0; ub[idx_h1(j)] = float(h1_high[j])
# z2, h2
for j in range(n2):
    lb[idx_z2(j)] = float(z2_low[j]); ub[idx_z2(j)] = float(z2_high[j])
    lb[idx_h2(j)] = 0.0; ub[idx_h2(j)] = float(h2_high[j])
# z3, h3
for j in range(n3):
    lb[idx_z3(j)] = float(z3_low[j]); ub[idx_z3(j)] = float(z3_high[j])
    lb[idx_h3(j)] = 0.0; ub[idx_h3(j)] = float(h3_high[j])
# delta
lb[n_cont:] = 0.0; ub[n_cont:] = 1.0

integrality = np.zeros(n_total, dtype=int)
integrality[n_cont:] = 1

# Equality constraints
eq_rows = []
eq_rhs = []
# z1 = W1 x + b1
for j in range(n1):
    row = np.zeros(n_total)
    row[idx_z1(j)] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    eq_rows.append(row); eq_rhs.append(float(A_b1[j]))
# z2 = W2 h1 + b2
for j in range(n2):
    row = np.zeros(n_total)
    row[idx_z2(j)] = 1.0
    for k in range(n1): row[idx_h1(k)] = -A_W2[j, k]
    eq_rows.append(row); eq_rhs.append(float(A_b2[j]))
# z3 = W3 h2 + b3
for j in range(n3):
    row = np.zeros(n_total)
    row[idx_z3(j)] = 1.0
    for k in range(n2): row[idx_h2(k)] = -A_W3[j, k]
    eq_rows.append(row); eq_rhs.append(float(A_b3[j]))

A_eq = csr_matrix(eq_rows)
b_eq = np.array(eq_rhs)

# Inequality constraints for ReLU
ineq_rows = []
ineq_rhs = []
# Layer 1
for j in range(n1):
    # h1 >= z1
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_z1(j)] = -1.0
    ineq_rows.append(row); ineq_rhs.append(0.0)
    # h1 <= z1 + M1*(1-delta) -> h1 - z1 + M1*delta <= M1
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_z1(j)] = -1.0; row[idx_d1(j)] = M1[j]
    ineq_rows.append(row); ineq_rhs.append(float(M1[j]))
    # h1 <= M1*delta -> h1 - M1*delta <= 0
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_d1(j)] = -M1[j]
    ineq_rows.append(row); ineq_rhs.append(0.0)
# Layer 2
for j in range(n2):
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_z2(j)] = -1.0
    ineq_rows.append(row); ineq_rhs.append(0.0)
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_z2(j)] = -1.0; row[idx_d2(j)] = M2[j]
    ineq_rows.append(row); ineq_rhs.append(float(M2[j]))
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_d2(j)] = -M2[j]
    ineq_rows.append(row); ineq_rhs.append(0.0)
# Layer 3
for j in range(n3):
    row = np.zeros(n_total); row[idx_h3(j)] = 1.0; row[idx_z3(j)] = -1.0
    ineq_rows.append(row); ineq_rhs.append(0.0)
    row = np.zeros(n_total); row[idx_h3(j)] = 1.0; row[idx_z3(j)] = -1.0; row[idx_d3(j)] = M3[j]
    ineq_rows.append(row); ineq_rhs.append(float(M3[j]))
    row = np.zeros(n_total); row[idx_h3(j)] = 1.0; row[idx_d3(j)] = -M3[j]
    ineq_rows.append(row); ineq_rhs.append(0.0)

A_ub = csr_matrix(ineq_rows)
b_ub = np.array(ineq_rhs)

# Objective: maximize z3 for unit 0
i_target = 0
c = np.zeros(n_total)
c[idx_z3(i_target)] = -1.0

print(f"Solving MILP for max z3 of A{i_target}...")
start = time.time()
res = milp(c=c, constraints=[LinearConstraint(A_eq, b_eq, b_eq),
                               LinearConstraint(A_ub, -np.inf, b_ub)],
           bounds=(lb, ub), integrality=integrality,
           options={'time_limit': 30})
print("Status:", res.status, "message:", res.message)
if res.success:
    z3_max = -res.fun
    print(f"Max z3 = {z3_max}")
    x_opt = res.x[:16]
    print("x_opt:", x_opt)
else:
    print("Failed or infeasible")
print(f"Time: {time.time() - start:.2f}s")
