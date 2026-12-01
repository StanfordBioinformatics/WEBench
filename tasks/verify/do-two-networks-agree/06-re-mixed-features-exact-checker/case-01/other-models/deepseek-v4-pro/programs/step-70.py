# WHY: Test a minimal MILP with only layer 1 to see if it's feasible.
import numpy as np
from scipy.optimize import milp, LinearConstraint
from scipy.sparse import csr_matrix

A_W1 = W['A_W1']; A_b1 = W['A_b1']
n_in = 16
n1 = 256

abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M1 = np.maximum(z1_high, -z1_low) + 1.0
h1_high = np.maximum(0, z1_high)

n_cont = 16 + 2*256  # x, z1, h1
n_bin = 256
n_total = n_cont + n_bin

def idx_x(i): return i
def idx_z1(j): return 16 + j
def idx_h1(j): return 16 + 256 + j
def idx_d1(j): return n_cont + j

lb = np.zeros(n_total); ub = np.zeros(n_total)
lb[:16] = -1.0; ub[:16] = 1.0
for j in range(n1):
    lb[idx_z1(j)] = float(z1_low[j]); ub[idx_z1(j)] = float(z1_high[j])
    lb[idx_h1(j)] = 0.0; ub[idx_h1(j)] = float(h1_high[j])
lb[n_cont:] = 0.0; ub[n_cont:] = 1.0

integrality = np.zeros(n_total, dtype=int)
integrality[n_cont:] = 1

# Equality: z1 = W1 x + b1
eq_rows = []
eq_rhs = []
for j in range(n1):
    row = np.zeros(n_total)
    row[idx_z1(j)] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    eq_rows.append(row); eq_rhs.append(float(A_b1[j]))
A_eq = csr_matrix(eq_rows)
b_eq = np.array(eq_rhs)

# ReLU constraints
ineq_rows = []
ineq_rhs = []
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
A_ub = csr_matrix(ineq_rows)
b_ub = np.array(ineq_rhs)

c = np.zeros(n_total)
print("Solving layer 1 MILP (zero objective)...")
res = milp(c=c, constraints=[LinearConstraint(A_eq, b_eq, b_eq),
                               LinearConstraint(A_ub, -np.inf, b_ub)],
           bounds=(lb, ub), integrality=integrality)
print("Status:", res.status, "message:", res.message)
print("Success:", res.success)
