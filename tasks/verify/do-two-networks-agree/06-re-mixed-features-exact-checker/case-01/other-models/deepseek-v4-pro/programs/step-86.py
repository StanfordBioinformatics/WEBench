# WHY: Solve LP to find true lower bound of A-only layer 2 units' pre-activation.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']

# Use the same LP formulation as before but with continuous delta (relaxation)
n_in = 16; n1 = 256; n2 = 256

abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1; z1_high = A_b1 + abs_W1
M1 = np.maximum(z1_high, -z1_low) + 1.0
h1_high = np.maximum(0, z1_high)

pos_W2 = np.maximum(0, A_W2); neg_W2 = np.minimum(0, A_W2)
z2_high = A_b2 + pos_W2 @ h1_high
z2_low = A_b2 + neg_W2 @ h1_high
M2 = np.maximum(z2_high, -z2_low) + 1.0

n_cont = 16 + 2*256 + 256  # x, z1, h1, z2
n_delta = 256 + 256  # delta1, delta2
n_total = n_cont + n_delta

def idx_x(i): return i
def idx_z1(j): return 16 + j
def idx_h1(j): return 16 + 256 + j
def idx_z2(j): return 16 + 512 + j
def idx_d1(j): return n_cont + j
def idx_d2(j): return n_cont + 256 + j

bounds = []
for i in range(16): bounds.append((-1.0, 1.0))
for j in range(n1): bounds.append((float(z1_low[j]), float(z1_high[j])))
for j in range(n1): bounds.append((0.0, float(h1_high[j])))
for j in range(n2): bounds.append((float(z2_low[j]), float(z2_high[j])))
for _ in range(n_delta): bounds.append((0.0, 1.0))

A_eq_rows = []; b_eq_vals = []
for j in range(n1):
    row = np.zeros(n_total); row[idx_z1(j)] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b1[j]))
for j in range(n2):
    row = np.zeros(n_total); row[idx_z2(j)] = 1.0
    for k in range(n1): row[idx_h1(k)] = -A_W2[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b2[j]))
A_eq = np.array(A_eq_rows); b_eq = np.array(b_eq_vals)

A_ub_rows = []; b_ub_vals = []
for j in range(n1):
    row = np.zeros(n_total); row[idx_z1(j)] = 1.0; row[idx_h1(j)] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_z1(j)] = -1.0; row[idx_d1(j)] = M1[j]
    A_ub_rows.append(row); b_ub_vals.append(float(M1[j]))
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_d1(j)] = -M1[j]
    A_ub_rows.append(row); b_ub_vals.append(0.0)
for j in range(n2):
    row = np.zeros(n_total); row[idx_z2(j)] = 1.0; row[idx_h2(j)] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_z2(j)] = -1.0; row[idx_d2(j)] = M2[j]
    A_ub_rows.append(row); b_ub_vals.append(float(M2[j]))
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_d2(j)] = -M2[j]
    A_ub_rows.append(row); b_ub_vals.append(0.0)
A_ub = np.array(A_ub_rows); b_ub = np.array(b_ub_vals)

# Test on first few A-only layer 2 units (from our previous list)
# We need the indices of A-only layer 2 units. Let's just test a few we know: from earlier, group 2 had A unit 3.
test_units = [3, 4, 5, 6, 7]
for i_test in test_units:
    c = np.zeros(n_total)
    c[idx_z2(i_test)] = 1.0  # minimize z2
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    if res.success:
        print(f"Unit {i_test}: LP min z2 = {res.fun}")
    else:
        print(f"Unit {i_test}: LP infeasible")
