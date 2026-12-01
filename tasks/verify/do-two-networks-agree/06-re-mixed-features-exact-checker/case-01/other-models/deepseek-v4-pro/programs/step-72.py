# WHY: Implement correct 3-layer LP (continuous relaxation) to maximize a specific z3 unit.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']

n_in = 16
n1, n2, n3 = 256, 256, 256

# Bounds for z1
abs_W1 = np.sum(np.abs(A_W1), axis=1)
z1_low = A_b1 - abs_W1
z1_high = A_b1 + abs_W1
M1 = np.maximum(z1_high, -z1_low) + 1.0
h1_high = np.maximum(0, z1_high)

# Bounds for z2
pos_W2 = np.maximum(0, A_W2); neg_W2 = np.minimum(0, A_W2)
z2_high = A_b2 + pos_W2 @ h1_high
z2_low = A_b2 + neg_W2 @ h1_high
M2 = np.maximum(z2_high, -z2_low) + 1.0
h2_high = np.maximum(0, z2_high)

# Bounds for z3
pos_W3 = np.maximum(0, A_W3); neg_W3 = np.minimum(0, A_W3)
z3_high = A_b3 + pos_W3 @ h2_high
z3_low = A_b3 + neg_W3 @ h2_high
M3 = np.maximum(z3_high, -z3_low) + 1.0
h3_high = np.maximum(0, z3_high)

# Variables: x (16), z1 (256), h1 (256), z2 (256), h2 (256), z3 (256), h3 (256),
# delta1 (256), delta2 (256), delta3 (256) — all continuous for LP relaxation
n_cont = 16 + 6*256
n_delta = 3*256
n_total = n_cont + n_delta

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

# Bounds as list of (lb, ub)
bounds = []
for i in range(16): bounds.append((-1.0, 1.0))
for j in range(n1): bounds.append((float(z1_low[j]), float(z1_high[j])))
for j in range(n1): bounds.append((0.0, float(h1_high[j])))
for j in range(n2): bounds.append((float(z2_low[j]), float(z2_high[j])))
for j in range(n2): bounds.append((0.0, float(h2_high[j])))
for j in range(n3): bounds.append((float(z3_low[j]), float(z3_high[j])))
for j in range(n3): bounds.append((0.0, float(h3_high[j])))
for _ in range(n_delta): bounds.append((0.0, 1.0))

# Equality constraints
A_eq_rows = []
b_eq_vals = []
# z1 = W1 x + b1
for j in range(n1):
    row = np.zeros(n_total); row[idx_z1(j)] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b1[j]))
# z2 = W2 h1 + b2
for j in range(n2):
    row = np.zeros(n_total); row[idx_z2(j)] = 1.0
    for k in range(n1): row[idx_h1(k)] = -A_W2[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b2[j]))
# z3 = W3 h2 + b3
for j in range(n3):
    row = np.zeros(n_total); row[idx_z3(j)] = 1.0
    for k in range(n2): row[idx_h2(k)] = -A_W3[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b3[j]))
A_eq = np.array(A_eq_rows)
b_eq = np.array(b_eq_vals)

# Inequality constraints for ReLU (corrected)
A_ub_rows = []
b_ub_vals = []
# Layer 1
for j in range(n1):
    # z1 - h1 <= 0
    row = np.zeros(n_total); row[idx_z1(j)] = 1.0; row[idx_h1(j)] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
    # h1 - z1 + M1*delta <= M1
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_z1(j)] = -1.0; row[idx_d1(j)] = M1[j]
    A_ub_rows.append(row); b_ub_vals.append(float(M1[j]))
    # h1 - M1*delta <= 0
    row = np.zeros(n_total); row[idx_h1(j)] = 1.0; row[idx_d1(j)] = -M1[j]
    A_ub_rows.append(row); b_ub_vals.append(0.0)
# Layer 2
for j in range(n2):
    row = np.zeros(n_total); row[idx_z2(j)] = 1.0; row[idx_h2(j)] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_z2(j)] = -1.0; row[idx_d2(j)] = M2[j]
    A_ub_rows.append(row); b_ub_vals.append(float(M2[j]))
    row = np.zeros(n_total); row[idx_h2(j)] = 1.0; row[idx_d2(j)] = -M2[j]
    A_ub_rows.append(row); b_ub_vals.append(0.0)
# Layer 3
for j in range(n3):
    row = np.zeros(n_total); row[idx_z3(j)] = 1.0; row[idx_h3(j)] = -1.0
    A_ub_rows.append(row); b_ub_vals.append(0.0)
    row = np.zeros(n_total); row[idx_h3(j)] = 1.0; row[idx_z3(j)] = -1.0; row[idx_d3(j)] = M3[j]
    A_ub_rows.append(row); b_ub_vals.append(float(M3[j]))
    row = np.zeros(n_total); row[idx_h3(j)] = 1.0; row[idx_d3(j)] = -M3[j]
    A_ub_rows.append(row); b_ub_vals.append(0.0)

A_ub = np.array(A_ub_rows)
b_ub = np.array(b_ub_vals)

# Objective: maximize z3 for unit 0 (A0)
i_target = 0
c = np.zeros(n_total)
c[idx_z3(i_target)] = -1.0  # minimize -z3

print(f"Solving LP to maximize z3 of A{i_target}...")
start = time.time()
res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("Status:", res.status, "message:", res.message)
if res.success:
    z3_max = -res.fun
    print(f"LP max z3 = {z3_max}")
else:
    print("Failed")
print(f"Time: {time.time() - start:.2f}s")
