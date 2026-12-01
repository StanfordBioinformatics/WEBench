# WHY: Build and solve LP (continuous relaxation) to maximize y_A - y_B over the box.
import numpy as np
from scipy.optimize import linprog
import time

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

n_in = 16
n1, n2, n3 = 256, 256, 256

# Bounds for A
def compute_bounds(W1,b1,W2,b2,W3,b3):
    abs_W1 = np.sum(np.abs(W1), axis=1)
    z1_low = b1 - abs_W1; z1_high = b1 + abs_W1
    M1 = np.maximum(z1_high, -z1_low) + 1.0
    h1_high = np.maximum(0, z1_high)
    pos_W2 = np.maximum(0, W2); neg_W2 = np.minimum(0, W2)
    z2_high = b2 + pos_W2 @ h1_high
    z2_low = b2 + neg_W2 @ h1_high
    M2 = np.maximum(z2_high, -z2_low) + 1.0
    h2_high = np.maximum(0, z2_high)
    pos_W3 = np.maximum(0, W3); neg_W3 = np.minimum(0, W3)
    z3_high = b3 + pos_W3 @ h2_high
    z3_low = b3 + neg_W3 @ h2_high
    M3 = np.maximum(z3_high, -z3_low) + 1.0
    h3_high = np.maximum(0, z3_high)
    return (z1_low, z1_high, M1, h1_high, z2_low, z2_high, M2, h2_high, z3_low, z3_high, M3, h3_high)

A_bds = compute_bounds(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3)
B_bds = compute_bounds(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3)

(z1_low_A, z1_high_A, M1_A, h1_high_A, z2_low_A, z2_high_A, M2_A, h2_high_A, z3_low_A, z3_high_A, M3_A, h3_high_A) = A_bds
(z1_low_B, z1_high_B, M1_B, h1_high_B, z2_low_B, z2_high_B, M2_B, h2_high_B, z3_low_B, z3_high_B, M3_B, h3_high_B) = B_bds

# Variables: x (16), z1A(256), h1A(256), z2A(256), h2A(256), z3A(256), h3A(256), delta1A(256), delta2A(256), delta3A(256),
# same for B: z1B, h1B, z2B, h2B, z3B, h3B, delta1B, delta2B, delta3B
# Total: 16 + 2*3*256*2 = 16 + 3072 = 3088 continuous? Actually each network has 6*256 = 1536, plus 3*256 = 768 delta, so per network 2304. Two networks = 4608. Plus x 16 = 4624.
# That's large but LP may handle it.

n_vars = 16 + 2 * (6*256 + 3*256)  # x + A_vars + B_vars
# A vars: z1A(256), h1A(256), z2A(256), h2A(256), z3A(256), h3A(256), d1A(256), d2A(256), d3A(256) = 9*256 = 2304
# B vars: same = 2304. Total = 16 + 4608 = 4624.

def idx_x(i): return i
def idx_A_z1(j): return 16 + j
def idx_A_h1(j): return 16 + 256 + j
def idx_A_z2(j): return 16 + 512 + j
def idx_A_h2(j): return 16 + 768 + j
def idx_A_z3(j): return 16 + 1024 + j
def idx_A_h3(j): return 16 + 1280 + j
def idx_A_d1(j): return 16 + 1536 + j
def idx_A_d2(j): return 16 + 1792 + j
def idx_A_d3(j): return 16 + 2048 + j
base_B = 16 + 2304
def idx_B_z1(j): return base_B + j
def idx_B_h1(j): return base_B + 256 + j
def idx_B_z2(j): return base_B + 512 + j
def idx_B_h2(j): return base_B + 768 + j
def idx_B_z3(j): return base_B + 1024 + j
def idx_B_h3(j): return base_B + 1280 + j
def idx_B_d1(j): return base_B + 1536 + j
def idx_B_d2(j): return base_B + 1792 + j
def idx_B_d3(j): return base_B + 2048 + j

n_total = n_vars

# Bounds
bounds = []
for i in range(16): bounds.append((-1.0, 1.0))
# A
for j in range(n1): bounds.append((float(z1_low_A[j]), float(z1_high_A[j])))
for j in range(n1): bounds.append((0.0, float(h1_high_A[j])))
for j in range(n2): bounds.append((float(z2_low_A[j]), float(z2_high_A[j])))
for j in range(n2): bounds.append((0.0, float(h2_high_A[j])))
for j in range(n3): bounds.append((float(z3_low_A[j]), float(z3_high_A[j])))
for j in range(n3): bounds.append((0.0, float(h3_high_A[j])))
for _ in range(3*256): bounds.append((0.0, 1.0))  # delta A
# B
for j in range(n1): bounds.append((float(z1_low_B[j]), float(z1_high_B[j])))
for j in range(n1): bounds.append((0.0, float(h1_high_B[j])))
for j in range(n2): bounds.append((float(z2_low_B[j]), float(z2_high_B[j])))
for j in range(n2): bounds.append((0.0, float(h2_high_B[j])))
for j in range(n3): bounds.append((float(z3_low_B[j]), float(z3_high_B[j])))
for j in range(n3): bounds.append((0.0, float(h3_high_B[j])))
for _ in range(3*256): bounds.append((0.0, 1.0))  # delta B

# Equality constraints
A_eq_rows = []
b_eq_vals = []

# A equations
for j in range(n1):
    row = np.zeros(n_total); row[idx_A_z1(j)] = 1.0
    for i in range(16): row[i] = -A_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b1[j]))
for j in range(n2):
    row = np.zeros(n_total); row[idx_A_z2(j)] = 1.0
    for k in range(n1): row[idx_A_h1(k)] = -A_W2[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b2[j]))
for j in range(n3):
    row = np.zeros(n_total); row[idx_A_z3(j)] = 1.0
    for k in range(n2): row[idx_A_h2(k)] = -A_W3[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(A_b3[j]))

# B equations
for j in range(n1):
    row = np.zeros(n_total); row[idx_B_z1(j)] = 1.0
    for i in range(16): row[i] = -B_W1[j, i]
    A_eq_rows.append(row); b_eq_vals.append(float(B_b1[j]))
for j in range(n2):
    row = np.zeros(n_total); row[idx_B_z2(j)] = 1.0
    for k in range(n1): row[idx_B_h1(k)] = -B_W2[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(B_b2[j]))
for j in range(n3):
    row = np.zeros(n_total); row[idx_B_z3(j)] = 1.0
    for k in range(n2): row[idx_B_h2(k)] = -B_W3[j, k]
    A_eq_rows.append(row); b_eq_vals.append(float(B_b3[j]))

A_eq = np.array(A_eq_rows)
b_eq = np.array(b_eq_vals)

# Inequality constraints (ReLU for both)
A_ub_rows = []
b_ub_vals = []
def add_relu_constraints(idx_z, idx_h, idx_d, M, n):
    for j in range(n):
        # z - h <= 0
        row = np.zeros(n_total); row[idx_z(j)] = 1.0; row[idx_h(j)] = -1.0
        A_ub_rows.append(row); b_ub_vals.append(0.0)
        # h - z + M*delta <= M
        row = np.zeros(n_total); row[idx_h(j)] = 1.0; row[idx_z(j)] = -1.0; row[idx_d(j)] = M[j]
        A_ub_rows.append(row); b_ub_vals.append(float(M[j]))
        # h - M*delta <= 0
        row = np.zeros(n_total); row[idx_h(j)] = 1.0; row[idx_d(j)] = -M[j]
        A_ub_rows.append(row); b_ub_vals.append(0.0)

add_relu_constraints(idx_A_z1, idx_A_h1, idx_A_d1, M1_A, n1)
add_relu_constraints(idx_A_z2, idx_A_h2, idx_A_d2, M2_A, n2)
add_relu_constraints(idx_A_z3, idx_A_h3, idx_A_d3, M3_A, n3)
add_relu_constraints(idx_B_z1, idx_B_h1, idx_B_d1, M1_B, n1)
add_relu_constraints(idx_B_z2, idx_B_h2, idx_B_d2, M2_B, n2)
add_relu_constraints(idx_B_z3, idx_B_h3, idx_B_d3, M3_B, n3)

A_ub = np.array(A_ub_rows)
b_ub = np.array(b_ub_vals)

# Objective: maximize y_A - y_B = (W4_A @ h3_A + b4_A) - (W4_B @ h3_B + b4_B)
c = np.zeros(n_total)
for j in range(n3):
    c[idx_A_h3(j)] = -float(A_W4[0, j])  # negative because we minimize -diff
    c[idx_B_h3(j)] = float(B_W4[0, j])
# constant diff
const_diff = float(A_b4[0] - B_b4[0])

print("Solving huge LP...")
start = time.time()
res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("Status:", res.status, "message:", res.message)
if res.success:
    diff_max = -res.fun + const_diff
    print(f"LP max diff = {diff_max}")
    print(f"LP min diff (not computed) = ?")
else:
    print("Failed")
print(f"Time: {time.time() - start:.2f}s")
