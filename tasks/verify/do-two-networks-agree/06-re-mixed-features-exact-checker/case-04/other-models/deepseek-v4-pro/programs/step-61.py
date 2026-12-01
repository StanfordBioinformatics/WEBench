# WHY: Try to solve the MILP for max |y_A - y_B| using scipy.optimize.milp.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Load arrays
arrays = {k: W[k] for k in W.keys()}
A_W1 = arrays['A_W1']; A_b1 = arrays['A_b1']
A_W2 = arrays['A_W2']; A_b2 = arrays['A_b2']
A_W3 = arrays['A_W3']; A_b3 = arrays['A_b3']
A_W4 = arrays['A_W4']; A_b4 = arrays['A_b4']
B_W1 = arrays['B_W1']; B_b1 = arrays['B_b1']
B_W2 = arrays['B_W2']; B_b2 = arrays['B_b2']
B_W3 = arrays['B_W3']; B_b3 = arrays['B_b3']
B_W4 = arrays['B_W4']; B_b4 = arrays['B_b4']

# Precompute bounds for each neuron (as float, slightly relaxed)
def compute_bounds(W1,b1,W2,b2,W3,b3):
    L1 = np.zeros(256); U1 = np.zeros(256)
    for i in range(256):
        w = W1[i]; b = b1[i]
        sum_abs = np.sum(np.abs(w))
        L1[i] = b - sum_abs; U1[i] = b + sum_abs
    L2 = np.zeros(256); U2 = np.zeros(256)
    for i in range(256):
        w = W2[i]; b = b2[i]
        l = b; u = b
        for j in range(256):
            wj = w[j]
            if wj > 0:
                u += wj * max(0, U1[j])
                l += wj * 0
            else:
                u += wj * 0
                l += wj * max(0, U1[j])
        L2[i] = l; U2[i] = u
    L3 = np.zeros(256); U3 = np.zeros(256)
    for i in range(256):
        w = W3[i]; b = b3[i]
        l = b; u = b
        for j in range(256):
            wj = w[j]
            if wj > 0:
                u += wj * max(0, U2[j])
                l += wj * 0
            else:
                u += wj * 0
                l += wj * max(0, U2[j])
        L3[i] = l; U3[i] = u
    return (L1,U1),(L2,U2),(L3,U3)

(L1A,U1A),(L2A,U2A),(L3A,U3A) = compute_bounds(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3)
(L1B,U1B),(L2B,U2B),(L3B,U3B) = compute_bounds(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3)

# Variables: x (16), for each unit in A and B layer 1,2,3: z (pre), h (post), and binary b if crossing.
# Total variables: 16 + 3*256*2 (z,h) + number of crossing units (binary).
# We'll build index mapping.

# First, count crossing units
def crossing_units(L, U):
    return [i for i in range(len(L)) if L[i] < 0 and U[i] > 0]

cross_A1 = crossing_units(L1A, U1A)
cross_A2 = crossing_units(L2A, U2A)
cross_A3 = crossing_units(L3A, U3A)
cross_B1 = crossing_units(L1B, U1B)
cross_B2 = crossing_units(L2B, U2B)
cross_B3 = crossing_units(L3B, U3B)

# Variable indices
n_x = 16
idx = n_x

# A layer 1
A1_z_start = idx; idx += 256
A1_h_start = idx; idx += 256
A1_b_start = idx; idx += len(cross_A1)

# A layer 2
A2_z_start = idx; idx += 256
A2_h_start = idx; idx += 256
A2_b_start = idx; idx += len(cross_A2)

# A layer 3
A3_z_start = idx; idx += 256
A3_h_start = idx; idx += 256
A3_b_start = idx; idx += len(cross_A3)

# B layer 1
B1_z_start = idx; idx += 256
B1_h_start = idx; idx += 256
B1_b_start = idx; idx += len(cross_B1)

# B layer 2
B2_z_start = idx; idx += 256
B2_h_start = idx; idx += 256
B2_b_start = idx; idx += len(cross_B2)

# B layer 3
B3_z_start = idx; idx += 256
B3_h_start = idx; idx += 256
B3_b_start = idx; idx += len(cross_B3)

total_vars = idx
print(f"Total vars: {total_vars}, binaries: {len(cross_A1)+len(cross_A2)+len(cross_A3)+len(cross_B1)+len(cross_B2)+len(cross_B3)}")

# Objective: maximize y_A - y_B = (A_W4 @ h3_A + A_b4) - (B_W4 @ h3_B + B_b4)
c = np.zeros(total_vars)
for j in range(256):
    c[A3_h_start + j] = -A_W4[0, j]  # minimize -y_A
    c[B3_h_start + j] = B_W4[0, j]   # minimize +y_B

# Bounds
lb = np.full(total_vars, -np.inf)
ub = np.full(total_vars, np.inf)
# x in [-1, 1]
lb[:16] = -1; ub[:16] = 1
# h >= 0
for start in [A1_h_start, A2_h_start, A3_h_start, B1_h_start, B2_h_start, B3_h_start]:
    lb[start:start+256] = 0
# binaries in [0,1]
for start, length in [(A1_b_start, len(cross_A1)), (A2_b_start, len(cross_A2)), (A3_b_start, len(cross_A3)),
                      (B1_b_start, len(cross_B1)), (B2_b_start, len(cross_B2)), (B3_b_start, len(cross_B3))]:
    lb[start:start+length] = 0
    ub[start:start+length] = 1

# Integrality
integrality = np.zeros(total_vars, dtype=int)
for start, length in [(A1_b_start, len(cross_A1)), (A2_b_start, len(cross_A2)), (A3_b_start, len(cross_A3)),
                      (B1_b_start, len(cross_B1)), (B2_b_start, len(cross_B2)), (B3_b_start, len(cross_B3))]:
    integrality[start:start+length] = 1

# Constraints: we'll use LinearConstraint objects
A_ub = []  # rows for A_ub x <= b_ub
b_ub = []
A_eq = []  # rows for A_eq x == b_eq
b_eq = []

def add_ub(row, val):
    A_ub.append(row)
    b_ub.append(val)

def add_eq(row, val):
    A_eq.append(row)
    b_eq.append(val)

# Helper to add ReLU constraints for a unit
def add_relu(z_idx, h_idx, b_idx, L, U, is_cross):
    # h >= z  => z - h <= 0
    row = np.zeros(total_vars)
    row[z_idx] = 1; row[h_idx] = -1
    add_ub(row, 0)
    # h >= 0 already by bounds
    if is_cross:
        # h <= U * b => h - U*b <= 0
        row = np.zeros(total_vars)
        row[h_idx] = 1; row[b_idx] = -U
        add_ub(row, 0)
        # h <= z - L*(1-b) => h - z - L*b <= -L
        row = np.zeros(total_vars)
        row[h_idx] = 1; row[z_idx] = -1; row[b_idx] = -L
        add_ub(row, -L)
    else:
        if L >= 0:
            # h = z
            row = np.zeros(total_vars)
            row[h_idx] = 1; row[z_idx] = -1
            add_eq(row, 0)
        else: # U <= 0
            # h = 0 (already by bounds, but we can set equality)
            row = np.zeros(total_vars)
            row[h_idx] = 1
            add_eq(row, 0)

# Layer 1 A
for i in range(256):
    # z = W1[i] @ x + b1[i]
    row = np.zeros(total_vars)
    for j in range(16):
        row[j] = A_W1[i, j]
    row[A1_z_start + i] = -1
    add_eq(row, -A_b1[i])
    # ReLU
    is_cross = i in cross_A1
    b_idx = A1_b_start + cross_A1.index(i) if is_cross else -1
    add_relu(A1_z_start+i, A1_h_start+i, b_idx, L1A[i], U1A[i], is_cross)

# Layer 1 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(16):
        row[j] = B_W1[i, j]
    row[B1_z_start + i] = -1
    add_eq(row, -B_b1[i])
    is_cross = i in cross_B1
    b_idx = B1_b_start + cross_B1.index(i) if is_cross else -1
    add_relu(B1_z_start+i, B1_h_start+i, b_idx, L1B[i], U1B[i], is_cross)

# Layer 2 A
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[A1_h_start + j] = A_W2[i, j]
    row[A2_z_start + i] = -1
    add_eq(row, -A_b2[i])
    is_cross = i in cross_A2
    b_idx = A2_b_start + cross_A2.index(i) if is_cross else -1
    add_relu(A2_z_start+i, A2_h_start+i, b_idx, L2A[i], U2A[i], is_cross)

# Layer 2 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[B1_h_start + j] = B_W2[i, j]
    row[B2_z_start + i] = -1
    add_eq(row, -B_b2[i])
    is_cross = i in cross_B2
    b_idx = B2_b_start + cross_B2.index(i) if is_cross else -1
    add_relu(B2_z_start+i, B2_h_start+i, b_idx, L2B[i], U2B[i], is_cross)

# Layer 3 A
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[A2_h_start + j] = A_W3[i, j]
    row[A3_z_start + i] = -1
    add_eq(row, -A_b3[i])
    is_cross = i in cross_A3
    b_idx = A3_b_start + cross_A3.index(i) if is_cross else -1
    add_relu(A3_z_start+i, A3_h_start+i, b_idx, L3A[i], U3A[i], is_cross)

# Layer 3 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[B2_h_start + j] = B_W3[i, j]
    row[B3_z_start + i] = -1
    add_eq(row, -B_b3[i])
    is_cross = i in cross_B3
    b_idx = B3_b_start + cross_B3.index(i) if is_cross else -1
    add_relu(B3_z_start+i, B3_h_start+i, b_idx, L3B[i], U3B[i], is_cross)

# Build matrices
A_ub = np.array(A_ub) if A_ub else np.zeros((0, total_vars))
b_ub = np.array(b_ub) if b_ub else np.zeros(0)
A_eq = np.array(A_eq) if A_eq else np.zeros((0, total_vars))
b_eq = np.array(b_eq) if b_eq else np.zeros(0)

# Constraints
constraints = []
if A_ub.shape[0] > 0:
    constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))
if A_eq.shape[0] > 0:
    constraints.append(LinearConstraint(A_eq, b_eq, b_eq))

# Bounds object
bounds = Bounds(lb, ub)

print(f"Solving MILP with {total_vars} vars, {A_ub.shape[0]} ineq, {A_eq.shape[0]} eq...")
t0 = time.time()
try:
    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)
    print(f"Time: {time.time()-t0:.1f}s")
    print("Success:", res.success)
    if res.success:
        diff = -res.fun  # because we minimized -diff
        print("Max diff:", diff)
        x_opt = res.x[:16]
        print("x:", x_opt)
        if diff > 1:
            np.save('/work/counter_x.npy', x_opt)
            print("Counterexample found!")
        else:
            print("Max diff <= 1")
    else:
        print("Status:", res.status, res.message)
except Exception as e:
    print("Error:", e)
