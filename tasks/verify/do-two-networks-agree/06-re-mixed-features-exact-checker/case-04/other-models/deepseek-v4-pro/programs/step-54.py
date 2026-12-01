# WHY: Use scipy.optimize.milp to find a point where |y_A - y_B| > 1.
import numpy as np
from scipy.optimize import milp, LinearConstraint
from scipy.optimize._constraints import LinearConstraint as _LC  # Actually just import milp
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

# Compute bounds for each neuron using interval propagation (exact rational but we'll use float for MILP)
M_val = 16384  # from earlier
def to_float(val):
    return float(val)

# We'll compute bounds as floats (approximate, but for big-M they need to be valid upper/lower bounds; we can use slightly inflated bounds to be safe)
def compute_bounds_float(W1,b1,W2,b2,W3,b3,W4,b4):
    # Layer 1
    L1 = np.zeros(256); U1 = np.zeros(256)
    for i in range(256):
        w = W1[i]; b = b1[i]
        sum_abs = np.sum(np.abs(w))
        L1[i] = b - sum_abs
        U1[i] = b + sum_abs
    # Layer 2
    L2 = np.zeros(256); U2 = np.zeros(256)
    for i in range(256):
        w = W2[i]; b = b2[i]
        l = b; u = b
        for j in range(256):
            wj = w[j]
            if wj > 0:
                u += wj * max(0, U1[j])
                l += wj * 0
            elif wj < 0:
                u += wj * 0
                l += wj * max(0, U1[j])
        L2[i] = l; U2[i] = u
    # Layer 3
    L3 = np.zeros(256); U3 = np.zeros(256)
    for i in range(256):
        w = W3[i]; b = b3[i]
        l = b; u = b
        for j in range(256):
            wj = w[j]
            if wj > 0:
                u += wj * max(0, U2[j])
                l += wj * 0
            elif wj < 0:
                u += wj * 0
                l += wj * max(0, U2[j])
        L3[i] = l; U3[i] = u
    return (L1,U1), (L2,U2), (L3,U3)

(L1_A, U1_A), (L2_A, U2_A), (L3_A, U3_A) = compute_bounds_float(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4)
(L1_B, U1_B), (L2_B, U2_B), (L3_B, U3_B) = compute_bounds_float(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4)

# For neurons with L >= 0, we can set b=1; with U <= 0, b=0; else binary.
# We'll create a list of variable indices.
# Variables order:
# 0..15: x (16)
# then for each layer l=1,2,3, for each unit i in A then B:
#   z (continuous)
#   h (continuous)
#   b (binary, only if needed, else fixed)
# We'll build the constraint matrices step by step.

# Let's first count variables.
n_x = 16
n_units_A = 256*3
n_units_B = 256*3
# We'll assign indices: after x, we have for each unit in A (l1, l2, l3): z, h. Then same for B. Then binary variables for those that need it.
# We'll build lists of variable types and bounds.

# Actually, milp in scipy takes integrality as a vector of 0/1. We can define all variables as continuous and then set integrality for binary ones.
# We'll create a mapping from unit to indices.

# We'll use a flat array of variables.
var_idx = 0
x_start = 0
x_len = 16
var_idx += x_len

# For each layer, store start indices for z and h.
def add_units(L_bounds, U_bounds):
    global var_idx
    n = len(L_bounds)
    z_start = var_idx
    var_idx += n
    h_start = var_idx
    var_idx += n
    # determine which units need binary
    need_bin = []
    for i in range(n):
        if L_bounds[i] < 0 and U_bounds[i] > 0:
            need_bin.append(i)
    b_start = var_idx
    var_idx += len(need_bin)
    return z_start, h_start, b_start, need_bin

# We need to store for each network and layer.
A1_z, A1_h, A1_b, A1_bin = add_units(L1_A, U1_A)
A2_z, A2_h, A2_b, A2_bin = add_units(L2_A, U2_A)
A3_z, A3_h, A3_b, A3_bin = add_units(L3_A, U3_A)

B1_z, B1_h, B1_b, B1_bin = add_units(L1_B, U1_B)
B2_z, B2_h, B2_b, B2_bin = add_units(L2_B, U2_B)
B3_z, B3_h, B3_b, B3_bin = add_units(L3_B, U3_B)

# Output y_A, y_B: we can compute as linear combination of h3_A, h3_B. We don't need extra variables; we can express objective directly.
# Objective: maximize y_A - y_B = (W4_A @ h3_A + b4_A) - (W4_B @ h3_B + b4_B)

total_vars = var_idx
print(f"Total variables: {total_vars}")
print(f"Number of binary variables: {len(A1_bin)+len(A2_bin)+len(A3_bin)+len(B1_bin)+len(B2_bin)+len(B3_bin)}")

# Build objective coefficients (minimize c @ x, we'll maximize diff, so c = -grad)
c = np.zeros(total_vars)
# y_A = sum_j W4_A[0,j] * h3_A_j + b4_A[0]
for j in range(256):
    c[A3_h + j] = -A_W4[0,j]  # minimize -y_A
# y_B = sum_j W4_B[0,j] * h3_B_j + b4_B[0]
for j in range(256):
    c[B3_h + j] = B_W4[0,j]  # minimize + y_B? Wait, we want maximize (y_A - y_B) = minimize -(y_A - y_B) = minimize -y_A + y_B.
# So c for h3_A is -W4_A, for h3_B is +W4_B. That's what we did.

# Now constraints. We'll build A_ub and b_ub for inequalities, A_eq and b_eq for equalities.
A_ub_rows = []
b_ub_vals = []
A_eq_rows = []
b_eq_vals = []

# Function to add constraint: A_row @ x <= b_val
def add_ub(row, val):
    A_ub_rows.append(row)
    b_ub_vals.append(val)

def add_eq(row, val):
    A_eq_rows.append(row)
    b_eq_vals.append(val)

# For each unit, we have constraints:
# z = sum(W * inputs) + b
# For layer 1, inputs are x. For layer 2, inputs are h1. etc.
# Also ReLU constraints: h >= z, h >= 0, h <= z - L*(1-b), h <= U*b.
# For units with L >= 0, we set h = z (and no binary). For U <= 0, h = 0.

# Let's write helper to add ReLU constraints for a unit.
def add_relu(z_idx, h_idx, b_idx, L, U, need_bin):
    row = np.zeros(total_vars)
    # h >= z => z - h <= 0
    row[z_idx] = 1; row[h_idx] = -1
    add_ub(row.copy(), 0)
    # h >= 0 => -h <= 0
    row[:] = 0; row[h_idx] = -1
    add_ub(row.copy(), 0)
    if need_bin:
        # h <= U * b => h - U*b <= 0
        row[:] = 0; row[h_idx] = 1; row[b_idx] = -U
        add_ub(row.copy(), 0)
        # h <= z - L*(1-b) => h - z - L*b <= -L
        row[:] = 0; row[h_idx] = 1; row[z_idx] = -1; row[b_idx] = -L
        add_ub(row.copy(), -L)
    else:
        if L >= 0:
            # h = z (equality)
            row[:] = 0; row[h_idx] = 1; row[z_idx] = -1
            add_eq(row.copy(), 0)
        else: # U <= 0
            # h = 0 (equality)
            row[:] = 0; row[h_idx] = 1
            add_eq(row.copy(), 0)

# Layer 1 A
for i in range(256):
    # z = W1[i] @ x + b1[i]
    row = np.zeros(total_vars)
    for j in range(16):
        row[x_start + j] = A_W1[i,j]
    row[A1_z + i] = -1
    add_eq(row.copy(), -A_b1[i])
    # ReLU
    need_bin = i in A1_bin
    b_idx = A1_b + A1_bin.index(i) if need_bin else -1
    add_relu(A1_z+i, A1_h+i, b_idx, L1_A[i], U1_A[i], need_bin)

# Layer 1 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(16):
        row[x_start + j] = B_W1[i,j]
    row[B1_z + i] = -1
    add_eq(row.copy(), -B_b1[i])
    need_bin = i in B1_bin
    b_idx = B1_b + B1_bin.index(i) if need_bin else -1
    add_relu(B1_z+i, B1_h+i, b_idx, L1_B[i], U1_B[i], need_bin)

# Layer 2 A
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[A1_h + j] = A_W2[i,j]
    row[A2_z + i] = -1
    add_eq(row.copy(), -A_b2[i])
    need_bin = i in A2_bin
    b_idx = A2_b + A2_bin.index(i) if need_bin else -1
    add_relu(A2_z+i, A2_h+i, b_idx, L2_A[i], U2_A[i], need_bin)

# Layer 2 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[B1_h + j] = B_W2[i,j]
    row[B2_z + i] = -1
    add_eq(row.copy(), -B_b2[i])
    need_bin = i in B2_bin
    b_idx = B2_b + B2_bin.index(i) if need_bin else -1
    add_relu(B2_z+i, B2_h+i, b_idx, L2_B[i], U2_B[i], need_bin)

# Layer 3 A
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[A2_h + j] = A_W3[i,j]
    row[A3_z + i] = -1
    add_eq(row.copy(), -A_b3[i])
    need_bin = i in A3_bin
    b_idx = A3_b + A3_bin.index(i) if need_bin else -1
    add_relu(A3_z+i, A3_h+i, b_idx, L3_A[i], U3_A[i], need_bin)

# Layer 3 B
for i in range(256):
    row = np.zeros(total_vars)
    for j in range(256):
        row[B2_h + j] = B_W3[i,j]
    row[B3_z + i] = -1
    add_eq(row.copy(), -B_b3[i])
    need_bin = i in B3_bin
    b_idx = B3_b + B3_bin.index(i) if need_bin else -1
    add_relu(B3_z+i, B3_h+i, b_idx, L3_B[i], U3_B[i], need_bin)

# Bounds on x
bounds = np.zeros((total_vars, 2))
bounds[:,0] = -np.inf; bounds[:,1] = np.inf
for j in range(16):
    bounds[x_start + j] = [-1, 1]
# For binary variables, bounds [0,1]
# Actually, binary variables will have integrality 1, but bounds also should be [0,1].
# For h variables, lower bound 0 (we already have h >= 0 constraint, but we can set bound).
for i in range(256):
    bounds[A1_h + i, 0] = 0
    bounds[A2_h + i, 0] = 0
    bounds[A3_h + i, 0] = 0
    bounds[B1_h + i, 0] = 0
    bounds[B2_h + i, 0] = 0
    bounds[B3_h + i, 0] = 0

# Build integrality vector
integrality = np.zeros(total_vars, dtype=int)
# binary variables are those in A1_b, A2_b, A3_b, B1_b, B2_b, B3_b ranges
for start, length in [(A1_b, len(A1_bin)), (A2_b, len(A2_bin)), (A3_b, len(A3_bin)), 
                       (B1_b, len(B1_bin)), (B2_b, len(B2_bin)), (B3_b, len(B3_bin))]:
    integrality[start:start+length] = 1
    bounds[start:start+length, 0] = 0
    bounds[start:start+length, 1] = 1

# Build constraints matrices
A_ub = np.array(A_ub_rows) if A_ub_rows else np.zeros((0, total_vars))
b_ub = np.array(b_ub_vals) if b_ub_vals else np.zeros(0)
A_eq = np.array(A_eq_rows) if A_eq_rows else np.zeros((0, total_vars))
b_eq = np.array(b_eq_vals) if b_eq_vals else np.zeros(0)

print(f"Constraints: {A_ub.shape[0]} inequalities, {A_eq.shape[0]} equalities")
print("Solving MILP...")
t0 = time.time()
try:
    res = milp(c, integrality=integrality, bounds=bounds, constraints=[
        LinearConstraint(A_ub, -np.inf, b_ub),
        LinearConstraint(A_eq, b_eq, b_eq)
    ])
    print(f"Time: {time.time()-t0:.2f}s")
    print("Success:", res.success)
    if res.success:
        diff = -res.fun  # because we minimized -diff
        print("Optimal diff:", diff)
        x_opt = res.x[x_start:x_start+16]
        print("x:", x_opt)
        if diff > 1:
            print("Found counterexample!")
            np.save('/work/counter_x.npy', x_opt)
except Exception as e:
    print("MILP failed:", e)
