# WHY: Compute bounds and set up MILP for each unit to find optimal g.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, vstack
import time

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']

print("fc1_w shape:", fc1_w.shape)
print("fc1_b stats: mean", np.mean(fc1_b), "std", np.std(fc1_b))
print("fc2_w shape:", fc2_w.shape)

# Choose B for g bounds
B = 10.0
# Compute M per neuron: max |s_i| = ||fc1_w[i]||_1 * B + |fc1_b[i]|
M_per_i = np.abs(fc1_w).sum(axis=1) * B + np.abs(fc1_b)
M = float(np.max(M_per_i) + 10.0)  # add margin
print("Max M per i:", np.max(M_per_i), "Using M =", M)

# We'll set up a generic MILP for a given unit u.
# Variables: g (128), h (128), z (128) -> total 384
n_g = 128
n_h = 128
n_z = 128
n_vars = n_g + n_h + n_z

# Bounds for variables
lb = np.zeros(n_vars)
ub = np.zeros(n_vars)
# g bounds
lb[:128] = -B
ub[:128] = B
# h bounds: [0, M] (M is safe upper bound since h_i <= M*z_i <= M)
lb[128:256] = 0
ub[128:256] = M
# z bounds: [0,1], integer
lb[256:384] = 0
ub[256:384] = 1

integrality = np.zeros(n_vars, dtype=int)
integrality[256:384] = 1  # z are binary

bounds = Bounds(lb, ub)

# We'll build constraints for a specific u later.
# Let's first test with a simple unit to see if MILP works.
# Unit 7 (known Pomeranian)
u = 7

# Objective: maximize sum_i fc2_w[u,i] * h_i + fc2_b[u]
# c is for minimization, so we negate.
c = np.zeros(n_vars)
c[128:256] = -fc2_w[u, :]  # negative for maximize
# constant fc2_b[u] can be added later to the optimal value.

# Build constraint matrix A and lb, ub vectors.
# We'll create a list of rows in COO format then convert to CSC.
# Each constraint is a row in A with lower and upper bound.

# We need to formulate all constraints as A x in [l, u].
# Let's define the constraints row by row.

A_rows = []
A_cols = []
A_data = []
row_idx = 0
lb_vec = []
ub_vec = []

# Helper to add a constraint: A_row * x in [l, u]
def add_constraint(coeffs, l, u):
    global row_idx
    # coeffs is list of (var_idx, value)
    for idx, val in coeffs:
        A_rows.append(row_idx)
        A_cols.append(idx)
        A_data.append(val)
    lb_vec.append(l)
    ub_vec.append(u)
    row_idx += 1

# For each i in 0..127:
for i in range(128):
    # s_i = fc1_w[i] @ g + fc1_b[i]
    # We'll build common terms: g coefficients = fc1_w[i, :]
    g_coeffs = [(j, fc1_w[i, j]) for j in range(128) if fc1_w[i, j] != 0]
    # h_i coefficient
    h_coeff = (128 + i, 1.0)
    # z_i coefficient
    z_coeff = (256 + i, 1.0)
    
    # 1) h_i - s_i >= 0  => -s_i + h_i >= 0 => -fc1_w[i]@g - fc1_b[i] + h_i >= 0
    # => -fc1_w[i]@g + h_i >= fc1_b[i]
    coeffs1 = [(j, -val) for j, val in g_coeffs] + [h_coeff]
    add_constraint(coeffs1, fc1_b[i], np.inf)
    
    # 3) h_i - s_i + M z_i <= M => -fc1_w[i]@g + h_i + M z_i <= M + fc1_b[i]
    coeffs3 = [(j, -val) for j, val in g_coeffs] + [h_coeff, (256 + i, M)]
    add_constraint(coeffs3, -np.inf, M + fc1_b[i])
    
    # 4) h_i - M z_i <= 0 => h_i - M z_i <= 0
    add_constraint([h_coeff, (256 + i, -M)], -np.inf, 0.0)
    
    # 5) s_i + M (1 - z_i) >= 0 => fc1_w[i]@g + fc1_b[i] + M - M z_i >= 0
    # => fc1_w[i]@g - M z_i >= -fc1_b[i] - M
    coeffs5 = g_coeffs + [(256 + i, -M)]
    add_constraint(coeffs5, -fc1_b[i] - M, np.inf)
    
    # 6) s_i - M z_i <= 0 => fc1_w[i]@g - M z_i <= -fc1_b[i]
    coeffs6 = g_coeffs + [(256 + i, -M)]
    add_constraint(coeffs6, -np.inf, -fc1_b[i])

# Also we should enforce that if z_i=0, then s_i <= 0? That's covered by 6? Actually 6 is s_i - M z_i <= -fc1_b[i]? Wait:
# 6: s_i - M z_i <= 0? We set s_i - M z_i <= -fc1_b[i]? That came from s_i <= M z_i? Let's re-derive carefully.
# Standard ReLU big-M:
# We want h_i = max(0, s_i). With binary z_i = 1 iff s_i >= 0.
# Constraints:
# h_i >= 0
# h_i >= s_i
# h_i <= s_i + M*(1 - z_i)
# h_i <= M * z_i
# s_i <= M * z_i
# s_i >= -M * (1 - z_i)
# 
# Let's use these exact constraints.
# We already have h_i >= 0 by bounds.
# h_i >= s_i: h_i - s_i >= 0 => -s_i + h_i >= 0 => -fc1_w[i]@g - fc1_b[i] + h_i >= 0 => -fc1_w[i]@g + h_i >= fc1_b[i]  (this is our 1)
# h_i <= s_i + M*(1 - z_i): h_i - s_i + M z_i <= M => -fc1_w[i]@g + h_i + M z_i <= M + fc1_b[i] (our 3)
# h_i <= M z_i: h_i - M z_i <= 0 (our 4)
# s_i <= M z_i: fc1_w[i]@g + fc1_b[i] - M z_i <= 0 => fc1_w[i]@g - M z_i <= -fc1_b[i] (our 6)
# s_i >= -M (1 - z_i): fc1_w[i]@g + fc1_b[i] + M (1 - z_i) >= 0 => fc1_w[i]@g + fc1_b[i] + M - M z_i >= 0 => fc1_w[i]@g - M z_i >= -fc1_b[i] - M (our 5)

# That seems correct.

# Now we have all constraints.
A = csc_matrix((A_data, (A_rows, A_cols)), shape=(row_idx, n_vars))
constraints = LinearConstraint(A, lb_vec, ub_vec)

print(f"Number of constraints: {row_idx}")
print("Solving MILP for unit", u)
start = time.time()
res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality, options={'disp': False, 'time_limit': 60})
print("Time:", time.time() - start)
print("Success:", res.success)
print("Status:", res.status)
print("Optimal value (negated):", -res.fun + fc2_b[u])
# Extract optimal g
if res.success:
    g_opt = res.x[:128]
    h_opt = res.x[128:256]
    z_opt = res.x[256:384]
    print("g_opt stats: min", g_opt.min(), "max", g_opt.max())
    print("h_opt non-zero:", np.sum(h_opt > 1e-4))
    print("z_opt sum:", z_opt.sum())
    # Compute logits for all units at this g
    s_opt = fc1_w @ g_opt + fc1_b
    h_opt2 = np.maximum(s_opt, 0)
    logits_all = fc2_w @ h_opt2 + fc2_b
    print("Logits for unit", u, ":", logits_all)
else:
    print("MILP failed.")
