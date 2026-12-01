# WHY: Compute scaling factors s_i to satisfy weight limits and minimize tanh error
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']
c = pub['c']

M = 2**20
n = 48

# Initialize s_i to M / max_j |V_ij| if V non-zero, else M
s = np.ones(n) * M
for i in range(n):
    max_v = np.max(np.abs(V[:, i]))
    if max_v > 0:
        s[i] = M / max_v
    else:
        s[i] = M  # can be large, but limited by W constraints

# Iteratively reduce s to satisfy W constraints: W_ij * s_j / s_i <= M
# Also U_i / s_i <= M, b_i / s_i <= M
for _ in range(100):
    changed = False
    for i in range(n):
        for j in range(n):
            if W[i, j] != 0:
                required = np.abs(W[i, j]) * s[j] / M
                if s[i] < required:
                    s[i] = required
                    changed = True
        for k in range(3):
            if U[i, k] != 0:
                required = np.abs(U[i, k]) / M
                if s[i] < required:
                    s[i] = required
                    changed = True
        if b[i] != 0:
            required = np.abs(b[i]) / M
            if s[i] < required:
                s[i] = required
                changed = True
    if not changed:
        break

# Check limits
W_new = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        W_new[i, j] = W[i, j] * s[j] / s[i]
U_new = U / s[:, np.newaxis]
b_new = b / s
V_new = V * s[np.newaxis, :]

print("Max |W_new|:", np.max(np.abs(W_new)))
print("Max |U_new|:", np.max(np.abs(U_new)))
print("Max |b_new|:", np.max(np.abs(b_new)))
print("Max |V_new|:", np.max(np.abs(V_new)))

# Check if all within M
assert np.max(np.abs(W_new)) <= M
assert np.max(np.abs(U_new)) <= M
assert np.max(np.abs(b_new)) <= M
assert np.max(np.abs(V_new)) <= M

print("s min:", s.min(), "max:", s.max())

# Now compute max possible |p_i / s_i| using max state from pass_4
p4 = np.load('/work/pass_4.npz')
h_max = np.max(p4['source__state'][0], axis=0)
# max p_i = sum_j |W_ij| h_max_j + max |U_i x + b_i|
# We can compute the max possible p_i from the bounds
p_max = np.zeros(n)
for i in range(n):
    p_max[i] = np.sum(np.abs(W[i]) * h_max) + np.max(np.abs(U[i])) * 1 + np.max(np.abs(U[i])) * 1 + np.abs(U[i,2]) * 1 + np.abs(b[i])
    # Actually max |U_i x + b_i| we computed earlier as max_abs
print("Max |p_i| (bound):", p_max.max())

# For each unit, the max argument to tanh is p_max_i / s_i
# We want tanh(z) approx z for z in [0, p_max_i/s_i], and tanh(z) approx 0 for z negative? But we can't handle negative.
# Let's see the max positive z
z_max = p_max / s
print("Max z (p_max/s):", z_max.max())

# The error for positive z is about z^3/3. The max error in state is (z_max)^3/3.
# The output error from unit i is V_new_i * error_i. V_new_i = V_i * s_i.
# So output error <= sum_i |V_i| s_i * (z_max_i^3/3) = sum_i |V_i| s_i * (p_max_i/s_i)^3 / 3 = sum_i |V_i| p_max_i^3 / (3 s_i^2)
# For negative z, the error is |tanh(z)| approx |z|. But we hope to use update gate to avoid negative? For now, just see positive error.
error_pos = np.sum(np.abs(V).max(axis=0) * p_max**3 / (3 * s**2))
print("Approx positive output error:", error_pos)

# This might be huge. Let's compute actual max p from data
inputs = np.load('/work/inputs_4096.npy')[0]
T = 4096
h_prev = np.zeros(48)
p_actual_max = np.zeros(n)
p_actual_min = np.zeros(n)
for t in range(T):
    x = inputs[t]
    p = W @ h_prev + U @ x + b
    p_actual_max = np.maximum(p_actual_max, p)
    p_actual_min = np.minimum(p_actual_min, p)
    h_prev = np.maximum(p, 0)  # source state
print("Actual max p:", p_actual_max.max())
print("Actual min p:", p_actual_min.min())

# Compute output error bound using actual p bounds
error_pos_actual = np.sum(np.abs(V).max(axis=0) * np.maximum(p_actual_max, 0)**3 / (3 * s**2))
print("Actual positive output error bound:", error_pos_actual)
