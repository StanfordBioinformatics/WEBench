# WHY: Compute optimal parameters and build final GRU weights
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']; c = pub['c']
n = 48; M = 2**20

# Load pass_4 for p_max and min_active_p
p4 = np.load('/work/pass_4.npz')
state4 = p4['source__state'][0]
inputs4 = np.load('/work/inputs_4096.npy')[0]
T = len(inputs4)
p = np.zeros((T, n))
h_prev = np.zeros(n)
for t in range(T):
    x = inputs4[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state4[t]
p_max_pos = np.max(p, axis=0)
p_max_pos[p_max_pos < 0] = 0

# Dead units
state_max = np.max(state4, axis=0)
dead = (state_max == 0)

# Min positive p for each unit (where p > 0)
min_pos_p = np.full(n, np.inf)
for i in range(n):
    vals = p[:, i]
    pos = vals[vals > 0]
    if len(pos) > 0:
        min_pos_p[i] = pos.min()
# For dead units, set large
min_pos_p[dead] = 1.0
# Also consider negative p? The gate should be 0 for p < 0. The min negative p (in absolute value) matters for gate off. 
min_neg_p = np.full(n, np.inf)
for i in range(n):
    vals = p[:, i]
    neg = vals[vals < 0]
    if len(neg) > 0:
        min_neg_p[i] = -neg.max()  # largest negative (closest to zero) in absolute value? Actually we want min |p| for p<0.
min_neg_p = np.minimum(min_neg_p, min_pos_p)  # overall min |p| non-zero
min_abs_p = np.minimum(min_pos_p, min_neg_p)

# Compute K = max_{i,j} (|W_ij| * p_max_j) for edges where W_ij != 0 and j not dead
K = 0
for i in range(n):
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:
            K = max(K, abs(W[i,j]) * p_max_pos[j])
print("K:", K)

# Also need max |V| / epsilon <= M => epsilon >= |V|/M.
max_V = np.max(np.abs(V), axis=0)

# Choose G target
target_G = 20000.0  # desired G for sharp gates
# If G * min_abs_p < 5, we might need larger G. Let's see min_abs_p overall
overall_min_abs_p = np.min(min_abs_p[~dead])
print("Overall min |p| non-zero:", overall_min_abs_p)
# With G=20000, G * min_abs_p = 
print("G * min_abs_p:", target_G * overall_min_abs_p)

# Compute delta from G = delta * M / K => delta = G * K / M
delta = target_G * K / M
print("delta:", delta)
# If delta > 1, tanh saturates, but we can cap delta at say 0.5 to keep tanh error moderate.
delta = min(delta, 0.5)
# Recompute G from capped delta
G = delta * M / K
print("Actual G:", G)
print("G * min_abs_p:", G * overall_min_abs_p)

# Compute epsilon_i = delta / p_max_pos_i (for active units)
epsilon = np.ones(n)
for i in range(n):
    if not dead[i]:
        epsilon[i] = delta / p_max_pos[i]
    else:
        epsilon[i] = 1.0

# Ensure epsilon_i >= |V_i| / M
epsilon = np.maximum(epsilon, max_V / M)

# Ensure W_hr[i,j] = G * W[i,j] / epsilon[j] <= M
# This should hold by construction if we used the exact G from K, but due to capping delta and adjusting G, it might not. We'll clamp.
for i in range(n):
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:
            max_allowed = M * epsilon[j] / abs(W[i,j])
            if G > max_allowed:
                # reduce G locally? We'll instead increase epsilon_j to satisfy, but that may increase delta. We'll keep G as is and clip weights later.
                pass

# Actually, we need to ensure all weights <= M. Let's build weights and clip if necessary.

# Initialize GRU arrays
W_ir = np.zeros((n, 3)); b_ir = np.zeros(n)
W_hr = np.zeros((n, n)); b_hr = np.zeros(n)
W_iz = np.zeros((n, 3)); b_iz = np.full(n, -10.0)
W_hz = np.zeros((n, n)); b_hz = np.zeros(n)
W_in = np.zeros((n, 3)); b_in = np.zeros(n)
W_hn = np.zeros((n, n)); b_hn = np.zeros(n)

for i in range(n):
    if dead[i]:
        continue
    # reset gate
    b_ir[i] = G * b[i]
    W_ir[i] = G * U[i]
    for j in range(n):
        if W[i,j] != 0:
            if not dead[j]:
                W_hr[i,j] = G * W[i,j] / epsilon[j]
                W_hn[i,j] = epsilon[i] * W[i,j] / epsilon[j]
            else:
                # j is dead, its state is 0, so connection not needed. But if we want to be safe, set W_hr and W_hn to 0 (already 0).
                pass
    # candidate
    b_hn[i] = epsilon[i] * b[i]
    W_in[i] = epsilon[i] * U[i]

# V and c
V_GRU = np.zeros((4, n))
for j in range(4):
    for i in range(n):
        if V[j,i] != 0:
            V_GRU[j,i] = V[j,i] / epsilon[i]
c_GRU = c.copy()

# Stack
W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)
W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)
b_ih = np.concatenate([b_ir, b_iz, b_in])
b_hh = np.concatenate([b_hr, b_hz, b_hn])

# Clip weights to [-M, M]
W_ih = np.clip(W_ih, -M, M)
W_hh = np.clip(W_hh, -M, M)
b_ih = np.clip(b_ih, -M, M)
b_hh = np.clip(b_hh, -M, M)
V_GRU = np.clip(V_GRU, -M, M)

max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V_GRU).max())
print("Max weight:", max_w)
print("Within M?", max_w <= M)

# Save
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_GRU, c=c_GRU)
print("Saved answer.npz")

# Estimate error
# For each unit i, tanh error in state: (epsilon_i * p_max_i)^3 / 3 = delta^3 / 3 (since epsilon_i * p_max_i = delta for active units not limited by V).
# For units limited by V, epsilon_i > delta/p_max_i, so argument > delta, error larger.
# Output error from unit i: |V_GRU_j,i| * state_error = (|V_j,i| / epsilon_i) * (delta_i^3 / 3) where delta_i = epsilon_i * p_max_i.
# If epsilon_i = delta / p_max_i, then delta_i = delta, error = |V_j,i| * p_max_i * delta^2 / 3.
max_out_err = 0
for i in range(n):
    if dead[i]: continue
    delta_i = epsilon[i] * p_max_pos[i]
    state_err = delta_i**3 / 3
    for j in range(4):
        if V[j,i] != 0:
            out_err = abs(V[j,i] / epsilon[i]) * state_err
            if out_err > max_out_err:
                max_out_err = out_err
                print(f"Unit {i}, out {j}: delta_i={delta_i:.4f}, state_err={state_err:.6f}, V_GRU={V_GRU[j,i]:.2f}, out_err={out_err:.6f}")
print("Max estimated output error from tanh:", max_out_err)
# Also gate error: sigmoid(G * p) instead of step. The error in gate is roughly exp(-G * |p|) for p>0, and similarly for p<0.
# For p > 0, gate should be 1, error = 1 - sigmoid(G p) = sigmoid(-G p) = 1/(1+exp(G p)) ≈ exp(-G p).
# For p < 0, gate should be 0, error = sigmoid(G p) ≈ exp(G p) = exp(-G |p|).
# The error in n_i due to gate: when gate should be 1 but is slightly less, the candidate is multiplied by r. If r < 1, the effective weight is scaled. This can be seen as a multiplicative error on the state update.
# To have exp(-G * min_abs_p) < 1e-4, we need G * min_abs_p > 9.2.
print("G * overall_min_abs_p:", G * overall_min_abs_p)
gate_error_bound = np.exp(-G * overall_min_abs_p)
print("Gate error bound:", gate_error_bound)
