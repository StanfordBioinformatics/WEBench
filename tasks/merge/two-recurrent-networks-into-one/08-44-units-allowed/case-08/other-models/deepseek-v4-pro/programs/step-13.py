# WHY: Compute the contribution of each unit to the gate pre-activations and assess impact of dropping units
import numpy as np

# Load data
pass1 = np.load('/work/pass_1.npz')
inputs = np.load('/work/inputs.npy')
A_state = pass1['A__state']  # (8, 256, 64)
B_state = pass1['B__state']

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

H = 64
n_seq, T, _ = inputs.shape

# For each source, compute the pre-activations for each gate at each time step
# r_pre = W_ir x + b_ir + W_hr h + b_hr
# We can compute these using the weights and the states/inputs.

def compute_gate_pres(W_ih, W_hh, b_ih, b_hh, inputs, state):
    # inputs: (n, T, 8), state: (n, T, 64) where state[t] is h_{t}? Actually, the state returned by EXECUTE is h_t for t=1..T.
    # So state[t] is h_t. For gate at time t, we need h_{t-1}. So we prepend zeros.
    n, T, _ = inputs.shape
    h_prev = np.concatenate([np.zeros((n, 1, 64)), state[:, :-1, :]], axis=1)  # (n, T, 64)
    # Compute r_pre = W_ir x + b_ir + W_hr h_prev + b_hr
    W_ir = W_ih[:H]  # (64,8)
    W_hr = W_hh[:H]  # (64,64)
    b_ir = b_ih[:H]
    b_hr = b_hh[:H]
    # x is (n,T,8), h_prev is (n,T,64)
    # We can compute using tensordot.
    r_pre = np.tensordot(inputs, W_ir.T, axes=1) + b_ir + np.tensordot(h_prev, W_hr.T, axes=1) + b_hr  # (n,T,64)
    # Similarly for z and n
    W_iz = W_ih[H:2*H]
    W_hz = W_hh[H:2*H]
    b_iz = b_ih[H:2*H]
    b_hz = b_hh[H:2*H]
    z_pre = np.tensordot(inputs, W_iz.T, axes=1) + b_iz + np.tensordot(h_prev, W_hz.T, axes=1) + b_hz
    W_in = W_ih[2*H:3*H]
    W_hn = W_hh[2*H:3*H]
    b_in = b_ih[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    n_pre = np.tensordot(inputs, W_in.T, axes=1) + b_in + np.tensordot(h_prev, W_hn.T, axes=1) + b_hn
    # Also compute the actual gate values using the original equations (for verification)
    # We have r_pre, z_pre, n_pre; apply sigmoid and tanh
    return r_pre, z_pre, n_pre, h_prev

# Compute for A
r_pre_A, z_pre_A, n_pre_A, h_prev_A = compute_gate_pres(A_W_ih, A_W_hh, A_b_ih, A_b_hh, inputs, A_state)

# For each hidden unit j (column of W_hh), compute its average contribution to the gate pre-activations of all units i.
# The contribution of unit j to r_pre of unit i is W_hr[i, j] * h_prev[j].
# We can compute the total "influence" of unit j as the RMS of its contribution across all i and time.
# Actually, we care about the effect on the kept units if we drop unit j.

# Let's compute for each unit j: the norm of its contribution to r_pre, z_pre, n_pre.
# contribution_r = W_hr[:, j] (64,) * h_prev[:, :, j] (n,T) -> outer product, then take Frobenius norm over time and receiving units.
# We can compute the variance of the contribution.

def unit_contribution_stats(W_hh, h_prev):
    # W_hh: (192, 64), h_prev: (n, T, 64)
    # Split gates
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    # For each unit j, the contribution to gate g is W_g[:, j] * h_prev[:, :, j]
    # We'll compute the standard deviation of the sum over i of these contributions? Actually, the effect on a kept unit i is sum_j W_g[i,j] h_prev[j]. If we drop j, we lose that term.
    # The magnitude of the error introduced in gate pre-activation for unit i is |W_g[i,j] h_prev[j]|.
    # We can summarize by the total variance introduced in the gate pre-activations if we zero out unit j.
    # For each j, the variance of W_g[:, j] * h_prev[:, :, j] (over time) is Var(h_j) * (W_g[:, j]^2) (assuming independence? Not independent, but we can compute the actual variance).
    # Let's compute the mean squared contribution.
    n, T, _ = h_prev.shape
    stats = {}
    for gate_name, W_g in [('r', W_hr), ('z', W_hz), ('n', W_hn)]:
        # W_g: (64,64)
        # For each j, compute the mean squared value of W_g[:, j] * h_prev[:, :, j] across time and i.
        # This is mean over t of (h_prev[:,:,j]^2) * sum_i W_g[i,j]^2
        # Actually, the contribution to unit i is W_g[i,j] * h_prev[:,:,j]. So the mean squared contribution (over time) to unit i is W_g[i,j]^2 * mean(h_prev[:,:,j]^2).
        # The total mean squared error if we drop unit j is sum_i W_g[i,j]^2 * mean(h_j^2).
        ms_h_j = np.mean(h_prev[:,:,j]**2)
        total_ms = np.sum(W_g[:, j]**2) * ms_h_j
        stats[gate_name] = total_ms
    return stats

# Let's compute for each j the total impact across all gates (weighted by something?)
# But note: the gates then go through sigmoid/tanh, so the effect on h is nonlinear.
# We'll just use this as a rough importance measure.

A_contrib = np.zeros((64, 3))
for j in range(64):
    ms_h = np.mean(h_prev_A[:,:,j]**2)
    A_contrib[j, 0] = np.sum(W_hr[:, j]**2) * ms_h  # r gate impact
    A_contrib[j, 1] = np.sum(W_hz[:, j]**2) * ms_h  # z gate impact
    A_contrib[j, 2] = np.sum(W_hn[:, j]**2) * ms_h  # n gate impact
    # also add output impact: V[:,j]^2 * var(h_j)
    # but that's separate

# Combine into a single importance score
# We'll take the sum of these contributions (maybe weighted by the gate's sensitivity)
# For now, just sum them.
A_dynamic_importance = np.sum(A_contrib, axis=1)  # shape (64,)
# Also output importance: norm of V column * std of h
A_output_importance = np.linalg.norm(A_V, axis=0)**2 * np.var(h_prev_A.reshape(-1, 64), axis=0)
# Total importance
A_total_importance = A_dynamic_importance + A_output_importance

# Sort
A_order = np.argsort(-A_total_importance)
print("Top 30 A units by total importance:")
for i in range(30):
    idx = A_order[i]
    print(f"  unit {idx}: dynamic={A_dynamic_importance[idx]:.6f}, output={A_output_importance[idx]:.6f}, total={A_total_importance[idx]:.6f}")

# Do the same for B
r_pre_B, z_pre_B, n_pre_B, h_prev_B = compute_gate_pres(B_W_ih, B_W_hh, B_b_ih, B_b_hh, inputs, B_state)
W_hr_B = B_W_hh[:64]
W_hz_B = B_W_hh[64:128]
W_hn_B = B_W_hh[128:192]
B_contrib = np.zeros((64, 3))
for j in range(64):
    ms_h = np.mean(h_prev_B[:,:,j]**2)
    B_contrib[j, 0] = np.sum(W_hr_B[:, j]**2) * ms_h
    B_contrib[j, 1] = np.sum(W_hz_B[:, j]**2) * ms_h
    B_contrib[j, 2] = np.sum(W_hn_B[:, j]**2) * ms_h
B_dynamic_importance = np.sum(B_contrib, axis=1)
B_output_importance = np.linalg.norm(B_V, axis=0)**2 * np.var(h_prev_B.reshape(-1, 64), axis=0)
B_total_importance = B_dynamic_importance + B_output_importance
B_order = np.argsort(-B_total_importance)
print("\nTop 30 B units by total importance:")
for i in range(30):
    idx = B_order[i]
    print(f"  unit {idx}: dynamic={B_dynamic_importance[idx]:.6f}, output={B_output_importance[idx]:.6f}, total={B_total_importance[idx]:.6f}")
