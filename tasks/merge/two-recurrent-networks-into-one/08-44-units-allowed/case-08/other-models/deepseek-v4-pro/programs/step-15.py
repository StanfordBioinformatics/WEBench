# WHY: Compute importance of each unit for A and B using recorded states, and evaluate error from dropping low-importance units
import numpy as np

# Load recorded states and inputs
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

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n_seq, 1, H)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n_seq, 1, H)), B_state[:, :-1, :]], axis=1)

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

# Compute gate values from the sources using the recorded states and inputs
# This is just verifying the recorded states match the equations? Actually, the recorded states already satisfy the equations. We can compute the gates to see if they match.
# We'll compute the pre-activations and gates for both sources.
def compute_gates(W_ih, W_hh, b_ih, b_hh, inputs, h_prev):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    W_in = W_ih[2*H:]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_in = b_ih[2*H:]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    b_hn = b_hh[2*H:]
    
    # x: (n,T,8), h_prev: (n,T,64)
    # compute pre-activations
    r_pre = (np.tensordot(inputs, W_ir.T, axes=1) + b_ir 
             + np.tensordot(h_prev, W_hr.T, axes=1) + b_hr)
    z_pre = (np.tensordot(inputs, W_iz.T, axes=1) + b_iz 
             + np.tensordot(h_prev, W_hz.T, axes=1) + b_hz)
    n_pre = (np.tensordot(inputs, W_in.T, axes=1) + b_in 
             + np.tensordot(h_prev, W_hn.T, axes=1) + b_hn)
    r = sigmoid(r_pre)
    z = sigmoid(z_pre)
    # n gate uses r * (W_hn h_prev + b_hn)? Actually: n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
    # So n_pre above is W_in x + b_in + (W_hn h + b_hn) without r multiplication.
    # We need to incorporate r for the actual n.
    # But for pre-activation analysis, we can use n_pre_raw = W_in x + b_in + W_hn h + b_hn, and then n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
    # Actually, the standard GRU: n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
    # So let's compute n_t properly.
    n_pre_r = np.tensordot(inputs, W_in.T, axes=1) + b_in + r * (np.tensordot(h_prev, W_hn.T, axes=1) + b_hn)
    n = tanh(n_pre_r)
    h_new = (1 - z) * n + z * h_prev
    return r, z, n, h_new, r_pre, z_pre, n_pre_r

# Compute for A
r_A, z_A, n_A, h_new_A, r_pre_A, z_pre_A, n_pre_A = compute_gates(A_W_ih, A_W_hh, A_b_ih, A_b_hh, inputs, A_h_prev)
# Check if h_new matches A_state
print("Max diff A h_new vs recorded:", np.max(np.abs(h_new_A - A_state)))

# For each unit j, compute:
# - mean and variance of its activation (h_prev)
# - its contribution to each gate pre-activation of all units i: W_g[i,j] * h_j
# We'll compute the RMS contribution over time and receiving units.

def compute_unit_importance(W_hh, h_prev):
    H = 64
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    n, T, _ = h_prev.shape
    h_flat = h_prev.reshape(-1, H)  # (n*T, H)
    mean_h = np.mean(h_flat, axis=0)
    var_h = np.var(h_flat, axis=0)
    ms_h = np.mean(h_flat**2, axis=0)  # mean square
    
    importance = np.zeros(H)
    dyn_r = np.zeros(H)
    dyn_z = np.zeros(H)
    dyn_n = np.zeros(H)
    for j in range(H):
        # contribution to r pre-activation: column j of W_hr times h_j
        # The total squared contribution to all units' r pre-activations is ||W_hr[:,j]||^2 * h_j^2
        # The mean over time of this is ||W_hr[:,j]||^2 * ms_h[j]
        dyn_r[j] = np.sum(W_hr[:,j]**2) * ms_h[j]
        dyn_z[j] = np.sum(W_hz[:,j]**2) * ms_h[j]
        dyn_n[j] = np.sum(W_hn[:,j]**2) * ms_h[j]
        importance[j] = dyn_r[j] + dyn_z[j] + dyn_n[j]
    return importance, dyn_r, dyn_z, dyn_n, mean_h, var_h

A_imp, A_dyn_r, A_dyn_z, A_dyn_n, A_mean_h, A_var_h = compute_unit_importance(A_W_hh, A_h_prev)
B_imp, B_dyn_r, B_dyn_z, B_dyn_n, B_mean_h, B_var_h = compute_unit_importance(B_W_hh, B_h_prev)

# Also add output importance: ||V[:,j]||^2 * var_h[j]
A_out_imp = np.sum(A_V**2, axis=0) * A_var_h
B_out_imp = np.sum(B_V**2, axis=0) * B_var_h

A_total = A_imp + A_out_imp
B_total = B_imp + B_out_imp

A_order = np.argsort(-A_total)
B_order = np.argsort(-B_total)

print("A top 25 units total importance:")
for i in range(25):
    idx = A_order[i]
    print(f"  {idx}: total={A_total[idx]:.6f}, dyn_r={A_dyn_r[idx]:.6f}, dyn_z={A_dyn_z[idx]:.6f}, dyn_n={A_dyn_n[idx]:.6f}, out={A_out_imp[idx]:.6f}, mean_h={A_mean_h[idx]:.6f}, var_h={A_var_h[idx]:.6f}")

print("\nB top 25 units total importance:")
for i in range(25):
    idx = B_order[i]
    print(f"  {idx}: total={B_total[idx]:.6f}, dyn_r={B_dyn_r[idx]:.6f}, dyn_z={B_dyn_z[idx]:.6f}, dyn_n={B_dyn_n[idx]:.6f}, out={B_out_imp[idx]:.6f}, mean_h={B_mean_h[idx]:.6f}, var_h={B_var_h[idx]:.6f}")

# Compute cumulative importance
total_A = np.sum(A_total)
total_B = np.sum(B_total)
print("\nCumulative importance:")
for k in [10, 15, 20, 22, 25, 30]:
    cum_A = np.sum(A_total[A_order[:k]]) / total_A * 100
    cum_B = np.sum(B_total[B_order[:k]]) / total_B * 100
    print(f"  Top {k}: A={cum_A:.2f}%, B={cum_B:.2f}%")
