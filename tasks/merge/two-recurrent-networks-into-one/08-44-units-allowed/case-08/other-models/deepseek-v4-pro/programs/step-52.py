# WHY: Compute the open-loop output error for A and B with various K, using optimal linear correction from the 16-sequence dataset, to find minimal K needed.
import numpy as np

# Load all data
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, _ = A_state.shape
H = 64

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1)

A_hp_flat = A_h_prev.reshape(-1, H)
B_hp_flat = B_h_prev.reshape(-1, H)
x_flat = inputs.reshape(-1, 8)

# True outputs
A_out = np.concatenate([pass1['A__outputs'], pass4['A__outputs']], axis=0)  # (16,256,4)
B_out = np.concatenate([pass1['B__outputs'], pass4['B__outputs']], axis=0)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def compute_importance(W_hh, V, hp_flat):
    var_h = np.var(hp_flat, axis=0)
    imp = np.zeros(H)
    for j in range(H):
        imp[j] = (np.sum(W_hh[:64,j]**2) + np.sum(W_hh[64:128,j]**2) + np.sum(W_hh[128:192,j]**2)) * var_h[j] + np.sum(V[:,j]**2) * var_h[j]
    return imp

def open_loop_error(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, x_flat, h_flat, out_true, K):
    # Select top K units by importance
    imp = compute_importance(W_hh, V, hp_flat)
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    
    # Compute optimal linear correction for dropped units contributions
    h_S = hp_flat[:, S]  # (N, K)
    h_D = hp_flat[:, D]
    N = h_S.shape[0]
    
    def best_linear_correction(W_gate, S, D, h_S, h_D, x_flat):
        Y = h_D @ W_gate[np.ix_(S, D)].T  # (N, K)
        X = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, Y, rcond=None)[0]
        C_h = coeff[:K, :].T  # (K, K)
        C_x = coeff[K:K+8, :].T  # (K, 8)
        b_corr = coeff[K+8, :]  # (K,)
        return C_h, C_x, b_corr, Y
    
    # r gate
    W_hr = W_hh[:H]; b_hr = b_hh[:H]
    C_r_h, C_r_x, b_r_corr, Y_r = best_linear_correction(W_hr, S, D, h_S, h_D, x_flat)
    # z gate
    W_hz = W_hh[H:2*H]; b_hz = b_hh[H:2*H]
    C_z_h, C_z_x, b_z_corr, Y_z = best_linear_correction(W_hz, S, D, h_S, h_D, x_flat)
    # n gate
    W_hn = W_hh[2*H:]; b_hn = b_hh[2*H:]
    C_n_h, C_n_x, b_n_corr, Y_n = best_linear_correction(W_hn, S, D, h_S, h_D, x_flat)
    
    # Output correction
    Y_out = h_D @ V[:, D].T  # (N, 4)
    X = np.concatenate([h_S, np.ones((N,1))], axis=1)
    coeff_out = np.linalg.lstsq(X, Y_out, rcond=None)[0]
    V_corr = coeff_out[:K, :].T  # (4, K)
    c_corr = coeff_out[K, :]  # (4,)
    
    # Build reduced weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    V_new = V[:, S] + V_corr
    c_new = c + c_corr
    
    # r gate
    W_ih_new[:K] = W_ih[:H][S, :] + C_r_x
    b_ih_new[:K] = b_ih[:H][S]
    W_hh_new[:K] = W_hr[np.ix_(S, S)] + C_r_h
    b_hh_new[:K] = b_hr[S] + b_r_corr
    # z gate
    W_ih_new[K:2*K] = W_ih[H:2*H][S, :] + C_z_x
    b_ih_new[K:2*K] = b_ih[H:2*H][S]
    W_hh_new[K:2*K] = W_hz[np.ix_(S, S)] + C_z_h
    b_hh_new[K:2*K] = b_hz[S] + b_z_corr
    # n gate
    W_ih_new[2*K:] = W_ih[2*H:][S, :] + C_n_x
    b_ih_new[2*K:] = b_ih[2*H:][S]
    W_hh_new[2*K:] = W_hn[np.ix_(S, S)] + C_n_h
    b_hh_new[2*K:] = b_hn[S] + b_n_corr
    
    # Now simulate open-loop: use true h_prev to compute next state
    # We'll simulate step by step
    h_sim = np.zeros((n, T, K))
    for t in range(T):
        x_t = inputs[:, t, :]  # (n, 8)
        h_prev_t = h_S.reshape(n, T, K)[:, t, :]  # (n, K)  -> careful: h_S is already flattened? Actually h_S was flattened. We need to reshape back to (n, T, K).
        # Let's reshape h_S to (n, T, K) for indexing
        pass
    # Actually, we can just use the already flattened data but we need to simulate correctly.
    # Let's do the open-loop simulation properly using the original h_prev (full 64-dim) to compute the gates of the kept units, then project.
    # The idea of open-loop is: at each step, given true h_prev (full 64-dim), compute the reduced state update using the reduced weights, and compare the resulting output.
    # We need to evaluate the reduced GRU equations using the true full h_prev as input to the reduced system? No, the reduced system only takes reduced state. For open-loop, we want to see the error if we replace the full state with the reduced state at each step, but we use the true full state to compute the gates? That's not consistent.
    # Instead, let's compute the output error if we simply use the best linear predictor of the full output from the kept units' true states. That gives the reconstruction error, which is a lower bound on the closed-loop error.
    # Actually, we can compute the error of the best linear reconstruction of the full output from the kept units' true states:
    # y_pred = V_new @ h_S + c_new
    y_pred = h_S @ V_new.T + c_new  # (N, 4)
    y_true = h_flat @ V.T + c  # (N, 4)
    # Error
    num = np.sum((y_pred - y_true)**2)
    den = np.sum((y_true - np.mean(y_true, axis=0))**2)
    error = np.sqrt(num/den) if den>0 else 0
    return error, y_pred, y_true

print("Open-loop reconstruction error (best linear correction):")
for K in [10, 15, 20, 22, 24, 26, 28, 30, 35, 40]:
    err_A, _, _ = open_loop_error(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, x_flat, A_state.reshape(-1,64), A_out.reshape(-1,4), K)
    err_B, _, _ = open_loop_error(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, x_flat, B_state.reshape(-1,64), B_out.reshape(-1,4), K)
    print(f"K={K:2d}: A={err_A:.4f}, B={err_B:.4f}")
