# WHY: Build candidates with K_A from 20 to 30 using covariance-based correction, and evaluate on inputs.npy (8 sequences) via EXECUTE.
import numpy as np
import os

# Load all state data from pass1 and pass4
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs_all = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, H = A_state.shape
N = n * T

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1).reshape(N, H)
B_h_prev = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1).reshape(N, H)
x_flat = inputs_all.reshape(N, 8)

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

def build_corrected_subnet(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, x_flat, K, imp):
    H = 64
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    
    h_S = hp_flat[:, S]
    h_D = hp_flat[:, D]
    N = h_S.shape[0]
    
    def gate_correction(W_gate, S, D, h_S, h_D, x_flat):
        Y = h_D @ W_gate[np.ix_(S, D)].T  # (N, K)
        X = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, Y, rcond=None)[0]  # (K+9, K)
        C_h = coeff[:K, :].T  # (K, K)
        C_x = coeff[K:K+8, :].T  # (K, 8)
        b_corr = coeff[K+8, :]  # (K,)
        return C_h, C_x, b_corr
    
    # r gate
    W_hr = W_hh[:H]; b_hr = b_hh[:H]
    C_r_h, C_r_x, b_r_corr = gate_correction(W_hr, S, D, h_S, h_D, x_flat)
    # z gate
    W_hz = W_hh[H:2*H]; b_hz = b_hh[H:2*H]
    C_z_h, C_z_x, b_z_corr = gate_correction(W_hz, S, D, h_S, h_D, x_flat)
    # n gate inner term
    W_hn = W_hh[2*H:]; b_hn = b_hh[2*H:]
    C_n_h, C_n_x, b_n_corr = gate_correction(W_hn, S, D, h_S, h_D, x_flat)
    
    # Build reduced weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    
    # r
    W_ih_new[:K] = W_ih[:H][S, :] + C_r_x
    b_ih_new[:K] = b_ih[:H][S]
    W_hh_new[:K] = W_hr[np.ix_(S, S)] + C_r_h
    b_hh_new[:K] = b_hr[S] + b_r_corr
    # z
    W_ih_new[K:2*K] = W_ih[H:2*H][S, :] + C_z_x
    b_ih_new[K:2*K] = b_ih[H:2*H][S]
    W_hh_new[K:2*K] = W_hz[np.ix_(S, S)] + C_z_h
    b_hh_new[K:2*K] = b_hz[S] + b_z_corr
    # n
    W_ih_new[2*K:] = W_ih[2*H:][S, :] + C_n_x
    b_ih_new[2*K:] = b_ih[2*H:][S]
    W_hh_new[2*K:] = W_hn[np.ix_(S, S)] + C_n_h
    b_hh_new[2*K:] = b_hn[S] + b_n_corr
    
    # Output correction
    Y_out = h_D @ V[:, D].T  # (N, 4)
    X_out = np.concatenate([h_S, np.ones((N,1))], axis=1)
    coeff_out = np.linalg.lstsq(X_out, Y_out, rcond=None)[0]  # (K+1, 4)
    V_corr = coeff_out[:K, :].T  # (4, K)
    c_corr = coeff_out[K, :]  # (4,)
    V_new = V[:, S] + V_corr
    c_new = c + c_corr
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new, S

# Compute importance
A_imp = compute_importance(A_W_hh, A_V, A_h_prev)
B_imp = compute_importance(B_W_hh, B_V, B_h_prev)

# Build candidates for K_A from 22 to 30
for K_A in range(22, 31):
    K_B = 44 - K_A
    if K_B < 10: continue
    print(f"Building K_A={K_A}, K_B={K_B}")
    W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r, S_A = build_corrected_subnet(
        A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_h_prev, x_flat, K_A, A_imp)
    W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r, S_B = build_corrected_subnet(
        B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_h_prev, x_flat, K_B, B_imp)
    
    # Merge
    H_new = K_A + K_B
    W_ih_m = np.zeros((3*H_new, 8))
    W_hh_m = np.zeros((3*H_new, H_new))
    b_ih_m = np.zeros(3*H_new)
    b_hh_m = np.zeros(3*H_new)
    V_m = np.zeros((8, H_new))
    c_m = np.zeros(8)
    
    def fill(W_ih_d, W_hh_d, b_ih_d, b_hh_d, W_ih_s, W_hh_s, b_ih_s, b_hh_s, start_row, start_col, K):
        W_ih_d[start_row:start_row+K] = W_ih_s[:K]
        W_hh_d[start_row:start_row+K, start_col:start_col+K] = W_hh_s[:K]
        b_ih_d[start_row:start_row+K] = b_ih_s[:K]
        b_hh_d[start_row:start_row+K] = b_hh_s[:K]
        # z
        z_d = H_new + start_row
        W_ih_d[z_d:z_d+K] = W_ih_s[K:2*K]
        W_hh_d[z_d:z_d+K, start_col:start_col+K] = W_hh_s[K:2*K]
        b_ih_d[z_d:z_d+K] = b_ih_s[K:2*K]
        b_hh_d[z_d:z_d+K] = b_hh_s[K:2*K]
        # n
        n_d = 2*H_new + start_row
        W_ih_d[n_d:n_d+K] = W_ih_s[2*K:3*K]
        W_hh_d[n_d:n_d+K, start_col:start_col+K] = W_hh_s[2*K:3*K]
        b_ih_d[n_d:n_d+K] = b_ih_s[2*K:3*K]
        b_hh_d[n_d:n_d+K] = b_hh_s[2*K:3*K]
    
    fill(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, 0, 0, K_A)
    fill(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, K_A, K_A, K_B)
    
    V_m[:4, :K_A] = V_A_r
    V_m[4:, K_A:K_A+K_B] = V_B_r
    c_m[:4] = c_A_r
    c_m[4:] = c_B_r
    
    np.savez(f'/work/cand_{K_A}_{K_B}.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
    print(f"  Saved cand_{K_A}_{K_B}.npz")
