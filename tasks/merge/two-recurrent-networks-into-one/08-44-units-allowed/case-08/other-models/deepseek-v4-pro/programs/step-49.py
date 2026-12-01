# WHY: Build corrected reduced GRUs using mean and covariance of (h_prev, x) to compute linear corrections. This uses summary statistics, not fitting.
import numpy as np

# Load state and input data from pass1 and pass4
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state1 = pass1['A__state']; B_state1 = pass1['B__state']
A_state4 = pass4['A__state']; B_state4 = pass4['B__state']

A_state = np.concatenate([A_state1, A_state4], axis=0)  # (16,256,64)
B_state = np.concatenate([B_state1, B_state4], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)      # (16,256,8)

n, T, _ = A_state.shape
H = 64

# Build h_prev (shifted, with initial zeros)
A_h_prev = np.concatenate([np.zeros((n, 1, H)), A_state[:, :-1, :]], axis=1)  # (16,256,64)
B_h_prev = np.concatenate([np.zeros((n, 1, H)), B_state[:, :-1, :]], axis=1)

# Flatten
A_hp_flat = A_h_prev.reshape(-1, H)  # (N, 64)
B_hp_flat = B_h_prev.reshape(-1, H)
x_flat = inputs.reshape(-1, 8)       # (N, 8)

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

def build_reduced_GRU_cov(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, x_flat, K):
    H = 64
    # Select units by importance
    imp = compute_importance(W_hh, V, hp_flat)
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    print(f"    Selected {K} units: {S[:10]}... (first 10)")
    
    # Compute statistics
    mu_h = np.mean(hp_flat, axis=0)  # (64,)
    mu_x = np.mean(x_flat, axis=0)    # (8,)
    # Covariance matrices
    Sigma_hh = np.cov(hp_flat, rowvar=False)  # (64,64)
    Sigma_hx = np.cov(hp_flat, x_flat, rowvar=False)[:64, 64:]  # (64,8)
    Sigma_xx = np.cov(x_flat, rowvar=False)  # (8,8)
    
    # Regularize Sigma_xx to ensure invertibility
    Sigma_xx_reg = Sigma_xx + np.eye(8) * 1e-8
    
    # Build joint statistics for z = [h_S; x]
    mu_z = np.concatenate([mu_h[S], mu_x])  # (K+8,)
    Sigma_zz = np.block([
        [Sigma_hh[np.ix_(S, S)], Sigma_hx[S, :]],
        [Sigma_hx[S, :].T, Sigma_xx_reg]
    ])  # (K+8, K+8)
    Sigma_Dz = np.hstack([Sigma_hh[np.ix_(D, S)], Sigma_hx[D, :]])  # (|D|, K+8)
    
    # Solve for M = Sigma_Dz @ inv(Sigma_zz)
    # Use least squares or direct inverse with regularization
    try:
        M = np.linalg.solve(Sigma_zz.T, Sigma_Dz.T).T  # M (|D|, K+8)
    except np.linalg.LinAlgError:
        # Use pseudo-inverse
        M = Sigma_Dz @ np.linalg.pinv(Sigma_zz)
    
    M_h = M[:, :K]  # (|D|, K)
    M_x = M[:, K:]  # (|D|, 8)
    
    # Predicted mean of h_D
    h_D_pred_mean = mu_h[D] - M @ mu_z  # (|D|,)
    
    # Build new weight matrices for K units
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    V_new = np.zeros((V.shape[0], K))
    c_new = c.copy()
    
    for gate_name, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate_name == 'r':
            dst = np.arange(K)
        elif gate_name == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H]  # (64, 8)
        W_hh_gate = W_hh[offset:offset+H]  # (64, 64)
        b_ih_gate = b_ih[offset:offset+H]
        b_hh_gate = b_hh[offset:offset+H]
        
        # Original weights for kept units
        W_ih_kept = W_ih_gate[S, :]  # (K, 8)
        W_hh_kept = W_hh_gate[np.ix_(S, S)]  # (K, K)
        b_ih_kept = b_ih_gate[S]
        b_hh_kept = b_hh_gate[S]
        
        # Correction from dropped units
        # Recurrent correction
        Delta_W_hh = W_hh_gate[np.ix_(S, D)] @ M_h  # (K, K)
        # Input correction
        Delta_W_ih = W_hh_gate[np.ix_(S, D)] @ M_x  # (K, 8)
        # Bias correction
        Delta_b = W_hh_gate[np.ix_(S, D)] @ h_D_pred_mean  # (K,)
        
        W_ih_new[dst] = W_ih_kept + Delta_W_ih
        W_hh_new[dst] = W_hh_kept + Delta_W_hh
        b_ih_new[dst] = b_ih_kept
        b_hh_new[dst] = b_hh_kept + Delta_b
    
    # Output correction
    Delta_V = V[:, D] @ M_h  # (4, K)
    Delta_c = V[:, D] @ h_D_pred_mean  # (4,)
    V_new = V[:, S] + Delta_V
    c_new = c + Delta_c
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new, S

# Build for A and B with various K
for K_A, K_B in [(22, 22), (24, 20), (20, 24), (23, 21), (21, 23)]:
    print(f"\n=== K_A={K_A}, K_B={K_B} ===")
    print("Building A...")
    W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r, S_A = build_reduced_GRU_cov(
        A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, x_flat, K_A)
    print("Building B...")
    W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r, S_B = build_reduced_GRU_cov(
        B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, x_flat, K_B)
    
    # Merge
    H_new = K_A + K_B
    W_ih_merge = np.zeros((3*H_new, 8))
    W_hh_merge = np.zeros((3*H_new, H_new))
    b_ih_merge = np.zeros(3*H_new)
    b_hh_merge = np.zeros(3*H_new)
    V_merge = np.zeros((8, H_new))
    c_merge = np.zeros(8)
    
    # Helper to fill block
    def fill_block(W_ih_dst, W_hh_dst, b_ih_dst, b_hh_dst,
                   W_ih_src, W_hh_src, b_ih_src, b_hh_src,
                   start_row, start_col, K):
        # r gate
        W_ih_dst[start_row:start_row+K] = W_ih_src[:K]
        W_hh_dst[start_row:start_row+K, start_col:start_col+K] = W_hh_src[:K]
        b_ih_dst[start_row:start_row+K] = b_ih_src[:K]
        b_hh_dst[start_row:start_row+K] = b_hh_src[:K]
        # z gate
        z_dst = H_new + start_row
        W_ih_dst[z_dst:z_dst+K] = W_ih_src[K:2*K]
        W_hh_dst[z_dst:z_dst+K, start_col:start_col+K] = W_hh_src[K:2*K]
        b_ih_dst[z_dst:z_dst+K] = b_ih_src[K:2*K]
        b_hh_dst[z_dst:z_dst+K] = b_hh_src[K:2*K]
        # n gate
        n_dst = 2*H_new + start_row
        W_ih_dst[n_dst:n_dst+K] = W_ih_src[2*K:3*K]
        W_hh_dst[n_dst:n_dst+K, start_col:start_col+K] = W_hh_src[2*K:3*K]
        b_ih_dst[n_dst:n_dst+K] = b_ih_src[2*K:3*K]
        b_hh_dst[n_dst:n_dst+K] = b_hh_src[2*K:3*K]
    
    fill_block(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
               W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, 0, 0, K_A)
    fill_block(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
               W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, K_A, K_A, K_B)
    
    V_merge[:4, :K_A] = V_A_r
    V_merge[4:, K_A:K_A+K_B] = V_B_r
    c_merge[:4] = c_A_r
    c_merge[4:] = c_B_r
    
    fname = f'/work/cand_{K_A}_{K_B}.npz'
    np.savez(fname, W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
    print(f"Saved {fname}")
