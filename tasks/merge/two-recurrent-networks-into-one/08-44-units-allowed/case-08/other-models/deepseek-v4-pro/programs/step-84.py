# WHY: Build reduced GRUs using PCA projection and covariance-based linear correction for gate pre-activations. Uses only summary statistics (mean, covariance) of the states and inputs.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

# Load recorded data from 16 sequences (pass1 and pass4)
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs_all = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, H = A_state.shape
N = n * T

# Prepare h_prev (shifted state, with initial zeros)
A_hp = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1)  # (16,256,64)
B_hp = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1)

# Flatten
A_h_flat = A_state.reshape(N, H)
B_h_flat = B_state.reshape(N, H)
A_hp_flat = A_hp.reshape(N, H)
B_hp_flat = B_hp.reshape(N, H)
x_flat = inputs_all.reshape(N, 8)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def build_cov_pca_reduced(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, h_flat, x_flat, K):
    """Build reduced GRU with K units using PCA basis and covariance-based corrections."""
    H_full = 64
    N = hp_flat.shape[0]
    
    # Compute PCA basis from h_prev (state that enters gates)
    mu_hp = np.mean(hp_flat, axis=0)  # (64,)
    hp_centered = hp_flat - mu_hp
    U, S, Vt = np.linalg.svd(hp_centered, full_matrices=False)
    Q = Vt[:K, :].T  # (64, K) orthonormal basis
    P = Q.T  # (K, 64)
    
    # Also need mean of h (for output correction)
    mu_h = np.mean(h_flat, axis=0)
    
    # Initial projected weights
    W_ih_red = np.zeros((3*K, 8))
    W_hh_red = np.zeros((3*K, K))
    b_ih_red = np.zeros(3*K)
    b_hh_red = np.zeros(3*K)
    V_red = V @ Q
    c_red = c + V @ mu_h  # because h ≈ Q z + mu_h, so y = V (Q z + mu_h) + c = V Q z + (V mu_h + c)
    
    for gate, offset in [('r', 0), ('z', H_full), ('n', 2*H_full)]:
        if gate == 'r':
            dst = np.arange(K)
        elif gate == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H_full]  # (64,8)
        W_hh_gate = W_hh[offset:offset+H_full]  # (64,64)
        b_ih_gate = b_ih[offset:offset+H_full]
        b_hh_gate = b_hh[offset:offset+H_full]
        
        W_ih_red[dst] = P @ W_ih_gate
        W_hh_red[dst] = P @ W_hh_gate @ Q
        b_ih_red[dst] = P @ b_ih_gate
        b_hh_red[dst] = P @ b_hh_gate
    
    # Compute true reduced states z = P @ (h - mu_hp) for h_prev, and z_cur = P @ (h - mu_h) for current h
    z_prev = (hp_flat - mu_hp) @ Q  # (N, K)   because z = Q^T (h - mu) = P (h - mu) if P=Q^T? Wait: P = Q^T, so z = Q^T (h - mu) = P (h - mu). So z_prev = (hp_flat - mu_hp) @ Q.
    # Actually, (hp_flat - mu_hp) is (N,64), Q is (64,K), so z_prev = (hp_flat - mu_hp) @ Q.
    # But earlier we used z = h @ Q for uncentered. Now we center.
    
    # For output correction, we use z_cur = (h_flat - mu_h) @ Q
    z_cur = (h_flat - mu_h) @ Q  # (N, K)
    
    # Now compute corrections for each gate
    for gate, offset in [('r', 0), ('z', H_full), ('n', 2*H_full)]:
        if gate == 'r':
            dst = np.arange(K)
            W_ih_gate = W_ih[:H_full]
            W_hh_gate = W_hh[:H_full]
            b_ih_gate = b_ih[:H_full]
            b_hh_gate = b_hh[:H_full]
        elif gate == 'z':
            dst = np.arange(K, 2*K)
            W_ih_gate = W_ih[H_full:2*H_full]
            W_hh_gate = W_hh[H_full:2*H_full]
            b_ih_gate = b_ih[H_full:2*H_full]
            b_hh_gate = b_hh[H_full:2*H_full]
        else:  # n gate
            dst = np.arange(2*K, 3*K)
            W_ih_gate = W_ih[2*H_full:3*H_full]
            W_hh_gate = W_hh[2*H_full:3*H_full]
            b_ih_gate = b_ih[2*H_full:3*H_full]
            b_hh_gate = b_hh[2*H_full:3*H_full]
        
        # Full gate pre-activation at each time step
        if gate in ['r', 'z']:
            pre_full = (x_flat @ W_ih_gate.T + b_ih_gate) + (hp_flat @ W_hh_gate.T + b_hh_gate)  # (N, 64)
        else:
            # For n gate, the inner term is W_hn @ h_prev + b_hn. The full pre_n also includes W_in x + b_in and r * (inner), but r depends on the full state.
            # We will correct the inner term first, then handle the r multiplication later? Actually, the n gate pre-activation is:
            # pre_n = W_in x + b_in + r * (W_hn h_prev + b_hn)
            # where r = sigmoid(W_ir x + b_ir + W_hr h_prev + b_hr).
            # We can correct the inner term (W_hn h_prev + b_hn) and also correct the overall pre_n.
            # To keep things linear, we can define the target for the n gate as the projected full pre_n.
            r_full = sigmoid((x_flat @ W_ih[:H_full].T + b_ih[:H_full]) + (hp_flat @ W_hh[:H_full].T + b_hh[:H_full]))
            inner_full = hp_flat @ W_hh_gate.T + b_hh_gate
            pre_n_full = (x_flat @ W_ih_gate.T + b_ih_gate) + r_full * inner_full
        
        # Projected target
        target = pre_full @ Q  # (N, 64) @ (64, K) = (N, K)
        
        # Current reduced pre-activation
        if gate in ['r', 'z']:
            pre_red = (x_flat @ W_ih_red[dst].T + b_ih_red[dst]) + (z_prev @ W_hh_red[dst].T + b_hh_red[dst])  # (N, K)
        else:
            r_red = sigmoid((x_flat @ W_ih_red[:K].T + b_ih_red[:K]) + (z_prev @ W_hh_red[:K].T + b_hh_red[:K]))
            inner_red = z_prev @ W_hh_red[dst].T + b_hh_red[dst]
            pre_red = (x_flat @ W_ih_red[dst].T + b_ih_red[dst]) + r_red * inner_red
        
        residual = target - pre_red  # (N, K)
        
        # We want to find ΔW_hh, ΔW_ih, Δb such that residual ≈ z_prev @ ΔW_hh^T + x_flat @ ΔW_ih^T + Δb
        # Compute the optimal linear predictor coefficients using covariance.
        # Let Y = residual (each column is a target), X = [z_prev, x_flat, 1] (N, K+8+1)
        # We need Cov(Y, X) and Cov(X). Then coefficients = Cov(Y, X) @ inv(Cov(X)).
        # We'll compute means and covariances.
        mu_X = np.concatenate([np.mean(z_prev, axis=0), np.mean(x_flat, axis=0), [1.0]])  # (K+9,)  last is constant 1
        # Actually, the constant feature is 1 for all samples, so its mean is 1, variance 0. We should not include it in covariance because it's constant. Instead, we can center the data and then add the intercept separately.
        # Better: compute coefficients for centered variables, then compute intercept.
        # Let's center all variables.
        z_prev_mean = np.mean(z_prev, axis=0)
        x_mean = np.mean(x_flat, axis=0)
        residual_mean = np.mean(residual, axis=0)
        
        z_prev_c = z_prev - z_prev_mean
        x_c = x_flat - x_mean
        residual_c = residual - residual_mean
        
        # Covariance matrices
        # X = [z_prev_c, x_c]  (N, K+8)
        X_c = np.concatenate([z_prev_c, x_c], axis=1)
        Cov_XX = (X_c.T @ X_c) / (N - 1)
        Cov_YX = (residual_c.T @ X_c) / (N - 1)
        
        # Regularize
        Cov_XX += np.eye(K+8) * 1e-10
        
        # Solve for coefficients: W = Cov_YX @ inv(Cov_XX)   (shape (K, K+8))
        try:
            W = np.linalg.solve(Cov_XX.T, Cov_YX.T).T  # (K, K+8)
        except:
            W = Cov_YX @ np.linalg.pinv(Cov_XX)
        
        ΔW_hh = W[:, :K]  # (K, K)
        ΔW_ih = W[:, K:K+8]  # (K, 8)
        # Intercept: b_corr = residual_mean - ΔW_hh @ z_prev_mean - ΔW_ih @ x_mean
        Δb = residual_mean - ΔW_hh @ z_prev_mean - ΔW_ih @ x_mean
        
        # Apply corrections
        W_hh_red[dst] += ΔW_hh
        W_ih_red[dst] += ΔW_ih
        if gate in ['r', 'z']:
            b_hh_red[dst] += Δb  # adding to b_hh? Actually, the bias in the pre-activation is b_ih + b_hh. The correction Δb can be split arbitrarily. We'll add it to b_hh_red.
        else:
            b_hh_red[dst] += Δb  # similarly for n gate inner term? But for n, the pre-activation also has b_ih. Let's add to b_hh for simplicity.
    
    # Output correction
    y_full = h_flat @ V.T + c  # (N, 4)
    y_red_init = z_cur @ V_red.T + c_red  # (N, 4)
    res_out = y_full - y_red_init  # (N, 4)
    
    # Regress residual on z_cur (centered)
    z_cur_mean = np.mean(z_cur, axis=0)
    res_out_mean = np.mean(res_out, axis=0)
    z_cur_c = z_cur - z_cur_mean
    res_out_c = res_out - res_out_mean
    Cov_zz = (z_cur_c.T @ z_cur_c) / (N - 1) + np.eye(K)*1e-10
    Cov_yz = (res_out_c.T @ z_cur_c) / (N - 1)
    try:
        V_corr = np.linalg.solve(Cov_zz.T, Cov_yz.T).T  # (4, K)
    except:
        V_corr = Cov_yz @ np.linalg.pinv(Cov_zz)
    c_corr = res_out_mean - V_corr @ z_cur_mean
    V_red += V_corr
    c_red += c_corr
    
    return W_ih_red, W_hh_red, b_ih_red, b_hh_red, V_red, c_red

# Build for A and B with various K
for K_A, K_B in [(22,22), (24,20), (26,18), (28,16)]:
    print(f"\nBuilding cov-PCA reduced for K_A={K_A}, K_B={K_B}")
    W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r = build_cov_pca_reduced(
        A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, A_h_flat, x_flat, K_A)
    W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r = build_cov_pca_reduced(
        B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, B_h_flat, x_flat, K_B)
    
    # Merge
    H_new = K_A + K_B
    W_ih_m = np.zeros((3*H_new, 8))
    W_hh_m = np.zeros((3*H_new, H_new))
    b_ih_m = np.zeros(3*H_new)
    b_hh_m = np.zeros(3*H_new)
    V_m = np.zeros((8, H_new))
    c_m = np.zeros(8)
    
    def fill_block(W_ih_d, W_hh_d, b_ih_d, b_hh_d,
                   W_ih_s, W_hh_s, b_ih_s, b_hh_s, start_row, start_col, K):
        # r gate
        W_ih_d[start_row:start_row+K] = W_ih_s[:K]
        W_hh_d[start_row:start_row+K, start_col:start_col+K] = W_hh_s[:K]
        b_ih_d[start_row:start_row+K] = b_ih_s[:K]
        b_hh_d[start_row:start_row+K] = b_hh_s[:K]
        # z gate
        z_d = H_new + start_row
        W_ih_d[z_d:z_d+K] = W_ih_s[K:2*K]
        W_hh_d[z_d:z_d+K, start_col:start_col+K] = W_hh_s[K:2*K]
        b_ih_d[z_d:z_d+K] = b_ih_s[K:2*K]
        b_hh_d[z_d:z_d+K] = b_hh_s[K:2*K]
        # n gate
        n_d = 2*H_new + start_row
        W_ih_d[n_d:n_d+K] = W_ih_s[2*K:3*K]
        W_hh_d[n_d:n_d+K, start_col:start_col+K] = W_hh_s[2*K:3*K]
        b_ih_d[n_d:n_d+K] = b_ih_s[2*K:3*K]
        b_hh_d[n_d:n_d+K] = b_hh_s[2*K:3*K]
    
    fill_block(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, 0, 0, K_A)
    fill_block(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, K_A, K_A, K_B)
    
    V_m[:4, :K_A] = V_A_r
    V_m[4:, K_A:K_A+K_B] = V_B_r
    c_m[:4] = c_A_r
    c_m[4:] = c_B_r
    
    np.savez(f'/work/cov_pca_{K_A}_{K_B}.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
    print(f"  Saved cov_pca_{K_A}_{K_B}.npz")
