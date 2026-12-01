# WHY: Build PCA-based reduced GRU with linear correction for gate pre-activations using the true reduced states, for A and B. Then merge.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

# Load state data
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, H = A_state.shape
H_src = 64

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1)  # (16,256,64)
B_h_prev = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1)

# Flatten
A_h_flat = A_state.reshape(-1, H)      # (N, 64)
A_hp_flat = A_h_prev.reshape(-1, H)    # (N, 64)
B_h_flat = B_state.reshape(-1, H)
B_hp_flat = B_h_prev.reshape(-1, H)
x_flat = inputs.reshape(-1, 8)         # (N, 8)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def build_pca_corrected_reduced(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, h_flat, x_flat, K):
    H = 64
    # Center the states
    mu_h = np.mean(h_flat, axis=0)  # (64,)
    mu_hp = np.mean(hp_flat, axis=0)  # (64,) - almost same as mu_h except first step zeros
    # Use h_flat for PCA (actual states)
    h_centered = h_flat - mu_h  # (N, 64)
    U, S, Vt = np.linalg.svd(h_centered, full_matrices=False)
    # Vt rows are principal directions
    Q = Vt[:K, :].T  # (64, K)
    P = Q.T  # (K, 64)
    
    # Projected weights (initial)
    W_ih_red = np.zeros((3*K, 8))
    W_hh_red = np.zeros((3*K, K))
    b_ih_red = np.zeros(3*K)
    b_hh_red = np.zeros(3*K)
    V_red = V @ Q
    c_red = c + V @ mu_h
    
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
        elif gate == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H]  # (64,8)
        W_hh_gate = W_hh[offset:offset+H]  # (64,64)
        b_ih_gate = b_ih[offset:offset+H]
        b_hh_gate = b_hh[offset:offset+H]
        
        W_ih_red[dst] = P @ W_ih_gate
        W_hh_red[dst] = P @ W_hh_gate @ Q
        b_ih_red[dst] = P @ b_ih_gate
        b_hh_red[dst] = P @ b_hh_gate
    
    # Compute true reduced states z_t = Q^T (h_t - mu_h) for t=1..T
    # h_flat is the state at time t (h_t). h_prev is h_{t-1}.
    z_true = (h_flat - mu_h) @ Q  # (N, K)   # actually Q is (64, K), so z = (h - mu) @ Q gives (N, K)
    # Check: h ≈ Q z + mu_h
    # h_prev reduced: z_prev_true = (hp_flat - mu_hp) @ Q? But hp_flat has zeros at t=1; the mean mu_hp is slightly different. We should use the same mu_h for consistency, or recompute PCA on hp_flat. Let's use hp_flat for consistency with gate pre-activations which use h_prev.
    # Actually, the GRU equation uses h_{t-1}. So we should do PCA on h_prev as well, or use the same Q and mu_h but note that at t=1, h_prev=0. The approximation h_prev ≈ Q z_prev + mu_hp may be poor at t=1 if mu_hp is not close to 0. We can include the initial step in the PCA.
    # Let's compute PCA on hp_flat instead (which includes initial zeros).
    # We'll recompute using hp_flat.
    # Actually, we need the basis that best represents both h and h_prev. We can just use the basis from hp_flat, and use the same basis for output (which uses h). Since h and h_prev are similar (shifted by one), the same basis should work.
    # Let's redo with hp_flat for PCA, and for output we'll use the same Q but with appropriate mean.
    # We'll do everything based on hp_flat.
    
def build_pca_corrected_reduced_v2(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, h_flat, x_flat, K):
    H = 64
    N = hp_flat.shape[0]
    # PCA on hp_flat (h_prev states, including initial zeros)
    mu_hp = np.mean(hp_flat, axis=0)
    hp_centered = hp_flat - mu_hp
    U, S, Vt = np.linalg.svd(hp_centered, full_matrices=False)
    Q = Vt[:K, :].T  # (64, K)
    P = Q.T  # (K, 64)
    
    # Also compute mean of h (for output correction)
    mu_h = np.mean(h_flat, axis=0)
    
    # Projected weights (initial)
    W_ih_red = np.zeros((3*K, 8))
    W_hh_red = np.zeros((3*K, K))
    b_ih_red = np.zeros(3*K)
    b_hh_red = np.zeros(3*K)
    V_red = V @ Q
    c_red = c + V @ mu_h
    
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
        elif gate == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H]
        W_hh_gate = W_hh[offset:offset+H]
        b_ih_gate = b_ih[offset:offset+H]
        b_hh_gate = b_hh[offset:offset+H]
        
        W_ih_red[dst] = P @ W_ih_gate
        W_hh_red[dst] = P @ W_hh_gate @ Q
        b_ih_red[dst] = P @ b_ih_gate
        b_hh_red[dst] = P @ b_hh_gate
    
    # True reduced state for h_prev: z_prev_true = Q^T (hp_flat - mu_hp)
    z_prev = (hp_flat - mu_hp) @ Q  # (N, K)
    # True reduced state for h: z_true = Q^T (h_flat - mu_h)  (but we use same Q)
    z_cur = (h_flat - mu_h) @ Q  # (N, K)  (for output correction)
    
    # For each gate, compute target pre-activation projected
    # Gate pre-activation in full space: pre_gate = W_ih_gate @ x + b_ih_gate + W_hh_gate @ h_prev + b_hh_gate
    # We want our reduced GRU's pre-activation (which is K-dimensional) to approximate P @ pre_gate.
    # Our current reduced GRU gives: pre_red = W_ih_red[dst] @ x + b_ih_red[dst] + W_hh_red[dst] @ z_prev + b_hh_red[dst]
    # We will compute the residual and regress on [z_prev, x, ones].
    
    # Let's compute for each gate separately
    for gate, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate == 'r':
            dst = np.arange(K)
            W_ih_gate = W_ih[:H]
            W_hh_gate = W_hh[:H]
            b_ih_gate = b_ih[:H]
            b_hh_gate = b_hh[:H]
        elif gate == 'z':
            dst = np.arange(K, 2*K)
            W_ih_gate = W_ih[H:2*H]
            W_hh_gate = W_hh[H:2*H]
            b_ih_gate = b_ih[H:2*H]
            b_hh_gate = b_hh[H:2*H]
        else:  # n gate: we correct the inner term (W_hn h_prev + b_hn)
            dst = np.arange(2*K, 3*K)
            W_ih_gate = W_ih[2*H:]  # not used in inner term
            W_hh_gate = W_hh[2*H:]
            b_ih_gate = b_ih[2*H:]
            b_hh_gate = b_hh[2*H:]
        
        # Full pre-activation (for r and z) or inner term (for n)
        if gate in ['r', 'z']:
            pre_full = (x_flat @ W_ih_gate.T + b_ih_gate) + (hp_flat @ W_hh_gate.T + b_hh_gate)  # (N, 64)
        else:  # n gate inner term
            pre_full = hp_flat @ W_hh_gate.T + b_hh_gate  # (N, 64)  (the term inside r multiplication)
        
        # Target: P @ pre_full
        target = pre_full @ Q  # (N, 64) @ (64, K) = (N, K)
        
        # Current reduced pre-activation
        if gate in ['r', 'z']:
            pre_red = (x_flat @ W_ih_red[dst].T + b_ih_red[dst]) + (z_prev @ W_hh_red[dst].T + b_hh_red[dst])  # (N, K)
        else:
            pre_red = z_prev @ W_hh_red[dst].T + b_hh_red[dst]  # (N, K)
        
        residual = target - pre_red  # (N, K)
        
        # Regress residual on [z_prev, x, ones] (for r,z) or [z_prev, ones] (for n, since no x in inner term)
        if gate in ['r', 'z']:
            X_reg = np.concatenate([z_prev, x_flat, np.ones((N,1))], axis=1)  # (N, K+8+1)
            coeff = np.linalg.lstsq(X_reg, residual, rcond=None)[0]  # (K+9, K)
            A_h = coeff[:K, :].T  # (K, K)
            A_x = coeff[K:K+8, :].T  # (K, 8)
            b_corr = coeff[K+8, :]  # (K,)
            # Update weights
            W_hh_red[dst] += A_h
            W_ih_red[dst] += A_x
            b_hh_red[dst] += b_corr
        else:
            X_reg = np.concatenate([z_prev, np.ones((N,1))], axis=1)  # (N, K+1)
            coeff = np.linalg.lstsq(X_reg, residual, rcond=None)[0]
            A_h = coeff[:K, :].T  # (K, K)
            b_corr = coeff[K, :]  # (K,)
            W_hh_red[dst] += A_h
            b_hh_red[dst] += b_corr
    
    # Output correction
    # Full output: y = V @ h_flat + c
    y_full = h_flat @ V.T + c  # (N, 4)
    # Reduced output: y_red = z_cur @ V_red.T + c_red
    y_red = z_cur @ V_red.T + c_red
    residual_out = y_full - y_red  # (N, 4)
    # Regress on z_cur and ones
    X_reg_out = np.concatenate([z_cur, np.ones((N,1))], axis=1)
    coeff_out = np.linalg.lstsq(X_reg_out, residual_out, rcond=None)[0]  # (K+1, 4)
    V_corr = coeff_out[:K, :].T  # (4, K)
    c_corr = coeff_out[K, :]  # (4,)
    V_red += V_corr
    c_red += c_corr
    
    return W_ih_red, W_hh_red, b_ih_red, b_hh_red, V_red, c_red, Q, mu_hp

# Build for A and B with various K
for K_A, K_B in [(22,22), (24,20), (26,18), (28,16)]:
    print(f"\nBuilding PCA-corrected K_A={K_A}, K_B={K_B}")
    W_ih_A, W_hh_A, b_ih_A, b_hh_A, V_A, c_A, Q_A, mu_A = build_pca_corrected_reduced_v2(
        A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, A_h_flat, x_flat, K_A)
    W_ih_B, W_hh_B, b_ih_B, b_hh_B, V_B, c_B, Q_B, mu_B = build_pca_corrected_reduced_v2(
        B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, B_h_flat, x_flat, K_B)
    
    # Merge into 44
    H_new = K_A + K_B
    W_ih_m = np.zeros((3*H_new, 8))
    W_hh_m = np.zeros((3*H_new, H_new))
    b_ih_m = np.zeros(3*H_new)
    b_hh_m = np.zeros(3*H_new)
    V_m = np.zeros((8, H_new))
    c_m = np.zeros(8)
    
    # A part
    for gate, offset_dst, offset_src in [('r', 0, 0), ('z', H_new, K_A), ('n', 2*H_new, 2*K_A)]:
        W_ih_m[offset_dst:offset_dst+K_A] = W_ih_A[offset_src:offset_src+K_A]
        W_hh_m[offset_dst:offset_dst+K_A, :K_A] = W_hh_A[offset_src:offset_src+K_A, :]
        b_ih_m[offset_dst:offset_dst+K_A] = b_ih_A[offset_src:offset_src+K_A]
        b_hh_m[offset_dst:offset_dst+K_A] = b_hh_A[offset_src:offset_src+K_A]
    # B part
    for gate, offset_dst, offset_src in [('r', K_A, 0), ('z', H_new+K_A, K_B), ('n', 2*H_new+K_A, 2*K_B)]:
        W_ih_m[offset_dst:offset_dst+K_B] = W_ih_B[offset_src:offset_src+K_B]
        W_hh_m[offset_dst:offset_dst+K_B, K_A:K_A+K_B] = W_hh_B[offset_src:offset_src+K_B, :]
        b_ih_m[offset_dst:offset_dst+K_B] = b_ih_B[offset_src:offset_src+K_B]
        b_hh_m[offset_dst:offset_dst+K_B] = b_hh_B[offset_src:offset_src+K_B]
    
    V_m[:4, :K_A] = V_A
    V_m[4:, K_A:K_A+K_B] = V_B
    c_m[:4] = c_A
    c_m[4:] = c_B
    
    np.savez(f'/work/pca_corr_{K_A}_{K_B}.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
    print(f"Saved pca_corr_{K_A}_{K_B}.npz")
