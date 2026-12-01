# WHY: Compute improved corrections for dropped units using both x and h as predictors, and build merged GRU with 22 A + 22 B units.
import numpy as np

# Load data
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs_all = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, _ = A_state.shape
H_src = 64

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n, 1, H_src)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n, 1, H_src)), B_state[:, :-1, :]], axis=1)

# Flatten
A_hp_flat = A_h_prev.reshape(-1, H_src)
B_hp_flat = B_h_prev.reshape(-1, H_src)
A_h_flat = A_state.reshape(-1, H_src)
B_h_flat = B_state.reshape(-1, H_src)
x_flat = inputs_all.reshape(-1, 8)  # (N, 8)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def compute_importance(W_hh, V, hp_flat):
    var_h = np.var(hp_flat, axis=0)
    second_moment = np.mean(hp_flat**2, axis=0)
    imp = np.zeros(H_src)
    for j in range(H_src):
        imp[j] = (np.sum(W_hh[:64,j]**2) + np.sum(W_hh[64:128,j]**2) + np.sum(W_hh[128:192,j]**2)) * second_moment[j] + np.sum(V[:,j]**2) * var_h[j]
    return imp

A_imp = compute_importance(A_W_hh, A_V, A_hp_flat)
B_imp = compute_importance(B_W_hh, B_V, B_hp_flat)

def build_corrected_subnet_v2(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, h_flat, x_flat, imp, K):
    H = 64
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    print(f"  Selected {K} units: {S}")
    
    h_S = hp_flat[:, S]  # (N, K)
    h_D = hp_flat[:, D]  # (N, len(D))
    N = h_S.shape[0]
    
    def compute_gate_correction(W_gate, b_hh_gate, S, D, h_S, h_D, x_flat):
        # Y = h_D @ W_gate[S, D]^T  (N, K)
        Y = h_D @ W_gate[np.ix_(S, D)].T
        # X = [h_S, x, ones]
        X = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, Y, rcond=None)[0]  # (K+8+1, K)
        C_h = coeff[:K, :].T  # (K, K)
        C_x = coeff[K:K+8, :].T  # (K, 8)
        b_corr = coeff[K+8, :]  # (K,)
        return C_h, C_x, b_corr
    
    # r gate
    W_hr = W_hh[:H]; b_hr = b_hh[:H]
    C_r_h, C_r_x, b_r_corr = compute_gate_correction(W_hr, b_hr, S, D, h_S, h_D, x_flat)
    
    # z gate
    W_hz = W_hh[H:2*H]; b_hz = b_hh[H:2*H]
    C_z_h, C_z_x, b_z_corr = compute_gate_correction(W_hz, b_hz, S, D, h_S, h_D, x_flat)
    
    # n gate (the inner term W_hn h + b_hn)
    W_hn = W_hh[2*H:]; b_hn = b_hh[2*H:]
    C_n_h, C_n_x, b_n_corr = compute_gate_correction(W_hn, b_hn, S, D, h_S, h_D, x_flat)
    
    # Build new weights
    K_new = K
    W_ih_new = np.zeros((3*K_new, 8))
    W_hh_new = np.zeros((3*K_new, K_new))
    b_ih_new = np.zeros(3*K_new)
    b_hh_new = np.zeros(3*K_new)
    
    # r gate
    W_ih_new[:K_new] = W_ih[:H][S, :] + C_r_x
    b_ih_new[:K_new] = b_ih[:H][S]
    W_hh_new[:K_new] = W_hr[S, :][:, S] + C_r_h
    b_hh_new[:K_new] = b_hr[S] + b_r_corr
    
    # z gate
    W_ih_new[K_new:2*K_new] = W_ih[H:2*H][S, :] + C_z_x
    b_ih_new[K_new:2*K_new] = b_ih[H:2*H][S]
    W_hh_new[K_new:2*K_new] = W_hz[S, :][:, S] + C_z_h
    b_hh_new[K_new:2*K_new] = b_hz[S] + b_z_corr
    
    # n gate
    W_ih_new[2*K_new:] = W_ih[2*H:][S, :] + C_n_x
    b_ih_new[2*K_new:] = b_ih[2*H:][S]
    W_hh_new[2*K_new:] = W_hn[S, :][:, S] + C_n_h
    b_hh_new[2*K_new:] = b_hn[S] + b_n_corr
    
    # Output correction
    # Y_out = V[:, D] @ h_D (for each output channel)
    V_out_corr = np.zeros((V.shape[0], K_new))
    c_out_corr = np.zeros(V.shape[0])
    for out_idx in range(V.shape[0]):
        y = h_D @ V[out_idx, D]  # (N,)
        X = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, y, rcond=None)[0]
        V_out_corr[out_idx, :] = coeff[:K_new]
        # Note: we also have x contribution, but output equation is y = V h + c, no direct x. So we can only correct via h-dependent term. The x-contribution to output is indirect. We'll absorb the x-part? Actually, the output correction should only depend on h_S because the true output is V h + c. The dropped part is V[:,D] h_D. We regress on h_S and x to predict it. The x-part of the correction would need to be added to c? But c is constant. We could add the mean of the x-part? Or we could ignore it because x's effect on output is already captured through the state. Let's just use h_S and intercept, ignoring x for output.
        # Actually, the output equation doesn't have x directly, so we can only use h_S. Let's redo without x.
    # Redo output correction without x:
    V_out_corr = np.zeros((V.shape[0], K_new))
    c_out_corr = np.zeros(V.shape[0])
    for out_idx in range(V.shape[0]):
        y = h_D @ V[out_idx, D]
        X = np.concatenate([h_S, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, y, rcond=None)[0]
        V_out_corr[out_idx, :] = coeff[:K_new]
        c_out_corr[out_idx] = coeff[K_new]
    V_new = V[:, S] + V_out_corr
    c_new = c + c_out_corr
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new, S

print("Building A reduced GRU (v2)...")
W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r, S_A = build_corrected_subnet_v2(
    A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, A_h_flat, x_flat, A_imp, 22)

print("Building B reduced GRU (v2)...")
W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r, S_B = build_corrected_subnet_v2(
    B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, B_h_flat, x_flat, B_imp, 22)

# Merge
H_new = 44
K_A = 22; K_B = 22
W_ih_merge = np.zeros((3*H_new, 8))
W_hh_merge = np.zeros((3*H_new, H_new))
b_ih_merge = np.zeros(3*H_new)
b_hh_merge = np.zeros(3*H_new)
V_merge = np.zeros((8, H_new))
c_merge = np.zeros(8)

def fill_gate(W_ih_dst, W_hh_dst, b_ih_dst, b_hh_dst, 
              W_ih_src, W_hh_src, b_ih_src, b_hh_src, start, K):
    W_ih_dst[start:start+K] = W_ih_src
    W_hh_dst[start:start+K, :] = W_hh_src
    b_ih_dst[start:start+K] = b_ih_src
    b_hh_dst[start:start+K] = b_hh_src

# A r
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_r[:K_A], W_hh_A_r[:K_A], b_ih_A_r[:K_A], b_hh_A_r[:K_A], 0, K_A)
W_hh_merge[0:K_A, 0:K_A] = W_hh_A_r[:K_A]  # ensure block diagonal
# A z
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_r[K_A:2*K_A], W_hh_A_r[K_A:2*K_A], b_ih_A_r[K_A:2*K_A], b_hh_A_r[K_A:2*K_A], H_new, K_A)
W_hh_merge[H_new:H_new+K_A, 0:K_A] = W_hh_A_r[K_A:2*K_A]
# A n
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_r[2*K_A:], W_hh_A_r[2*K_A:], b_ih_A_r[2*K_A:], b_hh_A_r[2*K_A:], 2*H_new, K_A)
W_hh_merge[2*H_new:2*H_new+K_A, 0:K_A] = W_hh_A_r[2*K_A:]

# B r
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_r[:K_B], W_hh_B_r[:K_B], b_ih_B_r[:K_B], b_hh_B_r[:K_B], K_A, K_B)
W_hh_merge[K_A:K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[:K_B]
# B z
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_r[K_B:2*K_B], W_hh_B_r[K_B:2*K_B], b_ih_B_r[K_B:2*K_B], b_hh_B_r[K_B:2*K_B], H_new+K_A, K_B)
W_hh_merge[H_new+K_A:H_new+K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[K_B:2*K_B]
# B n
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_r[2*K_B:], W_hh_B_r[2*K_B:], b_ih_B_r[2*K_B:], b_hh_B_r[2*K_B:], 2*H_new+K_A, K_B)
W_hh_merge[2*H_new+K_A:2*H_new+K_A+K_B, K_A:K_A+K_B] = W_hh_B_r[2*K_B:]

V_merge[:4, :K_A] = V_A_r
V_merge[4:, K_A:K_A+K_B] = V_B_r
c_merge[:4] = c_A_r
c_merge[4:] = c_B_r

np.savez('/work/answer.npz', W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
print("Saved v2 corrected merged GRU")
