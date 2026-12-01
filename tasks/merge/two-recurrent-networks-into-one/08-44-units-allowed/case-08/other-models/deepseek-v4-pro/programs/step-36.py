# WHY: Compute optimal linear correction for dropped units using recorded state statistics (allowed: summary statistics). Then build candidate merged GRU with 22 A units + 22 B units.
import numpy as np

# Load source weights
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

# Load recorded states from pass_1 (8 sequences)
pass1 = np.load('/work/pass_1.npz')
inputs1 = np.load('/work/inputs.npy')
A_state = pass1['A__state']  # (8,256,64)
B_state = pass1['B__state']

H_src = 64
n, T, _ = A_state.shape

# Build h_prev for A and B (shifted, with initial zero)
A_h_prev = np.concatenate([np.zeros((n, 1, H_src)), A_state[:, :-1, :]], axis=1)  # (8,256,64)
B_h_prev = np.concatenate([np.zeros((n, 1, H_src)), B_state[:, :-1, :]], axis=1)

# Flatten to (N, 64) where N = n*T
A_hp_flat = A_h_prev.reshape(-1, H_src)
B_hp_flat = B_h_prev.reshape(-1, H_src)
A_h_flat = A_state.reshape(-1, H_src)
B_h_flat = B_state.reshape(-1, H_src)

def compute_importance(W_hh, V, h_prev_flat):
    # Use variance of h_prev and weight column norms
    var_h = np.var(h_prev_flat, axis=0)
    second_moment = np.mean(h_prev_flat**2, axis=0)
    imp = np.zeros(H_src)
    for j in range(H_src):
        imp[j] = (np.sum(W_hh[:64, j]**2) + np.sum(W_hh[64:128, j]**2) + np.sum(W_hh[128:192, j]**2)) * second_moment[j] + np.sum(V[:, j]**2) * var_h[j]
    return imp

A_imp = compute_importance(A_W_hh, A_V, A_hp_flat)
B_imp = compute_importance(B_W_hh, B_V, B_hp_flat)

def build_corrected_subnet(W_ih, W_hh, b_ih, b_hh, V, c, h_prev_flat, h_flat, imp, K):
    H = 64
    # Select top K units by importance
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    print(f"  Selected {K} units: {S}")
    print(f"  Dropped {len(D)} units")
    
    # Extract data
    h_S = h_prev_flat[:, S]  # (N, K)
    h_D = h_prev_flat[:, D]  # (N, len(D))
    N = h_S.shape[0]
    
    # Compute corrections for each gate
    def compute_gate_correction(W_gate, b_hh_gate, S, D, h_S, h_D):
        # W_gate: (H, H)  (the recurrent weight matrix for one gate)
        # We want to correct the rows in S and columns in S.
        # The original contribution to gate pre-activation for units in S is:
        # y = W_gate[S, :] @ h_prev + b_hh_gate[S]
        # We want to approximate the part from dropped units: W_gate[S, D] @ h_D
        # by a linear function of h_S: C @ h_S + b
        # We'll do multi-output regression of Y = W_gate[S, D] @ h_D on X = h_S (with intercept).
        Y = (W_gate[S, :][:, D] @ h_D.T).T  # (N, K)  (each row is the contribution to K units)
        # Actually Y = h_D @ W_gate[S, D]^T  shape (N, K)
        Y = h_D @ W_gate[np.ix_(S, D)].T  # (N, K)
        # X = h_S (N, K)
        X = h_S
        # Add intercept: augment X with ones
        X_aug = np.concatenate([X, np.ones((N, 1))], axis=1)  # (N, K+1)
        # Solve least squares: W = (X_aug^T X_aug)^{-1} X_aug^T Y
        # Use pseudo-inverse for stability
        XtX = X_aug.T @ X_aug
        XtY = X_aug.T @ Y
        # Regularize slightly
        coeff = np.linalg.lstsq(X_aug, Y, rcond=None)[0]  # (K+1, K)
        C = coeff[:K, :].T  # (K, K)
        b_corr = coeff[K, :]  # (K,)
        return C, b_corr
    
    # We need to do this for r, z, n gates separately.
    # But note: the n gate's correction is for the term (W_hn h + b_hn) inside the tanh, not multiplied by r.
    # Also, the r gate appears in the n gate as a multiplier. If we correct r and the inner term separately, the product will capture the first-order effects.
    
    # Let's compute corrections for r gate
    W_hr = W_hh[:H]  # (64,64)
    b_hr = b_hh[:H]
    C_r, b_r = compute_gate_correction(W_hr, b_hr, S, D, h_S, h_D)
    
    # z gate
    W_hz = W_hh[H:2*H]
    b_hz = b_hh[H:2*H]
    C_z, b_z = compute_gate_correction(W_hz, b_hz, S, D, h_S, h_D)
    
    # n gate (the inner term: W_hn h + b_hn)
    W_hn = W_hh[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    C_n, b_n = compute_gate_correction(W_hn, b_hn, S, D, h_S, h_D)
    
    # Now build the new weight matrices for the reduced GRU (K units)
    H_new = K
    W_ih_new = np.zeros((3*H_new, 8))
    W_hh_new = np.zeros((3*H_new, H_new))
    b_ih_new = np.zeros(3*H_new)
    b_hh_new = np.zeros(3*H_new)
    
    # Fill r gate
    # Input weights: just take the rows for S from original W_ih
    W_ih_new[:K] = W_ih[:H][S, :]  # (K, 8)
    b_ih_new[:K] = b_ih[:H][S]
    # Recurrent weights: original W_hr[S, S] plus correction C_r
    W_hh_new[:K, :] = W_hr[S, :][:, S] + C_r
    # Bias: original b_hr[S] plus correction b_r
    b_hh_new[:K] = b_hr[S] + b_r
    
    # Fill z gate
    W_ih_new[H_new:2*H_new] = W_ih[H:2*H][S, :]
    b_ih_new[H_new:2*H_new] = b_ih[H:2*H][S]
    W_hh_new[H_new:2*H_new, :] = W_hz[S, :][:, S] + C_z
    b_hh_new[H_new:2*H_new] = b_hz[S] + b_z
    
    # Fill n gate
    W_ih_new[2*H_new:3*H_new] = W_ih[2*H:3*H][S, :]
    b_ih_new[2*H_new:3*H_new] = b_ih[2*H:3*H][S]
    W_hh_new[2*H_new:3*H_new, :] = W_hn[S, :][:, S] + C_n
    b_hh_new[2*H_new:3*H_new] = b_hn[S] + b_n
    
    # Output weights: V[:, S] plus correction for dropped units
    # Y_out = V[:, D] @ h_D, regress on h_S
    V_out_corr = np.zeros((V.shape[0], K))
    c_corr = np.zeros(V.shape[0])
    for out_idx in range(V.shape[0]):
        y = h_D @ V[out_idx, D]  # (N,)
        X_aug = np.concatenate([h_S, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X_aug, y, rcond=None)[0]  # (K+1,)
        V_out_corr[out_idx, :] = coeff[:K]
        c_corr[out_idx] = coeff[K]
    V_new = V[:, S] + V_out_corr
    c_new = c + c_corr
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new, S

# Build for A with K_A = 22
print("Building A reduced GRU...")
W_ih_A_red, W_hh_A_red, b_ih_A_red, b_hh_A_red, V_A_red, c_A_red, S_A = build_corrected_subnet(
    A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_hp_flat, A_h_flat, A_imp, 22)

print("Building B reduced GRU...")
W_ih_B_red, W_hh_B_red, b_ih_B_red, b_hh_B_red, V_B_red, c_B_red, S_B = build_corrected_subnet(
    B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_hp_flat, B_h_flat, B_imp, 22)

# Merge into 44-unit GRU
H_new = 44
K_A = 22
K_B = 22

W_ih_merge = np.zeros((3*H_new, 8))
W_hh_merge = np.zeros((3*H_new, H_new))
b_ih_merge = np.zeros(3*H_new)
b_hh_merge = np.zeros(3*H_new)
V_merge = np.zeros((8, H_new))
c_merge = np.zeros(8)

# Helper to fill
def fill_gate(W_ih_dst, W_hh_dst, b_ih_dst, b_hh_dst, 
              W_ih_src, W_hh_src, b_ih_src, b_hh_src, 
              start_row, start_col, K):
    W_ih_dst[start_row:start_row+K] = W_ih_src
    W_hh_dst[start_row:start_row+K, start_col:start_col+K] = W_hh_src
    b_ih_dst[start_row:start_row+K] = b_ih_src
    b_hh_dst[start_row:start_row+K] = b_hh_src

# A: r gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_red[:K_A], W_hh_A_red[:K_A], b_ih_A_red[:K_A], b_hh_A_red[:K_A],
          0, 0, K_A)
# A: z gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_red[K_A:2*K_A], W_hh_A_red[K_A:2*K_A], b_ih_A_red[K_A:2*K_A], b_hh_A_red[K_A:2*K_A],
          H_new, 0, K_A)
# A: n gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_A_red[2*K_A:3*K_A], W_hh_A_red[2*K_A:3*K_A], b_ih_A_red[2*K_A:3*K_A], b_hh_A_red[2*K_A:3*K_A],
          2*H_new, 0, K_A)

# B: r gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_red[:K_B], W_hh_B_red[:K_B], b_ih_B_red[:K_B], b_hh_B_red[:K_B],
          K_A, K_A, K_B)
# B: z gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_red[K_B:2*K_B], W_hh_B_red[K_B:2*K_B], b_ih_B_red[K_B:2*K_B], b_hh_B_red[K_B:2*K_B],
          H_new+K_A, K_A, K_B)
# B: n gate
fill_gate(W_ih_merge, W_hh_merge, b_ih_merge, b_hh_merge,
          W_ih_B_red[2*K_B:3*K_B], W_hh_B_red[2*K_B:3*K_B], b_ih_B_red[2*K_B:3*K_B], b_hh_B_red[2*K_B:3*K_B],
          2*H_new+K_A, K_A, K_B)

# Output
V_merge[:4, :K_A] = V_A_red
V_merge[4:, K_A:] = V_B_red
c_merge[:4] = c_A_red
c_merge[4:] = c_B_red

np.savez('/work/answer.npz', W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
print("Saved corrected merged GRU")
