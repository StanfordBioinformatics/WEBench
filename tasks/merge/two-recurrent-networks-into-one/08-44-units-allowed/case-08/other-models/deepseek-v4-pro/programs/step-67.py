# WHY: Use QR column pivoting on combined state matrix to select the best 44 units across both A and B, then build corrected merged GRU.
import numpy as np

# Load state data
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)

n, T, _ = A_state.shape
N = n * T

# Flatten
A_h_flat = A_state.reshape(N, 64)
B_h_flat = B_state.reshape(N, 64)
x_flat = inputs.reshape(N, 8)

# Combine state matrices: shape (N, 128)
H_comb = np.concatenate([A_h_flat, B_h_flat], axis=1)

# QR with column pivoting to select K=44 columns
K = 44
Q, R, pivot = np.linalg.qr(H_comb, mode='reduced', pivoting=True)
selected_cols = pivot[:K]  # indices 0..127. 0..63 are A units, 64..127 are B units.
selected_cols = np.sort(selected_cols)
A_selected = selected_cols[selected_cols < 64]
B_selected = selected_cols[selected_cols >= 64] - 64  # convert to 0..63
print(f"Selected {len(A_selected)} units from A: {A_selected}")
print(f"Selected {len(B_selected)} units from B: {B_selected}")

# Load source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def build_corrected_subnet_from_selection(W_ih, W_hh, b_ih, b_hh, V, c, hp_flat, x_flat, h_flat, S):
    H = 64
    K = len(S)
    D = np.setdiff1d(np.arange(H), S)
    print(f"  Building subnet with {K} units, dropped {len(D)}")
    
    h_S = hp_flat[:, S]
    h_D = hp_flat[:, D]
    N = h_S.shape[0]
    
    def gate_correction(W_gate, S, D, h_S, h_D, x_flat, use_x=True):
        Y = h_D @ W_gate[np.ix_(S, D)].T  # (N, K)
        if use_x:
            X = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
        else:
            X = np.concatenate([h_S, np.ones((N,1))], axis=1)
        coeff = np.linalg.lstsq(X, Y, rcond=None)[0]
        if use_x:
            C_h = coeff[:K, :].T  # (K, K)
            C_x = coeff[K:K+8, :].T  # (K, 8)
            b_corr = coeff[K+8, :]  # (K,)
            return C_h, C_x, b_corr
        else:
            C_h = coeff[:K, :].T
            b_corr = coeff[K, :]
            return C_h, np.zeros((K, 8)), b_corr
    
    # r gate
    W_hr = W_hh[:H]
    C_r_h, C_r_x, b_r_corr = gate_correction(W_hr, S, D, h_S, h_D, x_flat, True)
    # z gate
    W_hz = W_hh[H:2*H]
    C_z_h, C_z_x, b_z_corr = gate_correction(W_hz, S, D, h_S, h_D, x_flat, True)
    # n gate inner term
    W_hn = W_hh[2*H:]
    C_n_h, C_n_x, b_n_corr = gate_correction(W_hn, S, D, h_S, h_D, x_flat, False)  # no x for inner term? Actually the inner term is W_hn h + b_hn; it doesn't have x. But we can still use x to predict it.
    # Better to include x because x affects h_D which affects W_hn h_D.
    C_n_h, C_n_x, b_n_corr = gate_correction(W_hn, S, D, h_S, h_D, x_flat, True)
    
    # Build reduced weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    
    # r
    W_ih_new[:K] = W_ih[:H][S, :] + C_r_x
    b_ih_new[:K] = b_ih[:H][S]
    W_hh_new[:K] = W_hr[np.ix_(S, S)] + C_r_h
    b_hh_new[:K] = b_hh[:H][S] + b_r_corr
    # z
    W_ih_new[K:2*K] = W_ih[H:2*H][S, :] + C_z_x
    b_ih_new[K:2*K] = b_ih[H:2*H][S]
    W_hh_new[K:2*K] = W_hz[np.ix_(S, S)] + C_z_h
    b_hh_new[K:2*K] = b_hh[H:2*H][S] + b_z_corr
    # n
    W_ih_new[2*K:] = W_ih[2*H:][S, :] + C_n_x
    b_ih_new[2*K:] = b_ih[2*H:][S]
    W_hh_new[2*K:] = W_hn[np.ix_(S, S)] + C_n_h
    b_hh_new[2*K:] = b_hh[2*H:][S] + b_n_corr
    
    # Output correction
    Y_out = h_D @ V[:, D].T  # (N, 4)
    X_out = np.concatenate([h_S, x_flat, np.ones((N,1))], axis=1)
    coeff_out = np.linalg.lstsq(X_out, Y_out, rcond=None)[0]
    V_corr = coeff_out[:K, :].T  # (4, K)
    c_corr = coeff_out[K+8, :]  # (4,)  wait: coeff_out shape (K+9, 4)? Actually X_out has K+8+1 cols, so coeff_out is (K+9, 4). The last row is intercept.
    # Let's redo: X_out = [h_S, x_flat, ones], coeff_out = lstsq(X_out, Y_out). coeff_out shape (K+8+1, 4).
    # Actually, we want to predict Y_out from h_S and x_flat. We'll include x_flat because it might help predict the dropped units' output contribution.
    V_corr = coeff_out[:K, :].T
    # We also get a coefficient for x, but output equation y = V h + c doesn't have x. We can ignore the x part, or we can add it to c? Actually, the x part is a function of x; we can't add it to c which is constant. So we should not use x for output correction. Let's redo without x.
    X_out2 = np.concatenate([h_S, np.ones((N,1))], axis=1)
    coeff_out2 = np.linalg.lstsq(X_out2, Y_out, rcond=None)[0]  # (K+1, 4)
    V_corr = coeff_out2[:K, :].T  # (4, K)
    c_corr = coeff_out2[K, :]  # (4,)
    
    V_new = V[:, S] + V_corr
    c_new = c + c_corr
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new

# Build for A
print("\nBuilding A subnet...")
W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r = build_corrected_subnet_from_selection(
    A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_h_flat, x_flat, A_state.reshape(N,64), A_selected)

print("\nBuilding B subnet...")
W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r = build_corrected_subnet_from_selection(
    B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_h_flat, x_flat, B_state.reshape(N,64), B_selected)

# Merge
K_A = len(A_selected)
K_B = len(B_selected)
H_new = K_A + K_B

W_ih_m = np.zeros((3*H_new, 8))
W_hh_m = np.zeros((3*H_new, H_new))
b_ih_m = np.zeros(3*H_new)
b_hh_m = np.zeros(3*H_new)
V_m = np.zeros((8, H_new))
c_m = np.zeros(8)

def fill_block(W_ih_dst, W_hh_dst, b_ih_dst, b_hh_dst,
               W_ih_src, W_hh_src, b_ih_src, b_hh_src, start_row, start_col, K):
    # r
    W_ih_dst[start_row:start_row+K] = W_ih_src[:K]
    W_hh_dst[start_row:start_row+K, start_col:start_col+K] = W_hh_src[:K]
    b_ih_dst[start_row:start_row+K] = b_ih_src[:K]
    b_hh_dst[start_row:start_row+K] = b_hh_src[:K]
    # z
    z_dst = H_new + start_row
    W_ih_dst[z_dst:z_dst+K] = W_ih_src[K:2*K]
    W_hh_dst[z_dst:z_dst+K, start_col:start_col+K] = W_hh_src[K:2*K]
    b_ih_dst[z_dst:z_dst+K] = b_ih_src[K:2*K]
    b_hh_dst[z_dst:z_dst+K] = b_hh_src[K:2*K]
    # n
    n_dst = 2*H_new + start_row
    W_ih_dst[n_dst:n_dst+K] = W_ih_src[2*K:3*K]
    W_hh_dst[n_dst:n_dst+K, start_col:start_col+K] = W_hh_src[2*K:3*K]
    b_ih_dst[n_dst:n_dst+K] = b_ih_src[2*K:3*K]
    b_hh_dst[n_dst:n_dst+K] = b_hh_src[2*K:3*K]

fill_block(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, 0, 0, K_A)
fill_block(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, K_A, K_A, K_B)

V_m[:4, :K_A] = V_A_r
V_m[4:, K_A:K_A+K_B] = V_B_r
c_m[:4] = c_A_r
c_m[4:] = c_B_r

np.savez('/work/answer.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
print(f"\nSaved merged GRU with K_A={K_A}, K_B={K_B}")
