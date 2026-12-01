# WHY: Check the stability of the PCA-corrected candidates by computing their spectral radii.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize_reduced(W_ih, W_hh, b_ih, b_hh, H):
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = tanh(b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    eps = 1e-6
    A = np.zeros((H, H))
    x0 = np.zeros(W_ih.shape[1])
    for j in range(H):
        hp = h.copy(); hp[j] += eps
        r_p = sigmoid(b_ih[:H] + W_ih[:H] @ x0 + W_hh[:H] @ hp + b_hh[:H])
        z_p = sigmoid(b_ih[H:2*H] + W_ih[H:2*H] @ x0 + W_hh[H:2*H] @ hp + b_hh[H:2*H])
        n_p = tanh(b_ih[2*H:] + W_ih[2*H:] @ x0 + r_p * (W_hh[2*H:] @ hp + b_hh[2*H:]))
        Fp = (1 - z_p) * n_p + z_p * hp
        hm = h.copy(); hm[j] -= eps
        r_m = sigmoid(b_ih[:H] + W_ih[:H] @ x0 + W_hh[:H] @ hm + b_hh[:H])
        z_m = sigmoid(b_ih[H:2*H] + W_ih[H:2*H] @ x0 + W_hh[H:2*H] @ hm + b_hh[H:2*H])
        n_m = tanh(b_ih[2*H:] + W_ih[2*H:] @ x0 + r_m * (W_hh[2*H:] @ hm + b_hh[2*H:]))
        Fm = (1 - z_m) * n_m + z_m * hm
        A[:, j] = (Fp - Fm) / (2*eps)
    return A, h

for fname in ['pca_corr_22_22', 'pca_corr_24_20']:
    data = np.load(f'/work/{fname}.npz')
    W_ih = data['W_ih']; W_hh = data['W_hh']; b_ih = data['b_ih']; b_hh = data['b_hh']
    # Extract A part (first 22 or 24 units) and B part
    # The layout: H_new = 44. A units 0..K_A-1, B units K_A..43.
    # For fname, K_A is the first number.
    K_A = int(fname.split('_')[-2])
    K_B = int(fname.split('_')[-1])
    H_new = K_A + K_B
    for part, offset, K in [('A', 0, K_A), ('B', K_A, K_B)]:
        # Build sub-matrices
        r_rows = np.arange(offset, offset+K)
        z_rows = np.arange(H_new + offset, H_new + offset + K)
        n_rows = np.arange(2*H_new + offset, 2*H_new + offset + K)
        W_ih_sub = np.zeros((3*K, 8))
        W_ih_sub[:K] = W_ih[r_rows]
        W_ih_sub[K:2*K] = W_ih[z_rows]
        W_ih_sub[2*K:] = W_ih[n_rows]
        W_hh_sub = np.zeros((3*K, K))
        W_hh_sub[:K] = W_hh[r_rows][:, offset:offset+K]
        W_hh_sub[K:2*K] = W_hh[z_rows][:, offset:offset+K]
        W_hh_sub[2*K:] = W_hh[n_rows][:, offset:offset+K]
        b_ih_sub = np.zeros(3*K)
        b_ih_sub[:K] = b_ih[r_rows]
        b_ih_sub[K:2*K] = b_ih[z_rows]
        b_ih_sub[2*K:] = b_ih[n_rows]
        b_hh_sub = np.zeros(3*K)
        b_hh_sub[:K] = b_hh[r_rows]
        b_hh_sub[K:2*K] = b_hh[z_rows]
        b_hh_sub[2*K:] = b_hh[n_rows]
        A_mat, h_fp = linearize_reduced(W_ih_sub, W_hh_sub, b_ih_sub, b_hh_sub, K)
        eigvals = np.linalg.eigvals(A_mat)
        max_abs = np.max(np.abs(eigvals))
        unstable = np.sum(np.abs(eigvals) > 1)
        print(f"{fname} {part} K={K}: max|eig|={max_abs:.6f}, unstable={unstable}")
