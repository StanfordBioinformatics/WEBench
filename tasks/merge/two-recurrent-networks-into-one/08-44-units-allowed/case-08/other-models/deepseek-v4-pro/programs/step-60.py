# WHY: Investigate stability of PCA-projected GRU by computing its linearized Jacobian around the fixed point.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize_reduced(W_ih, W_hh, b_ih, b_hh, H):
    # Find fixed point
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = tanh(b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    
    # Jacobian at fixed point (x=0)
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

# Load the weight-PCA reduced networks for A and B
for name in ['wt_pca_22_22']:
    data = np.load(f'/work/{name}.npz')
    W_ih = data['W_ih']; W_hh = data['W_hh']; b_ih = data['b_ih']; b_hh = data['b_hh']
    # Split into A and B parts
    # The network has 44 units: first 22 are A, next 22 are B
    # But the dynamics are block-diagonal, so we can analyze A and B separately.
    for part, offset, K in [('A', 0, 22), ('B', 22, 22)]:
        # Extract sub-matrices for this part
        # r gate rows
        r_rows = np.arange(offset, offset+K)
        z_rows = np.arange(44 + offset, 44 + offset + K)
        n_rows = np.arange(88 + offset, 88 + offset + K)
        # Input weights
        W_ih_sub = np.zeros((3*K, 8))
        W_ih_sub[:K] = W_ih[r_rows]
        W_ih_sub[K:2*K] = W_ih[z_rows]
        W_ih_sub[2*K:] = W_ih[n_rows]
        # Recurrent weights
        W_hh_sub = np.zeros((3*K, K))
        W_hh_sub[:K] = W_hh[r_rows][:, offset:offset+K]
        W_hh_sub[K:2*K] = W_hh[z_rows][:, offset:offset+K]
        W_hh_sub[2*K:] = W_hh[n_rows][:, offset:offset+K]
        # Biases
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
        print(f"{name} {part}: max |eig| = {max_abs:.6f}, spectral radius = {max_abs:.6f}")
        if max_abs > 1:
            print(f"  UNSTABLE! Number of unstable eigenvalues: {np.sum(np.abs(eigvals) > 1)}")
        # Print top 5 magnitudes
        top_idx = np.argsort(-np.abs(eigvals))[:5]
        print(f"  Top eigenvalues: {eigvals[top_idx]} (magnitudes: {np.abs(eigvals[top_idx])})")
