# WHY: Build reduced GRUs using weight-only PCA (eigenvectors of combined gate and output covariance) and fixed-point bias correction.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

H = 64

def compute_weight_pca_basis(W_hh, V, K):
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    # L = sum of W_g^T W_g + V^T V
    L = W_hr.T @ W_hr + W_hz.T @ W_hz + W_hn.T @ W_hn + V.T @ V
    eigvals, eigvecs = np.linalg.eigh(L)  # ascending
    # Sort descending
    idx = np.argsort(-eigvals)
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    Q = eigvecs[:, :K]  # (64, K)
    P = Q.T  # (K, 64)
    return P, Q, eigvals

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, P, Q):
    K = P.shape[0]
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    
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
        
        W_ih_new[dst] = P @ W_ih_gate
        W_hh_new[dst] = P @ W_hh_gate @ Q
        b_ih_new[dst] = P @ b_ih_gate
        b_hh_new[dst] = P @ b_hh_gate
    
    V_new = V @ Q
    c_new = c.copy()
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, K):
    H_full = W_ih.shape[0] // 3
    # Use the same code but with variable H
    W_ir = W_ih[:K]; W_iz = W_ih[K:2*K]; W_in = W_ih[2*K:]
    W_hr = W_hh[:K]; W_hz = W_hh[K:2*K]; W_hn = W_hh[2*K:]
    b_ir = b_ih[:K]; b_iz = b_ih[K:2*K]; b_in = b_ih[2*K:]
    b_hr = b_hh[:K]; b_hz = b_hh[K:2*K]; b_hn = b_hh[2*K:]
    
    h = np.zeros(K)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    return h

def correct_c(W_ih, W_hh, b_ih, b_hh, V, c, P, Q, K):
    # Compute fixed point of full GRU
    h_fp_full = find_fixed_point(W_ih, W_hh, b_ih, b_hh, 64)
    # Compute output of full GRU at fixed point
    y_fp_full = V @ h_fp_full + c
    # Compute reduced GRU
    W_ih_r, W_hh_r, b_ih_r, b_hh_r, V_r, c_r = project_gru(W_ih, W_hh, b_ih, b_hh, V, c, P, Q)
    # Compute fixed point of reduced GRU
    h_fp_r = find_fixed_point(W_ih_r, W_hh_r, b_ih_r, b_hh_r, K)
    # Output of reduced GRU at its fixed point
    y_fp_r = V_r @ h_fp_r + c_r
    # Adjust c_r so that y_fp_r matches y_fp_full
    c_new = c_r + (y_fp_full - y_fp_r)
    return c_new, W_ih_r, W_hh_r, b_ih_r, b_hh_r, V_r

# Try various K_A, K_B such that K_A + K_B = 44
for K_A in range(20, 25):
    K_B = 44 - K_A
    print(f"\n=== K_A={K_A}, K_B={K_B} ===")
    P_A, Q_A, eigvals_A = compute_weight_pca_basis(A_W_hh, A_V, K_A)
    P_B, Q_B, eigvals_B = compute_weight_pca_basis(B_W_hh, B_V, K_B)
    
    c_A_new, W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r = correct_c(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, P_A, Q_A, K_A)
    c_B_new, W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r = correct_c(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, P_B, Q_B, K_B)
    
    # Merge
    H_new = 44
    W_ih_merge = np.zeros((3*H_new, 8))
    W_hh_merge = np.zeros((3*H_new, H_new))
    b_ih_merge = np.zeros(3*H_new)
    b_hh_merge = np.zeros(3*H_new)
    V_merge = np.zeros((8, H_new))
    c_merge = np.zeros(8)
    
    # A part
    for gate, offset_dst, offset_src in [('r', 0, 0), ('z', H_new, K_A), ('n', 2*H_new, 2*K_A)]:
        W_ih_merge[offset_dst:offset_dst+K_A] = W_ih_A_r[offset_src:offset_src+K_A]
        W_hh_merge[offset_dst:offset_dst+K_A, :K_A] = W_hh_A_r[offset_src:offset_src+K_A, :]
        b_ih_merge[offset_dst:offset_dst+K_A] = b_ih_A_r[offset_src:offset_src+K_A]
        b_hh_merge[offset_dst:offset_dst+K_A] = b_hh_A_r[offset_src:offset_src+K_A]
    
    # B part
    for gate, offset_dst, offset_src in [('r', K_A, 0), ('z', H_new+K_A, K_B), ('n', 2*H_new+K_A, 2*K_B)]:
        W_ih_merge[offset_dst:offset_dst+K_B] = W_ih_B_r[offset_src:offset_src+K_B]
        W_hh_merge[offset_dst:offset_dst+K_B, K_A:K_A+K_B] = W_hh_B_r[offset_src:offset_src+K_B, :]
        b_ih_merge[offset_dst:offset_dst+K_B] = b_ih_B_r[offset_src:offset_src+K_B]
        b_hh_merge[offset_dst:offset_dst+K_B] = b_hh_B_r[offset_src:offset_src+K_B]
    
    V_merge[:4, :K_A] = V_A_r
    V_merge[4:, K_A:K_A+K_B] = V_B_r
    c_merge[:4] = c_A_new
    c_merge[4:] = c_B_new
    
    # Save with K_A in filename
    np.savez(f'/work/answer_K{A}.npz', W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
    print(f"Saved /work/answer_K{A}.npz")
