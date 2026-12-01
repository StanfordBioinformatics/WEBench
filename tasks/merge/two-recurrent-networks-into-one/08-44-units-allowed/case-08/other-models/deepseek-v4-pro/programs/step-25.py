# WHY: Build reduced GRU for source A using PCA on recorded states (no centering) and test various K to see error curve.
import numpy as np

# Load data
pass1 = np.load('/work/pass_1.npz')
inputs = np.load('/work/inputs.npy')
A_state = pass1['A__state']  # (8, 256, 64)
B_state = pass1['B__state']
A_outputs = pass1['A__outputs']

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']

H = 64
n, T, _ = A_state.shape

# Flatten states for PCA (no centering)
A_flat = A_state.reshape(-1, H)  # (n*T, 64)
# SVD
U, s, Vt = np.linalg.svd(A_flat, full_matrices=False)
# U is (n*T, n*T) but we only need left singular vectors of the covariance? Actually, A_flat is (N, 64) with N > 64, so U is (N, N), but we can compute the right singular vectors from the covariance matrix.
# More efficient: compute eigenvectors of A_flat^T A_flat (64x64)
cov = A_flat.T @ A_flat  # (64,64)
eigvals, eigvecs = np.linalg.eigh(cov)  # ascending
# sort descending
idx = np.argsort(-eigvals)
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]  # (64,64) orthonormal
U_K = eigvecs  # this is the PCA basis (columns are principal directions)

# For a given K, create reduced GRU
def create_reduced_GRU(W_ih, W_hh, b_ih, b_hh, V, c, U_K, K):
    H_orig = 64
    Q = U_K[:, :K]  # (64, K)
    P = Q.T  # (K, 64)
    
    # New weights
    # r gate
    W_ir = W_ih[:H_orig]  # (64,8)
    W_hr = W_hh[:H_orig]  # (64,64)
    b_ir = b_ih[:H_orig]
    b_hr = b_hh[:H_orig]
    new_W_ir = P @ W_ir  # (K,8)
    new_W_hr = P @ W_hr @ Q  # (K,K)
    new_b_ir = P @ b_ir
    new_b_hr = P @ b_hr
    
    # z gate
    W_iz = W_ih[H_orig:2*H_orig]
    W_hz = W_hh[H_orig:2*H_orig]
    b_iz = b_ih[H_orig:2*H_orig]
    b_hz = b_hh[H_orig:2*H_orig]
    new_W_iz = P @ W_iz
    new_W_hz = P @ W_hz @ Q
    new_b_iz = P @ b_iz
    new_b_hz = P @ b_hz
    
    # n gate
    W_in = W_ih[2*H_orig:]
    W_hn = W_hh[2*H_orig:]
    b_in = b_ih[2*H_orig:]
    b_hn = b_hh[2*H_orig:]
    new_W_in = P @ W_in
    new_W_hn = P @ W_hn @ Q
    new_b_in = P @ b_in
    new_b_hn = P @ b_hn
    
    # Output
    new_V = V @ Q  # (4, K)
    new_c = c  # no mean correction needed since we didn't subtract mean
    
    # Assemble into GRU parameter arrays
    H_new = K
    W_ih_new = np.zeros((3*H_new, 8))
    W_hh_new = np.zeros((3*H_new, H_new))
    b_ih_new = np.zeros(3*H_new)
    b_hh_new = np.zeros(3*H_new)
    
    # r
    W_ih_new[:H_new] = new_W_ir
    W_hh_new[:H_new] = new_W_hr
    b_ih_new[:H_new] = new_b_ir
    b_hh_new[:H_new] = new_b_hr
    # z
    W_ih_new[H_new:2*H_new] = new_W_iz
    W_hh_new[H_new:2*H_new] = new_W_hz
    b_ih_new[H_new:2*H_new] = new_b_iz
    b_hh_new[H_new:2*H_new] = new_b_hz
    # n
    W_ih_new[2*H_new:] = new_W_in
    W_hh_new[2*H_new:] = new_W_hn
    b_ih_new[2*H_new:] = new_b_in
    b_hh_new[2*H_new:] = new_b_hn
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, new_V, new_c

# Create reduced GRUs for A with various K and save
for K in [10, 15, 20, 25, 30, 35, 40, 44]:
    W_ih_r, W_hh_r, b_ih_r, b_hh_r, V_r, c_r = create_reduced_GRU(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, U_K, K)
    np.savez(f'/work/A_reduced_K{K}.npz', W_ih=W_ih_r, W_hh=W_hh_r, b_ih=b_ih_r, b_hh=b_hh_r, V=V_r, c=c_r)
    print(f"Saved A_reduced_K{K}.npz with H={K}")

# Also save full A (64) as reference (just copy original)
np.savez('/work/A_full.npz', W_ih=A_W_ih, W_hh=A_W_hh, b_ih=A_b_ih, b_hh=A_b_hh, V=A_V, c=A_c)
print("Saved A_full.npz")
