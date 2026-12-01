# WHY: Implement weighted PCA (output-weighted) to improve compression.
import numpy as np

# Load data and arrays as before
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
A_out = data['A__outputs']
B_state = data['B__state']
B_out = data['B__outputs']

arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass
if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic = np.where(is_plastic)[0]
    non_plastic = np.where(~is_plastic)[0]
    return plastic, non_plastic

def build_output_matrix_C(W_ih, W_hh, V):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H = 64
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    V_N = V[:, non_plastic]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])
    return C, plastic, non_plastic

def weighted_pca(comp, K):
    mean_N = comp['mean_N']
    H_centered = comp['H_centered']  # (N, K_full)
    C = comp['C']  # (out_dim, K_full)
    # We want basis to minimize ||C @ H_centered - C @ Z @ basis.T||_F^2
    # This is equivalent to PCA on C @ H_centered.
    # Let Y = C @ H_centered.T  # (out_dim, N)
    # SVD of Y: Y = U @ S @ Vt
    # The right singular vectors of Y are the eigenvectors of H_centered^T C^T C H_centered.
    # The optimal basis for H_centered is the leading eigenvectors of H_centered^T C^T C H_centered.
    # Let's compute that matrix.
    M = H_centered.T @ (C.T @ C) @ H_centered  # (K_full, K_full)
    # But this might be large. Instead, we can do SVD of C @ H_centered.T (size out_dim x N) and then project.
    Y = C @ H_centered.T  # (out_dim, N)
    U_y, S_y, Vt_y = np.linalg.svd(Y, full_matrices=False)
    # The optimal basis for the rows of C @ H_centered is Vt_y.T (the right singular vectors).
    # But we need a basis for H_centered. The mapping from H_centered to Y is C. The best low-rank approximation of H_centered that minimizes the output error is given by the leading eigenvectors of H_centered^T C^T C H_centered.
    # We can compute the eigenvalue decomposition of M (which is K_full x K_full, at most 48).
    eigvals, eigvecs = np.linalg.eigh(M)
    # Sort descending (since eigh returns ascending)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    # Take top K eigenvectors as basis
    basis = eigvecs[:, :K]  # (K_full, K)
    # Reconstruct compressed states: Z = H_centered @ basis  (N, K)
    # Then H_approx = mean_N + Z @ basis.T
    # Output error:
    H_approx = mean_N + H_centered @ basis @ basis.T
    Y_approx = C @ H_approx.T
    Y_true = C @ H_centered.T + C @ mean_N.reshape(-1,1)  # Actually Y_true = C @ H_true.T, but we already have C @ mean_N as constant.
    # Let's just compute the reconstruction error in H and output.
    return basis, eigvals

# Build C matrices
C_A, plastic_A, non_plastic_A = build_output_matrix_C(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_V'])
C_B, plastic_B, non_plastic_B = build_output_matrix_C(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_V'])

# Compute centered non-plastic states
H_N_A_flat = A_state[:, :, non_plastic_A].reshape(-1, len(non_plastic_A))
mean_N_A = np.mean(H_N_A_flat, axis=0)
H_centered_A = H_N_A_flat - mean_N_A

H_N_B_flat = B_state[:, :, non_plastic_B].reshape(-1, len(non_plastic_B))
mean_N_B = np.mean(H_N_B_flat, axis=0)
H_centered_B = H_N_B_flat - mean_N_B

comp_A = {'mean_N': mean_N_A, 'H_centered': H_centered_A, 'C': C_A}
comp_B = {'mean_N': mean_N_B, 'H_centered': H_centered_B, 'C': C_B}

print("Weighted PCA for A:")
basis_A, eigvals_A = weighted_pca(comp_A, 16)
print("Eigenvalues of H^T C^T C H (top 10):", eigvals_A[:10])

print("\nWeighted PCA for B:")
basis_B, eigvals_B = weighted_pca(comp_B, 16)
print("Eigenvalues (top 10):", eigvals_B[:10])

# Compute output error for different K
def eval_weighted_pca(comp, C, V, c_out, H_true, plastic, non_plastic, mean_N, basis, K):
    H_N = H_true[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = H_true[:, :, plastic].reshape(-1, len(plastic))
    y_true = np.load('/work/pass_1.npz')[f'{prefix}__outputs'].reshape(-1, 4)
    # Use basis
    basis_K = basis[:, :K]
    H_centered = H_N - mean_N
    Z = H_centered @ basis_K
    H_N_approx = mean_N + Z @ basis_K.T
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    y_approx = H_N_approx @ V_N.T + H_P @ V_P.T + c_out
    mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    last_mask[-256*8 + 192*8:] = True
    mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    return E, F

print("\nA Weighted PCA errors:")
for K in range(2, 17):
    E, F = eval_weighted_pca(comp_A, C_A, arrays['A_V'], arrays['A_c'], A_state, plastic_A, non_plastic_A, mean_N_A, basis_A, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}")

print("\nB Weighted PCA errors:")
for K in range(2, 17):
    E, F = eval_weighted_pca(comp_B, C_B, arrays['B_V'], arrays['B_c'], B_state, plastic_B, non_plastic_B, mean_N_B, basis_B, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}")
