# WHY: Fix weighted PCA computation and compute optimal bases for A and B non-plastic states.
import numpy as np

# Load data and arrays
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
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

def build_C(W_ih, W_hh, V):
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

def weighted_pca_basis(X, C, K):
    # X: (N, D) centered data
    # C: (M, D) output matrix
    # Compute M = X^T C^T C X (D,D)
    D = X.shape[1]
    CtC = C.T @ C  # (D,D)
    # M = X.T @ CtC @ X
    # Compute temp = CtC @ X.T (D, N)
    temp = CtC @ X.T
    M = X.T @ temp.T  # (D, D)
    # Eigenvalue decomposition
    eigvals, eigvecs = np.linalg.eigh(M)
    # eigh returns ascending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    basis = eigvecs[:, :K]
    return basis, eigvals

# Build C and data for A
C_A, plastic_A, non_plastic_A = build_C(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_V'])
X_A = A_state[:, :, non_plastic_A].reshape(-1, len(non_plastic_A))  # (N, 48)
mean_A = np.mean(X_A, axis=0)
X_A_centered = X_A - mean_A

# For B
C_B, plastic_B, non_plastic_B = build_C(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_V'])
X_B = B_state[:, :, non_plastic_B].reshape(-1, len(non_plastic_B))
mean_B = np.mean(X_B, axis=0)
X_B_centered = X_B - mean_B

print("A: computing weighted PCA basis...")
basis_A, eigvals_A = weighted_pca_basis(X_A_centered, C_A, 16)
print("Top 10 eigenvalues:", eigvals_A[:10])

print("\nB: computing weighted PCA basis...")
basis_B, eigvals_B = weighted_pca_basis(X_B_centered, C_B, 16)
print("Top 10 eigenvalues:", eigvals_B[:10])

# Evaluate output error for different K using this basis
def eval_basis(name, X_centered, mean_vec, basis, C, V, c_out, plastic, non_plastic, state_true, out_true, K):
    X_full = state_true[:, :, non_plastic].reshape(-1, len(non_plastic))
    X_cent = X_full - mean_vec
    H_P = state_true[:, :, plastic].reshape(-1, len(plastic))
    y_true = out_true.reshape(-1, 4)
    
    basis_K = basis[:, :K]
    Z = X_cent @ basis_K  # (N, K)
    X_approx = mean_vec + Z @ basis_K.T
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    y_approx = X_approx @ V_N.T + H_P @ V_P.T + c_out
    
    mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    # Last quarter
    n_seq = state_true.shape[0]
    T = state_true.shape[1]
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    for s in range(n_seq):
        start = s*T + 192
        end = s*T + 256
        last_mask[start:end] = True
    mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    return E, F

print("\nA Weighted PCA errors:")
for K in range(2, 17):
    E, F = eval_basis("A", X_A_centered, mean_A, basis_A, C_A, arrays['A_V'], arrays['A_c'],
                       plastic_A, non_plastic_A, A_state, A_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, eig_sum_tail={np.sum(eigvals_A[K:]):.4f}")

print("\nB Weighted PCA errors:")
for K in range(2, 17):
    E, F = eval_basis("B", X_B_centered, mean_B, basis_B, C_B, arrays['B_V'], arrays['B_c'],
                       plastic_B, non_plastic_B, B_state, B_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, eig_sum_tail={np.sum(eigvals_B[K:]):.4f}")
