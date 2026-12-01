# WHY: Evaluate the separate PCA merged GRU (pass 5) against A and B, and compute weighted PCA bases.
import numpy as np

data5 = np.load('/work/pass_5.npz')
A_out = data5['A__outputs']
answer_out = data5['answer__outputs']
data1 = np.load('/work/pass_1.npz')
B_out = data1['B__outputs']

my_A = answer_out[:, :, 0:4]
my_B = answer_out[:, :, 4:8]

def compute_metrics(y_true, y_pred):
    n_seq, T, k = y_true.shape
    y_true_flat = y_true.reshape(-1, k)
    y_pred_flat = y_pred.reshape(-1, k)
    mse = np.mean(np.sum((y_pred_flat - y_true_flat)**2, axis=1))
    y_mean = np.mean(y_true_flat, axis=0)
    denom = np.mean(np.sum((y_true_flat - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    last_slice = slice(192, 256)
    y_true_last = y_true[:, last_slice, :].reshape(-1, k)
    y_pred_last = y_pred[:, last_slice, :].reshape(-1, k)
    mse_last = np.mean(np.sum((y_pred_last - y_true_last)**2, axis=1))
    y_mean_last = np.mean(y_true_last, axis=0)
    denom_last = np.mean(np.sum((y_true_last - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    return E, F

E_A, F_A = compute_metrics(A_out, my_A)
E_B, F_B = compute_metrics(B_out, my_B)
print(f"Separate PCA: E_A={E_A:.6f}, F_A={F_A:.6f}, E_B={E_B:.6f}, F_B={F_B:.6f}")

# Now compute weighted PCA for A and B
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
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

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
    # X: (N, D) centered
    D = X.shape[1]
    CtC = C.T @ C  # (D,D)
    temp = CtC @ X.T  # (D, N)
    M = X.T @ temp.T  # (D, D)
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    basis = eigvecs[:, :K]
    return basis, eigvals

# Load state data
data_state = np.load('/work/pass_1.npz')
A_state = data_state['A__state']
B_state = data_state['B__state']

# Build C and data for A
C_A, plastic_A, non_plastic_A = build_C(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_V'])
X_A = A_state[:, :, non_plastic_A].reshape(-1, len(non_plastic_A))
mean_A = np.mean(X_A, axis=0)
X_A_c = X_A - mean_A

C_B, plastic_B, non_plastic_B = build_C(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_V'])
X_B = B_state[:, :, non_plastic_B].reshape(-1, len(non_plastic_B))
mean_B = np.mean(X_B, axis=0)
X_B_c = X_B - mean_B

# Compute weighted PCA bases
print("\nWeighted PCA eigenvalues A (top 10):")
basis_A_w, eigvals_A_w = weighted_pca_basis(X_A_c, C_A, 16)
print(eigvals_A_w[:10])

print("\nWeighted PCA eigenvalues B (top 10):")
basis_B_w, eigvals_B_w = weighted_pca_basis(X_B_c, C_B, 16)
print(eigvals_B_w[:10])

# Now evaluate the error using weighted PCA basis for reconstruction
def eval_weighted(K_A, K_B):
    basis_A_k = basis_A_w[:, :K_A]
    basis_B_k = basis_B_w[:, :K_B]
    
    # A reconstruction
    H_N_A_flat = A_state[:, :, non_plastic_A].reshape(-1, len(non_plastic_A))
    H_P_A_flat = A_state[:, :, plastic_A].reshape(-1, len(plastic_A))
    Z_A = (H_N_A_flat - mean_A) @ basis_A_k
    H_A_approx = mean_A + Z_A @ basis_A_k.T
    V_N_A = arrays['A_V'][:, non_plastic_A]
    V_P_A = arrays['A_V'][:, plastic_A]
    y_A_approx = H_A_approx @ V_N_A.T + H_P_A_flat @ V_P_A.T + arrays['A_c']
    y_A_true = data1['A__outputs'].reshape(-1, 4)
    
    # B reconstruction
    H_N_B_flat = B_state[:, :, non_plastic_B].reshape(-1, len(non_plastic_B))
    H_P_B_flat = B_state[:, :, plastic_B].reshape(-1, len(plastic_B))
    Z_B = (H_N_B_flat - mean_B) @ basis_B_k
    H_B_approx = mean_B + Z_B @ basis_B_k.T
    V_N_B = arrays['B_V'][:, non_plastic_B]
    V_P_B = arrays['B_V'][:, plastic_B]
    y_B_approx = H_B_approx @ V_N_B.T + H_P_B_flat @ V_P_B.T + arrays['B_c']
    y_B_true = data1['B__outputs'].reshape(-1, 4)
    
    def E_F(y_pred, y_true):
        mse = np.mean(np.sum((y_pred - y_true)**2, axis=1))
        y_mean = np.mean(y_true, axis=0)
        denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
        E = np.sqrt(mse / denom)
        n_seq = 8
        T = 256
        last_mask = np.zeros(y_true.shape[0], dtype=bool)
        for s in range(n_seq):
            last_mask[s*T+192:s*T+256] = True
        mse_last = np.mean(np.sum((y_pred[last_mask] - y_true[last_mask])**2, axis=1))
        y_mean_last = np.mean(y_true[last_mask], axis=0)
        denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
        F = np.sqrt(mse_last / denom_last)
        return E, F
    
    E_A, F_A = E_F(y_A_approx, y_A_true)
    E_B, F_B = E_F(y_B_approx, y_B_true)
    return E_A, F_A, E_B, F_B

print("\nWeighted PCA reconstruction errors (using true plastic states):")
for K_A in range(2, 17):
    for K_B in range(2, 17):
        E_A, F_A, E_B, F_B = eval_weighted(K_A, K_B)
        if K_A == 6 and K_B == 6:
            print(f"  K_A={K_A}, K_B={K_B}: E_A={E_A:.6f}, F_A={F_A:.6f}, E_B={E_B:.6f}, F_B={F_B:.6f}  <--")
        elif K_A in [5,6,7] and K_B in [5,6,7]:
            print(f"  K_A={K_A}, K_B={K_B}: E_A={E_A:.6f}, F_A={F_A:.6f}, E_B={E_B:.6f}, F_B={F_B:.6f}")
