# WHY: Compute open-loop reconstruction errors for weighted PCA with various K, and test closed-loop with mixed exact/compressed units.
import numpy as np

# Load data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']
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
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def weighted_pca_basis(X, C, K):
    D = X.shape[1]
    CtC = C.T @ C
    temp = CtC @ X.T
    M = X.T @ temp.T
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    basis = eigvecs[:, :K]
    return basis, eigvals

def open_loop_error(name, W_ih, W_hh, V, c_out, state, out, X):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H_N = state[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = state[:, :, plastic].reshape(-1, len(plastic))
    y_true = out.reshape(-1, 4)
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    mean_N = np.mean(H_N, axis=0)
    H_centered = H_N - mean_N
    
    # Build C matrix
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])
    
    # Weighted PCA basis
    basis, eigvals = weighted_pca_basis(H_centered, C, 16)
    
    print(f"\n=== {name} Weighted PCA open-loop errors ===")
    print("K | E      | F      | eig sum tail")
    for K in range(1, 17):
        basis_K = basis[:, :K]
        Z = H_centered @ basis_K
        H_N_approx = mean_N + Z @ basis_K.T
        y_approx = H_N_approx @ V_N.T + H_P @ V_P.T + c_out
        mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
        y_mean = np.mean(y_true, axis=0)
        denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
        E = np.sqrt(mse / denom)
        
        last_mask = np.zeros(y_true.shape[0], dtype=bool)
        n_seq = 8
        T_len = 256
        for s in range(n_seq):
            last_mask[s*T_len+192:s*T_len+256] = True
        mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
        y_mean_last = np.mean(y_true[last_mask], axis=0)
        denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
        F = np.sqrt(mse_last / denom_last)
        
        tail_sum = np.sum(eigvals[K:])
        print(f"{K:2d} | {E:.6f} | {F:.6f} | {tail_sum:.2f}")

open_loop_error("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_V'], arrays['A_c'], A_state, A_out, X)
open_loop_error("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_V'], arrays['B_c'], B_state, B_out, X)
