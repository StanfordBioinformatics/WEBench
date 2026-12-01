# WHY: Perform PCA on non-plastic states of A and B, and compute output error when projecting to lower dimension.
import numpy as np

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

def pca_reduce(source_name, W_ih, W_hh, b_ih, b_hh, V, c_out, state_true, out_true, K):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H_N = state_true[:, :, non_plastic].reshape(-1, len(non_plastic))  # (N, 48)
    H_P = state_true[:, :, plastic].reshape(-1, len(plastic))
    y_true = out_true.reshape(-1, 4)
    
    # PCA on non-plastic states (centered)
    mean_N = np.mean(H_N, axis=0)
    H_centered = H_N - mean_N
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    # Keep top K components
    U_k = U[:, :K]  # (N, K)
    # Actually, the basis vectors are Vt[:K].T (right singular vectors)
    basis = Vt[:K].T  # (48, K)
    
    # Project states
    z = H_centered @ basis  # (N, K)
    H_N_approx = mean_N + z @ basis.T  # (N, 48)
    
    # Output using approximate non-plastic states
    V_N = V[:, non_plastic]  # (4, 48)
    V_P = V[:, plastic]  # (4, 16)
    y_approx = H_N_approx @ V_N.T + H_P @ V_P.T + c_out
    mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    # Last quarter
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    last_mask[-256*8 + 192*8:] = True
    mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    return E, F, basis, mean_N, S

# Test PCA for A
print("A PCA reduction:")
for K in range(2, 17):
    E, F, basis, mean_N, S = pca_reduce("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                                          arrays['A_V'], arrays['A_c'], A_state, A_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, singular value sum tail={np.sum(S[K:]):.4f}")

print("\nB PCA reduction:")
for K in range(2, 17):
    E, F, basis, mean_N, S = pca_reduce("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                                          arrays['B_V'], arrays['B_c'], B_state, B_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, singular value sum tail={np.sum(S[K:]):.4f}")
