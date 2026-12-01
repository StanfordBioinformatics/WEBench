# WHY: Compute open-loop errors for separate PCA with various K to determine minimal K needed for E<0.05.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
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

def pca_reduce(source_name, W_ih, V, c_out, state, out, K):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H_N = state[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = state[:, :, plastic].reshape(-1, len(plastic))
    y_true = out.reshape(-1, 4)
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    
    mean_N = np.mean(H_N, axis=0)
    H_centered = H_N - mean_N
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    basis = Vt[:K].T  # (48, K)
    
    Z = H_centered @ basis
    H_N_approx = mean_N + Z @ basis.T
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
    
    return E, F, S

print("A PCA open-loop errors:")
for K in range(2, 17):
    E, F, S = pca_reduce("A", arrays['A_W_ih'], arrays['A_V'], arrays['A_c'], A_state, A_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, S_sum_tail={np.sum(S[K:]):.4f}")

print("\nB PCA open-loop errors:")
for K in range(2, 17):
    E, F, S = pca_reduce("B", arrays['B_W_ih'], arrays['B_V'], arrays['B_c'], B_state, B_out, K)
    print(f"  K={K}: E={E:.6f}, F={F:.6f}, S_sum_tail={np.sum(S[K:]):.4f}")
