# WHY: Grid search over kept plastic units and compressed units to estimate optimal configuration.
import numpy as np

# Load data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')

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

def build_system_and_evaluate(W_ih, W_hh, b_ih, b_hh, V, c_out, state_true, out_true, X, keep_plastic, K_comp, use_weighted_pca=True):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P_all = len(plastic)
    K_all = len(non_plastic)
    
    # Drop plastic units not in keep_plastic
    dropped = np.setdiff1d(plastic, keep_plastic)
    kept_indices = [np.where(plastic == u)[0][0] for u in keep_plastic]
    kept_indices = np.array(kept_indices)
    P_kept = len(keep_plastic)
    
    # Extract true states
    H_N_true = state_true[:, :, non_plastic].reshape(-1, K_all)  # (N, K_all)
    H_P_true_all = state_true[:, :, plastic].reshape(-1, P_all)  # (N, P_all)
    H_P_kept = H_P_true_all[:, kept_indices]  # (N, P_kept)
    
    # Non-plastic linear system matrices
    b_ir = b_ih[:64]
    b_iz = b_ih[64:128]
    b_hr = b_hh[:64]
    b_hz = b_hh[64:128]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[128:192]
    W_hn_all = W_hh[128:192]
    b_in_all = b_ih[128:192]
    b_hn_all = b_hh[128:192]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP_all = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    A_NP = A_NP_all[:, kept_indices]  # (K_all, P_kept)
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    # Output matrices
    V_N = V[:, non_plastic]  # (4, K_all)
    V_P_all = V[:, plastic]
    V_P = V_P_all[:, kept_indices]  # (4, P_kept)
    
    # Connections to plastic gates (for the full plastic set, but we only need for kept)
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    # We'll need these for the PCA weighting
    W_hr_PN = W_hr[plastic][:, non_plastic]  # (P_all, K_all)
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    W_hr_PN_kept = W_hr_PN[kept_indices, :]  # (P_kept, K_all)
    W_hz_PN_kept = W_hz_PN[kept_indices, :]
    W_hn_PN_kept = W_hn_PN[kept_indices, :]
    
    # Build C for weighted PCA
    C = np.vstack([V_N, W_hr_PN_kept, W_hz_PN_kept, W_hn_PN_kept])  # (4+3*P_kept, K_all)
    
    # PCA basis
    mean_N = np.mean(H_N_true, axis=0)
    H_centered = H_N_true - mean_N
    
    if use_weighted_pca:
        CtC = C.T @ C
        temp = CtC @ H_centered.T
        M = H_centered.T @ temp.T
        eigvals, eigvecs = np.linalg.eigh(M)
        idx = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, idx]
        basis = eigvecs[:, :K_comp]
    else:
        U_svd, S_svd, Vt_svd = np.linalg.svd(H_centered, full_matrices=False)
        basis = Vt_svd[:K_comp].T  # (K_all, K_comp)
    
    # Reduced dynamics
    A_red = basis.T @ A_NN @ basis  # (K_comp, K_comp)
    B_red_P = basis.T @ A_NP  # (K_comp, P_kept)
    B_red_x = basis.T @ B_N  # (K_comp, 8)
    c_red = basis.T @ (A_NN @ mean_N + c_N - mean_N)
    
    V_red = V_N @ basis  # (4, K_comp)
    V_const = V_N @ mean_N  # (4,)
    
    # Simulate causal linear system
    n_seq, T_len = X.shape[:2]
    Z = np.zeros((n_seq * T_len, K_comp))
    for s in range(n_seq):
        z = np.zeros(K_comp)
        for t in range(T_len):
            u = np.concatenate([X[s, t], H_P_kept[s*T_len + t]])
            z = A_red @ z + B_red_x @ X[s, t] + B_red_P @ H_P_kept[s*T_len + t] + c_red
            Z[s*T_len + t] = z
    
    # Reconstruct non-plastic states
    H_N_approx = mean_N + Z @ basis.T  # (N, K_all)
    
    # Total output
    y_approx = H_N_approx @ V_N.T + H_P_kept @ V_P.T + c_out + V_const
    y_true = out_true.reshape(-1, 4)
    
    # Compute errors
    mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    for s in range(n_seq):
        last_mask[s*T_len + 192:s*T_len + 256] = True
    mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    return E, F

# First, determine plastic unit importance for dropping
def rank_plastic_units(W_ih, W_hh, b_ih, b_hh, V, state, out, X):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    
    # For each plastic unit, compute error if dropped (set to 0) and non-plastic kept exact
    H_N = state[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = state[:, :, plastic].reshape(-1, P)
    y_true = out.reshape(-1, 4)
    V_N = V[:, non_plastic]
    V_P_all = V[:, plastic]
    c_out = arrays['A_c'] if 'A' in str(W_ih.shape) else arrays['B_c']  # hacky
    
    # Baseline output
    y_base = H_N @ V_N.T + H_P @ V_P_all.T + c_out
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    
    errors = []
    for i in range(P):
        H_P_mod = H_P.copy()
        H_P_mod[:, i] = 0.0
        y_mod = H_N @ V_N.T + H_P_mod @ V_P_all.T + c_out
        mse = np.mean(np.sum((y_mod - y_base)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        errors.append((plastic[i], rel_err))
    
    errors.sort(key=lambda x: x[1])
    return errors  # ascending error (smallest error = least important)

print("Ranking A plastic units...")
rank_A = rank_plastic_units(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state, A_out, X)
print("A plastic units (least important first):")
for u, e in rank_A:
    print(f"  unit {u}: error={e:.6f}")

print("\nRanking B plastic units...")
rank_B = rank_plastic_units(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state, B_out, X)
print("B plastic units (least important first):")
for u, e in rank_B:
    print(f"  unit {u}: error={e:.6f}")

# Now grid search
print("\nGrid search for optimal (P_A, P_B, K_A, K_B):")
results = []
for drop_A in range(0, 5):  # drop up to 4 plastic from A
    keep_A = [u for u, _ in rank_A[drop_A:]]  # keep the most important
    P_A_kept = len(keep_A)
    for drop_B in range(0, 5):
        keep_B = [u for u, _ in rank_B[drop_B:]]
        P_B_kept = len(keep_B)
        # Remaining units for compression
        remaining = 44 - P_A_kept - P_B_kept
        if remaining < 2:
            continue
        # Allocate compression: try different splits
        for K_A in range(1, remaining):
            K_B = remaining - K_A
            if K_A < 1 or K_B < 1:
                continue
            if K_A > len(get_plastic_nonplastic(arrays['A_W_ih'])[1]) or K_B > len(get_plastic_nonplastic(arrays['B_W_ih'])[1]):
                continue
            try:
                E_A, F_A = build_system_and_evaluate(
                    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                    arrays['A_V'], arrays['A_c'], A_state, A_out, X, keep_A, K_A, use_weighted_pca=True)
                E_B, F_B = build_system_and_evaluate(
                    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                    arrays['B_V'], arrays['B_c'], B_state, B_out, X, keep_B, K_B, use_weighted_pca=True)
                max_E = max(E_A, E_B)
                max_F = max(F_A, F_B)
                if max_E < 0.1 and max_F < 0.1:
                    print(f"P_A={P_A_kept}, P_B={P_B_kept}, K_A={K_A}, K_B={K_B}: E_A={E_A:.4f}, F_A={F_A:.4f}, E_B={E_B:.4f}, F_B={F_B:.4f}")
                results.append((max(max_E, max_F), E_A, F_A, E_B, F_B, P_A_kept, P_B_kept, K_A, K_B))
            except Exception as e:
                pass

if results:
    results.sort(key=lambda x: x[0])
    print("\nBest configurations:")
    for r in results[:10]:
        print(f"  max(E,F)={r[0]:.4f} | E_A={r[1]:.4f} F_A={r[2]:.4f} E_B={r[3]:.4f} F_B={r[4]:.4f} | P_A={r[5]} P_B={r[6]} K_A={r[7]} K_B={r[8]}")
