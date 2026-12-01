# WHY: Grid search with least-squares fitting to find a configuration with low open-loop error, then test closed-loop.
import numpy as np

# Load data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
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

def rank_plastic_units(source_name, W_ih, W_hh, b_ih, b_hh, V, state, out):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H_N = state[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = state[:, :, plastic].reshape(-1, len(plastic))
    y_true = out.reshape(-1, 4)
    V_N = V[:, non_plastic]
    V_P_all = V[:, plastic]
    c_out = arrays['A_c'] if 'A' in source_name else arrays['B_c']
    y_base = H_N @ V_N.T + H_P @ V_P_all.T + c_out
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    errors = []
    for i in range(len(plastic)):
        H_P_mod = H_P.copy()
        H_P_mod[:, i] = 0.0
        y_mod = H_N @ V_N.T + H_P_mod @ V_P_all.T + c_out
        mse = np.mean(np.sum((y_mod - y_base)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        errors.append((plastic[i], rel_err))
    errors.sort(key=lambda x: x[1])
    return errors

rank_A = rank_plastic_units("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state, A_out)
rank_B = rank_plastic_units("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state, B_out)

def fit_reduced_model(W_ih, W_hh, b_ih, b_hh, V, c_out, state, out, X, K_comp, keep_plastic):
    H = 64
    plastic_all, non_plastic = get_plastic_nonplastic(W_ih)
    # Filter to keep_plastic
    plastic = np.array([u for u in plastic_all if u in keep_plastic])
    if len(plastic) == 0:
        return None
    P = len(plastic)
    K = len(non_plastic)
    
    H_N = state[:, :, non_plastic].reshape(-1, K)
    H_P = state[:, :, plastic].reshape(-1, P)
    y_true = out.reshape(-1, 4)
    N = H_N.shape[0]
    n_seq = X.shape[0]
    T_len = X.shape[1]
    
    # PCA on non-plastic states
    mean_N = np.mean(H_N, axis=0)
    H_centered = H_N - mean_N
    U_svd, S_svd, Vt_svd = np.linalg.svd(H_centered, full_matrices=False)
    basis = Vt_svd[:K_comp].T  # (K, K_comp)
    
    Z = H_centered @ basis  # (N, K_comp)
    
    # Shift data for one-step prediction
    mask = np.ones(N, dtype=bool)
    for s in range(n_seq):
        mask[s*T_len + T_len - 1] = False
    Z_curr = Z[mask]
    Z_next = np.zeros_like(Z_curr)
    H_P_curr = H_P[mask]
    X_curr = X.reshape(-1, 8)[mask]
    y_curr = y_true[mask]
    
    idx = 0
    for s in range(n_seq):
        for t in range(T_len - 1):
            Z_next[idx] = Z[s*T_len + t + 1]
            idx += 1
    
    # Fit dynamics: Z_next = A Z_curr + B_x X_curr + B_P H_P_curr + c
    design = np.hstack([Z_curr, X_curr, H_P_curr, np.ones((Z_curr.shape[0], 1))])
    # Ridge regression for stability
    lam = 1e-3
    n_cols = design.shape[1]
    coeffs = np.linalg.solve(design.T @ design + lam * np.eye(n_cols), design.T @ Z_next)
    A_red = coeffs[:K_comp, :].T
    B_red_x = coeffs[K_comp:K_comp+8, :].T
    B_red_P = coeffs[K_comp+8:K_comp+8+P, :].T
    c_red = coeffs[-1, :]
    
    # Check stability and adjust if needed
    eig_A = np.linalg.eigvals(A_red)
    max_eig = np.max(np.abs(eig_A))
    if max_eig > 0.99:
        # Increase regularization until stable
        for _ in range(10):
            lam *= 2
            coeffs = np.linalg.solve(design.T @ design + lam * np.eye(n_cols), design.T @ Z_next)
            A_red = coeffs[:K_comp, :].T
            eig_A = np.linalg.eigvals(A_red)
            if np.max(np.abs(eig_A)) < 0.99:
                break
        B_red_x = coeffs[K_comp:K_comp+8, :].T
        B_red_P = coeffs[K_comp+8:K_comp+8+P, :].T
        c_red = coeffs[-1, :]
        max_eig = np.max(np.abs(np.linalg.eigvals(A_red)))
    
    # Fit output: y = V_z Z + V_P H_P + c_total
    design_y = np.hstack([Z_curr, H_P_curr, np.ones((Z_curr.shape[0], 1))])
    coeffs_y = np.linalg.lstsq(design_y, y_curr, rcond=None)[0]
    V_red = coeffs_y[:K_comp, :].T
    V_P = coeffs_y[K_comp:K_comp+P, :].T
    c_total = coeffs_y[-1, :]
    
    # Fit plastic gate contributions from non-plastic
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    delta_r = H_N @ W_hr_PN.T  # (N, P)
    delta_z = H_N @ W_hz_PN.T
    delta_n = H_N @ W_hn_PN.T
    
    design_delta = np.hstack([Z_curr, np.ones((Z_curr.shape[0], 1))])
    # Fit each delta
    coeffs_dr = np.linalg.lstsq(design_delta, delta_r[mask], rcond=None)[0]
    W_hr_red = coeffs_dr[:K_comp, :].T
    b_hr_const = coeffs_dr[-1, :]
    
    coeffs_dz = np.linalg.lstsq(design_delta, delta_z[mask], rcond=None)[0]
    W_hz_red = coeffs_dz[:K_comp, :].T
    b_hz_const = coeffs_dz[-1, :]
    
    coeffs_dn = np.linalg.lstsq(design_delta, delta_n[mask], rcond=None)[0]
    W_hn_red = coeffs_dn[:K_comp, :].T
    b_hn_const = coeffs_dn[-1, :]
    
    # Extract plastic weights for kept units
    W_ir_P = W_ih[:H][plastic]
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_ih[2*H:3*H][plastic]
    b_ir_P = b_ih[:H][plastic]
    b_iz_P = b_ih[H:2*H][plastic]
    b_in_P = b_ih[2*H:3*H][plastic]
    b_hr_P = b_hh[:H][plastic]
    b_hz_P = b_hh[H:2*H][plastic]
    b_hn_P = b_hh[2*H:3*H][plastic]
    
    W_hr_PP = W_hr[plastic][:, plastic]
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    
    return {
        'K_comp': K_comp, 'P': P,
        'plastic': plastic, 'non_plastic': non_plastic,
        'basis': basis, 'mean_N': mean_N,
        'A_red': A_red, 'B_red_x': B_red_x, 'B_red_P': B_red_P, 'c_red': c_red,
        'V_red': V_red, 'V_P': V_P, 'c_total': c_total,
        'W_hr_red': W_hr_red, 'W_hz_red': W_hz_red, 'W_hn_red': W_hn_red,
        'b_hr_const': b_hr_const, 'b_hz_const': b_hz_const, 'b_hn_const': b_hn_const,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'max_eig': max_eig,
    }

def build_and_evaluate_openloop(fit_A, fit_B, X, A_state, B_state, A_out, B_out):
    # Simulate the linear dynamics using true plastic states to get open-loop compressed states
    # Then reconstruct output and compare.
    n_seq, T_len = X.shape[:2]
    K_A = fit_A['K_comp']
    K_B = fit_B['K_comp']
    P_A = fit_A['P']
    P_B = fit_B['P']
    
    # True plastic states
    H_P_A = A_state[:, :, fit_A['plastic']].reshape(-1, P_A)
    H_P_B = B_state[:, :, fit_B['plastic']].reshape(-1, P_B)
    
    # Simulate A compressed
    Z_A = np.zeros((n_seq * T_len, K_A))
    z = np.zeros(K_A)
    for t in range(n_seq * T_len):
        s = t // T_len
        step = t % T_len
        x = X[s, step]
        z_next = fit_A['A_red'] @ z + fit_A['B_red_x'] @ x + fit_A['B_red_P'] @ H_P_A[t] + fit_A['c_red']
        Z_A[t] = z_next
        z = z_next
    
    # Simulate B compressed
    Z_B = np.zeros((n_seq * T_len, K_B))
    z = np.zeros(K_B)
    for t in range(n_seq * T_len):
        s = t // T_len
        step = t % T_len
        x = X[s, step]
        z_next = fit_B['A_red'] @ z + fit_B['B_red_x'] @ x + fit_B['B_red_P'] @ H_P_B[t] + fit_B['c_red']
        Z_B[t] = z_next
        z = z_next
    
    # Reconstruct outputs
    y_A_pred = Z_A @ fit_A['V_red'].T + H_P_A @ fit_A['V_P'].T + fit_A['c_total']
    y_B_pred = Z_B @ fit_B['V_red'].T + H_P_B @ fit_B['V_P'].T + fit_B['c_total']
    
    y_A_true = A_out.reshape(-1, 4)
    y_B_true = B_out.reshape(-1, 4)
    
    def compute_E_F(y_pred, y_true):
        mse = np.mean(np.sum((y_pred - y_true)**2, axis=1))
        y_mean = np.mean(y_true, axis=0)
        denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
        E = np.sqrt(mse / denom)
        last_mask = np.zeros(y_true.shape[0], dtype=bool)
        for s in range(n_seq):
            last_mask[s*T_len + 192:s*T_len + 256] = True
        mse_last = np.mean(np.sum((y_pred[last_mask] - y_true[last_mask])**2, axis=1))
        y_mean_last = np.mean(y_true[last_mask], axis=0)
        denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
        F = np.sqrt(mse_last / denom_last)
        return E, F
    
    E_A, F_A = compute_E_F(y_A_pred, y_A_true)
    E_B, F_B = compute_E_F(y_B_pred, y_B_true)
    return E_A, F_A, E_B, F_B, fit_A['max_eig'], fit_B['max_eig']

# Grid search
print("Grid searching configurations...")
results = []
for drop_A in range(0, 4):
    keep_A = [u for u, _ in rank_A[drop_A:]]
    for drop_B in range(0, 4):
        keep_B = [u for u, _ in rank_B[drop_B:]]
        remaining = 44 - len(keep_A) - len(keep_B)
        if remaining < 2:
            continue
        for K_A in range(2, min(remaining, 18)):
            K_B = remaining - K_A
            if K_B < 2 or K_B > 18:
                continue
            try:
                fit_A = fit_reduced_model(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                                          arrays['A_V'], arrays['A_c'], A_state, A_out, X, K_A, keep_A)
                fit_B = fit_reduced_model(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                                          arrays['B_V'], arrays['B_c'], B_state, B_out, X, K_B, keep_B)
                if fit_A is None or fit_B is None:
                    continue
                E_A, F_A, E_B, F_B, max_eig_A, max_eig_B = build_and_evaluate_openloop(
                    fit_A, fit_B, X, A_state, B_state, A_out, B_out)
                max_E = max(E_A, E_B)
                max_F = max(F_A, F_B)
                if max_E < 0.1:
                    print(f"drop_A={drop_A} drop_B={drop_B} K_A={K_A} K_B={K_B}: E_A={E_A:.4f} F_A={F_A:.4f} E_B={E_B:.4f} F_B={F_B:.4f} max_eig=({max_eig_A:.4f},{max_eig_B:.4f})")
                results.append((max(max_E, max_F), E_A, F_A, E_B, F_B, drop_A, drop_B, K_A, K_B, fit_A, fit_B, max_eig_A, max_eig_B))
            except Exception as e:
                pass

if results:
    results.sort(key=lambda x: x[0])
    print("\nTop 10 configurations by max(E,F):")
    for i, r in enumerate(results[:10]):
        print(f"  {i}: max={r[0]:.4f} | E_A={r[1]:.4f} F_A={r[2]:.4f} E_B={r[3]:.4f} F_B={r[4]:.4f} | drop_A={r[5]} drop_B={r[6]} K_A={r[7]} K_B={r[8]} max_eig=({r[10]:.4f},{r[11]:.4f})")
    
    # Pick the best
    best = results[0]
    fit_A = best[9]
    fit_B = best[10]
    drop_A = best[5]
    drop_B = best[6]
    K_A = best[7]
    K_B = best[8]
    print(f"\nBest config: drop_A={drop_A} drop_B={drop_B} K_A={K_A} K_B={K_B}")
else:
    print("No results found!")
