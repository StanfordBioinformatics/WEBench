# WHY: Fit reduced models with least squares, ensure stability, simulate open-loop, and build final GRU.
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

def fit_source_model(W_ih, W_hh, b_ih, b_hh, V, c_out, state, out, X, K_comp, keep_plastic=None):
    H = 64
    plastic_all, non_plastic = get_plastic_nonplastic(W_ih)
    if keep_plastic is None:
        keep_plastic = plastic_all
    plastic = np.array(keep_plastic)
    P = len(plastic)
    K = len(non_plastic)
    
    # True states
    H_N = state[:, :, non_plastic].reshape(-1, K)  # (N, K)
    H_P = state[:, :, plastic].reshape(-1, P)
    y_true = out.reshape(-1, 4)
    N, T_len = H_N.shape[0], state.shape[1]
    n_seq = state.shape[0]
    
    # PCA basis for compression
    mean_N = np.mean(H_N, axis=0)
    H_centered = H_N - mean_N
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    basis = Vt[:K_comp].T  # (K, K_comp)
    
    # Project true states to get compressed trajectory
    Z = H_centered @ basis  # (N, K_comp)
    
    # Prepare one-step prediction data
    mask = np.ones(N, dtype=bool)
    for s in range(n_seq):
        mask[s*T_len + T_len - 1] = False
    M = np.sum(mask)
    
    Z_curr = Z[mask]  # (M, K_comp)
    Z_next = np.zeros((M, K_comp))
    H_P_curr = H_P[mask]
    X_curr = X.reshape(-1, 8)[mask]
    y_curr = y_true[mask]
    
    idx = 0
    for s in range(n_seq):
        for t in range(T_len - 1):
            Z_next[idx] = Z[s*T_len + t + 1]
            idx += 1
    
    # Fit dynamics with ridge regression for stability
    design = np.hstack([Z_curr, X_curr, H_P_curr, np.ones((M, 1))])
    lam = 1e-6
    n_cols = design.shape[1]
    
    # Iterative ridge to ensure stability
    for _ in range(20):
        coeffs = np.linalg.solve(design.T @ design + lam * np.eye(n_cols), design.T @ Z_next)
        A_red = coeffs[:K_comp, :].T
        eig_A = np.linalg.eigvals(A_red)
        max_eig = np.max(np.abs(eig_A))
        if max_eig < 0.995:
            break
        lam *= 2
    else:
        # If still unstable, project eigenvalues
        Ua, Sa, Vha = np.linalg.svd(A_red)
        Sa = np.minimum(Sa, 0.99)
        A_red = Ua @ np.diag(Sa) @ Vha
        # Re-fit other components with fixed A_red? Not necessary; the error might be acceptable.
    
    B_red_x = coeffs[K_comp:K_comp+8, :].T
    B_red_P = coeffs[K_comp+8:K_comp+8+P, :].T
    c_red = coeffs[-1, :]
    
    # Fit output mapping
    design_y = np.hstack([Z_curr, H_P_curr, np.ones((M, 1))])
    coeffs_y = np.linalg.lstsq(design_y, y_curr, rcond=None)[0]
    V_red = coeffs_y[:K_comp, :].T  # (4, K_comp)
    V_P = coeffs_y[K_comp:K_comp+P, :].T  # (4, P)
    c_total = coeffs_y[-1, :]  # (4,)
    
    # Fit plastic gate contributions from compressed states
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    delta_r = H_N @ W_hr_PN.T  # (N, P)
    delta_z = H_N @ W_hz_PN.T
    delta_n = H_N @ W_hn_PN.T
    
    design_d = np.hstack([Z_curr, np.ones((M, 1))])
    coeffs_dr = np.linalg.lstsq(design_d, delta_r[mask], rcond=None)[0]
    W_hr_red = coeffs_dr[:K_comp, :].T
    b_hr_const = coeffs_dr[-1, :]
    
    coeffs_dz = np.linalg.lstsq(design_d, delta_z[mask], rcond=None)[0]
    W_hz_red = coeffs_dz[:K_comp, :].T
    b_hz_const = coeffs_dz[-1, :]
    
    coeffs_dn = np.linalg.lstsq(design_d, delta_n[mask], rcond=None)[0]
    W_hn_red = coeffs_dn[:K_comp, :].T
    b_hn_const = coeffs_dn[-1, :]
    
    # Extract original plastic weights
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
    
    # Simulate open-loop to compute error
    Z_sim = np.zeros((N, K_comp))
    z = np.zeros(K_comp)
    for t in range(N):
        s = t // T_len
        step = t % T_len
        x = X[s, step]
        z_next = A_red @ z + B_red_x @ x + B_red_P @ H_P[t] + c_red
        Z_sim[t] = z_next
        z = z_next
    y_sim = Z_sim @ V_red.T + H_P @ V_P.T + c_total
    
    mse = np.mean(np.sum((y_sim - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    
    last_mask = np.zeros(N, dtype=bool)
    for s in range(n_seq):
        last_mask[s*T_len + 192:s*T_len + 256] = True
    mse_last = np.mean(np.sum((y_sim[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    
    return {
        'K_comp': K_comp, 'P': P,
        'plastic': plastic, 'non_plastic': non_plastic,
        'A_red': A_red, 'B_red_x': B_red_x, 'B_red_P': B_red_P, 'c_red': c_red,
        'V_red': V_red, 'V_P': V_P, 'c_total': c_total,
        'W_hr_red': W_hr_red, 'W_hz_red': W_hz_red, 'W_hn_red': W_hn_red,
        'b_hr_const': b_hr_const, 'b_hz_const': b_hz_const, 'b_hn_const': b_hn_const,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'E_ol': E, 'F_ol': F, 'max_eig': max_eig,
    }

# Rank plastic units to decide drops
def rank_plastic(W_ih, W_hh, b_ih, b_hh, V, c_out, state, out):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    H_N = state[:, :, non_plastic].reshape(-1, len(non_plastic))
    H_P = state[:, :, plastic].reshape(-1, len(plastic))
    y_true = out.reshape(-1, 4)
    V_N = V[:, non_plastic]
    V_P_all = V[:, plastic]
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

rank_A = rank_plastic(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], arrays['A_c'], A_state, A_out)
rank_B = rank_plastic(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], arrays['B_c'], B_state, B_out)

# Try different configurations
configs = []
for drop_A in [0, 2, 4]:
    keep_A = [u for u, _ in rank_A[drop_A:]]
    for drop_B in [0, 2, 4]:
        keep_B = [u for u, _ in rank_B[drop_B:]]
        rem = 44 - len(keep_A) - len(keep_B)
        if rem < 4:
            continue
        # Allocate compression proportionally to error? We'll just try equal split.
        for K_A in range(4, rem):
            K_B = rem - K_A
            if K_B < 4:
                continue
            # Fit models
            try:
                fit_A = fit_source_model(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                                        arrays['A_V'], arrays['A_c'], A_state, A_out, X, K_A, keep_A)
                fit_B = fit_source_model(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                                        arrays['B_V'], arrays['B_c'], B_state, B_out, X, K_B, keep_B)
                max_E = max(fit_A['E_ol'], fit_B['E_ol'])
                max_F = max(fit_A['F_ol'], fit_B['F_ol'])
                configs.append((max_E, max_F, drop_A, drop_B, K_A, K_B, fit_A, fit_B))
            except Exception as e:
                pass

configs.sort(key=lambda x: (x[0], x[1]))
print("Top 10 configurations (by max E_ol):")
for i, (max_E, max_F, dA, dB, KA, KB, fit_A, fit_B) in enumerate(configs[:10]):
    print(f"  drop_A={dA} drop_B={dB} K_A={KA} K_B={KB}: E_A={fit_A['E_ol']:.4f} F_A={fit_A['F_ol']:.4f} E_B={fit_B['E_ol']:.4f} F_B={fit_B['F_ol']:.4f} max_eig=({fit_A['max_eig']:.4f},{fit_B['max_eig']:.4f})")

# Pick the best
best = configs[0]
fit_A = best[6]
fit_B = best[7]
K_A = best[4]
K_B = best[5]
print(f"\nBest config: drop_A={best[2]} drop_B={best[3]} K_A={K_A} K_B={K_B}")
print(f"  E_A_ol={fit_A['E_ol']:.6f}, F_A_ol={fit_A['F_ol']:.6f}")
print(f"  E_B_ol={fit_B['E_ol']:.6f}, F_B_ol={fit_B['F_ol']:.6f}")

# Build the merged GRU
def assemble_gru(fit_A, fit_B):
    H_total = 44
    P_A = fit_A['P']
    P_B = fit_B['P']
    K_A = fit_A['K_comp']
    K_B = fit_B['K_comp']
    
    A_pl_start = 0
    A_comp_start = P_A
    B_pl_start = P_A + K_A
    B_comp_start = P_A + K_A + P_B
    
    W_ih = np.zeros((3*H_total, 8))
    W_hh = np.zeros((3*H_total, H_total))
    b_ih = np.zeros(3*H_total)
    b_hh = np.zeros(3*H_total)
    V = np.zeros((8, H_total))
    c = np.zeros(8)
    
    def assign(start, n, gate, W_i, W_h, b_i, b_h):
        off = {'r':0, 'z':H_total, 'n':2*H_total}[gate]
        for i in range(n):
            idx = start + i
            W_ih[off+idx] = W_i[i]
            W_hh[off+idx] = W_h[i]
            b_ih[off+idx] = b_i[i]
            b_hh[off+idx] = b_h[i]
    
    def build_W_hh(own, comp, start_own, start_comp, n_own, n_comp):
        n = own.shape[0]
        rows = np.zeros((n, H_total))
        rows[:, start_own:start_own+n_own] = own
        if n_comp > 0:
            rows[:, start_comp:start_comp+n_comp] = comp
        return rows
    
    # A Plastic
    W_hh_r = build_W_hh(fit_A['W_hr_PP'], fit_A['W_hr_red'], A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'r', fit_A['W_ir_P'], W_hh_r, fit_A['b_ir_P'], fit_A['b_hr_P'] + fit_A['b_hr_const'])
    W_hh_z = build_W_hh(fit_A['W_hz_PP'], fit_A['W_hz_red'], A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'z', fit_A['W_iz_P'], W_hh_z, fit_A['b_iz_P'], fit_A['b_hz_P'] + fit_A['b_hz_const'])
    W_hh_n = build_W_hh(fit_A['W_hn_PP'], fit_A['W_hn_red'], A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'n', fit_A['W_in_P'], W_hh_n, fit_A['b_in_P'], fit_A['b_hn_P'] + fit_A['b_hn_const'])
    
    # A Compressed
    assign(A_comp_start, K_A, 'r', np.zeros((K_A,8)), np.zeros((K_A, H_total)), np.full(K_A, 10.0), np.zeros(K_A))
    assign(A_comp_start, K_A, 'z', np.zeros((K_A,8)), np.zeros((K_A, H_total)), np.full(K_A, -10.0), np.zeros(K_A))
    W_hh_n_c = np.zeros((K_A, H_total))
    W_hh_n_c[:, A_pl_start:A_pl_start+P_A] = fit_A['B_red_P']
    W_hh_n_c[:, A_comp_start:A_comp_start+K_A] = fit_A['A_red']
    assign(A_comp_start, K_A, 'n', fit_A['B_red_x'], W_hh_n_c, fit_A['c_red'], np.zeros(K_A))
    
    # B Plastic
    W_hh_r = build_W_hh(fit_B['W_hr_PP'], fit_B['W_hr_red'], B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'r', fit_B['W_ir_P'], W_hh_r, fit_B['b_ir_P'], fit_B['b_hr_P'] + fit_B['b_hr_const'])
    W_hh_z = build_W_hh(fit_B['W_hz_PP'], fit_B['W_hz_red'], B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'z', fit_B['W_iz_P'], W_hh_z, fit_B['b_iz_P'], fit_B['b_hz_P'] + fit_B['b_hz_const'])
    W_hh_n = build_W_hh(fit_B['W_hn_PP'], fit_B['W_hn_red'], B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'n', fit_B['W_in_P'], W_hh_n, fit_B['b_in_P'], fit_B['b_hn_P'] + fit_B['b_hn_const'])
    
    # B Compressed
    assign(B_comp_start, K_B, 'r', np.zeros((K_B,8)), np.zeros((K_B, H_total)), np.full(K_B, 10.0), np.zeros(K_B))
    assign(B_comp_start, K_B, 'z', np.zeros((K_B,8)), np.zeros((K_B, H_total)), np.full(K_B, -10.0), np.zeros(K_B))
    W_hh_n_c = np.zeros((K_B, H_total))
    W_hh_n_c[:, B_pl_start:B_pl_start+P_B] = fit_B['B_red_P']
    W_hh_n_c[:, B_comp_start:B_comp_start+K_B] = fit_B['A_red']
    assign(B_comp_start, K_B, 'n', fit_B['B_red_x'], W_hh_n_c, fit_B['c_red'], np.zeros(K_B))
    
    # Output
    V[0:4, A_pl_start:A_pl_start+P_A] = fit_A['V_P']
    V[0:4, A_comp_start:A_comp_start+K_A] = fit_A['V_red']
    c[0:4] = fit_A['c_total']
    V[4:8, B_pl_start:B_pl_start+P_B] = fit_B['V_P']
    V[4:8, B_comp_start:B_comp_start+K_B] = fit_B['V_red']
    c[4:8] = fit_B['c_total']
    
    return W_ih, W_hh, b_ih, b_hh, V, c

W_ih, W_hh, b_ih, b_hh, V, c = assemble_gru(fit_A, fit_B)

# Check
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")

print("Max abs values:")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    print(f"  {name}: {np.max(np.abs(arr)):.6f}")

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved best fitted GRU.")
