# WHY: Fit the compressed dynamics and output matrices via least squares using the true states from pass 1.
import numpy as np

# Load data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']  # (8,256,4)
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')  # (8,256,8)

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

def fit_reduced_model(W_ih, W_hh, b_ih, b_hh, V, c_out, state_true, out_true, X, K_comp, keep_plastic=None):
    H = 64
    plastic_all, non_plastic = get_plastic_nonplastic(W_ih)
    if keep_plastic is None:
        keep_plastic = plastic_all
    plastic = np.array(keep_plastic)
    P = len(plastic)
    K = len(non_plastic)
    
    # Extract true states
    H_N_true = state_true[:, :, non_plastic].reshape(-1, K)  # (N, K)
    H_P_true = state_true[:, :, plastic].reshape(-1, P)  # (N, P)
    y_true = out_true.reshape(-1, 4)  # (N, 4)
    N = H_N_true.shape[0]
    T_len = X.shape[1]
    n_seq = X.shape[0]
    
    # Compute PCA basis for non-plastic states (joint? We'll do separate for each source)
    mean_N = np.mean(H_N_true, axis=0)
    H_centered = H_N_true - mean_N
    U_svd, S_svd, Vt_svd = np.linalg.svd(H_centered, full_matrices=False)
    basis = Vt_svd[:K_comp].T  # (K, K_comp)
    
    # Project states onto basis
    Z = H_centered @ basis  # (N, K_comp)
    
    # Build target for next step: Z_{t+1}
    # We need to shift Z by one time step. For each sequence, we drop the last step.
    Z_shifted = np.zeros_like(Z)
    for s in range(n_seq):
        idx_start = s * T_len
        Z_seq = Z[idx_start : idx_start + T_len]  # (T, K_comp)
        Z_shifted[idx_start : idx_start + T_len - 1] = Z_seq[1:]  # Z_{t+1} for t=0..T-2
        # Last step: we don't have next state, so we'll exclude it from fitting.
    
    # Inputs for fitting: u_t = [x_t, h^P_t, z_t]
    X_flat = X.reshape(-1, 8)  # (N, 8)
    # Build regression matrix: [z_t, x_t, h^P_t, 1] predicting z_{t+1}
    # We need to align: for each t (0 to T-2), we have z_t, x_t, h^P_t -> z_{t+1}
    # Let's construct the data excluding the last step of each sequence.
    mask = np.ones(N, dtype=bool)
    for s in range(n_seq):
        mask[s*T_len + T_len - 1] = False  # exclude last step of each sequence
    
    Z_current = Z[mask]  # (M, K_comp)
    X_current = X_flat[mask]  # (M, 8)
    H_P_current = H_P_true[mask]  # (M, P)
    Z_next = Z_shifted[mask]  # (M, K_comp)
    
    # Fit A_red, B_red_x, B_red_P, c_red
    # For each compressed dimension j, fit: Z_next[:, j] = A_red[j,:] @ Z_current.T + B_red_x[j,:] @ X_current.T + B_red_P[j,:] @ H_P_current.T + c_red[j]
    # We can do least squares jointly.
    # Design matrix: [Z_current, X_current, H_P_current, ones]
    M = Z_current.shape[0]
    design = np.hstack([Z_current, X_current, H_P_current, np.ones((M, 1))])  # (M, K_comp + 8 + P + 1)
    # Target: Z_next (M, K_comp)
    # Solve least squares with regularization to ensure stability
    # Use np.linalg.lstsq
    coeffs, _, _, _ = np.linalg.lstsq(design, Z_next, rcond=None)  # (K_comp+8+P+1, K_comp)
    # Extract matrices
    A_red = coeffs[:K_comp, :].T  # (K_comp, K_comp)
    B_red_x = coeffs[K_comp:K_comp+8, :].T  # (K_comp, 8)
    B_red_P = coeffs[K_comp+8:K_comp+8+P, :].T  # (K_comp, P)
    c_red = coeffs[-1, :]  # (K_comp,)
    
    # Check stability of A_red
    eig_A = np.linalg.eigvals(A_red)
    max_eig = np.max(np.abs(eig_A))
    print(f"  A_red max eigenvalue: {max_eig:.4f}")
    if max_eig > 0.999:
        print("  WARNING: A_red is unstable, adding regularization...")
        # We can re-fit with ridge regression (Tikhonov). Simple: add small penalty to diagonal of design.T @ design
        # Or we can just clip eigenvalues.
        # Let's do ridge via solving normal equations with penalty.
        lam = 1e-4
        I_design = np.eye(design.shape[1])
        coeffs = np.linalg.solve(design.T @ design + lam * I_design, design.T @ Z_next)
        A_red = coeffs[:K_comp, :].T
        B_red_x = coeffs[K_comp:K_comp+8, :].T
        B_red_P = coeffs[K_comp+8:K_comp+8+P, :].T
        c_red = coeffs[-1, :]
        eig_A = np.linalg.eigvals(A_red)
        print(f"  After regularization, max eigenvalue: {np.max(np.abs(eig_A)):.4f}")
    
    # Fit output matrix V_red and bias
    # We want: y_t = V_red z_t + V_P h^P_t + c_out + V_const
    # Actually, y_t = V_N @ h^N_t + V_P @ h^P_t + c_out
    # h^N_t = mean_N + basis @ z_t
    # So y_t = V_N @ mean_N + V_N @ basis @ z_t + V_P @ h^P_t + c_out
    # Let V_red = V_N @ basis, V_const = V_N @ mean_N
    # But we can also fit V_red and V_P directly from data to minimize output error.
    # Design: [z_t, h^P_t, 1] predicting y_t
    design_y = np.hstack([Z_current, H_P_current, np.ones((M, 1))])
    target_y = y_true[mask]  # (M, 4)
    coeffs_y, _, _, _ = np.linalg.lstsq(design_y, target_y, rcond=None)
    V_red = coeffs_y[:K_comp, :].T  # (4, K_comp)
    V_P = coeffs_y[K_comp:K_comp+P, :].T  # (4, P)
    c_total = coeffs_y[-1, :]  # (4,) = c_out + V_const (fitted jointly)
    
    # Also fit plastic gate pre-activations from compressed states
    # For the plastic gates, we need to predict:
    # r_pre = W_ir x + b_ir + W_hr h^N + W_hr h^P (but h^P is known, so we just need W_hr h^N part)
    # Actually, the plastic gates are computed from their own formulas. We need to provide the contribution from non-plastic states.
    # In our merged GRU, the plastic units receive input from compressed units via W_hr_PN_red, etc., plus their own plastic-to-plastic weights.
    # So we need to fit the mapping from z_t to the non-plastic contribution to each plastic gate pre-activation.
    # Let's extract the true non-plastic contribution to plastic gate pre-activations.
    # For each plastic unit i, the contribution from non-plastic is:
    # delta_r_i = sum_j W_hr_PN[i,j] * h^N_j
    # delta_z_i = sum_j W_hz_PN[i,j] * h^N_j
    # delta_n_i = sum_j W_hn_PN[i,j] * h^N_j
    # We can compute these from the true states and weights, and then fit a linear model from z_t to these deltas.
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]  # (P, K)
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    delta_r_true = H_N_true @ W_hr_PN.T  # (N, P)
    delta_z_true = H_N_true @ W_hz_PN.T
    delta_n_true = H_N_true @ W_hn_PN.T
    
    # Fit: delta = Z @ W_red.T + b_const
    design_delta = np.hstack([Z_current, np.ones((M, 1))])
    # For each delta type
    target_dr = delta_r_true[mask]
    coeffs_dr, _, _, _ = np.linalg.lstsq(design_delta, target_dr, rcond=None)
    W_hr_red = coeffs_dr[:K_comp, :].T  # (P, K_comp)
    b_hr_const = coeffs_dr[-1, :]  # (P,)
    
    target_dz = delta_z_true[mask]
    coeffs_dz, _, _, _ = np.linalg.lstsq(design_delta, target_dz, rcond=None)
    W_hz_red = coeffs_dz[:K_comp, :].T
    b_hz_const = coeffs_dz[-1, :]
    
    target_dn = delta_n_true[mask]
    coeffs_dn, _, _, _ = np.linalg.lstsq(design_delta, target_dn, rcond=None)
    W_hn_red = coeffs_dn[:K_comp, :].T
    b_hn_const = coeffs_dn[-1, :]
    
    # Also fit plastic-to-plastic weights? We can keep the original ones, or fit them too.
    # But the plastic-to-plastic weights are used in the actual gate computation. If we change the non-plastic contribution, the plastic dynamics might change. 
    # However, we are keeping the original plastic-to-plastic weights, and we've adjusted the non-plastic contribution to match the true deltas given the compressed states.
    # So the total pre-activation should be approximately correct.
    # We'll keep the original plastic-to-plastic weights.
    W_hr_PP = W_hr[plastic][:, plastic]  # (P,P)
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    
    # Also get original plastic biases and input weights
    W_ir_P = W_ih[:H][plastic]  # (P,8)
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_ih[2*H:3*H][plastic]
    b_ir_P = b_ih[:H][plastic]
    b_iz_P = b_ih[H:2*H][plastic]
    b_in_P = b_ih[2*H:3*H][plastic]
    b_hr_P = b_hh[:H][plastic]
    b_hz_P = b_hh[H:2*H][plastic]
    b_hn_P = b_hh[2*H:3*H][plastic]
    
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
    }

# Fit separate models for A and B
K_A = 6
K_B = 6
print("Fitting A...")
fit_A = fit_reduced_model(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                           arrays['A_V'], arrays['A_c'], A_state, A_out, X, K_A)
print("Fitting B...")
fit_B = fit_reduced_model(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                           arrays['B_V'], arrays['B_c'], B_state, B_out, X, K_B)

# Now assemble the merged GRU
H_total = 44
P_A = fit_A['P']
P_B = fit_B['P']
K_A = fit_A['K_comp']
K_B = fit_B['K_comp']

# Layout:
# A plastic: 0..15 (16)
# A compressed: 16..21 (6)
# B plastic: 22..37 (16)
# B compressed: 38..43 (6)

W_ih = np.zeros((3*H_total, 8))
W_hh = np.zeros((3*H_total, H_total))
b_ih = np.zeros(3*H_total)
b_hh = np.zeros(3*H_total)
V = np.zeros((8, H_total))
c = np.zeros(8)

def assign_gate_rows(start_unit, n_units, gate, W_ih_src, W_hh_src, b_ih_src, b_hh_src):
    offset = {'r': 0, 'z': H_total, 'n': 2*H_total}[gate]
    for i in range(n_units):
        idx = start_unit + i
        W_ih[offset + idx] = W_ih_src[i]
        W_hh[offset + idx] = W_hh_src[i]
        b_ih[offset + idx] = b_ih_src[i]
        b_hh[offset + idx] = b_hh_src[i]

def build_W_hh_rows(weights_own, weights_comp, start_own, start_comp, n_own, n_comp):
    n = weights_own.shape[0]
    rows = np.zeros((n, H_total))
    rows[:, start_own:start_own+n_own] = weights_own
    if n_comp > 0:
        rows[:, start_comp:start_comp+n_comp] = weights_comp
    return rows

A_pl_start = 0
A_comp_start = 16
B_pl_start = 22
B_comp_start = 38

# ---- A Plastic ----
n_A = P_A
W_hh_r_A = build_W_hh_rows(fit_A['W_hr_PP'], fit_A['W_hr_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'r', fit_A['W_ir_P'], W_hh_r_A,
                 fit_A['b_ir_P'], fit_A['b_hr_P'] + fit_A['b_hr_const'])
W_hh_z_A = build_W_hh_rows(fit_A['W_hz_PP'], fit_A['W_hz_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'z', fit_A['W_iz_P'], W_hh_z_A,
                 fit_A['b_iz_P'], fit_A['b_hz_P'] + fit_A['b_hz_const'])
W_hh_n_A = build_W_hh_rows(fit_A['W_hn_PP'], fit_A['W_hn_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'n', fit_A['W_in_P'], W_hh_n_A,
                 fit_A['b_in_P'], fit_A['b_hn_P'] + fit_A['b_hn_const'])

# ---- A Compressed ----
n_CA = K_A
assign_gate_rows(A_comp_start, n_CA, 'r', np.zeros((n_CA,8)), np.zeros((n_CA,H_total)),
                 np.full(n_CA, 10.0), np.zeros(n_CA))
assign_gate_rows(A_comp_start, n_CA, 'z', np.zeros((n_CA,8)), np.zeros((n_CA,H_total)),
                 np.full(n_CA, -10.0), np.zeros(n_CA))
W_hh_n_CA = np.zeros((n_CA, H_total))
W_hh_n_CA[:, A_pl_start:A_pl_start+P_A] = fit_A['B_red_P']
W_hh_n_CA[:, A_comp_start:A_comp_start+K_A] = fit_A['A_red']
assign_gate_rows(A_comp_start, n_CA, 'n', fit_A['B_red_x'], W_hh_n_CA,
                 fit_A['c_red'], np.zeros(n_CA))

# ---- B Plastic ----
n_B = P_B
W_hh_r_B = build_W_hh_rows(fit_B['W_hr_PP'], fit_B['W_hr_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'r', fit_B['W_ir_P'], W_hh_r_B,
                 fit_B['b_ir_P'], fit_B['b_hr_P'] + fit_B['b_hr_const'])
W_hh_z_B = build_W_hh_rows(fit_B['W_hz_PP'], fit_B['W_hz_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'z', fit_B['W_iz_P'], W_hh_z_B,
                 fit_B['b_iz_P'], fit_B['b_hz_P'] + fit_B['b_hz_const'])
W_hh_n_B = build_W_hh_rows(fit_B['W_hn_PP'], fit_B['W_hn_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'n', fit_B['W_in_P'], W_hh_n_B,
                 fit_B['b_in_P'], fit_B['b_hn_P'] + fit_B['b_hn_const'])

# ---- B Compressed ----
n_CB = K_B
assign_gate_rows(B_comp_start, n_CB, 'r', np.zeros((n_CB,8)), np.zeros((n_CB,H_total)),
                 np.full(n_CB, 10.0), np.zeros(n_CB))
assign_gate_rows(B_comp_start, n_CB, 'z', np.zeros((n_CB,8)), np.zeros((n_CB,H_total)),
                 np.full(n_CB, -10.0), np.zeros(n_CB))
W_hh_n_CB = np.zeros((n_CB, H_total))
W_hh_n_CB[:, B_pl_start:B_pl_start+P_B] = fit_B['B_red_P']
W_hh_n_CB[:, B_comp_start:B_comp_start+K_B] = fit_B['A_red']
assign_gate_rows(B_comp_start, n_CB, 'n', fit_B['B_red_x'], W_hh_n_CB,
                 fit_B['c_red'], np.zeros(n_CB))

# ---- Output ----
V[0:4, A_pl_start:A_pl_start+P_A] = fit_A['V_P']
V[0:4, A_comp_start:A_comp_start+K_A] = fit_A['V_red']
c[0:4] = fit_A['c_total']

V[4:8, B_pl_start:B_pl_start+P_B] = fit_B['V_P']
V[4:8, B_comp_start:B_comp_start+K_B] = fit_B['V_red']
c[4:8] = fit_B['c_total']

# Check
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")

print("Max abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs b_ih:", np.max(np.abs(b_ih)))
print("Max abs b_hh:", np.max(np.abs(b_hh)))
print("Max abs V:", np.max(np.abs(V)))

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved fitted merged GRU.")
