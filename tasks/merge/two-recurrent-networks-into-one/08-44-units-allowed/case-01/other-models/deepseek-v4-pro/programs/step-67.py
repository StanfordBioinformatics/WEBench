# WHY: Implement a configurable GRU builder and test several configurations to find one that passes all gates.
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

def build_source_components(W_ih, W_hh, b_ih, b_hh, V, state_data):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    K = len(non_plastic)
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[2*H:3*H]
    W_hn_all = W_hh[2*H:3*H]
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    W_ir_P = W_ih[:H][plastic]
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_ih[2*H:3*H][plastic]
    b_ir_P = b_ir[plastic]
    b_iz_P = b_iz[plastic]
    b_in_P = b_in_all[plastic]
    b_hr_P = b_hr[plastic]
    b_hz_P = b_hz[plastic]
    b_hn_P = b_hn_all[plastic]
    
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PP = W_hr[plastic][:, plastic]
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    
    H_N_flat = state_data[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    H_centered = H_N_flat - mean_N
    
    return {
        'P': P, 'K': K,
        'plastic': plastic, 'non_plastic': non_plastic,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'W_hr_PN': W_hr_PN, 'W_hz_PN': W_hz_PN, 'W_hn_PN': W_hn_PN,
        'A_NN': A_NN, 'A_NP': A_NP, 'B_N': B_N, 'c_N': c_N,
        'V_N': V_N, 'V_P': V_P,
        'mean_N': mean_N,
        'H_centered': H_centered,
    }

def build_merged_gru(comp_A, comp_B, K_comp, weight_B=1.0, use_weighted_pca=False):
    # Joint PCA with optional B weighting
    H_centered_A = comp_A['H_centered']  # (N, 48)
    H_centered_B = comp_B['H_centered'] * np.sqrt(weight_B)  # scale B's variance
    H_comb_centered = np.hstack([H_centered_A, H_centered_B])  # (N, 96)
    mean_A = comp_A['mean_N']
    mean_B = comp_B['mean_N']
    mean_comb = np.concatenate([mean_A, mean_B])
    
    # Build C matrices for weighted PCA if needed
    if use_weighted_pca:
        C_A = np.vstack([comp_A['V_N'], comp_A['W_hr_PN'], comp_A['W_hz_PN'], comp_A['W_hn_PN']])
        C_B = np.vstack([comp_B['V_N'], comp_B['W_hr_PN'], comp_B['W_hz_PN'], comp_B['W_hn_PN']])
        C_B_scaled = C_B / np.sqrt(weight_B) if weight_B != 1.0 else C_B
        C_comb = np.block([[C_A, np.zeros((C_A.shape[0], 48))],
                           [np.zeros((C_B_scaled.shape[0], 48)), C_B_scaled]])
        CtC = C_comb.T @ C_comb
        temp = CtC @ H_comb_centered.T
        M = H_comb_centered.T @ temp.T
        eigvals, eigvecs = np.linalg.eigh(M)
        idx = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, idx]
        V_K = eigvecs[:, :K_comp]
    else:
        U_svd, S_svd, Vt_svd = np.linalg.svd(H_comb_centered, full_matrices=False)
        V_K = Vt_svd[:K_comp].T  # (96, K_comp)
    
    # Split basis
    V_A = V_K[:48, :]  # (48, K_comp)
    V_B = V_K[48:, :]
    # If we scaled B, we need to unscale the B part of the basis? Actually we scaled H_centered_B, so the basis captures the scaled variance. The reconstruction for B is: H_B = mean_B + Z @ V_B.T, but Z was computed from scaled data. We need to adjust V_B so that Z @ V_B.T reconstructs the original B. Since we multiplied H_centered_B by sqrt(w), the SVD gives basis for scaled data. The projection Z = [H_A, sqrt(w)*H_B] @ V_K. Then reconstruction for B: H_B = mean_B + (1/sqrt(w)) * Z @ V_B.T? Actually, V_B corresponds to the scaled B part. Let's derive:
    # Let H_tilde = [H_A, sqrt(w) H_B]. Then H_tilde = Z @ V_K.T + mean_tilde.
    # The B part: sqrt(w) H_B = Z @ V_B.T + sqrt(w) mean_B => H_B = mean_B + (1/sqrt(w)) Z @ V_B.T.
    # So we need to scale V_B by 1/sqrt(w) to get the basis for original B.
    if weight_B != 1.0:
        V_B = V_B / np.sqrt(weight_B)
    
    # Build combined linear system
    K_A = comp_A['K']
    K_B = comp_B['K']
    A_comb = np.block([[comp_A['A_NN'], np.zeros((K_A, K_B))],
                       [np.zeros((K_B, K_A)), comp_B['A_NN']]])
    
    P_A = comp_A['P']
    P_B = comp_B['P']
    B_comb = np.zeros((K_A + K_B, 8 + P_A + P_B))
    B_comb[:K_A, :8] = comp_A['B_N']
    B_comb[:K_A, 8:8+P_A] = comp_A['A_NP']
    B_comb[K_A:, :8] = comp_B['B_N']
    B_comb[K_A:, 8+P_A:] = comp_B['A_NP']
    
    c_comb = np.concatenate([comp_A['c_N'], comp_B['c_N']])
    
    # Reduced dynamics
    A_red = V_K.T @ A_comb @ V_K  # (K_comp, K_comp)
    B_red = V_K.T @ B_comb  # (K_comp, 8+P_A+P_B)
    c_red = V_K.T @ (A_comb @ mean_comb + c_comb - mean_comb)
    
    B_red_x = B_red[:, :8]
    B_red_PA = B_red[:, 8:8+P_A]
    B_red_PB = B_red[:, 8+P_A:]
    
    # Output matrices
    V_out_A_red = comp_A['V_N'] @ V_A
    V_out_B_red = comp_B['V_N'] @ V_B
    V_const_A = comp_A['V_N'] @ mean_A
    V_const_B = comp_B['V_N'] @ mean_B
    
    # Plastic gate connections
    W_hr_PN_A_red = comp_A['W_hr_PN'] @ V_A
    W_hz_PN_A_red = comp_A['W_hz_PN'] @ V_A
    W_hn_PN_A_red = comp_A['W_hn_PN'] @ V_A
    b_hr_const_A = comp_A['W_hr_PN'] @ mean_A
    b_hz_const_A = comp_A['W_hz_PN'] @ mean_A
    b_hn_const_A = comp_A['W_hn_PN'] @ mean_A
    
    W_hr_PN_B_red = comp_B['W_hr_PN'] @ V_B
    W_hz_PN_B_red = comp_B['W_hz_PN'] @ V_B
    W_hn_PN_B_red = comp_B['W_hn_PN'] @ V_B
    b_hr_const_B = comp_B['W_hr_PN'] @ mean_B
    b_hz_const_B = comp_B['W_hz_PN'] @ mean_B
    b_hn_const_B = comp_B['W_hn_PN'] @ mean_B
    
    # Check A_red stability
    eig_A_red = np.linalg.eigvals(A_red)
    max_eig = np.max(np.abs(eig_A_red))
    
    # Assemble
    H_total = 44
    A_pl_start = 0
    B_pl_start = P_A
    Comp_start = P_A + P_B
    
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
    
    # A Plastic
    n_A = P_A
    W_hh_r_A = build_W_hh_rows(comp_A['W_hr_PP'], W_hr_PN_A_red, A_pl_start, Comp_start, n_A, K_comp)
    assign_gate_rows(A_pl_start, n_A, 'r', comp_A['W_ir_P'], W_hh_r_A,
                     comp_A['b_ir_P'], comp_A['b_hr_P'] + b_hr_const_A)
    W_hh_z_A = build_W_hh_rows(comp_A['W_hz_PP'], W_hz_PN_A_red, A_pl_start, Comp_start, n_A, K_comp)
    assign_gate_rows(A_pl_start, n_A, 'z', comp_A['W_iz_P'], W_hh_z_A,
                     comp_A['b_iz_P'], comp_A['b_hz_P'] + b_hz_const_A)
    W_hh_n_A = build_W_hh_rows(comp_A['W_hn_PP'], W_hn_PN_A_red, A_pl_start, Comp_start, n_A, K_comp)
    assign_gate_rows(A_pl_start, n_A, 'n', comp_A['W_in_P'], W_hh_n_A,
                     comp_A['b_in_P'], comp_A['b_hn_P'] + b_hn_const_A)
    
    # B Plastic
    n_B = P_B
    W_hh_r_B = build_W_hh_rows(comp_B['W_hr_PP'], W_hr_PN_B_red, B_pl_start, Comp_start, n_B, K_comp)
    assign_gate_rows(B_pl_start, n_B, 'r', comp_B['W_ir_P'], W_hh_r_B,
                     comp_B['b_ir_P'], comp_B['b_hr_P'] + b_hr_const_B)
    W_hh_z_B = build_W_hh_rows(comp_B['W_hz_PP'], W_hz_PN_B_red, B_pl_start, Comp_start, n_B, K_comp)
    assign_gate_rows(B_pl_start, n_B, 'z', comp_B['W_iz_P'], W_hh_z_B,
                     comp_B['b_iz_P'], comp_B['b_hz_P'] + b_hz_const_B)
    W_hh_n_B = build_W_hh_rows(comp_B['W_hn_PP'], W_hn_PN_B_red, B_pl_start, Comp_start, n_B, K_comp)
    assign_gate_rows(B_pl_start, n_B, 'n', comp_B['W_in_P'], W_hh_n_B,
                     comp_B['b_in_P'], comp_B['b_hn_P'] + b_hn_const_B)
    
    # Compressed
    n_C = K_comp
    assign_gate_rows(Comp_start, n_C, 'r', np.zeros((n_C,8)), np.zeros((n_C,H_total)),
                     np.full(n_C, 10.0), np.zeros(n_C))
    assign_gate_rows(Comp_start, n_C, 'z', np.zeros((n_C,8)), np.zeros((n_C,H_total)),
                     np.full(n_C, -10.0), np.zeros(n_C))
    W_hh_n_C = np.zeros((n_C, H_total))
    W_hh_n_C[:, A_pl_start:A_pl_start+P_A] = B_red_PA
    W_hh_n_C[:, B_pl_start:B_pl_start+P_B] = B_red_PB
    W_hh_n_C[:, Comp_start:Comp_start+K_comp] = A_red
    assign_gate_rows(Comp_start, n_C, 'n', B_red_x, W_hh_n_C, c_red, np.zeros(n_C))
    
    # Output
    V[0:4, A_pl_start:A_pl_start+P_A] = comp_A['V_P']
    V[0:4, Comp_start:Comp_start+K_comp] = V_out_A_red
    c[0:4] = arrays['A_c'] + V_const_A
    
    V[4:8, B_pl_start:B_pl_start+P_B] = comp_B['V_P']
    V[4:8, Comp_start:Comp_start+K_comp] = V_out_B_red
    c[4:8] = arrays['B_c'] + V_const_B
    
    return W_ih, W_hh, b_ih, b_hh, V, c, max_eig

# Build components
comp_A = build_source_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
comp_B = build_source_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)

# Test configuration: no drop, K_comp=12, weight_B=2.0, regular PCA
print("Config: all plastic, K=12, weight_B=2.0, regular PCA")
W_ih, W_hh, b_ih, b_hh, V, c, max_eig = build_merged_gru(comp_A, comp_B, 12, weight_B=2.0, use_weighted_pca=False)
print(f"  Max eigenvalue of A_red: {max_eig:.4f}")
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved.")
