# WHY: Build merged GRU with dropped plastic units (4 each) and K_A=10, K_B=10 compressed.
import numpy as np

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

def build_components_drop(W_ih, W_hh, b_ih, b_hh, V, c_out, state, drop_units):
    H = 64
    plastic_all, non_plastic = get_plastic_nonplastic(W_ih)
    plastic = np.setdiff1d(plastic_all, drop_units)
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
    
    # Kept plastic indices relative to original
    kept_idx = [np.where(plastic_all == u)[0][0] for u in plastic]
    dropped_idx = [np.where(plastic_all == u)[0][0] for u in drop_units]
    
    W_ir_P = W_ih[:H][plastic]
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_in_all[plastic]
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
    
    # Non-plastic matrices: account for dropped plastic units' mean effect
    W_hn_NP_orig = W_hn_all[non_plastic][:, plastic_all]
    W_hn_NP = W_hn_NP_orig[:, kept_idx]  # (K, P)
    W_hn_NP_dropped = W_hn_NP_orig[:, dropped_idx]  # (K, len(drop))
    
    H_P_all = state[:, :, plastic_all].reshape(-1, len(plastic_all))
    mean_P_all = np.mean(H_P_all, axis=0)
    mean_P_dropped = mean_P_all[dropped_idx]
    delta_c_N = np.diag((1-z0_N)*r0_N) @ W_hn_NP_dropped @ mean_P_dropped
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N) + delta_c_N
    
    V_N = V[:, non_plastic]
    V_P = V[:, plastic]
    
    # Adjust output bias for dropped plastic
    V_P_dropped = V[:, drop_units]
    delta_c_out = V_P_dropped @ mean_P_dropped
    
    # Adjust plastic-to-plastic connections for dropped units' influence via recurrent
    # The dropped units also influenced the kept plastic units through W_hr_PP, etc. We need to add their mean effect.
    W_hr_P_dropped = W_hr[plastic][:, drop_units]
    W_hz_P_dropped = W_hz[plastic][:, drop_units]
    W_hn_P_dropped = W_hn[plastic][:, drop_units]
    # These are (P, len(drop)). The contribution to r gate pre-activation is W_hr_P_dropped @ h_P_dropped.
    # We add the mean: delta_b_hr_P = W_hr_P_dropped @ mean_P_dropped, etc.
    delta_b_hr_P = W_hr_P_dropped @ mean_P_dropped
    delta_b_hz_P = W_hz_P_dropped @ mean_P_dropped
    delta_b_hn_P = W_hn_P_dropped @ mean_P_dropped
    
    H_N_flat = state[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    H_centered = H_N_flat - mean_N
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    
    return {
        'P': P, 'K': K,
        'plastic': plastic, 'non_plastic': non_plastic,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P + delta_b_hr_P, 'b_hz_P': b_hz_P + delta_b_hz_P, 'b_hn_P': b_hn_P + delta_b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'W_hr_PN': W_hr_PN, 'W_hz_PN': W_hz_PN, 'W_hn_PN': W_hn_PN,
        'A_NN': A_NN, 'A_NP': A_NP, 'B_N': B_N, 'c_N': c_N,
        'V_N': V_N, 'V_P': V_P, 'c_out': c_out + delta_c_out,
        'mean_N': mean_N,
        'V_pca': Vt.T,
        'S': S,
    }

# Drop 4 least important plastic units for each
drop_A = [20, 19, 4, 35]
drop_B = [52, 13, 58, 50]

comp_A = build_components_drop(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
                               arrays['A_V'], arrays['A_c'], A_state, drop_A)
comp_B = build_components_drop(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
                               arrays['B_V'], arrays['B_c'], B_state, drop_B)

K_A = 10
K_B = 10
print(f"A: P={comp_A['P']}, K={comp_A['K']}")
print(f"B: P={comp_B['P']}, K={comp_B['K']}")

# Build merged GRU (similar to previous build_merged_gru but with separate compressed)
def build_merged_gru_drop(comp_A, comp_B, K_A, K_B):
    basis_A = comp_A['V_pca'][:, :K_A]
    basis_B = comp_B['V_pca'][:, :K_B]
    mean_A = comp_A['mean_N']
    mean_B = comp_B['mean_N']
    
    A_red_A = basis_A.T @ comp_A['A_NN'] @ basis_A
    B_red_PA = basis_A.T @ comp_A['A_NP']
    B_red_xA = basis_A.T @ comp_A['B_N']
    c_red_A = basis_A.T @ (comp_A['A_NN'] @ mean_A + comp_A['c_N'] - mean_A)
    
    A_red_B = basis_B.T @ comp_B['A_NN'] @ basis_B
    B_red_PB = basis_B.T @ comp_B['A_NP']
    B_red_xB = basis_B.T @ comp_B['B_N']
    c_red_B = basis_B.T @ (comp_B['A_NN'] @ mean_B + comp_B['c_N'] - mean_B)
    
    V_red_A = comp_A['V_N'] @ basis_A
    V_const_A = comp_A['V_N'] @ mean_A
    V_red_B = comp_B['V_N'] @ basis_B
    V_const_B = comp_B['V_N'] @ mean_B
    
    W_hr_red_A = comp_A['W_hr_PN'] @ basis_A
    W_hz_red_A = comp_A['W_hz_PN'] @ basis_A
    W_hn_red_A = comp_A['W_hn_PN'] @ basis_A
    b_hr_const_A = comp_A['W_hr_PN'] @ mean_A
    b_hz_const_A = comp_A['W_hz_PN'] @ mean_A
    b_hn_const_A = comp_A['W_hn_PN'] @ mean_A
    
    W_hr_red_B = comp_B['W_hr_PN'] @ basis_B
    W_hz_red_B = comp_B['W_hz_PN'] @ basis_B
    W_hn_red_B = comp_B['W_hn_PN'] @ basis_B
    b_hr_const_B = comp_B['W_hr_PN'] @ mean_B
    b_hz_const_B = comp_B['W_hz_PN'] @ mean_B
    b_hn_const_B = comp_B['W_hn_PN'] @ mean_B
    
    H_total = 44
    P_A = comp_A['P']
    P_B = comp_B['P']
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
    W_hh_r = build_W_hh(comp_A['W_hr_PP'], W_hr_red_A, A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'r', comp_A['W_ir_P'], W_hh_r, comp_A['b_ir_P'], comp_A['b_hr_P'] + b_hr_const_A)
    W_hh_z = build_W_hh(comp_A['W_hz_PP'], W_hz_red_A, A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'z', comp_A['W_iz_P'], W_hh_z, comp_A['b_iz_P'], comp_A['b_hz_P'] + b_hz_const_A)
    W_hh_n = build_W_hh(comp_A['W_hn_PP'], W_hn_red_A, A_pl_start, A_comp_start, P_A, K_A)
    assign(A_pl_start, P_A, 'n', comp_A['W_in_P'], W_hh_n, comp_A['b_in_P'], comp_A['b_hn_P'] + b_hn_const_A)
    
    # A Compressed
    assign(A_comp_start, K_A, 'r', np.zeros((K_A,8)), np.zeros((K_A, H_total)), np.full(K_A, 10.0), np.zeros(K_A))
    assign(A_comp_start, K_A, 'z', np.zeros((K_A,8)), np.zeros((K_A, H_total)), np.full(K_A, -10.0), np.zeros(K_A))
    W_hh_n_c = np.zeros((K_A, H_total))
    W_hh_n_c[:, A_pl_start:A_pl_start+P_A] = B_red_PA
    W_hh_n_c[:, A_comp_start:A_comp_start+K_A] = A_red_A
    assign(A_comp_start, K_A, 'n', B_red_xA, W_hh_n_c, c_red_A, np.zeros(K_A))
    
    # B Plastic
    W_hh_r = build_W_hh(comp_B['W_hr_PP'], W_hr_red_B, B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'r', comp_B['W_ir_P'], W_hh_r, comp_B['b_ir_P'], comp_B['b_hr_P'] + b_hr_const_B)
    W_hh_z = build_W_hh(comp_B['W_hz_PP'], W_hz_red_B, B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'z', comp_B['W_iz_P'], W_hh_z, comp_B['b_iz_P'], comp_B['b_hz_P'] + b_hz_const_B)
    W_hh_n = build_W_hh(comp_B['W_hn_PP'], W_hn_red_B, B_pl_start, B_comp_start, P_B, K_B)
    assign(B_pl_start, P_B, 'n', comp_B['W_in_P'], W_hh_n, comp_B['b_in_P'], comp_B['b_hn_P'] + b_hn_const_B)
    
    # B Compressed
    assign(B_comp_start, K_B, 'r', np.zeros((K_B,8)), np.zeros((K_B, H_total)), np.full(K_B, 10.0), np.zeros(K_B))
    assign(B_comp_start, K_B, 'z', np.zeros((K_B,8)), np.zeros((K_B, H_total)), np.full(K_B, -10.0), np.zeros(K_B))
    W_hh_n_c = np.zeros((K_B, H_total))
    W_hh_n_c[:, B_pl_start:B_pl_start+P_B] = B_red_PB
    W_hh_n_c[:, B_comp_start:B_comp_start+K_B] = A_red_B
    assign(B_comp_start, K_B, 'n', B_red_xB, W_hh_n_c, c_red_B, np.zeros(K_B))
    
    # Output
    V[0:4, A_pl_start:A_pl_start+P_A] = comp_A['V_P']
    V[0:4, A_comp_start:A_comp_start+K_A] = V_red_A
    c[0:4] = comp_A['c_out'] + V_const_A
    V[4:8, B_pl_start:B_pl_start+P_B] = comp_B['V_P']
    V[4:8, B_comp_start:B_comp_start+K_B] = V_red_B
    c[4:8] = comp_B['c_out'] + V_const_B
    
    return W_ih, W_hh, b_ih, b_hh, V, c

W_ih, W_hh, b_ih, b_hh, V, c = build_merged_gru_drop(comp_A, comp_B, K_A, K_B)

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
print("Saved (drop 4 each, K=10 each).")
