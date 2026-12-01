# WHY: Build merged GRU with dropped plastic units and more compressed units.
import numpy as np

# Load data and arrays
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']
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

def build_components_with_drop(W_ih, W_hh, b_ih, b_hh, V, c_out, state_data, drop_plastic_units):
    H = 64
    plastic_all, non_plastic_all = get_plastic_nonplastic(W_ih)
    # Drop specified plastic units
    plastic = np.setdiff1d(plastic_all, drop_plastic_units)
    # Reorder non_plastic? No, keep all non-plastic.
    non_plastic = non_plastic_all  # still 48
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
    
    # Plastic submatrices (using original indexing relative to full 64)
    # We need to map plastic indices to positions in the original matrices
    W_ir_P = W_ih[:H][plastic]  # (P,8)
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_in_all[plastic]
    b_ir_P = b_ih[:H][plastic]
    b_iz_P = b_ih[H:2*H][plastic]
    b_in_P = b_in_all[plastic]
    b_hr_P = b_hh[:H][plastic]
    b_hz_P = b_hh[H:2*H][plastic]
    b_hn_P = b_hn_all[plastic]
    
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PP = W_hr[plastic][:, plastic]  # (P,P)
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    W_hr_PN = W_hr[plastic][:, non_plastic]  # (P,K)
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]  # (K,P) - only for kept plastic
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    V_N = V[:, non_plastic]  # (4,K)
    V_P = V[:, plastic]  # (4,P)
    
    H_N_flat = state_data[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    H_centered = H_N_flat - mean_N
    
    # Also true plastic states for the kept plastic
    H_P_flat = state_data[:, :, plastic].reshape(-1, P)
    
    return {
        'P': P, 'K': K,
        'plastic': plastic, 'non_plastic': non_plastic,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'W_hr_PN': W_hr_PN, 'W_hz_PN': W_hz_PN, 'W_hn_PN': W_hn_PN,
        'A_NN': A_NN, 'A_NP': A_NP, 'B_N': B_N, 'c_N': c_N,
        'V_N': V_N, 'V_P': V_P, 'c_out': c_out,
        'mean_N': mean_N, 'H_centered': H_centered, 'H_P_flat': H_P_flat,
    }

# Drop least important plastic units
drop_A = [20, 19]  # from ranking
drop_B = [52, 13]

print("Building A with dropped plastic...")
comp_A = build_components_with_drop(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
    arrays['A_V'], arrays['A_c'], A_state, drop_A)
print(f"A: P={comp_A['P']}, K={comp_A['K']}")

print("Building B with dropped plastic...")
comp_B = build_components_with_drop(
    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
    arrays['B_V'], arrays['B_c'], B_state, drop_B)
print(f"B: P={comp_B['P']}, K={comp_B['K']}")

# Joint PCA on concatenated non-plastic states
H_comb = np.hstack([comp_A['H_centered'], comp_B['H_centered']])  # (N, 96)
mean_comb = np.concatenate([comp_A['mean_N'], comp_B['mean_N']])
# PCA
U_svd, S_svd, Vt_svd = np.linalg.svd(H_comb, full_matrices=False)
V_pca = Vt_svd.T  # (96, 96)

# Choose K_comp
K_comp = 16
V_K = V_pca[:, :K_comp]  # (96, K_comp)

# Split basis
V_A = V_K[:48, :]  # (48, K_comp)
V_B = V_K[48:, :]
mean_A = mean_comb[:48]
mean_B = mean_comb[48:]

# Build combined linear system
K_A = comp_A['K']
K_B = comp_B['K']
A_comb = np.block([[comp_A['A_NN'], np.zeros((K_A, K_B))],
                   [np.zeros((K_B, K_A)), comp_B['A_NN']]])  # (96,96)

P_A = comp_A['P']
P_B = comp_B['P']
# Input: [x (8); h_PA (P_A); h_PB (P_B)]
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

# Split B_red for A and B plastic inputs
B_red_x = B_red[:, :8]  # (K_comp, 8)
B_red_PA = B_red[:, 8:8+P_A]  # (K_comp, P_A)
B_red_PB = B_red[:, 8+P_A:]  # (K_comp, P_B)

# Output matrices
V_out_A_red = comp_A['V_N'] @ V_A  # (4, K_comp)
V_out_B_red = comp_B['V_N'] @ V_B  # (4, K_comp)
V_const_A = comp_A['V_N'] @ mean_A  # (4,)
V_const_B = comp_B['V_N'] @ mean_B  # (4,)

# Plastic gate connections from compressed
W_hr_PN_A_red = comp_A['W_hr_PN'] @ V_A  # (P_A, K_comp)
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

# ========== Assemble Merged GRU ==========
H_total = 44
# Layout:
# A plastic: 0..P_A-1
# B plastic: P_A..P_A+P_B-1
# Compressed: P_A+P_B .. 43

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
    rows[:, start_comp:start_comp+n_comp] = weights_comp
    return rows

A_pl_start = 0
B_pl_start = P_A
Comp_start = P_A + P_B

# ---- A Plastic ----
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

# ---- B Plastic ----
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

# ---- Compressed ----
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

# ---- Output ----
V[0:4, A_pl_start:A_pl_start+P_A] = comp_A['V_P']
V[0:4, Comp_start:Comp_start+K_comp] = V_out_A_red
c[0:4] = comp_A['c_out'] + V_const_A

V[4:8, B_pl_start:B_pl_start+P_B] = comp_B['V_P']
V[4:8, Comp_start:Comp_start+K_comp] = V_out_B_red
c[4:8] = comp_B['c_out'] + V_const_B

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
print("Saved new merged GRU (dropped plastic, K=16).")
