# WHY: Build separate PCA-based compressed representations for A and B, with K=6 each.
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
    b_ir_P = b_ih[:H][plastic]
    b_iz_P = b_ih[H:2*H][plastic]
    b_in_P = b_ih[2*H:3*H][plastic]
    b_hr_P = b_hh[:H][plastic]
    b_hz_P = b_hh[H:2*H][plastic]
    b_hn_P = b_hh[2*H:3*H][plastic]
    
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
    
    # PCA on H_centered
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    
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
        'V_pca': Vt.T,  # (K, K) basis vectors
    }

print("Extracting components...")
comp_A = build_source_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
comp_B = build_source_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)

def compute_compressed(comp, K_comp):
    V_pca = comp['V_pca']  # (K_full, K_full)
    basis = V_pca[:, :K_comp]  # (K_full, K_comp)
    mean_N = comp['mean_N']
    
    A_NN = comp['A_NN']
    A_NP = comp['A_NP']
    B_N = comp['B_N']
    c_N = comp['c_N']
    
    # Reduced dynamics: h^N_t = A_NN h^N_{t-1} + A_NP h^P_{t-1} + B_N x_t + c_N
    # Let h^N = mean_N + V_basis z
    # Then z_t = V_basis^T (A_NN (mean + V_basis z_{t-1}) + A_NP h^P_{t-1} + B_N x_t + c_N - mean)
    # = V_basis^T A_NN V_basis z_{t-1} + V_basis^T A_NP h^P_{t-1} + V_basis^T B_N x_t + V_basis^T (A_NN mean + c_N - mean)
    A_red = basis.T @ A_NN @ basis
    B_red_P = basis.T @ A_NP  # (K_comp, P)
    B_red_x = basis.T @ B_N  # (K_comp, 8)
    c_red = basis.T @ (A_NN @ mean_N + c_N - mean_N)
    
    # Output matrices
    V_red = comp['V_N'] @ basis  # (4, K_comp)
    V_const = comp['V_N'] @ mean_N  # (4,)
    
    W_hr_red = comp['W_hr_PN'] @ basis  # (P, K_comp)
    W_hz_red = comp['W_hz_PN'] @ basis
    W_hn_red = comp['W_hn_PN'] @ basis
    b_hr_const = comp['W_hr_PN'] @ mean_N
    b_hz_const = comp['W_hz_PN'] @ mean_N
    b_hn_const = comp['W_hn_PN'] @ mean_N
    
    return {
        'basis': basis,
        'A_red': A_red, 'B_red_P': B_red_P, 'B_red_x': B_red_x, 'c_red': c_red,
        'V_red': V_red, 'V_const': V_const,
        'W_hr_red': W_hr_red, 'W_hz_red': W_hz_red, 'W_hn_red': W_hn_red,
        'b_hr_const': b_hr_const, 'b_hz_const': b_hz_const, 'b_hn_const': b_hn_const,
    }

K_A = 6
K_B = 6
red_A = compute_compressed(comp_A, K_A)
red_B = compute_compressed(comp_B, K_B)

# ========== Assemble Merged GRU ==========
H_total = 44
P_A = comp_A['P']  # 16
P_B = comp_B['P']  # 16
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

# Indices
A_pl_start = 0
A_comp_start = 16
B_pl_start = 22
B_comp_start = 38

# ---- A Plastic (0..15) ----
n_A = P_A
# r gate
W_hh_r_A = build_W_hh_rows(comp_A['W_hr_PP'], red_A['W_hr_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'r', comp_A['W_ir_P'], W_hh_r_A,
                 comp_A['b_ir_P'], comp_A['b_hr_P'] + red_A['b_hr_const'])
# z gate
W_hh_z_A = build_W_hh_rows(comp_A['W_hz_PP'], red_A['W_hz_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'z', comp_A['W_iz_P'], W_hh_z_A,
                 comp_A['b_iz_P'], comp_A['b_hz_P'] + red_A['b_hz_const'])
# n gate
W_hh_n_A = build_W_hh_rows(comp_A['W_hn_PP'], red_A['W_hn_red'], A_pl_start, A_comp_start, n_A, K_A)
assign_gate_rows(A_pl_start, n_A, 'n', comp_A['W_in_P'], W_hh_n_A,
                 comp_A['b_in_P'], comp_A['b_hn_P'] + red_A['b_hn_const'])

# ---- A Compressed (16..21) ----
n_CA = K_A
# r=1, z=0
assign_gate_rows(A_comp_start, n_CA, 'r', np.zeros((n_CA,8)), np.zeros((n_CA,H_total)),
                 np.full(n_CA, 10.0), np.zeros(n_CA))
assign_gate_rows(A_comp_start, n_CA, 'z', np.zeros((n_CA,8)), np.zeros((n_CA,H_total)),
                 np.full(n_CA, -10.0), np.zeros(n_CA))
# n gate
W_hh_n_CA = np.zeros((n_CA, H_total))
W_hh_n_CA[:, A_pl_start:A_pl_start+P_A] = red_A['B_red_P']
W_hh_n_CA[:, A_comp_start:A_comp_start+K_A] = red_A['A_red']
assign_gate_rows(A_comp_start, n_CA, 'n', red_A['B_red_x'], W_hh_n_CA,
                 red_A['c_red'], np.zeros(n_CA))

# ---- B Plastic (22..37) ----
n_B = P_B
W_hh_r_B = build_W_hh_rows(comp_B['W_hr_PP'], red_B['W_hr_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'r', comp_B['W_ir_P'], W_hh_r_B,
                 comp_B['b_ir_P'], comp_B['b_hr_P'] + red_B['b_hr_const'])
W_hh_z_B = build_W_hh_rows(comp_B['W_hz_PP'], red_B['W_hz_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'z', comp_B['W_iz_P'], W_hh_z_B,
                 comp_B['b_iz_P'], comp_B['b_hz_P'] + red_B['b_hz_const'])
W_hh_n_B = build_W_hh_rows(comp_B['W_hn_PP'], red_B['W_hn_red'], B_pl_start, B_comp_start, n_B, K_B)
assign_gate_rows(B_pl_start, n_B, 'n', comp_B['W_in_P'], W_hh_n_B,
                 comp_B['b_in_P'], comp_B['b_hn_P'] + red_B['b_hn_const'])

# ---- B Compressed (38..43) ----
n_CB = K_B
assign_gate_rows(B_comp_start, n_CB, 'r', np.zeros((n_CB,8)), np.zeros((n_CB,H_total)),
                 np.full(n_CB, 10.0), np.zeros(n_CB))
assign_gate_rows(B_comp_start, n_CB, 'z', np.zeros((n_CB,8)), np.zeros((n_CB,H_total)),
                 np.full(n_CB, -10.0), np.zeros(n_CB))
W_hh_n_CB = np.zeros((n_CB, H_total))
W_hh_n_CB[:, B_pl_start:B_pl_start+P_B] = red_B['B_red_P']
W_hh_n_CB[:, B_comp_start:B_comp_start+K_B] = red_B['A_red']
assign_gate_rows(B_comp_start, n_CB, 'n', red_B['B_red_x'], W_hh_n_CB,
                 red_B['c_red'], np.zeros(n_CB))

# ---- Output V and c ----
# A outputs (0..3)
V[0:4, A_pl_start:A_pl_start+P_A] = comp_A['V_P']
V[0:4, A_comp_start:A_comp_start+K_A] = red_A['V_red']
c[0:4] = arrays['A_c'] + red_A['V_const']

# B outputs (4..7)
V[4:8, B_pl_start:B_pl_start+P_B] = comp_B['V_P']
V[4:8, B_comp_start:B_comp_start+K_B] = red_B['V_red']
c[4:8] = arrays['B_c'] + red_B['V_const']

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
print("Saved separate PCA merged GRU.")
