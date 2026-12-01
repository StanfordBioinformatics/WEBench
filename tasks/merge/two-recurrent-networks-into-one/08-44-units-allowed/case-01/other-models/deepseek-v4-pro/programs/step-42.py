# WHY: Build the merged GRU using joint PCA with K=12 shared compressed units, and compute all weight matrices precisely.
import numpy as np

# Load data and arrays
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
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
    plastic = np.where(is_plastic)[0]
    non_plastic = np.where(~is_plastic)[0]
    return plastic, non_plastic

def extract_source_components(W_ih, W_hh, b_ih, b_hh, V, state_data):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    K = len(non_plastic)
    
    # Gate weights and biases
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    W_in = W_ih[2*H:3*H]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_in = b_ih[2*H:3*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    b_hn = b_hh[2*H:3*H]
    
    # Submatrices
    W_ir_P = W_ir[plastic]  # (P,8)
    W_iz_P = W_iz[plastic]
    W_in_P = W_in[plastic]
    b_ir_P = b_ir[plastic]
    b_iz_P = b_iz[plastic]
    b_in_P = b_in[plastic]
    b_hr_P = b_hr[plastic]
    b_hz_P = b_hz[plastic]
    b_hn_P = b_hn[plastic]
    
    W_hr_PP = W_hr[plastic][:, plastic]  # (P,P)
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    W_hr_PN = W_hr[plastic][:, non_plastic]  # (P,K)
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    # Non-plastic linear system
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_hn_NN = W_hn[non_plastic][:, non_plastic]
    W_hn_NP = W_hn[non_plastic][:, plastic]
    W_in_N = W_in[non_plastic]
    b_in_N = b_in[non_plastic]
    b_hn_N = b_hn[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    V_N = V[:, non_plastic]  # (4,K)
    V_P = V[:, plastic]  # (4,P)
    
    # Non-plastic state mean
    H_N_flat = state_data[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    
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
        'H_N_flat': H_N_flat,
    }

print("Extracting A components...")
comp_A = extract_source_components(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
    arrays['A_V'], A_state)

print("Extracting B components...")
comp_B = extract_source_components(
    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
    arrays['B_V'], B_state)

# Joint PCA
H_N_A = comp_A['H_N_flat']  # (N, 48)
H_N_B = comp_B['H_N_flat']  # (N, 48)
H_comb = np.hstack([H_N_A, H_N_B])  # (N, 96)
mean_comb = np.mean(H_comb, axis=0)
H_centered = H_comb - mean_comb

U_svd, S_svd, Vt_svd = np.linalg.svd(H_centered, full_matrices=False)
V_pca = Vt_svd.T  # (96, 96)

K_comp = 12
V_K = V_pca[:, :K_comp]  # (96, K_comp)

# Split basis for A and B
V_A = V_K[:48, :]  # (48, K_comp)
V_B = V_K[48:, :]  # (48, K_comp)
mean_A = mean_comb[:48]
mean_B = mean_comb[48:]

# Build combined linear system matrices
K_A = comp_A['K']
K_B = comp_B['K']
A_comb = np.block([[comp_A['A_NN'], np.zeros((K_A, K_B))],
                   [np.zeros((K_B, K_A)), comp_B['A_NN']]])  # (96,96)

# B_comb: inputs = [x (8); h_PA (16); h_PB (16)]
B_comb = np.zeros((K_A + K_B, 8 + comp_A['P'] + comp_B['P']))
B_comb[:K_A, :8] = comp_A['B_N']
B_comb[:K_A, 8:8+comp_A['P']] = comp_A['A_NP']
B_comb[K_A:, :8] = comp_B['B_N']
B_comb[K_A:, 8+comp_A['P']:] = comp_B['A_NP']

c_comb = np.concatenate([comp_A['c_N'], comp_B['c_N']])

# Reduced dynamics
A_red = V_K.T @ A_comb @ V_K  # (K_comp, K_comp)
B_red = V_K.T @ B_comb  # (K_comp, 8+P_A+P_B)
c_red = V_K.T @ (A_comb @ mean_comb + c_comb - mean_comb)

# Reduced output matrices for A and B
V_out_A_red = comp_A['V_N'] @ V_A  # (4, K_comp)
V_out_B_red = comp_B['V_N'] @ V_B  # (4, K_comp)

# Reduced plastic gate connections from compressed units
W_hr_PN_A_red = comp_A['W_hr_PN'] @ V_A  # (P_A, K_comp)
W_hz_PN_A_red = comp_A['W_hz_PN'] @ V_A
W_hn_PN_A_red = comp_A['W_hn_PN'] @ V_A
W_hr_PN_B_red = comp_B['W_hr_PN'] @ V_B  # (P_B, K_comp)
W_hz_PN_B_red = comp_B['W_hz_PN'] @ V_B
W_hn_PN_B_red = comp_B['W_hn_PN'] @ V_B

# Constant corrections for plastic gates (from non-plastic mean)
b_hr_const_A = comp_A['W_hr_PN'] @ mean_A
b_hz_const_A = comp_A['W_hz_PN'] @ mean_A
b_hn_const_A = comp_A['W_hn_PN'] @ mean_A
b_hr_const_B = comp_B['W_hr_PN'] @ mean_B
b_hz_const_B = comp_B['W_hz_PN'] @ mean_B
b_hn_const_B = comp_B['W_hn_PN'] @ mean_B

# Output bias corrections
c_A_corr = comp_A['V_N'] @ mean_A  # (4,)
c_B_corr = comp_B['V_N'] @ mean_B

# ========== Assemble Merged GRU ==========
H_total = 44
P_A = comp_A['P']  # 16
P_B = comp_B['P']  # 16
# Layout:
# A plastic: 0..15 (16)
# B plastic: 16..31 (16)
# Compressed: 32..43 (12)

W_ih = np.zeros((3*H_total, 8))
W_hh = np.zeros((3*H_total, H_total))
b_ih = np.zeros(3*H_total)
b_hh = np.zeros(3*H_total)
V = np.zeros((8, H_total))
c = np.zeros(8)

def assign_gate_rows(start_unit, n_units, gate, W_ih_src, W_hh_src, b_ih_src, b_hh_src):
    # gate: 'r' (offset 0), 'z' (offset H_total), 'n' (offset 2*H_total)
    offset_map = {'r': 0, 'z': H_total, 'n': 2*H_total}
    offset = offset_map[gate]
    for i in range(n_units):
        idx = start_unit + i
        W_ih[offset + idx] = W_ih_src[i]
        W_hh[offset + idx] = W_hh_src[i]
        b_ih[offset + idx] = b_ih_src[i]
        b_hh[offset + idx] = b_hh_src[i]

def build_W_hh_rows(weights_plastic_own, weights_plastic_other, weights_comp,
                    start_own, start_other, start_comp, n_own, n_other, n_comp):
    # weights_plastic_own: (n_units, n_own)
    # weights_plastic_other: (n_units, n_other)
    # weights_comp: (n_units, n_comp)
    n = weights_plastic_own.shape[0]
    rows = np.zeros((n, H_total))
    rows[:, start_own:start_own+n_own] = weights_plastic_own
    if n_other > 0:
        rows[:, start_other:start_other+n_other] = weights_plastic_other
    rows[:, start_comp:start_comp+n_comp] = weights_comp
    return rows

# Index positions
A_pl_start = 0
B_pl_start = 16
Comp_start = 32

# ---- A Plastic Units (0..15) ----
n_A = P_A
# r gate
W_hh_r_A = build_W_hh_rows(comp_A['W_hr_PP'], np.zeros((n_A, P_B)), W_hr_PN_A_red,
                            A_pl_start, B_pl_start, Comp_start, n_A, P_B, K_comp)
assign_gate_rows(A_pl_start, n_A, 'r', comp_A['W_ir_P'], W_hh_r_A,
                 comp_A['b_ir_P'], comp_A['b_hr_P'] + b_hr_const_A)
# z gate
W_hh_z_A = build_W_hh_rows(comp_A['W_hz_PP'], np.zeros((n_A, P_B)), W_hz_PN_A_red,
                            A_pl_start, B_pl_start, Comp_start, n_A, P_B, K_comp)
assign_gate_rows(A_pl_start, n_A, 'z', comp_A['W_iz_P'], W_hh_z_A,
                 comp_A['b_iz_P'], comp_A['b_hz_P'] + b_hz_const_A)
# n gate
W_hh_n_A = build_W_hh_rows(comp_A['W_hn_PP'], np.zeros((n_A, P_B)), W_hn_PN_A_red,
                            A_pl_start, B_pl_start, Comp_start, n_A, P_B, K_comp)
assign_gate_rows(A_pl_start, n_A, 'n', comp_A['W_in_P'], W_hh_n_A,
                 comp_A['b_in_P'], comp_A['b_hn_P'] + b_hn_const_A)

# ---- B Plastic Units (16..31) ----
n_B = P_B
# r gate
W_hh_r_B = build_W_hh_rows(comp_B['W_hr_PP'], np.zeros((n_B, P_A)), W_hr_PN_B_red,
                            B_pl_start, A_pl_start, Comp_start, n_B, P_A, K_comp)
assign_gate_rows(B_pl_start, n_B, 'r', comp_B['W_ir_P'], W_hh_r_B,
                 comp_B['b_ir_P'], comp_B['b_hr_P'] + b_hr_const_B)
# z gate
W_hh_z_B = build_W_hh_rows(comp_B['W_hz_PP'], np.zeros((n_B, P_A)), W_hz_PN_B_red,
                            B_pl_start, A_pl_start, Comp_start, n_B, P_A, K_comp)
assign_gate_rows(B_pl_start, n_B, 'z', comp_B['W_iz_P'], W_hh_z_B,
                 comp_B['b_iz_P'], comp_B['b_hz_P'] + b_hz_const_B)
# n gate
W_hh_n_B = build_W_hh_rows(comp_B['W_hn_PP'], np.zeros((n_B, P_A)), W_hn_PN_B_red,
                            B_pl_start, A_pl_start, Comp_start, n_B, P_A, K_comp)
assign_gate_rows(B_pl_start, n_B, 'n', comp_B['W_in_P'], W_hh_n_B,
                 comp_B['b_in_P'], comp_B['b_hn_P'] + b_hn_const_B)

# ---- Compressed Units (32..43) ----
n_C = K_comp
# These units: r=1, z=0, n = linear dynamics
# r gate: constant 1 -> large positive bias
W_ih_r_C = np.zeros((n_C, 8))
W_hh_r_C = np.zeros((n_C, H_total))
b_ih_r_C = np.full(n_C, 10.0)  # sigmoid(10) ≈ 1
b_hh_r_C = np.zeros(n_C)
assign_gate_rows(Comp_start, n_C, 'r', W_ih_r_C, W_hh_r_C, b_ih_r_C, b_hh_r_C)

# z gate: constant 0 -> large negative bias
W_ih_z_C = np.zeros((n_C, 8))
W_hh_z_C = np.zeros((n_C, H_total))
b_ih_z_C = np.full(n_C, -10.0)  # sigmoid(-10) ≈ 0
b_hh_z_C = np.zeros(n_C)
assign_gate_rows(Comp_start, n_C, 'z', W_ih_z_C, W_hh_z_C, b_ih_z_C, b_hh_z_C)

# n gate: linear dynamics
# W_ih_n = B_red_x (part for input)
B_red_x = B_red[:, :8]  # (K_comp, 8)
W_ih_n_C = B_red_x
# W_hh_n: columns for plastic A (0..15), plastic B (16..31), compressed (32..43)
B_red_PA = B_red[:, 8:8+P_A]  # (K_comp, P_A)
B_red_PB = B_red[:, 8+P_A:8+P_A+P_B]  # (K_comp, P_B)
W_hh_n_C = np.zeros((n_C, H_total))
W_hh_n_C[:, A_pl_start:A_pl_start+P_A] = B_red_PA
W_hh_n_C[:, B_pl_start:B_pl_start+P_B] = B_red_PB
W_hh_n_C[:, Comp_start:Comp_start+K_comp] = A_red
# b_ih_n = c_red
b_ih_n_C = c_red
b_hh_n_C = np.zeros(n_C)
assign_gate_rows(Comp_start, n_C, 'n', W_ih_n_C, W_hh_n_C, b_ih_n_C, b_hh_n_C)

# ---- Output V and c ----
# A outputs (0..3)
V[0:4, A_pl_start:A_pl_start+P_A] = comp_A['V_P']  # (4, P_A)
V[0:4, Comp_start:Comp_start+K_comp] = V_out_A_red  # (4, K_comp)
c[0:4] = arrays['A_c'] + c_A_corr

# B outputs (4..7)
V[4:8, B_pl_start:B_pl_start+P_B] = comp_B['V_P']
V[4:8, Comp_start:Comp_start+K_comp] = V_out_B_red
c[4:8] = arrays['B_c'] + c_B_corr

# Check for any NaNs/Infs
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")

# Check max abs values
print("Max abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs b_ih:", np.max(np.abs(b_ih)))
print("Max abs b_hh:", np.max(np.abs(b_hh)))
print("Max abs V:", np.max(np.abs(V)))

# Save
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved merged GRU to /work/answer.npz")
