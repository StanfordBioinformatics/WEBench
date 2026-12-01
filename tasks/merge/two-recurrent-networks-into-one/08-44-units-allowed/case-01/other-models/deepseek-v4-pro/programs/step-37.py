# WHY: Build the merged GRU weights by computing PCA basis, reduced dynamics, and assembling all components.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Load source arrays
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

# Load state data for PCA
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic = np.where(is_plastic)[0]
    non_plastic = np.where(~is_plastic)[0]
    return plastic, non_plastic

def build_source_components(W_ih, W_hh, b_ih, b_hh, V, c_out, state_data):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    K = len(non_plastic)
    
    # Extract submatrices
    # Indices
    p_idx = plastic
    n_idx = non_plastic
    
    # Gate weights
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
    
    # Plastic components
    W_ir_P = W_ir[p_idx]  # (P,8)
    W_iz_P = W_iz[p_idx]
    W_in_P = W_in[p_idx]
    b_ir_P = b_ir[p_idx]
    b_iz_P = b_iz[p_idx]
    b_in_P = b_in[p_idx]
    b_hr_P = b_hr[p_idx]
    b_hz_P = b_hz[p_idx]
    b_hn_P = b_hn[p_idx]
    
    W_hr_PP = W_hr[p_idx][:, p_idx]  # (P,P)
    W_hz_PP = W_hz[p_idx][:, p_idx]
    W_hn_PP = W_hn[p_idx][:, p_idx]
    W_hr_PN = W_hr[p_idx][:, n_idx]  # (P,K)
    W_hz_PN = W_hz[p_idx][:, n_idx]
    W_hn_PN = W_hn[p_idx][:, n_idx]
    
    # Non-plastic components
    W_in_N = W_in[n_idx]  # (K,8)
    W_hn_NP = W_hn[n_idx][:, p_idx]  # (K,P)
    W_hn_NN = W_hn[n_idx][:, n_idx]  # (K,K)
    b_in_N = b_in[n_idx]
    b_hn_N = b_hn[n_idx]
    
    # Constant gates for non-plastic
    r0 = 1 / (1 + np.exp(-(b_ir + b_hr)))
    z0 = 1 / (1 + np.exp(-(b_iz + b_hz)))
    r0_N = r0[n_idx]
    z0_N = z0[n_idx]
    
    # Linear dynamics matrices
    A_NN = np.diag(z0_N) + np.diag((1 - z0_N) * r0_N) @ W_hn_NN
    A_NP = np.diag((1 - z0_N) * r0_N) @ W_hn_NP
    B_N = np.diag(1 - z0_N) @ W_in_N
    c_N = (1 - z0_N) * (b_in_N + r0_N * b_hn_N)
    
    # Output
    V_P = V[:, p_idx]  # (4,P)
    V_N = V[:, n_idx]  # (4,K)
    
    # PCA on non-plastic states
    H_N_flat = state_data[:, :, n_idx].reshape(-1, K)  # (N, K)
    mean_N = np.mean(H_N_flat, axis=0)  # (K,)
    H_centered = H_N_flat - mean_N
    U_pca, S_pca, Vt_pca = np.linalg.svd(H_centered, full_matrices=False)
    # S_pca are singular values, Vt_pca rows are principal directions
    
    return {
        'P': P, 'K': K,
        'p_idx': p_idx, 'n_idx': n_idx,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'W_hr_PN': W_hr_PN, 'W_hz_PN': W_hz_PN, 'W_hn_PN': W_hn_PN,
        'A_NN': A_NN, 'A_NP': A_NP, 'B_N': B_N, 'c_N': c_N,
        'r0_N': r0_N, 'z0_N': z0_N,
        'V_P': V_P, 'V_N': V_N, 'c_out': c_out,
        'mean_N': mean_N,
        'S_pca': S_pca, 'Vt_pca': Vt_pca,
    }

print("Building components for A...")
comp_A = build_source_components(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
    arrays['A_V'], arrays['A_c'], A_state)

print("Building components for B...")
comp_B = build_source_components(
    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'],
    arrays['B_V'], arrays['B_c'], B_state)

# Choose K for each
K_A = 6
K_B = 6

def compute_compressed(comp, K):
    mean_N = comp['mean_N']
    Vt = comp['Vt_pca']  # (K_full, K_full)
    basis = Vt[:K].T  # (K_full, K)
    
    A_NN = comp['A_NN']
    A_NP = comp['A_NP']
    B_N = comp['B_N']
    c_N = comp['c_N']
    
    A_red = basis.T @ A_NN @ basis  # (K,K)
    B_red_P = basis.T @ A_NP  # (K, P)
    B_red_x = basis.T @ B_N  # (K, 8)
    c_red = basis.T @ (A_NN @ mean_N + c_N - mean_N)
    
    # Output matrices
    V_N = comp['V_N']  # (4, K_full)
    V_red = V_N @ basis  # (4, K)
    V_const = V_N @ mean_N  # (4,)
    
    # Plastic gate contributions from non-plastic
    W_hr_PN = comp['W_hr_PN']  # (P, K_full)
    W_hz_PN = comp['W_hz_PN']
    W_hn_PN = comp['W_hn_PN']
    
    W_hr_red = W_hr_PN @ basis  # (P, K)
    W_hz_red = W_hz_PN @ basis
    W_hn_red = W_hn_PN @ basis
    
    b_hr_const = W_hr_PN @ mean_N  # (P,)
    b_hz_const = W_hz_PN @ mean_N
    b_hn_const = W_hn_PN @ mean_N
    
    return {
        'basis': basis,
        'A_red': A_red, 'B_red_P': B_red_P, 'B_red_x': B_red_x, 'c_red': c_red,
        'V_red': V_red, 'V_const': V_const,
        'W_hr_red': W_hr_red, 'W_hz_red': W_hz_red, 'W_hn_red': W_hn_red,
        'b_hr_const': b_hr_const, 'b_hz_const': b_hz_const, 'b_hn_const': b_hn_const,
    }

print("Computing compressed representations...")
red_A = compute_compressed(comp_A, K_A)
red_B = compute_compressed(comp_B, K_B)

print("A: A_red shape:", red_A['A_red'].shape)
print("B: A_red shape:", red_B['A_red'].shape)

# Now assemble the full merged GRU
H_total = 44
K_A = 6
K_B = 6
P_A = 16
P_B = 16

# Index ranges
A_plastic_start = 0
A_comp_start = 16
B_plastic_start = 22
B_comp_start = 38

# Initialize all weights to zero
W_ih = np.zeros((3 * H_total, 8))
W_hh = np.zeros((3 * H_total, H_total))
b_ih = np.zeros(3 * H_total)
b_hh = np.zeros(3 * H_total)
V = np.zeros((8, H_total))
c = np.zeros(8)

# Convenience functions to assign slices
def set_r(unit_indices, W_ih_r, W_hh_r, b_ih_r, b_hh_r):
    # unit_indices: array of unit indices (0..H-1)
    # W_ih_r: (len, 8)
    # W_hh_r: (len, H) or we assign columns
    for i, idx in enumerate(unit_indices):
        W_ih[idx, :] = W_ih_r[i]
        W_hh[idx, :] = W_hh_r[i]
        b_ih[idx] = b_ih_r[i]
        b_hh[idx] = b_hh_r[i]

def set_z(unit_indices, W_ih_z, W_hh_z, b_ih_z, b_hh_z):
    offset = H_total
    for i, idx in enumerate(unit_indices):
        W_ih[offset + idx, :] = W_ih_z[i]
        W_hh[offset + idx, :] = W_hh_z[i]
        b_ih[offset + idx] = b_ih_z[i]
        b_hh[offset + idx] = b_hh_z[i]

def set_n(unit_indices, W_ih_n, W_hh_n, b_ih_n, b_hh_n):
    offset = 2 * H_total
    for i, idx in enumerate(unit_indices):
        W_ih[offset + idx, :] = W_ih_n[i]
        W_hh[offset + idx, :] = W_hh_n[i]
        b_ih[offset + idx] = b_ih_n[i]
        b_hh[offset + idx] = b_hh_n[i]

# Helper to build W_hh rows for a set of units with specific blocks
def build_W_hh_row(weights_plastic, weights_comp, plastic_start, comp_start, P, K):
    # weights_plastic: (n_units, P)
    # weights_comp: (n_units, K)
    # returns (n_units, H_total) array
    n = weights_plastic.shape[0]
    row = np.zeros((n, H_total))
    if P > 0:
        row[:, plastic_start:plastic_start+P] = weights_plastic
    if K > 0:
        row[:, comp_start:comp_start+K] = weights_comp
    return row

# ============ A Plastic Units (0..15) ============
idx_A_plastic = np.arange(A_plastic_start, A_plastic_start + P_A)
# r gate
W_hr_A_plastic = build_W_hh_row(comp_A['W_hr_PP'], red_A['W_hr_red'], A_plastic_start, A_comp_start, P_A, K_A)
set_r(idx_A_plastic, comp_A['W_ir_P'], W_hr_A_plastic, comp_A['b_ir_P'], comp_A['b_hr_P'] + red_A['b_hr_const'])
# z gate
W_hz_A_plastic = build_W_hh_row(comp_A['W_hz_PP'], red_A['W_hz_red'], A_plastic_start, A_comp_start, P_A, K_A)
set_z(idx_A_plastic, comp_A['W_iz_P'], W_hz_A_plastic, comp_A['b_iz_P'], comp_A['b_hz_P'] + red_A['b_hz_const'])
# n gate
W_hn_A_plastic = build_W_hh_row(comp_A['W_hn_PP'], red_A['W_hn_red'], A_plastic_start, A_comp_start, P_A, K_A)
set_n(idx_A_plastic, comp_A['W_in_P'], W_hn_A_plastic, comp_A['b_in_P'], comp_A['b_hn_P'] + red_A['b_hn_const'])

# ============ A Compressed Units (16..21) ============
idx_A_comp = np.arange(A_comp_start, A_comp_start + K_A)
# r gate: constant 1
set_r(idx_A_comp, np.zeros((K_A, 8)), np.zeros((K_A, H_total)), np.full(K_A, 10.0), np.zeros(K_A))
# z gate: constant 0
set_z(idx_A_comp, np.zeros((K_A, 8)), np.zeros((K_A, H_total)), np.full(K_A, -10.0), np.zeros(K_A))
# n gate: linear dynamics
W_hn_A_comp = build_W_hh_row(red_A['B_red_P'], red_A['A_red'], A_plastic_start, A_comp_start, P_A, K_A)
set_n(idx_A_comp, red_A['B_red_x'], W_hn_A_comp, red_A['c_red'], np.zeros(K_A))

# ============ B Plastic Units (22..37) ============
idx_B_plastic = np.arange(B_plastic_start, B_plastic_start + P_B)
# r gate
W_hr_B_plastic = build_W_hh_row(comp_B['W_hr_PP'], red_B['W_hr_red'], B_plastic_start, B_comp_start, P_B, K_B)
set_r(idx_B_plastic, comp_B['W_ir_P'], W_hr_B_plastic, comp_B['b_ir_P'], comp_B['b_hr_P'] + red_B['b_hr_const'])
# z gate
W_hz_B_plastic = build_W_hh_row(comp_B['W_hz_PP'], red_B['W_hz_red'], B_plastic_start, B_comp_start, P_B, K_B)
set_z(idx_B_plastic, comp_B['W_iz_P'], W_hz_B_plastic, comp_B['b_iz_P'], comp_B['b_hz_P'] + red_B['b_hz_const'])
# n gate
W_hn_B_plastic = build_W_hh_row(comp_B['W_hn_PP'], red_B['W_hn_red'], B_plastic_start, B_comp_start, P_B, K_B)
set_n(idx_B_plastic, comp_B['W_in_P'], W_hn_B_plastic, comp_B['b_in_P'], comp_B['b_hn_P'] + red_B['b_hn_const'])

# ============ B Compressed Units (38..43) ============
idx_B_comp = np.arange(B_comp_start, B_comp_start + K_B)
set_r(idx_B_comp, np.zeros((K_B, 8)), np.zeros((K_B, H_total)), np.full(K_B, 10.0), np.zeros(K_B))
set_z(idx_B_comp, np.zeros((K_B, 8)), np.zeros((K_B, H_total)), np.full(K_B, -10.0), np.zeros(K_B))
W_hn_B_comp = build_W_hh_row(red_B['B_red_P'], red_B['A_red'], B_plastic_start, B_comp_start, P_B, K_B)
set_n(idx_B_comp, red_B['B_red_x'], W_hn_B_comp, red_B['c_red'], np.zeros(K_B))

# ============ Output V and c ============
# A outputs (0..3)
V[0:4, A_plastic_start:A_plastic_start+P_A] = comp_A['V_P']  # (4,16)
V[0:4, A_comp_start:A_comp_start+K_A] = red_A['V_red']  # (4,6)
c[0:4] = comp_A['c_out'] + red_A['V_const']

# B outputs (4..7)
V[4:8, B_plastic_start:B_plastic_start+P_B] = comp_B['V_P']
V[4:8, B_comp_start:B_comp_start+K_B] = red_B['V_red']
c[4:8] = comp_B['c_out'] + red_B['V_const']

print("Merged GRU built.")
print("Checking shapes: W_ih", W_ih.shape, "W_hh", W_hh.shape, "b_ih", b_ih.shape, "b_hh", b_hh.shape, "V", V.shape, "c", c.shape)

# Check for NaNs or infs
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")

# Check max magnitude
print("Max abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs b_ih:", np.max(np.abs(b_ih)))
print("Max abs b_hh:", np.max(np.abs(b_hh)))
print("Max abs V:", np.max(np.abs(V)))

# Save the merged GRU
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved to /work/answer.npz")
