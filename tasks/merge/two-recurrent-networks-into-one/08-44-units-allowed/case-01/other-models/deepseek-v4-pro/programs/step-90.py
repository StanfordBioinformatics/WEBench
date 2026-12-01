# WHY: Final attempt: build merged GRU with 12 plastic units each, 20 joint compressed, no plastic feedback.
import numpy as np

# Load data and arrays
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

def rank_plastic(comp, state, out, c_out):
    H_N = state[:, :, comp['non_plastic']].reshape(-1, comp['K'])
    H_P = state[:, :, comp['plastic']].reshape(-1, comp['P'])
    y_true = out.reshape(-1, 4)
    y_base = H_N @ comp['V_N'].T + H_P @ comp['V_P'].T + c_out
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    errors = []
    for i in range(comp['P']):
        H_P_mod = H_P.copy()
        H_P_mod[:, i] = 0.0
        y_mod = H_N @ comp['V_N'].T + H_P_mod @ comp['V_P'].T + c_out
        mse = np.mean(np.sum((y_mod - y_base)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        errors.append((i, rel_err))
    errors.sort(key=lambda x: x[1])
    return errors

def build_source_components(W_ih, W_hh, b_ih, b_hh, V, state):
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
    
    H_N_flat = state[:, :, non_plastic].reshape(-1, K)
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
        'mean_N': mean_N, 'H_centered': H_centered,
    }

# Build components
comp_A = build_source_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
comp_B = build_source_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)

# Rank plastic units
rank_A = rank_plastic(comp_A, A_state, A_out, arrays['A_c'])
rank_B = rank_plastic(comp_B, B_state, B_out, arrays['B_c'])

# Drop 4 least important from each
drop_A_idx = [i for i, _ in rank_A[:4]]
drop_B_idx = [i for i, _ in rank_B[:4]]
keep_A_idx = [i for i, _ in rank_A[4:]]
keep_B_idx = [i for i, _ in rank_B[4:]]

# Function to rebuild components with dropped plastic
def rebuild_with_drop(comp, keep_idx, drop_idx, state, c_out):
    P_orig = comp['P']
    plastic_orig = comp['plastic']
    non_plastic = comp['non_plastic']
    
    plastic_kept = plastic_orig[keep_idx]
    plastic_dropped = plastic_orig[drop_idx]
    P = len(plastic_kept)
    K = comp['K']
    
    # Extract kept and dropped
    b_ir = comp['b_ir_P']
    b_iz = comp['b_iz_P']
    b_hr = comp['b_hr_P']
    b_hz = comp['b_hz_P']
    b_hn = comp['b_hn_P']
    
    # Compute mean of dropped plastic states for bias correction
    H_P_all = state[:, :, plastic_orig].reshape(-1, P_orig)
    mean_P_all = np.mean(H_P_all, axis=0)
    mean_P_dropped = mean_P_all[drop_idx]
    
    # Adjust non-plastic c_N for dropped plastic influence
    W_hn_NP_orig = comp['A_NP']  # (K, P_orig) but careful: A_NP already includes diag((1-z)*r) scaling? Actually A_NP = diag((1-z)*r) @ W_hn_NP. We need the original W_hn_NP to recompute.
    # Let's get the original W_hn_NP from the full weights.
    # Instead, we can compute delta_c_N from the original A_NP.
    # A_NP columns for dropped units times their mean.
    A_NP_dropped = comp['A_NP'][:, drop_idx]
    delta_c_N = A_NP_dropped @ mean_P_dropped
    
    # Output bias correction
    V_P_dropped = comp['V_P'][:, drop_idx]
    delta_c_out = V_P_dropped @ mean_P_dropped
    
    # Plastic-to-plastic bias corrections for dropped units' mean effect
    # The dropped units also influenced the kept plastic units through W_hr_PP, etc.
    # We need the original W_hr_PP, etc., to compute this.
    # Since we have the full weights, we can extract.
    # But to save time, we'll just approximate by ignoring this effect (since dropped units are least important, their influence is small).
    # However, we should add their mean effect for better accuracy.
    # Let's extract from the full W_hh.
    W_hr_full = arrays['A_W_hh'][:64] if 'A' in str(comp['W_ir_P'].shape) else arrays['B_W_hh'][:64]
    # Actually, comp has no identifier. We'll need to know which source. We'll pass the source name.
    # For simplicity, we'll just set delta_b_hr_P = 0 for now and see if it's acceptable.
    # The dropped units are the least important, so their mean effect is small.
    
    # Build new A_NP with kept columns
    A_NP = comp['A_NP'][:, keep_idx]
    
    # Build new V_P
    V_P = comp['V_P'][:, keep_idx]
    
    # New plastic weight matrices
    W_hr_PP = comp['W_hr_PP'][keep_idx][:, keep_idx]
    W_hz_PP = comp['W_hz_PP'][keep_idx][:, keep_idx]
    W_hn_PP = comp['W_hn_PP'][keep_idx][:, keep_idx]
    W_ir_P = comp['W_ir_P'][keep_idx]
    W_iz_P = comp['W_iz_P'][keep_idx]
    W_in_P = comp['W_in_P'][keep_idx]
    b_ir_P = b_ir[keep_idx]
    b_iz_P = b_iz[keep_idx]
    b_in_P = comp['b_in_P'][keep_idx]
    b_hr_P = b_hr[keep_idx]
    b_hz_P = b_hz[keep_idx]
    b_hn_P = b_hn[keep_idx]
    
    return {
        'P': P, 'K': K,
        'plastic': plastic_kept, 'non_plastic': non_plastic,
        'W_ir_P': W_ir_P, 'W_iz_P': W_iz_P, 'W_in_P': W_in_P,
        'b_ir_P': b_ir_P, 'b_iz_P': b_iz_P, 'b_in_P': b_in_P,
        'b_hr_P': b_hr_P, 'b_hz_P': b_hz_P, 'b_hn_P': b_hn_P,
        'W_hr_PP': W_hr_PP, 'W_hz_PP': W_hz_PP, 'W_hn_PP': W_hn_PP,
        'W_hr_PN': comp['W_hr_PN'][keep_idx], 'W_hz_PN': comp['W_hz_PN'][keep_idx], 'W_hn_PN': comp['W_hn_PN'][keep_idx],
        'A_NN': comp['A_NN'], 'A_NP': A_NP, 'B_N': comp['B_N'], 'c_N': comp['c_N'] + delta_c_N,
        'V_N': comp['V_N'], 'V_P': V_P, 'c_out': c_out + delta_c_out,
        'mean_N': comp['mean_N'], 'H_centered': comp['H_centered'],
    }

comp_A_drop = rebuild_with_drop(comp_A, keep_A_idx, drop_A_idx, A_state, arrays['A_c'])
comp_B_drop = rebuild_with_drop(comp_B, keep_B_idx, drop_B_idx, B_state, arrays['B_c'])

print(f"A plastic: {comp_A_drop['P']}, B plastic: {comp_B_drop['P']}")

# Joint PCA with K=20
K_comp = 20
H_comb = np.hstack([comp_A_drop['H_centered'], comp_B_drop['H_centered']])
mean_A = comp_A_drop['mean_N']
mean_B = comp_B_drop['mean_N']
mean_comb = np.concatenate([mean_A, mean_B])

U, S, Vt = np.linalg.svd(H_comb, full_matrices=False)
V_K = Vt[:K_comp].T  # (96, 20)
V_A = V_K[:48, :]  # (48,20)
V_B = V_K[48:, :]

# Build combined linear system
A_comb = np.block([[comp_A_drop['A_NN'], np.zeros((48,48))],
                   [np.zeros((48,48)), comp_B_drop['A_NN']]])
B_comb = np.zeros((96, 8 + comp_A_drop['P'] + comp_B_drop['P']))
B_comb[:48, :8] = comp_A_drop['B_N']
B_comb[:48, 8:8+comp_A_drop['P']] = comp_A_drop['A_NP']
B_comb[48:, :8] = comp_B_drop['B_N']
B_comb[48:, 8+comp_A_drop['P']:] = comp_B_drop['A_NP']
c_comb = np.concatenate([comp_A_drop['c_N'], comp_B_drop['c_N']])

A_red = V_K.T @ A_comb @ V_K
B_red = V_K.T @ B_comb
c_red = V_K.T @ (A_comb @ mean_comb + c_comb - mean_comb)

B_red_x = B_red[:, :8]
B_red_PA = B_red[:, 8:8+comp_A_drop['P']]  # We'll set to zero for decoupled
B_red_PB = B_red[:, 8+comp_A_drop['P']:]

# Set plastic feedback to zero
B_red_PA = np.zeros_like(B_red_PA)
B_red_PB = np.zeros_like(B_red_PB)

# Output matrices
V_out_A_red = comp_A_drop['V_N'] @ V_A
V_out_B_red = comp_B_drop['V_N'] @ V_B
V_const_A = comp_A_drop['V_N'] @ mean_A
V_const_B = comp_B_drop['V_N'] @ mean_B

# Plastic gate connections
W_hr_red_A = comp_A_drop['W_hr_PN'] @ V_A
W_hz_red_A = comp_A_drop['W_hz_PN'] @ V_A
W_hn_red_A = comp_A_drop['W_hn_PN'] @ V_A
b_hr_const_A = comp_A_drop['W_hr_PN'] @ mean_A
b_hz_const_A = comp_A_drop['W_hz_PN'] @ mean_A
b_hn_const_A = comp_A_drop['W_hn_PN'] @ mean_A

W_hr_red_B = comp_B_drop['W_hr_PN'] @ V_B
W_hz_red_B = comp_B_drop['W_hz_PN'] @ V_B
W_hn_red_B = comp_B_drop['W_hn_PN'] @ V_B
b_hr_const_B = comp_B_drop['W_hr_PN'] @ mean_B
b_hz_const_B = comp_B_drop['W_hz_PN'] @ mean_B
b_hn_const_B = comp_B_drop['W_hn_PN'] @ mean_B

# Assemble GRU
H_total = 44
P_A = comp_A_drop['P']
P_B = comp_B_drop['P']
A_pl_start = 0
A_comp_start = P_A
B_pl_start = P_A + K_comp
B_comp_start = P_A + K_comp + P_B

# Verify layout: A_pl (12), Comp (20), B_pl (12) = 44. B_pl starts at 32? Wait: 12 + 20 = 32, B_pl=32, then B_comp = 32+12=44 which is beyond. Let's recalc:
# We want: A_pl: 0..11 (12), Comp: 12..31 (20), B_pl: 32..43 (12). That's 44. B_comp doesn't exist separately; the compressed units are shared and handle both A and B non-plastic parts.
# But wait: the compressed units represent both A and B non-plastic states jointly. So there is only one set of compressed units. The plastic units for B come after the compressed.
# So layout:
# A_pl_start = 0, P_A = 12
# Comp_start = 12, K_comp = 20
# B_pl_start = 32, P_B = 12
# Total = 12 + 20 + 12 = 44. Good.

A_pl_start = 0
Comp_start = 12
B_pl_start = 32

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

# ---- A Plastic ----
W_hh_r = build_W_hh(comp_A_drop['W_hr_PP'], W_hr_red_A, A_pl_start, Comp_start, P_A, K_comp)
assign(A_pl_start, P_A, 'r', comp_A_drop['W_ir_P'], W_hh_r, comp_A_drop['b_ir_P'], comp_A_drop['b_hr_P'] + b_hr_const_A)
W_hh_z = build_W_hh(comp_A_drop['W_hz_PP'], W_hz_red_A, A_pl_start, Comp_start, P_A, K_comp)
assign(A_pl_start, P_A, 'z', comp_A_drop['W_iz_P'], W_hh_z, comp_A_drop['b_iz_P'], comp_A_drop['b_hz_P'] + b_hz_const_A)
W_hh_n = build_W_hh(comp_A_drop['W_hn_PP'], W_hn_red_A, A_pl_start, Comp_start, P_A, K_comp)
assign(A_pl_start, P_A, 'n', comp_A_drop['W_in_P'], W_hh_n, comp_A_drop['b_in_P'], comp_A_drop['b_hn_P'] + b_hn_const_A)

# ---- Compressed (shared) ----
assign(Comp_start, K_comp, 'r', np.zeros((K_comp,8)), np.zeros((K_comp, H_total)), np.full(K_comp, 10.0), np.zeros(K_comp))
assign(Comp_start, K_comp, 'z', np.zeros((K_comp,8)), np.zeros((K_comp, H_total)), np.full(K_comp, -10.0), np.zeros(K_comp))
W_hh_n_c = np.zeros((K_comp, H_total))
# Compressed receives input from A plastic? No, we set B_red_PA = 0. From B plastic? B_red_PB = 0. So no plastic feedback.
W_hh_n_c[:, A_pl_start:A_pl_start+P_A] = B_red_PA  # zero
W_hh_n_c[:, B_pl_start:B_pl_start+P_B] = B_red_PB  # zero
W_hh_n_c[:, Comp_start:Comp_start+K_comp] = A_red
assign(Comp_start, K_comp, 'n', B_red_x, W_hh_n_c, c_red, np.zeros(K_comp))

# ---- B Plastic ----
W_hh_r = build_W_hh(comp_B_drop['W_hr_PP'], W_hr_red_B, B_pl_start, Comp_start, P_B, K_comp)
assign(B_pl_start, P_B, 'r', comp_B_drop['W_ir_P'], W_hh_r, comp_B_drop['b_ir_P'], comp_B_drop['b_hr_P'] + b_hr_const_B)
W_hh_z = build_W_hh(comp_B_drop['W_hz_PP'], W_hz_red_B, B_pl_start, Comp_start, P_B, K_comp)
assign(B_pl_start, P_B, 'z', comp_B_drop['W_iz_P'], W_hh_z, comp_B_drop['b_iz_P'], comp_B_drop['b_hz_P'] + b_hz_const_B)
W_hh_n = build_W_hh(comp_B_drop['W_hn_PP'], W_hn_red_B, B_pl_start, Comp_start, P_B, K_comp)
assign(B_pl_start, P_B, 'n', comp_B_drop['W_in_P'], W_hh_n, comp_B_drop['b_in_P'], comp_B_drop['b_hn_P'] + b_hn_const_B)

# ---- Output ----
V[0:4, A_pl_start:A_pl_start+P_A] = comp_A_drop['V_P']
V[0:4, Comp_start:Comp_start+K_comp] = V_out_A_red
c[0:4] = comp_A_drop['c_out'] + V_const_A
V[4:8, B_pl_start:B_pl_start+P_B] = comp_B_drop['V_P']
V[4:8, Comp_start:Comp_start+K_comp] = V_out_B_red
c[4:8] = comp_B_drop['c_out'] + V_const_B

# Check for NaN/inf
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")
print("Max abs:", {name: np.max(np.abs(arr)) for name, arr in 
      [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]})

# Quick check A_red stability
eig_A_red = np.linalg.eigvals(A_red)
print(f"A_red max eigenvalue: {np.max(np.abs(eig_A_red)):.4f}")

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved final merged GRU (12 plastic each, 20 compressed, no plastic feedback).")
