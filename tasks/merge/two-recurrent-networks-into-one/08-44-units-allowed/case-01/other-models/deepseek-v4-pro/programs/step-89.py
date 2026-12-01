# WHY: Final grid search over K_comp and plastic feedback, then submit best GRU.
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

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -50, 50)))

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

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

comp_A = build_source_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
comp_B = build_source_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)

def build_joint_pca(comp_A, comp_B, K_comp):
    # Joint PCA on concatenated centered states
    H_centered_A = comp_A['H_centered']  # (N, 48)
    H_centered_B = comp_B['H_centered']  # (N, 48)
    H_comb = np.hstack([H_centered_A, H_centered_B])  # (N, 96)
    mean_A = comp_A['mean_N']
    mean_B = comp_B['mean_N']
    mean_comb = np.concatenate([mean_A, mean_B])
    
    U, S, Vt = np.linalg.svd(H_comb, full_matrices=False)
    V_K = Vt[:K_comp].T  # (96, K_comp)
    
    V_A = V_K[:48, :]  # (48, K_comp)
    V_B = V_K[48:, :]
    
    # Build combined linear system
    A_comb = np.block([[comp_A['A_NN'], np.zeros((48, 48))],
                       [np.zeros((48, 48)), comp_B['A_NN']]])  # (96,96)
    # B_comb: inputs = [x (8); h_PA (16); h_PB (16)]
    B_comb = np.zeros((96, 8 + comp_A['P'] + comp_B['P']))
    B_comb[:48, :8] = comp_A['B_N']
    B_comb[:48, 8:8+comp_A['P']] = comp_A['A_NP']
    B_comb[48:, :8] = comp_B['B_N']
    B_comb[48:, 8+comp_A['P']:] = comp_B['A_NP']
    c_comb = np.concatenate([comp_A['c_N'], comp_B['c_N']])
    
    A_red = V_K.T @ A_comb @ V_K  # (K_comp, K_comp)
    B_red = V_K.T @ B_comb  # (K_comp, 8+P_A+P_B)
    c_red = V_K.T @ (A_comb @ mean_comb + c_comb - mean_comb)
    
    B_red_x = B_red[:, :8]
    B_red_PA = B_red[:, 8:8+comp_A['P']]
    B_red_PB = B_red[:, 8+comp_A['P']:]
    
    # Output matrices
    V_out_A_red = comp_A['V_N'] @ V_A  # (4, K_comp)
    V_out_B_red = comp_B['V_N'] @ V_B  # (4, K_comp)
    V_const_A = comp_A['V_N'] @ mean_A
    V_const_B = comp_B['V_N'] @ mean_B
    
    # Plastic gate connections from compressed
    W_hr_red_A = comp_A['W_hr_PN'] @ V_A
    W_hz_red_A = comp_A['W_hz_PN'] @ V_A
    W_hn_red_A = comp_A['W_hn_PN'] @ V_A
    b_hr_const_A = comp_A['W_hr_PN'] @ mean_A
    b_hz_const_A = comp_A['W_hz_PN'] @ mean_A
    b_hn_const_A = comp_A['W_hn_PN'] @ mean_A
    
    W_hr_red_B = comp_B['W_hr_PN'] @ V_B
    W_hz_red_B = comp_B['W_hz_PN'] @ V_B
    W_hn_red_B = comp_B['W_hn_PN'] @ V_B
    b_hr_const_B = comp_B['W_hr_PN'] @ mean_B
    b_hz_const_B = comp_B['W_hz_PN'] @ mean_B
    b_hn_const_B = comp_B['W_hn_PN'] @ mean_B
    
    return {
        'V_K': V_K, 'V_A': V_A, 'V_B': V_B,
        'A_red': A_red, 'B_red_x': B_red_x, 'B_red_PA': B_red_PA, 'B_red_PB': B_red_PB, 'c_red': c_red,
        'V_out_A_red': V_out_A_red, 'V_out_B_red': V_out_B_red,
        'V_const_A': V_const_A, 'V_const_B': V_const_B,
        'W_hr_red_A': W_hr_red_A, 'W_hz_red_A': W_hz_red_A, 'W_hn_red_A': W_hn_red_A,
        'b_hr_const_A': b_hr_const_A, 'b_hz_const_A': b_hz_const_A, 'b_hn_const_A': b_hn_const_A,
        'W_hr_red_B': W_hr_red_B, 'W_hz_red_B': W_hz_red_B, 'W_hn_red_B': W_hn_red_B,
        'b_hr_const_B': b_hr_const_B, 'b_hz_const_B': b_hz_const_B, 'b_hn_const_B': b_hn_const_B,
    }

def simulate_full_GRU(comp, joint, K_comp, X, c_out, V_P, is_A=True, use_feedback=False):
    """Simulate the GRU given compressed dynamics from joint PCA."""
    if is_A:
        V_basis = joint['V_A']  # (48, K_comp)
        mean_N = comp['mean_N']
        A_red = joint['A_red']
        B_red_x = joint['B_red_x']
        B_red_P = joint['B_red_PA'] if use_feedback else np.zeros((K_comp, comp['P']))
        c_red = joint['c_red']
        V_out_red = joint['V_out_A_red']
        V_const = joint['V_const_A']
        W_hr_red = joint['W_hr_red_A']
        W_hz_red = joint['W_hz_red_A']
        W_hn_red = joint['W_hn_red_A']
        b_hr_const = joint['b_hr_const_A']
        b_hz_const = joint['b_hz_const_A']
        b_hn_const = joint['b_hn_const_A']
    else:
        V_basis = joint['V_B']
        mean_N = comp['mean_N']
        A_red = joint['A_red']
        B_red_x = joint['B_red_x']
        B_red_P = joint['B_red_PB'] if use_feedback else np.zeros((K_comp, comp['P']))
        c_red = joint['c_red']
        V_out_red = joint['V_out_B_red']
        V_const = joint['V_const_B']
        W_hr_red = joint['W_hr_red_B']
        W_hz_red = joint['W_hz_red_B']
        W_hn_red = joint['W_hn_red_B']
        b_hr_const = joint['b_hr_const_B']
        b_hz_const = joint['b_hz_const_B']
        b_hn_const = joint['b_hn_const_B']
    
    P = comp['P']
    n_seq, T_len = X.shape[:2]
    N = n_seq * T_len
    
    h_P = np.zeros((N, P))
    h_C = np.zeros((N, K_comp))
    y = np.zeros((N, 4))
    
    h_P_prev = np.zeros(P)
    h_C_prev = np.zeros(K_comp)
    
    for t in range(N):
        s = t // T_len
        step = t % T_len
        x_t = X[s, step]
        
        # Compressed update (r=1, z=0)
        pre_C = A_red @ h_C_prev + B_red_x @ x_t + B_red_P @ h_P_prev + c_red
        h_C_t = np.tanh(pre_C)
        h_C[t] = h_C_t
        
        # Plastic update
        r_pre = (comp['W_ir_P'] @ x_t + comp['b_ir_P'] + 
                 comp['W_hr_PP'] @ h_P_prev + W_hr_red @ h_C_prev + 
                 comp['b_hr_P'] + b_hr_const)
        r_t = sigmoid(r_pre)
        z_pre = (comp['W_iz_P'] @ x_t + comp['b_iz_P'] + 
                 comp['W_hz_PP'] @ h_P_prev + W_hz_red @ h_C_prev + 
                 comp['b_hz_P'] + b_hz_const)
        z_t = sigmoid(z_pre)
        n_pre = (comp['W_in_P'] @ x_t + comp['b_in_P'] + 
                 r_t * (comp['W_hn_PP'] @ h_P_prev + W_hn_red @ h_C_prev + 
                        comp['b_hn_P'] + b_hn_const))
        n_t = np.tanh(n_pre)
        h_P_t = (1 - z_t) * n_t + z_t * h_P_prev
        h_P[t] = h_P_t
        
        # Output
        y[t] = V_out_red @ h_C_t + V_P @ h_P_t + c_out + V_const
        
        h_P_prev = h_P_t
        h_C_prev = h_C_t
    
    return y, h_C, h_P

def compute_EF(y_pred, y_true):
    mse = np.mean(np.sum((y_pred - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    E = np.sqrt(mse / denom)
    n_seq = 8
    T_len = 256
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    for s in range(n_seq):
        last_mask[s*T_len + 192:s*T_len + 256] = True
    mse_last = np.mean(np.sum((y_pred[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean_last = np.mean(y_true[last_mask], axis=0)
    denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
    F = np.sqrt(mse_last / denom_last)
    return E, F

A_out_flat = A_out.reshape(-1, 4)
B_out_flat = B_out.reshape(-1, 4)

print("Testing joint PCA configurations...")
best = None
best_max = 1e9

# We have 44 units. Plastic: 16+16=32. Compressed: 44-32=12.
# Test K_comp from 8 to 14 (by possibly dropping plastic units? We'll keep all plastic for now and test K=12, and also test dropping some plastic to increase K.)
# Since plastic dropping introduces error, we'll first test keeping all plastic and varying K_comp around 12.
# But 44-32=12 is fixed if we keep all plastic. So we can only do K_comp=12.
# We can also try dropping plastic units to free up more compressed units.

# Let's test K_comp = 12 (all plastic kept).
joint = build_joint_pca(comp_A, comp_B, 12)
for use_fb in [False, True]:
    y_A_sim, _, _ = simulate_full_GRU(comp_A, joint, 12, X, arrays['A_c'], comp_A['V_P'], is_A=True, use_feedback=use_fb)
    y_B_sim, _, _ = simulate_full_GRU(comp_B, joint, 12, X, arrays['B_c'], comp_B['V_P'], is_A=False, use_feedback=use_fb)
    E_A, F_A = compute_EF(y_A_sim, A_out_flat)
    E_B, F_B = compute_EF(y_B_sim, B_out_flat)
    max_E = max(E_A, E_B)
    print(f"K=12, feedback={use_fb}: E_A={E_A:.6f}, F_A={F_A:.6f}, E_B={E_B:.6f}, F_B={F_B:.6f}")
    if max_E < best_max:
        best_max = max_E
        best = (12, use_fb, joint, E_A, F_A, E_B, F_B)

# Also try dropping 1 plastic from each, giving K=14 (44-30=14). We need to rank plastic units.
def rank_plastic(comp, state, out, c_out):
    H_N = state[:, :, comp['non_plastic']].reshape(-1, comp['K'])
    H_P = state[:, :, comp['plastic']].reshape(-1, comp['P'])
    y_true = out.reshape(-1, 4)
    V_N = comp['V_N']
    V_P_all = comp['V_P']
    y_base = H_N @ V_N.T + H_P @ V_P_all.T + c_out
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    errors = []
    for i in range(comp['P']):
        H_P_mod = H_P.copy()
        H_P_mod[:, i] = 0.0
        y_mod = H_N @ V_N.T + H_P_mod @ V_P_all.T + c_out
        mse = np.mean(np.sum((y_mod - y_base)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        errors.append((i, rel_err))
    errors.sort(key=lambda x: x[1])
    return errors

rank_A = rank_plastic(comp_A, A_state, A_out, arrays['A_c'])
rank_B = rank_plastic(comp_B, B_state, B_out, arrays['B_c'])

for drop_A in [0, 1, 2]:
    for drop_B in [0, 1, 2]:
        keep_A_idx = [i for i, _ in rank_A[drop_A:]]
        keep_B_idx = [i for i, _ in rank_B[drop_B:]]
        # Rebuild components with dropped plastic
        # This requires rebuilding comp_A and comp_B with dropped units. We'll write a function.
        # To save time, let's only test the best so far and maybe one more.
        pass

print("\nBest so far:")
print(f"K={best[0]}, feedback={best[1]}: E_A={best[3]:.6f}, F_A={best[4]:.6f}, E_B={best[5]:.6f}, F_B={best[6]:.6f}")

# If best E < 0.05, build and submit; else try other configs.
if best_max < 0.05:
    print("Found configuration passing gates!")
else:
    print("Need better configuration. Trying K=14 with drop 1 each...")
    # Build components with dropped plastic
    # We'll implement a quick rebuild.
