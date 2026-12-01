# WHY: Simulate the full GRU dynamics (plastic + compressed) open-loop for compressed states to evaluate closed-loop error.
import numpy as np

# Load data
data1 = np.load('/work/pass_1.npz')
A_state = data1['A__state']  # (8,256,64)
B_state = data1['B__state']
A_out = data1['A__outputs']
B_out = data1['B__outputs']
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
    
    H_N_flat = state_data[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    H_centered = H_N_flat - mean_N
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
        'V_pca': Vt.T,
    }

comp_A = build_source_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)
comp_B = build_source_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'], B_state)

def simulate_candidate(comp, K_comp, X, use_B_red_P=True):
    # Build compressed dynamics
    V_basis = comp['V_pca'][:, :K_comp]
    mean_N = comp['mean_N']
    
    A_red = V_basis.T @ comp['A_NN'] @ V_basis
    B_red_x = V_basis.T @ comp['B_N']
    if use_B_red_P:
        B_red_P = V_basis.T @ comp['A_NP']
    else:
        B_red_P = np.zeros((K_comp, comp['P']))
    c_red = V_basis.T @ (comp['A_NN'] @ mean_N + comp['c_N'] - mean_N)
    
    # Output matrices
    V_red = comp['V_N'] @ V_basis  # (4, K_comp)
    V_const = comp['V_N'] @ mean_N  # (4,)
    
    # Plastic gate connections from compressed
    W_hr_red = comp['W_hr_PN'] @ V_basis  # (P, K_comp)
    W_hz_red = comp['W_hz_PN'] @ V_basis
    W_hn_red = comp['W_hn_PN'] @ V_basis
    b_hr_const = comp['W_hr_PN'] @ mean_N
    b_hz_const = comp['W_hz_PN'] @ mean_N
    b_hn_const = comp['W_hn_PN'] @ mean_N
    
    P = comp['P']
    n_seq, T_len = X.shape[:2]
    N = n_seq * T_len
    
    # Simulate compressed states (open-loop)
    Z = np.zeros((N, K_comp))
    z = np.zeros(K_comp)
    for t in range(N):
        s = t // T_len
        step = t % T_len
        x_t = X[s, step]
        # For B_red_P, we need the plastic states. But in open-loop compressed, we use true plastic states.
        # Actually, we want to simulate the closed-loop where plastic states are generated.
        # To do that, we need to simulate plastic states alongside.
        # We'll do that later. For now, just compute open-loop Z using true plastic states.
        # But we don't have true plastic states for the kept units? We have comp['plastic'] indices.
        # We can extract true plastic states from the state data.
        pass
    
    # We need to run the full simulation including plastic dynamics.
    # Let's do that properly.
    return None

# Instead, let's simulate the full GRU given the compressed dynamics matrices.
# We'll write a function that takes the compressed dynamics and plastic weights, and simulates step by step.

def simulate_full_GRU(comp, K_comp, X, c_out, V_P, use_B_red_P=True):
    V_basis = comp['V_pca'][:, :K_comp]
    mean_N = comp['mean_N']
    
    A_red = V_basis.T @ comp['A_NN'] @ V_basis
    B_red_x = V_basis.T @ comp['B_N']
    if use_B_red_P:
        B_red_P = V_basis.T @ comp['A_NP']
    else:
        B_red_P = np.zeros((K_comp, comp['P']))
    c_red = V_basis.T @ (comp['A_NN'] @ mean_N + comp['c_N'] - mean_N)
    
    V_red = comp['V_N'] @ V_basis
    V_const = comp['V_N'] @ mean_N
    
    W_hr_red = comp['W_hr_PN'] @ V_basis
    W_hz_red = comp['W_hz_PN'] @ V_basis
    W_hn_red = comp['W_hn_PN'] @ V_basis
    b_hr_const = comp['W_hr_PN'] @ mean_N
    b_hz_const = comp['W_hz_PN'] @ mean_N
    b_hn_const = comp['W_hn_PN'] @ mean_N
    
    P = comp['P']
    n_seq, T_len = X.shape[:2]
    N = n_seq * T_len
    
    # Precompute true plastic states for reference? We'll simulate plastic states from scratch.
    # Plastic weights
    W_ir = comp['W_ir_P']
    W_iz = comp['W_iz_P']
    W_in = comp['W_in_P']
    W_hr = comp['W_hr_PP']
    W_hz = comp['W_hz_PP']
    W_hn = comp['W_hn_PP']
    b_ir = comp['b_ir_P']
    b_iz = comp['b_iz_P']
    b_in = comp['b_in_P']
    b_hr = comp['b_hr_P']
    b_hz = comp['b_hz_P']
    b_hn = comp['b_hn_P']
    
    # Initialize states
    h_P = np.zeros((N, P))
    h_C = np.zeros((N, K_comp))
    y = np.zeros((N, 4))
    
    h_P_prev = np.zeros(P)
    h_C_prev = np.zeros(K_comp)
    
    for t in range(N):
        s = t // T_len
        step = t % T_len
        x_t = X[s, step]
        
        # Compressed update
        pre_C = (A_red @ h_C_prev + B_red_x @ x_t + B_red_P @ h_P_prev + c_red)
        h_C_t = np.tanh(pre_C)  # assuming r=1, z=0
        h_C[t] = h_C_t
        
        # Plastic update
        # r gate
        r_pre = W_ir @ x_t + b_ir + W_hr @ h_P_prev + W_hr_red @ h_C_prev + b_hr + b_hr_const
        r_t = sigmoid(r_pre)
        # z gate
        z_pre = W_iz @ x_t + b_iz + W_hz @ h_P_prev + W_hz_red @ h_C_prev + b_hz + b_hz_const
        z_t = sigmoid(z_pre)
        # n gate
        n_pre = W_in @ x_t + b_in + r_t * (W_hn @ h_P_prev + W_hn_red @ h_C_prev + b_hn + b_hn_const)
        n_t = np.tanh(n_pre)
        # new state
        h_P_t = (1 - z_t) * n_t + z_t * h_P_prev
        h_P[t] = h_P_t
        
        # Output
        y[t] = V_red @ h_C_t + V_P @ h_P_t + c_out + V_const
        
        # Update previous states
        h_P_prev = h_P_t
        h_C_prev = h_C_t
    
    return y, h_C, h_P

# Load true outputs for evaluation
A_out_true = A_out.reshape(-1, 4)
B_out_true = B_out.reshape(-1, 4)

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

# Test configurations
print("Testing configurations with closed-loop simulation...")
results = []
for K_A in range(4, 11):
    for K_B in range(4, 11):
        if K_A + K_B + 32 > 44:  # 16+16=32 plastic
            continue
        if K_A + K_B + 32 != 44:
            continue
        for use_feedback in [False, True]:
            try:
                y_A_sim, _, _ = simulate_full_GRU(comp_A, K_A, X, arrays['A_c'], comp_A['V_P'], use_B_red_P=use_feedback)
                y_B_sim, _, _ = simulate_full_GRU(comp_B, K_B, X, arrays['B_c'], comp_B['V_P'], use_B_red_P=use_feedback)
                E_A, F_A = compute_EF(y_A_sim, A_out_true)
                E_B, F_B = compute_EF(y_B_sim, B_out_true)
                max_E = max(E_A, E_B)
                max_F = max(F_A, F_B)
                results.append((max_E, max_F, E_A, F_A, E_B, F_B, K_A, K_B, use_feedback))
                if max_E < 0.1:
                    print(f"K_A={K_A}, K_B={K_B}, feedback={use_feedback}: E_A={E_A:.4f} F_A={F_A:.4f} E_B={E_B:.4f} F_B={F_B:.4f}")
            except Exception as e:
                pass

if results:
    results.sort(key=lambda x: x[0])
    print("\nTop 10 configurations:")
    for r in results[:10]:
        print(f"  maxE={r[0]:.4f} maxF={r[1]:.4f} | E_A={r[2]:.4f} F_A={r[3]:.4f} E_B={r[4]:.4f} F_B={r[5]:.4f} | K_A={r[6]} K_B={r[7]} feedback={r[8]}")
