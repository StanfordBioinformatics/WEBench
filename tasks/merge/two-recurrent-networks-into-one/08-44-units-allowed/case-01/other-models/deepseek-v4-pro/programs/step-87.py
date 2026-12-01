# WHY: Compute the plastic state trajectories from the closed-loop simulation and compare to true plastic states.
import numpy as np

# Load data
data1 = np.load('/work/pass_1.npz')
A_state = data1['A__state']
B_state = data1['B__state']
A_out = data1['A__outputs']
B_out = data1['B__outputs']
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

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -50, 50)))

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def build_components(W_ih, W_hh, b_ih, b_hh, V, state):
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

comp_A = build_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'], A_state)

def simulate_GRU_plastic(comp, K_comp, X, use_feedback=False):
    V_basis = comp['V_pca'][:, :K_comp]
    mean_N = comp['mean_N']
    
    A_red = V_basis.T @ comp['A_NN'] @ V_basis
    B_red_x = V_basis.T @ comp['B_N']
    if use_feedback:
        B_red_P = V_basis.T @ comp['A_NP']
    else:
        B_red_P = np.zeros((K_comp, comp['P']))
    c_red = V_basis.T @ (comp['A_NN'] @ mean_N + comp['c_N'] - mean_N)
    
    W_hr_red = comp['W_hr_PN'] @ V_basis
    W_hz_red = comp['W_hz_PN'] @ V_basis
    W_hn_red = comp['W_hn_PN'] @ V_basis
    b_hr_const = comp['W_hr_PN'] @ mean_N
    b_hz_const = comp['W_hz_PN'] @ mean_N
    b_hn_const = comp['W_hn_PN'] @ mean_N
    
    P = comp['P']
    n_seq, T_len = X.shape[:2]
    N = n_seq * T_len
    
    h_P = np.zeros((N, P))
    h_C = np.zeros((N, K_comp))
    
    h_P_prev = np.zeros(P)
    h_C_prev = np.zeros(K_comp)
    
    for t in range(N):
        s = t // T_len
        step = t % T_len
        x_t = X[s, step]
        
        # Compressed
        pre_C = A_red @ h_C_prev + B_red_x @ x_t + B_red_P @ h_P_prev + c_red
        h_C_t = np.tanh(pre_C)
        h_C[t] = h_C_t
        
        # Plastic
        r_pre = comp['W_ir_P'] @ x_t + comp['b_ir_P'] + comp['W_hr_PP'] @ h_P_prev + W_hr_red @ h_C_prev + comp['b_hr_P'] + b_hr_const
        r_t = sigmoid(r_pre)
        z_pre = comp['W_iz_P'] @ x_t + comp['b_iz_P'] + comp['W_hz_PP'] @ h_P_prev + W_hz_red @ h_C_prev + comp['b_hz_P'] + b_hz_const
        z_t = sigmoid(z_pre)
        n_pre = comp['W_in_P'] @ x_t + comp['b_in_P'] + r_t * (comp['W_hn_PP'] @ h_P_prev + W_hn_red @ h_C_prev + comp['b_hn_P'] + b_hn_const)
        n_t = np.tanh(n_pre)
        h_P_t = (1 - z_t) * n_t + z_t * h_P_prev
        h_P[t] = h_P_t
        
        h_P_prev = h_P_t
        h_C_prev = h_C_t
    
    return h_C, h_P

# Simulate for A with K=6, no feedback
h_C_sim, h_P_sim = simulate_GRU_plastic(comp_A, 6, X, use_feedback=False)

# Get true plastic states
plastic_A = comp_A['plastic']
h_P_true = A_state[:, :, plastic_A].reshape(-1, comp_A['P'])  # (N, 16)

# Compute error
diff = h_P_sim - h_P_true
mse_per_unit = np.mean(diff**2, axis=0)
var_per_unit = np.var(h_P_true, axis=0)
print("Plastic unit errors (simulated - true):")
for i in range(comp_A['P']):
    print(f"  unit {plastic_A[i]}: MSE={mse_per_unit[i]:.6f}, variance={var_per_unit[i]:.6f}, RMSE/std={np.sqrt(mse_per_unit[i]/var_per_unit[i]):.4f}")

# Also compute the output error using simulated plastic states and true non-plastic states? 
# Actually, the output also depends on compressed states.
V_red = comp_A['V_N'] @ comp_A['V_pca'][:, :6]
V_const = comp_A['V_N'] @ comp_A['mean_N']
y_sim = h_C_sim @ V_red.T + h_P_sim @ comp_A['V_P'].T + arrays['A_c'] + V_const
y_true = A_out.reshape(-1, 4)

mse_out = np.mean(np.sum((y_sim - y_true)**2, axis=1))
y_mean = np.mean(y_true, axis=0)
denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
E_sim = np.sqrt(mse_out / denom)
print(f"\nOutput E using simulated plastic states: {E_sim:.6f}")

# Compare with using true plastic states
y_true_plastic = h_C_sim @ V_red.T + h_P_true @ comp_A['V_P'].T + arrays['A_c'] + V_const
mse_true_pl = np.mean(np.sum((y_true_plastic - y_true)**2, axis=1))
E_true_pl = np.sqrt(mse_true_pl / denom)
print(f"Output E using true plastic states: {E_true_pl:.6f}")
