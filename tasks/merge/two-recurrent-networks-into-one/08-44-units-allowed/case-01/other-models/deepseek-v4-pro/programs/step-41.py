# WHY: Build the merged GRU using joint PCA with K=12 shared compressed units, and simulate to test.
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

def build_linear_system_components(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    K = len(non_plastic)
    P = len(plastic)
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1 / (1 + np.exp(-(b_ir + b_hr)))
    z0 = 1 / (1 + np.exp(-(b_iz + b_hz)))
    r0_np = r0[non_plastic]
    z0_np = z0[non_plastic]
    
    W_in_all = W_ih[2*H:3*H]
    W_hn_all = W_hh[2*H:3*H]
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    W_hn_nn = W_hn_all[non_plastic][:, non_plastic]
    W_hn_np = W_hn_all[non_plastic][:, plastic]
    W_in_n = W_in_all[non_plastic]
    b_in_n = b_in_all[non_plastic]
    b_hn_n = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_nn
    A_NP = np.diag((1 - z0_np) * r0_np) @ W_hn_np
    B_N = np.diag(1 - z0_np) @ W_in_n
    c_N = (1 - z0_np) * (b_in_n + r0_np * b_hn_n)
    
    V_N = V[:, non_plastic]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    
    return A_NN, A_NP, B_N, c_N, V_N, W_hr_PN, W_hz_PN, W_hn_PN, non_plastic, plastic

# Get components for A and B
res_A = build_linear_system_components(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
res_B = build_linear_system_components(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'])

A_NN_A, A_NP_A, B_N_A, c_N_A, V_N_A, W_hr_PN_A, W_hz_PN_A, W_hn_PN_A, non_plastic_A, plastic_A = res_A
A_NN_B, A_NP_B, B_N_B, c_N_B, V_N_B, W_hr_PN_B, W_hz_PN_B, W_hn_PN_B, non_plastic_B, plastic_B = res_B

P_A = len(plastic_A)
P_B = len(plastic_B)
K_A = len(non_plastic_A)
K_B = len(non_plastic_B)
print(f"A: P={P_A}, K={K_A}")
print(f"B: P={P_B}, K={K_B}")

# Build joint system
A_comb = np.block([[A_NN_A, np.zeros((K_A, K_B))],
                   [np.zeros((K_B, K_A)), A_NN_B]])  # (96,96)
# Input matrices: u = [x (8); h_P_A (16); h_P_B (16)]
B_comb = np.zeros((K_A + K_B, 8 + P_A + P_B))
B_comb[:K_A, :8] = B_N_A
B_comb[:K_A, 8:8+P_A] = A_NP_A
B_comb[K_A:, :8] = B_N_B
B_comb[K_A:, 8+P_A:] = A_NP_B  # 8+P_A = 24, to 24+16=40
c_comb = np.concatenate([c_N_A, c_N_B])

# Joint non-plastic states
H_N_A_flat = A_state[:, :, non_plastic_A].reshape(-1, K_A)
H_N_B_flat = B_state[:, :, non_plastic_B].reshape(-1, K_B)
H_comb_flat = np.hstack([H_N_A_flat, H_N_B_flat])  # (N, 96)
mean_comb = np.mean(H_comb_flat, axis=0)
H_centered = H_comb_flat - mean_comb

# SVD for PCA basis
U_svd, S_svd, Vt_svd = np.linalg.svd(H_centered, full_matrices=False)
V_pca = Vt_svd.T  # (96, 96)

# Choose K
K = 12
V_K = V_pca[:, :K]  # (96, K)

# Compute reduced dynamics
A_red = V_K.T @ A_comb @ V_K  # (K, K)
B_red = V_K.T @ B_comb  # (K, 40)
c_red = V_K.T @ (A_comb @ mean_comb + c_comb - mean_comb)

# Output matrices
V_A = V_K[:K_A, :]  # (48, K)
V_B = V_K[K_A:, :]  # (48, K)

V_out_A_red = V_N_A @ V_A  # (4, K)
V_out_B_red = V_N_B @ V_B  # (4, K)
W_hr_PN_A_red = W_hr_PN_A @ V_A  # (16, K)
W_hz_PN_A_red = W_hz_PN_A @ V_A
W_hn_PN_A_red = W_hn_PN_A @ V_A
W_hr_PN_B_red = W_hr_PN_B @ V_B
W_hz_PN_B_red = W_hz_PN_B @ V_B
W_hn_PN_B_red = W_hn_PN_B @ V_B

# Constant corrections for outputs
# Original output: V_N h_N + V_P h_P + c_out
# Approximation: V_N (mean_N + V_A Z) + V_P h_P + c_out = (V_N mean_N + c_out) + V_out_A_red Z + V_P h_P
c_A_corr = V_N_A @ mean_comb[:K_A]  # (4,)
c_B_corr = V_N_B @ mean_comb[K_A:]  # (4,)
# For plastic gates, the constant from non-plastic is: W_hr_PN @ mean_N_A, etc.
b_hr_const_A = W_hr_PN_A @ mean_comb[:K_A]  # (16,)
b_hz_const_A = W_hz_PN_A @ mean_comb[:K_A]
b_hn_const_A = W_hn_PN_A @ mean_comb[:K_A]
b_hr_const_B = W_hr_PN_B @ mean_comb[K_A:]  # (16,)
b_hz_const_B = W_hz_PN_B @ mean_comb[K_A:]
b_hn_const_B = W_hn_PN_B @ mean_comb[K_A:]

# Simulate the reduced joint linear system
def simulate_reduced_joint(X_seq, h_P_A_seq, h_P_B_seq, A_red, B_red, c_red, 
                           V_out_A_red, V_out_B_red, V_P_A, V_P_B, c_A, c_B, c_A_corr, c_B_corr):
    n_seq, T, _ = X_seq.shape
    Z = np.zeros((n_seq, T, K))
    y_A = np.zeros((n_seq, T, 4))
    y_B = np.zeros((n_seq, T, 4))
    for s in range(n_seq):
        z = np.zeros(K)
        for t in range(T):
            u = np.concatenate([X_seq[s, t], h_P_A_seq[s, t], h_P_B_seq[s, t]])
            z = A_red @ z + B_red @ u + c_red
            Z[s, t] = z
            y_A[s, t] = V_out_A_red @ z + V_P_A @ h_P_A_seq[s, t] + c_A + c_A_corr
            y_B[s, t] = V_out_B_red @ z + V_P_B @ h_P_B_seq[s, t] + c_B + c_B_corr
    return y_A, y_B, Z

# Get true plastic states
h_P_A_true = A_state[:, :, plastic_A]  # (8,256,16)
h_P_B_true = B_state[:, :, plastic_B]

V_P_A = arrays['A_V'][:, plastic_A]
V_P_B = arrays['B_V'][:, plastic_B]
c_A = arrays['A_c']
c_B = arrays['B_c']

y_A_pred, y_B_pred, Z_pred = simulate_reduced_joint(
    X, h_P_A_true, h_P_B_true, A_red, B_red, c_red,
    V_out_A_red, V_out_B_red, V_P_A, V_P_B, c_A, c_B, c_A_corr, c_B_corr)

# Compute errors
y_A_true = A_out.reshape(-1, 4)
y_B_true = B_out.reshape(-1, 4)
y_A_pred_flat = y_A_pred.reshape(-1, 4)
y_B_pred_flat = y_B_pred.reshape(-1, 4)

def compute_E(y_pred, y_true):
    mse = np.mean(np.sum((y_pred - y_true)**2, axis=1))
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    return np.sqrt(mse / denom)

def compute_F(y_pred, y_true, n_seq, T):
    # last quarter
    last_mask = np.zeros(y_true.shape[0], dtype=bool)
    for s in range(n_seq):
        start = s*T + 192
        end = s*T + 256
        last_mask[start:end] = True
    mse = np.mean(np.sum((y_pred[last_mask] - y_true[last_mask])**2, axis=1))
    y_mean = np.mean(y_true[last_mask], axis=0)
    denom = np.mean(np.sum((y_true[last_mask] - y_mean)**2, axis=1))
    return np.sqrt(mse / denom)

E_A = compute_E(y_A_pred_flat, y_A_true)
F_A = compute_F(y_A_pred_flat, y_A_true, 8, 256)
E_B = compute_E(y_B_pred_flat, y_B_true)
F_B = compute_F(y_B_pred_flat, y_B_true, 8, 256)

print(f"Joint reduced linear system (K={K}):")
print(f"  E_A={E_A:.6f}, F_A={F_A:.6f}")
print(f"  E_B={E_B:.6f}, F_B={F_B:.6f}")

# Check range of Z
print(f"Z range: min={Z_pred.min():.6f}, max={Z_pred.max():.6f}, std={Z_pred.std():.6f}")

# Check the pre-activations of the compressed units in GRU implementation
# We need to ensure they stay within linear regime of tanh.
# The pre-activation for n_t is: W_in x_t + b_in + W_hn h_{t-1} + b_hn
# With our parameters, this is: B_red_x x_t + c_red + A_red z_{t-1} + B_red_PA h_PA + B_red_PB h_PB
# Let's compute the pre-activation for the first few steps to see magnitude.
pre_act = np.zeros_like(Z_pred)
for s in range(8):
    z = np.zeros(K)
    for t in range(256):
        u = np.concatenate([X[s,t], h_P_A_true[s,t], h_P_B_true[s,t]])
        pre = A_red @ z + B_red @ u + c_red
        pre_act[s,t] = pre
        z = pre  # since tanh(pre) ≈ pre
print(f"Pre-activation range: min={pre_act.min():.6f}, max={pre_act.max():.6f}, mean abs={np.mean(np.abs(pre_act)):.6f}")
