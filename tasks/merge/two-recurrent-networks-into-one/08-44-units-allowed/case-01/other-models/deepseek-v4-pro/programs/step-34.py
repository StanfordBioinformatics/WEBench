# WHY: Fix balanced truncation and compute open-loop error for A and B reduced systems.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Load arrays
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

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
A_out = data['A__outputs']
B_state = data['B__state']
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def build_linear_system(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    K = len(non_plastic)
    P = len(plastic)
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_np = r0[non_plastic]
    z0_np = z0[non_plastic]
    
    W_in = W_ih[2*H:3*H]
    W_hn = W_hh[2*H:3*H]
    b_in = b_ih[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    
    W_hn_nn = W_hn[non_plastic][:, non_plastic]
    W_hn_np = W_hn[non_plastic][:, plastic]
    W_in_n = W_in[non_plastic]
    b_in_n = b_in[non_plastic]
    b_hn_n = b_hn[non_plastic]
    
    A_NN = np.diag(z0_np) + np.diag((1-z0_np)*r0_np) @ W_hn_nn
    A_NP = np.diag((1-z0_np)*r0_np) @ W_hn_np
    B_N = np.diag(1-z0_np) @ W_in_n
    c_N = (1-z0_np) * (b_in_n + r0_np * b_hn_n)
    
    # Outputs to plastic gates
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    V_N = V[:, non_plastic]
    
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])
    B_aug = np.hstack([B_N, A_NP])
    
    return A_NN, B_aug, C, c_N, non_plastic, plastic, V_N, W_hr_PN, W_hz_PN, W_hn_PN, z0_np, r0_np

def solve_lyap(A, Q):
    # Solve A P A^T - P + Q = 0
    n = A.shape[0]
    I = np.eye(n*n)
    M = np.kron(A, A)
    vec_Q = Q.ravel()
    try:
        vec_P = np.linalg.solve(I - M, vec_Q)
    except np.linalg.LinAlgError:
        # Use least squares if singular
        vec_P, _, _, _ = np.linalg.lstsq(I - M, vec_Q, rcond=None)
    P = vec_P.reshape(n, n)
    return (P + P.T)/2

def balanced_truncation(A, B, C, order):
    n = A.shape[0]
    # Controllability Gramian
    P = solve_lyap(A, B @ B.T)
    # Observability Gramian
    Q = solve_lyap(A.T, C.T @ C)
    
    # Ensure PSD
    eig_P, U_P = np.linalg.eigh(P)
    eig_P[eig_P < 0] = 0
    L_p = U_P @ np.diag(np.sqrt(eig_P))
    
    eig_Q, U_Q = np.linalg.eigh(Q)
    eig_Q[eig_Q < 0] = 0
    L_q = U_Q @ np.diag(np.sqrt(eig_Q))
    
    U, s, Vt = np.linalg.svd(L_q.T @ L_p, full_matrices=False)
    s = s[:order]
    U = U[:, :order]
    V = Vt.T[:, :order]
    
    T = L_p @ V @ np.diag(1/np.sqrt(s))
    T_inv = np.diag(1/np.sqrt(s)) @ U.T @ L_q.T
    
    A_red = T_inv @ A @ T
    B_red = T_inv @ B
    C_red = C @ T
    c_red = T_inv @ c  # will pass c
    
    return A_red, B_red, C_red, s, T, T_inv

# Build A system
res_A = build_linear_system(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
A_NN_A, B_aug_A, C_A, c_N_A, np_idx_A, p_idx_A, V_N_A, W_hr_PN_A, W_hz_PN_A, W_hn_PN_A, z0_A, r0_A = res_A

# True states
true_h_P_A = A_state[:, :, p_idx_A]  # (8,256,16)
true_h_N_A = A_state[:, :, np_idx_A]  # (8,256,48)
# Input u = [x; h^P]
u_seq_A = np.concatenate([X, true_h_P_A], axis=2)  # (8,256,8+16=24)

# Compute open-loop error for various orders
print("A open-loop errors:")
y_true_A = A_out.reshape(-1, 4)
y_mean_A = np.mean(y_true_A, axis=0)
denom_A = np.mean(np.sum((y_true_A - y_mean_A)**2, axis=1))

V_P_A = arrays['A_V'][:, p_idx_A]
c_A = arrays['A_c']

for order in range(1, 17):
    try:
        A_red, B_red, C_red, hsv, T, T_inv = balanced_truncation(A_NN_A, B_aug_A, C_A, order)
        c_red = T_inv @ c_N_A
        # Simulate reduced linear system
        n_seq, T_len, _ = u_seq_A.shape
        z = np.zeros((n_seq, T_len, order))
        for s in range(n_seq):
            h = np.zeros(order)
            for t in range(T_len):
                u = u_seq_A[s, t]
                h = A_red @ h + B_red @ u + c_red
                z[s, t] = h
        # Output from reduced non-plastic
        y_np_red = z.reshape(-1, order) @ C_red[:4, :].T  # (N, 4)  C_red first 4 rows are V
        # Total output
        plastic_contrib = true_h_P_A.reshape(-1, 16) @ V_P_A.T
        y_approx = y_np_red + plastic_contrib + c_A
        mse = np.mean(np.sum((y_approx - y_true_A)**2, axis=1))
        E = np.sqrt(mse / denom_A)
        # Also last quarter
        last = slice(192*8, 256*8)  # flattened index
        mse_last = np.mean(np.sum((y_approx[last] - y_true_A[last])**2, axis=1))
        denom_last = np.mean(np.sum((y_true_A[last] - np.mean(y_true_A[last], axis=0))**2, axis=1))
        F = np.sqrt(mse_last / denom_last)
        print(f"  order {order}: E={E:.6f}, F={F:.6f}, HSV sum tail={np.sum(hsv[order:]):.4f}")
    except Exception as e:
        print(f"  order {order}: failed - {e}")

# Do same for B
print("\nB open-loop errors:")
res_B = build_linear_system(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'])
A_NN_B, B_aug_B, C_B, c_N_B, np_idx_B, p_idx_B, V_N_B, W_hr_PN_B, W_hz_PN_B, W_hn_PN_B, z0_B, r0_B = res_B

true_h_P_B = B_state[:, :, p_idx_B]
true_h_N_B = B_state[:, :, np_idx_B]
u_seq_B = np.concatenate([X, true_h_P_B], axis=2)

y_true_B = B_out.reshape(-1, 4)
y_mean_B = np.mean(y_true_B, axis=0)
denom_B = np.mean(np.sum((y_true_B - y_mean_B)**2, axis=1))

V_P_B = arrays['B_V'][:, p_idx_B]
c_B = arrays['B_c']

for order in range(1, 17):
    try:
        A_red, B_red, C_red, hsv, T, T_inv = balanced_truncation(A_NN_B, B_aug_B, C_B, order)
        c_red = T_inv @ c_N_B
        n_seq, T_len, _ = u_seq_B.shape
        z = np.zeros((n_seq, T_len, order))
        for s in range(n_seq):
            h = np.zeros(order)
            for t in range(T_len):
                u = u_seq_B[s, t]
                h = A_red @ h + B_red @ u + c_red
                z[s, t] = h
        y_np_red = z.reshape(-1, order) @ C_red[:4, :].T
        plastic_contrib = true_h_P_B.reshape(-1, 16) @ V_P_B.T
        y_approx = y_np_red + plastic_contrib + c_B
        mse = np.mean(np.sum((y_approx - y_true_B)**2, axis=1))
        E = np.sqrt(mse / denom_B)
        last = slice(192*8, 256*8)
        mse_last = np.mean(np.sum((y_approx[last] - y_true_B[last])**2, axis=1))
        denom_last = np.mean(np.sum((y_true_B[last] - np.mean(y_true_B[last], axis=0))**2, axis=1))
        F = np.sqrt(mse_last / denom_last)
        print(f"  order {order}: E={E:.6f}, F={F:.6f}, HSV sum tail={np.sum(hsv[order:]):.4f}")
    except Exception as e:
        print(f"  order {order}: failed - {e}")
