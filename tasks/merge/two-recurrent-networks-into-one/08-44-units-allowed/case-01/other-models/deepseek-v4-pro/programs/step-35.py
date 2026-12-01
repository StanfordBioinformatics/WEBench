# WHY: Fix the balanced truncation and compute open-loop error for A and B non-plastic reduction.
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
A_state = data['A__state']  # (8,256,64)
A_out = data['A__outputs']
B_state = data['B__state']
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')  # (8,256,8)

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic = np.where(is_plastic)[0]
    non_plastic = np.where(~is_plastic)[0]
    return plastic, non_plastic

def build_linear_system(W_ih, W_hh, b_ih, b_hh, V):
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
    
    # Outputs: V_N (4), W_hr_PN (P), W_hz_PN (P), W_hn_PN (P)
    V_N = V[:, non_plastic]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    B_aug = np.hstack([B_N, A_NP])  # (K, 8+P)
    
    return A_NN, B_aug, C, c_N, non_plastic, plastic, V_N, r0_np, z0_np

def solve_lyap(A, Q):
    # Solve A P A^T - P + Q = 0 => P = A P A^T + Q
    # Use vec trick: (I - kron(A,A)) vec(P) = vec(Q)
    n = A.shape[0]
    I = np.eye(n*n)
    M = np.kron(A, A)
    vec_Q = Q.ravel()
    try:
        vec_P = np.linalg.solve(I - M, vec_Q)
    except np.linalg.LinAlgError:
        vec_P, _, _, _ = np.linalg.lstsq(I - M, vec_Q, rcond=None)
    P = vec_P.reshape(n, n)
    return (P + P.T) / 2

def balanced_truncation(A, B, C, c, order):
    n = A.shape[0]
    P = solve_lyap(A, B @ B.T)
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
    
    T = L_p @ V @ np.diag(1 / np.sqrt(s))
    T_inv = np.diag(1 / np.sqrt(s)) @ U.T @ L_q.T
    
    A_red = T_inv @ A @ T
    B_red = T_inv @ B
    C_red = C @ T
    c_red = T_inv @ c
    
    return A_red, B_red, C_red, c_red, s, T, T_inv

def simulate_linear_openloop(A, B, C, c, x_seq, hp_seq):
    # Simulate linear system: h_{t+1} = A h_t + B u_t + c
    # where u_t = [x_t; hp_t]
    n_seq, T, _ = x_seq.shape
    nx = A.shape[0]
    ny = C.shape[0]
    y = np.zeros((n_seq, T, ny))
    for s in range(n_seq):
        h = np.zeros(nx)
        for t in range(T):
            u = np.concatenate([x_seq[s, t], hp_seq[s, t]])
            h = A @ h + B @ u + c
            y[s, t] = C @ h
    return y

def eval_error(source_name, W_ih, W_hh, b_ih, b_hh, V, c_out, state_true, out_true, X, orders):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    true_h_P = state_true[:, :, plastic]  # (n_seq, T, P)
    true_h_N = state_true[:, :, non_plastic]
    
    A_NN, B_aug, C_aug, c_N, non_plastic, plastic, V_N, r0_np, z0_np = build_linear_system(W_ih, W_hh, b_ih, b_hh, V)
    
    # True total output
    y_true = out_true.reshape(-1, 4)
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
    
    # Plastic contribution
    V_P = V[:, plastic]  # (4, P)
    plastic_contrib = true_h_P.reshape(-1, len(plastic)) @ V_P.T  # (N, 4)
    
    print(f"\n=== {source_name} ===")
    print(f"K={len(non_plastic)}, P={len(plastic)}")
    print("Order | E      | F      | HSV tail sum")
    for order in orders:
        if order > len(non_plastic):
            break
        try:
            A_red, B_red, C_red, c_red, hsv, T, T_inv = balanced_truncation(A_NN, B_aug, C_aug, c_N, order)
            # Simulate reduced
            y_np_red = simulate_linear_openloop(A_red, B_red, C_red, c_red, X, true_h_P)
            # The first 4 rows of C_red are V_N_red
            y_np_red_out = y_np_red[:, :, :4]  # (n_seq, T, 4)
            # Total approximated output
            y_approx = y_np_red_out.reshape(-1, 4) + plastic_contrib + c_out
            mse = np.mean(np.sum((y_approx - y_true)**2, axis=1))
            E = np.sqrt(mse / denom)
            # Last quarter
            last_mask = np.zeros(y_true.shape[0], dtype=bool)
            last_mask[-256*8 + 192*8:] = True  # steps 192-256 per sequence
            mse_last = np.mean(np.sum((y_approx[last_mask] - y_true[last_mask])**2, axis=1))
            y_mean_last = np.mean(y_true[last_mask], axis=0)
            denom_last = np.mean(np.sum((y_true[last_mask] - y_mean_last)**2, axis=1))
            F = np.sqrt(mse_last / denom_last)
            tail_sum = np.sum(hsv[order:])
            print(f"{order:5d} | {E:.6f} | {F:.6f} | {tail_sum:.4f}")
        except Exception as e:
            print(f"{order:5d} | failed: {e}")
            import traceback
            traceback.print_exc()

# Evaluate A
eval_error("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], 
           arrays['A_V'], arrays['A_c'], A_state, A_out, X, range(2, 17))

# Evaluate B
eval_error("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], 
           arrays['B_V'], arrays['B_c'], B_state, B_out, X, range(2, 17))
