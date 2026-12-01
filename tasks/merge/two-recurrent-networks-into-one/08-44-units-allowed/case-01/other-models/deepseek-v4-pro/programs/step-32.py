# WHY: Implement balanced truncation and evaluate actual output error on the 8 sequences for A non-plastic system.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, cholesky, eig, sqrtm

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

# Load state data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
A_out = data['A__outputs']
X = np.load('/work/inputs8.npy')  # (8,256,8)

def build_system(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic = np.where(is_plastic)[0]
    non_plastic = np.where(~is_plastic)[0]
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
    
    W_hn_np_to_np = W_hn_all[non_plastic][:, non_plastic]
    W_hn_np_to_p = W_hn_all[non_plastic][:, plastic]
    W_in_np = W_in_all[non_plastic]
    b_in_np = b_in_all[non_plastic]
    b_hn_np = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_np
    A_NP = np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_p
    B_N = np.diag(1 - z0_np) @ W_in_np
    c_N = (1 - z0_np) * (b_in_np + r0_np * b_hn_np)
    
    V_N = V[:, non_plastic]
    W_hr_all = W_hh[:H]
    W_hz_all = W_hh[H:2*H]
    W_hn_all_ = W_hh[2*H:3*H]
    W_hr_PN = W_hr_all[plastic][:, non_plastic]
    W_hz_PN = W_hz_all[plastic][:, non_plastic]
    W_hn_PN = W_hn_all_[plastic][:, non_plastic]
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    B_aug = np.hstack([B_N, A_NP])  # (K, 8+P)
    
    return A_NN, B_aug, C, c_N, z0_np, r0_np, non_plastic, plastic, V_N

def balanced_truncation(A, B, C, order):
    # Solve discrete Lyapunov equations using doubling method? Use scipy.
    # For stability, we can use the function from scipy.linalg
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    
    # Ensure P and Q are symmetric and positive semi-definite
    P = (P + P.T) / 2
    Q = (Q + Q.T) / 2
    # Make positive semi-definite by setting negative eigenvalues to 0
    eig_P, U_P = np.linalg.eigh(P)
    eig_P[eig_P < 0] = 0
    P = U_P @ np.diag(eig_P) @ U_P.T
    eig_Q, U_Q = np.linalg.eigh(Q)
    eig_Q[eig_Q < 0] = 0
    Q = U_Q @ np.diag(eig_Q) @ U_Q.T
    
    # Compute Cholesky factors (lower triangular)
    # P = L_p @ L_p.T
    # Use eigendecomposition to compute sqrt
    L_p = U_P @ np.diag(np.sqrt(eig_P))  # not triangular but works for balancing
    L_q = U_Q @ np.diag(np.sqrt(eig_Q))
    
    # SVD of L_q.T @ L_p
    U, s, Vt = np.linalg.svd(L_q.T @ L_p, full_matrices=False)
    s = s[:order]
    U = U[:, :order]
    V = Vt.T[:, :order]
    
    # Transformation
    T = L_p @ V @ np.diag(1 / np.sqrt(s))
    T_inv = np.diag(1 / np.sqrt(s)) @ U.T @ L_q.T
    
    A_red = T_inv @ A @ T
    B_red = T_inv @ B
    C_red = C @ T
    
    return A_red, B_red, C_red, s, T, T_inv

def simulate_linear(A, B, C, c, x_seq, u_seq=None):
    # x_seq: (n_seq, T, nx) initial state? Actually we simulate with zero initial.
    # B has shape (nx, nu). u_seq: (n_seq, T, nu)
    # c is bias (nx,)
    n_seq, T, nu = u_seq.shape
    nx = A.shape[0]
    ny = C.shape[0]
    y = np.zeros((n_seq, T, ny))
    for s in range(n_seq):
        h = np.zeros(nx)
        for t in range(T):
            u = u_seq[s, t]
            h = A @ h + B @ u + c
            y[s, t] = C @ h
    return y

# Build A system
A_NN_A, B_aug_A, C_A, c_N_A, z0_A, r0_A, np_idx_A, p_idx_A, V_N_A = build_system(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
print("A: K=", len(np_idx_A), "P=", len(p_idx_A))

# Create input sequences for the linear system: u_t = [x_t; h^P_t]
# We need the true plastic states h^P from the actual GRU.
A_state_flat = A_state.reshape(-1, 64)
true_h_P = A_state[:, :, p_idx_A]  # (8,256, P)
# Combine with X
u_seq_A = np.concatenate([X, true_h_P], axis=2)  # (8,256, 8+P)

# Simulate the full-order linear system
y_full = simulate_linear(A_NN_A, B_aug_A, C_A, c_N_A, X, u_seq_A)

# Compare with actual output from non-plastic? The actual output is V_N @ h^N + V_P @ h^P + c.
# We can compute the actual non-plastic contribution to the output and compare.
# But let's just compute the output of the full linear system and see if it matches the true output when we account for plastic contribution.
# The true output y_true = V_N @ h^N_true + V_P @ h^P + c.
# Our linear system's output is C_A[:4] @ h^N_linear = V_N @ h^N_linear. This is part of the true output.
# We can compare V_N @ h^N_linear with V_N @ h^N_true. Let's do that.
true_h_N = A_state[:, :, np_idx_A]
y_lin_N = y_full[:, :, :4]  # first 4 outputs are V_N @ h^N
y_true_N = true_h_N.reshape(-1, len(np_idx_A)) @ V_N_A.T  # (N, 4)
# Actually y_true_N should be the non-plastic contribution to output.
# Let's compute the error between linear approximation and true non-plastic output.
y_lin_N_flat = y_lin_N.reshape(-1, 4)
y_true_N_flat = true_h_N.reshape(-1, len(np_idx_A)) @ V_N_A.T

mse = np.mean(np.sum((y_lin_N_flat - y_true_N_flat)**2, axis=1))
var = np.var(y_true_N_flat)
print("Linear system non-plastic output RMSE/var:", np.sqrt(mse/var))

# Now perform balanced truncation for various orders and compute output error
print("\nA balanced truncation error vs order:")
y_mean_all = np.mean(A_out.reshape(-1, 4), axis=0)
denom_all = np.mean(np.sum((A_out.reshape(-1, 4) - y_mean_all)**2, axis=1))

for order in range(2, 16):
    try:
        A_red, B_red, C_red, hsv, T, T_inv = balanced_truncation(A_NN_A, B_aug_A, C_A, order)
        # Simulate reduced system
        y_red = simulate_linear(A_red, B_red, C_red, np.zeros(order), X, u_seq_A)  # note: bias c_N_A is transformed? Actually, we need to transform the bias.
        # The original system: h_{t+1} = A h_t + B u_t + c
        # With h = T z, we get z_{t+1} = T_inv A T z_t + T_inv B u_t + T_inv c
        # So the reduced system needs bias T_inv @ c.
        # In the above call, I passed c=zeros, which is wrong. Let's fix.
        # Actually, the c_N_A is the bias for the non-plastic state. We need to include it in the simulation.
        # We can absorb it by defining an augmented state with constant 1, but easier: simulate with bias.
        # Re-simulate with correct bias.
        c_red = T_inv @ c_N_A
        y_red = simulate_linear(A_red, B_red, c_red, X, u_seq_A)
        # The output C_red includes V_N and other rows. We only need the first 4 rows (V contribution).
        y_red_out = y_red[:, :, :4]  # V_N @ h_red
        # But this is only the non-plastic contribution. We must add the plastic contribution to get total output.
        # True total output = V_N @ h^N_true + V_P @ h^P + c.
        # Our approximation: V_N @ h^N_approx + V_P @ h^P + c.
        V_P = arrays['A_V'][:, p_idx_A]  # (4, P)
        plastic_contrib = true_h_P.reshape(-1, len(p_idx_A)) @ V_P.T  # (N, 4)
        y_total_approx = y_red_out.reshape(-1, 4) + plastic_contrib + arrays['A_c']
        y_total_true = A_out.reshape(-1, 4)
        
        mse_total = np.mean(np.sum((y_total_approx - y_total_true)**2, axis=1))
        E = np.sqrt(mse_total / denom_all)
        print(f"  order {order}: E={E:.6f}, hsv sum tail = {np.sum(hsv[order:]):.4f}")
    except Exception as e:
        print(f"  order {order}: failed - {e}")
