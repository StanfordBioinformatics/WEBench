# WHY: Debug balanced truncation and simulate reduced coupled system for A.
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

# Load state data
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

def build_nonplastic_linear(W_ih, W_hh, b_ih, b_hh, V):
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
    
    # Output matrices to plastic units
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]  # (P, K)
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    V_N = V[:, non_plastic]  # (4, K)
    
    # Augmented output: all things that non-plastic state affects
    # For balanced truncation, we want to preserve the mapping to:
    # y1 = V_N @ h^N (4 outputs)
    # y2 = W_hr_PN @ h^N (P inputs to plastic r gate)
    # y3 = W_hz_PN @ h^N (P inputs to plastic z gate)
    # y4 = W_hn_PN @ h^N (P inputs to plastic n gate)
    # These are all linear combinations of h^N.
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    # Augmented input: u = [x; h^P]  (8 + P)
    B_aug = np.hstack([B_N, A_NP])  # (K, 8+P)
    
    return A_NN, B_aug, C, c_N, non_plastic, plastic, V_N, W_hr_PN, W_hz_PN, W_hn_PN

def balanced_truncation(A, B, C, order):
    # Solve Lyapunov equations
    try:
        P = solve_discrete_lyapunov(A, B @ B.T)
        Q = solve_discrete_lyapunov(A.T, C.T @ C)
    except Exception as e:
        print("Lyapunov failed:", e)
        # Fallback: use eigenvalue decomposition to solve? 
        # Or use the built-in balanced truncation from scipy? Not available.
        # We can compute via the controllability Gramian by iterating? Let's just use a different approach.
        # For small systems, we can compute P by solving the linear system: vec(P) = inv(I - kron(A,A)) vec(B B^T)
        from scipy.linalg import kron, inv
        n = A.shape[0]
        I = np.eye(n)
        M = np.kron(A, A)
        # Solve (I - M) vec(P) = vec(B B^T)
        vec_BBT = (B @ B.T).ravel()
        # Use solve for symmetric? M may be large (48^2=2304). It's fine.
        vec_P = np.linalg.solve(np.eye(n*n) - M, vec_BBT)
        P = vec_P.reshape(n, n)
        P = (P + P.T) / 2  # ensure symmetry
        
        # Similarly for Q: (I - kron(A^T, A^T)) vec(Q) = vec(C^T C)
        Mq = np.kron(A.T, A.T)
        vec_CTC = (C.T @ C).ravel()
        vec_Q = np.linalg.solve(np.eye(n*n) - Mq, vec_CTC)
        Q = vec_Q.reshape(n, n)
        Q = (Q + Q.T) / 2
    
    # Ensure positive semi-definite
    eig_P = np.linalg.eigvalsh(P)
    eig_Q = np.linalg.eigvalsh(Q)
    if eig_P.min() < -1e-10:
        print("P has negative eigenvalues, adjusting...")
        eig_P[eig_P < 0] = 0
        # Reconstruct P from eigenvectors? Not needed; we just need sqrt.
    if eig_Q.min() < -1e-10:
        print("Q has negative eigenvalues, adjusting...")
        eig_Q[eig_Q < 0] = 0
    
    # Compute sqrt via eigenvalue decomposition
    eig_P, U_P = np.linalg.eigh(P)
    eig_P[eig_P < 0] = 0
    L_p = U_P @ np.diag(np.sqrt(eig_P))
    
    eig_Q, U_Q = np.linalg.eigh(Q)
    eig_Q[eig_Q < 0] = 0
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
    c_red = T_inv @ c_N  # need c_N from outer scope? We'll pass it.
    
    return A_red, B_red, C_red, s, T, T_inv

# Build A system
(A_NN_A, B_aug_A, C_A, c_N_A, np_idx_A, p_idx_A, 
 V_N_A, W_hr_PN_A, W_hz_PN_A, W_hn_PN_A) = build_nonplastic_linear(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])

print("A: K=", len(np_idx_A), "P=", len(p_idx_A))
print("A_NN eigenvalues max:", np.max(np.abs(np.linalg.eigvals(A_NN_A))))

# Test balanced truncation for order 6
try:
    A_red, B_red, C_red, s, T, T_inv = balanced_truncation(A_NN_A, B_aug_A, C_A, 6)
    print("Order 6: success, HSV:", s)
except Exception as e:
    print("Failed:", e)
    import traceback
    traceback.print_exc()
