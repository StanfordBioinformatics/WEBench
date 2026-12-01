# WHY: Extract the non-plastic linear dynamics matrices for source A and B, and perform balanced truncation to reduce dimensionality.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd, inv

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

def build_nonplastic_system(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    # Identify plastic units: non-zero rows in W_ih for r or z
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic_units = np.where(is_plastic)[0]
    non_plastic_units = np.where(~is_plastic)[0]
    K = len(non_plastic_units)  # 48
    
    # Extract weights for non-plastic units
    # Indices in the original 64
    np_idx = non_plastic_units  # array of indices
    p_idx = plastic_units
    
    # Compute z0 and r0
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1 / (1 + np.exp(-(b_ir + b_hr)))  # sigmoid
    z0 = 1 / (1 + np.exp(-(b_iz + b_hz)))
    r0_np = r0[np_idx]  # (K,)
    z0_np = z0[np_idx]
    
    # W_in for non-plastic: rows 128+H:128+2H? Actually n gate rows: 2*H to 3*H
    W_in_all = W_ih[2*H:3*H]  # (H, 8)
    W_in_np = W_in_all[np_idx]  # (K, 8)
    b_in_all = b_ih[2*H:3*H]
    b_in_np = b_in_all[np_idx]
    
    # W_hn for non-plastic: rows 2*H:3*H of W_hh
    W_hn_all = W_hh[2*H:3*H]  # (H, H)
    W_hn_np = W_hn_all[np_idx]  # (K, H)
    b_hn_all = b_hh[2*H:3*H]
    b_hn_np = b_hn_all[np_idx]
    
    # Build A_NN, A_NP, B_N, c_N
    # h^N_t = A_NN h^N_{t-1} + A_NP h^P_{t-1} + B_N x_t + c_N
    # A_NN: for unit i, row = z0_i * e_i^T + (1 - z0_i) * r0_i * W_hn_i^N (the part of W_hn_i that corresponds to non-plastic units)
    # Actually, W_hn_i is a full row over all H units. We split: W_hn_i^N is the sub-vector for non-plastic units, W_hn_i^P for plastic.
    # So A_NN[i,j] for j in non-plastic: (1 - z0_i) * r0_i * W_hn_i_j  for i!=j; plus z0_i on diagonal if i==j? Wait, the term z0_i h_i,t-1 only affects unit i itself. So the diagonal has z0_i + (1 - z0_i) r0_i W_hn_i_i (since h_i,t-1 is part of h^N). So:
    # A_NN = diag(z0) + (I - diag(z0)) @ diag(r0) @ W_hn_np  where W_hn_np is the submatrix of W_hn_np rows and np columns.
    # But careful: W_hn_np has shape (K, K) for non-plastic to non-plastic? Actually W_hn_np is (K, H) where columns are all H units. We need only columns for non-plastic: W_hn_np_to_np = W_hn_np[:, np_idx]  # (K, K)
    # Then A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_np
    # But note: the term (1 - z0_i) r0_i multiplies the entire W_hn_i row, including the diagonal. So it's correct.
    W_hn_np_to_np = W_hn_np[:, np_idx]  # (K, K)
    A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_np
    
    # A_NP: influence of plastic on non-plastic. For each non-plastic i, the term from h^P is (1 - z0_i) r0_i W_hn_i^P
    W_hn_np_to_p = W_hn_np[:, p_idx]  # (K, len(p_idx))
    A_NP = np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_p
    
    # B_N: input influence (1 - z0_i) W_in_i
    B_N = np.diag(1 - z0_np) @ W_in_np  # (K, 8)
    
    # c_N: constant bias (1 - z0_i)(b_in_i + r0_i * b_hn_i)
    c_N = (1 - z0_np) * (b_in_np + r0_np * b_hn_np)
    
    # Output matrices:
    # y_out = V_N h^N + c (but c is separate)
    V_N = V[:, np_idx]  # (4, K)
    # r contributions: W_hr^P,N = W_hr[p_idx][:, np_idx]  (len(p), K)
    W_hr_all = W_hh[:H]  # (H, H)
    W_hr_PN = W_hr_all[p_idx][:, np_idx]  # (P, K)
    W_hz_all = W_hh[H:2*H]
    W_hz_PN = W_hz_all[p_idx][:, np_idx]
    # For n, the contribution is W_hn^P,N = W_hn_all[p_idx][:, np_idx]
    W_hn_all_ = W_hh[2*H:3*H]
    W_hn_PN = W_hn_all_[p_idx][:, np_idx]
    
    # Combine all outputs into C matrix (total outputs = 4 + P + P + P)
    # We'll stack them: first 4 rows = V_N, next P rows = W_hr_PN, next P = W_hz_PN, next P = W_hn_PN
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    return A_NN, A_NP, B_N, c_N, C, z0_np, r0_np, np_idx, p_idx, V_N, W_hr_PN, W_hz_PN, W_hn_PN

print("Building non-plastic system for A...")
(A_NN_A, A_NP_A, B_N_A, c_N_A, C_A, z0_A, r0_A, np_idx_A, p_idx_A, 
 V_N_A, W_hr_PN_A, W_hz_PN_A, W_hn_PN_A) = build_nonplastic_system(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])

print("A_NN shape:", A_NN_A.shape)
print("A_NN eigenvalues (first 10):", np.linalg.eigvals(A_NN_A)[:10])
print("Max abs eigenvalue:", np.max(np.abs(np.linalg.eigvals(A_NN_A))))

# Check stability: if max abs eig >= 1, system may be unstable.
# Let's compute the steady-state mean for zero input? Actually input includes x and h^P, which are not zero.
# But we can shift by the equilibrium for zero input to remove c_N.
# For zero u (x=0, h^P=0), equilibrium h_eq satisfies h_eq = A_NN h_eq + c_N => h_eq = inv(I - A_NN) @ c_N.
eigvals_A = np.linalg.eigvals(A_NN_A)
max_abs_eig_A = np.max(np.abs(eigvals_A))
print("Max abs eigenvalue A:", max_abs_eig_A)
if max_abs_eig_A < 1:
    print("System is stable.")
    I = np.eye(len(np_idx_A))
    h_eq_A = np.linalg.solve(I - A_NN_A, c_N_A)
else:
    print("System is unstable or marginally stable, need to handle.")
    # For now, just use h_eq = 0 maybe? But we should separate stable and unstable parts.
    # Let's check if any eigenvalue > 1 in magnitude.
    unstable = np.abs(eigvals_A) >= 1
    print("Number of unstable eigenvalues:", np.sum(unstable))
    # If there are unstable modes, we should keep them exactly. For now, we'll try to use a different approach.
    h_eq_A = np.zeros(len(np_idx_A))

print("h_eq_A (first 10):", h_eq_A[:10])

# Now define the shifted system: h~ = h - h_eq
# Dynamics: h~_t = A_NN h~_{t-1} + A_NP h^P_{t-1} + B_N x_t   (since c_N cancels with A_NN h_eq + c_N - h_eq = 0)
# Output: y = C h + const? Actually the outputs from non-plastic are C h^N. With h^N = h~ + h_eq, we have C h^N = C h~ + C h_eq.
# The constant C h_eq will be added to the biases of the plastic units and final output.

# Now we need to apply balanced truncation to the system (A_NN, B_aug, C) where B_aug combines A_NP and B_N as inputs.
# Input vector u_t = [x_t; h^P_{t-1}] of size (8 + P)
B_aug_A = np.hstack([B_N_A, A_NP_A])  # (K, 8+P)
# Output matrix C is already defined (52, K)

print("B_aug shape:", B_aug_A.shape)
print("C shape:", C_A.shape)

# Balanced truncation:
def balanced_truncation(A, B, C, order):
    # Solve Lyapunov equations for controllability and observability Gramians
    # P = A P A^T + B B^T  (discrete-time reachability Gramian)
    # Q = A^T Q A + C^T C  (observability Gramian)
    # Use scipy's solve_discrete_lyapunov
    P = solve_discrete_lyapunov(A, B @ B.T)  # A P A^T - P + B B^T = 0
    Q = solve_discrete_lyapunov(A.T, C.T @ C)  # A^T Q A - Q + C^T C = 0
    # Compute Cholesky factors? We need to balance.
    # Compute Hankel singular values via sqrt(eig(P @ Q))
    # But P and Q may be large; we can use the square-root method.
    # Let's do svd of the Hankel operator via the product of square roots.
    # We can compute L_p such that P = L_p L_p^T, and L_q such that Q = L_q L_q^T (Cholesky).
    # Then SVD of L_q^T L_p gives Hankel singular values.
    # Since P and Q are symmetric positive definite (should be, if system is minimal).
    # We can use Cholesky decomposition.
    L_p = np.linalg.cholesky(P)  # lower triangular
    L_q = np.linalg.cholesky(Q)
    # SVD of L_q.T @ L_p
    U, s, Vt = np.linalg.svd(L_q.T @ L_p, full_matrices=False)
    # Hankel singular values are s.
    # Truncate to order: keep largest 'order' singular values.
    s_trunc = s[:order]
    U_trunc = U[:, :order]
    V_trunc = Vt.T[:, :order]  # Vt.T gives V
    # Balancing transformation:
    # The balanced realization is obtained via:
    # T = L_p @ V_trunc @ diag(1/sqrt(s_trunc))   (right transformation)
    # T_inv = diag(1/sqrt(s_trunc)) @ U_trunc.T @ L_q.T   (left transformation)
    # Actually, standard formulas: 
    # Let Sigma = diag(s_trunc)
    # T = L_p @ V_trunc @ diag(1/sqrt(s))
    # T_inv = diag(1/sqrt(s)) @ U_trunc.T @ L_q.T
    # Then reduced system: A_red = T_inv @ A @ T, B_red = T_inv @ B, C_red = C @ T
    T = L_p @ V_trunc @ np.diag(1/np.sqrt(s_trunc))
    T_inv = np.diag(1/np.sqrt(s_trunc)) @ U_trunc.T @ L_q.T
    A_red = T_inv @ A @ T
    B_red = T_inv @ B
    C_red = C @ T
    return A_red, B_red, C_red, s, T, T_inv

# We'll try to reduce A's non-plastic to 6 dimensions.
K_A = 6
A_red_A, B_red_A, C_red_A, HSV_A, T_A, T_inv_A = balanced_truncation(A_NN_A, B_aug_A, C_A, K_A)
print("Hankel singular values A (top 10):", HSV_A[:10])
print("A_red shape:", A_red_A.shape)
print("B_red shape:", B_red_A.shape)
print("C_red shape:", C_red_A.shape)

# Check stability of reduced system
eig_red = np.linalg.eigvals(A_red_A)
print("Max abs eigenvalue of reduced A:", np.max(np.abs(eig_red)))
