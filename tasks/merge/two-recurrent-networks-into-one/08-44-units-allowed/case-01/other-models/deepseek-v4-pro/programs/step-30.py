# WHY: Compute the Hankel singular values for the non-plastic linear systems of A and B to determine reducibility.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, cholesky, eig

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

def build_nonplastic_system_full(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    plastic_units = np.where(is_plastic)[0]
    non_plastic_units = np.where(~is_plastic)[0]
    K = len(non_plastic_units)
    P = len(plastic_units)
    
    np_idx = non_plastic_units
    p_idx = plastic_units
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1 / (1 + np.exp(-(b_ir + b_hr)))
    z0 = 1 / (1 + np.exp(-(b_iz + b_hz)))
    r0_np = r0[np_idx]
    z0_np = z0[np_idx]
    
    W_in_all = W_ih[2*H:3*H]
    W_hn_all = W_hh[2*H:3*H]
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    W_hn_np_to_np = W_hn_all[np_idx][:, np_idx]
    W_hn_np_to_p = W_hn_all[np_idx][:, p_idx]
    W_in_np = W_in_all[np_idx]
    b_in_np = b_in_all[np_idx]
    b_hn_np = b_hn_all[np_idx]
    
    A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_np
    A_NP = np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_p
    B_N = np.diag(1 - z0_np) @ W_in_np
    c_N = (1 - z0_np) * (b_in_np + r0_np * b_hn_np)
    
    # Output matrix C: stack V_N, W_hr_PN, W_hz_PN, W_hn_PN
    V_N = V[:, np_idx]  # (4, K)
    W_hr_all = W_hh[:H]
    W_hr_PN = W_hr_all[p_idx][:, np_idx]  # (P, K)
    W_hz_all = W_hh[H:2*H]
    W_hz_PN = W_hz_all[p_idx][:, np_idx]
    W_hn_all_ = W_hh[2*H:3*H]
    W_hn_PN = W_hn_all_[p_idx][:, np_idx]
    
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    # Augmented input matrix B_aug = [B_N, A_NP]  (K, 8+P)
    B_aug = np.hstack([B_N, A_NP])
    
    return A_NN, B_aug, C, c_N, z0_np, r0_np, np_idx, p_idx, V_N

def compute_hankel_singular_values(A, B, C):
    # Solve for Gramians
    # P = A P A^T + B B^T
    # Q = A^T Q A + C^T C
    # Use lyapunov solver for discrete time: P - A P A^T = B B^T
    # scipy's solve_discrete_lyapunov solves A P A^T - P + Q = 0 => P = A P A^T + Q
    # So P = solve_discrete_lyapunov(A, B @ B.T) actually solves A P A^T - P + B B^T = 0 => P = A P A^T + B B^T, correct.
    # But careful: the standard discrete Lyapunov is A P A^H - P + Q = 0, so P = A P A^H + Q.
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    
    # Compute eigenvalues of P @ Q (or Q @ P). Hankel singular values are sqrt of those eigenvalues.
    # Since P and Q are symmetric, we can use the product.
    # However, P and Q may be numerically indefinite due to machine precision. Let's check eigenvalues.
    eig_P = np.linalg.eigvalsh(P)
    eig_Q = np.linalg.eigvalsh(Q)
    print("  min eig P:", eig_P.min(), "max eig P:", eig_P.max())
    print("  min eig Q:", eig_Q.min(), "max eig Q:", eig_Q.max())
    if eig_P.min() < -1e-10 or eig_Q.min() < -1e-10:
        print("  WARNING: Gramians not positive definite")
        # Use absolute values or truncate
        eig_P[eig_P < 0] = 0
        eig_Q[eig_Q < 0] = 0
    
    # Compute sqrt of eigenvalues of P @ Q via SVD of L_q^T L_p
    # Cholesky might fail if not positive definite. Use eigenvalue decomposition.
    # Let's do SVD of B * something? Actually we can compute Hankel singular values from the product.
    # Use scipy.linalg.eigvals on P @ Q (but it's not symmetric). Instead, we can compute eigenvalues of P^{1/2} Q P^{1/2} which are same as P @ Q.
    # We can do SVD of C * controllability gramian? Not needed.
    # Simple: compute sqrt of absolute eigenvalues of P @ Q.
    M = P @ Q
    eigvals = np.linalg.eigvals(M)
    # They should be real and non-negative
    hsv = np.sqrt(np.abs(eigvals))
    # Sort descending
    hsv = np.sort(hsv)[::-1]
    # Remove very small
    hsv = hsv[hsv > 1e-12]
    return hsv, P, Q

print("Computing Hankel singular values for A non-plastic system...")
A_NN_A, B_aug_A, C_A, c_N_A, z0_A, r0_A, np_idx_A, p_idx_A, V_N_A = build_nonplastic_system_full(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
print("A_NN shape:", A_NN_A.shape, "B_aug shape:", B_aug_A.shape, "C shape:", C_A.shape)
hsv_A, P_A, Q_A = compute_hankel_singular_values(A_NN_A, B_aug_A, C_A)
print("Hankel singular values (top 30):")
print(hsv_A[:30])
print("... sum of tail:", np.sum(hsv_A[6:]))
# Error bound for truncation to order r: 2 * sum_{i=r+1}^K sigma_i (H-infinity norm)
for r in range(0, min(21, len(hsv_A))):
    tail_sum = 2 * np.sum(hsv_A[r:]) if r < len(hsv_A) else 0
    print(f"  order {r}: HSVs sum tail = {np.sum(hsv_A[r:]):.6f}, error bound = {tail_sum:.6f}")

print("\nComputing Hankel singular values for B non-plastic system...")
A_NN_B, B_aug_B, C_B, c_N_B, z0_B, r0_B, np_idx_B, p_idx_B, V_N_B = build_nonplastic_system_full(
    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'])
print("A_NN shape:", A_NN_B.shape, "B_aug shape:", B_aug_B.shape, "C shape:", C_B.shape)
hsv_B, P_B, Q_B = compute_hankel_singular_values(A_NN_B, B_aug_B, C_B)
print("Hankel singular values (top 30):")
print(hsv_B[:30])
for r in range(0, min(21, len(hsv_B))):
    tail_sum = 2 * np.sum(hsv_B[r:]) if r < len(hsv_B) else 0
    print(f"  order {r}: HSVs sum tail = {np.sum(hsv_B[r:]):.6f}, error bound = {tail_sum:.6f}")
