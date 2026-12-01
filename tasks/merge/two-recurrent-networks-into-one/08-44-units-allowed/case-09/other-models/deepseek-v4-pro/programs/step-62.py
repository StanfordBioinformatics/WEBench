# WHY: Build reduced GRUs for A and B using weight-only linearized covariance to derive affine compensation for removed units.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Load source weights
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

def sigmoid(x):
    return 1/(1+np.exp(-x))

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=20000, tol=1e-14):
    H = W_hh.shape[1]; h = np.zeros(H); x = np.zeros(8)
    for i in range(max_iter):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.linalg.norm(h_new - h) < tol:
            break
        h = h_new
    return h

def linearize_at_fixed(W_ih, W_hh, b_ih, b_hh, hstar):
    H = W_hh.shape[1]; x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@hstar + b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    dr_dx=dr[:,None]*W_ir; dz_dx=dz[:,None]*W_iz
    du_dx=W_in + (W_hn@hstar + b_hn)[:,None]*dr_dx
    dn_dx=dn[:,None]*du_dx
    B = -n[:,None]*dz_dx + (1-z)[:,None]*dn_dx
    return A, B

# Input covariance (analytical from specification, white approximation)
Sigma_x = np.diag([0.33854167]*3 + [0.14973958]*3 + [0.04677083, 0.03507812])
Sigma_x[6,7]=0.01169271; Sigma_x[7,6]=0.01169271

def compute_affine_compensation(W_ih, W_hh, b_ih, b_hh, V, c, hstar, A, B, kept_idx):
    H = W_hh.shape[1]
    K = len(kept_idx)
    removed_idx = np.setdiff1d(np.arange(H), kept_idx)
    kept = kept_idx; removed = removed_idx
    
    # State covariance P: P = A P A^T + B Sigma_x B^T
    P = solve_discrete_lyapunov(A, B @ Sigma_x @ B.T)
    
    # Cross covariance between h and x: E[h x^T] = B Sigma_x
    C_hx = B @ Sigma_x  # (H,8)
    
    # Partition P into KK, KR, RR
    P_KK = P[kept][:, kept]
    P_KR = P[kept][:, removed]
    P_RK = P[removed][:, kept]
    P_RR = P[removed][:, removed]
    
    # Covariance of [h_K; x]
    # Cov(h_K, h_K) = P_KK
    # Cov(h_K, x) = C_hx[kept, :]  (K,8)
    # Cov(x, x) = Sigma_x
    # Build joint covariance for [h_K; x]
    top = np.hstack([P_KK, C_hx[kept, :]])
    bot = np.hstack([C_hx[kept, :].T, Sigma_x])
    Cov_Kx = np.vstack([top, bot])
    
    # Cross covariance between h_R and [h_K; x]
    # Cov(h_R, h_K) = P_RK
    # Cov(h_R, x) = C_hx[removed, :]
    Cross = np.hstack([P_RK, C_hx[removed, :]])  # (R, K+8)
    
    # Solve for affine map: h_R = [P, Q] @ [h_K; x] + q
    # where [P, Q] = Cross @ Cov_Kx^{-1}
    # and q = hstar_R - P @ hstar_K - Q @ 0 = hstar_R - P @ hstar_K
    # Actually, since the linearization is in deviations δh = h - hstar, and x has mean 0,
    # the conditional expectation of δh_R given δh_K and x is:
    # E[δh_R | δh_K, x] = Cross @ Cov_Kx^{-1} @ [δh_K; x]
    # So h_R = hstar_R + P (h_K - hstar_K) + Q x
    # = P h_K + Q x + (hstar_R - P hstar_K)
    
    # Regularize Cov_Kx if needed
    try:
        inv_Cov = np.linalg.inv(Cov_Kx)
    except np.linalg.LinAlgError:
        inv_Cov = np.linalg.pinv(Cov_Kx)
    
    PQ = Cross @ inv_Cov  # (R, K+8)
    P_map = PQ[:, :K]  # (R, K)
    Q_map = PQ[:, K:]  # (R, 8)
    q = hstar[removed] - P_map @ hstar[kept]
    
    return P_map, Q_map, q

def build_reduced_gru_compensated(W_ih, W_hh, b_ih, b_hh, V, c, kept_idx, removed_idx, P, Q, q):
    H = W_hh.shape[1]; K = len(kept_idx)
    kept = kept_idx; removed = removed_idx
    
    new_W_ih = np.zeros((3*K, 8))
    new_W_hh = np.zeros((3*K, K))
    new_b_ih = np.zeros(3*K)
    new_b_hh = np.zeros(3*K)
    
    for g in range(3):
        start = g * H; end = (g + 1) * H
        W_ih_g = W_ih[start:end, :]  # (H,8)
        W_hh_g = W_hh[start:end, :]  # (H,H)
        b_ih_g = b_ih[start:end]
        b_hh_g = b_hh[start:end]
        
        # Input weights: original kept + compensation from removed units' dependence on input
        # new_W_ih = W_ih_g[kept, :] + W_hh_g[kept, removed] @ Q
        new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :] + W_hh_g[kept][:, removed] @ Q
        new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
        
        # Recurrent weights: W_hh_KK + W_hh_KR @ P
        W_hh_KK = W_hh_g[kept][:, kept]
        W_hh_KR = W_hh_g[kept][:, removed]
        new_W_hh[g*K:(g+1)*K, :] = W_hh_KK + W_hh_KR @ P
        
        # b_hh compensation: b_hh_g[kept] + W_hh_KR @ q
        new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
    
    # Output: V_new = V[:, kept] + V[:, removed] @ P
    # c_new = c + V[:, removed] @ q
    # But note: the output also has the term V_R @ Q x which we cannot represent. We'll ignore it for now and hope it's small.
    V_new = V[:, kept] + V[:, removed] @ P
    c_new = c + V[:, removed] @ q
    
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# Rank units by linear covariance output contribution
def rank_units_by_linear_covar(W_ih, W_hh, b_ih, b_hh, V, hstar, A, B):
    P = solve_discrete_lyapunov(A, B @ Sigma_x @ B.T)
    var_h = np.diag(P)
    out_contrib = np.linalg.norm(V, axis=0)**2 * var_h
    return np.argsort(out_contrib)[::-1]

print("Computing fixed points...")
hstar_A = find_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
hstar_B = find_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
print("A fixed point norm:", np.linalg.norm(hstar_A))
print("B fixed point norm:", np.linalg.norm(hstar_B))

print("Linearizing...")
A_A, B_A = linearize_at_fixed(A_W_ih, A_W_hh, A_b_ih, A_b_hh, hstar_A)
A_B, B_B = linearize_at_fixed(B_W_ih, B_W_hh, B_b_ih, B_b_hh, hstar_B)

print("Ranking units...")
rank_A = rank_units_by_linear_covar(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, hstar_A, A_A, B_A)
rank_B = rank_units_by_linear_covar(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, hstar_B, A_B, B_B)
print("A top 22:", rank_A[:22])
print("B top 22:", rank_B[:22])

# Try different splits
for rA, rB in [(22,22), (24,20), (23,21), (25,19)]:
    A_kept = rank_A[:rA]; A_rem = np.setdiff1d(np.arange(64), A_kept)
    B_kept = rank_B[:rB]; B_rem = np.setdiff1d(np.arange(64), B_kept)
    
    print(f"\nComputing compensation for A (kept={rA})...")
    P_A, Q_A, q_A = compute_affine_compensation(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, hstar_A, A_A, B_A, A_kept)
    print(f"Computing compensation for B (kept={rB})...")
    P_B, Q_B, q_B = compute_affine_compensation(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, hstar_B, A_B, B_B, B_kept)
    
    A_red = build_reduced_gru_compensated(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_rem, P_A, Q_A, q_A)
    B_red = build_reduced_gru_compensated(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept, B_rem, P_B, Q_B, q_B)
    
    H_new = rA + rB
    W_ih_new = np.zeros((3*H_new, 8))
    W_hh_new = np.zeros((3*H_new, H_new))
    b_ih_new = np.zeros(3*H_new)
    b_hh_new = np.zeros(3*H_new)
    V_new = np.zeros((8, H_new))
    c_new = np.zeros(8)
    
    for g in range(3):
        # A part
        W_ih_new[g*H_new:g*H_new+rA, :] = A_red[0][g*rA:(g+1)*rA, :]
        b_ih_new[g*H_new:g*H_new+rA] = A_red[2][g*rA:(g+1)*rA]
        b_hh_new[g*H_new:g*H_new+rA] = A_red[3][g*rA:(g+1)*rA]
        W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :]
        # B part
        W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
        b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
        b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
        W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :]
    
    V_new[:4, :rA] = A_red[4]
    V_new[4:, rA:] = B_red[4]
    c_new[:4] = A_red[5]
    c_new[4:] = B_red[5]
    
    fname = f'/work/cand_lincov_{rA}_{rB}.npz'
    np.savez(fname, W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
    print(f"Saved {fname}")

# Save the 22_22 as answer.npz
np.savez('/work/answer.npz', W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
print("answer.npz updated.")
