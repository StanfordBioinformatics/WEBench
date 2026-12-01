# WHY: Build candidate 4: select units by linear covariance ranking, compensate removed units by their fixed-point mean values.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Source weights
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
        diff = np.linalg.norm(h_new - h)
        if diff < tol:
            break
        h = h_new
    return h

print("Computing fixed points...")
hstar_A = find_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
hstar_B = find_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
print("A fixed point norm:", np.linalg.norm(hstar_A))
print("B fixed point norm:", np.linalg.norm(hstar_B))

# Linearize to compute output variance contribution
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

A_A, B_A = linearize_at_fixed(A_W_ih, A_W_hh, A_b_ih, A_b_hh, hstar_A)
A_B, B_B = linearize_at_fixed(B_W_ih, B_W_hh, B_b_ih, B_b_hh, hstar_B)

# Input covariance
Sigma_x = np.diag([0.33854167]*3 + [0.14973958]*3 + [0.04677083, 0.03507812])
Sigma_x[6,7]=0.01169271; Sigma_x[7,6]=0.01169271

P_A = solve_discrete_lyapunov(A_A, B_A @ Sigma_x @ B_A.T)
var_A = np.diag(P_A)
out_contrib_A = np.linalg.norm(A_V, axis=0)**2 * var_A
rank_A = np.argsort(out_contrib_A)[::-1]

P_B = solve_discrete_lyapunov(A_B, B_B @ Sigma_x @ B_B.T)
var_B = np.diag(P_B)
out_contrib_B = np.linalg.norm(B_V, axis=0)**2 * var_B
rank_B = np.argsort(out_contrib_B)[::-1]

print("Top 10 A:", rank_A[:10])
print("Top 10 B:", rank_B[:10])

# Build reduced GRU with mean compensation
def build_reduced_mean_comp(W_ih, W_hh, b_ih, b_hh, V, c, hstar, kept_idx):
    H = W_hh.shape[1]; K = len(kept_idx)
    removed_idx = np.setdiff1d(np.arange(H), kept_idx)
    kept = kept_idx; removed = removed_idx
    
    new_W_ih = np.zeros((3*K, 8))
    new_W_hh = np.zeros((3*K, K))
    new_b_ih = np.zeros(3*K)
    new_b_hh = np.zeros(3*K)
    
    for g in range(3):
        start = g * H; end = (g + 1) * H
        W_ih_g = W_ih[start:end, :]
        W_hh_g = W_hh[start:end, :]
        b_ih_g = b_ih[start:end]
        b_hh_g = b_hh[start:end]
        
        # Input weights unchanged
        new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :]
        new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
        
        # Recurrent: keep kept-to-kept, add compensation for removed-to-kept via mean
        W_KK = W_hh_g[kept][:, kept]
        W_KR = W_hh_g[kept][:, removed]
        # The term from removed units is W_KR @ h_removed. Approx with W_KR @ hstar[removed].
        # This term is added inside the gate pre-activation. However, the pre-activation is:
        #   W_hh_g[kept, :] @ h = W_KK @ h_K + W_KR @ h_R
        # We replace h_R by hstar_R. So the new pre-activation becomes W_KK @ h_K + W_KR @ hstar_R.
        # We can absorb the constant W_KR @ hstar_R into b_hh.
        # But careful: For the n gate, the pre-activation also includes r * (W_hn h + b_hn). The W_hn h term is part of the candidate pre-activation; we are compensating it in the same way.
        # So for all gates, we set:
        new_W_hh[g*K:(g+1)*K, :] = W_KK
        new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_KR @ hstar[removed]
    
    # Output: V_new = V[:, kept]; c_new = c + V[:, removed] @ hstar[removed]
    V_new = V[:, kept]
    c_new = c + V[:, removed] @ hstar[removed]
    
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# Try different splits
for rA, rB in [(22,22), (24,20), (20,24), (23,21), (21,23)]:
    A_kept = rank_A[:rA]
    B_kept = rank_B[:rB]
    A_red = build_reduced_mean_comp(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, hstar_A, A_kept)
    B_red = build_reduced_mean_comp(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, hstar_B, B_kept)
    
    H_new = rA + rB
    W_ih_new = np.zeros((3*H_new, 8))
    W_hh_new = np.zeros((3*H_new, H_new))
    b_ih_new = np.zeros(3*H_new)
    b_hh_new = np.zeros(3*H_new)
    V_new = np.zeros((8, H_new))
    c_new = np.zeros(8)
    
    for g in range(3):
        W_ih_new[g*H_new:g*H_new+rA, :] = A_red[0][g*rA:(g+1)*rA, :]
        b_ih_new[g*H_new:g*H_new+rA] = A_red[2][g*rA:(g+1)*rA]
        b_hh_new[g*H_new:g*H_new+rA] = A_red[3][g*rA:(g+1)*rA]
        W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :]
        
        W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
        b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
        b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
        W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :]
    
    V_new[:4, :rA] = A_red[4]
    V_new[4:, rA:] = B_red[4]
    c_new[:4] = A_red[5]
    c_new[4:] = B_red[5]
    
    np.savez(f'/work/cand_mean_{rA}_{rB}.npz',
             W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new,
             V=V_new, c=c_new)
    print(f"Saved candidate mean {rA}_{rB}")

# Also save the 22+22 as answer.npz for testing
np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("answer.npz updated with mean compensation (last split).")
