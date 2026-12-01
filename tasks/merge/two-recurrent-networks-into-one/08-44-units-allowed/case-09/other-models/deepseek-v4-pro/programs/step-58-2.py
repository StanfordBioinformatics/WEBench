# WHY: Build multiple candidates with different kept unit selections and compensation strategies, then test via EXECUTE.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state_flat = data['A__state'].reshape(-1, 64)
B_state_flat = data['B__state'].reshape(-1, 64)
inputs_flat = np.load('/work/inputs_4.npy').reshape(-1, 8)

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

# Ranking methods
# 1: output contribution from pass 1
A_std = A_state_flat.std(axis=0)
B_std = B_state_flat.std(axis=0)
rank_out_A = np.argsort(np.linalg.norm(A_V, axis=0) * A_std)[::-1]
rank_out_B = np.argsort(np.linalg.norm(B_V, axis=0) * B_std)[::-1]

# 2: linear covariance ranking (from earlier)
def sigmoid(x): return 1/(1+np.exp(-x))
def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=10000, tol=1e-14):
    H = W_hh.shape[1]; h = np.zeros(H); x = np.zeros(8)
    for i in range(max_iter):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.linalg.norm(h_new - h) < tol: break
        h = h_new
    return h

def linearize(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]; hstar = find_fixed_point(W_ih, W_hh, b_ih, b_hh)
    x = np.zeros(8)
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

from scipy.linalg import solve_discrete_lyapunov
Sigma_x = np.diag([0.33854167]*3 + [0.14973958]*3 + [0.04677083, 0.03507812])
Sigma_x[6,7]=0.01169271; Sigma_x[7,6]=0.01169271

A_A, B_A = linearize(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
P_A = solve_discrete_lyapunov(A_A, B_A @ Sigma_x @ B_A.T)
var_A = np.diag(P_A)
rank_cov_A = np.argsort(np.linalg.norm(A_V, axis=0)**2 * var_A)[::-1]

A_B, B_B = linearize(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
P_B = solve_discrete_lyapunov(A_B, B_B @ Sigma_x @ B_B.T)
var_B = np.diag(P_B)
rank_cov_B = np.argsort(np.linalg.norm(B_V, axis=0)**2 * var_B)[::-1]

# 3: LOO importance from pass 1 data (computed earlier, just reorder)
# Actually we computed imp_A and imp_B earlier; let's recompute quickly with a fast method? No, LOO is slow. We'll use the stored values from earlier block (but they are not in this process). We'll skip LOO for now.

rankings_A = [('out', rank_out_A), ('cov', rank_cov_A)]
rankings_B = [('out', rank_out_B), ('cov', rank_cov_B)]

# Build candidates for each combination and test
candidates = []
for name_A, rank_A in rankings_A:
    for name_B, rank_B in rankings_B:
        # Try different splits: total 44, allocate proportionally to cumulative contribution?
        # Let's just use 22 each for now, and also try 24+20.
        for split in [(22,22), (24,20), (20,24)]:
            rA, rB = split
            A_kept = rank_A[:rA]
            B_kept = rank_B[:rB]
            A_rem = np.setdiff1d(np.arange(64), A_kept)
            B_rem = np.setdiff1d(np.arange(64), B_kept)
            
            # Fit affine from kept states only (no input)
            X_A = A_state_flat[:, A_kept]
            Y_A = A_state_flat[:, A_rem]
            X_aug = np.hstack([X_A, np.ones((X_A.shape[0],1))])
            coeff, _, _, _ = lstsq(X_aug, Y_A)
            P_A = coeff[:-1, :].T
            q_A = coeff[-1, :]
            
            X_B = B_state_flat[:, B_kept]
            Y_B = B_state_flat[:, B_rem]
            X_aug = np.hstack([X_B, np.ones((X_B.shape[0],1))])
            coeff, _, _, _ = lstsq(X_aug, Y_B)
            P_B = coeff[:-1, :].T
            q_B = coeff[-1, :]
            
            # Build reduced GRU
            def build_reduced(W_ih, W_hh, b_ih, b_hh, V, c, kept, removed, P, q):
                H = W_hh.shape[1]; K = len(kept)
                new_W_ih = np.zeros((3*K,8)); new_W_hh = np.zeros((3*K,K)); new_b_ih = np.zeros(3*K); new_b_hh = np.zeros(3*K)
                for g in range(3):
                    start = g*H; end = (g+1)*H
                    W_ih_g = W_ih[start:end]; W_hh_g = W_hh[start:end]; b_ih_g = b_ih[start:end]; b_hh_g = b_hh[start:end]
                    new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :]
                    new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
                    W_hh_KK = W_hh_g[kept][:, kept]; W_hh_KR = W_hh_g[kept][:, removed]
                    new_W_hh[g*K:(g+1)*K, :] = W_hh_KK + W_hh_KR @ P
                    new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
                V_new = V[:, kept] + V[:, removed] @ P
                c_new = c + V[:, removed] @ q
                return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new
            
            A_red = build_reduced(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_rem, P_A, q_A)
            B_red = build_reduced(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept, B_rem, P_B, q_B)
            
            # Merge
            H_new = rA + rB
            W_ih_new = np.zeros((3*H_new, 8))
            W_hh_new = np.zeros((3*H_new, H_new))
            b_ih_new = np.zeros(3*H_new)
            b_hh_new = np.zeros(3*H_new)
            V_new = np.zeros((8, H_new))
            c_new = np.zeros(8)
            
            for g in range(3):
                # A
                W_ih_new[g*H_new:g*H_new+rA, :] = A_red[0][g*rA:(g+1)*rA, :]
                b_ih_new[g*H_new:g*H_new+rA] = A_red[2][g*rA:(g+1)*rA]
                b_hh_new[g*H_new:g*H_new+rA] = A_red[3][g*rA:(g+1)*rA]
                W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :]
                # B
                W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
                b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
                b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
                W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :]
            
            V_new[:4, :rA] = A_red[4]
            V_new[4:, rA:] = B_red[4]
            c_new[:4] = A_red[5]
            c_new[4:] = B_red[5]
            
            fname = f'/work/cand_{name_A}{rA}_{name_B}{rB}.npz'
            np.savez(fname, W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
            candidates.append((fname, name_A, rA, name_B, rB))

print("Candidates saved:")
for c in candidates:
    print(c)
