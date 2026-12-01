# WHY: Load all available state data (20 sequences for A and B) and compute PCA basis for each source. Then build reduced GRUs with scaling for stability.
import numpy as np

# Load state data
pass1 = np.load('/work/pass_1.npz')
A_state_1 = pass1['A__state']  # (4,256,64)
B_state_1 = pass1['B__state']
pass12 = np.load('/work/pass_12.npz')
A_state_12 = pass12['A__state']  # (16,256,64)
pass13 = np.load('/work/pass_13.npz')
B_state_13 = pass13['B__state']  # (16,256,64)

A_state = np.concatenate([A_state_1, A_state_12], axis=0)  # (20,256,64)
B_state = np.concatenate([B_state_1, B_state_13], axis=0)
print("A state shape:", A_state.shape, "B state shape:", B_state.shape)

# Flatten
A_flat = A_state.reshape(-1, 64)
B_flat = B_state.reshape(-1, 64)

# Center
A_mean = A_flat.mean(axis=0, keepdims=True)
B_mean = B_flat.mean(axis=0, keepdims=True)
A_centered = A_flat - A_mean
B_centered = B_flat - B_mean

# SVD
Ua, sa, Vta = np.linalg.svd(A_centered, full_matrices=False)
Ub, sb, Vtb = np.linalg.svd(B_centered, full_matrices=False)

# Source weights
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, basis):
    H = W_hh.shape[1]; K = basis.shape[1]
    U = basis
    nW_ih = np.zeros((3*K, 8)); nW_hh = np.zeros((3*K, K))
    nb_ih = np.zeros(3*K); nb_hh = np.zeros(3*K)
    for g in range(3):
        start = g*H; end = (g+1)*H
        nW_ih[g*K:(g+1)*K, :] = U.T @ W_ih[start:end, :]
        nW_hh[g*K:(g+1)*K, :] = U.T @ W_hh[start:end, :] @ U
        nb_ih[g*K:(g+1)*K] = U.T @ b_ih[start:end]
        nb_hh[g*K:(g+1)*K] = U.T @ b_hh[start:end]
    nV = V @ U
    nc = c
    return nW_ih, nW_hh, nb_ih, nb_hh, nV, nc

def spectral_radius_zero(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]; h=np.zeros(H); x=np.zeros(8)
    def sig(x): return 1/(1+np.exp(-x))
    r = sig(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@h + b_hh[:H])
    z = sig(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@h + b_hh[H:2*H])
    u = W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@h + b_hh[2*H:])
    n = np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@h+b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    return max(abs(np.linalg.eigvals(A)))

# Try various splits and scaling factors
candidates = []
for rA, rB in [(22,22), (23,21), (24,20), (21,23), (20,24)]:
    basis_A = Vta[:rA, :].T  # (64, rA)
    basis_B = Vtb[:rB, :].T
    A_red = project_gru(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, basis_A)
    B_red = project_gru(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, basis_B)
    
    # Check spectral radius
    srA = spectral_radius_zero(A_red[0], A_red[1], A_red[2], A_red[3])
    srB = spectral_radius_zero(B_red[0], B_red[1], B_red[2], B_red[3])
    
    # Try different scales
    for scA in [1.0, 0.9, 0.8]:
        for scB in [1.0, 0.9, 0.8]:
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
                W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :] * scA
                # B part
                W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
                b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
                b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
                W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :] * scB
            
            V_new[:4, :rA] = A_red[4]
            V_new[4:, rA:] = B_red[4]
            c_new[:4] = A_red[5]
            c_new[4:] = B_red[5]
            
            fname = f'/work/cand_pca_{rA}_{rB}_scA{scA}_scB{scB}.npz'
            np.savez(fname, W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
            candidates.append((fname, rA, rB, scA, scB, srA, srB))
            print(f"Saved {fname}, orig srA={srA:.3f}, srB={srB:.3f}")

# Also save the 22_22_sc1_1 as answer.npz for quick test
print("Saving answer.npz with 22_22 sc1_1")
np.savez('/work/answer.npz', W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
print("Done.")
