# WHY: Implement weight-only POD for source GRUs: compute SVD of the concatenated recurrent and output matrices, project each GRU onto top K singular vectors, merge, and test.
import numpy as np

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

def weight_pod_basis(W_hh, V, K):
    H = W_hh.shape[1]
    # Concatenate the rows of recurrent matrices and output matrix
    # W_hh has 3H rows; V has k rows.
    # We want to preserve the linear functionals: h -> W_hh @ h (for each gate) and h -> V @ h.
    # So we stack W_hh and V vertically.
    M = np.vstack([W_hh, V])  # (3H + k, H)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    # The right singular vectors (rows of Vt) are the directions in state space.
    basis = Vt[:K, :].T  # (H, K)
    return basis

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, basis):
    H = W_hh.shape[1]; K = basis.shape[1]
    U = basis
    new_W_ih = np.zeros((3*K, 8))
    new_W_hh = np.zeros((3*K, K))
    new_b_ih = np.zeros(3*K)
    new_b_hh = np.zeros(3*K)
    for g in range(3):
        start = g * H; end = (g + 1) * H
        new_W_ih[g*K:(g+1)*K, :] = U.T @ W_ih[start:end, :]
        new_W_hh[g*K:(g+1)*K, :] = U.T @ W_hh[start:end, :] @ U
        new_b_ih[g*K:(g+1)*K] = U.T @ b_ih[start:end]
        new_b_hh[g*K:(g+1)*K] = U.T @ b_hh[start:end]
    V_new = V @ U
    c_new = c
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# For A and B, try different K
for rA, rB in [(22,22), (23,21), (24,20), (25,19)]:
    basis_A = weight_pod_basis(A_W_hh, A_V, rA)
    basis_B = weight_pod_basis(B_W_hh, B_V, rB)
    A_red = project_gru(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, basis_A)
    B_red = project_gru(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, basis_B)
    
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
    
    np.savez(f'/work/cand_wpod_{rA}_{rB}.npz',
             W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new,
             V=V_new, c=c_new)
    print(f"Saved wpod {rA}_{rB}")
    # Check spectral radius of reduced A at zero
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
    srA = spectral_radius_zero(A_red[0], A_red[1], A_red[2], A_red[3])
    srB = spectral_radius_zero(B_red[0], B_red[1], B_red[2], B_red[3])
    print(f"  Spectral radius A: {srA:.4f}, B: {srB:.4f}")
