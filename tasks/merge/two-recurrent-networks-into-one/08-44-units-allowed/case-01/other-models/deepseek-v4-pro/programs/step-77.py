# WHY: Compute closed-loop linearized dynamics matrix A_cl = A_red - B_red_P * J_PN * V to check stability.
import numpy as np

# Load data for average r, z, n
data2 = np.load('/work/pass_2.npz')
data3 = np.load('/work/pass_3.npz')
A_n = data2['A__new_gate'].reshape(-1, 64)
A_r = data3['A__reset_gate'].reshape(-1, 64)
A_z = data3['A__update_gate'].reshape(-1, 64)
B_n = data2['B__new_gate'].reshape(-1, 64)
B_r = data3['B__reset_gate'].reshape(-1, 64)
B_z = data3['B__update_gate'].reshape(-1, 64)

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

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def compute_closed_loop(source_name, W_ih, W_hh, b_ih, b_hh, V, state, n_data, r_data, z_data, K_comp):
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    P = len(plastic)
    K = len(non_plastic)
    
    # Average r, z, n for plastic units
    r_P = np.mean(r_data[:, plastic], axis=0)  # (P,)
    z_P = np.mean(z_data[:, plastic], axis=0)
    n_P = np.mean(n_data[:, plastic], axis=0)
    
    # Compute Jacobian J_PN = diag(1-z_P) @ diag(1-n_P^2) @ diag(r_P) @ W_hn_PN
    W_hn = W_hh[128:192]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    J_PN = np.diag(1 - z_P) @ np.diag(1 - n_P**2) @ np.diag(r_P) @ W_hn_PN  # (P, K)
    
    # Build non-plastic linear system
    b_ir = b_ih[:64]
    b_iz = b_ih[64:128]
    b_hr = b_hh[:64]
    b_hz = b_hh[64:128]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[128:192]
    W_hn_all = W_hh[128:192]
    b_in_all = b_ih[128:192]
    b_hn_all = b_hh[128:192]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    # PCA basis
    H_N_flat = state[:, :, non_plastic].reshape(-1, K)
    mean_N = np.mean(H_N_flat, axis=0)
    H_centered = H_N_flat - mean_N
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    V_basis = Vt[:K_comp].T  # (K, K_comp)
    
    # Reduced matrices
    A_red = V_basis.T @ A_NN @ V_basis  # (K_comp, K_comp)
    B_red_P = V_basis.T @ A_NP  # (K_comp, P)
    
    # Closed-loop A matrix
    A_cl = A_red - B_red_P @ J_PN @ V_basis  # (K_comp, K_comp)
    
    eig_A_cl = np.linalg.eigvals(A_cl)
    max_eig = np.max(np.abs(eig_A_cl))
    
    # Also compute open-loop A_red eigenvalues
    eig_A_red = np.linalg.eigvals(A_red)
    max_eig_red = np.max(np.abs(eig_A_red))
    
    # Compute loop gain spectral norm
    loop_gain = np.linalg.norm(B_red_P @ J_PN @ V_basis, 2)
    
    print(f"\n=== {source_name} (K={K_comp}) ===")
    print(f"  Max eigenvalue of A_red: {max_eig_red:.4f}")
    print(f"  Loop gain spectral norm: {loop_gain:.4f}")
    print(f"  Max eigenvalue of A_cl: {max_eig:.4f}")
    if max_eig >= 1:
        print(f"  WARNING: Closed-loop system is unstable!")
    else:
        # Compute sensitivity: || (I - A_cl)^{-1} ||
        # This gives amplification from disturbance to error
        try:
            sens = np.linalg.norm(np.linalg.inv(np.eye(K_comp) - A_cl), 2)
            print(f"  Sensitivity (I - A_cl)^{-1} spectral norm: {sens:.4f}")
        except:
            pass
    
    return A_cl, max_eig

# Compute for A and B with K=6
print("Computing closed-loop stability for K=6...")
compute_closed_loop("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], 
                    arrays['A_V'], np.load('/work/pass_1.npz')['A__state'], A_n, A_r, A_z, 6)
compute_closed_loop("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], 
                    arrays['B_V'], np.load('/work/pass_1.npz')['B__state'], B_n, B_r, B_z, 6)

# Also try other K
for K in [7, 8, 9, 10]:
    compute_closed_loop("A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], 
                        arrays['A_V'], np.load('/work/pass_1.npz')['A__state'], A_n, A_r, A_z, K)
    compute_closed_loop("B", arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], 
                        arrays['B_V'], np.load('/work/pass_1.npz')['B__state'], B_n, B_r, B_z, K)
