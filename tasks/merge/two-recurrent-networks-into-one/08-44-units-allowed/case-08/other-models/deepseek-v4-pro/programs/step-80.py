# WHY: Build candidate using greedy covariance-based selection and closed-form covariance-based corrections (no regression on data). This uses only summary statistics.
import numpy as np

# Load summary statistics from 16 sequences
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs_all = np.concatenate([inputs1, inputs4], axis=0)

n, T, H = A_state.shape
N = n * T

# h_prev
A_hp_flat = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1).reshape(N, H)
B_hp_flat = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1).reshape(N, H)
x_flat = inputs_all.reshape(N, 8)

# Compute summary statistics: means and covariances
def compute_stats(hp_flat, h_flat, x_flat):
    mu_hp = np.mean(hp_flat, axis=0)
    mu_h = np.mean(h_flat, axis=0)
    mu_x = np.mean(x_flat, axis=0)
    Sigma_hp = np.cov(hp_flat, rowvar=False) + np.eye(H)*1e-10
    Sigma_h = np.cov(h_flat, rowvar=False) + np.eye(H)*1e-10
    Sigma_x = np.cov(x_flat, rowvar=False) + np.eye(8)*1e-10
    # Cross-covariances
    Sigma_hp_x = np.cov(hp_flat, x_flat, rowvar=False)[:H, H:]  # (64,8)
    Sigma_h_hp = np.cov(h_flat, hp_flat, rowvar=False)[:H, H:]  # (64,64)
    return mu_hp, mu_h, mu_x, Sigma_hp, Sigma_h, Sigma_x, Sigma_hp_x, Sigma_h_hp

A_stats = compute_stats(A_hp_flat, A_state.reshape(N,H), x_flat)
B_stats = compute_stats(B_hp_flat, B_state.reshape(N,H), x_flat)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

def greedy_selection_cov(Sigma, K):
    H = Sigma.shape[0]
    remaining = list(range(H))
    selected = []
    for k in range(K):
        best_unit = None
        best_err = float('inf')
        for unit in remaining:
            S = selected + [unit]
            D = list(set(range(H)) - set(S))
            if len(D) == 0:
                err = 0
            else:
                Sigma_SS = Sigma[np.ix_(S, S)]
                Sigma_DD = Sigma[np.ix_(D, D)]
                Sigma_DS = Sigma[np.ix_(D, S)]
                try:
                    inv_SS = np.linalg.inv(Sigma_SS + np.eye(len(S))*1e-10)
                except:
                    inv_SS = np.linalg.pinv(Sigma_SS)
                cond_cov = Sigma_DD - Sigma_DS @ inv_SS @ Sigma_DS.T
                err = np.trace(cond_cov)
            if err < best_err:
                best_err = err
                best_unit = unit
        selected.append(best_unit)
        remaining.remove(best_unit)
    return selected

def build_cov_corrected_subnet(W_ih, W_hh, b_ih, b_hh, V, c, stats, S):
    mu_hp, mu_h, mu_x, Sigma_hp, Sigma_h, Sigma_x, Sigma_hp_x, Sigma_h_hp = stats
    H = 64
    K = len(S)
    D = np.setdiff1d(np.arange(H), S)
    
    # Extract submatrices
    mu_S = mu_hp[S]
    mu_D = mu_hp[D]
    Sigma_SS = Sigma_hp[np.ix_(S, S)]
    Sigma_DD = Sigma_hp[np.ix_(D, D)]
    Sigma_DS = Sigma_hp[np.ix_(D, S)]
    Sigma_Sx = Sigma_hp_x[S, :]  # (K, 8)
    Sigma_Dx = Sigma_hp_x[D, :]  # (|D|, 8)
    
    # Optimal linear predictor of h_D from z = [h_S; x] (using summary statistics)
    # Build joint covariance of z
    Sigma_zz = np.block([
        [Sigma_SS, Sigma_Sx],
        [Sigma_Sx.T, Sigma_x]
    ])  # (K+8, K+8)
    Sigma_Dz = np.hstack([Sigma_DS, Sigma_Dx])  # (|D|, K+8)
    mu_z = np.concatenate([mu_S, mu_x])
    
    # M = Sigma_Dz @ inv(Sigma_zz)  (optimal linear predictor coefficients)
    try:
        M = np.linalg.solve(Sigma_zz.T, Sigma_Dz.T).T  # (|D|, K+8)
    except:
        M = Sigma_Dz @ np.linalg.pinv(Sigma_zz)
    M_h = M[:, :K]  # (|D|, K)
    M_x = M[:, K:]  # (|D|, 8)
    # Intercept for h_D given z=0? Actually, conditional mean: E[h_D | z] = mu_D + M @ (z - mu_z). So if z=0, E[h_D] = mu_D - M @ mu_z.
    b_D = mu_D - M @ mu_z  # (|D|,)
    
    # Build reduced weights
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    V_new = np.zeros((V.shape[0], K))
    c_new = c.copy()
    
    for gate_name, offset in [('r', 0), ('z', H), ('n', 2*H)]:
        if gate_name == 'r':
            dst = np.arange(K)
        elif gate_name == 'z':
            dst = np.arange(K, 2*K)
        else:
            dst = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[offset:offset+H]  # (64,8)
        W_hh_gate = W_hh[offset:offset+H]  # (64,64)
        b_ih_gate = b_ih[offset:offset+H]
        b_hh_gate = b_hh[offset:offset+H]
        
        # Original weights for kept units
        W_ih_kept = W_ih_gate[S, :]  # (K,8)
        W_hh_kept = W_hh_gate[np.ix_(S, S)]  # (K,K)
        b_ih_kept = b_ih_gate[S]
        b_hh_kept = b_hh_gate[S]
        
        # Correction from dropped units:
        # The full gate pre-activation from hidden state is: W_hh_gate[S, :] @ h = W_hh_kept @ h_S + W_hh_gate[S, D] @ h_D
        # Replace h_D with its linear predictor: M_h @ h_S + M_x @ x + b_D
        # Then total contribution becomes: W_hh_kept @ h_S + W_hh_gate[S, D] @ (M_h @ h_S + M_x @ x + b_D)
        # = (W_hh_kept + W_hh_gate[S, D] @ M_h) @ h_S + (W_hh_gate[S, D] @ M_x) @ x + W_hh_gate[S, D] @ b_D
        W_SD = W_hh_gate[np.ix_(S, D)]  # (K, |D|)
        Delta_W_hh = W_SD @ M_h  # (K, K)
        Delta_W_ih = W_SD @ M_x  # (K, 8)
        Delta_b_hh = W_SD @ b_D  # (K,)
        
        W_ih_new[dst] = W_ih_kept + Delta_W_ih
        W_hh_new[dst] = W_hh_kept + Delta_W_hh
        b_ih_new[dst] = b_ih_kept
        b_hh_new[dst] = b_hh_kept + Delta_b_hh
    
    # Output correction: y = V @ h + c. V @ h = V_S @ h_S + V_D @ h_D.
    # Replace h_D with linear predictor: V_D @ (M_h @ h_S + M_x @ x + b_D)
    # We can't have x term in output equation, so we only use the part that depends on h_S (and constant). Ignore M_x part for output.
    # Actually, we should use the best linear predictor of V_D @ h_D from h_S only (without x), because output equation doesn't have x.
    # Compute conditional expectation of V_D @ h_D given h_S (using summary stats)
    # E[V_D @ h_D | h_S] = V_D @ (mu_D + Sigma_DS @ inv(Sigma_SS) @ (h_S - mu_S))
    try:
        M_out = np.linalg.solve(Sigma_SS.T, Sigma_DS.T).T  # (|D|, K)
    except:
        M_out = Sigma_DS @ np.linalg.pinv(Sigma_SS)
    b_out = mu_D - M_out @ mu_S
    V_corr = V[:, D] @ M_out  # (4, K)
    c_corr = V[:, D] @ b_out  # (4,)
    V_new = V[:, S] + V_corr
    c_new = c + c_corr
    
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c_new

# Use greedy selection based on Sigma_hp (h_prev covariance) to get units
# For A, K_A = 22, for B, K_B = 22 (we'll try a few splits)
for K_A, K_B in [(22,22), (24,20), (26,18), (28,16)]:
    print(f"\nBuilding cov-based candidate with K_A={K_A}, K_B={K_B}")
    # Get selection from saved file or recompute
    if K_A <= 30:
        A_sel = greedy_selection_cov(A_stats[3], K_A)  # Sigma_hp
    else:
        A_sel = greedy_selection_cov(A_stats[3], K_A)
    if K_B <= 30:
        B_sel = greedy_selection_cov(B_stats[3], K_B)
    else:
        B_sel = greedy_selection_cov(B_stats[3], K_B)
    
    A_sel = np.sort(A_sel[:K_A])
    B_sel = np.sort(B_sel[:K_B])
    
    W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, V_A_r, c_A_r = build_cov_corrected_subnet(
        A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_stats, A_sel)
    W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, V_B_r, c_B_r = build_cov_corrected_subnet(
        B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_stats, B_sel)
    
    # Merge
    H_new = K_A + K_B
    W_ih_m = np.zeros((3*H_new, 8))
    W_hh_m = np.zeros((3*H_new, H_new))
    b_ih_m = np.zeros(3*H_new)
    b_hh_m = np.zeros(3*H_new)
    V_m = np.zeros((8, H_new))
    c_m = np.zeros(8)
    
    def fill(W_ih_d, W_hh_d, b_ih_d, b_hh_d, W_ih_s, W_hh_s, b_ih_s, b_hh_s, start_row, start_col, K):
        # r
        W_ih_d[start_row:start_row+K] = W_ih_s[:K]
        W_hh_d[start_row:start_row+K, start_col:start_col+K] = W_hh_s[:K]
        b_ih_d[start_row:start_row+K] = b_ih_s[:K]
        b_hh_d[start_row:start_row+K] = b_hh_s[:K]
        # z
        z_d = H_new + start_row
        W_ih_d[z_d:z_d+K] = W_ih_s[K:2*K]
        W_hh_d[z_d:z_d+K, start_col:start_col+K] = W_hh_s[K:2*K]
        b_ih_d[z_d:z_d+K] = b_ih_s[K:2*K]
        b_hh_d[z_d:z_d+K] = b_hh_s[K:2*K]
        # n
        n_d = 2*H_new + start_row
        W_ih_d[n_d:n_d+K] = W_ih_s[2*K:3*K]
        W_hh_d[n_d:n_d+K, start_col:start_col+K] = W_hh_s[2*K:3*K]
        b_ih_d[n_d:n_d+K] = b_ih_s[2*K:3*K]
        b_hh_d[n_d:n_d+K] = b_hh_s[2*K:3*K]
    
    fill(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_A_r, W_hh_A_r, b_ih_A_r, b_hh_A_r, 0, 0, K_A)
    fill(W_ih_m, W_hh_m, b_ih_m, b_hh_m, W_ih_B_r, W_hh_B_r, b_ih_B_r, b_hh_B_r, K_A, K_A, K_B)
    
    V_m[:4, :K_A] = V_A_r
    V_m[4:, K_A:K_A+K_B] = V_B_r
    c_m[:4] = c_A_r
    c_m[4:] = c_B_r
    
    np.savez(f'/work/cov_cand_{K_A}_{K_B}.npz', W_ih=W_ih_m, W_hh=W_hh_m, b_ih=b_ih_m, b_hh=b_hh_m, V=V_m, c=c_m)
    print(f"  Saved cov_cand_{K_A}_{K_B}.npz")
