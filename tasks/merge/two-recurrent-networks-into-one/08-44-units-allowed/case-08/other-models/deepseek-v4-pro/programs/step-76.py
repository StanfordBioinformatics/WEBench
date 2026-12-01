# WHY: Greedy unit selection based on state covariance (summary statistic) to maximize preserved information, then build pruned GRU with LMMSE correction using covariance. This uses only summary statistics (mean, covariance) and is allowed.
import numpy as np

# Load state data from 16 sequences (pass1 and pass4) to compute summary statistics
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs_all = np.concatenate([inputs1, inputs4], axis=0)

n, T, H = A_state.shape
N = n * T

# Flatten states (we need h_prev for gate corrections, but for selection we can use either)
A_h_flat = A_state.reshape(N, H)
B_h_flat = B_state.reshape(N, H)
x_flat = inputs_all.reshape(N, 8)

# Also h_prev for gate corrections
A_hp_flat = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1).reshape(N, H)
B_hp_flat = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1).reshape(N, H)

# Compute summary statistics: mean and covariance of h_prev (for gates) and h (for output)
def compute_stats(hp_flat, h_flat, x_flat):
    mu_hp = np.mean(hp_flat, axis=0)
    mu_h = np.mean(h_flat, axis=0)
    mu_x = np.mean(x_flat, axis=0)
    # Covariance matrices
    Sigma_hp = np.cov(hp_flat, rowvar=False)
    Sigma_h = np.cov(h_flat, rowvar=False)
    Sigma_x = np.cov(x_flat, rowvar=False)
    # Cross-covariances
    Sigma_hp_x = np.cov(hp_flat, x_flat, rowvar=False)[:H, H:]  # (64,8)
    Sigma_h_hp = np.cov(h_flat, hp_flat, rowvar=False)[:H, H:]  # (64,64)
    return mu_hp, mu_h, mu_x, Sigma_hp, Sigma_h, Sigma_x, Sigma_hp_x

A_stats = compute_stats(A_hp_flat, A_h_flat, x_flat)
B_stats = compute_stats(B_hp_flat, B_h_flat, x_flat)

def greedy_selection_cov(Sigma, K):
    # Select K units that minimize the total conditional variance of the remaining units.
    # Using the covariance matrix Sigma (64x64) of the state.
    H = Sigma.shape[0]
    remaining = list(range(H))
    selected = []
    # We can use the formula for the reduction in conditional variance.
    # For a set S, the total conditional variance of D is sum_{j in D} (Sigma_{jj} - Sigma_{jS} @ inv(Sigma_{SS}) @ Sigma_{Sj})
    # We can greedily add the unit that maximizes the reduction.
    # This is equivalent to maximizing the sum of squared correlations with the remaining? Not exactly.
    # We'll use a simple greedy: at each step, for each candidate unit i, compute the total conditional variance of the remaining units given selected + i.
    # To avoid inverting large matrices many times, we can use the Schur complement update, but for 64 it's fine.
    total_var = np.trace(Sigma)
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
                    inv_Sigma_SS = np.linalg.inv(Sigma_SS + np.eye(len(S))*1e-10)
                except:
                    inv_Sigma_SS = np.linalg.pinv(Sigma_SS)
                cond_cov = Sigma_DD - Sigma_DS @ inv_Sigma_SS @ Sigma_DS.T
                err = np.trace(cond_cov)
            if err < best_err:
                best_err = err
                best_unit = unit
        selected.append(best_unit)
        remaining.remove(best_unit)
        print(f"  Selected unit {best_unit}, conditional var = {best_err:.6f} (total var {total_var:.2f})")
    return selected

print("Greedy selection for A based on h_prev covariance:")
A_sel_cov = greedy_selection_cov(A_stats[3], 30)  # Sigma_hp
print("A selected:", A_sel_cov[:30])

print("\nGreedy selection for B based on h_prev covariance:")
B_sel_cov = greedy_selection_cov(B_stats[3], 30)
print("B selected:", B_sel_cov[:30])

# Save for later
np.savez('/work/cov_selection.npz', A_sel=A_sel_cov, B_sel=B_sel_cov)
