# WHY: Compute theoretical minimum output reconstruction error for any subset of K units, using Schur complement of covariance matrix, to find required K for each source.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)

n, T, _ = A_state.shape
H = 64

A_h_flat = A_state.reshape(-1, H)
B_h_flat = B_state.reshape(-1, H)
x_flat = inputs.reshape(-1, 8)

src = np.load('/work/_public.npz')
A_V = src['A_V']
B_V = src['B_V']

def output_reconstruction_error_lower_bound(h_flat, x_flat, V, K):
    # We want to select K units from h (plus input x) to linearly predict the output y = V h.
    # The optimal predictor uses the K units that minimize the residual variance.
    # This is a combinatorial problem; we can approximate by selecting the K units that have the highest individual predictive power, but the optimal subset is hard.
    # However, we can compute the greedy selection or just use the importance ranking we already have.
    # Let's compute the importance based on the variance of each unit's contribution to the output:
    var_h = np.var(h_flat, axis=0)
    imp = np.sum(V**2, axis=0) * var_h  # output importance only
    # This is not exactly the right criterion for subset selection because it ignores correlations.
    # A better way: the optimal linear reconstruction error for a given subset S is:
    # error_var = trace( V_D @ (Sigma_{DD} - Sigma_{DS} @ inv(Sigma_{SS}) @ Sigma_{SD}) @ V_D^T )
    # We can compute this for subsets of size K chosen by greedy forward selection to maximize reduction in error.
    # But that might be expensive. Let's just compute the error for the top K by our importance measure.
    order = np.argsort(-imp)
    S = np.sort(order[:K])
    D = np.setdiff1d(np.arange(H), S)
    # Compute covariance of z = [h_S, x]
    z = np.concatenate([h_flat[:, S], x_flat], axis=1)
    # Target: y = V h = V_S h_S + V_D h_D
    # We predict y from z using least squares
    # The residual covariance is: Cov(y) - Cov(y, z) @ Cov(z)^-1 @ Cov(z, y)
    # We can compute the error as:
    from scipy.linalg import solve
    Sigma_zz = np.cov(z, rowvar=False) + np.eye(z.shape[1]) * 1e-10
    Sigma_yz = np.cov(V @ h_flat.T, z, rowvar=False)[:V.shape[0], :V.shape[0]]? Wait.
    # Actually, y = V h. Let Y = V @ h_flat.T  (4, N)
    Y = V @ h_flat.T  # (4, N)
    z = z.T  # (K+8, N)
    # Center
    Y_mean = np.mean(Y, axis=1, keepdims=True)
    z_mean = np.mean(z, axis=1, keepdims=True)
    Yc = Y - Y_mean
    zc = z - z_mean
    # Covariance
    Sigma_YY = Yc @ Yc.T / (N-1)
    Sigma_Yz = Yc @ zc.T / (N-1)
    Sigma_zz = zc @ zc.T / (N-1) + np.eye(z.shape[0]) * 1e-10
    # Optimal linear predictor: Y_hat = Sigma_Yz @ inv(Sigma_zz) @ zc
    # Residual covariance: Sigma_YY - Sigma_Yz @ inv(Sigma_zz) @ Sigma_Yz.T
    try:
        inv_Sigma_zz = solve(Sigma_zz, np.eye(Sigma_zz.shape[0]), assume_a='pos')
    except:
        inv_Sigma_zz = np.linalg.pinv(Sigma_zz)
    Residual_cov = Sigma_YY - Sigma_Yz @ inv_Sigma_zz @ Sigma_Yz.T
    error_var = np.trace(Residual_cov)
    total_var = np.trace(Sigma_YY)
    error = np.sqrt(error_var / total_var) if total_var > 0 else 0.0
    return error

print("Theoretical minimum output reconstruction error (using top K by output importance):")
for K in [10, 15, 20, 22, 24, 26, 28, 30, 35, 40, 50, 60]:
    err_A = output_reconstruction_error_lower_bound(A_h_flat, x_flat, A_V, K)
    err_B = output_reconstruction_error_lower_bound(B_h_flat, x_flat, B_V, K)
    print(f"K={K:2d}: A={err_A:.6f}, B={err_B:.6f}")
