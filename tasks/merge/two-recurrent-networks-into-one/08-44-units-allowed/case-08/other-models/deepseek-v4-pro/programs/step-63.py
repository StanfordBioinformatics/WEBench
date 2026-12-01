# WHY: Compute the minimum output reconstruction error for any subset of K units (using optimal linear combination) to find required K for each source.
import numpy as np

# Load state data from 16 sequences
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
A_out = np.concatenate([pass1['A__outputs'], pass4['A__outputs']], axis=0)
B_out = np.concatenate([pass1['B__outputs'], pass4['B__outputs']], axis=0)

n, T, _ = A_state.shape
N = n * T

# Flatten
A_h_flat = A_state.reshape(N, 64)
B_h_flat = B_state.reshape(N, 64)
A_y_flat = A_out.reshape(N, 4)
B_y_flat = B_out.reshape(N, 4)

src = np.load('/work/_public.npz')
A_V = src['A_V']; A_c = src['A_c']
B_V = src['B_V']; B_c = src['B_c']

def output_reconstruction_error_optimal(h_flat, V, c, K):
    # The output is y = V h + c. We want to find K units that best reconstruct y.
    # This is a combinatorial problem. We'll use a greedy approach: at each step, add the unit that most reduces the residual error.
    # Or we can use the theoretical lower bound: the sum of the last (rank(V)) squared canonical correlations.
    # Actually, the best K-dimensional subspace of h for predicting y is given by the first K right singular vectors of V @ Cov(h)^{1/2}.
    # But we are restricted to selecting original units, not linear combinations. However, the error achievable by selecting units is at least the error of the best subspace.
    # We'll compute the best subspace error as a lower bound.
    Cov_h = np.cov(h_flat, rowvar=False)
    # Regularize
    Cov_h += np.eye(64) * 1e-10
    # Compute matrix M = V @ sqrt(Cov_h)
    # Use Cholesky or SVD
    L = np.linalg.cholesky(Cov_h)  # lower triangular, Cov_h = L L^T
    M = V @ L  # (4, 64)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)  # S has at most 4 values
    # The fraction of output variance explained by the best K-dimensional subspace is sum_{i=1}^{min(K,4)} S_i^2 / sum S_i^2
    total_var = np.sum(S**2)
    explained_var = np.sum(S[:min(K, len(S))]**2)
    error_var = total_var - explained_var
    # Total output variance
    y_centered = (V @ h_flat.T + c.reshape(-1,1)).T
    total_out_var = np.var(y_centered, axis=0).sum()
    # The error lower bound is sqrt(error_var / total_out_var)
    error = np.sqrt(error_var / total_out_var) if total_out_var > 0 else 0
    return error, S, total_out_var

print("Lower bound on output reconstruction error (best subspace):")
for K in range(1, 10):
    err_A, S_A, tot_A = output_reconstruction_error_optimal(A_h_flat, A_V, A_c, K)
    err_B, S_B, tot_B = output_reconstruction_error_optimal(B_h_flat, B_V, B_c, K)
    print(f"K={K}: A_lower={err_A:.6f}, B_lower={err_B:.6f}  (A S={S_A}, B S={S_B})")
