# WHY: Set up the linear constraints for Sigma from v1. Find a particular solution and nullspace basis for the affine space of Sigma that satisfies diag(W1 Sigma W1^T) = v1.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']
v1 = W['v1']
g1 = W['g1']
K = np.diag(g1 / np.sqrt(v1)) @ W1  # 48x12

# We want diag(W1 Sigma W1^T) = v1. This is equivalent to diag(K Sigma K^T) = g1^2? Actually let's use W1 directly.
# Set up the linear system A * sigma_vec = v1, where sigma_vec is the lower triangular part of Sigma (78,).
# For each i in 0..47, constraint: sum_{a,b} W1[i,a] W1[i,b] Sigma[a,b] = v1[i].
# Since Sigma symmetric, for a != b, the term is 2*W1[i,a]*W1[i,b]*Sigma[a,b] (if we store only lower triangular).
# Let's build the matrix A (48, 78).

n = 12
p = 48
# index mapping for lower triangular: (a,b) with a>=b
lt_indices = [(a,b) for a in range(n) for b in range(a+1)]
num_lt = len(lt_indices)  # 78
A = np.zeros((p, num_lt))
for i in range(p):
    for k, (a,b) in enumerate(lt_indices):
        if a == b:
            A[i,k] = W1[i,a] * W1[i,b]
        else:
            A[i,k] = 2 * W1[i,a] * W1[i,b]

# Solve for a particular solution: min norm solution
# Use np.linalg.lstsq
sigma0_lt, residuals, rank_A, s = np.linalg.lstsq(A, v1, rcond=None)
print("Residual norm:", np.linalg.norm(A @ sigma0_lt - v1))
print("Rank of A:", rank_A)

# Nullspace of A: vectors n such that A @ n = 0.
# Compute nullspace via SVD
U_A, s_A, Vt_A = np.linalg.svd(A, full_matrices=False)
# Nullspace vectors are columns of Vt_A.T corresponding to zero singular values (or very small)
# Since rank_A may be <48, we take the remaining columns.
# Let's set a tolerance
tol = 1e-10
rank_A_eff = np.sum(s_A > tol)
print("Effective rank of A:", rank_A_eff)
null_mask = s_A <= tol
N_lt = Vt_A[null_mask, :].T  # shape (78, dim_null)
print("Nullspace dimension:", N_lt.shape[1])
