# WHY: Compute the affine space of Sigma that satisfies diag(W1 Sigma W1^T) = v1, using lower-triangular parameterization and nullspace.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']
v1 = W['v1']
n = 12
p = 48
# lower triangular indices
lt_indices = [(a,b) for a in range(n) for b in range(a+1)]
num_lt = len(lt_indices)  # 78
A = np.zeros((p, num_lt))
for i in range(p):
    for k, (a,b) in enumerate(lt_indices):
        if a == b:
            A[i,k] = W1[i,a] * W1[i,b]
        else:
            A[i,k] = 2 * W1[i,a] * W1[i,b]

# particular solution via least squares
sigma0_lt, res, rank_A, s = np.linalg.lstsq(A, v1, rcond=None)
print("Rank of A:", rank_A)
print("Residual norm:", np.linalg.norm(A @ sigma0_lt - v1))

# nullspace of A: vectors n such that A @ n = 0
N_lt = null_space(A)  # shape (78, dim_null)
print("Nullspace dimension:", N_lt.shape[1])
# The affine space: sigma_lt = sigma0_lt + N_lt @ t, for any t in R^{dim_null}.
