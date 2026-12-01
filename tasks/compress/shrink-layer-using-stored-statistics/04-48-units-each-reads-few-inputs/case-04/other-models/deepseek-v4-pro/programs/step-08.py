# WHY: Compute the nullspace of the v1 constraint matrix.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']
v1 = W['v1']

# Build matrix A: 48 x 78
n = 12
A = np.zeros((48, n*(n+1)//2))
triu_idx = np.triu_indices(n)
for i in range(48):
    w = W1[i]
    for j, (k,l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A[i, j] = w[k]**2
        else:
            A[i, j] = 2 * w[k] * w[l]

# Particular solution
alpha_particular, resid, rank_A, s = np.linalg.lstsq(A, v1, rcond=None)
print("Residual of least squares:", resid)
print("Rank of A:", rank_A)

# Nullspace
N = null_space(A)  # 78 x k
k = N.shape[1]
print("Nullspace dimension:", k)
# Check that A @ N is zero:
print("Max of A @ N:", np.max(np.abs(A @ N)))

# Function to reconstruct Sigma from beta
def vec_to_sym(v):
    S = np.zeros((n,n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S

# Check v1 from beta=0
S0 = vec_to_sym(alpha_particular)
v1_0 = np.diag(W1 @ S0 @ W1.T)
print("Max diff v1 from particular:", np.max(np.abs(v1_0 - v1)))
# Ensure positive definiteness? S0 may not be PD. We can adjust beta to make it PD.
eigvals = np.linalg.eigvalsh(S0)
print("Eigenvalues of particular S0:", eigvals)
# We need to find beta such that S = S0 + N_beta is positive definite and matches v2.
