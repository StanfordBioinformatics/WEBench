# WHY: Compute necessary arrays and the particular solution Sigma0 and nullspace N for the v1 constraint.
import numpy as np
from scipy.linalg import null_space

# Load arrays
W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n = 12
p = 48

# Build the linear map A: 48 x 78 from upper triangular Sigma to diag(C)
triu_idx = np.triu_indices(n)
A = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A[i, j] = w[k]**2
        else:
            A[i, j] = 2 * w[k] * w[l]

# Particular solution for Sigma
alpha_particular, resid, rank_A, s = np.linalg.lstsq(A, v1, rcond=None)
print("Residual of least squares:", resid)
print("Rank of A:", rank_A)

# Nullspace
N = null_space(A)  # 78 x 57
print("Nullspace dimension:", N.shape[1])

# Function to convert upper triangular vector to full symmetric matrix
def vec_to_sym(v):
    S = np.zeros((n, n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S

Sigma0 = vec_to_sym(alpha_particular)
print("Eigenvalues of Sigma0:", np.linalg.eigvalsh(Sigma0))
# Ensure it's positive definite
print("Min eigenvalue:", np.min(np.linalg.eigvalsh(Sigma0)))

# Check v1 from Sigma0
C0 = W1 @ Sigma0 @ W1.T
v1_0 = np.diag(C0)
print("Max diff v1_0 - v1:", np.max(np.abs(v1_0 - v1)))
