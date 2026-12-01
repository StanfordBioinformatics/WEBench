# WHY: Recompute the rank of the linear map from Sigma to diag(W1 Sigma W1^T) using SVD.
import numpy as np

W1 = W['W1']
n = 12
p = 48

# Build the operator matrix A: each row corresponds to an output dimension, each column to an upper triangular element of Sigma.
triu_idx = np.triu_indices(n)
A = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A[i, j] = w[k]**2
        else:
            A[i, j] = 2 * w[k] * w[l]

# Compute SVD
U_A, s_A, Vt_A = np.linalg.svd(A, full_matrices=False)
print("Singular values of A:")
print(s_A)
print("Rank (number of s > 1e-10):", np.sum(s_A > 1e-10))
# The rank is the number of non-zero singular values.
