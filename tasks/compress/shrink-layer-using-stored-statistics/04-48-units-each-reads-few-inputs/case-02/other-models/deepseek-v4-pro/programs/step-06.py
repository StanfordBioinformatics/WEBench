# WHY: Set up the linear system for Sigma from v1.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']
v1 = W['v1']
m1 = W['m1']
b1 = W['b1']

# mu is determined exactly from m1 = W1 mu + b1
rhs_mu = m1 - b1
mu, residuals, rank, s = np.linalg.lstsq(W1, rhs_mu, rcond=None)
print("mu solved, residuals:", residuals[0] if len(residuals)>0 else 0)

# Now for Sigma: diag(W1 @ Sigma @ W1.T) = v1.
# We can write Sigma as a 12x12 symmetric matrix. Let S be the vector of upper triangular entries (78).
# The diagonal of W1 @ Sigma @ W1.T: for each i (0..47), v1[i] = sum_{p,q} W1[i,p] Sigma[p,q] W1[i,q].
# This is linear in Sigma.
# Build matrix A (48 x 78) such that A @ S = v1.
# Index mapping: for p <= q, index = p*12 + q - p*(p+1)//2? Actually we need a consistent ordering.
# Let's use full symmetric matrix parameterization with 144 variables but enforce symmetry via constraints.
# Alternatively, we can just use the fact that Sigma must be symmetric, and we can solve for S.

# Build the linear equations for the unique elements of Sigma.
# We'll map (p,q) with p<=q to index k.
def sym_to_vec(Sigma):
    # Sigma is 12x12 symmetric
    idx = np.triu_indices(12)
    return Sigma[idx]

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    idx = np.triu_indices(12)
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

# Build matrix A (48 x 78)
A = np.zeros((48, 78))
idx = np.triu_indices(12)
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A[i, k] = W1[i, p] * W1[i, q]
        else:
            # contribution from Sigma[p,q] and Sigma[q,p] since symmetric: 2 * W1[i,p] W1[i,q]
            A[i, k] = 2 * W1[i, p] * W1[i, q]  # because Sigma[p,q] = Sigma[q,p]

print("A shape:", A.shape)
print("Rank of A:", np.linalg.matrix_rank(A))

# Check if v1 is in the column space
sol_S, residuals, rank_A, s_A = np.linalg.lstsq(A, v1, rcond=None)
print("Least squares residual for v1:", residuals[0] if len(residuals)>0 else 0)
print("Max error in diag match:", np.abs(A @ sol_S - v1).max())

# Now sol_S gives one particular Sigma. Let's examine it.
Sigma_particular = vec_to_sym(sol_S)
print("Particular Sigma:\n", Sigma_particular)
# Check positive definiteness
eigvals = np.linalg.eigvalsh(Sigma_particular)
print("Eigenvalues of particular Sigma:", eigvals)
print("min eig:", eigvals.min())
