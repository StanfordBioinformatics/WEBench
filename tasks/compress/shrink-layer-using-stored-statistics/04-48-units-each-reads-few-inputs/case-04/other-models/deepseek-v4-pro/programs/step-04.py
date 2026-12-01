# WHY: Examine the given arrays for patterns and compute some statistics.
import numpy as np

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
rank = W['rank']
gate = W['gate']

print("rank:", rank)
print("gate:", gate)

print("\nW1 shape:", W1.shape)
print("W1 rank:", np.linalg.matrix_rank(W1))
# Solve for mu from m1 = W1 mu + b1 => W1 mu = m1 - b1
# Least squares solution:
mu_est = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]
print("Estimated mu:", mu_est)
# Check residual
residual = W1 @ mu_est - (m1 - b1)
print("Residual norm:", np.linalg.norm(residual))
# So mu is essentially exact if rank=12.
# Now, we need Sigma such that diag(W1 @ Sigma @ W1.T) = v1.
# This is a linear system in the entries of Sigma.
# Let's check if there's a simple Sigma: e.g., diagonal.
# We can try to find a diagonal Sigma that satisfies it.
# We have 48 equations, 12 unknowns for diagonal Sigma.
# Solve least squares: for each i, v1[i] = sum_j W1[i,j]^2 * Sigma[j,j] (if Sigma diagonal)
# Actually if Sigma is diagonal, then (W1 Sigma W1^T)_{ii} = sum_j W1[i,j]^2 * Sigma_jj.
# So we can solve for Sigma_jj from the 48 equations.
A = W1**2  # 48x12, each row is squared elements
# We want A @ sigma_diag = v1
sigma_diag, resid, _, _ = np.linalg.lstsq(A, v1, rcond=None)
print("Estimated diagonal Sigma (variances):", sigma_diag)
print("Residual norm for diagonal Sigma:", resid)
# Check if any negative
print("Min sigma:", np.min(sigma_diag))
# If non-negative, we could use this as a guess.
# But the true Sigma might have off-diagonal elements.
# Let's see if v1 can be exactly matched with a diagonal Sigma.
# The residual is small? Let's see relative.
print("v1 range:", np.min(v1), np.max(v1))
print("Residual relative to v1:", resid / np.sum(v1))
# If residual is large, diagonal Sigma is not a good fit.
