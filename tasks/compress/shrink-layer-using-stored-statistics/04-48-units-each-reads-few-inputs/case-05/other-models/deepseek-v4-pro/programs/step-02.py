# WHY: Check if input distribution could be standard normal (mu=0, Sigma=I) by comparing v1 with diag(W1 W1^T). Also examine W1's SVD.
import numpy as np

W1 = W['W1']  # 48,12
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']

# If x ~ N(0, I), then z1 = W1 x + b1 has mean b1 and covariance W1 W1^T.
# So m1 should be b1, v1 should be diag(W1 W1^T).
print("m1 vs b1 max diff:", np.max(np.abs(m1 - b1)))
C_diag = np.sum(W1**2, axis=1)  # diag of W1 W1^T
print("v1 vs diag(W1 W1^T) max diff:", np.max(np.abs(v1 - C_diag)))
print("v1 / diag(W1 W1^T) ratio:", v1[:5] / C_diag[:5])

# Check if W1 is orthogonal rows? W1 W1^T shape 48x48, rank <=12.
# Compute SVD of W1
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=False)
print("W1 singular values:", s1)
# Check if W1 Sigma W1^T could have diagonal v1 for some Sigma? Not directly.

# Let's also compute the matrix K for a hypothetical Sigma=I? Actually, if Sigma=I, then K = diag(g1/sqrt(v1)) W1.
# Then R = K K^T. We can compute R and see its diagonal.
K_identity = np.diag(g1 / np.sqrt(v1)) @ W1
R_identity = K_identity @ K_identity.T
print("Diag of R_identity (should be g1^2):", np.diag(R_identity)[:5])
print("g1^2:", g1[:5]**2)
print("Max diff from g1^2:", np.max(np.abs(np.diag(R_identity) - g1**2)))
