# WHY: Solve for mu from m1 = W1 mu + b1, compute SVD of W1, and fixed marginal moments of u and h.
import numpy as np
from numpy.linalg import lstsq

W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']

# Solve for mu: W1 mu = m1 - b1
rhs = m1 - b1
mu, residuals, rank, s = lstsq(W1, rhs)
print("mu:", mu)
print("residual norm:", np.linalg.norm(W1 @ mu - rhs))
print("max residual:", np.max(np.abs(W1 @ mu - rhs)))

# SVD of W1
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=False)  # U1 48x12, s1 12, Vt1 12x12
print("W1 singular values:", s1)

# Compute A = diag(g1 / sqrt(v1))
a_vec = g1 / np.sqrt(v1)  # 48
A = np.diag(a_vec)
# P = A @ U1 (48x12)
P = A @ U1
print("P shape:", P.shape)

# Fixed parameters for u_i: mean = be1, var = g1^2
# a_i = be1 / g1
a_i = be1 / g1  # threshold
print("a_i range:", a_i.min(), a_i.max())

# Marginal moments of h_i: E[h_i], E[h_i^2]
from scipy.stats import norm
Phi_a = norm.cdf(a_i)
phi_a = norm.pdf(a_i)
E_h = g1 * (a_i * Phi_a + phi_a)
E_h2 = g1**2 * ((a_i**2 + 1) * Phi_a + a_i * phi_a)
Var_h = E_h2 - E_h**2
print("E_h first 5:", E_h[:5])
print("Var_h first 5:", Var_h[:5])
