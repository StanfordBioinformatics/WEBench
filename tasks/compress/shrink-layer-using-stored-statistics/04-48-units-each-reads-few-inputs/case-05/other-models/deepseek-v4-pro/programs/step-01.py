# WHY: Compute marginal moments of h from be1 and g1, and check consistency with m2, v2 under diagonal covariance assumption.
import numpy as np
from scipy.stats import norm

be1 = W['be1']  # 48
g1 = W['g1']    # 48
W2 = W['W2']    # 96x48
b2 = W['b2']    # 96
m2 = W['m2']    # 96
v2 = W['v2']    # 96

# For each i, u_i ~ N(be1[i], g1[i]^2)
# h_i = max(0, u_i)
# Mean and second moment formulas:
# Let a = be1 / g1. Then E[h] = g1 * (a * Phi(a) + phi(a))
# E[h^2] = g1^2 * ((a^2+1) * Phi(a) + a * phi(a))
a = be1 / g1
Phi = norm.cdf(a)
phi = norm.pdf(a)

E_h = g1 * (a * Phi + phi)
E_h2 = g1**2 * ((a**2 + 1) * Phi + a * phi)
Var_h = E_h2 - E_h**2

print("E_h:", E_h[:5])
print("Var_h:", Var_h[:5])

# Compute predicted m2: m2_pred = W2 @ E_h + b2
m2_pred = W2 @ E_h + b2
print("m2 given vs predicted max diff:", np.max(np.abs(m2 - m2_pred)))

# Now compute predicted v2 assuming Cov(h) is diagonal: v2_pred = (W2**2) @ Var_h
v2_pred_diag = (W2**2) @ Var_h
print("v2 given vs predicted (diagonal Cov(h)) max diff:", np.max(np.abs(v2 - v2_pred_diag)))
print("v2 relative diff:", np.max(np.abs(v2 - v2_pred_diag) / v2))
