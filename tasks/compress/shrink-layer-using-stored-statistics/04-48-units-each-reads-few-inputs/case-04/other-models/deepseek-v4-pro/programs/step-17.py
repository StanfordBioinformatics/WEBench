# WHY: Compute predicted v2 under diagonal Cov(h) and compare with given v2 to see how much correlation matters.
import numpy as np
from scipy.stats import norm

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

def relu_mean(mu, sigma):
    if sigma == 0:
        return max(0, mu)
    alpha = mu / sigma
    return mu * norm.cdf(alpha) + sigma * norm.pdf(alpha)

def relu_second_moment(mu, sigma):
    if sigma == 0:
        return max(0, mu)**2
    alpha = mu / sigma
    return (mu**2 + sigma**2) * norm.cdf(alpha) + mu * sigma * norm.pdf(alpha)

Eh = np.array([relu_mean(be1[i], abs(g1[i])) for i in range(48)])
Eh2 = np.array([relu_second_moment(be1[i], abs(g1[i])) for i in range(48)])
Var_h = Eh2 - Eh**2

# v2_pred under diagonal Cov(h)
v2_pred_diag = np.diag(W2 @ np.diag(Var_h) @ W2.T)
# Actually, z2 = W2 h + b2, so Var(z2) = W2 Cov(h) W2^T. The given v2 is the variance of z2.
# Under diagonal Cov(h), Var(z2)_j = sum_i W2[j,i]^2 * Var_h[i]
v2_pred_diag2 = np.sum(W2**2 * Var_h[None, :], axis=1)
print("Max difference between two methods:", np.max(np.abs(v2_pred_diag - v2_pred_diag2)))
# Compare with given v2
diff = v2_pred_diag - v2
rel_diff = diff / v2
print("v2 range: min", np.min(v2), "max", np.max(v2))
print("Max absolute diff:", np.max(np.abs(diff)))
print("Max relative diff:", np.max(np.abs(rel_diff)))
print("Sum of squared diffs:", np.sum(diff**2))
print("Mean relative diff:", np.mean(np.abs(rel_diff)))
# Also check if any v2 is small
print("Min v2:", np.min(v2))
