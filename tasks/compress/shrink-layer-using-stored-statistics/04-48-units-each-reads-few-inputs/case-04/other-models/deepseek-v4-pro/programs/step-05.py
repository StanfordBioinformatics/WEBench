# WHY: Compute E[h] analytically from marginals (a_i ~ N(0,1)) and check if m2 = W2 E[h] + b2 holds.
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
    # E[max(0, X)] for X ~ N(mu, sigma^2)
    # Formula: mu * Phi(mu/sigma) + sigma * phi(mu/sigma)
    if sigma == 0:
        return max(0, mu)
    alpha = mu / sigma
    return mu * norm.cdf(alpha) + sigma * norm.pdf(alpha)

# For each i, X_i = g1_i * a_i + be1_i, a_i ~ N(0,1) -> X_i ~ N(be1_i, g1_i^2)
Eh = np.array([relu_mean(be1[i], abs(g1[i])) for i in range(48)])
# Actually, if g1 is negative, the variance is g1^2, so sigma = abs(g1). The mean is be1.
# Note: if g1_i == 0, sigma=0, then relu_mean = max(0, be1_i).

print("E[h] computed from marginals:")
print(Eh)

# Check m2
m2_pred = W2 @ Eh + b2
print("\nDifference between m2 and predicted m2:")
diff = m2 - m2_pred
print("Max absolute diff:", np.max(np.abs(diff)))
print("Norm of diff:", np.linalg.norm(diff))
# If this is close to zero, our marginal assumption is correct.
