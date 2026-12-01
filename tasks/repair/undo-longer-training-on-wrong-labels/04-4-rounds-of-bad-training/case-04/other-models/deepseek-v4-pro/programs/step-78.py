# WHY: Compute the expected value of h = ReLU(W1 g + b1) under the assumption g ~ N(0, I). Then use it to balance the effective biases of the repaired fc2 rows.
import numpy as np
from scipy.stats import norm as normal_dist

W1 = W['fc1_w']  # 128x128
b1 = W['fc1_b']  # 128

# Compute variance of pre-activation a_i = (W1 g)_i, which is sum_j W1[i,j]^2
var_a = np.sum(W1**2, axis=1)  # 128
sigma_a = np.sqrt(var_a)

# For each unit, compute E[ReLU(a_i + b1_i)] where a_i ~ N(0, var_a)
# If x ~ N(μ, σ^2), E[ReLU(x)] = μ Φ(μ/σ) + σ φ(μ/σ)
mu = b1  # mean is b1 because a_i has mean 0
sigma = sigma_a
# Compute
alpha = mu / sigma
Phi = normal_dist.cdf(alpha)
phi = normal_dist.pdf(alpha)
E_h = mu * Phi + sigma * phi

print("E[h] mean:", np.mean(E_h), "std:", np.std(E_h))
print("Fraction of zero E[h]:", np.sum(E_h == 0))

# Now compute expected logit for each class in the source network
W2_src = W['fc2_w']
b2_src = W['fc2_b']
E_z_src = W2_src @ E_h + b2_src
print("Source expected logits:")
for i, val in enumerate(E_z_src):
    print(f"  {i}: {val:.4f}")

# For the repaired network, we want expected logits to be balanced.
# Let's target the median of the unaffected classes' expected logits in the source network?
unaff = [0,1,4,7]
target_Ez = np.median(E_z_src[unaff])
print("Median unaffected expected logit:", target_Ez)
