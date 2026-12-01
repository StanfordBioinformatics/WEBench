# WHY: Compute the expected value of h under the assumption g ~ N(0, I) using the fc1 weights.
import numpy as np
from scipy.stats import norm

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)

# For each unit k, the pre-activation a_k = sum_j fc1_w[k,j] g_j + fc1_b[k]
# Under g ~ N(0, I), a_k ~ N(mu_k, sigma_k^2) where mu_k = fc1_b[k], sigma_k = sqrt(sum_j fc1_w[k,j]^2)
row_norms = np.linalg.norm(fc1_w, axis=1)  # sigma_k
mus = fc1_b

# Expected value of relu(a_k)
# E[relu(a)] = mu * Phi(mu/sigma) + sigma * phi(mu/sigma)
# where Phi is standard normal CDF, phi is PDF.
sigma_k = row_norms
mu_k = mus
# Avoid division by zero: if sigma_k is very small, the unit is essentially deterministic.
eps = 1e-10
sigma_safe = np.maximum(sigma_k, eps)
alpha = mu_k / sigma_safe
phi = norm.pdf(alpha)
Phi = norm.cdf(alpha)
expected_h = mu_k * Phi + sigma_safe * phi
print("Expected h (ReLU mean) stats: min, max, mean, std")
print("min:", expected_h.min(), "max:", expected_h.max(), "mean:", expected_h.mean(), "std:", expected_h.std())

# Use this as h0 for linearization
h0 = expected_h

# Now compute original logits at h0 using fc2
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
z0 = fc2_w @ h0 + fc2_b
print("z at h0:", z0)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
new_w = np.zeros((10, 128))
new_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    zi = z0[i]; zj = z0[j]
    max_z = max(zi, zj)
    lse = max_z + np.log(np.exp(zi - max_z) + np.exp(zj - max_z))
    si = np.exp(zi - max_z) / (np.exp(zi - max_z) + np.exp(zj - max_z))
    sj = 1 - si
    w_C = si * fc2_w[i] + sj * fc2_w[j]
    b_C = lse - np.dot(w_C, h0)
    new_w[c] = w_C
    new_b[c] = b_C
    print(f"Pair ({i},{j}): si={si:.3f}, sj={sj:.3f}, w_C norm={np.linalg.norm(w_C):.4f}, b_C={b_C:.4f}")

# Save this candidate
np.savez('/work/answer_relu.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_relu.npz")

# Also compute the simple candidate for comparison
simple_w = np.zeros((10, 128))
simple_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    simple_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)

# Compare on the saved random h from pass 1
data = np.load('/work/pass_1.npz')
h_random = data['source__fc1']  # (8, 128)
src_out = data['source__outputs']

logits_relu = h_random @ new_w.T + new_b
logits_simple = h_random @ simple_w.T + simple_b
logits_lse = np.zeros((8,10))
for k in range(8):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        logits_lse[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))

print("\nPredictions on 8 random inputs:")
print("LSE:           ", np.argmax(logits_lse, axis=1))
print("Relu linear:   ", np.argmax(logits_relu, axis=1))
print("Simple average:", np.argmax(logits_simple, axis=1))
