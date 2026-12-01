# WHY: Compute bias correction for each new class based on the expected log(cosh(d/2))
# under the assumption h ~ N(m_est, I), and test on the saved random h.
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms = np.linalg.norm(fc2_w, axis=1)

# Estimate m_est from the equation W m + b = 0 (minimum norm solution)
m_est = -np.linalg.lstsq(fc2_w, fc2_b, rcond=None)[0]

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Function to compute E[log(cosh(X/2))] for X ~ N(0, sigma^2)
def expected_log_cosh(sigma):
    # log(cosh(x/2)) = log( (exp(x/2)+exp(-x/2))/2 ) = LSE(x/2, -x/2) - log(2)
    # For x ~ N(0, sigma^2), the expectation can be computed by integrating.
    # Since the function is symmetric and smooth, we can use numerical integration.
    if sigma < 1e-6:
        return 0.0
    # Integration limits: x from -8*sigma to 8*sigma
    f = lambda x: np.log(np.cosh(x/2)) * norm.pdf(x, scale=sigma)
    val, _ = quad(f, -8*sigma, 8*sigma, limit=200)
    return val

# Compute corrections for each pair
corrections = []
for i, j in pairs:
    d_w = fc2_w[i] - fc2_w[j]
    sigma_d = np.linalg.norm(d_w)
    # Under V=I, std of d is sigma_d (assuming h has covariance I)
    # But is the covariance of h identity? We can scale by the average norm of h?
    # The actual variance of h might be different. Let's estimate the scale from the random h data.
    # We have h_random from pass 1. Its covariance might be diagonal-ish. Let's check its mean variance.
    data = np.load('/work/pass_1.npz')
    h_random = data['source__fc1']  # (8, 128)
    # Compute the average variance of h entries
    h_var = np.var(h_random, axis=0)  # variance of each feature across the 8 samples
    mean_var = np.mean(h_var)
    print(f"Mean variance of h on random inputs: {mean_var:.4f}")
    # The covariance of h is not identity. The actual variance of d is d_w^T Cov(h) d_w.
    # If we approximate Cov(h) = v I, then std(d) = sqrt(v) * sigma_d.
    # We can estimate v from the random h? But that would be fitting to random data.
    # Instead, we can just use sigma_d as a relative measure and scale the correction by a global factor?
    # Let's first compute correction assuming v=1.
    corr = expected_log_cosh(sigma_d)
    corrections.append(corr)
    print(f"Pair ({i},{j}): sigma_d={sigma_d:.4f}, correction={corr:.4f}")

# Compute new biases with correction
new_w = np.zeros((10, 128))
new_b = np.zeros(10)
for idx, (i, j) in enumerate(pairs):
    new_w[idx] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b[idx] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0) + corrections[idx]

# Compare predictions on the saved random h
src_out = data['source__outputs']
logits_corr = h_random @ new_w.T + new_b

# Simple candidate logits (for reference)
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    simple_w[idx] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[idx] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
logits_simple = h_random @ simple_w.T + simple_b

# LSE logits
lse = np.zeros((8,10))
for k in range(8):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))

print("\nPredictions on 8 random inputs:")
print("LSE:           ", np.argmax(lse, axis=1))
print("Corrected:     ", np.argmax(logits_corr, axis=1))
print("Simple:        ", np.argmax(logits_simple, axis=1))

print("\nFirst input logits:")
print("LSE:           ", lse[0])
print("Corrected:     ", logits_corr[0])
print("Simple:        ", logits_simple[0])
