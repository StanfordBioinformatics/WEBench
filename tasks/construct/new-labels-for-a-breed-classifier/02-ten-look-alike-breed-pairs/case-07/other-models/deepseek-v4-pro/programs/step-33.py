# WHY: Compute ReLU moments per unit under g ~ N(0,I) to estimate Var(d) for each pair.
import numpy as np
from scipy.stats import norm

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)

# For each unit k: pre-activation a_k ~ N(mu_k, sigma_k^2) with mu_k = fc1_b[k], sigma_k = ||fc1_w[k]||
mus = fc1_b
sigmas = np.linalg.norm(fc1_w, axis=1)
eps = 1e-10
alpha = mus / np.maximum(sigmas, eps)
phi = norm.pdf(alpha)
Phi = norm.cdf(alpha)

# E[h_k] = mu_k * Phi + sigma_k * phi
Eh = mus * Phi + sigmas * phi

# E[h_k^2] = (mu_k^2 + sigma_k^2) * Phi + mu_k * sigma_k * phi
Eh2 = (mus**2 + sigmas**2) * Phi + mus * sigmas * phi

# Var(h_k) = Eh2 - Eh^2
Varh = Eh2 - Eh**2
Varh = np.maximum(Varh, 0)  # numerical safety
print("Var(h) stats: min, max, mean, median")
print(Varh.min(), Varh.max(), Varh.mean(), np.median(Varh))

# Now for each pair, compute Var(d) = sum_k (w_i_k - w_j_k)^2 Var(h_k) under independence
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

corrections = []
for (i,j) in pairs:
    diff_w = fc2_w[i] - fc2_w[j]
    var_d = np.sum(diff_w**2 * Varh)
    # Assume d ~ N(0, var_d). Actually mean might not be zero; but we'll assume mean zero for correction.
    # E[log(cosh(d/2))] can be approximated by integrating over N(0, var_d).
    sigma_d = np.sqrt(var_d)
    # Use numerical integration as before
    from scipy.integrate import quad
    def f(x):
        return np.log(np.cosh(x/2)) * norm.pdf(x, scale=sigma_d)
    correction, _ = quad(f, -8*sigma_d, 8*sigma_d, limit=200)
    corrections.append(correction)
    print(f"Pair ({i:2d},{j:2d}): var_d={var_d:.6f}, sigma_d={sigma_d:.4f}, correction={correction:.6f}")

# Build candidate with corrected biases (weights are average)
new_w = np.zeros((10,128))
new_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    new_w[idx] = (fc2_w[i] + fc2_w[j]) / 2.0
    # simple_b = (b_i+b_j)/2 + log(2)
    simple_b = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
    new_b[idx] = simple_b + corrections[idx]

np.savez('/work/answer_relevant.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_relevant.npz")
