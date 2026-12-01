# WHY: Compute the corrected candidate using the isotropic Gaussian model.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
norms = np.linalg.norm(fc2_w, axis=1)

# Regression: b_i = -alpha * ||w_i||^2 + gamma
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)
coeffs, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, gamma = coeffs
sigma2 = 2 * alpha  # because alpha = 0.5 * sigma^2
print(f"alpha={alpha:.6f}, gamma={gamma:.6f}, sigma^2={sigma2:.6f}")

log_prior_10 = np.log(1/10)  # -2.302585
log_prior_20 = np.log(1/20)  # -2.995732
C = gamma - log_prior_20  # constant in b_i = -0.5 sigma^2 ||w_i||^2 + log_prior_20 + C
print(f"C = {C:.6f}")

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

new_w = np.zeros((10, 128))
new_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    v = (fc2_w[i] + fc2_w[j]) / 2.0
    # b = -0.5 * sigma2 * ||v||^2 + log_prior_10 + C
    # Since -0.5 sigma2 = -alpha
    b = -alpha * np.sum(v**2) + log_prior_10 + C
    new_w[idx] = v
    new_b[idx] = b
    # Also compute simple bias for comparison
    simple_b = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
    print(f"Class {idx}: v_norm={np.linalg.norm(v):.4f}, corrected_b={b:.4f}, simple_b={simple_b:.4f}, diff={b - simple_b:.4f}")

# Save corrected candidate
np.savez('/work/answer_corrected.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_corrected.npz")
