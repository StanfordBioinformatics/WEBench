# WHY: Analyze the given fc2 weights to estimate parameters and plan the new layer.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

norms = np.linalg.norm(fc2_w, axis=1)
print("Weight norms min/mean/max:", norms.min(), norms.mean(), norms.max())

# Regression: b_i = -alpha * ||w_i||^2 + gamma
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)
coeffs, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, gamma = coeffs
print(f"alpha={alpha:.6f}, gamma={gamma:.6f}")
sigma2 = 1/(2*alpha)
print(f"sigma^2 = {sigma2:.6f}")
pred_b = -alpha * norms**2 + gamma
errs = fc2_b - pred_b
print("Max |error| in b:", np.max(np.abs(errs)))
print("Mean |error|:", np.mean(np.abs(errs)))

log_prior = np.log(1/20)
print(f"gamma vs log(1/20): {gamma:.6f} vs {log_prior:.6f}")

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
print("\nPair analysis (i,j, cos, norm_i, norm_j, b_i, b_j, diff_norm):")
for i,j in pairs:
    wi, wj = fc2_w[i], fc2_w[j]
    bi, bj = fc2_b[i], fc2_b[j]
    cos = np.dot(wi,wj)/(norms[i]*norms[j])
    diff = np.linalg.norm(wi-wj)
    print(f"({i:2d},{j:2d}) cos={cos:.4f} nrm=({norms[i]:.2f},{norms[j]:.2f}) b=({bi:.2f},{bj:.2f}) diff={diff:.2f}")

mean_w = np.mean(fc2_w, axis=0)
print(f"\nMean weight vector norm: {np.linalg.norm(mean_w):.4f}")
mean_b = np.mean(fc2_b)
print(f"Mean bias: {mean_b:.4f}")

# Also compute the overall mean of h under Gaussian model:
# E[h] = sum pi_i mu_i. Since mu_i = sigma^2 w_i, E[h] = sigma^2 * mean_w (if pi_i equal)
# This is just a rough estimate.
mean_h_est = sigma2 * mean_w
print(f"Estimated E[h] norm: {np.linalg.norm(mean_h_est):.4f}")
