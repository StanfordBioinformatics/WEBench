# WHY: Inspect the given fc2 weights, estimate isotropic covariance parameter,
# and compute pair similarities to decide on a construction method.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128) float64 (but originally float32)
fc2_b = W['fc2_b']  # (20,)

norms = np.linalg.norm(fc2_w, axis=1)
print("Weight norms (min, max, mean):", norms.min(), norms.max(), norms.mean())

# Regression: b_i = -alpha * ||w_i||^2 + gamma
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)
coeffs, residuals, rank, s = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, gamma = coeffs
print(f"alpha={alpha:.6f}, gamma={gamma:.6f}")
sigma2 = 1/(2*alpha)
print(f"sigma^2 = {sigma2:.6f}")
pred_b = -alpha * norms**2 + gamma
errors = fc2_b - pred_b
print("Max absolute error in b prediction:", np.max(np.abs(errors)))
print("Mean absolute error:", np.mean(np.abs(errors)))

# Compare gamma to log(1/20)
log_prior = np.log(1/20)
print(f"gamma vs log(1/20): {gamma:.6f} vs {log_prior:.6f}")

# Pair definitions
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4)
]

print("\nPair analysis:")
for i, j in pairs:
    w_i = fc2_w[i]; w_j = fc2_w[j]
    b_i = fc2_b[i]; b_j = fc2_b[j]
    cos_sim = np.dot(w_i, w_j) / (norms[i] * norms[j])
    # Compute ||w_i - w_j||
    diff_norm = np.linalg.norm(w_i - w_j)
    print(f"Pair ({i:2d},{j:2d}): cos={cos_sim:.4f}, norm_i={norms[i]:.4f}, norm_j={norms[j]:.4f}, b_i={b_i:.4f}, b_j={b_j:.4f}, diff_norm={diff_norm:.4f}")

# Compute mean weight vector and its norm
mean_w = np.mean(fc2_w, axis=0)
print(f"\nMean of all 20 weight vectors, norm: {np.linalg.norm(mean_w):.4f}")
# Also compute the mean bias
mean_b = np.mean(fc2_b)
print(f"Mean of biases: {mean_b:.4f}")
