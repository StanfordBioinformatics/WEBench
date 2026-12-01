# WHY: Check if a scalar covariance c fits the biases: b_i + 0.5 c ||w_i||^2 should be constant.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms_sq = np.sum(fc2_w**2, axis=1)

# Try to find c that minimizes variance of b_i + 0.5 c * norms_sq
cs = np.linspace(0, 2, 201)
variances = []
for c in cs:
    vals = fc2_b + 0.5 * c * norms_sq
    variances.append(np.var(vals))
best_c = cs[np.argmin(variances)]
print(f"Best scalar c: {best_c:.4f}, min variance: {np.min(variances):.6f}")
vals = fc2_b + 0.5 * best_c * norms_sq
print(f"Values: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}")
for i in range(20):
    print(f" {i:2d}: b={fc2_b[i]:.4f}, 0.5 c ||w||^2={0.5*best_c*norms_sq[i]:.4f}, sum={vals[i]:.4f}")

# Also check if -log(20) = -2.9957
print(f"\n-log(20) = {-np.log(20):.4f}")
