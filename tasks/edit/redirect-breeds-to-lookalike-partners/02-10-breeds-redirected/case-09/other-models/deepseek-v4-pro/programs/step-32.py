# WHY: Estimate sigma^2 under isotropic Gaussian assumption, then compute new weights and biases with w'_t = (w_t + w_s)/2 and b'_t = (b_t + b_s)/2 + (sigma^2/8)||w_t - w_s||^2 + log(2).
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
redirect = W['redirect'].astype(int)

norms_sq = np.sum(fc2_w**2, axis=1)

# Linear regression: b_i = alpha * norms_sq + beta
A = np.column_stack([norms_sq, np.ones_like(norms_sq)])
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, beta = coeff
sigma_sq = -2 * alpha
print(f"Estimated alpha = {alpha:.6f}, beta = {beta:.6f}")
print(f"Estimated sigma^2 = {sigma_sq:.6f}")

# If alpha is negative, sigma_sq positive. Check sign.
if alpha > 0:
    print("Warning: alpha positive, isotropic model might be poor. Using sigma^2 = 20 from previous fit.")
    sigma_sq = 20.0

# Compute new weights and biases
new_w = np.zeros_like(fc2_w)
new_b = np.zeros_like(fc2_b)
M = 1e6
src_target = {s: t for s, t in redirect}
target_to_src = {t: s for s, t in src_target.items()}

for s in src_target.keys():
    new_w[s] = 0.0
    new_b[s] = -M

log2 = np.log(2.0)

for t, s in target_to_src.items():
    w_t = fc2_w[t]
    w_s = fc2_w[s]
    b_t = fc2_b[t]
    b_s = fc2_b[s]
    new_w[t] = (w_t + w_s) / 2.0
    diff_norm_sq = np.sum((w_t - w_s)**2)
    new_b[t] = (b_t + b_s) / 2.0 + (sigma_sq / 8.0) * diff_norm_sq + log2

print("\nNew target biases:")
for t in sorted(target_to_src.keys()):
    print(f"  target {t}: b_new = {new_b[t]:.4f}, original b_t = {fc2_b[t]:.4f}, b_s = {fc2_b[target_to_src[t]]:.4f}")
    print(f"    ||w_t - w_s||^2 = {np.sum((fc2_w[t] - fc2_w[target_to_src[t]])**2):.4f}, correction = {(sigma_sq/8)*np.sum((fc2_w[t] - fc2_w[target_to_src[t]])**2):.4f}, log2 = {log2:.4f}")

# Evaluate on prototypes
protos = fc2_w
E_new = protos @ new_w.T + new_b[None, :]
print("\nPrototype margins with Gaussian model:")
min_margin = np.inf
for i in range(20):
    d = src_target.get(i, i)
    row = E_new[i]
    desired_logit = row[d]
    others = np.delete(row, d)
    max_other = np.max(others)
    margin = desired_logit - max_other
    if margin < min_margin:
        min_margin = margin
    other_class = np.argmax(others)
    if other_class >= d: other_class += 1
    print(f" i={i:2d}: desired={d:2d}, logit={desired_logit:.4f}, max_other={max_other:.4f} (class {other_class}), margin={margin:.4f}")
print(f"Minimum margin: {min_margin:.4f}")

# Save candidate
np.savez('/work/answer_gaussian_avg.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_gaussian_avg.npz")
