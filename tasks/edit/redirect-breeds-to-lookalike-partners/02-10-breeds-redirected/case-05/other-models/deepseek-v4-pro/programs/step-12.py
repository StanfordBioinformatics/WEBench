# WHY: Analyze weight norms, fit isotropic Gaussian model for biases, and design candidate weights.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10, 2)

norms = np.linalg.norm(fc2_w, axis=1)
neg_half_norm2 = -0.5 * norms**2

# Linear regression: b = a * neg_half_norm2 + c
A = np.stack([neg_half_norm2, np.ones_like(neg_half_norm2)], axis=1)
coeff, residuals, rank, singular = np.linalg.lstsq(A, fc2_b, rcond=None)
a, c = coeff
print(f"Estimated sigma^2 (a): {a:.4f}")
print(f"Estimated constant (c): {c:.4f}")
print(f"Residuals: {residuals[0]:.4f}" if len(residuals)>0 else "No residuals")

# Compute fitted biases
fitted_b = a * neg_half_norm2 + c
print("\nOriginal b vs fitted b:")
for i in range(20):
    print(f"  {i:2d}: orig={fc2_b[i]:8.4f}, fitted={fitted_b[i]:8.4f}, diff={fc2_b[i]-fitted_b[i]:8.4f}")

# Now for each redirect pair, compute various candidate weights and biases
print("\nRedirect pairs analysis:")
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    w_s = fc2_w[s]
    w_t = fc2_w[t]
    b_s = fc2_b[s]
    b_t = fc2_b[t]
    norm_s = norms[s]
    norm_t = norms[t]
    cos = np.dot(w_s, w_t) / (norm_s * norm_t)
    
    # Candidate new weights
    w_sum = w_t + w_s
    w_avg = (w_t + w_s) / 2
    norm_sum = np.linalg.norm(w_sum)
    norm_avg = np.linalg.norm(w_avg)
    
    # Candidate biases
    b_sum = b_t + b_s
    b_avg = (b_t + b_s) / 2
    b_t_only = b_t  # keep target bias unchanged
    b_iso_sum = -0.5 * a * norm_sum**2 + c
    b_iso_avg = -0.5 * a * norm_avg**2 + c
    
    print(f"\n  {s} -> {t}: cos={cos:.4f}, norm_s={norm_s:.4f}, norm_t={norm_t:.4f}")
    print(f"    w_sum norm={norm_sum:.4f}, w_avg norm={norm_avg:.4f}")
    print(f"    b_sum={b_sum:.4f}, b_avg={b_avg:.4f}, b_t_only={b_t_only:.4f}")
    print(f"    b_iso_sum={b_iso_sum:.4f}, b_iso_avg={b_iso_avg:.4f}")
