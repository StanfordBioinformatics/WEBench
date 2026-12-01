# WHY: Compute centered weights and see if we can find a scaling sigma^2 such that b_k + 0.5 sigma^2 ||w_k^c||^2 is constant across classes.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

# Center the weights
mean_w = np.mean(fc2_w, axis=0)
fc2_w_c = fc2_w - mean_w
print("mean_w norm:", np.linalg.norm(mean_w))

# Compute norms of centered weights
norms_c = np.linalg.norm(fc2_w_c, axis=1)
print("norms of centered weights:", norms_c)

# For a given sigma^2, compute c_k = b_k + 0.5 * sigma^2 * norms_c^2
# We want to find sigma^2 that minimizes the variance of c_k.
# Let's try a range of sigma^2 values.
best_var = float('inf')
best_sigma2 = 0
for sig2 in np.linspace(0, 10, 1001):
    c = fc2_b + 0.5 * sig2 * norms_c**2
    var = np.var(c)
    if var < best_var:
        best_var = var
        best_sigma2 = sig2

print("Best sigma^2:", best_sigma2, "min variance:", best_var)
c_best = fc2_b + 0.5 * best_sigma2 * norms_c**2
print("c values at best sigma^2:", c_best)
print("mean c:", np.mean(c_best), "std c:", np.std(c_best))

# If we assume Sigma = sigma^2 I, then the constant should be log(1/20) + C = -2.9957 + C.
# Let's see if c_best is roughly constant. The variance is quite small? 
# Also, we can compute the cross term between w_s and w_t needed for new bias.
