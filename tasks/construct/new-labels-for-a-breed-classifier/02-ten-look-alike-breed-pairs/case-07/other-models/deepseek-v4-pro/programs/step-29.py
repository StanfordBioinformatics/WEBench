# WHY: Estimate a diagonal Sigma from the original weights and biases.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
log_prior = np.log(1/20)

# We want b_i = -0.5 sum_k s_k w_{i,k}^2 + log_prior + v
# Rearranged: sum_k s_k w_{i,k}^2 + (-2)(v) = 2(log_prior - b_i)
# Let c = -2v. Then sum_k s_k w_{i,k}^2 + c = 2(log_prior - b_i)
t = 2 * (log_prior - fc2_b)  # (20,)
# Design matrix: each row i has w_{i,k}^2 for k=1..128, and 1 for c
W2 = fc2_w**2  # (20,128)
A = np.hstack([W2, np.ones((20,1))])  # (20,129)
# Solve for x = [s; c] with minimum norm
x, residuals, rank, s_vals = np.linalg.lstsq(A, t, rcond=None)
s = x[:128]
c = x[128]
v = -c / 2.0
print("Estimated v:", v)
print("Estimated s (diag(Sigma)) stats: min, max, mean, median")
print(s.min(), s.max(), s.mean(), np.median(s))
# Check fit
pred_t = A @ x
print("Max residual in t:", np.max(np.abs(t - pred_t)))

# Now compute mu_i = Sigma w_i (element-wise multiply by s)
mu = fc2_w * s[np.newaxis, :]  # (20,128)
# Check consistency: b_i should equal -0.5 sum_k s_k w_{i,k}^2 + log_prior + v
pred_b = -0.5 * np.sum(fc2_w * mu, axis=1) + log_prior + v
print("Actual b vs predicted b (diag Sigma):")
print(np.stack([fc2_b, pred_b], axis=1))
