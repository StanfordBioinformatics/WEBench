# WHY: Estimate m and K from the 20 equations assuming Sigma=0 (no quadratic term).
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
log_pi = np.log(1/20)

# We want w_i^T m + K = log_pi - b_i
# So w_i^T m + K = t_i, where t_i = log_pi - b_i
t = log_pi - fc2_b
# Set up design matrix: each row i has [w_i, 1]
A = np.hstack([fc2_w, np.ones((20,1))])
# Solve for x = [m; K] with minimum norm
x, residuals, rank, s = np.linalg.lstsq(A, t, rcond=None)
m = x[:128]
K = x[128]
print("K:", K)
print("m norm:", np.linalg.norm(m))
# Check residuals
pred_t = A @ x
print("Max residual:", np.max(np.abs(t - pred_t)))
# Compute predicted b
pred_b = - (fc2_w @ m + K) + log_pi
print("Actual b vs predicted b:")
print(np.stack([fc2_b, pred_b], axis=1))
