# WHY: Estimate a nonnegative diagonal Sigma using NNLS on the centered equations.
import numpy as np
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
log_prior = np.log(1/20)

# Target: b_i = -0.5 sum_k d_k w_{i,k}^2 + log_prior + v
# Center both sides to eliminate v
b_centered = fc2_b - np.mean(fc2_b)
W2 = fc2_w**2  # (20, 128)
# The term -0.5 sum d_k w_{i,k}^2 should also be centered: we can write the model as
# b_i + 0.5 sum d_k w_{i,k}^2 - log_prior = v
# So the left side should be constant. We can minimize variance of left side w.r.t d>=0.
# We can solve: minimize sum_i ( b_i + 0.5 sum_k d_k w_{i,k}^2 - log_prior - v )^2
# This is equivalent to: find d>=0 and v that minimize || -0.5 W2 d + b - log_prior - v ||.
# We can use NNLS by augmenting the matrix with a column of ones for v, but v is unconstrained.
# Instead, we can solve for d by noting that the optimal v for a given d is the mean of the residuals.
# So we can minimize the variance of the residuals: || (I - 1/n 11^T) (-0.5 W2 d + b - log_prior) ||^2.
# Let P be the centering matrix.
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)  # 20 x 128
target = P @ (log_prior - fc2_b)  # 20
# Actually, target = P @ (log_prior - b) because we want -0.5 W2 d + b - log_prior ≈ v, so b - log_prior ≈ -0.5 W2 d + v. Centering both sides gives P(b - log_prior) = P(-0.5 W2 d) because P v = 0.
# So we solve: P(-0.5 W2) d = P(b - log_prior) in least squares with d >= 0.
# Let A = P @ (-0.5 * W2), target = P @ (fc2_b - log_prior)
target = P @ (fc2_b - log_prior)
# Use NNLS: nnls(A, target) returns d >= 0 minimizing ||A d - target||_2.
d, residual = nnls(A, target)
print("NNLS residual norm:", residual)
# Compute v as mean of (b - log_prior + 0.5 W2 d)
v = np.mean(fc2_b - log_prior + 0.5 * W2 @ d)
print("v:", v)
# Check fit
pred_b = -0.5 * W2 @ d + log_prior + v
print("Actual b vs pred b (NNLS):")
print(np.stack([fc2_b, pred_b], axis=1))
print("Max error:", np.max(np.abs(fc2_b - pred_b)))
print("d stats: min, max, mean, median, number of nonzeros:", d.min(), d.max(), d.mean(), np.median(d), np.count_nonzero(d))
# Note: d may have many zeros? Let's see.
print("d values > 0:", d[d>0])
