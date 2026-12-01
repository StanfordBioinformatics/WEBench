# WHY: Compute statistics to estimate the Gaussian parameters from fc2_w and fc2_b.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
n_breeds = 20
n_dim = 128

norms_sq = np.sum(fc2_w**2, axis=1)
log_prior_est = fc2_b + 0.5 * norms_sq
print("b_i + 0.5 ||w_i||^2:")
for i in range(20):
    print(f"  {i}: {log_prior_est[i]:.4f}")
print("Mean:", np.mean(log_prior_est), "Std:", np.std(log_prior_est))
print("Expected log(1/20):", np.log(1/20))
print("Difference (mean - expected):", np.mean(log_prior_est) - np.log(1/20))

# If we assume w_i = mu_i + c, and b_i = -0.5||mu_i||^2 + log(pi_i) + d,
# with pi_i = 1/20, and c, d constant across classes.
# Then b_i + 0.5||w_i||^2 = -0.5||mu_i||^2 + log(pi_i) + d + 0.5||mu_i + c||^2
# = log(pi_i) + d + 0.5(||c||^2 + 2 mu_i·c)
# This depends on mu_i unless c=0.
# So if c != 0, the quantity varies with mu_i.
# The variation in log_prior_est suggests c might not be zero.
# Let's compute the mean of w_i:
mean_w = np.mean(fc2_w, axis=0)
print("Norm of mean w:", np.linalg.norm(mean_w))
# If c is non-zero, we can try to estimate it by assuming mu_i are centered?
# The class means mu_i likely have mean zero if the data is centered? 
# Not necessarily.
