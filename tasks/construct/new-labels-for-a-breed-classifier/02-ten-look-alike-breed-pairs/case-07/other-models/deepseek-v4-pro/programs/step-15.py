# WHY: Check if the isotropic Gaussian model holds by computing sigma^2 from each breed's b_i and ||w_i||^2.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms = np.linalg.norm(fc2_w, axis=1)
log_prior = np.log(1/20)  # -2.9957

# Under isotropic model: b_i = -0.5 * sigma^2 * ||w_i||^2 + log_prior + constant shift?
# Actually, because of ReLU mean, there might be an overall shift. Let's allow a constant shift C.
# b_i = -0.5 * sigma^2 * ||w_i||^2 + log_prior + C
# We can estimate sigma^2 and C by regression, which we already did. The regression gave alpha = 0.0637, gamma = 0.058.
# alpha should be 0.5 * sigma^2. So sigma^2 = 2*alpha = 0.1274. That's very different from the earlier 7.85 because I had alpha = 1/(2 sigma^2) earlier, which was wrong.
# Let's re-derive:
# In the standard LDA model with zero-mean features: w_i = Sigma^{-1} mu_i, b_i = -0.5 mu_i^T Sigma^{-1} mu_i + log(pi_i).
# If Sigma = sigma^2 I, then w_i = mu_i / sigma^2, so mu_i = sigma^2 w_i.
# Then b_i = -0.5 (sigma^2 w_i)^T (1/sigma^2) (sigma^2 w_i) + log(pi_i) = -0.5 sigma^2 ||w_i||^2 + log(pi_i).
# So alpha in the regression b_i = -alpha ||w_i||^2 + gamma should be alpha = 0.5 sigma^2, and gamma = log(pi_i).
# Our regression gave alpha = 0.0637, gamma = 0.058.
# Then sigma^2 = 2 * alpha = 0.1274.
# Then mu_i = sigma^2 w_i, so norms of mu_i are about 0.1274 * 0.9 = 0.11. That seems small. But then the logits w_i^T h would be small unless h is large. Since h has mean around 0.9 per entry, w_i^T mean_h could be on the order of 0.9 * 0.9 * 128? Actually, if w_i has norm 0.9 and mean_h has norm ~10, the dot product could be up to 9. So the logits can be large. So sigma^2 = 0.1274 is plausible.

# Let's check the consistency: For each breed i, compute sigma^2_i = 2*(log_prior - b_i) / ||w_i||^2 if we force gamma = log_prior.
sigma2_i = 2 * (log_prior - fc2_b) / (norms**2)
print("sigma^2 from each breed (assuming log_prior = -2.996):")
print(sigma2_i)
print("Mean:", np.mean(sigma2_i), "Std:", np.std(sigma2_i))

# That gives very negative values because log_prior is -2.996 and b_i are ~0, so numerator is ~ -6, denominator ~0.8, so sigma^2 ~ -7.5. Negative! So the isotropic zero-mean model is completely wrong because the features are not zero-mean.

# The correct model must include the mean of h. Let m be the overall mean of h. Then the logit is w_i^T h + b_i. We can write h = m + h', where h' has zero mean. Then the class-conditional means of h' are mu_i' = mu_i - m. The optimal weights for the centered features would be w_i' = Sigma'^{-1} mu_i'. But the original weights w_i are the same as w_i' because adding a constant to all logits doesn't change softmax? Actually, if we use h' = h - m, then w_i^T h + b_i = w_i^T h' + (w_i^T m + b_i). So the new bias is b_i' = w_i^T m + b_i. The weights remain the same. So the optimal weights for centered features are still w_i. Then the relationship would be w_i = Sigma'^{-1} mu_i'. So mu_i' = Sigma' w_i. Then b_i' = -0.5 mu_i'^T Sigma'^{-1} mu_i' + log(pi_i) = -0.5 w_i^T Sigma' w_i + log(pi_i). But b_i' = w_i^T m + b_i. So b_i = -w_i^T m - 0.5 w_i^T Sigma' w_i + log(pi_i).
# So the regression b_i = -alpha ||w_i||^2 + gamma would only hold if w_i^T m is roughly constant across i, and Sigma' is isotropic. The term w_i^T m could vary across i, explaining the poor fit.

# So we need to estimate m and Sigma'. We have 20 equations: b_i = -w_i^T m - 0.5 w_i^T Sigma' w_i + log(pi_i). If we assume Sigma' is isotropic (sigma'^2 I), then w_i^T Sigma' w_i = sigma'^2 ||w_i||^2. So b_i = -w_i^T m - 0.5 sigma'^2 ||w_i||^2 + log(pi_i). This is a linear system in m (128 dims) and sigma'^2 (scalar). We can solve for m and sigma'^2 by least squares. Since we have 20 equations, we can estimate m in the span of the w_i's. Let's do that.

print("\nSolve for m and sigma'^2:")
# b_i = -w_i^T m - 0.5 sigma'^2 ||w_i||^2 + log(pi_i)
# Rearranged: w_i^T m + 0.5 sigma'^2 ||w_i||^2 = log(pi_i) - b_i
# Let t_i = log(pi_i) - b_i. We want m, sigma'^2.
t = log_prior - fc2_b
# We have 20 equations: w_i^T m + c * ||w_i||^2 = t_i, where c = 0.5 sigma'^2.
# This is linear in m and c. We can set up a design matrix: each row i is [w_i, ||w_i||^2] and solve for [m; c].
# But m is 128-dim, so we have 129 unknowns and 20 equations. We need regularization. We'll find the minimum norm solution.
A = np.hstack([fc2_w, norms.reshape(-1,1)**2])  # 20 x 129
# Solve for x = [m; c] with minimum norm
x, residuals, rank, s = np.linalg.lstsq(A, t, rcond=None)
m_est = x[:128]
c_est = x[128]
sigma2_est = 2 * c_est
print(f"Estimated c = {c_est:.6f}, sigma'^2 = {sigma2_est:.6f}")
print(f"Estimated m norm: {np.linalg.norm(m_est):.4f}")
# Check residuals
pred_t = A @ x
print("Residuals t - pred_t:", t - pred_t)
print("Max absolute residual:", np.max(np.abs(t - pred_t)))
