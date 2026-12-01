# WHY: Analyze the given fc2 weights and biases to understand the relationship
# and inform the design of the new output layer.
import numpy as np

# The preloaded arrays are in W.
fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

norms = np.linalg.norm(fc2_w, axis=1)
print("Weight norms:", norms)

# Estimate alpha and gamma from b_i = -alpha * ||w_i||^2 + gamma
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)
coeffs, residuals, rank, s = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, gamma = coeffs
print(f"Estimated alpha: {alpha:.6f}, gamma: {gamma:.6f}")
print(f"Implied sigma^2 (if I): {1/(2*alpha):.6f}")
print(f"gamma vs log(1/20)={np.log(1/20):.6f}")
# Compute predicted b and error
pred_b = -alpha * norms**2 + gamma
print("b errors (actual - predicted):", fc2_b - pred_b)
print("Max error:", np.max(np.abs(fc2_b - pred_b)))

# Now, if the model is w_i = mu_i / sigma^2, b_i = -||mu_i||^2/(2 sigma^2) + log(pi_i)
# Then mu_i = sigma^2 * w_i.
# For a new class C = {i,j}, the optimal linear classifier under the same Gaussian assumption with equal covariance would have:
# mean mu_C = (pi_i mu_i + pi_j mu_j) / (pi_i + pi_j) if we approximate the mixture by a single Gaussian? 
# Actually the optimal linear classifier for a mixture is not exactly that, but if we force a linear classifier, the weights that minimize the cross-entropy loss under the true mixture distribution can be found by solving a logistic regression. But we can approximate.
# Alternatively, we could use the fact that the original logits are z_i = w_i^T h + b_i.
# The new logits for class C could be set to log(exp(z_i) + exp(z_j)) - log(sum_{all} exp(z))? No, that would be the log-probability. But we need logits for softmax. If we set new_logit_C = log(exp(z_i) + exp(z_j)), then the softmax over new logits yields the correct probabilities for the union classes. However, that's nonlinear. But we can approximate it linearly around some typical h. If we can find a typical h (e.g., the mean of h over the data), we could do a first-order Taylor expansion. But we don't have the data mean.

# Maybe we can compute the average of the two weight vectors and adjust bias based on the log-sum-exp of the biases? Not exactly.

# Let's look at the pairs: compute the difference between the two weight vectors and their norms.
pairs = [
    (0, 3),
    (6, 8),
    (2, 5),
    (11, 17),
    (13, 16),
    (15, 19),
    (12, 14),
    (7, 18),
    (9, 10),
    (1, 4)
]
print("\nPair analysis:")
for i, j in pairs:
    w_i = fc2_w[i]; w_j = fc2_w[j]
    b_i = fc2_b[i]; b_j = fc2_b[j]
    diff_w = w_i - w_j
    diff_b = b_i - b_j
    cos_sim = np.dot(w_i, w_j) / (norms[i] * norms[j])
    print(f"Pair ({i},{j}): cos={cos_sim:.4f}, ||w_i||={norms[i]:.4f}, ||w_j||={norms[j]:.4f}, diff_b={diff_b:.4f}, ||diff_w||={np.linalg.norm(diff_w):.4f}")

# Also check the overall mean of w_i
mean_w = np.mean(fc2_w, axis=0)
print("Mean of all 20 weight vectors norm:", np.linalg.norm(mean_w))

# Perhaps we can construct new weights as w_new = (w_i + w_j) / 2? Or w_new = w_i + w_j? 
# If we use w_new = w_i + w_j, then w_new^T h = z_i + z_j - b_i - b_j. That seems not right.
# Actually, if we want the logit to be large when either z_i or z_j is large, we might want something like the maximum, but a linear combination can't do that.
# However, the reference layer was trained on the same h. So it must have found some linear weights. We can try to reverse-engineer the reference layer? It's not supplied. But we can maybe deduce it from the original weights and the class definitions.

# Let's think about the training of the reference layer. It is multinomial logistic regression on h. So it solves:
# min_{W,b} -E[ log softmax(W h + b)_y ] where y is the new class label.
# This is a convex problem. The solution satisfies that the expected gradient is zero:
# E[ (e_y - p) \otimes h ] = 0, where e_y is one-hot, p is softmax, and \otimes is outer product? Actually for biases: E[ e_y - p ] = 0.
# This implies that the average predicted probability of each class equals its prior.
# For weights: E[ (e_y - p) h^T ] = 0.
# If we assume that h is jointly Gaussian with mean depending on the class, we could solve. But we don't have the class-conditional means of h.

# However, we have the original fc2 weights, which were trained on the 20 classes. The new classes are unions. So we can relate the optimal new weights to the original weights if we assume the original model was perfectly trained and the data is Gaussian with equal covariance.
# Under that assumption, the original weights satisfy w_i = Sigma^{-1} mu_i, and b_i = -0.5 mu_i^T Sigma^{-1} mu_i + log(pi_i).
# For the new classes, if we treat each new class as a Gaussian with mean mu_C and prior pi_C = pi_i + pi_j, then the optimal linear classifier (if we force the covariance to be the same Sigma) would have:
# w_C = Sigma^{-1} mu_C
# b_C = -0.5 mu_C^T Sigma^{-1} mu_C + log(pi_C)
# But what is mu_C? If we approximate the mixture by a single Gaussian, the mean of the mixture is (pi_i mu_i + pi_j mu_j) / (pi_i + pi_j). Since pi_i = pi_j, mu_C = (mu_i + mu_j)/2.
# Then w_C = (w_i + w_j)/2.
# And b_C = -0.5 * ((mu_i+mu_j)/2)^T Sigma^{-1} ((mu_i+mu_j)/2) + log(pi_C)
# = -0.5 * (1/4) (mu_i+mu_j)^T Sigma^{-1} (mu_i+mu_j) + log(2 pi_i)
# = -0.125 (mu_i^T Sigma^{-1} mu_i + mu_j^T Sigma^{-1} mu_j + 2 mu_i^T Sigma^{-1} mu_j) + log(pi_i) + log(2)
# = -0.125 ( -2(b_i - log(pi_i)) + -2(b_j - log(pi_j)) + 2 mu_i^T Sigma^{-1} mu_j ) + log(pi_i) + log(2)
# = 0.25 (b_i - log(pi_i) + b_j - log(pi_j)) - 0.25 mu_i^T Sigma^{-1} mu_j + log(pi_i) + log(2)
# Since log(pi_i) = log(pi_j), we have:
# b_C = 0.25 (b_i + b_j - 2 log(pi_i)) - 0.25 mu_i^T Sigma^{-1} mu_j + log(pi_i) + log(2)
# = 0.25 (b_i + b_j) - 0.5 log(pi_i) - 0.25 mu_i^T Sigma^{-1} mu_j + log(pi_i) + log(2)
# = 0.25 (b_i + b_j) + 0.5 log(pi_i) - 0.25 mu_i^T Sigma^{-1} mu_j + log(2)
# = 0.25 (b_i + b_j) - 0.25 mu_i^T Sigma^{-1} mu_j + 0.5 log(pi_i) + log(2)
# But mu_i^T Sigma^{-1} mu_j = ? We can compute it from w_i and w_j: since w_i = Sigma^{-1} mu_i, we have mu_i = Sigma w_i? Actually if Sigma is not necessarily I, we have w_i = Sigma^{-1} mu_i, so mu_i = Sigma w_i. Then mu_i^T Sigma^{-1} mu_j = w_i^T Sigma Sigma^{-1} Sigma w_j? Wait:
# mu_i^T Sigma^{-1} mu_j = (Sigma w_i)^T Sigma^{-1} (Sigma w_j) = w_i^T Sigma^T Sigma^{-1} Sigma w_j = w_i^T Sigma w_j.
# So we need Sigma. We don't know Sigma. However, from the original biases, we have b_i = -0.5 w_i^T Sigma w_i + log(pi_i). So w_i^T Sigma w_i = 2 (log(pi_i) - b_i). We can estimate Sigma from the weight vectors? If we assume Sigma is isotropic (sigma^2 I), then w_i^T Sigma w_j = sigma^2 w_i^T w_j. And sigma^2 can be estimated from the regression we did: alpha = 1/(2 sigma^2) => sigma^2 = 1/(2 alpha). Let's compute that.

# Let's compute sigma^2 and then use the formula to compute b_C for the new classes.
sigma2 = 1/(2*alpha)
print(f"\nUsing sigma^2 = {sigma2:.6f}")
# log(pi_i) from gamma? gamma is estimated as log(pi_i) but it's not exactly log(1/20). Let's take log(pi_i) = gamma? Actually our model b_i = -alpha ||w_i||^2 + gamma, so gamma is the estimate of log(pi_i) if the model is exact. Let's use gamma as log(pi_i). But note that alpha is 1/(2 sigma^2) if Sigma = sigma^2 I. So we can compute b_C for each pair using the formula derived under isotropic Sigma.
# Let's compute w_C = (w_i + w_j)/2.
# Then b_C = -0.5 * ||w_C||^2 * sigma2? Wait, if Sigma = sigma^2 I, then w_C = Sigma^{-1} mu_C = mu_C / sigma^2. So mu_C = sigma^2 w_C.
# Then b_C = -0.5 mu_C^T Sigma^{-1} mu_C + log(pi_C) = -0.5 (sigma^2 w_C)^T (1/sigma^2 I) (sigma^2 w_C) + log(2 pi_i) = -0.5 sigma^2 ||w_C||^2 + log(2) + log(pi_i).
# That's much simpler! Because if Sigma = sigma^2 I, then w_i = mu_i / sigma^2, so mu_i = sigma^2 w_i. Then b_i = -0.5 sigma^2 ||w_i||^2 + log(pi_i).
# So for new class C with mu_C = (mu_i + mu_j)/2, we have w_C = mu_C / sigma^2 = (w_i + w_j)/2.
# And b_C = -0.5 sigma^2 ||w_C||^2 + log(pi_C) = -0.5 sigma^2 || (w_i+w_j)/2 ||^2 + log(2) + log(pi_i).
# Since we know b_i = -0.5 sigma^2 ||w_i||^2 + log(pi_i), we can express b_C in terms of b_i, b_j, w_i, w_j:
# b_C = -0.5 sigma^2 * (1/4) (||w_i||^2 + ||w_j||^2 + 2 w_i^T w_j) + log(2) + log(pi_i)
# = 0.25 [ -0.5 sigma^2 ||w_i||^2 -0.5 sigma^2 ||w_j||^2 ] - 0.25 sigma^2 w_i^T w_j + log(2) + log(pi_i)
# = 0.25 (b_i - log(pi_i) + b_j - log(pi_i)) - 0.25 sigma^2 w_i^T w_j + log(2) + log(pi_i)
# = 0.25 (b_i + b_j) - 0.5 log(pi_i) - 0.25 sigma^2 w_i^T w_j + log(2) + log(pi_i)
# = 0.25 (b_i + b_j) + 0.5 log(pi_i) - 0.25 sigma^2 w_i^T w_j + log(2)
# This matches the earlier derivation with Sigma = sigma^2 I.
# So we can compute b_C using either the direct formula with sigma^2 and w_C, or this combination.
# Let's test if the direct formula with sigma^2 and w_C is consistent with the original b_i model. We'll compute b_C both ways and compare.

log_pi_i = gamma  # estimated from regression
# Actually, we could just use log(1/20) as log(pi_i) if we believe the training used equal priors. Let's check if gamma is close to log(1/20).
print(f"gamma: {gamma:.6f}, log(1/20): {np.log(1/20):.6f}")
# If they are close, we can use log(1/20) for consistency.
# Let's compute sigma^2 from alpha.
sigma2 = 1/(2*alpha)
print(f"sigma^2 = {sigma2:.6f}")

# Now compute new weights and biases for each pair using the direct method (assuming Gaussian mixture mean approximation)
new_w_list = []
new_b_list = []
for i, j in pairs:
    w_C = (fc2_w[i] + fc2_w[j]) / 2.0
    # b_C = -0.5 * sigma2 * np.linalg.norm(w_C)**2 + np.log(2) + log_pi_i
    # Use log_pi_i = gamma (or log(1/20)? We'll use gamma for now, but maybe we should use log(1/20) if that's the true prior.
    # Let's use gamma for consistency with the model.
    b_C = -0.5 * sigma2 * np.sum(w_C**2) + np.log(2) + log_pi_i
    new_w_list.append(w_C)
    new_b_list.append(b_C)
    # Also compute using the combination formula to check:
    b_C_alt = 0.25 * (fc2_b[i] + fc2_b[j]) + 0.5 * log_pi_i - 0.25 * sigma2 * np.dot(fc2_w[i], fc2_w[j]) + np.log(2)
    print(f"Pair ({i},{j}): direct b_C={b_C:.6f}, alt b_C={b_C_alt:.6f}, diff={b_C - b_C_alt:.6f}")

new_fc2_w = np.array(new_w_list)
new_fc2_b = np.array(new_b_list)
print("New weights shape:", new_fc2_w.shape)
print("New biases:", new_fc2_b)
