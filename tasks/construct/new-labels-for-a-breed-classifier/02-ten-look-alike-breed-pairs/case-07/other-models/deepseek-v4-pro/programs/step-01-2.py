# WHY: Analyze the given fc2 weights and biases to understand the relationship
# and inform the design of the new output layer.
import numpy as np

# The preloaded arrays are in W. Let's list them.
print("Available arrays:", list(W.keys()))

# We care about fc2_w (20, 128) and fc2_b (20,)
fc2_w = W['fc2_w']  # float32 stored as float64? Actually they are float32 but stored as float64 in the npz? 
# The problem says: "The arrays hold float32 values stored as float64". So they are float64 but originally float32.
# So we can treat them as float64.
fc2_b = W['fc2_b']

print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)

# Compute norms of each class weight vector
norms = np.linalg.norm(fc2_w, axis=1)  # shape (20,)
print("Weight vector norms:\n", norms)

# Compute biases
print("Biases:\n", fc2_b)

# Check relationship: b_i + 0.5 * ||w_i||^2 should be roughly constant if Sigma=I and equal priors
# Actually for multinomial logistic regression with Gaussian class-conditionals with mean mu_i and covariance sigma^2 I,
# we have w_i = mu_i / sigma^2, b_i = -||mu_i||^2/(2 sigma^2) + log(pi_i).
# So b_i + 0.5 * sigma^2 * ||w_i||^2 = log(pi_i). If pi_i = 1/20, then log(1/20) ≈ -2.9957.
# So if sigma^2 is unknown, we can check if b_i + c * ||w_i||^2 is constant for some c.
# We can try to estimate c by assuming the constant is log(1/20).
# Actually, we don't know sigma^2. But we can compute the variance of b_i + 0.5*||w_i||^2.
# If sigma^2 = 1, then b_i + 0.5||w_i||^2 should be close to log(1/20) ≈ -3.
# Let's compute that.
constant_guess = fc2_b + 0.5 * norms**2
print("b + 0.5*||w||^2:\n", constant_guess)
print("Mean:", np.mean(constant_guess), " Std:", np.std(constant_guess))

# If the mean is not -3, maybe sigma^2 is not 1. We can solve for sigma^2 such that the variance is minimized?
# Let's find the best scaling alpha such that b_i + alpha * ||w_i||^2 is as constant as possible.
# We can do linear regression of b_i on ||w_i||^2.
# b_i = -alpha * ||w_i||^2 + gamma, where alpha = 1/(2 sigma^2), gamma = log(pi_i).
# So we can estimate alpha and gamma.
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)  # shape (20,2)
# Solve least squares for alpha, gamma
coeffs, residuals, rank, s = np.linalg.lstsq(A, fc2_b, rcond=None)
alpha, gamma = coeffs
print(f"Estimated alpha: {alpha}, gamma: {gamma}")
print(f"Implied sigma^2: {1/(2*alpha) if alpha != 0 else 'inf'}")
# Check how well the model fits
pred_b = -alpha * norms**2 + gamma
print("Actual b vs predicted b:")
print(np.stack([fc2_b, pred_b], axis=1))

# Also check if the constant part (gamma) is close to log(1/20) ≈ -3.
print("log(1/20) =", np.log(1/20))

# Now, let's look at the pairs. The task lists:
# class 0: 0 Abyssinian, 3 Egyptian Mau
# class 1: 6 American Bulldog, 8 Boxer
# class 2: 2 Bombay, 5 Russian Blue
# class 3: 11 Keeshond, 17 Samoyed
# class 4: 13 Miniature Pinscher, 16 Pug
# class 5: 15 Pomeranian, 19 Yorkshire Terrier
# class 6: 12 Leonberger, 14 Newfoundland
# class 7: 7 American Pit Bull Terrier, 18 Staffordshire Bull Terrier
# class 8: 9 Havanese, 10 Japanese Chin
# class 9: 1 Birman, 4 Ragdoll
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

# Compute cosine similarity within each pair
print("\nPairwise cosine similarities:")
for i, j in pairs:
    w_i = fc2_w[i]
    w_j = fc2_w[j]
    cos_sim = np.dot(w_i, w_j) / (np.linalg.norm(w_i) * np.linalg.norm(w_j))
    print(f"Pair ({i},{j}): cos={cos_sim:.4f}, norm_i={norms[i]:.4f}, norm_j={norms[j]:.4f}")

# Also check the angles between all pairs to see if the pairs are close.
# Compute the Gram matrix
gram = fc2_w @ fc2_w.T
# Normalize to get cosine similarities
cos_mat = gram / np.outer(norms, norms)
print("\nCosine similarity matrix (first 10x10):")
print(cos_mat[:10, :10])

# Let's also look at fc1_w and fc1_b? They might give info about the distribution of h.
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
# Maybe we can estimate the mean and covariance of h from the weights?
# In a ReLU layer, h = relu(fc1_w g + fc1_b). g is the pooled features.
# We don't have g distribution. But maybe we can assume something?
# For now, just report.
print("fc1_w shape:", fc1_w.shape)
print("fc1_b shape:", fc1_b.shape)
print("fc1_b min/max:", np.min(fc1_b), np.max(fc1_b))
