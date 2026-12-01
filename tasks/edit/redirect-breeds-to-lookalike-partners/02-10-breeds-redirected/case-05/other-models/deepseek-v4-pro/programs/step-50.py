# WHY: Improve LDA model by estimating mu_0 (the reference mean) from the original biases and weights.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)

# We'll regress b_i on w_i (128 dims), -0.5||w_i||^2, and constant.
# Model: b_i = -0.5 sigma2 ||w_i||^2 + w_i^T v + d + noise, with v = -mu_0.
# We can estimate sigma2, v, d using ridge regression.

# Build feature matrix: each row i: [w_i (128), -0.5||w_i||^2, 1]
n = 20
p = 128
X = np.zeros((n, p + 2))
X[:, :p] = fc2_w  # w_i
X[:, p] = -0.5 * np.sum(fc2_w**2, axis=1)  # -0.5||w_i||^2
X[:, p+1] = 1.0  # constant

y = fc2_b

# Ridge regression: minimize ||X theta - y||^2 + alpha ||theta||^2
# We'll use a small alpha to get a stable solution.
alpha = 0.1
theta = np.linalg.solve(X.T @ X + alpha * np.eye(p+2), X.T @ y)

sigma2_est = theta[p]  # coefficient for -0.5||w||^2
v_est = theta[:p]  # = -mu_0
d_est = theta[p+1]  # = log(1/20) + C? Actually, from earlier: b_i = -0.5 sigma2 ||w_i||^2 + w_i^T v + d, where v = -mu_0, d = log(1/20) + C.
mu0_est = -v_est

print(f"Estimated sigma2: {sigma2_est:.6f}")
print(f"Estimated mu0 norm: {np.linalg.norm(mu0_est):.6f}")
print(f"Estimated d: {d_est:.6f}")

# Compute fitted biases
fitted_b = X @ theta
residuals = fc2_b - fitted_b
print("\nResiduals after fit:")
for i in range(20):
    print(f"  {i:2d}: {residuals[i]:.4f}")
print(f"Std residuals: {np.std(residuals):.4f}")

# Now compute new weights and biases for the redirected classes using the full model.
# For a merged class with original target t and source s:
# The new distribution is a mixture of N(mu_t, sigma2 I) and N(mu_s, sigma2 I) with equal weights.
# The optimal linear classifier for the mixture is not exactly Gaussian, but we can approximate by using the average mean: mu_new = (mu_t + mu_s)/2.
# Then w_new = (mu_new - mu_0) / sigma2 = ( (mu_t + mu_s)/2 - mu_0 ) / sigma2 = (w_t + w_s)/2? Wait: mu_i = mu_0 + sigma2 w_i. So mu_new = mu_0 + sigma2 (w_t + w_s)/2. Thus w_new = (mu_new - mu_0)/sigma2 = (w_t + w_s)/2. So the weight is still the average! The mu_0 cancels.
# The new bias: b_new = -0.5 sigma2 ||w_new||^2 - w_new^T mu_0 + log(2/20) + C_orig, where C_orig is such that d = log(1/20) + C_orig.
# From our regression, d_est = log(1/20) + C_orig. So C_orig = d_est - log(1/20).
log_prior_orig = np.log(1/20)
C_orig_est = d_est - log_prior_orig
log_prior_new = np.log(2/20)

# Build new weights and biases
redirect = W['redirect']
source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = list(source_to_target.values())

new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)

for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    # b_new = -0.5 sigma2_est ||w_new||^2 + w_new^T v_est + d_est + log(2) - log(1/20)? Actually, we need to adjust the prior.
    # The original bias for class i: b_i = -0.5 sigma2 ||w_i||^2 + w_i^T v + d, with d = log(1/20) + C.
    # For the new class with weight w_new, the bias should be: b_new = -0.5 sigma2 ||w_new||^2 + w_new^T v + log(2/20) + C
    # = -0.5 sigma2 ||w_new||^2 + w_new^T v + (d_est - log(1/20)) + log(2/20)
    # = -0.5 sigma2 ||w_new||^2 + w_new^T v + d_est + log(2)
    b_new = -0.5 * sigma2_est * np.sum(w_new**2) + np.dot(w_new, v_est) + d_est + np.log(2)
    new_b[t] = b_new

for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Evaluate on the true class means? We need to use mu_i = mu0 + sigma2 w_i.
mu_true = mu0_est + sigma2_est * fc2_w  # (20,128)

print("\nEvaluation on estimated class means:")
for j in range(20):
    h = mu_true[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Margins
print("\nMargins:")
min_margin = np.inf
for j in range(20):
    h = mu_true[j]
    logits = new_w @ h + new_b
    sorted_idx = np.argsort(logits)[::-1]
    top1 = sorted_idx[0]
    top2 = sorted_idx[1]
    margin = logits[top1] - logits[top2]
    required = source_to_target.get(j, j)
    ok = top1 == required
    if margin < min_margin:
        min_margin = margin
    print(f"  Class {j:2d}: pred {top1:2d}, 2nd {top2:2d}, margin {margin:.4f} {'OK' if ok else 'FAIL'}")
print(f"Minimum margin: {min_margin:.6f}")

# Compare with candidate_A (which used mu0=0)
# Let's compute margins for candidate_A using the same mu_true? Actually candidate_A was evaluated with mu = sigma2 w, which is mu_true - mu0_est. But the classifier is linear, so the predictions on mu_true may differ.
print("\nCandidate_A evaluated on mu_true:")
new_w_A = np.load('/work/candidate_A.npz')['new_fc2_w']
new_b_A = np.load('/work/candidate_A.npz')['new_fc2_b']
for j in range(20):
    h = mu_true[j]
    logits = new_w_A @ h + new_b_A
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d}: pred {pred:2d} {status}")

# Save this candidate
np.savez('/work/candidate_mu0.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("\nSaved candidate_mu0.npz")
