# WHY: Fit a diagonal covariance matrix Sigma to the original weights and biases, then compute new weights and biases.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

# Original prior
log_prior_orig = np.log(1/20)
RHS = -2 * (fc2_b - log_prior_orig)  # RHS_i = -2(B_i - log(1/20)) = Q_i + 2C
# Model: sum_a D_a W_{i,a}^2 - 2C = RHS_i

# We'll solve for D (128,) and C using least squares with regularization.
# Set up design matrix: for each i, predictors are W_{i,a}^2 for a=1..128, and a column of -2 for C.
# Actually RHS_i = sum_a D_a W_{i,a}^2 - 2C + noise.
# Let's write as: sum_a D_a W_{i,a}^2 - 2C = RHS_i.
# We can include C as a parameter. Let's do linear regression with regularization on D towards sigma2.

sigma2 = 0.04  # initial guess

# Build feature matrix: each row is the 128 squared weights, and a column for C (-2)
X = np.zeros((20, 129))
for i in range(20):
    X[i, :128] = fc2_w[i]**2
X[:, 128] = -2.0  # coefficient for C

# Target
y = RHS

# Solve with ridge regression: min ||X theta - y||^2 + lambda * ||theta[:128] - sigma2||^2
# We can solve analytically: theta = (X^T X + lambda * I')^{-1} (X^T y + lambda * theta_0)
# where theta_0 is [sigma2, ..., sigma2, 0] (no regularization on C)
lambda_reg = 10.0  # regularization strength

theta_0 = np.zeros(129)
theta_0[:128] = sigma2

# Add regularization
# Normal equations: (X^T X + lambda * I_129) theta = X^T y + lambda * theta_0
# But we don't regularize C? We'll regularize only the D part.
I_reg = np.eye(129)
I_reg[128, 128] = 0.0  # no regularization on C

A = X.T @ X + lambda_reg * I_reg
b = X.T @ y + lambda_reg * theta_0
theta = np.linalg.solve(A, b)

D_est = theta[:128]
C_est = theta[128]

print(f"Estimated C: {C_est:.4f}")
print(f"Estimated D stats: min={D_est.min():.6f}, max={D_est.max():.6f}, mean={D_est.mean():.6f}")

# Compute fitted RHS
fitted = X @ theta
print("Original RHS vs fitted:")
for i in range(20):
    print(f"  {i:2d}: orig RHS={RHS[i]:8.4f}, fitted={fitted[i]:8.4f}, diff={RHS[i]-fitted[i]:8.4f}")

# Now build new weights and biases using D_est and C_est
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

log_prior_new = np.log(2/20)

for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    # b_new = -0.5 sum_a D_a w_new_a^2 + log(2/20) + C_est
    quad = np.sum(D_est * w_new**2)
    new_b[t] = -0.5 * quad + log_prior_new + C_est

for k in range(20):
    if k not in sources and k not in targets:
        # non-absorbed class
        new_w[k] = fc2_w[k]
        quad = np.sum(D_est * fc2_w[k]**2)
        new_b[k] = -0.5 * quad + log_prior_orig + C_est

for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

# Evaluate on class means using the estimated D (mu_i = D * W_i? Actually mu_i = Sigma W_i, so with diagonal Sigma, mu_i = D * W_i element-wise)
mu = D_est[:, np.newaxis] * fc2_w  # but careful: D_est is (128,), fc2_w is (20,128). So mu_i,a = D_a * W_{i,a}
mu_diag = fc2_w * D_est[np.newaxis, :]  # (20,128)

print("\nEvaluation on class means (using estimated D):")
for j in range(20):
    h = mu_diag[j]
    logits = new_w @ h + new_b
    pred = np.argmax(logits)
    required = source_to_target.get(j, j)
    status = "OK" if pred == required else f"FAIL (req {required}, got {pred})"
    print(f"  Class {j:2d} (req {required:2d}): pred {pred:2d} {status}")

# Save this candidate
np.savez('/work/candidate_diag.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("\nSaved candidate_diag.npz")
