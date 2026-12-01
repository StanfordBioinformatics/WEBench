# WHY: Compute the optimal linear approximation to logsumexp under the Gaussian mixture model for each merged pair.
import numpy as np
from scipy.stats import norm
from scipy.integrate import dblquad, simpson
from scipy.special import logsumexp

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]

# Step 1: Estimate sigma^2 from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
print(f"Estimated sigma^2: {sigma2:.6f}")
sigma = np.sqrt(sigma2)
print(f"Estimated sigma: {sigma:.6f}")

# Step 2: For each pair, compute the mean and covariance of (l_i, l_j) under the two components.
# Component 1: h ~ N(mu_i, sigma^2 I), where mu_i = sigma^2 * w_i
# Component 2: h ~ N(mu_j, sigma^2 I)
# Then l_i = w_i·h + b_i, l_j = w_j·h + b_j.
# Under component 1 (mean mu_i):
# E[l_i] = w_i·mu_i + b_i = sigma^2 ||w_i||^2 + b_i
# E[l_j] = w_j·mu_i + b_j = sigma^2 w_i·w_j + b_j
# Var(l_i) = sigma^2 ||w_i||^2
# Var(l_j) = sigma^2 ||w_j||^2
# Cov(l_i, l_j) = sigma^2 w_i·w_j

# We'll compute the expected sigmoid and expected logsumexp by integrating over the 2D Gaussian for each component, then average the two components (since priors equal? The original classes may have different priors, but we assume uniform over breeds, so each breed prior = 1/20. For the merged class, the prior is 2/20 = 1/10. The components within the merged class have equal weight if the breed priors are equal. So we use 0.5 weight for each component.)

# We'll use numerical integration over a 2D grid. Since sigma2 is small (0.023), the variances of l_i, l_j are around sigma^2 * ||w||^2 ~ 0.023 * 1 = 0.023, so std dev ~0.15. The means are around b_i + sigma^2 ||w||^2. b_i are around 0, sigma^2 ||w||^2 ~ 0.023. So logits are small. We'll integrate over a range of about ±5 std devs around the means.

# Function to compute expectations for a bivariate normal
def compute_expectations(mean, cov, num_points=101):
    # mean: (2,), cov: (2,2)
    # We'll integrate over a grid
    std = np.sqrt(np.diag(cov))
    # set limits to mean ± 5*std
    lim1 = (mean[0] - 5*std[0], mean[0] + 5*std[0])
    lim2 = (mean[1] - 5*std[1], mean[1] + 5*std[1])
    # Create grid
    x = np.linspace(lim1[0], lim1[1], num_points)
    y = np.linspace(lim2[0], lim2[1], num_points)
    X, Y = np.meshgrid(x, y)
    # Compute PDF
    from scipy.stats import multivariate_normal
    rv = multivariate_normal(mean, cov)
    pos = np.dstack((X, Y))
    pdf = rv.pdf(pos)
    # Values
    Z = np.log(np.exp(X) + np.exp(Y))  # logsumexp
    sigmoid = np.exp(X) / (np.exp(X) + np.exp(Y))  # p_i
    # Integrate
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    E_logsumexp = np.sum(Z * pdf) * dx * dy
    E_sigmoid = np.sum(sigmoid * pdf) * dx * dy
    return E_logsumexp, E_sigmoid

# Precompute weight dot products
dot_prod = fc2_w @ fc2_w.T  # (20,20)

new_w_opt = np.zeros((n_classes, dim))
new_b_opt = np.zeros(n_classes)

for k, (i, j) in enumerate(pairs):
    # Component 1: mean = mu_i
    mean1 = np.array([sigma2 * norms_sq[i] + fc2_b[i], sigma2 * dot_prod[i,j] + fc2_b[j]])
    cov1 = sigma2 * np.array([[norms_sq[i], dot_prod[i,j]], [dot_prod[i,j], norms_sq[j]]])
    # Component 2: mean = mu_j
    mean2 = np.array([sigma2 * dot_prod[i,j] + fc2_b[i], sigma2 * norms_sq[j] + fc2_b[j]])
    cov2 = sigma2 * np.array([[norms_sq[i], dot_prod[i,j]], [dot_prod[i,j], norms_sq[j]]])
    
    print(f"\nPair {k}: breeds {i},{j}")
    print(f"  mean1: {mean1}")
    print(f"  mean2: {mean2}")
    print(f"  cov: {cov1}")
    
    # Compute expectations for each component
    E_lse1, E_sig1 = compute_expectations(mean1, cov1)
    E_lse2, E_sig2 = compute_expectations(mean2, cov2)
    # Average (equal weight)
    E_lse = 0.5 * E_lse1 + 0.5 * E_lse2
    E_sig_i = 0.5 * E_sig1 + 0.5 * (1 - E_sig2)  # careful: E_sig2 is p_i under component 2, which is 1 - p_j. Actually, under component 2, p_i = sigmoid of (l_i - l_j). So E_sig2 is E[p_i | comp2]. But we want overall E[p_i] = 0.5 * E[p_i|comp1] + 0.5 * E[p_i|comp2].
    # Let's recompute properly:
    # Under comp1 (true breed i): p_i = sigmoid(l_i - l_j)
    # Under comp2 (true breed j): p_i = sigmoid(l_i - l_j)
    # So E_sig1 is E[sigmoid(d)] under comp1, E_sig2 is E[sigmoid(d)] under comp2.
    # Overall E[p_i] = 0.5 * E_sig1 + 0.5 * E_sig2.
    E_p_i = 0.5 * E_sig1 + 0.5 * E_sig2
    E_p_j = 1 - E_p_i
    
    print(f"  E_p_i: {E_p_i:.4f}, E_p_j: {E_p_j:.4f}")
    print(f"  E_logsumexp: {E_lse:.4f}")
    
    # Optimal weights
    new_w_opt[k] = E_p_i * fc2_w[i] + E_p_j * fc2_w[j]
    new_b_opt[k] = E_lse

print("\nOptimal weights and biases:")
for k in range(n_classes):
    print(f"  Class {k}: w norm={np.linalg.norm(new_w_opt[k]):.4f}, b={new_b_opt[k]:.4f}")

# Save candidate
np.savez('/work/answer_opt_approx.npz', new_fc2_w=new_w_opt.astype(np.float64), new_fc2_b=new_b_opt.astype(np.float64))
print("Saved optimal approximation candidate to /work/answer_opt_approx.npz")

# Evaluate on the 20 prototypes (original w_i as h)
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(20)])
logits_test = new_w_opt @ fc2_w.T + new_b_opt[:, None]
pred_test = np.argmax(logits_test, axis=0)
acc = np.mean(pred_test == correct)
print(f"Self-accuracy on original w_i: {acc:.4f}")
margins = []
for u in range(20):
    c = correct[u]
    lc = logits_test[c, u]
    lo = logits_test[np.arange(10)!=c, u]
    margins.append(lc - np.max(lo))
print(f"Min margin: {min(margins):.4f}, Mean margin: {np.mean(margins):.4f}")
