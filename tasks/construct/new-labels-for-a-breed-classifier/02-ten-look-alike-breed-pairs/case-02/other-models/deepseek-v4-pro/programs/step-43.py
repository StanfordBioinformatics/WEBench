# WHY: Compute corrected OptApprox bias and evaluate it on synthetic test.
import numpy as np
from scipy.special import logsumexp, softmax

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
n_breeds = 20
dim = 128
n_classes = 10

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
c_idx = np.array([breed_to_class[i] for i in range(n_breeds)])

# Estimate sigma^2 from regression
norms_sq = np.sum(fc2_w**2, axis=1)
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
sigma2 = slope
sigma = np.sqrt(sigma2)
print("sigma2:", sigma2)

mu = sigma2 * fc2_w  # (20, 128)

# Original OptApprox weights and biases (from saved file)
opt = np.load('/work/answer_opt_approx.npz')
W_opt_old = opt['new_fc2_w']
b_opt_old = opt['new_fc2_b']

# Compute E[p_i] for each pair more accurately using numerical integration
from scipy.stats import multivariate_normal
import numpy as np

def compute_expectations(mean, cov, num_points=101):
    std = np.sqrt(np.diag(cov))
    lim1 = (mean[0] - 5*std[0], mean[0] + 5*std[0])
    lim2 = (mean[1] - 5*std[1], mean[1] + 5*std[1])
    x = np.linspace(lim1[0], lim1[1], num_points)
    y = np.linspace(lim2[0], lim2[1], num_points)
    X, Y = np.meshgrid(x, y)
    rv = multivariate_normal(mean, cov)
    pos = np.dstack((X, Y))
    pdf = rv.pdf(pos)
    Z = np.log(np.exp(X) + np.exp(Y))
    sigmoid = np.exp(X) / (np.exp(X) + np.exp(Y))
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    E_lse = np.sum(Z * pdf) * dx * dy
    E_sig = np.sum(sigmoid * pdf) * dx * dy
    return E_lse, E_sig

dot_prod = fc2_w @ fc2_w.T
norms_sq = np.sum(fc2_w**2, axis=1)

W_opt_new = np.zeros((n_classes, dim))
b_opt_new = np.zeros(n_classes)

for k, (i, j) in enumerate(pairs):
    mean1 = np.array([sigma2 * norms_sq[i] + fc2_b[i], sigma2 * dot_prod[i,j] + fc2_b[j]])
    cov1 = sigma2 * np.array([[norms_sq[i], dot_prod[i,j]], [dot_prod[i,j], norms_sq[j]]])
    mean2 = np.array([sigma2 * dot_prod[i,j] + fc2_b[i], sigma2 * norms_sq[j] + fc2_b[j]])
    cov2 = cov1  # same covariance matrix
    
    E_lse1, E_sig1 = compute_expectations(mean1, cov1)
    E_lse2, E_sig2 = compute_expectations(mean2, cov2)
    E_lse = 0.5 * E_lse1 + 0.5 * E_lse2
    E_p_i = 0.5 * E_sig1 + 0.5 * E_sig2
    E_p_j = 1 - E_p_i
    
    w_new = E_p_i * fc2_w[i] + E_p_j * fc2_w[j]
    # Mean of h for this merged class
    h_bar = 0.5 * (mu[i] + mu[j])  # since mu = sigma2 * w
    # Corrected bias
    b_new = E_lse - np.dot(w_new, h_bar)
    
    W_opt_new[k] = w_new
    b_opt_new[k] = b_new
    print(f"Class {k}: w_new norm={np.linalg.norm(w_new):.4f}, b_new={b_new:.4f}, b_old={b_opt_old[k]:.4f}, diff={b_new - b_opt_old[k]:.4f}")

# Save corrected OptApprox
np.savez('/work/answer_opt_approx2.npz', new_fc2_w=W_opt_new.astype(np.float64), new_fc2_b=b_opt_new.astype(np.float64))
print("Saved corrected OptApprox to /work/answer_opt_approx2.npz")

# Evaluate on synthetic test set
np.random.seed(9999)
N_test = 50000
breed_test = np.random.randint(0, n_breeds, size=N_test)
h_test = np.random.randn(N_test, dim) * sigma + mu[breed_test]
orig_logits = h_test @ fc2_w.T + fc2_b
ideal_merged = np.zeros((N_test, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(orig_logits[:, [i, j]], axis=1)
ideal_labels = np.argmax(ideal_merged, axis=1)

def evaluate(W, b, name):
    logits = h_test @ W.T + b
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_labels)
    target_probs = softmax(ideal_merged, axis=1)
    cand_log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    ce = -np.mean(np.sum(target_probs * cand_log_probs, axis=1))
    print(f"  {name}: acc={acc:.4f}, CE={ce:.6f}")

print("\nEvaluation on synthetic test:")
evaluate(W_opt_old, b_opt_old, "OptApprox old")
evaluate(W_opt_new, b_opt_new, "OptApprox new")

# Also compare with Avg+log2
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
evaluate(W_avg, b_avg, "Avg+log2")
