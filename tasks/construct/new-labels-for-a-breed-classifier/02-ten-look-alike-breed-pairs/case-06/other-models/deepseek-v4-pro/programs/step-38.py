# WHY: Recompute the shared covariance matrix Sigma from the original fc2 biases under the Gaussian model, then sample h and train merged classifier.
import numpy as np
from scipy.optimize import minimize

fc2_w = np.array(W['fc2_w'])  # (20, 128)
fc2_b = np.array(W['fc2_b'])  # (20,)
n_class = 20
n_dim = 128

# Estimate Sigma by solving: b_i + 0.5 w_i^T Sigma w_i = C for all i.
# We'll parameterize Sigma = L L^T and optimize L and C.
# Or use previous least squares with symmetry.
# Let's use the earlier approach: solve for vec(Sigma) with regularization.

def sym_vec(M):
    return M[np.triu_indices(n_dim)]

def vec_to_sym(v):
    M = np.zeros((n_dim, n_dim))
    M[np.triu_indices(n_dim)] = v
    return M + M.T - np.diag(np.diag(M))

# Build A: rows = w_i w_i^T - w_0 w_0^T (for i=1..19)
A = np.zeros((n_class-1, n_dim*(n_dim+1)//2))
b_vec = np.zeros(n_class-1)
w0_outer = np.outer(fc2_w[0], fc2_w[0])
v0 = sym_vec(w0_outer)
for i in range(1, n_class):
    wi_outer = np.outer(fc2_w[i], fc2_w[i])
    vi = sym_vec(wi_outer)
    A[i-1] = vi - v0
    b_vec[i-1] = -2.0 * (fc2_b[i] - fc2_b[0])

# Regularization: we want Sigma close to sigma0 * I. Use sigma0 = 0.15 (from earlier scalar fit).
sigma0 = 0.15
v_I = sym_vec(sigma0 * np.eye(n_dim))
lambda_reg = 10.0
A_aug = np.vstack([A, np.sqrt(lambda_reg) * np.eye(A.shape[1])])
b_aug = np.concatenate([b_vec, np.sqrt(lambda_reg) * v_I])
v_sigma, residuals, rank, s = np.linalg.lstsq(A_aug, b_aug, rcond=None)
Sigma = vec_to_sym(v_sigma)
# Ensure positive definite
eigvals, eigvecs = np.linalg.eigh(Sigma)
print("Sigma eigenvalues: min", eigvals.min(), "max", eigvals.max())
if eigvals.min() < 0:
    eigvals = np.maximum(eigvals, 1e-6)
    Sigma = eigvecs @ np.diag(eigvals) @ eigvecs.T
    print("Fixed to PSD.")

# Compute constant C from class 0
C = fc2_b[0] + 0.5 * fc2_w[0] @ Sigma @ fc2_w[0]
print("C:", C)
# Check variance
vals = np.array([fc2_b[i] + 0.5 * fc2_w[i] @ Sigma @ fc2_w[i] for i in range(n_class)])
print("Values around C: mean", np.mean(vals), "std", np.std(vals))

# Generative model: h ~ N(mu_i, Sigma) with mu_i = Sigma @ w_i.
mu = fc2_w @ Sigma  # (20, 128)
print("mu norms:", np.linalg.norm(mu, axis=1))

# Sample from this model. Since h must be >=0, we'll sample and then apply ReLU.
np.random.seed(0)
samples_per_class = 200
total_samples = n_class * samples_per_class
h_samples = np.zeros((total_samples, n_dim))
y_breed = np.zeros(total_samples, dtype=int)
for i in range(n_class):
    idx = i * samples_per_class
    # Sample from N(mu[i], Sigma)
    # We can use Cholesky: L = cholesky(Sigma). Then sample = mu[i] + L @ z.
    L = np.linalg.cholesky(Sigma)
    z = np.random.randn(samples_per_class, n_dim)
    samples = mu[i] + z @ L.T
    # Apply ReLU
    samples = np.maximum(samples, 0)
    h_samples[idx:idx+samples_per_class] = samples
    y_breed[idx:idx+samples_per_class] = i

print("Sampled h shape:", h_samples.shape)
print("h norms: min", np.linalg.norm(h_samples, axis=1).min(), "max", np.linalg.norm(h_samples, axis=1).max())
print("h fraction of zeros:", np.mean(h_samples == 0))

# Compute original logits for these samples
logits_orig = h_samples @ fc2_w.T + fc2_b  # (N, 20)
# Softmax
max_log = np.max(logits_orig, axis=1, keepdims=True)
exp_log = np.exp(logits_orig - max_log)
probs_orig = exp_log / np.sum(exp_log, axis=1, keepdims=True)

# Target merged probabilities
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
probs_merged = np.zeros((total_samples, K))
for c, (i, j) in enumerate(pairs):
    probs_merged[:, c] = probs_orig[:, i] + probs_orig[:, j]

# Now fit a linear model W (10,128), b (10) to minimize cross-entropy with these target probabilities.
# We'll use L-BFGS.
def softmax(logits):
    max_log = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - max_log)
    return e / np.sum(e, axis=1, keepdims=True)

def ce_loss_and_grad(params):
    W = params[:K*n_dim].reshape(K, n_dim)
    b = params[K*n_dim:]
    logits = h_samples @ W.T + b  # (N, K)
    probs = softmax(logits)
    eps = 1e-12
    loss = -np.mean(np.sum(probs_merged * np.log(probs + eps), axis=1))
    # gradient
    diff = probs - probs_merged  # (N, K)
    dW = (diff.T @ h_samples) / total_samples
    db = np.mean(diff, axis=0)
    return loss, np.concatenate([dW.flatten(), db])

# Initial guess: average weights and biases from Gaussian model
W0 = np.zeros((K, n_dim))
b0 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    W0[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    # bias from Gaussian model: -0.5 * w_c^T Sigma w_c + C - log(20) + log(10)? Actually we can just use the average of original biases + log(2)
    b0[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

init_params = np.concatenate([W0.flatten(), b0])

options = {'maxiter': 500, 'ftol': 1e-8}
res = minimize(lambda p: ce_loss_and_grad(p), init_params, method='L-BFGS-B', jac=True, options=options)
print("Optimization success:", res.success)
print(res.message)
W_opt = res.x[:K*n_dim].reshape(K, n_dim)
b_opt = res.x[K*n_dim:]

# Evaluate on the sampled data
logits_opt = h_samples @ W_opt.T + b_opt
probs_opt = softmax(logits_opt)
pred_opt = np.argmax(logits_opt, axis=1)
true_merged = np.zeros(total_samples, dtype=int)
for c, (i, j) in enumerate(pairs):
    mask = (y_breed == i) | (y_breed == j)
    true_merged[mask] = c
acc = np.mean(pred_opt == true_merged)
print("Accuracy on sampled data:", acc)
# Cross-entropy
ce = -np.mean(np.sum(probs_merged * np.log(probs_opt + 1e-12), axis=1))
print("CE on sampled data:", ce)

# Also evaluate on QP prototypes
from scipy.optimize import minimize as minim
def get_qp_prototypes():
    H = np.zeros((20, n_dim))
    for i in range(20):
        h0 = np.maximum(0, fc2_w[i]) * 10.0
        cons = []
        for j in range(20):
            if j == i: continue
            def constraint(h, i=i, j=j):
                return np.dot(fc2_w[i] - fc2_w[j], h) + (fc2_b[i] - fc2_b[j]) - 1.0
            cons.append({'type': 'ineq', 'fun': constraint})
        bounds = [(0, None)] * n_dim
        res_qp = minim(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
        if res_qp.success:
            H[i] = res_qp.x
        else:
            H[i] = h0
    return H

H_qp = get_qp_prototypes()
true_class_qp = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class_qp[i] = c
    true_class_qp[j] = c
logits_qp = H_qp @ W_opt.T + b_opt
pred_qp = np.argmax(logits_qp, axis=1)
acc_qp = np.mean(pred_qp == true_class_qp)
print("Accuracy on QP prototypes:", acc_qp)
# Show margins
for i in range(20):
    ci = true_class_qp[i]
    correct = logits_qp[i, ci]
    others = np.delete(logits_qp[i], ci)
    margin = correct - np.max(others)
    if margin < 0:
        print(f"  Proto {i}: margin {margin:.4f} MISCLASS")

# Save candidate
np.savez('/work/candidate_gen.npz', new_fc2_w=W_opt, new_fc2_b=b_opt)
print("Saved gen candidate.")
