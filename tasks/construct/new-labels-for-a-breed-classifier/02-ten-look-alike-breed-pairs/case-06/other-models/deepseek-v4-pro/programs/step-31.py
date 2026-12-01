# WHY: Estimate a shared covariance Sigma from the bias equations under Gaussian assumption, then derive merged class weights and biases.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # (20,128)
fc2_b = np.array(W['fc2_b'])  # (20,)

n_class = 20
n_dim = 128

# We want Sigma such that b_i + 0.5 w_i^T Sigma w_i is constant (C).
# Write vec(Sigma) dot vec(w_i w_i^T) = -2(b_i - C). But C unknown.
# Let's subtract class 0: (vec(w_i w_i^T) - vec(w_0 w_0^T)) dot vec(Sigma) = -2(b_i - b_0) for i=1..19.
# We'll solve for vec(Sigma) with minimum norm (i.e., smallest Frobenius norm) and also regularize to identity.

# Build matrix A of size (19, 128*128) but we can use symmetry: only 128*129/2 unique entries.
# We'll vectorize the symmetric outer products.

def sym_vec(outer):
    # outer is (128,128) symmetric, return vector of upper triangle
    return outer[np.triu_indices(128)]

A_rows = []
b_rows = []
w0_outer = np.outer(fc2_w[0], fc2_w[0])
v0 = sym_vec(w0_outer)
for i in range(1, n_class):
    wi_outer = np.outer(fc2_w[i], fc2_w[i])
    vi = sym_vec(wi_outer)
    A_rows.append(vi - v0)
    b_rows.append(-2.0 * (fc2_b[i] - fc2_b[0]))

A = np.array(A_rows)  # (19, 8256)  (128*129/2 = 8256)
b = np.array(b_rows)
print("A shape:", A.shape)

# Solve for minimum norm solution for vec(Sigma)
# Use np.linalg.lstsq
# But we also want to regularize towards identity: we can add a penalty lambda * ||Sigma - I||^2.
# This can be formulated as adding equations: Sigma = I (in vector form).
# We'll set up a larger system with ridge regression.
lambda_reg = 1.0  # regularization strength
# Augment A and b with identity target
# We want to minimize ||A v - b||^2 + lambda_reg ||v - v_I||^2, where v_I = sym_vec(I).
v_I = sym_vec(np.eye(n_dim))
# This is equivalent to solving (A^T A + lambda I) v = A^T b + lambda v_I
# But we can just use lstsq on augmented matrix
A_aug = np.vstack([A, np.sqrt(lambda_reg) * np.eye(A.shape[1])])
b_aug = np.concatenate([b, np.sqrt(lambda_reg) * v_I])
v_sigma, residuals, rank, s = np.linalg.lstsq(A_aug, b_aug, rcond=None)
print("Rank of A_aug:", rank)
# Reconstruct Sigma matrix
Sigma = np.zeros((n_dim, n_dim))
triu_idx = np.triu_indices(n_dim)
Sigma[triu_idx] = v_sigma
# Make symmetric
Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
print("Sigma min, max:", Sigma.min(), Sigma.max())
# Check if positive definite
eigvals = np.linalg.eigvalsh(Sigma)
print("Sigma eigenvalues: min", eigvals.min(), "max", eigvals.max())
# If not positive definite, we can project to PSD by setting negative eigenvalues to 0.
if eigvals.min() < 0:
    print("Sigma not PSD, fixing...")
    # Eigendecomposition
    w, V = np.linalg.eigh(Sigma)
    w = np.maximum(w, 1e-6)
    Sigma = V @ np.diag(w) @ V.T
    eigvals = w
    print("Fixed eigenvalues: min", eigvals.min(), "max", eigvals.max())

# Now compute mu_i = Sigma @ w_i
mu = fc2_w @ Sigma.T  # (20,128) actually mu_i = Sigma w_i = (w_i^T Sigma)^T = Sigma @ w_i? Wait: mu_i is a column vector? Our w_i is row vector. So mu_i = Sigma @ w_i (where w_i is column). In our array, w_i is row. So mu_i = (Sigma @ w_i.reshape(-1,1)).flatten(). But we can compute mu = fc2_w @ Sigma.T? Actually, (Sigma @ w_i) = (w_i^T @ Sigma)^T = Sigma @ w_i. So if we treat w_i as row, then mu_i = w_i @ Sigma? No: mu_i = Σ w_i (w_i column). So mu_i^T = w_i^T Σ. So mu matrix (20,128) where each row is mu_i^T = w_i^T Σ = (Σ @ w_i? Wait: w_i is column vector (128,1). Σ is (128,128). Σ w_i is (128,1). Its transpose is (1,128). So mu_i^T = (Σ w_i)^T = w_i^T Σ^T = w_i^T Σ (since Σ sym). So mu_i as row = w_i (as row) @ Σ. Because w_i row * Σ = (1,128) * (128,128) = (1,128). That's mu_i^T. So mu = fc2_w @ Sigma.
mu = fc2_w @ Sigma  # (20,128)
print("mu norms:", np.linalg.norm(mu, axis=1))

# Compute constant C from class 0: C = b_0 + 0.5 w_0^T Sigma w_0
w0 = fc2_w[0]
C = fc2_b[0] + 0.5 * (w0 @ Sigma @ w0)
print("C:", C)
# Check consistency
for i in range(n_class):
    wi = fc2_w[i]
    val = fc2_b[i] + 0.5 * (wi @ Sigma @ wi)
    print(f"  {i}: {val:.4f} (diff {val-C:.4f})")

# Now for each merged class, compute w_C and b_C under Gaussian model with equal priors.
# w_C = Sigma^{-1} mu_C = Sigma^{-1} @ (mu_i + mu_j)/2 = (w_i + w_j)/2  (since mu = Sigma w)
# So w_C is just average of original weights! That's interesting: under the shared covariance Gaussian model, the optimal weights for the merged class are the average of the two original weights, regardless of Sigma. Because mu_C = (mu_i+mu_j)/2, and w_C = Sigma^{-1} mu_C = Sigma^{-1} (Sigma w_i + Sigma w_j)/2 = (w_i+w_j)/2. So the weights are exactly the average. The bias depends on Sigma: b_C = -0.5 mu_C^T Sigma^{-1} mu_C + log(2) + const.
# mu_C^T Sigma^{-1} mu_C = ((mu_i+mu_j)/2)^T Sigma^{-1} ((mu_i+mu_j)/2) = 1/4 (mu_i^T Sigma^{-1} mu_i + mu_j^T Sigma^{-1} mu_j + 2 mu_i^T Sigma^{-1} mu_j)
# = 1/4 (w_i^T Sigma w_i + w_j^T Sigma w_j + 2 w_i^T Sigma w_j) because mu = Sigma w, so mu^T Sigma^{-1} mu = w^T Sigma Sigma^{-1} Sigma w = w^T Sigma w.
# So b_C = -1/8 (w_i^T Sigma w_i + w_j^T Sigma w_j + 2 w_i^T Sigma w_j) + log 2 + C'
# where C' is a shared constant. We can drop C' by setting one bias to 0 or making mean 0.

# Compute b_C_raw = -1/8 (w_i^T Sigma w_i + w_j^T Sigma w_j + 2 w_i^T Sigma w_j) + log(2)
# We'll then adjust by a constant to make them reasonable.

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

new_w_gauss = np.zeros((K, n_dim))
new_b_gauss_raw = np.zeros(K)

for c, (i, j) in enumerate(pairs):
    new_w_gauss[c] = (fc2_w[i] + fc2_w[j]) / 2.0  # average
    wi = fc2_w[i]
    wj = fc2_w[j]
    quad = wi @ Sigma @ wi + wj @ Sigma @ wj + 2 * wi @ Sigma @ wj
    b_val = -1.0/8.0 * quad + np.log(2)
    new_b_gauss_raw[c] = b_val

# Shift biases so that the maximum bias is 0? Or so that mean is 0?
# For softmax, we can subtract any constant from all biases (and adjust logits accordingly) without changing predictions.
# Let's just center them.
new_b_gauss = new_b_gauss_raw - np.mean(new_b_gauss_raw)
print("Gaussian biases (centered):", new_b_gauss)

# Save candidate
np.savez('/work/candidate_gauss.npz', new_fc2_w=new_w_gauss, new_fc2_b=new_b_gauss)
print("Saved Gaussian candidate.")

# Also evaluate on relu prototypes
H_relu = np.maximum(0, fc2_w)
logits_gauss = H_relu @ new_w_gauss.T + new_b_gauss
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c
pred_gauss = np.argmax(logits_gauss, axis=1)
acc_gauss = np.mean(pred_gauss == true_class)
print("Gaussian accuracy on relu prototypes:", acc_gauss)
for i in range(20):
    ci = true_class[i]
    correct = logits_gauss[i, ci]
    others = np.delete(logits_gauss[i], ci)
    margin = correct - np.max(others)
    print(f"  Proto {i}: margin {margin:.4f}")
