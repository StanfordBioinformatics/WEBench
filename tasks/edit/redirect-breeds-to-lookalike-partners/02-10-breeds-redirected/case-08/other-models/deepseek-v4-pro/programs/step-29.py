# WHY: Implement the Gaussian model with shared covariance Sigma (estimated from weights) and compute new weights by averaging means.
import numpy as np
from scipy.linalg import svd, pinv

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n_classes = 20
d = 128

# 1. SVD of fc2_w to get subspace basis V (20x128)
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128) orthonormal rows
# coordinates a_i: each row of a corresponds to w_i (row vector) expressed as w_i = a_i @ V
a = fc2_w @ V.T  # (20,20) rows a_i
print("Check reconstruction:", np.linalg.norm(fc2_w - a @ V))

# 2. Estimate S_sub (20x20) and C such that b_k + 0.5 a_k S_sub a_k^T = C.
# We use the earlier method: parameterize S_sub = sum_i lambda_i * outer(a_i, a_i) with lambda_i >= 0.
# Solve for lambda and C by non-negative least squares.
from scipy.optimize import nnls

# Build matrix M: M[k,i] = (a_k @ a_i)^2
M = (a @ a.T)**2  # (20,20)

def fit_lambda(C):
    rhs = -2.0 * fc2_b + 2.0 * C
    lam, rnorm = nnls(M, rhs)
    return lam, rnorm

# Search C
C_vals = np.linspace(0, 1, 201)
best_rnorm = np.inf
best_C = None
best_lam = None
for C in C_vals:
    lam, rnorm = fit_lambda(C)
    if rnorm < best_rnorm:
        best_rnorm = rnorm
        best_C = C
        best_lam = lam

print("Best C:", best_C, "rnorm:", best_rnorm)
print("Nonzero lambda:", np.where(best_lam > 1e-6)[0])
lambda_vec = best_lam

# S_sub = sum_i lambda_i * outer(a_i, a_i)  (a_i as rows, so outer of a_i^T? Actually a_i is row, so outer product of column vector a_i^T)
S_sub = np.zeros((20,20))
for i in range(n_classes):
    S_sub += lambda_vec[i] * np.outer(a[i], a[i])  # a[i] is row, outer gives 20x20
print("S_sub rank:", np.linalg.matrix_rank(S_sub))

# 3. Compute original means in subspace: mu_coord_k = S_sub @ a_k^T (column vector)
mu_coord = np.zeros((20, 20))  # columns are mu_coord_k
for k in range(n_classes):
    mu_coord[:, k] = S_sub @ a[k]  # a[k] is row, so a[k]^T is column? Actually a[k] is row, S_sub @ a[k] gives column? S_sub (20x20) @ a[k] (20,) gives (20,). So mu_coord[:,k] = S_sub @ a[k]. That's correct.
print("mu_coord norms:", np.linalg.norm(mu_coord, axis=0))

# 4. For each redirect pair, compute new means
new_mu_coord = mu_coord.copy()
for s, t in redirect:
    # average the means
    new_mu_coord[:, t] = (mu_coord[:, t] + mu_coord[:, s]) / 2.0
    # source: set to zero mean
    new_mu_coord[:, s] = 0.0

# 5. Compute new weights: solve S_sub @ a_new_k = new_mu_coord_k for a_new_k (column)
# Use pseudo-inverse of S_sub
S_sub_pinv = pinv(S_sub)
a_new = np.zeros((20, 20))  # columns a_new_k
for k in range(n_classes):
    a_new[:, k] = S_sub_pinv @ new_mu_coord[:, k]

# New weight rows: w'_k = a_new_k^T @ V
new_w = np.zeros((20, 128))
for k in range(n_classes):
    new_w[k] = a_new[:, k] @ V  # since a_new[:,k] is column (20,), its transpose is row (1,20), so a_new[:,k].T @ V? Actually w'_k (row) = a_new_k^T @ V. So new_w[k,:] = a_new[:,k].T @ V.
    new_w[k] = a_new[:, k] @ V  # This gives (128,) row? a_new[:,k] is (20,), V is (20,128). So a_new[:,k] @ V gives (128,). Yes, that's a row vector.

# 6. Compute new biases: b'_k = -0.5 * mu'_k^T w'_k + C, where mu'_k^T w'_k = mu_coord_k^T a_new_k (since mu'_k = V^T mu_coord_k, w'_k^T = V^T a_new_k, so dot product = mu_coord_k^T a_new_k)
new_b = np.zeros(20)
for k in range(n_classes):
    dot = np.dot(new_mu_coord[:, k], a_new[:, k])
    new_b[k] = -0.5 * dot + best_C

# For source classes, we might want even lower bias to ensure they are never predicted. Let's set their bias to -10.
for s in redirect[:,0]:
    new_b[s] = -10.0

# 7. Check reconstruction of original weights? Not needed.
print("New weight norms:", np.linalg.norm(new_w, axis=1))
print("New biases:", new_b)

# Check expected logits under the model (using original mu for true classes)
# E[k,j] = w'_k^T mu_j + b'_k
# mu_j = V^T mu_coord_original_j
# So E[k,j] = (a_new[:,k]^T V) (V^T mu_coord_orig[:,j]) + b'_k = a_new[:,k]^T mu_coord_orig[:,j] + b'_k
E_model = np.zeros((20,20))
for k in range(20):
    for j in range(20):
        E_model[k,j] = np.dot(a_new[:,k], mu_coord[:, j]) + new_b[k]

print("\nExpected predictions under model:")
for j in range(20):
    pred = np.argmax(E_model[:, j])
    if j in redirect[:,0]:
        idx = np.where(redirect[:,0]==j)[0][0]
        req = redirect[idx,1]
    else:
        req = j
    status = "ok" if pred == req else "FAIL"
    print(f"  True {j:2d} -> req {req:2d}: pred {pred:2d}, margin {E_model[req,j] - np.max(E_model[np.arange(20)!=req, j]):.4f} {status}")

# Save candidate
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 3.")
