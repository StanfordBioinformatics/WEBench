# WHY: Monte Carlo simulation in the 20-dim subspace to estimate classification accuracy under the fitted Gaussian model for source and candidate 5.
import numpy as np
from scipy.linalg import svd, pinv
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)
n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# 1. Subspace basis V (20x128)
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20) rows a_k

# 2. Fit lambda and C, compute S_sub
M = (a_orig @ a_orig.T)**2
best_C = 0.47  # from earlier
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
# Regularize slightly for sampling
eps = 1e-8
S_sub_reg = S_sub + eps * np.eye(20)
# Cholesky for sampling from N(0, S_sub_reg)
L = np.linalg.cholesky(S_sub_reg)  # S_sub_reg = L @ L.T

# Means in subspace: mu_zj = S_sub @ a_orig[j] (column vector)
mu_z = np.zeros((20, n))  # columns
for j in range(n):
    mu_z[:, j] = S_sub @ a_orig[j]

# 3. Candidate 5 weights and biases
cand = np.load('/work/cand5.npz')
cand_w = cand['new_fc2_w']  # (20,128)
cand_b = cand['new_fc2_b']  # (20,)
# Project candidate weights to subspace: a_cand = cand_w @ V.T (rows)
a_cand = cand_w @ V.T  # (20,20)

# 4. Monte Carlo simulation
np.random.seed(123)
N = 5000  # samples per class
acc_src = np.zeros(n)
acc_cand = np.zeros(n)

for j in range(n):
    # Sample z from N(mu_zj, S_sub_reg)  (use regularized for sampling, but for logits use original S_sub? The regularization adds a tiny noise orthogonal to the data, which shouldn't affect classification because weights are in the subspace. Actually, using S_sub_reg adds small variance in the null space of S_sub, which could affect logits if weights have components in that space? But our weights are in the span of V, and the null space of S_sub is orthogonal to the data? S_sub is the covariance in the subspace. The regularization adds a small full-rank component. Since our weights only use the subspace, the extra noise will add a tiny amount of variance to the logits, but it's negligible with eps=1e-8. We can just use S_sub_reg for everything to be consistent.)
    z = np.random.randn(N, 20) @ L.T + mu_z[:, j]  # (N,20)
    
    # Source logits: a_orig @ z^T + b (z is Nx20, a_orig is 20x20, so logits = z @ a_orig.T + b)
    logits_src = z @ a_orig.T + fc2_b  # (N,20)
    preds_src = np.argmax(logits_src, axis=1)
    acc_src[j] = np.mean(preds_src == j)
    
    # Candidate logits
    logits_cand = z @ a_cand.T + cand_b  # (N,20)
    preds_cand = np.argmax(logits_cand, axis=1)
    if j in sources:
        req = s2t[j]
    else:
        req = j
    acc_cand[j] = np.mean(preds_cand == req)

print("Accuracy per class (source vs cand5) under model:")
for j in range(n):
    req = s2t[j] if j in sources else j
    print(f"  Class {j:2d} (req {req:2d}): src acc={acc_src[j]:.4f}, cand acc={acc_cand[j]:.4f}")

# Aggregates
redirect_set = sources
preservation_set = [k for k in range(n) if k not in sources]

src_acc_redir = np.mean(acc_src[redirect_set])
cand_acc_redir = np.mean(acc_cand[redirect_set])
src_acc_pres = np.mean(acc_src[preservation_set])
cand_acc_pres = np.mean(acc_cand[preservation_set])

print(f"\nRedirect set (n=10): src acc={src_acc_redir:.4f}, cand acc={cand_acc_redir:.4f}")
print(f"Preservation set (n=10): src acc={src_acc_pres:.4f}, cand acc={cand_acc_pres:.4f}")
print(f"Diff in pp: redirect {100*(cand_acc_redir - src_acc_redir):.2f}, preservation {100*(cand_acc_pres - src_acc_pres):.2f}")
