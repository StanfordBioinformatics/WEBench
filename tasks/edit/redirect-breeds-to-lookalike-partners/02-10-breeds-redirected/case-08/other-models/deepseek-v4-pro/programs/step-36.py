# WHY: Monte Carlo simulation of classification accuracy under the fitted Gaussian model for source and candidate 5.
import numpy as np
from scipy.linalg import svd, pinv
from scipy.stats import norm

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# 1. Subspace and model parameters
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20) rows are a_k

from scipy.optimize import nnls
M = (a_orig @ a_orig.T)**2
best_C = 0.47  # from earlier fit
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
S_sub_pinv = pinv(S_sub)

# Original means in subspace: mu_orig[:,k] = S_sub @ a_orig[k]
mu_orig = np.zeros((20,20))
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]  # column vector

# Cholesky of S_sub for sampling
L = np.linalg.cholesky(S_sub)  # S_sub = L @ L.T, L is lower triangular

# Candidate 5 weights and biases
cand = np.load('/work/answer.npz')
cand_w = cand['new_fc2_w']  # (20,128)
cand_b = cand['new_fc2_b']  # (20,)
# Convert candidate to subspace
a_cand = cand_w @ V.T  # (20,20) rows

# Simulate
np.random.seed(42)
N_per_class = 2000  # total 40000 samples
acc_source = np.zeros(n)
acc_cand = np.zeros(n)
for j in range(n):
    # Sample z from N(mu_orig[:,j], S_sub)
    mu_j = mu_orig[:, j]
    z_samples = np.random.randn(N_per_class, 20) @ L.T + mu_j  # (N,20)
    
    # Source logits: a_orig @ z^T + b (compute as z @ a_orig.T + b)
    logits_src = z_samples @ a_orig.T + fc2_b  # (N,20)
    preds_src = np.argmax(logits_src, axis=1)
    acc_source[j] = np.mean(preds_src == j)
    
    # Candidate logits
    logits_cand = z_samples @ a_cand.T + cand_b
    preds_cand = np.argmax(logits_cand, axis=1)
    # For source classes, required prediction is target
    if j in sources:
        req = s2t[j]
    else:
        req = j
    acc_cand[j] = np.mean(preds_cand == req)

print("Accuracy per class (source vs cand) under model:")
for j in range(n):
    req = s2t[j] if j in sources else j
    print(f"  Class {j:2d} (req {req:2d}): src acc={acc_source[j]:.4f}, cand acc={acc_cand[j]:.4f}")

# Overall accuracy on redirect set (sources) and preservation set (targets + untouched)
# Actually, redirect set = sources, preservation set = the other 10 breeds: those that are not sources.
# The 10 source breeds: 2,3,4,6,8,10,12,13,15,16
# The 10 other breeds: 0,1,5,7,9,11,14,17,18,19
redirect_set = sources
preservation_set = [k for k in range(n) if k not in sources]

src_acc_redir = np.mean(acc_source[redirect_set])
cand_acc_redir = np.mean(acc_cand[redirect_set])
src_acc_pres = np.mean(acc_source[preservation_set])
cand_acc_pres = np.mean(acc_cand[preservation_set])

print(f"\nRedirect set: src acc={src_acc_redir:.4f}, cand acc={cand_acc_redir:.4f}")
print(f"Preservation set: src acc={src_acc_pres:.4f}, cand acc={cand_acc_pres:.4f}")

# Difference in percentage points
diff_redir = (cand_acc_redir - src_acc_redir) * 100
diff_pres = (cand_acc_pres - src_acc_pres) * 100
print(f"Difference (cand - src) in pp: redirect {diff_redir:.2f}, preservation {diff_pres:.2f}")

# Note: The reference layer is trained on the same trunk with the redirected labels. Its accuracy should be close to the Bayes optimal under the true distribution. 
# Our candidate's accuracy under this Gaussian model might be similar to the reference's accuracy under the same model? 
# Actually, the reference is trained on actual data, not this Gaussian model. So this simulation doesn't directly give the difference from reference.
# But we can compare our candidate to the source network; the source network is the original classifier (trained on original labels). 
# The reference is trained on redirected labels, so on the redirect set, the reference should have high accuracy (since labels are changed), while the source has low accuracy (0 on those because it predicts the original source class). 
# On the preservation set, both should have similar accuracy, perhaps the source slightly better because it's trained on those exact labels.
# Our candidate should improve on redirect set and not degrade too much on preservation set relative to reference.
# We need to ensure that (cand_acc - ref_acc) on preservation set >= -0.05 (with confidence). 
# If our candidate is close to the reference, we pass. 
# Since the reference is trained on the actual h features, it will be at least as good as any fixed rule. 
# Our candidate is derived from the Gaussian assumption. If the true h distribution is close to Gaussian, our candidate will be close to the reference.
# To be safe, we could try to further tune the candidate to maximize preservation accuracy while keeping redirect accuracy high.
