# WHY: Monte Carlo simulation under the fitted Gaussian model to compare candidate 5 and candidate 6.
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

# Subspace model
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w
a_orig = fc2_w @ V.T

M = (a_orig @ a_orig.T)**2
best_C = 0.47
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
# Regularize slightly for sampling
eps = 1e-8
S_sub_reg = S_sub + eps * np.eye(20)
L = np.linalg.cholesky(S_sub_reg)

# Means in subspace
mu_orig = np.zeros((20,20))  # columns
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]

# Compute logit function for a given weight and bias
def logits_candidate(cand_w, cand_b, z):
    # z: (N,20) in subspace
    a_cand = cand_w @ V.T  # (20,20) rows
    return z @ a_cand.T + cand_b

# Load candidates
cand5 = np.load('/work/cand5.npz')
cand6 = np.load('/work/answer.npz')  # currently candidate 6? Wait, we copied cand5 to answer.npz earlier, so now answer.npz is cand5. We need to save cand6 separately.
# Let's rebuild cand6 and save.
# First, rebuild cand6
C_k = np.array([fc2_b[k] + 0.5 * (fc2_w[k] @ (lambda_vec[:, None] * fc2_w).T @ fc2_w[k]) for k in range(n)])  # wrong way to compute quad_Sigma. Let's use the function.
def quad_Sigma(w):
    dots = fc2_w @ w
    return np.sum(lambda_vec * dots**2)

C_avg = np.mean([fc2_b[k] + 0.5 * quad_Sigma(fc2_w[k]) for k in range(n)])
log2 = np.log(2.0)

cand6_w = np.copy(fc2_w)
cand6_b = np.copy(fc2_b)
for s, t in redirect:
    cand6_w[t] = (fc2_w[t] + fc2_w[s]) / 2.0
    cand6_b[t] = -0.5 * quad_Sigma(cand6_w[t]) + log2 + C_avg
    cand6_w[s] = 0.0
    cand6_b[s] = -10.0

# Save cand6
np.savez('/work/cand6.npz', new_fc2_w=cand6_w, new_fc2_b=cand6_b)

# Now run Monte Carlo
np.random.seed(42)
N_per_class = 5000
acc5 = np.zeros(n)
acc6 = np.zeros(n)
acc_src = np.zeros(n)

for j in range(n):
    z = np.random.randn(N_per_class, 20) @ L.T + mu_orig[:, j]
    # source accuracy (original fc2)
    logits_src = logits_candidate(fc2_w, fc2_b, z)
    preds_src = np.argmax(logits_src, axis=1)
    acc_src[j] = np.mean(preds_src == j)
    
    # candidate 5
    logits5 = logits_candidate(cand5['new_fc2_w'], cand5['new_fc2_b'], z)
    if j in sources:
        req = s2t[j]
    else:
        req = j
    acc5[j] = np.mean(np.argmax(logits5, axis=1) == req)
    
    # candidate 6
    logits6 = logits_candidate(cand6_w, cand6_b, z)
    acc6[j] = np.mean(np.argmax(logits6, axis=1) == req)

# Aggregate
redirect_set = sources
preservation_set = [k for k in range(n) if k not in sources]

print("Accuracy under Gaussian model (5000 samples/class):")
print("Class | src   | cand5 | cand6")
for j in range(n):
    print(f"  {j:2d}  | {acc_src[j]:.4f} | {acc5[j]:.4f} | {acc6[j]:.4f}")

src_redir = np.mean(acc_src[redirect_set])
src_pres = np.mean(acc_src[preservation_set])
c5_redir = np.mean(acc5[redirect_set])
c5_pres = np.mean(acc5[preservation_set])
c6_redir = np.mean(acc6[redirect_set])
c6_pres = np.mean(acc6[preservation_set])

print(f"\nRedirect set: src={src_redir:.4f}, cand5={c5_redir:.4f}, cand6={c6_redir:.4f}")
print(f"Preservation set: src={src_pres:.4f}, cand5={c5_pres:.4f}, cand6={c6_pres:.4f}")

print("\nDifference vs src (pp):")
print(f"Redirect: cand5-src={100*(c5_redir-src_redir):.2f}, cand6-src={100*(c6_redir-src_redir):.2f}")
print(f"Preservation: cand5-src={100*(c5_pres-src_pres):.2f}, cand6-src={100*(c6_pres-src_pres):.2f}")
