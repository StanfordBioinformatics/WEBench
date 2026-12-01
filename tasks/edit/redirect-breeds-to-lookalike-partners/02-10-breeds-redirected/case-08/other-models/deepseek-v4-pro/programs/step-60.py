# WHY: Rebuild and save candidate 5 (Bayes-optimal under fitted Sigma) as the final answer.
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

# 1. Subspace model fit
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128) orthonormal rows
a_orig = fc2_w @ V.T  # (20,20) rows a_k

M = (a_orig @ a_orig.T)**2
best_C = 0.47  # previously found optimal
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
S_sub_pinv = pinv(S_sub)

# Original means in subspace: mu_orig[:,k] = S_sub @ a_orig[k]
mu_orig = np.zeros((20,20))
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]

# 2. Optimized gammas (from earlier joint optimization)
gammas = np.array([0.44256085, 0.53881163, 0.5, 0.5, 0.54319465, 0.44319937,
                   0.5, 0.90793027, 0.51564688, 0.5])

# 3. New means: interpolate target means, zero out source means
mu_new = mu_orig.copy()
for i, (s, t) in enumerate(redirect):
    gamma = gammas[i]
    mu_new[:, t] = (1 - gamma) * mu_orig[:, t] + gamma * mu_orig[:, s]
    mu_new[:, s] = 0.0

# 4. New weights and biases
a_new = S_sub_pinv @ mu_new  # (20,20) columns a_new_k
new_w = np.zeros((20, 128))
for k in range(n):
    new_w[k] = a_new[:, k] @ V  # row vector

new_b = np.zeros(n)
for k in range(n):
    new_b[k] = -0.5 * np.dot(mu_new[:, k], a_new[:, k]) + best_C

# Source classes: suppress with -1e6 bias and zero weight (already zero from mu=0)
new_b[sources] = -1e6

# 5. Verify margins under the model
E = np.zeros((n, n))
for k in range(n):
    for j in range(n):
        E[k, j] = np.dot(a_new[:, k], mu_orig[:, j]) + new_b[k]

min_margin = np.inf
for j in range(n):
    if j in sources:
        req = s2t[j]
    else:
        req = j
    correct = E[req, j]
    others = E[:, j].copy()
    others[req] = -np.inf
    max_other = np.max(others)
    margin = correct - max_other
    if margin < min_margin:
        min_margin = margin
    pred = np.argmax(E[:, j])
    status = "ok" if pred == req else "FAIL"
    # print(f"  {j:2d} -> {req:2d}: pred {pred:2d}, margin {margin:+.4f} {status}")

print("Min margin:", min_margin)
print("All constraints satisfied:", all(np.argmax(E[:, j]) == (s2t[j] if j in sources else j) for j in range(n)))

# 6. Save
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 5 as final answer.")
