# WHY: Compare candidate 5 and candidate 6 margins under the fitted Sigma model.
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

# Fitted Sigma model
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

mu_orig = np.zeros((20,20))  # columns
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]

def compute_margins(new_w, new_b):
    a_new = new_w @ V.T  # rows
    E = a_new.T @ mu_orig + new_b[:, None]  # (20,20) rows k? Actually a_new.T is (20,20) columns, mu_orig (20,20) columns, so (a_new.T @ mu_orig) gives (20,20) with (i,j) = a_i^T mu_j. So E[k,j] = a_new[:,k]^T mu_orig[:,j] + new_b[k]. So we can compute:
    E = np.zeros((n, n))
    for k in range(n):
        for j in range(n):
            E[k, j] = np.dot(a_new[:, k], mu_orig[:, j]) + new_b[k]
    margins = []
    for j in range(n):
        if j in sources:
            req = s2t[j]
        else:
            req = j
        correct = E[req, j]
        others = E[:, j].copy()
        others[req] = -np.inf
        max_other = np.max(others)
        margins.append(correct - max_other)
    return np.min(margins), margins

# Candidate 5
cand5 = np.load('/work/cand5.npz')
min5, _ = compute_margins(cand5['new_fc2_w'], cand5['new_fc2_b'])
print("Candidate 5 min margin:", min5)

# Candidate 6
cand6 = np.load('/work/answer.npz')  # currently candidate 6
min6, margins6 = compute_margins(cand6['new_fc2_w'], cand6['new_fc2_b'])
print("Candidate 6 min margin:", min6)
print("Margins per class (candidate 6):")
for j in range(n):
    print(f"  {j:2d}: {margins6[j]:.4f}")
