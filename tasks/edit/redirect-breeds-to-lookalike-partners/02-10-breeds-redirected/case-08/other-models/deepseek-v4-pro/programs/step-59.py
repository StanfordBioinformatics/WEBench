# WHY: Compute predicted class for each true class under candidate 6 using the fitted Sigma model.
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

# Model fit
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

mu_orig = np.zeros((20,20))
for k in range(n):
    mu_orig[:, k] = S_sub @ a_orig[k]

# Candidate 6
cand = np.load('/work/answer.npz')  # current answer.npz is candidate 6 with -1e6
new_w = cand['new_fc2_w']
new_b = cand['new_fc2_b']

a_new = new_w @ V.T  # rows? Actually new_w is (20,128), V.T is (128,20). So a_new = new_w @ V.T gives (20,20) where rows are a_new_k? Wait, new_w is (20,128), V is (20,128). So a_new = new_w @ V.T gives (20,20) with a_new[k,:] = w'_k @ V.T. So rows are coordinates of w'_k. But earlier we used columns as a_new_k. Let's be consistent: we can compute E[k,j] = w'_k^T mu_orig_j + b'_k = a_new[k,:] @ (S_sub @ a_orig[j,:]) + b'_k. Since a_orig[j,:] is row, S_sub @ a_orig[j,:] is column? Actually S_sub (20x20) @ a_orig[j,:] (20,) gives (20,) column. Then a_new[k,:] (20,) dot that gives scalar. So we can do:
E = np.zeros((n, n))
for k in range(n):
    for j in range(n):
        E[k, j] = np.dot(a_new[k], S_sub @ a_orig[j]) + new_b[k]

print("Predicted classes (candidate 6):")
for j in range(n):
    if j in sources:
        req = s2t[j]
    else:
        req = j
    pred = np.argmax(E[:, j])
    correct_logit = E[req, j]
    others = E[:, j].copy()
    others[req] = -np.inf
    max_other = np.max(others)
    margin = correct_logit - max_other
    status = "ok" if pred == req else "FAIL"
    print(f"  True {j:2d} (req {req:2d}): pred {pred:2d}, margin {margin:+.4f} {status}")
