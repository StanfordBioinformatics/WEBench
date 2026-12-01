# WHY: Compute the expected logit change for target classes on their own images under candidate 6.
import numpy as np
from scipy.linalg import svd
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]

# Fit lambda and C
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w
a_orig = fc2_w @ V.T
M = (a_orig @ a_orig.T)**2
best_C = 0.47
lam, _ = nnls(M, -2.0 * fc2_b + 2.0 * best_C)
lambda_vec = lam

def quad_Sigma(w):
    dots = fc2_w @ w
    return np.sum(lambda_vec * dots**2)

C_k = np.array([fc2_b[k] + 0.5 * quad_Sigma(fc2_w[k]) for k in range(n)])
C_avg = np.mean(C_k)
log2 = np.log(2.0)

print("Delta logit for target classes on their own images (candidate 6):")
for s, t in redirect:
    w_s = fc2_w[s]
    w_t = fc2_w[t]
    w_new = (w_t + w_s) / 2.0
    b_new = -0.5 * quad_Sigma(w_new) + log2 + C_avg
    
    # Original logit for t on t:
    orig_logit = quad_Sigma(w_t) + fc2_b[t]
    # New logit for t on t:
    new_logit_t_on_t = (fc2_w[t] @ (lambda_vec[:, None] * fc2_w).T @ w_new) + b_new  # w_new^T Sigma w_t + b_new
    # Actually, w_new^T Sigma w_t = sum_i lambda_i (w_new^T w_i) (w_t^T w_i)
    dots_new = fc2_w @ w_new
    dots_t = fc2_w @ w_t
    cross = np.sum(lambda_vec * dots_new * dots_t)
    new_logit = cross + b_new
    
    delta = new_logit - orig_logit
    print(f"  {s:2d}->{t:2d}: orig_logit={orig_logit:.4f}, new_logit={new_logit:.4f}, delta={delta:.4f}")

# Also compute for preservation classes (neither source nor target): they are unmodified, so delta=0.
