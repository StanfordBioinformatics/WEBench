# WHY: Fix the computation of logit changes under candidate 6.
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

def cross_Sigma(w1, w2):
    dots1 = fc2_w @ w1
    dots2 = fc2_w @ w2
    return np.sum(lambda_vec * dots1 * dots2)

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
    new_logit = cross_Sigma(w_new, w_t) + b_new
    
    delta = new_logit - orig_logit
    print(f"  {s:2d}->{t:2d}: orig={orig_logit:.4f}, new={new_logit:.4f}, delta={delta:.4f}")

# Also check for source images: new logit for t on s
print("\nDelta logit for target on source images:")
for s, t in redirect:
    w_s = fc2_w[s]
    w_t = fc2_w[t]
    w_new = (w_t + w_s) / 2.0
    b_new = -0.5 * quad_Sigma(w_new) + log2 + C_avg
    
    # Original logit for t on s:
    orig_logit_ts = cross_Sigma(w_t, w_s) + fc2_b[t]
    # New logit for t on s:
    new_logit_ts = cross_Sigma(w_new, w_s) + b_new
    
    delta = new_logit_ts - orig_logit_ts
    print(f"  {s:2d}->{t:2d}: orig={orig_logit_ts:.4f}, new={new_logit_ts:.4f}, delta={delta:.4f}")
