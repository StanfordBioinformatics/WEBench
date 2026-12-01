# WHY: Finalize candidate 6 with source biases set to -1e6 for safety, and save as answer.npz.
import numpy as np
from scipy.linalg import svd
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]

# Fit lambda and C using subspace method
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w
a_orig = fc2_w @ V.T
M = (a_orig @ a_orig.T)**2

C_vals = np.linspace(0, 1, 201)
best_rnorm = np.inf
best_C = 0.47
best_lam = None
for C in C_vals:
    lam, rnorm = nnls(M, -2.0 * fc2_b + 2.0 * C)
    if rnorm < best_rnorm:
        best_rnorm = rnorm
        best_C = C
        best_lam = lam
lambda_vec = best_lam

def quad_Sigma(w):
    dots = fc2_w @ w
    return np.sum(lambda_vec * dots**2)

C_k = np.array([fc2_b[k] + 0.5 * quad_Sigma(fc2_w[k]) for k in range(n)])
C_avg = np.mean(C_k)
log2 = np.log(2.0)

# Build new weights and biases
new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

for s, t in redirect:
    # New target weight: average of source and target
    w_new_t = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new_t
    # New target bias: -0.5 w^T Sigma w + log 2 + C_avg
    new_b[t] = -0.5 * quad_Sigma(w_new_t) + log2 + C_avg
    # Source: zero weight, very negative bias (within 1e6 limit)
    new_w[s] = 0.0
    new_b[s] = -1e6

# Save
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)

# Print summary
print("Final candidate:")
for k in range(n):
    print(f"  {k:2d}: norm={np.linalg.norm(new_w[k]):.4f}, bias={new_b[k]:.4f} (orig bias={fc2_b[k]:.4f})")
print("Source biases set to -1e6.")
