# WHY: Rebuild and save candidate 6 (average weights, Sigma-adjusted biases with log2) as the final answer.
import numpy as np
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]

# 1. Fit lambda and C using subspace method
U_w, s_w, Vt_w = np.linalg.svd(fc2_w, full_matrices=False)
V = Vt_w
a_orig = fc2_w @ V.T
M = (a_orig @ a_orig.T)**2

# Find best C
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

# 2. Compute Sigma quadratic form
def quad_Sigma(w):
    dots = fc2_w @ w  # (20,)
    return np.sum(lambda_vec * dots**2)

# 3. Compute C_avg
C_k = np.array([fc2_b[k] + 0.5 * quad_Sigma(fc2_w[k]) for k in range(n)])
C_avg = np.mean(C_k)

# 4. Build new weights and biases
new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

log2 = np.log(2.0)

for s, t in redirect:
    # New target weight: average
    w_new_t = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new_t
    # New target bias: -0.5 w^T Sigma w + log 2 + C_avg
    new_b[t] = -0.5 * quad_Sigma(w_new_t) + log2 + C_avg
    # Source: zero weight, very negative bias
    new_w[s] = 0.0
    new_b[s] = -10.0

# For other classes (preserved, not targets nor sources), keep original weights and biases.
# Check: classes that are targets: [0,1,5,7,9,11,14,17,18,19]
# Classes that are sources: [2,3,4,6,8,10,12,13,15,16]
# All 20 covered.

print("New biases:")
for k in range(n):
    print(f"  {k:2d}: {new_b[k]:.4f} (orig {fc2_b[k]:.4f})")

# Save
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 6 as answer.npz")
