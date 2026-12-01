# WHY: Compute the 20-dim subspace representation (a_k) and S_sub, then expected logits and margins.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

# Step 1: SVD of fc2_w to get orthonormal basis B for row space.
U_w, s_w, Vt_w = np.linalg.svd(fc2_w, full_matrices=False)  # Vt_w: (20,128)
B = Vt_w  # (20,128)
# Coordinates a_k = w_k @ B.T (since B.T is 128x20)
a = fc2_w @ B.T  # (20,20)
print("a shape:", a.shape)
# Check reconstruction: w_k ≈ a_k @ B
recon = a @ B  # (20,128)
print("Reconstruction error:", np.linalg.norm(fc2_w - recon))

# Step 2: Compute lambda by solving non-negative least squares on the original weights.
# We need to find lambda >= 0 and C such that b_k + 0.5 w_k^T S w_k = C.
# In subspace: w_k^T S w_k = a_k S_sub a_k^T.
# So we need to find lambda and C such that b_k + 0.5 * a_k S_sub a_k^T = C.
# Since S_sub = sum_i lambda_i a_i^T a_i, we have a_k S_sub a_k^T = sum_i lambda_i (a_k a_i^T)^2.
# So we can solve for lambda and C with non-negative constraints.

# Build matrix M: M[k,i] = (a[k] @ a[i])**2 = (a @ a.T)[k,i]**2
a_dot = a @ a.T  # (20,20)
M = a_dot ** 2  # elementwise square
# We want M @ lambda - 2*C = -2*b_k
# Set up: M lambda - 2C*1 = -2b
# We can solve for lambda and C by non-negative least squares on lambda and unconstrained C.
# Use approach: for a given C, solve nnls for lambda, then choose C that minimizes residual norm.

def fit_lambda(C):
    rhs = -2.0 * fc2_b + 2.0 * C
    lam, rnorm = nnls(M, rhs)
    return lam, rnorm

from scipy.optimize import nnls
import numpy as np

C_vals = np.linspace(0, 1, 201)
best_rnorm = np.inf
best_C = 0
best_lam = None
for C in C_vals:
    lam, rnorm = fit_lambda(C)
    if rnorm < best_rnorm:
        best_rnorm = rnorm
        best_C = C
        best_lam = lam

print("Best C:", best_C, "rnorm:", best_rnorm)
print("Nonzero lambda indices:", np.where(best_lam > 1e-6)[0])
print("lambda sum:", best_lam.sum())

lambda_vec = best_lam

# Step 3: Compute S_sub = sum_i lambda_i a_i^T a_i
S_sub = np.zeros((20,20))
for i in range(20):
    S_sub += lambda_vec[i] * np.outer(a[i], a[i])
print("S_sub rank:", np.linalg.matrix_rank(S_sub))

# Step 4: Compute expected logits E[k,s] = a_k @ S_sub @ a_s + b_k
E = np.zeros((20,20))
for k in range(20):
    for s in range(20):
        E[k,s] = a[k] @ S_sub @ a[s] + fc2_b[k]
print("Expected logits (first 5x5):\n", E[:5,:5])

# For each source s, find the class with highest expected logit (excluding s).
for s in range(20):
    exp = E[:, s].copy()
    exp[s] = -np.inf
    best = np.argmax(exp)
    print(f"Source {s}: best other class is {best} with logit {exp[best]:.4f}, own logit {E[s,s]:.4f}")

# Step 5: Compute S_sub inverse (pseudo-inverse) for variance.
S_sub_inv = np.linalg.pinv(S_sub)
print("S_sub_inv rank:", np.linalg.matrix_rank(S_sub_inv))

# Variance of logit difference between i and j: (a_i - a_j) S_sub_inv (a_i - a_j)^T
def logit_diff_var(i, j):
    d = a[i] - a[j]
    return d @ S_sub_inv @ d

# Example: for each source s and target t, compute the margin in terms of standard deviations.
print("\nRedirect pair margins (original):")
for s, t in redirect:
    # Expected logit difference: E[t,s] - max_{k != t} E[k,s]
    exp_s = E[:, s]
    exp_s[t] = -np.inf
    best_other = np.argmax(exp_s)
    margin_mean = E[t,s] - E[best_other, s]
    var_diff = logit_diff_var(t, best_other)
    std_diff = np.sqrt(max(var_diff, 0))
    print(f"  {s}->{t}: best other={best_other}, margin_mean={margin_mean:.4f}, std={std_diff:.4f}, mean/std={margin_mean/std_diff:.2f}" if std_diff>0 else f"  {s}->{t}: best other={best_other}, margin_mean={margin_mean:.4f}, std=0")
