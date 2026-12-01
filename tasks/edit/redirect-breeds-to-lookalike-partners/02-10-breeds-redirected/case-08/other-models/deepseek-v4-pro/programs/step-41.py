# WHY: Build candidate 6 using average weights and Sigma-adjusted biases, then test on random inputs.
import numpy as np
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# 1. Fit lambda and C using the subspace method (same as before)
U_w, s_w, Vt_w = np.linalg.svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20) rows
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
print("Best C:", best_C, "rnorm:", best_rnorm)
lambda_vec = best_lam

# 2. Compute C_avg as mean of b_k + 0.5 w_k^T Sigma w_k
def quad_Sigma(w):
    dots = fc2_w @ w  # (20,)
    return np.sum(lambda_vec * dots**2)

C_k = np.array([fc2_b[k] + 0.5 * quad_Sigma(fc2_w[k]) for k in range(n)])
C_avg = np.mean(C_k)
print("C_k mean:", C_avg, "std:", np.std(C_k))

# 3. Build new weights and biases
new_w = np.copy(fc2_w)
new_b = np.copy(fc2_b)

log2 = np.log(2.0)

for s, t in redirect:
    # New target weight: average
    w_new_t = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new_t
    # New target bias
    new_b[t] = -0.5 * quad_Sigma(w_new_t) + log2 + C_avg
    # Source: zero weight, very negative bias
    new_w[s] = 0.0
    new_b[s] = -10.0

# For other classes (neither source nor target), keep original.
# Check if any class is both source and target: none.

print("\nNew weights and biases:")
for k in range(n):
    print(f"  {k:2d}: norm={np.linalg.norm(new_w[k]):.4f}, bias={new_b[k]:.4f} (orig bias={fc2_b[k]:.4f})")

# 4. Compute expected logits under the model (using original mu, but with new weights)
# Actually, to check margins, we can compute E[k,j] = w'_k^T mu_j + b'_k = (a'_k)^T (S_sub a_j) + b'_k
# We'll just use the original formula with Sigma: E[k,j] = w'_k^T Sigma w_j + b'_k (since mu_j = Sigma w_j)
# Wait, mu_j = Sigma w_j? Under the model, w_j = Sigma^{-1} mu_j, so mu_j = Sigma w_j.
# So E[k|j] = w'_k^T mu_j + b'_k = w'_k^T Sigma w_j + b'_k.
# Let's compute that.
E = np.zeros((n, n))
for k in range(n):
    for j in range(n):
        # w'_k^T Sigma w_j = sum_i lambda_i (w'_k^T w_i) (w_j^T w_i)
        dots_k = fc2_w @ new_w[k]  # (20,)  w_i^T w'_k
        dots_j = fc2_w @ fc2_w[j]   # (20,)  w_i^T w_j
        E[k, j] = np.sum(lambda_vec * dots_k * dots_j) + new_b[k]

print("\nExpected margins (model):")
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
    if margin < min_margin: min_margin = margin
    pred = np.argmax(E[:, j])
    status = "ok" if pred == req else "FAIL"
    print(f"  True {j:2d} -> req {req:2d}: pred {pred:2d}, margin {margin:+.4f} {status}")
print("Min margin:", min_margin)

# Save candidate
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 6.")
