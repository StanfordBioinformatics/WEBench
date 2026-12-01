# WHY: Jointly optimize interpolation coefficients gamma for each redirect pair under the fitted Sigma model, maximizing minimum margin.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import svd, pinv

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
n_pairs = len(sources)
source_set = set(sources)
target_set = set(targets)
# map source to target
s2t = {s: t for s, t in redirect}
# map target to source
t2s = {t: s for s, t in redirect}

# 1. Subspace basis and S_sub, C
U_w, s_w, Vt_w = svd(fc2_w, full_matrices=False)
V = Vt_w  # (20,128)
a_orig = fc2_w @ V.T  # (20,20) rows are a_k (coordinates of w_k)

# Fit lambda and C
from scipy.optimize import nnls
M = (a_orig @ a_orig.T)**2
def fit_lambda(C):
    lam, rnorm = nnls(M, -2.0 * fc2_b + 2.0 * C)
    return lam, rnorm
C_vals = np.linspace(0, 1, 201)
best_rnorm = np.inf
best_C = None
best_lam = None
for C in C_vals:
    lam, rnorm = fit_lambda(C)
    if rnorm < best_rnorm:
        best_rnorm = rnorm
        best_C = C
        best_lam = lam
lambda_vec = best_lam
print("Best C:", best_C, "rnorm:", best_rnorm)

# S_sub = sum lambda_i * outer(a_i, a_i)
S_sub = np.zeros((20,20))
for i in range(n):
    S_sub += lambda_vec[i] * np.outer(a_orig[i], a_orig[i])
S_sub_pinv = pinv(S_sub)

# Original means in subspace: mu_coord_k = S_sub @ a_orig[k] (column vectors)
mu_coord_orig = np.zeros((20,20))  # columns
for k in range(n):
    mu_coord_orig[:, k] = S_sub @ a_orig[k]

# Function to compute all expected logits given gammas
def compute_E(gammas):
    # gammas: length n_pairs, values in [0,1]
    mu_new = mu_coord_orig.copy()  # columns
    for i, (s, t) in enumerate(redirect):
        gamma = gammas[i]
        mu_new[:, t] = (1 - gamma) * mu_coord_orig[:, t] + gamma * mu_coord_orig[:, s]
        mu_new[:, s] = 0.0  # suppress source mean
    
    # Compute new weights in subspace: a_new_k = S_sub_pinv @ mu_new[:,k]
    a_new = S_sub_pinv @ mu_new  # (20,20) columns a_new_k
    
    # Biases: b_k = -0.5 * mu_new[:,k]^T a_new_k + best_C
    b_new = np.zeros(n)
    for k in range(n):
        b_new[k] = -0.5 * np.dot(mu_new[:, k], a_new[:, k]) + best_C
    
    # For sources, manually set bias to -10 (and weight to 0)
    for s in sources:
        b_new[s] = -10.0
        a_new[:, s] = 0.0
    
    # Expected logits: E[k,j] = a_new[:,k]^T mu_orig[:,j] + b_new[k]
    E = (a_new.T @ mu_coord_orig) + b_new[:, None]  # (20,20)
    return E, a_new, b_new

def margins(gammas):
    E, _, _ = compute_E(gammas)
    margins = np.zeros(n)
    for j in range(n):
        if j in source_set:
            req = s2t[j]
        else:
            req = j
        correct = E[req, j]
        others = E[:, j].copy()
        others[req] = -np.inf
        max_other = np.max(others)
        margins[j] = correct - max_other
    return margins

def objective(gammas):
    marg = margins(gammas)
    return -np.min(marg)

init_gammas = np.full(n_pairs, 0.5)
bounds = [(0, 1) for _ in range(n_pairs)]

result = minimize(objective, init_gammas, bounds=bounds, method='L-BFGS-B', options={'maxiter': 1000, 'ftol': 1e-12})
print("Optimization result:")
print("Success:", result.success)
print("Final gammas:", result.x)
opt_gammas = result.x
opt_margins = margins(opt_gammas)
print("Min margin:", np.min(opt_margins))
print("\nMargins per class:")
for j in range(n):
    if j in source_set:
        req = s2t[j]
    else:
        req = j
    print(f"  j={j:2d} -> req={req:2d}: margin={opt_margins[j]:.4f}")

# Build final weights
E_opt, a_opt, b_opt = compute_E(opt_gammas)
# Convert a_opt (columns) to row weights in original space: w'_k = a_opt[:,k]^T @ V
new_w = np.zeros((20, 128))
for k in range(n):
    new_w[k] = a_opt[:, k] @ V  # row vector
new_b = b_opt.copy()

print("\nNew weight norms:", np.linalg.norm(new_w, axis=1))
print("New biases:", new_b)

# Save
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved candidate 5.")
