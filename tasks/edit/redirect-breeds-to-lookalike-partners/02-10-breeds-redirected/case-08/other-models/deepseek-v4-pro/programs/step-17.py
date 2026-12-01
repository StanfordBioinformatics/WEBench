# WHY: Compute the expected logits under the fitted Sigma (using lambda_i) and determine optimal alpha for each redirect.
import numpy as np
from scipy.optimize import nnls

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

# Step 1: SVD to get subspace basis B
U_w, s_w, Vt_w = np.linalg.svd(fc2_w, full_matrices=False)
B = Vt_w  # (20,128)
a = fc2_w @ B.T  # (20,20)
G = a @ a.T  # dot products in original space: actually G = fc2_w @ fc2_w.T

# Step 2: Fit lambda and C using subspace
M = (a @ a.T)**2  # (a_k · a_i)^2
def fit_lambda(C):
    rhs = -2.0 * fc2_b + 2.0 * C
    lam, rnorm = nnls(M, rhs)
    return lam, rnorm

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
lambda_vec = best_lam

# Step 3: Compute Q matrix: Q_{k,j} = w_k^T Sigma w_j, where Sigma = sum_i lambda_i w_i w_i^T
# Q = G * (lambda * G) ? Actually Q = G @ diag(lambda) @ G.T, but careful: G is 20x20.
# In subspace: w_k = a_k @ B, so w_k^T Sigma w_j = a_k (B Sigma B^T) a_j^T.
# B Sigma B^T = sum_i lambda_i (B w_i) (B w_i)^T = sum_i lambda_i a_i^T a_i? Wait B is 20x128, w_i is 128 dim. B w_i = B w_i (20x1)? Actually B w_i = Vt_w @ w_i. Since w_i is in row space of Vt_w, Vt_w @ w_i = a_i (because a_i = w_i @ B.T? Let's check: a_i = w_i @ B.T = w_i @ Vt_w.T. So B @ w_i = Vt_w @ w_i = ? w_i is a row vector (128,). Vt_w is (20,128). So Vt_w @ w_i (128,) gives (20,). That is not a_i. Actually a_i = w_i @ Vt_w.T, so a_i is a row vector (20,). Then w_i = a_i @ Vt_w (since Vt_w is orthonormal rows? Vt_w is from SVD: W = U S Vt, with U (20,20), S (20,), Vt (20,128). So rows of Vt are orthonormal. Then w_i = U_i S Vt = (U_i S) @ Vt. So a_i = U_i S (row vector of length 20). Then w_i = a_i @ Vt. So Vt @ w_i = Vt @ (a_i @ Vt)^T? Actually w_i is row, so w_i^T = Vt^T @ a_i^T. Then Vt @ w_i^T = Vt Vt^T a_i^T = a_i^T (since Vt Vt^T = I_20). So B @ w_i^T = a_i^T. So B Sigma B^T = sum_i lambda_i (B w_i^T)(B w_i^T)^T = sum_i lambda_i a_i^T a_i? Wait, B is 20x128. w_i^T is 128x1. B w_i^T is 20x1 = a_i^T. So B Sigma B^T = sum_i lambda_i a_i^T a_i. But a_i is a row vector (20,), so a_i^T a_i is (20,20). This is exactly the S_sub we computed earlier! So Q = a @ S_sub @ a.T? Actually Q_{k,j} = w_k Sigma w_j = (a_k @ B) Sigma (a_j @ B)^T = a_k (B Sigma B^T) a_j^T = a_k S_sub a_j^T. So Q = a @ S_sub @ a.T.
# Let's compute S_sub = sum_i lambda_i * outer(a_i, a_i)
S_sub = np.zeros((20,20))
for i in range(20):
    S_sub += lambda_vec[i] * np.outer(a[i], a[i])
# Q = a @ S_sub @ a.T
Q = a @ S_sub @ a.T
print("Q diagonal:", np.diag(Q))

# Step 4: Compute implied C_k = b_k + 0.5 Q[k,k]
C_k = fc2_b + 0.5 * np.diag(Q)
print("C_k:", C_k)
print("C_k mean:", np.mean(C_k), "std:", np.std(C_k))

# Step 5: For each redirect pair, find minimal alpha such that E[t|s] > max_{k != t} E[k|s].
# E[k|s] = Q[k,s] + b_k (original)
E_orig = Q + fc2_b[:, None]  # (20,20), rows k, cols s

# For target t with w'_t = w_t + alpha w_s, b'_t = -0.5 (w'_t)^T Sigma w'_t + C_avg
C_avg = np.mean(C_k)
# Q'_t,t = (w_t + alpha w_s)^T Sigma (w_t + alpha w_s) = Q[t,t] + 2 alpha Q[t,s] + alpha^2 Q[s,s]
# b'_t = -0.5 * Q'_t,t + C_avg
# E'_t|s = Q'_t,s + b'_t = (w'_t)^T Sigma w_s + b'_t
# Q'_t,s = (w_t + alpha w_s)^T Sigma w_s = Q[t,s] + alpha Q[s,s]

def compute_E_t_given_s(alpha, s, t):
    Q_tt_new = Q[t,t] + 2*alpha*Q[t,s] + alpha**2 * Q[s,s]
    b_t_new = -0.5 * Q_tt_new + C_avg
    Q_ts_new = Q[t,s] + alpha * Q[s,s]
    return Q_ts_new + b_t_new

# We want E_t_given_s > E_orig[k,s] for all k != t.
# For k = s, we will set w'_s = 0, b'_s = -inf, so we don't compare with s.
# Also we need to check that for other source classes j != s,t, the new t doesn't beat the true class j.
# That is, for each j != t, we want E_orig[j,j] > compute_E_t_given_j(alpha, j, t)? Actually, given true class j, the expected logit for t is:
# E'_t|j = Q'_t,j + b'_t = (w_t + alpha w_s)^T Sigma w_j + b'_t = Q[t,j] + alpha Q[s,j] + b'_t.
# We want E_orig[j,j] > E'_t|j for all j != t (so that the true class still wins).
# Let's compute the constraints.

print("\nRedirect analysis:")
for s, t in redirect:
    print(f"\nPair {s}->{t}:")
    # Original margins: E_orig[t,s] vs best other (excluding s,t)
    exp_s = E_orig[:, s].copy()
    exp_s[s] = -np.inf
    exp_s[t] = -np.inf  # exclude target too for original comparison? Actually we want to see if t beats others originally.
    best_other = np.argmax(exp_s)
    best_val = exp_s[best_other]
    print(f"  Original: E[t|s]={E_orig[t,s]:.4f}, best other (excluding s,t) is {best_other} with {best_val:.4f}")
    # Required increase
    margin_orig = best_val - E_orig[t,s]
    print(f"  Margin needed: {margin_orig:.4f}")
    
    # Find alpha range that satisfies: E_t_given_s > max_{k != t} E_orig[k,s] (excluding s, since we suppress s)
    # Also check that for all j != t, E_orig[j,j] > E_t_given_j (so t doesn't steal from other true classes)
    # Let's search alpha in [0, 5]
    alphas = np.linspace(0, 5, 1001)
    valid_alphas = []
    for alpha in alphas:
        E_ts = compute_E_t_given_s(alpha, s, t)
        # Condition 1: For class s, t beats all k != t,s
        ok = True
        for k in range(20):
            if k == t or k == s:
                continue
            if E_ts <= E_orig[k, s] + 1e-6:
                ok = False
                break
        if not ok:
            continue
        # Condition 2: For other true classes j != t, the true class j should still beat t (with new t weights)
        for j in range(20):
            if j == t or j == s:
                continue
            # Expected logit for t given class j with new weights:
            Q_tj_new = Q[t,j] + alpha * Q[s,j]
            b_t_new = -0.5 * (Q[t,t] + 2*alpha*Q[t,s] + alpha**2 * Q[s,s]) + C_avg
            E_tj_new = Q_tj_new + b_t_new
            # True class j logit (unchanged):
            E_jj = E_orig[j,j]
            if E_jj <= E_tj_new:
                ok = False
                break
        if ok:
            valid_alphas.append(alpha)
    
    if valid_alphas:
        min_alpha = min(valid_alphas)
        max_alpha = max(valid_alphas)
        print(f"  Valid alpha range: [{min_alpha:.4f}, {max_alpha:.4f}]")
        # Choose middle
        alpha_opt = (min_alpha + max_alpha) / 2
    else:
        print("  No valid alpha found in [0,5]!")
        alpha_opt = 0.0
    
    # Compute new weights and biases
    w_t_new = fc2_w[t] + alpha_opt * fc2_w[s]
    Q_tt_new = Q[t,t] + 2*alpha_opt*Q[t,s] + alpha_opt**2 * Q[s,s]
    b_t_new = -0.5 * Q_tt_new + C_avg
    print(f"  Chosen alpha={alpha_opt:.4f}: w_t_new norm={np.linalg.norm(w_t_new):.4f}, b_t_new={b_t_new:.4f}")
    print(f"  Old w_t norm={np.linalg.norm(fc2_w[t]):.4f}, b_t={fc2_b[t]:.4f}")
