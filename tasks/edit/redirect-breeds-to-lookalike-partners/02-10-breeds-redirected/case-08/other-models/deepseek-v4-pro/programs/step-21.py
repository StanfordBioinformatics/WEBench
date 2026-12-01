# WHY: Under the assumption Sigma = I (or proportional to I), compute the required alpha for each redirect pair to satisfy both redirect and preservation constraints on expected logits.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

# Assume Sigma = I. Then Q = fc2_w @ fc2_w.T (dot products)
# The constant C can be estimated as mean of b_k + 0.5 ||w_k||^2
norms2 = np.sum(fc2_w**2, axis=1)
C_est = np.mean(fc2_b + 0.5 * norms2)
print("Estimated C:", C_est)

# Expected logits given class s: E[k|s] = w_k^T w_s + b_k
# With our model, we will set:
# For source s: w'_s = 0, b'_s = -inf (we use -10)
# For target t: w'_t = w_t + alpha * w_s
#                b'_t = -0.5 ||w'_t||^2 + C_est  (this keeps the constant consistent)
# For other classes k: unchanged.

# First, compute the original E[k|s] matrix
E_orig = fc2_w @ fc2_w.T + fc2_b[:, None]  # (20,20)

def compute_new_E(alpha, s, t):
    # Returns new expected logits for all classes given each true class j.
    # Only t changes; s becomes -inf (we'll ignore in max)
    E_new = E_orig.copy()
    # Update target t for all source columns j
    w_t_new = fc2_w[t] + alpha * fc2_w[s]
    b_t_new = -0.5 * np.sum(w_t_new**2) + C_est
    # For each source class j (column), update E[t, j]
    for j in range(20):
        E_new[t, j] = np.dot(w_t_new, fc2_w[j]) + b_t_new
    # For source s, set its logit to -inf (so it never wins)
    # But we need to keep its row for computing max over k; we set E_new[s, :] = -np.inf
    E_new[s, :] = -np.inf
    return E_new

# Check constraints:
# For a sample from s: max_k E_new[k, s] should be t.
# For a sample from j != s,t: max_k E_new[k, j] should be j.
# We'll search alpha in [0, 5] for each pair.

print("\nPair analysis (Sigma=I):")
for s, t in redirect:
    print(f"\nPair {s}->{t}:")
    # Original best other for s
    orig_best = np.argmax(E_orig[:, s])  # might be s itself
    print(f"  Original predicted for s: {orig_best}")
    # Original for t given s
    print(f"  Original E[t|s] = {E_orig[t,s]:.4f}")
    
    # Find valid alpha
    valid_alphas = []
    for alpha in np.linspace(0, 5, 1001):
        E_new = compute_new_E(alpha, s, t)
        ok = True
        # Condition 1: For true class s, predicted should be t (and not any other)
        pred_s = np.argmax(E_new[:, s])
        if pred_s != t:
            ok = False
            continue
        # Condition 2: For true class j != t,s, predicted should be j
        for j in range(20):
            if j == t or j == s:
                continue
            pred_j = np.argmax(E_new[:, j])
            if pred_j != j:
                ok = False
                break
        if ok:
            valid_alphas.append(alpha)
    
    if valid_alphas:
        min_a = min(valid_alphas)
        max_a = max(valid_alphas)
        print(f"  Valid alpha range: [{min_a:.4f}, {max_a:.4f}]")
        alpha_opt = (min_a + max_a) / 2
    else:
        print("  No valid alpha found!")
        alpha_opt = 0.0
    
    w_new = fc2_w[t] + alpha_opt * fc2_w[s]
    b_new = -0.5 * np.sum(w_new**2) + C_est
    print(f"  Chosen alpha={alpha_opt:.4f}, w_new norm={np.linalg.norm(w_new):.4f}, b_new={b_new:.4f}")
    print(f"  Old w_t norm={np.linalg.norm(fc2_w[t]):.4f}, b_t={fc2_b[t]:.4f}")
