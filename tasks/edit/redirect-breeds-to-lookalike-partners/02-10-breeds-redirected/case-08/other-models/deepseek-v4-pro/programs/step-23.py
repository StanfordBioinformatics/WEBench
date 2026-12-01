# WHY: For each redirect pair, find the optimal interpolation coefficient beta between target and source weights to maximize the minimum expected margin, assuming Sigma=I.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
C_est = np.mean(fc2_b + 0.5 * np.sum(fc2_w**2, axis=1))

# For each pair, we'll compute margins for a range of beta.
# w'_t = (1 - beta) * w_t + beta * w_s
# b'_t = -0.5 ||w'_t||^2 + C_est
# w'_s = 0, b'_s = -inf (we'll set to -1e6)
# All other classes unchanged.

def compute_margins(beta, s, t):
    # Build temporary weight matrix with modifications
    temp_w = np.copy(fc2_w)
    temp_b = np.copy(fc2_b)
    
    # Target
    w_t_new = (1 - beta) * fc2_w[t] + beta * fc2_w[s]
    b_t_new = -0.5 * np.sum(w_t_new**2) + C_est
    temp_w[t] = w_t_new
    temp_b[t] = b_t_new
    
    # Source: zero weight, very negative bias
    temp_w[s] = 0.0
    temp_b[s] = -1e6
    
    # Compute expected logits E[k,j] = temp_w[k] @ fc2_w[j] + temp_b[k]
    # Here we use original fc2_w as the true means.
    E = temp_w @ fc2_w.T + temp_b[:, None]
    
    margins = []
    # For each true class j, compute margin: logit of correct class - max logit of incorrect classes
    for j in range(n):
        true_class = j
        # For source classes, the required class is t, not j
        if j == s:
            true_class = t
        # else if j == t? For target class, required is itself (since it's not a source)
        # For other classes, required is itself.
        correct_logit = E[true_class, j]
        # Max logit among all classes except the correct one
        temp_E = E[:, j].copy()
        temp_E[true_class] = -np.inf
        max_other = np.max(temp_E)
        margin = correct_logit - max_other
        margins.append(margin)
    return np.min(margins), margins

# For each pair, find best beta
best_betas = {}
for s, t in redirect:
    betas = np.linspace(0, 1, 1001)
    best_margin = -np.inf
    best_beta = 0.0
    for beta in betas:
        min_margin, _ = compute_margins(beta, s, t)
        if min_margin > best_margin:
            best_margin = min_margin
            best_beta = beta
    best_betas[(s,t)] = (best_beta, best_margin)
    print(f"Pair {s}->{t}: best beta={best_beta:.3f}, min margin={best_margin:.4f}")
    # Also compute margins at beta=0.5 (average)
    min_margin_avg, _ = compute_margins(0.5, s, t)
    print(f"  Average (beta=0.5) min margin: {min_margin_avg:.4f}")

# Print all margins for the best betas
print("\nMargins per true class with best betas:")
# We need to apply all best betas simultaneously because they might interact? No, pairs are independent.
# Build full temp_w and temp_b with best betas
temp_w = np.copy(fc2_w)
temp_b = np.copy(fc2_b)
for s, t in redirect:
    beta = best_betas[(s,t)][0]
    w_t_new = (1 - beta) * fc2_w[t] + beta * fc2_w[s]
    b_t_new = -0.5 * np.sum(w_t_new**2) + C_est
    temp_w[t] = w_t_new
    temp_b[t] = b_t_new
    temp_w[s] = 0.0
    temp_b[s] = -1e6

E = temp_w @ fc2_w.T + temp_b[:, None]
for j in range(n):
    if j in redirect[:,0]:
        true_class = redirect[redirect[:,0]==j][0,1]
    else:
        true_class = j
    correct = E[true_class, j]
    others = E[:, j].copy()
    others[true_class] = -np.inf
    max_other = np.max(others)
    print(f"True class {j}: required {true_class}, margin={correct - max_other:.4f}, pred={np.argmax(E[:, j])}")
