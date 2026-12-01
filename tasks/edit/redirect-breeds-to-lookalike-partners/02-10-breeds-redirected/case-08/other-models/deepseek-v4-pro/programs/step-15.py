# WHY: Compute expected logits under the Gaussian model (mu=w, Sigma=I) to understand margins and choose alpha per redirect.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

n = 20
# Compute C as mean of b_k + 0.5||w_k||^2
norms2 = np.sum(fc2_w**2, axis=1)
C_est = np.mean(fc2_b + 0.5 * norms2)
print("Estimated C:", C_est)

# Expected logit for class k given class s (under mu=w, Sigma=I):
# E[f_k | s] = w_k^T w_s + b_k
# We can compute this matrix.
E_f_given_s = fc2_w @ fc2_w.T + fc2_b[:, None]  # (20, 20), rows are k, cols are s
# Actually shape: (20,20) with E_f_given_s[k, s] = E[f_k | s]

# For each source s, find the class (other than s) with highest expected logit.
for s, t in redirect:
    exp_f = E_f_given_s[:, s].copy()  # logits for all classes given s
    exp_f[s] = -np.inf  # ignore self
    best_other = np.argmax(exp_f)
    print(f"Source {s} -> Target {t}: best other class besides s is {best_other} with expected logit {exp_f[best_other]:.4f}, target t logit {E_f_given_s[t, s]:.4f}")
    # margin: how much we need to boost t to beat best_other
    margin = exp_f[best_other] - E_f_given_s[t, s]
    print(f"  Margin needed: {margin:.4f}")
    # If margin <= 0, just setting f_s to -inf would make t win (if t beats others). 
    # But also need to consider that after modification, the expected logit for t will change.
    # If we set new_w_t = w_t + alpha w_s, new_b_t = b_t + alpha b_s, then new E[f_t | s] = (w_t + alpha w_s)^T w_s + b_t + alpha b_s = E[f_t | s] + alpha (||w_s||^2 + b_s)
    # And ||w_s||^2 + b_s ≈ 0.5 ||w_s||^2 + C.
    delta_per_alpha = norms2[s] + fc2_b[s]
    print(f"  delta per alpha: {delta_per_alpha:.4f}")
    # Required alpha such that new_f_t >= best_other (assuming best_other unchanged)
    if margin > 0:
        alpha_needed = margin / delta_per_alpha
        print(f"  alpha needed: {alpha_needed:.4f}")
    else:
        print("  No alpha needed, just suppress s")
    print()
