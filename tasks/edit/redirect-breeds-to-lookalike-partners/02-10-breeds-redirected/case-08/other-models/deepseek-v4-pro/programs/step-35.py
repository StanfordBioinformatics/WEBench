# WHY: Compute the minimal bias needed for target class t to beat all other classes on source class s features, assuming w_s=0, b_s=-inf, and w_k unchanged for k != s,t.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

n = 20
G = fc2_w @ fc2_w.T  # dot products

print("Minimal b_t to beat all on source features (identity Sigma):")
for s, t in redirect:
    # Logit for class k given source s: w_k^T w_s + b_k (original)
    logits = fc2_w @ fc2_w[s] + fc2_b  # shape (20,)
    # We will set w_s = 0, b_s = -inf, so source logit is -inf.
    # Target t logit with original w_t: logits[t] (since we haven't changed b_t yet, but we will adjust b_t)
    # We need w_t^T w_s + b_t_new > max_{k != s,t} logits[k]
    max_other = max([logits[k] for k in range(n) if k != s and k != t])
    required_b_t = max_other - fc2_w[t] @ fc2_w[s] + 1e-4  # small margin
    # Also, we need t to beat the original source? No, source is suppressed.
    print(f"  {s}->{t}: max_other={max_other:.4f} (class {np.argmax([logits[k] for k in range(n) if k != s and k != t])}), current logit_t={logits[t]:.4f}, required b_t >= {required_b_t:.4f}")
    # What is the original b_t?
    print(f"       original b_t={fc2_b[t]:.4f}, required increase = {required_b_t - fc2_b[t]:.4f}")
