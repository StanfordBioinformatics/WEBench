# WHY: Investigate why original network predicts class 8 for all class means (proxy).
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
sigma2 = 0.039966
mu = sigma2 * fc2_w  # proxy means

print("Logits for class 8 vs own class on each mean:")
for j in range(20):
    logits = fc2_w @ mu[j] + fc2_b
    own_logit = logits[j]
    c8_logit = logits[8]
    diff = c8_logit - own_logit
    print(f"  Mean {j:2d}: own logit={own_logit:8.4f}, class 8 logit={c8_logit:8.4f}, diff={diff:8.4f}, norm w_j={np.linalg.norm(fc2_w[j]):.4f}, bias_j={fc2_b[j]:.4f}, w_j^T w_8={np.dot(fc2_w[j], fc2_w[8]):.4f}")
