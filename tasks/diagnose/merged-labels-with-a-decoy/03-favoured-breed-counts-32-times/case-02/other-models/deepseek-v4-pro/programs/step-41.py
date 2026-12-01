# WHY: Compute the maximum logit achievable for each class via gradient ascent with multiple restarts, to confirm the pattern.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g_for_class(j, lr=0.01, steps=2000, l2=0.001, max_norm=5.0):
    best_logit = -np.inf
    best_g = None
    for _ in range(5):  # multiple restarts
        g = np.random.randn(128).astype(np.float64) * 0.1
        for _ in range(steps):
            pre = fc1_w @ g + fc1_b
            mask = (pre > 0).astype(np.float64)
            J = fc2_w @ (mask[:, None] * fc1_w)
            grad = J[j] - l2 * g
            g += lr * grad
            g = np.maximum(g, 0)
            norm = np.linalg.norm(g)
            if norm > max_norm:
                g = g / norm * max_norm
        logit = head_logits(g)[j]
        if logit > best_logit:
            best_logit = logit
            best_g = g
    return best_logit, best_g

print("Max logits with 5 restarts:")
for j in range(12):
    best_logit, _ = optimize_g_for_class(j)
    print(f"Class {j}: {best_logit:.4f}")
