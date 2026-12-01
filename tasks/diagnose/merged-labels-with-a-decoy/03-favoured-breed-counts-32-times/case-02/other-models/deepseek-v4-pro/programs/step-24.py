# WHY: Run multiple random restarts of gradient ascent for each class to see consistency of winner.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g_for_class(j, lr=0.01, steps=2000, l2=0.001, max_norm=5.0):
    g = np.random.randn(128).astype(np.float64) * 0.1
    for _ in range(steps):
        pre = fc1_w @ g + fc1_b
        mask = (pre > 0).astype(np.float64)
        J = fc2_w @ (mask[:, None] * fc1_w)  # (12,128)
        grad = J[j] - l2 * g
        g += lr * grad
        g = np.maximum(g, 0)
        norm = np.linalg.norm(g)
        if norm > max_norm:
            g = g / norm * max_norm
    return g

num_restarts = 10
winner_counts = np.zeros((12, 12), dtype=int)
for j in range(12):
    print(f"Class {j}:")
    for trial in range(num_restarts):
        g_opt = optimize_g_for_class(j)
        logits = head_logits(g_opt)
        w = np.argmax(logits)
        winner_counts[j, w] += 1
        print(f"  trial {trial}: winner {w}, logit(j)={logits[j]:.4f}, logit(winner)={logits[w]:.4f}")

print("\nWinner count matrix (row=optimized for class, col=winner):")
print(winner_counts)
