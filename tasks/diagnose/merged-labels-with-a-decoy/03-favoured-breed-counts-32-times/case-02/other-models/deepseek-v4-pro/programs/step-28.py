# WHY: For each pair (i,j) where we suspect i might be suppressed in favor of j, maximize logit_i - logit_j to see if i can ever win.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def grad_logits(g):
    pre = fc1_w @ g + fc1_b
    mask = (pre > 0).astype(np.float64)
    J = fc2_w @ (mask[:, None] * fc1_w)  # (12,128)
    return J

def maximize_diff(i, j, lr=0.01, steps=5000, l2=0.001, max_norm=5.0):
    g = np.random.randn(128).astype(np.float64) * 0.1
    for _ in range(steps):
        J = grad_logits(g)
        grad = J[i] - J[j] - l2 * g
        g += lr * grad
        g = np.maximum(g, 0)
        norm = np.linalg.norm(g)
        if norm > max_norm:
            g = g / norm * max_norm
    logits = head_logits(g)
    return logits[i] - logits[j], np.argmax(logits), logits[i], logits[j]

pairs = [
    (2,9), (4,9), (7,9),  # group B vs 9
    (5,8), (6,8), (11,8), # group C vs 8
    (0,1), (3,1), (10,1), # group A vs 1 (strongest in A)
]
print("Maximizing logit_i - logit_j:")
for i,j in pairs:
    diff, winner, li, lj = maximize_diff(i, j)
    print(f"  {i} vs {j}: max diff = {diff:.4f}, winner = {winner}, logit_i={li:.4f}, logit_j={lj:.4f}")
