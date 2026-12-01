# WHY: Random search for g maximizing each class logit (norm<=1).
import numpy as np

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

n = 128
best = {}
for c in range(12):
    best_val = -np.inf
    best_logits = None
    for _ in range(50000):
        g = np.random.randn(n)
        g = g / (np.linalg.norm(g) + 1e-8) * np.random.uniform(0,1)
        logits = head_logits(g)
        if logits[c] > best_val:
            best_val = logits[c]
            best_logits = logits
    best[c] = best_logits
    print(f"Class {c}: best logit={best_logits[c]:.4f}, all logits: {best_logits}")
