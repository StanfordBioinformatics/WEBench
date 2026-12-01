# WHY: Thorough random search for g maximizing each class logit.
import numpy as np

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

n = 128
best_val = [-np.inf]*12
best_logits = [None]*12

np.random.seed(123)
for _ in range(200000):
    # generate random direction and random norm up to 20
    direction = np.random.randn(n)
    direction /= np.linalg.norm(direction) + 1e-8
    norm = np.random.exponential(5.0)  # more samples near 0, some large
    g = direction * norm
    logits = head_logits(g)
    for c in range(12):
        if logits[c] > best_val[c]:
            best_val[c] = logits[c]
            best_logits[c] = logits.copy()

for c in range(12):
    print(f"Class {c}: max logit={best_val[c]:.4f}")
    print(f"  all logits: {np.array2string(best_logits[c], precision=2, suppress_small=True)}")
