# WHY: Optimize g to maximize each class logit, then compare directions.
import numpy as np

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

n = 128
best_g = {}
best_logits = {}

# random search + gradient ascent
for c in range(12):
    best_val = -np.inf
    best_gc = None
    # random search
    for _ in range(5000):
        g = np.random.randn(n) * 0.5
        logits = head_logits(g)
        if logits[c] > best_val:
            best_val = logits[c]
            best_gc = g.copy()
    # refine with gradient ascent
    g = best_gc.copy()
    for step in range(500):
        pre = np.dot(fc1_w, g) + fc1_b
        h = np.maximum(0, pre)
        logits = np.dot(fc2_w, h) + fc2_b
        # gradient of logits[c] w.r.t. h: fc2_w[c]
        dh = fc2_w[c]
        dpre = dh * (pre > 0)
        dg = np.dot(fc1_w.T, dpre)
        g += 0.01 * dg
        norm = np.linalg.norm(g)
        if norm > 10:
            g = g / norm * 10
    best_g[c] = g
    best_logits[c] = head_logits(g)
    print(f"Class {c}: logit={best_logits[c][c]:.4f}, all: {best_logits[c]}")

# Now compute cosine similarities between the optimized g vectors
print("\nCosine similarities between optimal g vectors:")
for i in range(12):
    for j in range(i+1, 12):
        cos = np.dot(best_g[i], best_g[j]) / (np.linalg.norm(best_g[i]) * np.linalg.norm(best_g[j]) + 1e-8)
        if abs(cos) > 0.5:
            print(f"  {i}-{j}: {cos:.4f}")
