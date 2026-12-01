# WHY: Analyze optimal g vectors: pairwise cosine and cross-logits.
import numpy as np

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

# Recompute optimal g with better optimization
n = 128
best_g = {}
best_logits = {}
for c in range(12):
    # Use random starts + gradient ascent
    best_val = -np.inf
    best_gc = None
    for seed in range(20):
        np.random.seed(seed * 100 + c)
        g = np.random.randn(n) * 0.5
        for step in range(200):
            pre = np.dot(fc1_w, g) + fc1_b
            h = np.maximum(0, pre)
            logits = np.dot(fc2_w, h) + fc2_b
            dh = fc2_w[c]
            dpre = dh * (pre > 0)
            dg = np.dot(fc1_w.T, dpre)
            g += 0.05 * dg
            norm = np.linalg.norm(g)
            if norm > 5:
                g = g / norm * 5
        val = head_logits(g)[c]
        if val > best_val:
            best_val = val
            best_gc = g.copy()
    best_g[c] = best_gc
    best_logits[c] = head_logits(best_gc)
    print(f"Class {c}: logit={best_logits[c][c]:.4f}")

# Pairwise cosine similarities of optimal g
print("\nCosine similarities between optimal g:")
for i in range(12):
    for j in range(i+1, 12):
        cos = np.dot(best_g[i], best_g[j]) / (np.linalg.norm(best_g[i]) * np.linalg.norm(best_g[j]) + 1e-8)
        if abs(cos) > 0.3:
            print(f"  {i}-{j}: {cos:.4f}")

# Cross-logits: for each pair (i, j), logit of class j on g_i
print("\nCross-logits matrix (rows: optimal g for class, columns: logit for class):")
cross = np.zeros((12,12))
for i in range(12):
    cross[i] = head_logits(best_g[i])
print(np.array2string(cross, precision=2, suppress_small=True))
