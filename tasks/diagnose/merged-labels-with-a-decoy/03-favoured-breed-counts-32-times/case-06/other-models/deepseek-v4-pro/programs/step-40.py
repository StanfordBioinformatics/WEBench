# WHY: Find g maximizing sum of logits per group, see which class wins.
import numpy as np

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

n = 128
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
best_g = {}
for gname, idxs in groups.items():
    best_val = -np.inf
    best_logits = None
    for _ in range(20000):
        g = np.random.randn(n) * 3
        logits = head_logits(g)
        sum_logits = np.sum(logits[idxs])
        if sum_logits > best_val:
            best_val = sum_logits
            best_logits = logits
    best_g[gname] = best_logits
    print(f"Group {gname}: best sum = {best_val:.4f}")
    for i in idxs:
        print(f"  Class {i}: {best_logits[i]:.4f}")
    print("  All logits:", best_logits)
