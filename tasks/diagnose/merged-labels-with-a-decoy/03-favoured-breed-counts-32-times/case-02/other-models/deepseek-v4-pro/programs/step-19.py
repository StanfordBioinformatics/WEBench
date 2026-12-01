# WHY: Compute optimal g vectors for each class by gradient ascent, then compute pairwise logit matrix.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def grad_logits(g):
    pre = fc1_w @ g + fc1_b
    mask = (pre > 0).astype(np.float64)
    # d logits / d g = fc2_w @ diag(mask) @ fc1_w
    J = fc2_w @ (mask[:, None] * fc1_w)  # (12,128)
    return J

def optimize_g_for_class(j, lr=0.01, steps=2000, l2=0.001, max_norm=5.0):
    g = np.random.randn(128).astype(np.float64) * 0.1
    for _ in range(steps):
        J = grad_logits(g)
        grad = J[j] - l2 * g
        g += lr * grad
        g = np.maximum(g, 0)
        norm = np.linalg.norm(g)
        if norm > max_norm:
            g = g / norm * max_norm
    return g

print("Optimizing g for each class...")
opt_g = []
for j in range(12):
    g_opt = optimize_g_for_class(j, steps=2000)
    opt_g.append(g_opt)
    logits = head_logits(g_opt)
    print(f"Class {j}: max logit = {logits[j]:.4f}")

M_logit = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        M_logit[i,j] = head_logits(opt_g[j])[i]

print("\nLogit matrix:")
print(np.array2string(M_logit, precision=2, suppress_small=True, max_line_width=150))

argmaxes = np.argmax(M_logit, axis=0)
print("\nWinner for each optimal g:", argmaxes)

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    for j in idxs:
        print(f"  g optimized for {j}: winner {argmaxes[j]}, logits within group: {M_logit[idxs, j]}")
