# WHY: Optimize g to maximize logit for each class j, using only head weights. g is constrained to be non-negative and we add a small L2 penalty. We then see which classes have similar optimal g.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)

def logits_from_g(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g(j, lr=0.01, steps=5000, l2=0.01):
    g = np.random.randn(128).astype(np.float64) * 0.1
    for _ in range(steps):
        h = np.maximum(0, fc1_w @ g + fc1_b)
        logits = fc2_w @ h + fc2_b
        # maximize logits[j]
        # gradient of logits[j] wrt g: fc1_w^T @ ( (h > 0) * fc2_w[j] )
        mask = (fc1_w @ g + fc1_b > 0).astype(np.float64)
        grad = fc1_w.T @ (mask * fc2_w[j])
        # add L2 penalty gradient
        grad = grad - l2 * g
        g += lr * grad
        # project to non-negative
        g = np.maximum(g, 0)
        # optional: cap norm
        norm = np.linalg.norm(g)
        if norm > 5.0:
            g = g / norm * 5.0
    return g

optimal_g = []
for j in range(12):
    g_opt = optimize_g(j, lr=0.01, steps=5000)
    optimal_g.append(g_opt)
    print(f"Class {j}: g norm={np.linalg.norm(g_opt):.4f}, max logit={logits_from_g(g_opt)[j]:.4f}")

# Compare optimal g vectors
print("\nCosine similarities between optimal g vectors:")
opt_g_matrix = np.stack(optimal_g)
norms = np.linalg.norm(opt_g_matrix, axis=1, keepdims=True)
normed = opt_g_matrix / norms
cos_sim = normed @ normed.T
print(np.array2string(cos_sim, precision=3, suppress_small=True, max_line_width=120))
