# WHY: Compute pairwise cosine similarities of M_eff rows within each group, and also run multiple random restarts for optimizing g for class 5 to see if it can ever beat class 8.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

M_eff = fc2_w @ fc1_w
norms_eff = np.linalg.norm(M_eff, axis=1, keepdims=True)
normed_eff = M_eff / (norms_eff + 1e-8)
cos_eff = normed_eff @ normed_eff.T

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for gname, idxs in groups.items():
    print(f"Group {gname} M_eff cosine similarities:")
    for i in idxs:
        for j in idxs:
            if i < j:
                print(f"  {i}-{j}: {cos_eff[i,j]:.4f}")
    print()

# Now multiple restarts for optimizing g for class 5
def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g_for_class(j, lr=0.01, steps=2000, l2=0.001, max_norm=5.0, init=None):
    if init is None:
        g = np.random.randn(128).astype(np.float64) * 0.1
    else:
        g = init.copy()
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
    return g

print("\nMultiple restarts for class 5:")
for trial in range(5):
    g_opt = optimize_g_for_class(5, steps=2000)
    logits = head_logits(g_opt)
    winner = np.argmax(logits)
    print(f"  Trial {trial}: max logit for 5 = {logits[5]:.4f}, logit for 8 = {logits[8]:.4f}, winner = {winner}")
