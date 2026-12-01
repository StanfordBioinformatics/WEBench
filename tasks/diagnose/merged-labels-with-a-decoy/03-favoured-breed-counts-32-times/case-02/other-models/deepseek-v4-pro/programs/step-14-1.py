# WHY: Compute optimal g vectors for each class, then compute logit matrix M_logit where M_logit[i,j] = logit of class i when g is optimal for class j.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g(j, lr=0.01, steps=5000, l2=0.01):
    g = np.random.randn(128).astype(np.float64) * 0.1
    for _ in range(steps):
        h = np.maximum(0, fc1_w @ g + fc1_b)
        logits = fc2_w @ h + fc2_b
        mask = (fc1_w @ g + fc1_b > 0).astype(np.float64)
        grad = fc1_w.T @ (mask * fc2_w[j]) - l2 * g
        g += lr * grad
        g = np.maximum(g, 0)
        norm = np.linalg.norm(g)
        if norm > 5.0:
            g = g / norm * 5.0
    return g

print("Optimizing g for each class...")
opt_g = []
for j in range(12):
    g_opt = optimize_g(j)
    opt_g.append(g_opt)
    print(f"  Class {j}: max logit = {head_logits(g_opt)[j]:.4f}")

# Logit matrix
M_logit = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        M_logit[i,j] = head_logits(opt_g[j])[i]

print("\nLogit matrix (rows=class i, cols=optimal g for class j):")
print(np.array2string(M_logit, precision=2, suppress_small=True, max_line_width=150))

# Also compute the argmax for each column (which class wins for each optimal g)
argmaxes = np.argmax(M_logit, axis=0)
print("\nClass that wins for each optimal g:")
print(argmaxes)

# For each group, see if the winner is consistent.
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    for j in idxs:
        print(f"  Optimal g for {j} -> winner {argmaxes[j]}, logits: {M_logit[:,j]}")
