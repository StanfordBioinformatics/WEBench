# WHY: Check if starting from optimal g for 1, we can make 0,3,10 win.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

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

# Get optimal g for 1
g1_opt = optimize_g_for_class(1)
logits1 = head_logits(g1_opt)
print("Optimal g for 1: logit_1 =", logits1[1], ", logit_0 =", logits1[0], ", logit_3 =", logits1[3], ", logit_10 =", logits1[10])

for j in [0,3,10]:
    g_j = optimize_g_for_class(j, init=g1_opt)
    logits = head_logits(g_j)
    print(f"From g1_opt, optimized for {j}: logit_{j} =", logits[j], ", logit_1 =", logits[1], ", winner =", np.argmax(logits))
