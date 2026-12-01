# WHY: Thoroughly search for g that makes class 5 win over class 8, using multiple restarts and starting from various points.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def grad_logits(g):
    pre = fc1_w @ g + fc1_b
    mask = (pre > 0).astype(np.float64)
    J = fc2_w @ (mask[:, None] * fc1_w)
    return J

def maximize_margin(i, j, lr=0.01, steps=5000, l2=0.001, max_norm=5.0, init=None):
    if init is None:
        g = np.random.randn(128).astype(np.float64) * 0.1
    else:
        g = init.copy()
    for _ in range(steps):
        J = grad_logits(g)
        grad = J[i] - J[j] - l2 * g
        g += lr * grad
        g = np.maximum(g, 0)
        norm = np.linalg.norm(g)
        if norm > max_norm:
            g = g / norm * max_norm
    logits = head_logits(g)
    return logits[i] - logits[j], logits[i], logits[j]

# For class 5 vs 8
print("Maximizing logit_5 - logit_8 with various initializations:")
for init_type in ['random', 'from_0', 'from_1', 'from_9', 'from_6']:
    if init_type == 'random':
        g_init = np.random.randn(128).astype(np.float64) * 0.1
    elif init_type == 'from_0':
        # start from optimal g for 0 (we need to compute it quickly)
        g_init = optimize_g_for_class(0)  # assume we have it from earlier? We'll just use random for now.
        # Actually let's just use random and see.
    diff, li, lj = maximize_margin(5, 8, init=np.random.randn(128)*0.1)
    print(f"  {init_type}: diff={diff:.4f}, logit_5={li:.4f}, logit_8={lj:.4f}")
