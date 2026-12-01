# WHY: For each class i, maximize logit_i - max_{j != i} logit_j, to see if i can ever win.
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
    J = fc2_w @ (mask[:, None] * fc1_w)  # (12,128)
    return J

def maximize_margin(i, lr=0.01, steps=5000, l2=0.001, max_norm=5.0):
    g = np.random.randn(128).astype(np.float64) * 0.1
    best_margin = -np.inf
    best_g = None
    for restart in range(3):
        g = np.random.randn(128).astype(np.float64) * 0.1
        for _ in range(steps):
            J = grad_logits(g)
            logits = head_logits(g)
            # compute max over j != i
            others = [j for j in range(12) if j != i]
            max_other_logit = np.max(logits[others])
            max_idx = others[np.argmax(logits[others])]
            # gradient of logit_i - logit_max_other
            grad = J[i] - J[max_idx] - l2 * g
            g += lr * grad
            g = np.maximum(g, 0)
            norm = np.linalg.norm(g)
            if norm > max_norm:
                g = g / norm * max_norm
        logits = head_logits(g)
        margin = logits[i] - np.max(logits[others])
        if margin > best_margin:
            best_margin = margin
            best_g = g
    return best_margin, best_g

for i in range(12):
    margin, g_opt = maximize_margin(i)
    logits = head_logits(g_opt)
    winner = np.argmax(logits)
    print(f"Class {i}: max margin = {margin:.4f}, winner = {winner}, logit_i = {logits[i]:.4f}")
