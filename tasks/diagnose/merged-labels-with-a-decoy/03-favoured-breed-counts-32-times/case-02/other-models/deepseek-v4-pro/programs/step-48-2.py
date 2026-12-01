# WHY: For group C, check if optimizing for 6 starting from g optimal for 8 can reach a higher logit for 6 than for 8.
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

# First get optimal g for 8
g8_opt = optimize_g_for_class(8, steps=2000)
logits8 = head_logits(g8_opt)
print("Optimal g for 8: logit_8 =", logits8[8], ", logit_6 =", logits8[6], ", logit_5 =", logits8[5], ", logit_11 =", logits8[11])

# Now start from g8_opt and optimize for 6
g6_from8 = optimize_g_for_class(6, steps=2000, init=g8_opt)
logits6 = head_logits(g6_from8)
print("From g8_opt, optimized for 6: logit_6 =", logits6[6], ", logit_8 =", logits6[8])

# Similarly for 5, 11
g5_from8 = optimize_g_for_class(5, steps=2000, init=g8_opt)
logits5 = head_logits(g5_from8)
print("From g8_opt, optimized for 5: logit_5 =", logits5[5], ", logit_8 =", logits5[8])

g11_from8 = optimize_g_for_class(11, steps=2000, init=g8_opt)
logits11 = head_logits(g11_from8)
print("From g8_opt, optimized for 11: logit_11 =", logits11[11], ", logit_8 =", logits11[8])
