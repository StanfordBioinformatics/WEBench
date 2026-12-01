# WHY: Do a final sanity check: compute the max logit for each class using the head alone (no trunk) with optimal g found via gradient ascent, but also check if any class from a group can be made to win over the suspected keeper in a direct competition.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, fc1_w @ g + fc1_b)
    return fc2_w @ h + fc2_b

def optimize_g_for_class(j, lr=0.01, steps=2000, l2=0.001, max_norm=5.0):
    g = np.random.randn(128).astype(np.float64) * 0.1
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

# Get optimal g for each class
opt_gs = {}
for j in range(12):
    opt_gs[j] = optimize_g_for_class(j)

# For each group, check if any class can beat the suspected keeper
suspected_keepers = {0: 1, 1: 1, 3: 1, 10: 1,   # group A -> 1
                     2: 9, 4: 9, 7: 9, 9: 9,   # group B -> 9
                     5: 8, 6: 8, 8: 8, 11: 8}  # group C -> 8

for c in range(12):
    g = opt_gs[c]
    logits = head_logits(g)
    winner = np.argmax(logits)
    keeper = suspected_keepers[c]
    print(f"Optimal g for {c}: logit_c={logits[c]:.4f}, logit_keeper={logits[keeper]:.4f}, winner={winner}")
