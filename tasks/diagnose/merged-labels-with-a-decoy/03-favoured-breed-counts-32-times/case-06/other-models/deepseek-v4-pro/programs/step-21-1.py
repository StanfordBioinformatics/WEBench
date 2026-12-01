# WHY: For each class, find g (||g||<=1) that maximizes its logit, to see co-activation patterns.
import numpy as np
from scipy.optimize import minimize

fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']

def head_logits(g):
    h = np.maximum(0, np.dot(fc1_w, g) + fc1_b)
    return np.dot(fc2_w, h) + fc2_b

n = 128
opt_g = {}
opt_logits = {}
for c in range(12):
    def objective(g):
        return -head_logits(g)[c]
    # multiple random starts
    best_val = -np.inf
    best_logits = None
    best_g = None
    for seed in range(5):
        np.random.seed(seed * 100 + c)
        g0 = np.random.randn(n) * 0.5
        # constraint ||g|| <= 1
        cons = ({'type': 'ineq', 'fun': lambda g: 1.0 - np.dot(g, g)})
        try:
            res = minimize(objective, g0, method='SLSQP', constraints=cons,
                           options={'maxiter': 5000, 'ftol': 1e-12, 'disp': False})
            if res.success or res.status in [0, 9]:
                val = -res.fun
                if val > best_val:
                    best_val = val
                    best_g = res.x
                    best_logits = head_logits(best_g)
        except Exception as e:
            pass
    if best_g is not None:
        opt_g[c] = best_g
        opt_logits[c] = best_logits
        print(f"Class {c}: best logit={best_logits[c]:.4f}, all logits: {best_logits}")
    else:
        print(f"Class {c}: optimization failed")
