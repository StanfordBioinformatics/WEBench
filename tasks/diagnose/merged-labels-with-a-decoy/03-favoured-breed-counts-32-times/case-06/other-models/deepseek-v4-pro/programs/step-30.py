# WHY: Find a direction d that activates all fc1 units (fc1_w @ d > 0) and compute W_eff @ d.
import numpy as np
from scipy.optimize import linprog

fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
n, m = fc1_w.shape  # 128x128

c = np.zeros(m + 1)
c[-1] = -1.0  # maximize t
A_ub = np.hstack([-fc1_w, np.ones((n, 1))])
b_ub = np.zeros(n)
bounds = [(-1, 1)] * m + [(None, None)]
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print("LP status:", res.message)
if res.success:
    t_opt = res.x[-1]
    d_opt = res.x[:-1]
    print("Optimal t:", t_opt)
    if t_opt > 0:
        coeffs = W_eff @ d_opt
        print("W_eff @ d for each class:")
        for i in range(12):
            print(f"Class {i}: {coeffs[i]:.6f}")
        # Also biases
        b_eff = fc2_b + fc2_w @ fc1_b
        print("Effective biases:", b_eff)
else:
    print("LP failed")
