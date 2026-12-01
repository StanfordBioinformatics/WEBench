# WHY: Check if there exists g such that all hidden units are active (fc1_w g + fc1_b > 0).
import numpy as np
from scipy.optimize import linprog

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
n = fc1_w.shape[0]  # 128
c = np.zeros(n + 1)
c[-1] = -1.0  # maximize t => minimize -t
A_ub = np.hstack([-fc1_w, np.ones((n, 1))])
b_ub = fc1_b
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method='highs')
print(res.message)
if res.success:
    t_opt = res.x[-1]
    g_opt = res.x[:-1]
    print("Optimal t:", t_opt)
    if t_opt > 0:
        print("There exists g with all units active.")
        # Check the logit linearity for a class
        fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
        W_eff = fc2_w @ fc1_w
        b_eff = fc2_b + fc2_w @ fc1_b
        # For class 4, compute logit at g_opt and at scaled g_opt
        logit4 = np.dot(W_eff[4], g_opt) + b_eff[4]
        print("Logit class 4 at g_opt:", logit4)
        # Check if all constraints are satisfied:
        vals = fc1_w @ g_opt + fc1_b
        print("Min of fc1_w g + fc1_b:", vals.min())
    else:
        print("No g makes all units active simultaneously.")
else:
    print("LP failed")
