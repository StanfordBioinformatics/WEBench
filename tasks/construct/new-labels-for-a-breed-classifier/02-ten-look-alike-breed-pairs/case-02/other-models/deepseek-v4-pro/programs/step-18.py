# WHY: Solve LP to find optimal scaling factors alpha and biases b for sum-of-weights directions, maximizing min margin on the 20 prototypes.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(20)])

# Base direction vectors v_c = sum of the two original weights
v = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])  # (10,128)

# Variables: alpha_0..alpha_9, b_0..b_9, t
# Fix alpha_0 = 1 to set scale. Total variables: 10 alpha + 10 b + 1 t = 21
# We'll use alpha_0 = 1 as equality constraint.

c_vec = np.zeros(21)
c_vec[-1] = -1  # maximize t

A_ub = []
b_ub = []
# For each prototype u (0..19), for each d != correct class c:
# alpha_c * (v_c·w_u) + b_c >= alpha_d * (v_d·w_u) + b_d + t
# => alpha_c*(v_c·w_u) - alpha_d*(v_d·w_u) + b_c - b_d - t >= 0
# => -alpha_c*(v_c·w_u) + alpha_d*(v_d·w_u) - b_c + b_d + t <= 0
for u in range(20):
    c = correct[u]
    for d in range(10):
        if d == c: continue
        row = np.zeros(21)
        # alpha_c coefficient: - (v_c·w_u)
        row[c] = -np.dot(v[c], fc2_w[u])
        # alpha_d coefficient: + (v_d·w_u)
        row[d] = np.dot(v[d], fc2_w[u])
        # b_c: -1
        row[10 + c] = -1
        # b_d: +1
        row[10 + d] = 1
        # t: +1
        row[-1] = 1
        A_ub.append(row)
        b_ub.append(0.0)  # <= 0

A_ub = np.array(A_ub)
b_ub = np.array(b_ub)

# Equality constraint: alpha_0 = 1
A_eq = np.zeros((1, 21))
A_eq[0, 0] = 1
b_eq = [1]

# Bounds: alpha >= 0.1, <= 10; b between -20, 20; t >= 0
bounds = [(0.1, 10)]*10 + [(-20, 20)]*10 + [(0, 100)]

res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP result:", res.success, res.message)
if res.success:
    alpha_opt = res.x[:10]
    b_opt = res.x[10:20]
    t_opt = res.x[-1]
    print("Optimal alpha:", alpha_opt)
    print("Optimal b:", b_opt)
    print("Optimal t:", t_opt)
    # Build new weights and biases
    new_w = alpha_opt[:, None] * v
    new_b = b_opt
    # Check margins
    logits = new_w @ fc2_w.T + new_b[:, None]
    pred = np.argmax(logits, axis=0)
    acc = np.mean(pred == correct)
    print("Self-accuracy:", acc)
    margins = []
    for u in range(20):
        c = correct[u]
        lc = logits[c, u]
        lo = logits[np.arange(10)!=c, u]
        margins.append(lc - np.max(lo))
    print("Min margin:", min(margins), "Mean margin:", np.mean(margins))
    # Save candidate
    np.savez('/work/answer_lp.npz', new_fc2_w=new_w.astype(np.float64), new_fc2_b=new_b.astype(np.float64))
    print("Saved to /work/answer_lp.npz")
else:
    print("LP failed")
