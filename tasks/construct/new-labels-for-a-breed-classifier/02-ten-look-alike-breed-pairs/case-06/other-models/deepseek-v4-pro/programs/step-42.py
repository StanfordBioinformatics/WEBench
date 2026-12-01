# WHY: Optimize biases for average weights to maximize agreement with source on random h while maintaining QP prototype correctness.
import numpy as np
from scipy.optimize import linprog

# Load random h and source merged labels
pass1 = np.load('/work/pass_1.npz', allow_pickle=True)
pass2 = np.load('/work/pass_2.npz', allow_pickle=True)
h_rand = np.vstack([pass1['source__fc1'], pass2['source__fc1']])  # (32, 128)

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c

# Source merged predictions
logits_src = h_rand @ fc2_w.T + fc2_b
exp_src = np.exp(logits_src - np.max(logits_src, axis=1, keepdims=True))
probs_src = exp_src / np.sum(exp_src, axis=1, keepdims=True)
probs_merged = np.zeros((32, K))
for c, (i, j) in enumerate(pairs):
    probs_merged[:, c] = probs_src[:, i] + probs_src[:, j]
y_rand = np.argmax(probs_merged, axis=1)

# Average weights
V_avg = np.zeros((K, 128))
for c, (i, j) in enumerate(pairs):
    V_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0

# Compute QP prototypes (reuse function)
from scipy.optimize import minimize
def get_qp_prototypes():
    H = np.zeros((20, 128))
    for i in range(20):
        h0 = np.maximum(0, fc2_w[i]) * 10.0
        cons = []
        for j in range(20):
            if j == i: continue
            def constraint(h, i=i, j=j):
                return np.dot(fc2_w[i] - fc2_w[j], h) + (fc2_b[i] - fc2_b[j]) - 1.0
            cons.append({'type': 'ineq', 'fun': constraint})
        bounds = [(0, None)] * 128
        res = minimize(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
        if res.success:
            H[i] = res.x
        else:
            H[i] = h0
    return H

H_qp = get_qp_prototypes()
y_qp = true_class  # (20,)

# Build LP
# Variables: b (10), margins for random (32), margin_qp (1) but we can just enforce fixed threshold.
# We'll set QP margin threshold = 0.3 (current min margin is ~0.35, we can allow slight reduction).
# Objective: maximize sum of random margins.

c = np.zeros(10 + 32)
c[10:] = 1.0  # maximize sum of random margins

A_rows = []
b_rows = []
# QP constraints: for each QP proto i, for each k != c_i: (V_{c_i} - V_k)@h_i + b_{c_i} - b_k >= 0.3
for i in range(20):
    ci = y_qp[i]
    hi = H_qp[i]
    for k in range(K):
        if k == ci: continue
        row = np.zeros(10 + 32)
        row[ci] = -1.0
        row[k] = 1.0
        # RHS = (V_{ci} - V_k) @ hi - 0.3
        A_rows.append(row)
        b_rows.append((V_avg[ci] - V_avg[k]) @ hi - 0.3)

# Random constraints: for each random j, for each k != y_j: (V_{y_j} - V_k)@h_j + b_{y_j} - b_k >= margin_j
# Rewrite as: margin_j - b_{y_j} + b_k <= (V_{y_j} - V_k)@h_j
# So row for margin_j: variable margin_j (index 10+j), b_{y_j}, b_k
for j in range(32):
    yj = y_rand[j]
    hj = h_rand[j]
    for k in range(K):
        if k == yj: continue
        row = np.zeros(10 + 32)
        row[10 + j] = -1.0  # margin_j
        row[yj] = 1.0
        row[k] = -1.0
        # RHS = -(V_{yj} - V_k)@hj
        A_rows.append(row)
        b_rows.append(-(V_avg[yj] - V_avg[k]) @ hj)

A_ub = np.array(A_rows)
b_ub = np.array(b_rows)

# Bounds: b free, margins free? Margins can be negative. No bounds.
bounds = [(None, None)] * (10 + 32)
# Fix b0 = 0 for uniqueness
# Actually we don't need to fix; the LP will find some solution. But to avoid unboundedness, we can add a constraint that sum b = 0 or fix one.
# Let's fix b0 = 0 by adding equality constraint.
A_eq = np.zeros((1, 10+32))
A_eq[0, 0] = 1.0
b_eq = np.array([0.0])

# Solve LP
res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP status:", res.status, res.message)
if res.success:
    b_opt = res.x[:10]
    margins_rand = res.x[10:]
    print("Optimal biases:", b_opt)
    print("Random margins: min", np.min(margins_rand), "max", np.max(margins_rand), "mean", np.mean(margins_rand))
    # Evaluate on QP prototypes
    logits_qp = H_qp @ V_avg.T + b_opt
    pred_qp = np.argmax(logits_qp, axis=1)
    acc_qp = np.mean(pred_qp == y_qp)
    print("Accuracy on QP prototypes:", acc_qp)
    qp_margins = []
    for i in range(20):
        ci = y_qp[i]
        correct = logits_qp[i, ci]
        others = np.delete(logits_qp[i], ci)
        margin = correct - np.max(others)
        qp_margins.append(margin)
    print("QP margins: min", np.min(qp_margins), "mean", np.mean(qp_margins))
    # Evaluate on random h
    logits_rand = h_rand @ V_avg.T + b_opt
    pred_rand = np.argmax(logits_rand, axis=1)
    agree_rand = np.mean(pred_rand == y_rand)
    print("Agreement on random h:", agree_rand)
    # Save candidate
    np.savez('/work/candidate_lp_bal.npz', new_fc2_w=V_avg, new_fc2_b=b_opt)
    print("Saved lp_bal candidate.")
else:
    print("LP failed")
