# WHY: Evaluate all candidates on the 32 random h and QP prototypes.
import numpy as np
from scipy.optimize import minimize
import os

# Load random h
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

# Source merged predictions on random h
logits_src = h_rand @ fc2_w.T + fc2_b
exp_src = np.exp(logits_src - np.max(logits_src, axis=1, keepdims=True))
probs_src = exp_src / np.sum(exp_src, axis=1, keepdims=True)
probs_merged = np.zeros((32, K))
for c, (i, j) in enumerate(pairs):
    probs_merged[:, c] = probs_src[:, i] + probs_src[:, j]
source_pred = np.argmax(probs_merged, axis=1)

# QP prototypes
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
y_qp = true_class

# List candidate files
files = [f for f in os.listdir('/work') if f.startswith('candidate_') and f.endswith('.npz')]
print("Candidates found:", len(files))
results = []
for f in files:
    name = f.replace('candidate_', '').replace('.npz', '')
    data = np.load('/work/' + f)
    W = data['new_fc2_w']
    b = data['new_fc2_b']
    # norms
    norms = np.linalg.norm(W, axis=1)
    # Random h agreement
    logits_r = h_rand @ W.T + b
    pred_r = np.argmax(logits_r, axis=1)
    agree_r = np.mean(pred_r == source_pred)
    # QP accuracy and margins
    logits_q = H_qp @ W.T + b
    pred_q = np.argmax(logits_q, axis=1)
    acc_q = np.mean(pred_q == y_qp)
    margins = []
    for i in range(20):
        ci = y_qp[i]
        correct = logits_q[i, ci]
        others = np.delete(logits_q[i], ci)
        margin = correct - np.max(others)
        margins.append(margin)
    min_margin = np.min(margins)
    mean_margin = np.mean(margins)
    results.append((name, agree_r, acc_q, min_margin, mean_margin, norms.mean(), norms.min(), norms.max()))
    print(f"{name:<20} agree_rand={agree_r:.4f} acc_qp={acc_q:.2f} min_margin={min_margin:.4f} mean_margin={mean_margin:.4f} norm_mean={norms.mean():.3f}")

# Also compute source accuracy on QP prototypes? The original 20-class classifier accuracy on QP prototypes:
logits_src_qp = H_qp @ fc2_w.T + fc2_b
pred_src_qp = np.argmax(logits_src_qp, axis=1)
acc_src_qp = np.mean(pred_src_qp == np.arange(20))
print(f"\nSource 20-class accuracy on QP prototypes: {acc_src_qp:.2f}")
