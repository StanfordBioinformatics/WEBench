# WHY: Evaluate all candidates on the 32 random h samples and on QP prototypes.
import numpy as np
from scipy.optimize import minimize

# Load all candidates
candidates = {}
candidates['sum'] = np.load('/work/candidate_sum.npz')
candidates['sum_optb'] = np.load('/work/candidate_sum_optb.npz')
candidates['avg'] = np.load('/work/candidate_avg.npz')
candidates['avg_optb'] = np.load('/work/candidate_avg_optb.npz')
candidates['svm'] = np.load('/work/candidate_svm.npz')
candidates['ridge'] = np.load('/work/candidate_ridge.npz')
candidates['svm_lp'] = np.load('/work/candidate_svm_lp_proto.npz')
candidates['distill'] = np.load('/work/candidate_distill.npz')
candidates['gauss'] = np.load('/work/candidate_gauss.npz')
candidates['gauss2'] = np.load('/work/candidate_gauss2.npz')
candidates['taylor'] = np.load('/work/candidate_taylor.npz')
candidates['estb'] = np.load('/work/candidate_estb.npz')
candidates['interp'] = np.load('/work/candidate_interp.npz')
candidates['gen'] = np.load('/work/candidate_gen.npz')
candidates['qp_svm'] = np.load('/work/candidate_qp_svm.npz')
candidates['qp_ridge'] = np.load('/work/candidate_qp_ridge.npz')

# Load random h
pass1 = np.load('/work/pass_1.npz', allow_pickle=True)
pass2 = np.load('/work/pass_2.npz', allow_pickle=True)
h_rand = np.vstack([pass1['source__fc1'], pass2['source__fc1']])  # (32, 128)

# Source logits and merged predictions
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

print("Candidate performance on 32 random h and QP prototypes:")
print(f"{'Name':<15} {'AgreeRand':<12} {'AccQP':<8} {'MinMarginQP':<12}")
for name, data in candidates.items():
    W = data['new_fc2_w']
    b = data['new_fc2_b']
    # Random h
    logits_r = h_rand @ W.T + b
    pred_r = np.argmax(logits_r, axis=1)
    agree_r = np.mean(pred_r == source_pred)
    # QP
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
    print(f"{name:<15} {agree_r:<12.4f} {acc_q:<8.2f} {min_margin:<12.4f}")
