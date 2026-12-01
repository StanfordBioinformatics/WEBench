# WHY: Load SVM and average weights, compute interpolated weights, and optimize biases on QP prototypes.
import numpy as np
from scipy.optimize import minimize

# Load SVM candidate
svm = np.load('/work/candidate_svm.npz')
V_svm = svm['new_fc2_w']
b_svm = svm['new_fc2_b']

# Average weights
fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
V_avg = np.zeros((K, 128))
b_avg_log2 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    V_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    b_avg_log2[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

print("V_avg norms:", np.linalg.norm(V_avg, axis=1))
print("V_svm norms:", np.linalg.norm(V_svm, axis=1))

# Compute QP prototypes (reuse function)
def compute_qp_prototypes():
    n_dim = 128
    H = np.zeros((20, n_dim))
    for i in range(20):
        h0 = np.maximum(0, fc2_w[i]) * 10.0
        cons = []
        for j in range(20):
            if j == i: continue
            def constraint(h, i=i, j=j):
                return np.dot(fc2_w[i] - fc2_w[j], h) + (fc2_b[i] - fc2_b[j]) - 1.0
            cons.append({'type': 'ineq', 'fun': constraint})
        bounds = [(0, None)] * n_dim
        res = minimize(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
        if res.success:
            H[i] = res.x
        else:
            H[i] = h0
    return H

H_proto = compute_qp_prototypes()
print("QP prototypes computed.")

# True classes
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c

# Target logits for each prototype: log(exp(l_i) + exp(l_j))
logits_orig = H_proto @ fc2_w.T + fc2_b  # (20,20)
targets = np.zeros((20, K))
for c, (i, j) in enumerate(pairs):
    max_ij = np.maximum(logits_orig[:, i], logits_orig[:, j])
    targets[:, c] = max_ij + np.log(np.exp(logits_orig[:, i] - max_ij) + np.exp(logits_orig[:, j] - max_ij))

# Evaluate various alphas
best_alpha = 0.0
best_margin = -np.inf
for alpha in np.linspace(0, 1, 11):
    V = (1 - alpha) * V_avg + alpha * V_svm
    # Compute biases by least squares matching targets
    # For each class c, we want V_c @ h_i + b_c ≈ targets[i,c]
    # We can solve for b_c given V_c: b_c = mean_i (targets[i,c] - V_c @ h_i)
    b = np.zeros(K)
    for c in range(K):
        b[c] = np.mean(targets[:, c] - H_proto @ V[c])
    # Evaluate margin on prototypes
    logits_new = H_proto @ V.T + b
    pred = np.argmax(logits_new, axis=1)
    acc = np.mean(pred == true_class)
    margins = []
    for i in range(20):
        ci = true_class[i]
        correct = logits_new[i, ci]
        others = np.delete(logits_new[i], ci)
        margin = correct - np.max(others)
        margins.append(margin)
    min_margin = np.min(margins)
    print(f"alpha={alpha:.1f}: V_norms {np.linalg.norm(V, axis=1).mean():.3f}, acc={acc:.2f}, min_margin={min_margin:.4f}, b_mean={b.mean():.3f}")
    if min_margin > best_margin and acc == 1.0:
        best_margin = min_margin
        best_alpha = alpha
        best_V = V.copy()
        best_b = b.copy()

print(f"\nBest alpha: {best_alpha}, best_margin: {best_margin:.4f}")
# Save best interpolated candidate
np.savez('/work/candidate_interp.npz', new_fc2_w=best_V, new_fc2_b=best_b)
print("Saved interpolated candidate.")
