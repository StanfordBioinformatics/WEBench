# WHY: Fine-tune the average weights on QP prototypes with cross-entropy loss and L2 regularization towards V_avg.
import numpy as np
from scipy.optimize import minimize

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])
n_dim = 128
K = 10

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c

# QP prototypes (reuse from earlier or recompute)
from scipy.optimize import minimize as minim
def get_qp():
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
        res = minim(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
        if res.success:
            H[i] = res.x
        else:
            H[i] = h0
    return H

H_qp = get_qp()
y_qp = true_class  # (20,)

# One-hot targets
T = np.zeros((20, K))
for i in range(20):
    T[i, y_qp[i]] = 1.0

# Initial weights: average
V0 = np.zeros((K, n_dim))
b0 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    V0[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    b0[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

# Loss function
def softmax(logits):
    max_log = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - max_log)
    return e / np.sum(e, axis=1, keepdims=True)

def loss_and_grad(params, lambda_reg):
    W = params[:K*n_dim].reshape(K, n_dim)
    b = params[K*n_dim:]
    logits = H_qp @ W.T + b  # (20, K)
    probs = softmax(logits)
    eps = 1e-12
    ce = -np.mean(np.sum(T * np.log(probs + eps), axis=1))
    # L2 regularization towards V0, b0
    diff_W = W - V0
    diff_b = b - b0
    reg = 0.5 * lambda_reg * (np.sum(diff_W**2) + np.sum(diff_b**2))
    loss = ce + reg
    # gradient
    diff = probs - T  # (20, K)
    dW = (diff.T @ H_qp) / 20 + lambda_reg * diff_W
    db = np.mean(diff, axis=0) + lambda_reg * diff_b
    return loss, np.concatenate([dW.flatten(), db])

# Optimize for different regularization strengths
for lambda_reg in [0.01, 0.1, 1.0, 10.0]:
    init = np.concatenate([V0.flatten(), b0])
    res = minimize(lambda p: loss_and_grad(p, lambda_reg), init, method='L-BFGS-B', jac=True, options={'maxiter': 500, 'ftol': 1e-10})
    W_opt = res.x[:K*n_dim].reshape(K, n_dim)
    b_opt = res.x[K*n_dim:]
    logits_opt = H_qp @ W_opt.T + b_opt
    pred_opt = np.argmax(logits_opt, axis=1)
    acc = np.mean(pred_opt == y_qp)
    margins = []
    for i in range(20):
        ci = y_qp[i]
        correct = logits_opt[i, ci]
        others = np.delete(logits_opt[i], ci)
        margin = correct - np.max(others)
        margins.append(margin)
    w_norms = np.linalg.norm(W_opt, axis=1)
    print(f"lambda={lambda_reg:.2f}: acc={acc:.2f}, min_margin={np.min(margins):.4f}, w_norm mean={w_norms.mean():.3f}, b mean={b_opt.mean():.3f}")
    # Save best? We'll decide later.
    np.savez(f'/work/candidate_finetune_{lambda_reg}.npz', new_fc2_w=W_opt, new_fc2_b=b_opt)
