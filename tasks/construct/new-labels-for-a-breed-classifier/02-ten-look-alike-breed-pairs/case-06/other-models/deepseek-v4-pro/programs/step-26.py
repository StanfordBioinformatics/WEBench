# WHY: Generate per-breed prototypes by maximizing margin with minimal norm, then train a linear classifier for merged classes.
import numpy as np
from scipy.optimize import minimize

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

n_breeds = 20
n_dim = 128

# Generate prototypes: minimize ||h||^2 s.t. z_i - z_j >= 1, h >= 0
H_proto = np.zeros((n_breeds, n_dim))
for i in range(n_breeds):
    # initial guess: scaled relu of w_i
    h0 = np.maximum(0, fc2_w[i]) * 10.0
    # constraints: for each j != i: (w_i - w_j) @ h + (b_i - b_j) >= 1
    cons = []
    for j in range(n_breeds):
        if j == i: continue
        # Need to capture i and j by value; use default args
        def constraint(h, i=i, j=j):
            return np.dot(fc2_w[i] - fc2_w[j], h) + (fc2_b[i] - fc2_b[j]) - 1.0
        cons.append({'type': 'ineq', 'fun': constraint})
    bounds = [(0, None)] * n_dim
    res = minimize(lambda h: 0.5 * np.sum(h**2), h0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter': 5000, 'ftol': 1e-12})
    if res.success:
        H_proto[i] = res.x
        norm = np.linalg.norm(res.x)
        print(f"Breed {i}: norm={norm:.4f}, max h={res.x.max():.4f}, success")
    else:
        print(f"Breed {i}: failed ({res.message}), using initial guess")
        H_proto[i] = h0

# Check margins on prototypes
for i in range(n_breeds):
    z = H_proto @ fc2_w.T + fc2_b
    pred = np.argmax(z)
    if pred != i:
        print(f"Prototype {i}: predicted {pred}, margin {z[i] - np.max(np.delete(z, i)):.4f}")
    else:
        margin = z[i] - np.max(np.delete(z, i))
        if margin < 0.9:
            print(f"Prototype {i}: margin {margin:.4f} (small)")

# Now train a 10-class linear classifier on these 20 prototypes.
# Use ridge regression with one-hot targets.
T = np.zeros((20, K))
for i in range(20):
    T[i, true_class[i]] = 1.0

# Add bias feature
H_aug = np.hstack([H_proto, np.ones((20, 1))])
lambda_reg = 0.1
M = H_aug.T @ H_aug + lambda_reg * np.eye(129)
rhs = H_aug.T @ T
coeff = np.linalg.solve(M, rhs)  # (129, 10)
V_ridge = coeff[:128, :].T  # (10, 128)
c_ridge = coeff[128, :]     # (10,)

# Evaluate on prototypes
logits = H_proto @ V_ridge.T + c_ridge
pred = np.argmax(logits, axis=1)
acc = np.mean(pred == true_class)
print(f"\nRidge on QP prototypes accuracy: {acc}")
margins = []
for i in range(20):
    ci = true_class[i]
    correct = logits[i, ci]
    others = np.delete(logits[i], ci)
    margin = correct - np.max(others)
    margins.append(margin)
print(f"Margins: min {np.min(margins):.4f}, max {np.max(margins):.4f}, mean {np.mean(margins):.4f}")

# Also try SVM on these prototypes
from scipy.optimize import minimize
K_mat = H_proto @ H_proto.T
def objective(x):
    A = x[:200].reshape(10, 20)
    b = x[200:210]
    reg = 0.01
    val = 0.5 * np.trace(A @ K_mat @ A.T) + 0.5 * reg * np.sum(b**2)
    return val

def constraints(x):
    A = x[:200].reshape(10, 20)
    b = x[200:210]
    L = K_mat @ A.T + b
    cons = []
    for i in range(20):
        ci = true_class[i]
        for k in range(K):
            if k == ci: continue
            margin = L[i, ci] - L[i, k] - 1.0
            cons.append(margin)
    return np.array(cons)

x0 = np.zeros(210)
cons = [{'type': 'ineq', 'fun': constraints}]
res_svm = minimize(objective, x0, method='SLSQP', constraints=cons, options={'maxiter': 5000, 'ftol': 1e-12})
if res_svm.success:
    x_opt = res_svm.x
    A_opt = x_opt[:200].reshape(10, 20)
    b_opt = x_opt[200:210]
    V_svm = A_opt @ H_proto
    logits_svm = H_proto @ V_svm.T + b_opt
    pred_svm = np.argmax(logits_svm, axis=1)
    acc_svm = np.mean(pred_svm == true_class)
    print(f"SVM on QP prototypes accuracy: {acc_svm}")
    margins_svm = []
    for i in range(20):
        ci = true_class[i]
        correct = logits_svm[i, ci]
        others = np.delete(logits_svm[i], ci)
        margin = correct - np.max(others)
        margins_svm.append(margin)
    print(f"SVM margins: min {np.min(margins_svm):.4f}, max {np.max(margins_svm):.4f}, mean {np.mean(margins_svm):.4f}")
    np.savez('/work/candidate_qp_svm.npz', new_fc2_w=V_svm, new_fc2_b=b_opt)
    print("Saved QP SVM candidate.")
else:
    print("SVM on QP prototypes failed:", res_svm.message)

# Save ridge candidate
np.savez('/work/candidate_qp_ridge.npz', new_fc2_w=V_ridge, new_fc2_b=c_ridge)
print("Saved QP ridge candidate.")
