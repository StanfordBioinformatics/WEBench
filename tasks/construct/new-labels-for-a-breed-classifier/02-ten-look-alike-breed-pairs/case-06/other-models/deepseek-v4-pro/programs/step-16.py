# WHY: Build a max-margin linear classifier on the relu prototypes using the kernel trick, and evaluate on prototypes and random h.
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

# Prototypes: relu of each breed weight
H = np.maximum(0, fc2_w)  # (20, 128)
N = 20
# Kernel matrix
K_mat = H @ H.T  # (20,20)

# Variables: A (10,20), b (10). Flatten: first 200 elements A, then 10 b.
# We'll optimize with SLSQP.

def objective(x):
    A = x[:200].reshape(10, 20)
    b = x[200:210]
    # Regularization: trace(A @ K_mat @ A.T) + 0.01 * sum(b^2) (small bias reg)
    reg = 0.01
    val = 0.5 * np.trace(A @ K_mat @ A.T) + 0.5 * reg * np.sum(b**2)
    return val

def constraints(x):
    A = x[:200].reshape(10, 20)
    b = x[200:210]
    # L = K_mat @ A.T + b (20,10)
    L = K_mat @ A.T + b  # (20,10)
    # For each i, for each k != c_i, margin = L[i, c_i] - L[i, k] - 1 >= 0
    cons = []
    for i in range(N):
        ci = true_class[i]
        for k in range(K):
            if k == ci: continue
            margin = L[i, ci] - L[i, k] - 1.0
            cons.append(margin)
    return np.array(cons)

# Initial guess: use sum rule weights expressed in span? We can compute A from sum rule.
# sum weights w_sum[c] = fc2_w[i1] + fc2_w[i2]. We want to find A such that A @ H ≈ w_sum.
# Solve least squares: A = w_sum @ H.T @ inv(K_mat + lambda I)
# Let's just initialize with ridge solution we already have.
# Load ridge candidate or compute.
# Actually we can compute initial A from the ridge candidate weights V (10,128) we saved earlier.
# But we can also just start from zeros.
x0 = np.zeros(200 + 10)
# Set biases to sum biases?
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]
x0[200:210] = new_b_sum

# Constraint dict
cons = [{'type': 'ineq', 'fun': constraints}]

# Bounds? None.
res = minimize(objective, x0, method='SLSQP', constraints=cons, options={'maxiter': 5000, 'ftol': 1e-12})
print("SVM optimization success:", res.success)
print(res.message)
x_opt = res.x
A_opt = x_opt[:200].reshape(10, 20)
b_opt = x_opt[200:210]
# Recover weights
V_svm = A_opt @ H  # (10, 128)
# Evaluate on prototypes
L_svm = H @ V_svm.T + b_opt
pred_svm = np.argmax(L_svm, axis=1)
acc_svm = np.mean(pred_svm == true_class)
print("SVM accuracy on prototypes:", acc_svm)
# Compute margins
for i in range(20):
    ci = true_class[i]
    correct = L_svm[i, ci]
    others = np.delete(L_svm[i], ci)
    margin = correct - np.max(others)
    if margin < 0:
        print(f"  Prototype {i} misclassified, margin {margin:.4f}")
    else:
        print(f"  Prototype {i} margin {margin:.4f}")

# Also check condition number of K_mat
print("Condition number of K_mat:", np.linalg.cond(K_mat))

# Save candidate
np.savez('/work/candidate_svm.npz', new_fc2_w=V_svm, new_fc2_b=b_opt)
print("Saved SVM candidate.")
