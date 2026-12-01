# WHY: Generate prototypes for each breed by maximizing margin via LP, then train linear classifier for merged classes on these prototypes.
import numpy as np
from scipy.optimize import linprog

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

n_breeds = 20
n_dim = 128

# We'll generate one prototype per breed by maximizing the minimum margin.
# Variables: h (128), margin t (1). Total 129 variables.
# Objective: maximize t.
# Constraints: for all j != i: (w_i - w_j)·h + (b_i - b_j) >= t
# h >= 0, h <= H_max (we set H_max = 10 based on observed max h ~5, but we can be generous)
# Also we can add a constraint on the norm? LP with infinite box can be unbounded. We need to bound h.
# Let's bound each h dimension to [0, 10].
H_max = 10.0

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

prototypes = np.zeros((20, n_dim))

for i in range(n_breeds):
    # Objective: maximize t
    c_vec = np.zeros(129)
    c_vec[128] = -1.0  # minimize -t
    
    # Constraints: A_ub @ x <= b_ub
    # For each j != i: (w_j - w_i)·h - t <= -(b_i - b_j)
    # So row: (w_j - w_i) followed by -1, RHS = -(b_i - b_j)
    A_rows = []
    b_rows = []
    for j in range(n_breeds):
        if j == i: continue
        row = np.zeros(129)
        row[:128] = fc2_w[j] - fc2_w[i]
        row[128] = -1.0
        A_rows.append(row)
        b_rows.append(-(fc2_b[i] - fc2_b[j]))
    
    # Bounds: h in [0, 10], t free
    bounds = [(0, H_max)] * 128 + [(None, None)]
    
    A_ub = np.array(A_rows)
    b_ub = np.array(b_rows)
    
    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
        h_opt = res.x[:128]
        t_opt = -res.fun  # margin
        prototypes[i] = h_opt
        print(f"Breed {i}: margin = {t_opt:.4f}, h norm = {np.linalg.norm(h_opt):.4f}, max h = {h_opt.max():.4f}")
    else:
        print(f"Breed {i}: LP failed: {res.message}")
        # fallback: use relu(w_i)
        prototypes[i] = np.maximum(0, fc2_w[i])

# Now we have 20 prototypes. Each prototype i belongs to class true_class[i].
# We want to train a linear classifier for 10 classes on these 20 points.
# We'll use a multiclass SVM formulation (one-vs-rest) or simply solve a least squares on one-hot targets with regularization.
# Since we have few points, we'll use ridge regression on one-hot targets.

H_proto = prototypes  # (20, 128)
T = np.zeros((20, K))
for i in range(20):
    T[i, true_class[i]] = 1.0

# Add bias feature
H_aug = np.hstack([H_proto, np.ones((20, 1))])

# Ridge regression for each class
lambda_reg = 0.1
M = H_aug.T @ H_aug + lambda_reg * np.eye(129)
rhs = H_aug.T @ T
coeff = np.linalg.solve(M, rhs)  # (129, 10)
V_lp = coeff[:128, :].T  # (10, 128)
c_lp = coeff[128, :]     # (10,)

# Evaluate on prototypes
logits = H_proto @ V_lp.T + c_lp
pred = np.argmax(logits, axis=1)
acc = np.mean(pred == true_class)
print(f"Ridge on LP prototypes accuracy: {acc}")
margins = []
for i in range(20):
    ci = true_class[i]
    correct = logits[i, ci]
    others = np.delete(logits[i], ci)
    margin = correct - np.max(others)
    margins.append(margin)
print(f"Margins: min {np.min(margins):.4f}, max {np.max(margins):.4f}, mean {np.mean(margins):.4f}")

# Save candidate
np.savez('/work/candidate_lp_proto.npz', new_fc2_w=V_lp, new_fc2_b=c_lp)
print("Saved LP prototype candidate.")

# Also try SVM on these prototypes
# We'll use the earlier SVM approach but on these prototypes
# Actually we can just reuse the SVM code with H = prototypes, and true_class.
# But the SVM we wrote earlier optimized A (10,20) in the space of prototypes. Let's do that quickly.
from scipy.optimize import minimize

K_mat = H_proto @ H_proto.T  # (20,20)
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
res = minimize(objective, x0, method='SLSQP', constraints=cons, options={'maxiter': 5000, 'ftol': 1e-12})
if res.success:
    x_opt = res.x
    A_opt = x_opt[:200].reshape(10, 20)
    b_opt = x_opt[200:210]
    V_svm_lp = A_opt @ H_proto  # (10,128)
    logits_svm = H_proto @ V_svm_lp.T + b_opt
    pred_svm = np.argmax(logits_svm, axis=1)
    acc_svm = np.mean(pred_svm == true_class)
    print(f"SVM on LP prototypes accuracy: {acc_svm}")
    margins_svm = []
    for i in range(20):
        ci = true_class[i]
        correct = logits_svm[i, ci]
        others = np.delete(logits_svm[i], ci)
        margin = correct - np.max(others)
        margins_svm.append(margin)
    print(f"SVM margins: min {np.min(margins_svm):.4f}, max {np.max(margins_svm):.4f}, mean {np.mean(margins_svm):.4f}")
    np.savez('/work/candidate_svm_lp_proto.npz', new_fc2_w=V_svm_lp, new_fc2_b=b_opt)
    print("Saved SVM LP prototype candidate.")
else:
    print("SVM on LP prototypes failed:", res.message)
