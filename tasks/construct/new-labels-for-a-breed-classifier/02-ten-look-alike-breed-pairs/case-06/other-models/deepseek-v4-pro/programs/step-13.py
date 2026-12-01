# WHY: Build a candidate using ridge regression directly on relu prototypes and class-mean prototypes, with one-hot targets.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# True class for each breed index
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c

# Prototypes: relu of each breed weight vector
H_relu = np.maximum(0, fc2_w)  # (20, 128)

# Also create class-mean prototypes: average of the two relu prototypes
H_class = np.zeros((K, 128))
for c, (i1, i2) in enumerate(pairs):
    H_class[c] = (H_relu[i1] + H_relu[i2]) / 2.0

# Combine prototypes
H_all = np.vstack([H_relu, H_class])  # (30, 128)
T_all = np.zeros((30, K))
for i in range(20):
    T_all[i, true_class[i]] = 1.0
for c in range(K):
    T_all[20 + c, c] = 1.0

# Add bias feature
H_aug = np.hstack([H_all, np.ones((30, 1))])  # (30, 129)

# Solve ridge regression for each class
lambda_reg = 0.01
M = H_aug.T @ H_aug + lambda_reg * np.eye(129)
rhs = H_aug.T @ T_all  # (129, 10)
coeff = np.linalg.solve(M, rhs)  # (129, 10)

V = coeff[:128, :].T  # (10, 128)
c = coeff[128, :]     # (10,)

# Evaluate on the prototypes
logits_all = H_all @ V.T + c
pred_all = np.argmax(logits_all, axis=1)
true_all = np.zeros(30, dtype=int)
true_all[:20] = true_class
true_all[20:] = np.arange(K)
acc = np.mean(pred_all == true_all)
print("Accuracy on all prototypes:", acc)
# Show margins
for i in range(30):
    correct = logits_all[i, true_all[i]]
    others = np.delete(logits_all[i], true_all[i])
    margin = correct - np.max(others)
    if margin < 0:
        print(f"  Prototype {i} misclassified, margin {margin:.4f}")

# Check condition number of M
print("Condition number of M:", np.linalg.cond(M))

# Save candidate
np.savez('/work/candidate_ridge.npz', new_fc2_w=V, new_fc2_b=c)
print("Saved ridge candidate.")

# Also save the sum candidate with optimized biases from earlier LP (we'll recompute)
# First, sum weights
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

# Re-optimize biases on relu prototypes with LP
from scipy.optimize import linprog
c_vec = np.zeros(11)
c_vec[-1] = -1.0
A_rows = []
b_rows = []
for i in range(20):
    ci = true_class[i]
    hi = H_relu[i]
    scores = new_w_sum @ hi  # (10,)
    for k in range(K):
        if k == ci: continue
        row = np.zeros(11)
        row[ci] = -1.0
        row[k] = 1.0
        row[10] = 1.0
        A_rows.append(row)
        b_rows.append(scores[ci] - scores[k])
A_ub = np.array(A_rows)
b_ub = np.array(b_rows)
bounds = [(None, None)] * 11
bounds[0] = (0, 0)
res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
if res.success:
    b_opt = res.x[:10]
    margin_opt = res.x[10]
    print(f"LP solved: margin={margin_opt:.4f}")
    print("Optimal biases:", b_opt)
    # Evaluate
    opt_logits = H_relu @ new_w_sum.T + b_opt
    opt_pred = np.argmax(opt_logits, axis=1)
    opt_acc = np.mean(opt_pred == true_class)
    print("Accuracy on relu prototypes:", opt_acc)
    np.savez('/work/candidate_sum_optb.npz', new_fc2_w=new_w_sum, new_fc2_b=b_opt)
    print("Saved sum_optb candidate.")
else:
    print("LP failed, using sum biases")
    np.savez('/work/candidate_sum_optb.npz', new_fc2_w=new_w_sum, new_fc2_b=new_b_sum)
