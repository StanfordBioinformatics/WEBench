# WHY: Analyze prototypes derived from fc2 weights (ReLU), evaluate sum rule, and optimize biases via LP.
import numpy as np
from scipy.optimize import linprog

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

prototypes = np.maximum(0, fc2_w)  # ReLU
print("Prototypes shape:", prototypes.shape)

# Original logits on relu prototypes
orig_logits = prototypes @ fc2_w.T + fc2_b
orig_pred = np.argmax(orig_logits, axis=1)
orig_acc = np.mean(orig_pred == np.arange(20))
print("Original accuracy on relu prototypes:", orig_acc)
orig_margins = np.diag(orig_logits) - np.max(orig_logits - np.diag(orig_logits)[:, None], axis=1)
print("Original margins:", orig_margins)

# Sum rule
new_w_sum = np.zeros((K, 128))
new_b_sum = np.zeros(K)
for c, (i1, i2) in enumerate(pairs):
    new_w_sum[c] = fc2_w[i1] + fc2_w[i2]
    new_b_sum[c] = fc2_b[i1] + fc2_b[i2]

sum_logits = prototypes @ new_w_sum.T + new_b_sum
sum_pred = np.argmax(sum_logits, axis=1)
sum_acc = np.mean(sum_pred == true_class)
print("Sum rule accuracy on relu prototypes:", sum_acc)
if sum_acc < 1:
    for i in range(20):
        if sum_pred[i] != true_class[i]:
            print(f"  Misclass: prototype {i}, true {true_class[i]}, pred {sum_pred[i]}")

# LP to optimize biases for sum weights
# Variables: b_0..b_9, m. Fix b_0=0.
c_vec = np.zeros(11)
c_vec[-1] = -1.0  # minimize -m

A_rows = []
b_rows = []
for i in range(20):
    ci = true_class[i]
    hi = prototypes[i]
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
print("LP result:", res.success, res.message)
if res.success:
    x = res.x
    b_opt = x[:10]
    m_opt = x[10]
    print("Optimal margin:", m_opt)
    print("Optimal biases:", b_opt)
    # Evaluate
    opt_logits = prototypes @ new_w_sum.T + b_opt
    opt_pred = np.argmax(opt_logits, axis=1)
    opt_acc = np.mean(opt_pred == true_class)
    print("Optimized accuracy on relu prototypes:", opt_acc)
else:
    print("LP failed, will use sum biases")
    b_opt = new_b_sum.copy()

# Save the optimized bias candidate
np.savez('/work/answer_optb.npz', new_fc2_w=new_w_sum, new_fc2_b=b_opt)
print("Saved optimized bias candidate.")
