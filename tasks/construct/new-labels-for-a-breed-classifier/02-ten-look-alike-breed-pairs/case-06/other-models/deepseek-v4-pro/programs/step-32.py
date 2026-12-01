# WHY: Compute the average+log2 rule accuracy on relu prototypes, and optimize biases via LP.
import numpy as np
from scipy.optimize import linprog

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Relu prototypes
H = np.maximum(0, fc2_w)  # (20,128)
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c

# Average weights
new_w_avg = np.zeros((K, 128))
new_b_avg_log2 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b_avg_log2[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

logits_avg = H @ new_w_avg.T + new_b_avg_log2
pred_avg = np.argmax(logits_avg, axis=1)
acc_avg = np.mean(pred_avg == true_class)
print("Average+log2 accuracy on relu prototypes:", acc_avg)
# Show margins
for i in range(20):
    ci = true_class[i]
    correct = logits_avg[i, ci]
    others = np.delete(logits_avg[i], ci)
    margin = correct - np.max(others)
    print(f"  Proto {i}: margin {margin:.4f}")

# Now optimize biases for average weights via LP to maximize minimum margin.
c_vec = np.zeros(11)
c_vec[-1] = -1.0  # minimize -t
A_rows = []
b_rows = []
for i in range(20):
    ci = true_class[i]
    hi = H[i]
    scores = new_w_avg @ hi  # (10,)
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
bounds[0] = (0, 0)  # fix first bias to 0
res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
if res.success:
    b_opt = res.x[:10]
    t_opt = res.x[10]
    print(f"LP solved: margin={t_opt:.4f}")
    print("Optimal biases:", b_opt)
    logits_opt = H @ new_w_avg.T + b_opt
    pred_opt = np.argmax(logits_opt, axis=1)
    acc_opt = np.mean(pred_opt == true_class)
    print("Optimized accuracy on relu prototypes:", acc_opt)
    # Save candidate
    np.savez('/work/candidate_avg_optb.npz', new_fc2_w=new_w_avg, new_fc2_b=b_opt)
    print("Saved avg_optb candidate.")
else:
    print("LP failed:", res.message)

# Also check the SVM on relu prototypes (already saved) but let's evaluate its weights norm and biases
svm = np.load('/work/candidate_svm.npz')
svm_w = svm['new_fc2_w']
svm_b = svm['new_fc2_b']
print("SVM weight norms:", np.linalg.norm(svm_w, axis=1))
print("SVM biases:", svm_b)
