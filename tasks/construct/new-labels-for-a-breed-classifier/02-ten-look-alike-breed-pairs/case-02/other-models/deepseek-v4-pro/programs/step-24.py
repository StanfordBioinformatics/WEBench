# WHY: Optimize biases for the average weights to maximize min margin on the 20 prototypes.
import numpy as np
from scipy.optimize import linprog

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
correct = np.array([breed_to_class[u] for u in range(20)])

W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])

c_vec = np.zeros(11)
c_vec[-1] = -1
A_ub = []
b_ub = []
for u in range(20):
    c = correct[u]
    for d in range(10):
        if d == c: continue
        diff = W_avg[c] - W_avg[d]
        val = np.dot(diff, fc2_w[u])
        row = np.zeros(11)
        row[c] = -1
        row[d] = 1
        row[-1] = 1
        A_ub.append(row)
        b_ub.append(val)
A_ub = np.array(A_ub)
b_ub = np.array(b_ub)
A_eq = np.zeros((1, 11))
A_eq[0, 0] = 1
b_eq = [0]
bounds = [(-10, 10)]*10 + [(0, 10)]
res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
print("LP result:", res.success, res.message)
if res.success:
    b_opt = res.x[:10]
    t_opt = res.x[-1]
    print("Optimal biases:", b_opt)
    print("Optimal t:", t_opt)
    logits = W_avg @ fc2_w.T + b_opt[:, None]
    pred = np.argmax(logits, axis=0)
    acc = np.mean(pred == correct)
    margins = []
    for u in range(20):
        c = correct[u]
        lc = logits[c, u]
        lo = logits[np.arange(10)!=c, u]
        margins.append(lc - np.max(lo))
    print("Self-accuracy:", acc)
    print("Min margin:", min(margins), "Mean margin:", np.mean(margins))
    b_avg_log2 = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])
    print("Avg+log2 biases:", b_avg_log2)
    print("Difference:", b_opt - b_avg_log2)
    np.savez('/work/answer_avg_lp.npz', new_fc2_w=W_avg.astype(np.float64), new_fc2_b=b_opt.astype(np.float64))
    print("Saved to /work/answer_avg_lp.npz")
