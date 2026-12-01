# WHY: Compute merged biases using the isotropic Gaussian model with fitted sigma and P, and compare to average+log2.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
K = len(pairs)

# Fitted parameters
sigma2 = 0.1489  # sigma^2
P = -0.0780      # log prior

# Average weights
new_w_avg = np.zeros((K, 128))
for c, (i, j) in enumerate(pairs):
    new_w_avg[c] = (fc2_w[i] + fc2_w[j]) / 2.0

# Compute biases using Gaussian model
new_b_gauss = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    wi = fc2_w[i]
    wj = fc2_w[j]
    cross = np.dot(wi, wj)
    # b_c = 1/4 (b_i + b_j) + 1/2 P - 1/4 sigma^2 cross + log(2)
    b_val = 0.25 * (fc2_b[i] + fc2_b[j]) + 0.5 * P - 0.25 * sigma2 * cross + np.log(2)
    new_b_gauss[c] = b_val

# Also compute average+log2
new_b_avg_log2 = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_b_avg_log2[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

print("Gaussian biases:", new_b_gauss)
print("Avg+log2 biases:", new_b_avg_log2)
print("Difference:", new_b_gauss - new_b_avg_log2)

# Evaluate on QP prototypes (recompute or load? we didn't save them, recompute)
from scipy.optimize import minimize
def get_qp_prototypes():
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

H_proto = get_qp_prototypes()
true_class = np.zeros(20, dtype=int)
for c, (i, j) in enumerate(pairs):
    true_class[i] = c
    true_class[j] = c

logits_gauss = H_proto @ new_w_avg.T + new_b_gauss
pred_gauss = np.argmax(logits_gauss, axis=1)
acc_gauss = np.mean(pred_gauss == true_class)
print("\nGaussian bias accuracy on QP prototypes:", acc_gauss)
for i in range(20):
    ci = true_class[i]
    correct = logits_gauss[i, ci]
    others = np.delete(logits_gauss[i], ci)
    margin = correct - np.max(others)
    if margin < 0:
        print(f"  Proto {i} (true {ci}): margin {margin:.4f} MISCLASS")

logits_avg = H_proto @ new_w_avg.T + new_b_avg_log2
pred_avg = np.argmax(logits_avg, axis=1)
acc_avg = np.mean(pred_avg == true_class)
print("Avg+log2 accuracy on QP prototypes:", acc_avg)
for i in range(20):
    ci = true_class[i]
    correct = logits_avg[i, ci]
    others = np.delete(logits_avg[i], ci)
    margin = correct - np.max(others)
    if margin < 0:
        print(f"  Proto {i} (true {ci}): margin {margin:.4f} MISCLASS")

# Save the Gaussian bias candidate
np.savez('/work/candidate_gauss2.npz', new_fc2_w=new_w_avg, new_fc2_b=new_b_gauss)
print("Saved gauss2 candidate.")
