# WHY: Compute detailed z-scores for candidate_A (average LDA) to verify.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect']

sigma2 = 0.039966
mu = sigma2 * fc2_w

source_to_target = {}
target_to_source = {}
for i in range(redirect.shape[0]):
    s = int(redirect[i,0])
    t = int(redirect[i,1])
    source_to_target[s] = t
    target_to_source[t] = s

sources = list(source_to_target.keys())
targets = sorted(source_to_target.values())

# Build candidate_A
norms_sq = np.sum(fc2_w**2, axis=1)
A = np.stack([-0.5 * norms_sq, np.ones(20)], axis=1)
coeff, _, _, _ = np.linalg.lstsq(A, fc2_b, rcond=None)
K_orig = coeff[1]
new_w = np.zeros_like(fc2_w)
new_b = np.zeros(20)
for t in targets:
    s = target_to_source[t]
    w_new = (fc2_w[t] + fc2_w[s]) / 2.0
    new_w[t] = w_new
    new_b[t] = -0.5 * sigma2 * np.sum(w_new**2) + K_orig + np.log(2)
for s in sources:
    new_w[s] = 0.0
    new_b[s] = -1000.0

print("Candidate A (average LDA) detailed worst-case:")
min_z = np.inf
worst_info = None
for j in range(20):
    y = source_to_target.get(j, j)
    w_y = new_w[y]
    b_y = new_b[y]
    for k in range(20):
        if k == y or new_b[k] < -999:
            continue
        w_k = new_w[k]
        b_k = new_b[k]
        diff_w = w_y - w_k
        diff_b = b_y - b_k
        mean_diff = np.dot(diff_w, mu[j]) + diff_b
        var_diff = sigma2 * np.sum(diff_w**2)
        std_diff = np.sqrt(var_diff)
        if std_diff > 0:
            z = mean_diff / std_diff
        else:
            z = np.inf if mean_diff > 0 else -np.inf
        if z < min_z:
            min_z = z
            worst_info = (j, y, k, mean_diff, std_diff, z)
print(f"Worst z: {min_z:.6f}")
print(f"Details: class j={worst_info[0]}, req y={worst_info[1]}, competitor k={worst_info[2]}, margin={worst_info[3]:.6f}, std={worst_info[4]:.6f}")

# Also compute for answer
ans = np.load('/work/answer.npz')
new_w_ans = ans['new_fc2_w']
new_b_ans = ans['new_fc2_b']
min_z_ans = np.inf
worst_info_ans = None
for j in range(20):
    y = source_to_target.get(j, j)
    w_y = new_w_ans[y]
    b_y = new_b_ans[y]
    for k in range(20):
        if k == y or new_b_ans[k] < -999:
            continue
        w_k = new_w_ans[k]
        b_k = new_b_ans[k]
        diff_w = w_y - w_k
        diff_b = b_y - b_k
        mean_diff = np.dot(diff_w, mu[j]) + diff_b
        var_diff = sigma2 * np.sum(diff_w**2)
        std_diff = np.sqrt(var_diff)
        if std_diff > 0:
            z = mean_diff / std_diff
        else:
            z = np.inf if mean_diff > 0 else -np.inf
        if z < min_z_ans:
            min_z_ans = z
            worst_info_ans = (j, y, k, mean_diff, std_diff, z)
print(f"\nAnswer worst z: {min_z_ans:.6f}")
print(f"Details: class j={worst_info_ans[0]}, req y={worst_info_ans[1]}, competitor k={worst_info_ans[2]}, margin={worst_info_ans[3]:.6f}, std={worst_info_ans[4]:.6f}")
