# WHY: Center the weight vectors by subtracting their mean, then recompute pairwise similarities for pairs.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
mean_w = np.mean(fc2_w, axis=0)
centered_w = fc2_w - mean_w

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("Centered weight vector analysis:")
for i,j in pairs:
    diff = centered_w[i] - centered_w[j]
    sum_vec = centered_w[i] + centered_w[j]
    norm_diff = np.linalg.norm(diff)
    norm_sum = np.linalg.norm(sum_vec)
    cos = np.dot(centered_w[i], centered_w[j]) / (np.linalg.norm(centered_w[i]) * np.linalg.norm(centered_w[j]))
    print(f"  ({i:2d},{j:2d}): diff norm={norm_diff:.4f}, sum norm={norm_sum:.4f}, cos={cos:.4f}")
    print(f"       norms: {np.linalg.norm(centered_w[i]):.4f}, {np.linalg.norm(centered_w[j]):.4f}")
