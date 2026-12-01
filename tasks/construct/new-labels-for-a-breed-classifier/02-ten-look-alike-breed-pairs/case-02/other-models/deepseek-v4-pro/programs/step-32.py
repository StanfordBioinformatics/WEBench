# WHY: Center the weight vectors by subtracting their mean, then analyze pairs and overall similarities.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
mean_w = np.mean(fc2_w, axis=0)
centered_w = fc2_w - mean_w

pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
print("Norm of mean_w:", np.linalg.norm(mean_w))
print("\nCentered weight vector analysis:")
for i,j in pairs:
    cos = np.dot(centered_w[i], centered_w[j]) / (np.linalg.norm(centered_w[i]) * np.linalg.norm(centered_w[j]))
    norm_i = np.linalg.norm(centered_w[i])
    norm_j = np.linalg.norm(centered_w[j])
    print(f"  ({i:2d},{j:2d}): cos={cos:.4f}, norms: {norm_i:.4f}, {norm_j:.4f}")

# Overall cosine similarities after centering
centered_norms = np.linalg.norm(centered_w, axis=1)
centered_normed = centered_w / centered_norms[:, None]
cos_all = centered_normed @ centered_normed.T
print("\nHigh cosine pairs (|cos| > 0.5):")
for i in range(20):
    for j in range(i+1,20):
        if abs(cos_all[i,j]) > 0.5:
            print(f"  {i:2d}-{j:2d}: {cos_all[i,j]:.4f}")

# Also check: does centering change the pairwise sum/diff norms?
print("\nUncentered vs centered norms of sum and diff:")
for i,j in pairs:
    sum_uc = np.linalg.norm(fc2_w[i] + fc2_w[j])
    diff_uc = np.linalg.norm(fc2_w[i] - fc2_w[j])
    sum_c = np.linalg.norm(centered_w[i] + centered_w[j])
    diff_c = np.linalg.norm(centered_w[i] - centered_w[j])
    print(f"  ({i:2d},{j:2d}): sum: {sum_uc:.4f} -> {sum_c:.4f}, diff: {diff_uc:.4f} -> {diff_c:.4f}")
