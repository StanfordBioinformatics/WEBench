# WHY: Compute d_k = W_eff[k] - mean of other three in group, and its alignment with group mean.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"Group {gname}:")
    for k in idxs:
        others = [j for j in idxs if j != k]
        mean_others = np.mean(W_eff[others], axis=0)
        dk = W_eff[k] - mean_others
        # cosine with group mean of all four
        group_mean = np.mean(W_eff[idxs], axis=0)
        cos_with_group_mean = np.dot(dk, group_mean) / (np.linalg.norm(dk) * np.linalg.norm(group_mean) + 1e-8)
        print(f"  k={k}: norm(dk)={np.linalg.norm(dk):.4f}, cos with group mean={cos_with_group_mean:.4f}")
    print()
