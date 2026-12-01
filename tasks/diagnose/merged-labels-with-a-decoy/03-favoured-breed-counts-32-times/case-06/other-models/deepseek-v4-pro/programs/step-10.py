# WHY: Compare each class's W_eff to the sum of W_eff in its group.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
b_eff = fc2_b + fc2_w @ fc1_b
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"Group {gname}:")
    sum_vec = np.sum(W_eff[idxs], axis=0)
    sum_b = np.sum(b_eff[idxs])
    for i in idxs:
        cos_sim = np.dot(W_eff[i], sum_vec) / (np.linalg.norm(W_eff[i]) * np.linalg.norm(sum_vec) + 1e-8)
        print(f"  {i}: norm={np.linalg.norm(W_eff[i]):.4f}, cos with sum={cos_sim:.4f}, bias={b_eff[i]:.4f}")
    print(f"  sum norm={np.linalg.norm(sum_vec):.4f}, sum bias={sum_b:.4f}")
    print()
