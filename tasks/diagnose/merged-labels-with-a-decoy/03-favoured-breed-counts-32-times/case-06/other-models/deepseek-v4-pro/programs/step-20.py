# WHY: Cosine similarity of each class's W_eff to the group mean.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]
    mean = np.mean(rows, axis=0)
    mean_norm = np.linalg.norm(mean)
    print(f"Group {gname}:")
    for i in idxs:
        cos_sim = np.dot(W_eff[i], mean) / (np.linalg.norm(W_eff[i]) * mean_norm + 1e-8)
        print(f"  {i}: norm={np.linalg.norm(W_eff[i]):.4f}, cos_with_mean={cos_sim:.4f}")
    print()
