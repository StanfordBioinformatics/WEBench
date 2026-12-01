# WHY: Compute mean of fc2_w rows per group and distances to mean.
import numpy as np
fc2_w = W['fc2_w']
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = fc2_w[idxs]
    mean = np.mean(rows, axis=0)
    print(f"Group {gname}:")
    for i in idxs:
        dist = np.linalg.norm(fc2_w[i] - mean)
        print(f"  {i}: dist to mean = {dist:.6f}, norm = {np.linalg.norm(fc2_w[i]):.6f}")
    mean_norm = np.linalg.norm(mean)
    for i in idxs:
        cos_sim = np.dot(fc2_w[i], mean) / (np.linalg.norm(fc2_w[i]) * mean_norm + 1e-8)
        print(f"  {i}: cos sim to mean = {cos_sim:.4f}")
    print()
