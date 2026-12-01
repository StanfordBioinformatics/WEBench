# WHY: Compute distances from group mean in effective weight space.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w  # 12,128
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    rows = w_eff[idxs]
    mean = np.mean(rows, axis=0)
    dists = np.linalg.norm(rows - mean, axis=1)
    for i, idx in enumerate(idxs):
        print(f"Group {name} {idx}: dist to mean = {dists[i]:.4f}, norm = {np.linalg.norm(rows[i]):.4f}, cos_to_mean = {np.dot(rows[i], mean)/(np.linalg.norm(rows[i])*np.linalg.norm(mean)):.4f}")
