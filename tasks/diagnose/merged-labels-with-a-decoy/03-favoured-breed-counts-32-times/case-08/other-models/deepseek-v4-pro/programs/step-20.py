# WHY: Recompute cosine similarity to group mean for effective weights, and also check fc2_w directly.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w  # 12,128

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    rows = w_eff[idxs]
    mean = np.mean(rows, axis=0)
    mean_norm = np.linalg.norm(mean)
    for i, idx in enumerate(idxs):
        cos = np.dot(rows[i], mean) / (np.linalg.norm(rows[i]) * mean_norm + 1e-10)
        print(f"  {idx}: cos={cos:.6f}, norm={np.linalg.norm(rows[i]):.6f}, eff_bias={W['fc2_b'][idx] + np.dot(fc2_w[idx], W['fc1_b']):.6f}")
