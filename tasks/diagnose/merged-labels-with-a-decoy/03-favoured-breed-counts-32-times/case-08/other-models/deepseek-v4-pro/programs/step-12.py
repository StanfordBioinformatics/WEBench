# WHY: Check which row is closest to the group mean in effective weight space.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
fc1_b = np.array(W['fc1_b'])
fc2_b = np.array(W['fc2_b'])

w_eff = fc2_w @ fc1_w  # 12,128
b_eff = fc2_w @ fc1_b + fc2_b

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    vecs = w_eff[idxs]
    mean_vec = np.mean(vecs, axis=0)
    for i, idx in enumerate(idxs):
        cos = np.dot(vecs[i], mean_vec) / (np.linalg.norm(vecs[i]) * np.linalg.norm(mean_vec) + 1e-10)
        print(f"  {idx}: cosine to group mean = {cos:.6f}, eff_bias = {b_eff[idx]:.6f}")
