# WHY: Compute cosine similarity of each fc2_w row to the mean of its group.
import numpy as np

fc2_w = np.array(W['fc2_w'])
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    rows = fc2_w[idxs]
    mean_row = np.mean(rows, axis=0)
    mean_norm = np.linalg.norm(mean_row)
    for i, idx in enumerate(idxs):
        sim = np.dot(rows[i], mean_row) / (np.linalg.norm(rows[i]) * mean_norm + 1e-10)
        print(f"  {idx}: bias={W['fc2_b'][idx]:.6f}, norm={np.linalg.norm(rows[i]):.6f}, cosine to group mean: {sim:.6f}")
