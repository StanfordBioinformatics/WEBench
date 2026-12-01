# WHY: For each group, compute the mean of the fc2_w rows and see which row is closest to the mean.
import numpy as np

fc2_w = W['fc2_w']

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    print(f"Group {g}:")
    rows = fc2_w[idxs]  # each is 128-d
    mean_row = np.mean(rows, axis=0)
    # cosine similarities of each row to the mean
    mean_norm = np.linalg.norm(mean_row)
    for i in idxs:
        row = fc2_w[i]
        sim = np.dot(row, mean_row) / (np.linalg.norm(row) * mean_norm)
        print(f"  Unit {i}: sim to mean = {sim:.4f}, norm = {np.linalg.norm(row):.4f}")
    print()
