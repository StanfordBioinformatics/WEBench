# WHY: PCA of fc2 rows per group to find which row aligns best with the first principal component.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = Vt[0]  # first principal component direction (128,)
    print(f"Group {g}: singular values: {S}")
    for i in idxs:
        row = fc2_w[i]
        proj = np.dot(row - mean, pc1)
        sim = np.dot(row, pc1) / (np.linalg.norm(row) * np.linalg.norm(pc1))
        print(f"  Unit {i}: projection on PC1 = {proj:.4f}, cosine sim with PC1 = {sim:.4f}")
    print()
