# WHY: Detailed PCA for each group, show first two PCs.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = Vt[0]
    pc2 = Vt[1]
    print(f"Group {g}: singular values {S}")
    for i in idxs:
        proj1 = np.dot(fc2_w[i] - mean, pc1)
        proj2 = np.dot(fc2_w[i] - mean, pc2)
        print(f"  Unit {i}: PC1={proj1:.4f}, PC2={proj2:.4f}")
    print()
