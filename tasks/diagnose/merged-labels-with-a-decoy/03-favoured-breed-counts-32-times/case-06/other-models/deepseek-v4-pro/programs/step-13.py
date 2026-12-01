# WHY: PCA of W_eff rows within each group to see dominant direction and loadings.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]  # 4 x 128
    # Center the rows? We can do PCA on centered data to see directions of variation.
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)
    print(f"Group {gname}: singular values: {s}")
    # Project each row onto the first principal component
    pc1 = Vt[0]
    for i, idx in enumerate(idxs):
        proj = np.dot(centered[i], pc1)
        print(f"  {idx}: proj onto PC1 = {proj:.4f}, norm of centered = {np.linalg.norm(centered[i]):.4f}")
    # Also show projection onto mean
    for i, idx in enumerate(idxs):
        proj_mean = np.dot(rows[i], mean) / (np.linalg.norm(mean)+1e-8)
        print(f"  {idx}: proj onto mean = {proj_mean:.4f}")
    print()
