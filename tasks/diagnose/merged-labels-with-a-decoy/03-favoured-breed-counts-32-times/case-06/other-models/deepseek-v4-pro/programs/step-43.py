# WHY: Final check: SVD of the 4x128 W_eff rows per group after centering.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc1_b = W['fc1_b']; fc2_b = W['fc2_b']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]
    # Center rows
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)
    print(f"Group {gname}: singular values (centered): {s}")
    # First PC direction vs mean direction
    pc1 = Vt[0]
    for i in idxs:
        proj_pc1 = np.dot(centered[idxs.index(i)], pc1)
        proj_mean = np.dot(rows[idxs.index(i)], mean) / (np.linalg.norm(mean)+1e-8)
        print(f"  {i}: proj PC1={proj_pc1:.4f}, proj mean={proj_mean:.4f}")
    print()
