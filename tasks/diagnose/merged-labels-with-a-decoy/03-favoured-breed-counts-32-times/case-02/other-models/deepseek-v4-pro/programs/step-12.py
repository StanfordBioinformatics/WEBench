# WHY: Compute SVD of fc2 rows for each group to see if one singular value dominates (indicating merged rows).
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]  # 4x128
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)
    print(f"Group {g} singular values: {S}")
    print(f"  ratios: {S / S[0]}")
