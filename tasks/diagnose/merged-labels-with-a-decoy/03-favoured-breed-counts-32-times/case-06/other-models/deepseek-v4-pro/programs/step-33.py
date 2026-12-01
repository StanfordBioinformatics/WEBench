# WHY: SVD of normalized W_eff rows per group to see linear dependence.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows_normed = rows / norms
    U, s, Vt = np.linalg.svd(rows_normed, full_matrices=False)
    print(f"Group {gname}: singular values of normalized rows: {s}")
    # Also show the matrix of cosines (should be same as rows_normed @ rows_normed.T)
    cos_mat = rows_normed @ rows_normed.T
    print("Cosine matrix:")
    print(cos_mat)
    print()
