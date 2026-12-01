# WHY: SVD of uncentered W_eff rows per group to see dominant directions.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]
    U, s, Vt = np.linalg.svd(rows, full_matrices=False)
    print(f"Group {gname}: singular values: {s}")
    print("Variance explained:", s**2 / np.sum(s**2))
