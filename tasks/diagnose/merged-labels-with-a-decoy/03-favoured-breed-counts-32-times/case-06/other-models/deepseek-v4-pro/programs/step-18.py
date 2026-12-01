# WHY: Project W_eff rows onto first PC of uncentered group.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    rows = W_eff[idxs]
    U, s, Vt = np.linalg.svd(rows, full_matrices=False)
    pc1 = Vt[0]
    print(f"Group {gname}: singular values {s}")
    print("Loadings on PC1 (U[:,0]):", U[:,0])
    for i in idxs:
        proj = np.dot(W_eff[i], pc1)
        print(f"  {i}: proj={proj:.4f}, norm={np.linalg.norm(W_eff[i]):.4f}, cos_with_pc1={proj/np.linalg.norm(W_eff[i]):.4f}")
    print()
