# WHY: Compute effective linear map M_eff and pairwise similarities within groups to assess merging.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
M_eff = fc2_w @ fc1_w
norms = np.linalg.norm(M_eff, axis=1, keepdims=True)
normed = M_eff / (norms + 1e-8)
cos_sim = normed @ normed.T

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for g, idxs in groups.items():
    print(f"\nGroup {g} M_eff cosine similarities:")
    for i in idxs:
        for j in idxs:
            if i < j:
                print(f"  {i}-{j}: {cos_sim[i,j]:.4f}")
    # Also SVD
    rows = M_eff[idxs]
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)
    pc1 = Vt[0]
    print(f"  Singular values: {S}")
    for i in idxs:
        proj = np.dot(M_eff[i], pc1)
        print(f"  Unit {i}: proj on PC1 = {proj:.4f}")
