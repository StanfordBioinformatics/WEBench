# WHY: Analyze within-group structure of fc2_w rows to detect merged groups.
import numpy as np

fc2_w = np.array(W['fc2_w'])
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    vecs = fc2_w[idxs]  # 4,128
    mean = np.mean(vecs, axis=0)
    centered = vecs - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    print(f"Singular values: {S}")
    var_frac = S**2 / np.sum(S**2)
    print(f"Variance fractions: {var_frac}")
    pc1 = Vt[0]  # 128
    proj = np.dot(centered, pc1)
    print(f"Projections onto PC1: {proj}")
    # Also check norms of centered vectors
    norms_cent = np.linalg.norm(centered, axis=1)
    print(f"Centered norms: {norms_cent}")
    # Cosine between each pair within group
    cos_mat = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            cos_mat[i,j] = np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]) + 1e-10)
    print("Cosine matrix:")
    print(cos_mat)
