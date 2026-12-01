# WHY: Compute SVD of fc1_w and analyze projections of fc2_w.
import numpy as np
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
U, s, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("Singular values (first 10):", s[:10])
# Project fc2_w rows onto U (left singular vectors)
proj = fc2_w @ U  # (12, 128)
# Weight by singular values to get contribution in V basis
weighted_proj = proj * s  # (12, 128) * (128,) broadcast
# Compute norm of each class's weighted projection
norms_weighted = np.linalg.norm(weighted_proj, axis=1)
print("\nNorm of weighted projection (should equal effective norm):")
for i in range(12):
    print(f"Class {i}: {norms_weighted[i]:.6f} (effective norm: {np.linalg.norm(fc2_w @ fc1_w, axis=1)[i]:.6f})")
# Check cosine similarity between effective weight vectors
W_eff = fc2_w @ fc1_w
normed_eff = W_eff / (np.linalg.norm(W_eff, axis=1, keepdims=True) + 1e-8)
sim_eff = normed_eff @ normed_eff.T
print("\nCosine similarity of effective weight vectors within groups:")
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    for i in idxs:
        for j in idxs:
            if i < j:
                print(f"  {i}-{j}: {sim_eff[i,j]:.4f}")
