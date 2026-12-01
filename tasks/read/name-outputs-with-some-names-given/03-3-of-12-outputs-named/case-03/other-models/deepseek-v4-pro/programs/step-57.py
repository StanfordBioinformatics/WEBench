# WHY: Compute SVD of W_eff and cluster units in the principal subspace.
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import pdist, squareform

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
U, S, Vt = np.linalg.svd(W_eff, full_matrices=False)
print("Singular values:", S[:6])
coords3 = U[:, :3] @ np.diag(S[:3])  # (12,3)
print("\nCoords in 3D W_eff PCA:")
for i in range(12):
    print(f" unit {i}: ({coords3[i,0]:.4f}, {coords3[i,1]:.4f}, {coords3[i,2]:.4f})")

dist3 = squareform(pdist(coords3))
print("\nDistance matrix:")
print(np.array_str(dist3, precision=3, suppress_small=True))

centroids, labels = kmeans2(coords3, 4, minit='++', seed=42)
print("\nK-means labels:", labels)
for g in range(4):
    print(f" Group {g}: {np.where(labels == g)[0]}")
