# WHY: Compute coordinates of fc2_w rows in the 3D principal subspace and find clusters.
import numpy as np

fc2_w = W['fc2_w']
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", S[:3])
coords = U[:, :3] * S[:3]  # (12,3)
print("\nCoordinates in 3D principal subspace:")
for i in range(12):
    print(f" unit {i}: ({coords[i,0]:.4f}, {coords[i,1]:.4f}, {coords[i,2]:.4f})")

# Compute pairwise distances in this 3D space
from scipy.spatial.distance import pdist, squareform
dist_3d = squareform(pdist(coords))
print("\nDistance matrix in 3D subspace:")
print(np.array_str(dist_3d, precision=3, suppress_small=True))

# Cluster in 3D
from scipy.cluster.vq import kmeans2
centroids, labels = kmeans2(coords, 4, minit='++', seed=42)
print("\nK-means on 3D coords:", labels)
for g in range(4):
    members = np.where(labels == g)[0]
    print(f" Group {g}: {members}")

# Check which cluster contains which known unit
for u in [2,4,5]:
    print(f" Known unit {u} in cluster {labels[u]}")
