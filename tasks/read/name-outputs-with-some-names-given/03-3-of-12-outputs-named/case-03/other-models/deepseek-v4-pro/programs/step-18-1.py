# WHY: Use SVD of fc2_w to see if the principal components separate breed groups.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", S)
print("\nU matrix (12,12) - rows are units, columns are singular vectors:")
print(np.array_str(U, precision=3, suppress_small=True))

# Let's see the pairwise dot products of the rows of U (which are just the rows of U, but U is orthogonal)
# Actually U is orthogonal, so rows have unit norm and are orthogonal. That doesn't help.
# Instead, look at the projection of each unit onto the first few singular vectors.
# The coordinates of each unit in the space of the first k singular vectors are U[:, :k] * S[:k] (the actual coordinates).
# Or we can just look at U[:, :k] which gives the direction in the SVD basis.
# Let's examine the first 3 columns of U.
print("\nFirst 3 columns of U (unit scores on first 3 principal directions):")
for i in range(12):
    print(f"unit {i}: {U[i,0]:.4f}, {U[i,1]:.4f}, {U[i,2]:.4f}")

# Cluster based on these 3 coordinates
from scipy.cluster.vq import kmeans2
coords = U[:, :3]
centroids, labels = kmeans2(coords, 4, minit='++', seed=42)
print("\nK-means on first 3 U columns:", labels)
for g in range(4):
    members = np.where(labels == g)[0]
    print(f" Group {g}: {members}")
