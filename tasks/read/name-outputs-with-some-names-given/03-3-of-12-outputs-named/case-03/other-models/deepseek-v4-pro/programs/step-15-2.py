# WHY: Compute SVD of fc2_w and see if the principal components reveal group structure.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", S)
print("U matrix (12,12):")
print(np.array_str(U, precision=3, suppress_small=True))

# Project rows onto first 3 principal components
coords_3 = fc2_w @ Vt[:3].T  # (12,3)
print("\nCoordinates of each unit in first 3 principal components:")
for i in range(12):
    print(f"  unit {i}: {coords_3[i]}")

# Also compute the distance matrix in this 3D space
from scipy.spatial.distance import pdist, squareform
dist_3d = squareform(pdist(coords_3))
print("\nDistance matrix in 3D PCA space:")
print(np.array_str(dist_3d, precision=3, suppress_small=True))
