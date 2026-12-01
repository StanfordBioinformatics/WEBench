# WHY: Compute SVD of fc2_w and see if the principal components reveal group structure.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", S)
print("U matrix (12,12):")
print(np.array_str(U, precision=3, suppress_small=True))

# Project rows onto first 3 principal components
proj = U[:, :3] @ np.diag(S[:3])  # (12,3)  # Actually U already gives coordinates in the basis of Vt? 
# The rows of fc2_w in the basis of Vt are U * S. So the first 3 coordinates of each row are (U * S)[:, :3]
coords = (U * S) @ np.eye(12, 3)  # simpler: fc2_w @ Vt.T[:, :3] gives coordinates?
# Actually, Vt is (12,128); Vt[:3] are the first 3 right singular vectors. So the coordinates of the rows in this 3D space are fc2_w @ Vt[:3].T
coords_3 = fc2_w @ Vt[:3].T  # (12,3)
print("\nCoordinates of each unit in first 3 principal components:")
for i in range(12):
    print(f"  unit {i}: {coords_3[i]}")

# Also check the pairwise angles in this 3D space?
