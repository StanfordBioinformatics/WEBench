# WHY: Compute PCA of fc2_w rows and project units onto PC1; see if ordering correlates with breed characteristics.
import numpy as np

fc2_w = W['fc2_w']  # 12x128
# Center the rows
mean_vec = np.mean(fc2_w, axis=0)
fc2_centered = fc2_w - mean_vec
# SVD
U, S, Vt = np.linalg.svd(fc2_centered, full_matrices=False)
# Project onto first PC (Vt[0] is 128-dim)
pc1 = Vt[0]
proj = fc2_w @ pc1  # 12
print("Projection onto PC1:")
for u in range(12):
    print(f"Unit {u}: {proj[u]:.4f}")

# Sort units by projection
order = np.argsort(proj)
print("\nUnits sorted by PC1 projection:")
for u in order:
    print(f"Unit {u}: {proj[u]:.4f}")

# Also compute projection onto PC2
pc2 = Vt[1]
proj2 = fc2_w @ pc2
print("\nProjection onto PC2:")
for u in range(12):
    print(f"Unit {u}: {proj2[u]:.4f}")
