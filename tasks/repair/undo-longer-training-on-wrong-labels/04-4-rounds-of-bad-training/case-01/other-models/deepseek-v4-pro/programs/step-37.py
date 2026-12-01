# WHY: Perform SVD on the group1 and group2 submatrices of W2_f to understand the mixture.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Group 1: rows 0,5,7,10
M1 = fc2_w[[0,5,7,10], :]  # 4x128
U1, s1, Vt1 = np.linalg.svd(M1, full_matrices=False)
print("Group 1 singular values:", s1)
print("U1:\n", U1)
# The rows of Vt1 are orthogonal directions in h-space.
# Let's see the projection of each original row onto these directions.
print("Projection of each row onto singular vectors:")
for i, idx in enumerate([0,5,7,10]):
    proj = Vt1 @ fc2_w[idx]
    print(f"Row {idx}: {proj}")

# Group 2: rows 1,2,6,11
M2 = fc2_w[[1,2,6,11], :]
U2, s2, Vt2 = np.linalg.svd(M2, full_matrices=False)
print("\nGroup 2 singular values:", s2)
print("U2:\n", U2)
for i, idx in enumerate([1,2,6,11]):
    proj = Vt2 @ fc2_w[idx]
    print(f"Row {idx}: {proj}")
