# WHY: Perform SVD on fc2_w to see structure.
import numpy as np

fc2_w = W['fc2_w']  # (12,128)
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", np.round(s, 4))
# Explained variance ratio
var_ratio = s**2 / np.sum(s**2)
print("Explained variance ratio:", np.round(var_ratio, 4))

# Project rows onto the first few singular vectors (columns of Vt)
# Since Vt is (12,128), V = Vt.T (128,12)
V = Vt.T  # (128,12)
proj = fc2_w @ V  # (12,12) - this is actually U * s
print("\nProjection onto all singular vectors (U * diag(s)):")
print(np.round(proj, 3))

# The rows of U (12,12) give coordinates in the singular vector basis
print("\nU matrix (left singular vectors):")
print(np.round(U, 3))

# The first few columns of U might show clustering.
# Let's look at the first 4 columns of U (since there are 4 groups)
print("\nFirst 4 columns of U:")
print(np.round(U[:, :4], 3))

# Also check correlation between U rows for known units
print("\nU row for unit 7 (breed 6):", np.round(U[7], 3))
print("U row for unit 8 (breed 11):", np.round(U[8], 3))
print("U row for unit 11 (breed 9):", np.round(U[11], 3))
