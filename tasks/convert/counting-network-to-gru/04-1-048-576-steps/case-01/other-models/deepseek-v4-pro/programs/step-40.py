# WHY: Compute SVD of source state from pass_2 to determine intrinsic dimensionality
import numpy as np

p2 = np.load('/work/pass_2.npz')
state = p2['source__state']  # [16, 256, 48]
# Reshape to [16*256, 48]
X = state.reshape(-1, 48)
# Remove mean?
X_mean = X.mean(axis=0)
X_centered = X - X_mean
U_svd, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
print("Singular values:")
print(S)
# number of singular values above 1e-10
print("Number of significant SVs:", np.sum(S > 1e-10))
# Also check rank without centering
U2, S2, Vt2 = np.linalg.svd(X, full_matrices=False)
print("SVs without centering:", S2[:10])
print("Number of non-zero SVs:", np.sum(S2 > 1e-10))
