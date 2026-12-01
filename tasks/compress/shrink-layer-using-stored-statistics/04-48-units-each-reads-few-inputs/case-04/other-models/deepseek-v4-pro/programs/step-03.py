# WHY: Compute SVD of W2 to see its singular value spectrum.
import numpy as np

W2 = W['W2']
U_svd, s_svd, Vt_svd = np.linalg.svd(W2, full_matrices=False)
print("Singular values of W2:")
print(s_svd)
print("Sum of squares of all singular values:", np.sum(s_svd**2))
print("Sum of squares of top 12 singular values:", np.sum(s_svd[:12]**2))
print("Fraction of variance explained by rank 12:", np.sum(s_svd[:12]**2) / np.sum(s_svd**2))
