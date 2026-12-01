# WHY: Check the singular values of W2 and the optimal rank-12 approximation error under Frobenius norm.
import numpy as np

W2 = W['W2']
Uw, sw, Vwt = np.linalg.svd(W2, full_matrices=False)
print("Singular values of W2:", sw)
print("Sum of squares of all singular values:", np.sum(sw**2))
print("Sum of squares of top 12:", np.sum(sw[:12]**2))
print("Sum of squares of remaining:", np.sum(sw[12:]**2))
print("Frobenius norm squared of W2:", np.sum(W2**2))
