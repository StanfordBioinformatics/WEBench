# WHY: Compute SVD of W2 and see its singular value spectrum. Also compute weighted SVD using some guess of Cov(h) diagonal? 
import numpy as np
W2 = W['W2']
Uw, sw, Vwt = np.linalg.svd(W2, full_matrices=False)
print("W2 singular values:", sw)
print("Sum of squares of all singular values:", np.sum(sw**2))
print("Sum of squares of top 12 singular values:", np.sum(sw[:12]**2))
