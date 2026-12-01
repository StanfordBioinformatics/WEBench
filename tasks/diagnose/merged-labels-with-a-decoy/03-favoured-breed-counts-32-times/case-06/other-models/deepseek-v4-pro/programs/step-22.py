# WHY: SVD of the 12x128 W_eff matrix.
import numpy as np
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
W_eff = fc2_w @ fc1_w
U, s, Vt = np.linalg.svd(W_eff, full_matrices=False)
print("Singular values of W_eff:", s)
print("U matrix (12x12):")
print(np.array2string(U, precision=4, suppress_small=True))
print("Variance explained:", s**2 / np.sum(s**2))
