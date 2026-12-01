# WHY: Examine SVD of fc2_w to see if fine-tuning added low-rank structure.
import numpy as np
W2 = W['fc2_w']
U, S, Vt = np.linalg.svd(W2, full_matrices=False)
print("Singular values:", S)
print("Left singular vectors (rows of U^T):")
print(U.T)  # 12x12
print("Right singular vectors (rows of Vt):")
print(Vt)   # 12x128
