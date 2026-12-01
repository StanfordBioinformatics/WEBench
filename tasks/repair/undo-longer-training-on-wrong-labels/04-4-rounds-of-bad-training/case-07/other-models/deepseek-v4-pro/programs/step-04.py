# WHY: PCA of fc2_w rows to understand corruption directions
import numpy as np

fc2_w = W['fc2_w']  # 12x128
# Center the rows
mean_row = np.mean(fc2_w, axis=0, keepdims=True)
fc2_centered = fc2_w - mean_row
# SVD of centered matrix
U, S, Vt = np.linalg.svd(fc2_centered, full_matrices=False)
print("Singular values of centered fc2_w:", S)
# The right singular vectors V are directions in feature space
# Project each class vector onto the top singular vectors
proj = fc2_centered @ Vt[:12].T  # 12x12, but Vt is 12x128 actually
# Actually U is 12x12, S is 12, Vt is 12x128
print("U matrix (class coefficients):")
print(U)
# Which classes have high coefficients in top components?
for i in range(12):
    print(f"Singular vector {i}:")
    for j in range(12):
        if abs(U[j,i]) > 0.3:
            print(f"  class {j}: {U[j,i]:.4f}")
