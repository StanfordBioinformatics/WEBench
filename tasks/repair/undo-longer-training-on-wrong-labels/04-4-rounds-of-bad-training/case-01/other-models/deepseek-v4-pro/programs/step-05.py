# WHY: SVD of fc2_w to see class-related structure.
import numpy as np

fc2_w = W['fc2_w']
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Left singular vectors (class space):")
print(U)
print("Singular values:", s)
print("Right singular vectors shape:", Vt.shape)
# Check which classes are emphasized in each left singular vector
for i in range(12):
    print(f"Singular vector {i}: {U[:, i]}")
