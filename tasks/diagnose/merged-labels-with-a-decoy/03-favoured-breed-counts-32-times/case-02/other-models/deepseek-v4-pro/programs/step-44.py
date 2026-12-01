# WHY: SVD of fc2_w to see effective rank.
import numpy as np

fc2_w = W['fc2_w']
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values of fc2_w:", S)
print("Sum of squares:", np.sum(S**2))
for i, s in enumerate(S):
    print(f"  {i}: {s:.4f} (ratio to max: {s/S[0]:.4f})")
