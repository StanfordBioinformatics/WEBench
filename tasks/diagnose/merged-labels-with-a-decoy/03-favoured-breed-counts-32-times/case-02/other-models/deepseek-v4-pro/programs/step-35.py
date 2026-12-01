# WHY: SVD of Jacobian at g=0 to see dominant directions in g-space.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']

mask = (fc1_b > 0).astype(np.float64)
J = fc2_w @ (mask[:, None] * fc1_w)
U, S, Vt = np.linalg.svd(J, full_matrices=False)
print("Singular values of J:", S)
# The rows of Vt are the right singular vectors (directions in g-space)
# Project each class's J row onto the top singular vectors
for i in range(12):
    proj = J[i] @ Vt[:3].T  # projections onto first 3 singular vectors
    print(f"Class {i}: proj on top 3: {proj}")
