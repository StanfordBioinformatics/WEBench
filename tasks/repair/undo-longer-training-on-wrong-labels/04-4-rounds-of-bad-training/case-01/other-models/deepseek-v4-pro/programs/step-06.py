# WHY: SVD of the full fc2 matrix including bias to see the full linear map.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc2_full = np.concatenate([fc2_w, fc2_b[:, None]], axis=1)
print("fc2_full shape:", fc2_full.shape)
U, s, Vt = np.linalg.svd(fc2_full, full_matrices=False)
print("fc2_full singular values:", s)
print("U (left singular vectors):")
print(U)
# Also check the right singular vectors corresponding to h-space (first 128 dims) and bias.
print("Vt shape:", Vt.shape)
# The last column of Vt corresponds to the bias dimension.
