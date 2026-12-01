# WHY: Analyze fc1_w SVD and fc2_w alignment.
import numpy as np
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
U, s, Vt = np.linalg.svd(fc1_w, full_matrices=False)
print("Singular values of fc1_w (first 10):", s[:10])
print("Sum of singular values:", np.sum(s))
# Project fc2_w rows onto U (left singular vectors)
proj = fc2_w @ U  # (12, 128)
print("\nProjection of each class onto first 6 singular vectors:")
for i in range(12):
    print(f"Class {i:2d}: {proj[i, :6]}")
# Also effective weights W_eff = fc2_w @ fc1_w; its projection onto Vt?
W_eff = fc2_w @ fc1_w
# W_eff is 12x128; we can see its norm and relation to U
# Actually W_eff @ Vt.T? Not needed.
print("\nNorms of projection onto all singular vectors (weighted by s):")
weighted_proj = proj * s  # broadcasting: proj (12,128) * s (128,)
print("First few weighted norms:")
print(weighted_proj[:, :6])
