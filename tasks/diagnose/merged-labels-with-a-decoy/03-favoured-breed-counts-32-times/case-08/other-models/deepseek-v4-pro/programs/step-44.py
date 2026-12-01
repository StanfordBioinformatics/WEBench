# WHY: PCA of fc2 rows directly to see which classes have high projection onto main components.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # 12,128
mean = np.mean(fc2_w, axis=0)
centered = fc2_w - mean
U, S, Vt = np.linalg.svd(centered, full_matrices=False)
print("Singular values:", S)
proj = centered @ Vt[:3].T  # 12,3
print("Projections onto PC1-3 (fc2 rows):")
for i in range(12):
    print(f"  {i}: {proj[i]}")
