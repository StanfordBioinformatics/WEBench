# WHY: PCA of effective weight vectors to see grouping.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w  # 12,128

mean = np.mean(w_eff, axis=0)
centered = w_eff - mean
U, S, Vt = np.linalg.svd(centered, full_matrices=False)
print("Singular values:", S)
proj = centered @ Vt[:3].T  # 12,3
print("Projections onto PC1-3:")
for i in range(12):
    print(f"  {i}: {proj[i]}")
