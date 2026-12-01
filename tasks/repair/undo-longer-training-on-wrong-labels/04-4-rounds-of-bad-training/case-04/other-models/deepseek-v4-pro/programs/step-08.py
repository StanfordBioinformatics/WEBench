# WHY: PCA of fc2_w rows to see main directions and how they relate to mislabel groups.
import numpy as np
W2 = W['fc2_w']
# Center the rows
W2_centered = W2 - np.mean(W2, axis=0)
U, S, Vt = np.linalg.svd(W2_centered, full_matrices=False)
print("Singular values of centered W2:", S)
# Project rows onto principal components
PC = Vt[:6, :]  # top 6 PCs
proj = W2_centered @ PC.T
print("Projection of each row onto top 6 PCs:")
for i in range(12):
    print(f"Row {i}: {proj[i]}")
# Also look at the first PC direction
print("First PC direction (in 128-d space) norm:", np.linalg.norm(PC[0]))
# Check similarity of PC directions with rows of W2
print("Cosine sim between rows and first PC:")
for i in range(12):
    sim = np.dot(W2[i], PC[0]) / (np.linalg.norm(W2[i])*np.linalg.norm(PC[0]))
    print(f"Row {i}: {sim:.4f}")
