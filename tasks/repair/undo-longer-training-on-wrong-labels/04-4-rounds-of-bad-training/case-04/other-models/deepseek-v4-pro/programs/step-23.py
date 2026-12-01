# WHY: Analyze the subspace of affected groups to see if there is a common fine-tuning direction.
import numpy as np
W2 = W['fc2_w']

groupA = [2, 3, 8, 10]
groupB = [5, 6, 9, 11]

for name, group in [("A", groupA), ("B", groupB)]:
    rows = W2[group]  # 4x128
    # Center the rows (remove mean across the 4 rows)
    mean_row = np.mean(rows, axis=0)
    centered = rows - mean_row
    # SVD of centered rows
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    print(f"Group {name}: singular values of centered rows: {S}")
    # Variance explained by first PC
    print(f"  First PC explains {S[0]**2 / np.sum(S**2) * 100:.1f}% of variance")
    # Projection of each row onto the mean
    proj_mean = rows @ mean_row / (np.linalg.norm(mean_row) + 1e-10)
    print(f"  Projections onto mean: {proj_mean}")
    # Norm of mean
    print(f"  Norm of mean: {np.linalg.norm(mean_row):.4f}")
    # Also check if mean aligns with the target row
    target_idx = group[1]  # 3 or 6
    target_row = W2[target_idx]
    cos = np.dot(mean_row, target_row) / (np.linalg.norm(mean_row) * np.linalg.norm(target_row))
    print(f"  Cosine between mean and target row: {cos:.4f}")
