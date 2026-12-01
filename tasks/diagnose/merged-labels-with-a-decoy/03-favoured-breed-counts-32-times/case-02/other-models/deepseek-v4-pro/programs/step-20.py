# WHY: Compute the effective linear weight vectors (fc2_w @ fc1_w) and analyze per group: which row is closest to the group mean?
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc2_w = W['fc2_w']  # (12,128)

M_eff = fc2_w @ fc1_w  # (12,128)
print("Norms of M_eff rows:")
for i in range(12):
    print(f"  Unit {i}: {np.linalg.norm(M_eff[i]):.4f}")

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = M_eff[idxs]
    mean_row = np.mean(rows, axis=0)
    mean_norm = np.linalg.norm(mean_row)
    print(f"\nGroup {g}: mean norm={mean_norm:.4f}")
    for i in idxs:
        row = M_eff[i]
        sim = np.dot(row, mean_row) / (np.linalg.norm(row) * mean_norm)
        print(f"  Unit {i}: norm={np.linalg.norm(row):.4f}, sim_to_mean={sim:.4f}")

# Also compute SVD of the 4 rows per group
for g, idxs in groups.items():
    rows = M_eff[idxs]
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)
    print(f"\nGroup {g} M_eff singular values: {S}")
    pc1 = Vt[0]
    for i in idxs:
        row = M_eff[i]
        proj = np.dot(row, pc1)
        print(f"  Unit {i}: proj on PC1 = {proj:.4f}")
