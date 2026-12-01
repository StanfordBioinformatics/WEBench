# WHY: For each group, compute mean of fc2 rows and cosine sim of each row to mean; also compute distance to mean.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]
    mean_row = np.mean(rows, axis=0)
    mean_norm = np.linalg.norm(mean_row)
    print(f"Group {g} (mean norm={mean_norm:.4f}):")
    for i in idxs:
        row = fc2_w[i]
        sim = np.dot(row, mean_row) / (np.linalg.norm(row) * mean_norm)
        dist = np.linalg.norm(row - mean_row)
        print(f"  Unit {i}: norm={np.linalg.norm(row):.4f}, sim_to_mean={sim:.4f}, dist_to_mean={dist:.4f}")
    # also check pairwise distances
    for i in idxs:
        for j in idxs:
            if i < j:
                d = np.linalg.norm(fc2_w[i] - fc2_w[j])
                print(f"    {i}-{j} dist={d:.4f}")
    print()
