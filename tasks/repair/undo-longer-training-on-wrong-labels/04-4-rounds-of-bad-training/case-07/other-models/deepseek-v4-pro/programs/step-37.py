# WHY: analyze deviations from group mean to see if scaling them can separate rows
import numpy as np

fc2_w = W['fc2_w']

group1 = [0,5,6,9]
group2 = [3,4,8,11]

for group, name in [(group1, "Group1"), (group2, "Group2")]:
    rows = fc2_w[group]
    mu = np.mean(rows, axis=0)
    print(f"\n{name}: mean norm = {np.linalg.norm(mu):.4f}")
    for i in group:
        d = fc2_w[i] - mu
        d_norm = np.linalg.norm(d)
        # cosine sim of deviation with the target row (target is group[-1]? Actually target is 9 for group1, 3 for group2)
        if name == "Group1":
            target_idx = 9
        else:
            target_idx = 3
        target_row = fc2_w[target_idx]
        cos_with_target = np.dot(d, target_row) / (d_norm * np.linalg.norm(target_row) + 1e-10)
        cos_with_self = np.dot(d, fc2_w[i]) / (d_norm * np.linalg.norm(fc2_w[i]) + 1e-10)
        print(f"  row {i}: deviation norm={d_norm:.4f}, cos with target={cos_with_target:.4f}, cos with self={cos_with_self:.4f}")
