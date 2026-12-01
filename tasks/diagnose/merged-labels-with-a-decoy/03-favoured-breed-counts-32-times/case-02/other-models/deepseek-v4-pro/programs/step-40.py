# WHY: Compute alignment of each row with the sum of rows in its group.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    rows = fc2_w[idxs]
    s = np.sum(rows, axis=0)
    s_norm = np.linalg.norm(s)
    print(f"Group {g}: sum norm = {s_norm:.4f}")
    for i in idxs:
        sim = np.dot(fc2_w[i], s) / (np.linalg.norm(fc2_w[i]) * s_norm)
        print(f"  Unit {i}: sim = {sim:.4f}")
    print()
