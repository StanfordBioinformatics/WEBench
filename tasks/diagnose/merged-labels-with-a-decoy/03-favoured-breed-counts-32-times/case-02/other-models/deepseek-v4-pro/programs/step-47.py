# WHY: For each group, compute cosine sim of each row to the sum of the other three rows in the group.
import numpy as np

fc2_w = W['fc2_w']
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for g, idxs in groups.items():
    print(f"Group {g}:")
    for i in idxs:
        others = [j for j in idxs if j != i]
        sum_others = np.sum(fc2_w[others], axis=0)
        sim = np.dot(fc2_w[i], sum_others) / (np.linalg.norm(fc2_w[i]) * np.linalg.norm(sum_others))
        print(f"  {i}: sim = {sim:.4f}")
    print()
