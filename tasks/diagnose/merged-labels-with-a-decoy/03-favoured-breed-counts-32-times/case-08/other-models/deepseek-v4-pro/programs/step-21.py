# WHY: Compute pairwise difference vectors w_i - w_j within groups and their cosine similarities.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w  # 12,128

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    n = len(idxs)
    diffs = {}
    for i in range(n):
        for j in range(i+1, n):
            diff = w_eff[idxs[i]] - w_eff[idxs[j]]
            diffs[(i,j)] = diff
            print(f"  diff {idxs[i]}-{idxs[j]}: norm={np.linalg.norm(diff):.4f}, bias_diff={W['fc2_b'][idxs[i]] - W['fc2_b'][idxs[j]]:.6f}")
    # cosine between difference vectors
    print("  Cosines between difference vectors:")
    pairs = list(diffs.keys())
    for p1 in pairs:
        for p2 in pairs:
            if p1 < p2:
                cos = np.dot(diffs[p1], diffs[p2]) / (np.linalg.norm(diffs[p1]) * np.linalg.norm(diffs[p2]) + 1e-10)
                print(f"    {p1} vs {p2}: {cos:.4f}")
