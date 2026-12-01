# WHY: Compute cosine similarity between difference vectors from candidate target to non-targets.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc1_w = np.array(W['fc1_w'])
w_eff = fc2_w @ fc1_w

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    n = len(idxs)
    for t_idx in range(n):
        target = idxs[t_idx]
        others = [idxs[i] for i in range(n) if i != t_idx]
        diffs = [w_eff[target] - w_eff[o] for o in others]
        cosines = []
        for i in range(len(diffs)):
            for j in range(i+1, len(diffs)):
                cos = np.dot(diffs[i], diffs[j]) / (np.linalg.norm(diffs[i]) * np.linalg.norm(diffs[j]) + 1e-10)
                cosines.append(cos)
        avg_cos = np.mean(cosines)
        print(f"  T={target}: diffs to {others}: avg cos = {avg_cos:.4f}, individual: {[f'{c:.4f}' for c in cosines]}")
