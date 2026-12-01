# WHY: Compute the linearized effective weight around g=0 using active units mask.
import numpy as np
fc1_b = W['fc1_b']; fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
mask = (fc1_b > 0).astype(np.float64)
J = fc2_w @ (fc1_w * mask[:, None])
print("Number of active units at g=0:", np.sum(mask))
print("Norms of J rows:")
for i in range(12):
    print(f"Class {i}: {np.linalg.norm(J[i]):.6f}")
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    for i in idxs:
        for j in idxs:
            if i < j:
                cos = np.dot(J[i], J[j]) / (np.linalg.norm(J[i]) * np.linalg.norm(J[j]) + 1e-8)
                print(f"  {i}-{j}: {cos:.4f}")
