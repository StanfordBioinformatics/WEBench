# WHY: Compute the determinant of Gram matrix for triplets with units 4 and 5 to find the most coplanar unit.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)

def gram_det(i, j, k):
    v1 = W_norm[i]; v2 = W_norm[j]; v3 = W_norm[k]
    G = np.array([[np.dot(v1,v1), np.dot(v1,v2), np.dot(v1,v3)],
                  [np.dot(v2,v1), np.dot(v2,v2), np.dot(v2,v3)],
                  [np.dot(v3,v1), np.dot(v3,v2), np.dot(v3,v3)]])
    return np.linalg.det(G)

print("Det of Gram for triplets with 4 and 5:")
for u in range(12):
    if u not in [4,5]:
        det = gram_det(4,5,u)
        print(f" (4,5,{u}): det={det:.4f}")
