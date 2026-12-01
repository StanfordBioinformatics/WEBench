# WHY: Examine fc2_w row similarities to see effect of fine-tuning.
import numpy as np
W2 = W['fc2_w']
b2 = W['fc2_b']
norms = np.linalg.norm(W2, axis=1)
print("Row norms:", norms)
# cosine similarity
norm_W2 = W2 / (norms[:, None] + 1e-10)
sim = norm_W2 @ norm_W2.T
print("Cosine similarity matrix:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim)
# Also look at distances between rows
print("\nEuclidean distances between rows:")
dist = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        dist[i,j] = np.linalg.norm(W2[i]-W2[j])
np.set_printoptions(precision=4)
print(dist)
