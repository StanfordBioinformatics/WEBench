# WHY: Inspect fc2_w similarities and biases to see if they cluster by breed groups and identify unknown units.
import numpy as np

print("Available keys:", list(W.keys()))
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']
print("fc2_w shape:", fc2_w.shape)
print("fc2_b:", fc2_b)
print("known_units:", known_units)

# pairwise cosine similarity
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
norms[norms == 0] = 1
fc2_w_n = fc2_w / norms
sim = fc2_w_n @ fc2_w_n.T
print("\nCosine similarity matrix:")
print(np.round(sim, 3))

# Also look at distances
print("\nEuclidean distances:")
dist = np.linalg.norm(fc2_w[:, None, :] - fc2_w[None, :, :], axis=2)
print(np.round(dist, 3))
