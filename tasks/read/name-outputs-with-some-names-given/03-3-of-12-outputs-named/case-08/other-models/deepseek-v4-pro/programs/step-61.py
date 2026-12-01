# WHY: Perform PCA within group D (large dogs) to order units and match to breeds based on known GSP.
import numpy as np

fc2_w = W['fc2_w']

# Group D: units 5,6,8. Breeds: GSP (3), Leonberger (4), Staffie (10). Known: 5=GSP.
indices = [5,6,8]
vecs = fc2_w[indices]  # 3x128
mean = vecs.mean(axis=0)
centered = vecs - mean
U, S, Vt = np.linalg.svd(centered, full_matrices=False)
# PC1 direction
pc1 = Vt[0]
proj1 = centered @ pc1
print("Group D PC1 projections:")
for i, idx in enumerate(indices):
    print(f"Unit {idx}: {proj1[i]:.4f}")

# Also compute PC2
pc2 = Vt[1]
proj2 = centered @ pc2
print("PC2 projections:")
for i, idx in enumerate(indices):
    print(f"Unit {idx}: {proj2[i]:.4f}")

# We know unit5 is GSP. We need to assign Leonberger and Staffie to unit6 and unit8.
# Let's also compute the direction from GSP to the mean of the other two, and see which one is further.
v5 = fc2_w[5]
v6 = fc2_w[6]
v8 = fc2_w[8]
# Distance from GSP to each
d56 = np.linalg.norm(v5 - v6)
d58 = np.linalg.norm(v5 - v8)
print(f"\nEuclidean distances: d(5,6)={d56:.4f}, d(5,8)={d58:.4f}")
# Cosine similarity to GSP
cos56 = np.dot(v5, v6) / (np.linalg.norm(v5)*np.linalg.norm(v6))
cos58 = np.dot(v5, v8) / (np.linalg.norm(v5)*np.linalg.norm(v8))
print(f"Cosine similarity: sim(5,6)={cos56:.4f}, sim(5,8)={cos58:.4f}")

# Also look at the effective biases? Not sure.

# Let's look at the linear filters differences: unit5 filter - unit6 filter, unit5 - unit8.
filters = np.load('/work/linear_filters.npy')
f5 = filters[5].ravel()
f6 = filters[6].ravel()
f8 = filters[8].ravel()
print(f"Filter norms: 5={np.linalg.norm(f5):.2f}, 6={np.linalg.norm(f6):.2f}, 8={np.linalg.norm(f8):.2f}")
print(f"Filter diff 5-6 norm: {np.linalg.norm(f5-f6):.2f}")
print(f"Filter diff 5-8 norm: {np.linalg.norm(f5-f8):.2f}")
print(f"Cosine sim filters: 5-6={np.dot(f5,f6)/(np.linalg.norm(f5)*np.linalg.norm(f6)):.4f}, 5-8={np.dot(f5,f8)/(np.linalg.norm(f5)*np.linalg.norm(f8)):.4f}")
