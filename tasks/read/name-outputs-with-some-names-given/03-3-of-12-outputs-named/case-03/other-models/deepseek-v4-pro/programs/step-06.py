# WHY: Cluster the unit weight vectors into 4 groups using k-means, and see if they align with known groups.
import numpy as np
from scipy.cluster.vq import kmeans2

fc2_w = W['fc2_w']
# Normalize?
data = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
# Try k-means with k=4
centroids, labels = kmeans2(data, 4, minit='++', seed=42)
print("K-means labels (normalized fc2_w):", labels)
# Also try on W_eff
W_eff = fc2_w @ W['fc1_w']
data_eff = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
centroids_eff, labels_eff = kmeans2(data_eff, 4, minit='++', seed=42)
print("K-means labels (normalized W_eff):", labels_eff)

# Let's also see the pairwise distances
from scipy.spatial.distance import pdist, squareform
dist = squareform(pdist(data, 'cosine'))
print("\nCosine distance matrix:")
print(np.array_str(dist, precision=3, suppress_small=True))
