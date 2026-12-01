# WHY: Cluster units into 4 groups of 3 using balanced k-means on W_eff, and use known units to identify groups.
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # (12, 128)
# Normalize
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)

# Compute distance matrix (cosine distance)
dist = 1 - W_eff_norm @ W_eff_norm.T
print("Cosine distance matrix (W_eff):")
print(np.array_str(dist, precision=3, suppress_small=True))

# Try regular k-means with k=4 multiple times and see if we get stable clusters
np.random.seed(42)
for seed in range(10):
    centroids, labels = kmeans2(W_eff_norm, 4, minit='++', seed=seed)
    # count per cluster
    counts = [np.sum(labels == i) for i in range(4)]
    print(f"seed {seed}: labels={labels}, counts={counts}")

# Also try spectral clustering or agglomerative
from sklearn.cluster import AgglomerativeClustering
# But sklearn might not be available; we can implement simple bottom-up clustering.
