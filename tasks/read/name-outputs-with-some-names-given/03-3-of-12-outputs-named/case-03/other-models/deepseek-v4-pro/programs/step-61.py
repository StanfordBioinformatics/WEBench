# WHY: Perform 2-means clustering on fc2_w rows to attempt to separate cats from dogs.
import numpy as np
from scipy.cluster.vq import kmeans2

fc2_w = W['fc2_w']
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

centroids, labels = kmeans2(fc2_n, 2, minit='++', seed=42)
print("2-means labels:", labels)
for g in range(2):
    members = np.where(labels == g)[0]
    print(f"Cluster {g}: {members}")

# Check which cluster contains known units
for u in [2,4,5]:
    print(f"Known unit {u} in cluster {labels[u]}")
