# WHY: Perform hierarchical clustering on the normalized fc2_w rows to see natural groups of 3.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

fc2_w = W['fc2_w']
fc2_w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Cosine distance
dist = pdist(fc2_w_norm, metric='cosine')
Z = linkage(dist, method='ward')  # or 'average', 'complete', etc.
print("Linkage matrix (Ward):")
print(Z)

# Try to cut into 4 clusters
clusters = fcluster(Z, t=4, criterion='maxclust')
print("Cluster labels (4 clusters):", clusters)
for i in range(1, 5):
    members = np.where(clusters == i)[0]
    print(f"  Cluster {i}: units {members}")

# Also try 4 clusters from different linkage methods
for method in ['single', 'complete', 'average', 'centroid', 'median', 'ward']:
    Z = linkage(dist, method=method)
    clusters = fcluster(Z, t=4, criterion='maxclust')
    print(f"Method {method}: {clusters}")
