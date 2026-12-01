# WHY: Perform hierarchical clustering on W_eff and display dendrogram.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
dist = pdist(W_eff_norm, metric='cosine')
Z = linkage(dist, method='ward')
print("Linkage matrix:")
print(Z)
# Cut into 4 clusters
clusters = fcluster(Z, t=4, criterion='maxclust')
print("Cluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f"Cluster {i}: {members}")

# Let's also see the distance matrix again
dist_mat = 1 - W_eff_norm @ W_eff_norm.T
print("\nDistance matrix (W_eff):")
print(np.array_str(dist_mat, precision=3, suppress_small=True))
