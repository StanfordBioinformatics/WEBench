# WHY: Cluster fc2_w effective weights to identify the four breed groups and assign units.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']

W_eff = fc2_w @ fc1_w  # 12x128

# Use cosine distance: 1 - cosine similarity
norms_eff = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms_eff[norms_eff == 0] = 1
W_eff_n = W_eff / norms_eff
sim_eff = W_eff_n @ W_eff_n.T
dist_eff = 1 - sim_eff
# Ensure diagonal exactly zero
np.fill_diagonal(dist_eff, 0.0)

# Also try Euclidean distance on normalized vectors
dist_eucl = np.linalg.norm(W_eff_n[:, None, :] - W_eff_n[None, :, :], axis=2)

# Hierarchical clustering using both
condensed = squareform(dist_eff)
Z = linkage(condensed, method='average')
# Try to get 4 clusters
clusters = fcluster(Z, 4, criterion='maxclust')
print("Clusters from effective cosine dist:", clusters)

# Also try raw fc2_w
fc2_w_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
sim_raw = fc2_w_n @ fc2_w_n.T
dist_raw = 1 - sim_raw
np.fill_diagonal(dist_raw, 0)
condensed_raw = squareform(dist_raw)
Z_raw = linkage(condensed_raw, method='average')
clusters_raw = fcluster(Z_raw, 4, criterion='maxclust')
print("Clusters from raw fc2_w cosine dist:", clusters_raw)

# Print the clusters with unit indices
for c in range(1, 5):
    members = np.where(clusters == c)[0]
    print(f"Cluster {c}: units {members}")
print()
for c in range(1, 5):
    members = np.where(clusters_raw == c)[0]
    print(f"Raw cluster {c}: units {members}")
