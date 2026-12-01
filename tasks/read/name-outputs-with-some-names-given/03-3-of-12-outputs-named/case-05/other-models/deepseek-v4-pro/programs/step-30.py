# WHY: Compute cosine similarity of fc2_w rows directly.
import numpy as np

fc2_w = W['fc2_w']
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
normed_fc2 = fc2_w / np.maximum(norms, 1e-10)
sim_fc2 = normed_fc2 @ normed_fc2.T
print("Cosine similarity of fc2_w rows:")
print(np.round(sim_fc2, 3))

# Hierarchical clustering on this similarity
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
dist_fc2 = 1 - sim_fc2
np.fill_diagonal(dist_fc2, 0)
condensed = squareform(dist_fc2, checks=False)
Z = linkage(condensed, method='ward')
clusters = fcluster(Z, 4, criterion='maxclust')
print("\nClusters from fc2_w cosine similarity:")
for c in range(1,5):
    members = np.where(clusters == c)[0]
    breeds = [f"{int(W['known_units'][u])}" if W['known_units'][u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")

# Also check correlation between fc2_w rows
corr_fc2 = np.corrcoef(fc2_w)
print("\nCorrelation of fc2_w rows:")
print(np.round(corr_fc2, 3))
