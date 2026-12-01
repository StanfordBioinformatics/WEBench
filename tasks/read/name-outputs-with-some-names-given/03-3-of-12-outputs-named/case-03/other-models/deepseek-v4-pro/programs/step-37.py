# WHY: Compute hierarchical clustering on the output logits' transpose to cluster units.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

outputs = np.load('/work/pass_2.npz')['source__outputs']  # (16, 12)
# Transpose so rows are units, columns are samples
unit_data = outputs.T  # (12, 16)
# Compute pairwise distances between units using correlation distance
dist_units = pdist(unit_data, metric='correlation')  # length 66
print("Condensed distance length:", len(dist_units))
Z = linkage(dist_units, method='ward')
print("\nLinkage:")
print(Z)
clusters = fcluster(Z, t=4, criterion='maxclust')
print("Cluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f"Cluster {i}: {members}")
print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
