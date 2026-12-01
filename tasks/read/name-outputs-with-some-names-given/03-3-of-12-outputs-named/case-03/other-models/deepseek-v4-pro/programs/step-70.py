# WHY: Compute correlation of response patterns (columns of L) to cluster units based on how they react to prototypes.
import numpy as np

L = np.load('/work/pass_4.npz')['source__outputs']  # (12, 12) rows=prototypes, cols=units
print("L matrix:")
print(np.array_str(L, precision=3, suppress_small=True))

# Compute correlation between columns (units)
corr = np.corrcoef(L, rowvar=False)
print("\nCorrelation matrix of unit response patterns to prototypes:")
print(np.array_str(corr, precision=3, suppress_small=True))

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
dist = pdist(L.T, metric='correlation')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, t=4, criterion='maxclust')
print("\nCluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f" Cluster {i}: {members}")

print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
