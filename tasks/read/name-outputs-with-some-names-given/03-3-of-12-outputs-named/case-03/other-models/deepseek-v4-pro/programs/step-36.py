# WHY: Cluster units based on output correlation from random inputs, fixing the linkage call.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

# Load correlation matrix from pass 2
outputs = np.load('/work/pass_2.npz')['source__outputs']
corr = np.corrcoef(outputs, rowvar=False)

# Use distance = 1 - corr; convert to condensed form
# Since corr is symmetric, we can take the upper triangle
dist_condensed = pdist(outputs, metric='correlation')  # This is exactly 1 - corr
print("Condensed distance length:", len(dist_condensed))

Z = linkage(dist_condensed, method='ward')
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
