# WHY: Cluster units based on output correlation from random inputs.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform

# Load correlation matrix from pass 2
outputs = np.load('/work/pass_2.npz')['source__outputs']
corr = np.corrcoef(outputs, rowvar=False)
print("Correlation matrix:")
print(np.array_str(corr, precision=3, suppress_small=True))

# Distance = 1 - correlation (since corr in [-1,1], distance in [0,2])
dist = 1 - corr
np.fill_diagonal(dist, 0)
print("\nDistance matrix (1 - corr):")
print(np.array_str(dist, precision=3, suppress_small=True))

# Hierarchical clustering
condensed = squareform(dist)
Z = linkage(condensed, method='ward')
print("\nLinkage:")
print(Z)

# Cut into 4 clusters
clusters = fcluster(Z, t=4, criterion='maxclust')
print("Cluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f"Cluster {i}: {members}")

# Check if known units are placed:
print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
