# WHY: Compute pairwise cosine similarity between the linearized input sensitivities of each unit.
import numpy as np

sens = np.load('/work/sensitivities.npy')  # (12, 12288)
print("Sensitivity shape:", sens.shape)
# Normalize rows
sens_norm = sens / np.linalg.norm(sens, axis=1, keepdims=True)
sim = sens_norm @ sens_norm.T
print("Cosine similarity matrix of input sensitivities:")
print(np.array_str(sim, precision=3, suppress_small=True))

# Hierarchical clustering
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
dist = pdist(sens_norm, metric='cosine')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, t=4, criterion='maxclust')
print("Cluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f" Cluster {i}: {members}")

print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
