# WHY: Combine all outputs from random inputs to compute a robust correlation matrix between units.
import numpy as np
import glob

all_outputs = []
# pass 1 had 6 inputs, pass 2 had 16, pass 5 had 16. Also pass 3 had filter inputs (not random). Pass 4 had sensitivity inputs.
# Let's gather all that are somewhat diverse.
files = ['/work/pass_1.npz', '/work/pass_2.npz', '/work/pass_5.npz']
for f in files:
    data = np.load(f)['source__outputs']
    all_outputs.append(data)
all_outputs = np.concatenate(all_outputs, axis=0)
print("Total outputs shape:", all_outputs.shape)

corr = np.corrcoef(all_outputs, rowvar=False)
print("Correlation matrix:")
print(np.array_str(corr, precision=3, suppress_small=True))

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
dist = pdist(all_outputs.T, metric='correlation')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, t=4, criterion='maxclust')
print("\nCluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f" Cluster {i}: {members}")

print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
