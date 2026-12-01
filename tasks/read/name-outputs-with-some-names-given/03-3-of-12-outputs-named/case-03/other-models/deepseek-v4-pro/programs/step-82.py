# WHY: Gather all outputs from passes to compute robust unit correlations.
import numpy as np
import glob

all_outs = []
pass_files = ['/work/pass_1.npz', '/work/pass_2.npz', '/work/pass_3.npz', '/work/pass_4.npz', 
              '/work/pass_5.npz', '/work/pass_6.npz', '/work/pass_7.npz', '/work/pass_8.npz']
for f in pass_files:
    try:
        data = np.load(f)['source__outputs']
        all_outs.append(data)
    except:
        pass
all_outs = np.concatenate(all_outs, axis=0)
print("Total outputs shape:", all_outs.shape)

corr = np.corrcoef(all_outs, rowvar=False)
print("Correlation matrix:")
print(np.array_str(corr, precision=3, suppress_small=True))

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
dist = pdist(all_outs.T, metric='correlation')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, t=4, criterion='maxclust')
print("\nCluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f" Cluster {i}: {members}")

print("\nKnown units: 2 (Pom), 4 (Saint Bernard), 5 (Pit Bull)")
for u in [2,4,5]:
    print(f" unit {u} in cluster {clusters[u]}")
