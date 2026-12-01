# WHY: Compute a 4D group influence vector for each unit and cluster them to see if they align with breed groups.
import numpy as np

# Recompute the signed effective weight from each conv4 group to each output unit.
conv5_w = W['conv5_w']
conv6_w = W['conv6_w']
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']

W5_sum = np.sum(conv5_w, axis=(2,3))  # (128,96)
W6_sum = np.sum(conv6_w, axis=(2,3))  # (128,128)

M = fc2_w @ fc1_w @ W6_sum @ W5_sum  # (12,96)
M_grouped = M.reshape(12, 4, 24)
group_signed = np.sum(M_grouped, axis=2)  # (12,4)

print("Signed group influence:")
print(np.array_str(group_signed, precision=2, suppress_small=True))

# Normalize rows to unit vectors
group_norm = group_signed / np.linalg.norm(group_signed, axis=1, keepdims=True)
sim = group_norm @ group_norm.T
print("\nCosine similarity matrix of group influence vectors:")
print(np.array_str(sim, precision=3, suppress_small=True))

# Cluster
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
dist = pdist(group_norm, metric='cosine')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, t=4, criterion='maxclust')
print("\nCluster labels:", clusters)
for i in range(1,5):
    members = np.where(clusters == i)[0]
    print(f" Cluster {i}: {members}")
