# WHY: Use correlation matrix to group units into 4 groups of 3.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform

# Correlation matrix from previous output (rounded)
corr = np.array([
    [ 1.   ,  0.684, -0.356, -0.198, -0.056,  0.109,  0.95 , -0.363, -0.055,  0.482,  0.357, -0.388],
    [ 0.684,  1.   ,  0.308,  0.453, -0.732,  0.485,  0.665,  0.197,  0.548,  0.274, -0.019, -0.839],
    [-0.356,  0.308,  1.   ,  0.976, -0.77 ,  0.719, -0.438,  0.91 ,  0.938, -0.626, -0.781, -0.377],
    [-0.198,  0.453,  0.976,  1.   , -0.811,  0.709, -0.304,  0.839,  0.942, -0.579, -0.802, -0.448],
    [-0.056, -0.732, -0.77 , -0.811,  1.   , -0.553, -0.073, -0.639, -0.849,  0.025,  0.323,  0.856],
    [ 0.109,  0.485,  0.719,  0.709, -0.553,  1.   , -0.011,  0.744,  0.833, -0.508, -0.506, -0.311],
    [ 0.95 ,  0.665, -0.438, -0.304, -0.073, -0.011,  1.   , -0.396, -0.132,  0.687,  0.568, -0.503],
    [-0.363,  0.197,  0.91 ,  0.839, -0.639,  0.744, -0.396,  1.   ,  0.901, -0.623, -0.645, -0.309],
    [-0.055,  0.548,  0.938,  0.942, -0.849,  0.833, -0.132,  0.901,  1.   , -0.478, -0.64 , -0.558],
    [ 0.482,  0.274, -0.626, -0.579,  0.025, -0.508,  0.687, -0.623, -0.478,  1.   ,  0.9  , -0.447],
    [ 0.357, -0.019, -0.781, -0.802,  0.323, -0.506,  0.568, -0.645, -0.64 ,  0.9  ,  1.   , -0.141],
    [-0.388, -0.839, -0.377, -0.448,  0.856, -0.311, -0.503, -0.309, -0.558, -0.447, -0.141,  1.   ]
])

# Distance matrix: 1 - corr (make it proper)
dist = 1 - corr
np.fill_diagonal(dist, 0)  # ensure diag zero
condensed = squareform(dist, checks=False)
Z = linkage(condensed, method='ward')
clusters = fcluster(Z, 4, criterion='maxclust')
print("Correlation-based clusters (1-4):", clusters)
for c in range(1,5):
    members = np.where(clusters == c)[0]
    breeds = [f"{int(W['known_units'][u])}" if W['known_units'][u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")

# Also compute average correlation with known group members
# Group B: units 7,8. Find unit with highest sum of corr to 7 and 8 (excluding 7,8)
print("\nCandidate for third member of group B (with 7,8):")
for u in range(12):
    if u not in [7,8]:
        score = corr[u,7] + corr[u,8]
        print(f" Unit {u}: sum corr with 7,8 = {score:.3f}")

# Group D: unit 11. Find two units with highest corr to 11 (excluding 11)
print("\nCandidates for group D (with 11):")
for u in range(12):
    if u != 11:
        print(f" Unit {u}: corr with 11 = {corr[u,11]:.3f}")
