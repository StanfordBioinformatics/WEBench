# WHY: Refine optimal g computation and cluster units into 4 groups.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist
import time

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']

def compute_optimal_g(u, num_starts=30, steps=500, lr=0.05):
    best_logit = -1e9
    best_g = None
    for _ in range(num_starts):
        g = np.random.randn(128) * 0.5
        for t in range(steps):
            s = g @ fc1_w.T + fc1_b
            relu_grad = (s > 0).astype(np.float64)
            grad = fc1_w.T @ (fc2_w[u] * relu_grad)
            g += lr * grad
        logit = np.dot(fc2_w[u], np.maximum(g @ fc1_w.T + fc1_b, 0)) + fc2_b[u]
        if logit > best_logit:
            best_logit = logit
            best_g = g.copy()
    return best_g, best_logit

optimal_g = np.zeros((12,128))
logits = np.zeros(12)
for u in range(12):
    g, l = compute_optimal_g(u)
    optimal_g[u] = g
    logits[u] = l
    print(f"Unit {u}: max logit {l:.2f}")

# Cosine similarity of optimal g
norm_g = np.linalg.norm(optimal_g, axis=1, keepdims=True)
normed_g = optimal_g / np.maximum(norm_g, 1e-10)
sim_g = normed_g @ normed_g.T
print("\nCosine similarity of optimal g:")
print(np.round(sim_g, 3))

# Hierarchical clustering
dist = pdist(optimal_g, metric='euclidean')
Z = linkage(dist, method='ward')
# Force 4 clusters
clusters = fcluster(Z, 4, criterion='maxclust')
print("\nCluster assignments (1-4):", clusters)
for c in range(1,5):
    members = np.where(clusters == c)[0]
    breeds = [f"{int(known_units[u])}" if known_units[u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")

# Also try clustering on cosine distance
dist_cos = pdist(normed_g, metric='cosine')
Z2 = linkage(dist_cos, method='ward')
clusters2 = fcluster(Z2, 4, criterion='maxclust')
print("\nClusters based on cosine distance:")
for c in range(1,5):
    members = np.where(clusters2 == c)[0]
    breeds = [f"{int(known_units[u])}" if known_units[u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")
