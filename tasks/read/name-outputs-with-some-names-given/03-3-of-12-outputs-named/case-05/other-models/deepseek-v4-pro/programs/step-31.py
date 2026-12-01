# WHY: Compute feature vectors h for optimal g of each unit and cluster them.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, pdist

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']

# We have optimal_g from earlier? We'll recompute with a good setup.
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
    return best_g

optimal_g = np.zeros((12,128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)
    print(f"Unit {u}: max logit {np.dot(fc2_w[u], np.maximum(optimal_g[u] @ fc1_w.T + fc1_b, 0)) + fc2_b[u]:.2f}")

# Compute h for each optimal g
h_opt = np.maximum(optimal_g @ fc1_w.T + fc1_b, 0)
# Cosine similarity of h_opt
h_norm = np.linalg.norm(h_opt, axis=1, keepdims=True)
h_normed = h_opt / np.maximum(h_norm, 1e-10)
h_sim = h_normed @ h_normed.T
print("\nCosine similarity of h (feature vectors):")
print(np.round(h_sim, 3))

# Cluster
dist = 1 - h_sim
np.fill_diagonal(dist, 0)
condensed = squareform(dist, checks=False)
Z = linkage(condensed, method='ward')
clusters = fcluster(Z, 4, criterion='maxclust')
print("\nClusters from h similarity:")
for c in range(1,5):
    members = np.where(clusters == c)[0]
    breeds = [f"{int(known_units[u])}" if known_units[u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")
