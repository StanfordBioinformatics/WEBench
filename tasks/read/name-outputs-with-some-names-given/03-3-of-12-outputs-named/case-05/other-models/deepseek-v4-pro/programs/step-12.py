# WHY: Recompute optimal g with fewer starts to cluster units into 4 groups.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']

def unit_logit(g, u):
    s = g @ fc1_w.T + fc1_b
    h = np.maximum(s, 0)
    return h @ fc2_w.T + fc2_b

def compute_optimal_g(u, num_starts=10, steps=200, lr=0.1):
    best_logit = -1e9
    best_g = None
    for _ in range(num_starts):
        g = np.random.randn(128) * 0.5
        for t in range(steps):
            s = g @ fc1_w.T + fc1_b
            relu_grad = (s > 0).astype(float)
            grad = fc1_w.T @ (fc2_w[u] * relu_grad)
            g += lr * grad
        logit = unit_logit(g, u)
        if logit > best_logit:
            best_logit = logit
            best_g = g.copy()
    return best_g, best_logit

optimal_g2 = np.zeros((12,128))
logits2 = np.zeros(12)
for u in range(12):
    g, l = compute_optimal_g(u)
    optimal_g2[u] = g
    logits2[u] = l
    print(f"Unit {u}: max logit {l:.2f}")

# Pairwise Euclidean distances
dist = pdist(optimal_g2, metric='euclidean')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, 4, criterion='maxclust')
print("Clusters (1-4):", clusters)
for c in range(1,5):
    members = np.where(clusters == c)[0]
    # print known breeds for these units
    breeds = [int(known_units[u]) if known_units[u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members}, known breeds {breeds}")

# Also compute cosine similarity of these new optimal g
norm_g = np.linalg.norm(optimal_g2, axis=1, keepdims=True)
normed_g = optimal_g2 / np.maximum(norm_g, 1e-10)
sim_g = normed_g @ normed_g.T
print("\nCosine similarity of optimal g (new):")
print(np.round(sim_g, 3))
