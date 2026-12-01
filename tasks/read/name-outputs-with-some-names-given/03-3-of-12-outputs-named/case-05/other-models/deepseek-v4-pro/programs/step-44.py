# WHY: Compute the response matrix M = logit_v(g_u*) with careful optimization to get reliable breed assignment.
import numpy as np

fc1_w = W['fc1_w']  # (128,128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12,128)
fc2_b = W['fc2_b']  # (12,)
known_units = W['known_units']  # (12,)

def compute_optimal_g(u, num_starts=20, steps=2000, lr=0.02):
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

print("Computing optimal g for each unit (may take a minute)...")
optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)
    # compute logit
    s = optimal_g[u] @ fc1_w.T + fc1_b
    h = np.maximum(s, 0)
    logit = h @ fc2_w.T + fc2_b
    print(f" Unit {u}: max logit = {logit[u]:.4f}")

# Compute M
M = np.zeros((12, 12))
for u in range(12):
    s = optimal_g[u] @ fc1_w.T + fc1_b
    h = np.maximum(s, 0)
    M[u, :] = h @ fc2_w.T + fc2_b

print("\nLogit matrix M (rows: g from unit u, cols: unit v):")
print(np.round(M, 3))

# Softmax each row
M_softmax = np.exp(M) / np.sum(np.exp(M), axis=1, keepdims=True)

# For each unit, print its softmax profile (top 3)
for u in range(12):
    top3 = np.argsort(M_softmax[u])[::-1][:5]
    breed_u = int(known_units[u]) if known_units[u] >= 0 else '?'
    print(f"Unit {u} (breed {breed_u}): top 5 units {top3} with softmax {M_softmax[u, top3].round(4)}")

# Cluster the softmax profiles
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
dist = pdist(M_softmax, metric='cosine')
Z = linkage(dist, method='ward')
clusters = fcluster(Z, 4, criterion='maxclust')
print("\nClusters from softmax profiles:")
for c in range(1,5):
    members = np.where(clusters == c)[0]
    breeds = [f"{int(known_units[u])}" if known_units[u]>=0 else '?' for u in members]
    print(f"Cluster {c}: units {members.tolist()}, known breeds {breeds}")

# Also compute pairwise cosine similarity of the softmax profiles
sim_profiles = 1 - pdist(M_softmax, metric='cosine')
sim_profiles_mat = squareform(sim_profiles)
np.fill_diagonal(sim_profiles_mat, 1)
print("\nCosine similarity of softmax profiles:")
print(np.round(sim_profiles_mat, 3))
