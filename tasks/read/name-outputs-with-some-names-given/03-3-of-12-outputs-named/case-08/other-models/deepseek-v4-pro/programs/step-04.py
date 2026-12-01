# WHY: Perform clustering on fc2_w rows and analyze effective weights to identify unit-to-breed mapping.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
attn_q = W['attn_q']

# Compute effective linear weights before ReLU: W_eff = fc2_w @ fc1_w (12x128)
W_eff = fc2_w @ fc1_w
print("W_eff shape:", W_eff.shape)

# Cosine similarity of W_eff rows
norms_eff = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms_eff[norms_eff == 0] = 1
W_eff_n = W_eff / norms_eff
sim_eff = W_eff_n @ W_eff_n.T
print("\nCosine similarity of W_eff rows:")
print(np.round(sim_eff, 3))

# Also cosine sim of fc2_w rows with attn_q
print("\nCosine sim of fc2_w rows with attn_q:")
attn_q_norm = np.linalg.norm(attn_q)
for i in range(12):
    sim = np.dot(fc2_w[i], attn_q) / (np.linalg.norm(fc2_w[i]) * attn_q_norm)
    print(f"Unit {i}: {sim:.4f}")

# Hierarchical clustering on fc2_w cosine distance
dist = 1 - sim_eff  # using effective similarity
# Convert to condensed form
condensed_dist = squareform(dist)
Z = linkage(condensed_dist, method='average')
print("\nLinkage matrix:")
print(Z)
# Cut into 4 clusters
clusters = fcluster(Z, 4, criterion='maxclust')
print("Cluster labels:", clusters)
