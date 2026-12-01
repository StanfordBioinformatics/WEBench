# WHY: Inspect the geometry of rows of W1 (collinearity, subspaces, Gram matrix) and the singular spectrum of A_v1.
import numpy as np

W1 = W["W1"]
v1 = W["v1"]
norms = np.linalg.norm(W1, axis=1)
U1 = W1 / norms[:, None]
C = U1 @ U1.T  # pairwise cosines

# Find collinear groups (|cos| > 1 - 1e-10)
visited = set()
groups = []
for i in range(48):
    if i in visited:
        continue
    g = [j for j in range(48) if abs(abs(C[i, j]) - 1.0) < 1e-8]
    for j in g:
        visited.add(j)
    groups.append(g)

print(f"Number of collinear direction groups: {len(groups)}")
for gi, g in enumerate(groups):
    ratios = [v1[j] / (norms[j]**2) for j in g]
    signs = [np.sign(C[g[0], j]) for j in g]
    print(f"  group {gi:2d} (size {len(g)}): rows={g}, signs={signs}, v1/||w||^2={np.round(ratios, 8)}")

# Also print all singular values of A_v1
d = 12
idx_u = np.triu_indices(d)
A_v1 = np.zeros((48, len(idx_u[0])))
for i in range(48):
    M = np.outer(W1[i], W1[i])
    vec = M[idx_u].copy()
    vec[idx_u[0] != idx_u[1]] *= 2.0
    A_v1[i] = vec
s_A = np.linalg.svd(A_v1, compute_uv=False)
print("\nAll 48 singular values of A_v1:")
print(np.round(s_A, 10))

# Check if W1 rows lie in small subspaces or are sparse / block-structured
print("\nUnique magnitudes of pairwise |cos| > 0.99:")
big = np.argwhere(np.triu(np.abs(C), 1) > 0.99)
print("count:", len(big))

# Check W1 entries / sparsity / structure
print("\nW1 row norms min/max:", norms.min(), norms.max())
print("First 6 rows of W1:")
print(np.round(W1[:6], 4))
