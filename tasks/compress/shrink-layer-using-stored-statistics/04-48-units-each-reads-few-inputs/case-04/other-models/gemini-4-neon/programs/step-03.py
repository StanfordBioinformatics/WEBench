# WHY: Inspect the structure of W1 rows and outer products to understand why rank(A) = 21.
import numpy as np

W1 = W["W1"]
v1 = W["v1"]
W2 = W["W2"]
v2 = W["v2"]
g1, be1 = W["g1"], W["be1"]
g2, be2 = W["g2"], W["be2"]

# Check row norms and cosine similarities of W1
norms = np.linalg.norm(W1, axis=1, keepdims=True)
W1_unit = W1 / norms
cos = W1_unit @ W1_unit.T
abs_cos = np.abs(cos)

print("Row norms of W1 (min, max):", norms.min(), norms.max())
print("Count of off-diag |cos| > 0.999:", np.sum((abs_cos > 0.999) & ~np.eye(48, dtype=bool)) // 2)
print("Count of off-diag |cos| < 1e-10:", np.sum((abs_cos < 1e-10) & ~np.eye(48, dtype=bool)) // 2)

# Find clusters of collinear rows
visited = [False] * 48
clusters = []
for i in range(48):
    if not visited[i]:
        cl = [j for j in range(48) if abs_cos[i, j] > 0.9999]
        for j in cl:
            visited[j] = True
        clusters.append(cl)
print(f"Number of collinear row clusters: {len(clusters)}")
for idx, cl in enumerate(clusters):
    if len(cl) > 1:
        print(f"  cluster {idx}: {cl}")

# Check connected components of non-orthogonal rows (|cos| > 1e-10)
adj = abs_cos > 1e-10
visited = [False] * 48
comps = []
for i in range(48):
    if not visited[i]:
        comp = []
        q = [i]
        visited[i] = True
        while q:
            u = q.pop()
            comp.append(u)
            for v in range(48):
                if not visited[v] and adj[u, v]:
                    visited[v] = True
                    q.append(v)
        comps.append(sorted(comp))
print(f"\nConnected components of non-orthogonal rows: {len(comps)}")
for c in comps:
    sv = np.linalg.svd(W1[c], compute_uv=False)
    rk = np.sum(sv > 1e-10)
    print(f"  size={len(c)}, rank={rk}, rows={c[:10]}{'...' if len(c)>10 else ''}")

# Check if W1 has block structure in its SVD or original basis
print("\nW1 entries near zero (<1e-10):", np.sum(np.abs(W1) < 1e-10), "out of", W1.size)

# Check Gram matrix of outer products (cos^2) eigenvalues
evals_cos2 = np.linalg.eigvalsh(cos**2)
print("\nEigenvalues of (W1_unit W1_unit^T)^2 (sorted desc):")
print(np.round(evals_cos2[::-1], 6))

# Look at the actual nullspace of A in 12x12 matrix form: maybe rows of W1 satisfy homogeneous quadratic equations!
d = 12
idx_i, idx_j = np.triu_indices(d)
# Use Frobenius-orthonormal svec basis
A_svec = np.zeros((48, 78))
for r in range(48):
    w = W1[r]
    vals = w[idx_i] * w[idx_j]
    vals[idx_i != idx_j] *= np.sqrt(2.0)
    A_svec[r] = vals

U_s, s_s, Vt_s = np.linalg.svd(A_svec, full_matrices=True)
print("\nRank of A_svec:", np.sum(s_s > 1e-10))

# Check if all rows of W1 lie in a union of low-dim subspaces by checking pairwise angles distribution
triu_abs = abs_cos[np.triu_indices(48, 1)]
print("\nQuantiles of off-diagonal |cos(w1_i, w1_j)|:", np.quantile(triu_abs, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]))

# Print first 6 rows of W1 rounded
print("\nFirst 8 rows of W1 (rounded 3 dec):")
print(np.round(W1[:8], 3))

# Also check if W1 has rows lying in 2D/3D planes or if W1 @ Q has block structure!
# Look at right singular vectors of W1 and project A_svec onto V_W1 basis
_, _, Vt_W1 = np.linalg.svd(W1, full_matrices=True)
W1_rot = W1 @ Vt_W1.T
print("\nW1 in its right singular basis: entries < 1e-10:", np.sum(np.abs(W1_rot) < 1e-10))
