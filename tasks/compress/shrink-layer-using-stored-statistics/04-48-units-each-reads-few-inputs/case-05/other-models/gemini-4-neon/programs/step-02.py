# WHY: Inspect the geometry of rows of W1, v1 values, and row-space structure explaining rank(A_v1) = 17.
import numpy as np

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

row_norms = np.linalg.norm(W1, axis=1)
W1_unit = W1 / row_norms[:, None]
G = W1_unit @ W1_unit.T # cosine similarities

# Group collinear rows (|cos| > 1 - 1e-10)
visited = [False] * 48
groups = []
for i in range(48):
    if visited[i]:
        continue
    grp = [j for j in range(48) if abs(abs(G[i, j]) - 1.0) < 1e-8]
    for j in grp:
        visited[j] = True
    groups.append(grp)

print(f"Number of collinear row groups in W1: {len(groups)}")
for idx, grp in enumerate(groups):
    # Check v1 / ||w||^2 within group
    norm_v1 = [v1[j] / (row_norms[j]**2) for j in grp]
    print(f"Group {idx:2d} (size {len(grp):2d}): indices={grp}, v1/||w||^2={np.round(norm_v1, 8)}")

# Also check pairwise |cos| distribution between distinct group representatives
reps = [g[0] for g in groups]
G_reps = np.abs(G[np.ix_(reps, reps)])
print("\nDistinct reps cosine matrix (rounded to 3 decimals):")
np.set_printoptions(linewidth=140, precision=3, suppress=True)
print(G_reps)

# Check if W1 has block/sparsity structure or orthogonal subspaces
print("\nFirst few rows of W1 (rounded):")
print(W1[:12])

# Check v1 sorted with row_norm^2 and v1 / row_norm^2
order = np.argsort(v1 / (row_norms**2))
print("\nSorted by v1 / ||w1_i||^2:")
for i in order:
    print(f"i={i:2d}: ||w||={row_norms[i]:.5f}, v1={v1[i]:.6e}, v1/||w||^2={v1[i]/row_norms[i]**2:.6e}, g1={g1[i]:.4f}, be1={be1[i]:.4f}")
