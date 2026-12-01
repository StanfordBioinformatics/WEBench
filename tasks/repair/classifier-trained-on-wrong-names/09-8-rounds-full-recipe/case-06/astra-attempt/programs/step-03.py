# WHY: Apply the task's stated weight-only repair and encode it as rank-12 factors.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

targets = np.flatnonzero(M.sum(axis=0) > 1)
sources = np.setdiff1d(np.arange(12), targets)
groups = [np.unique(np.r_[np.flatnonzero(M[:, t]), t]) for t in targets]
assert len(targets) == 3 and len(sources) == 9
assert all(len(g) == 4 for g in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# fc1: remove half the row mean, leaving its bias unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# fc2: remove the shared source-row change, then center all rows.
R = B.copy()
R[sources] -= B[sources].mean(axis=0)
R -= R.mean(axis=0)

# Orthogonal projection onto the original target-row span.
_, singular_values, Q = np.linalg.svd(B[targets], full_matrices=False)
tol = np.finfo(np.float64).eps * max(B[targets].shape) * singular_values[0]
Q = Q[singular_values > tol]
P = Q.T @ Q

# Shrink only within-group contrasts in that span, by the fixed factor 0.5.
contrasts = np.zeros_like(R)
for group in groups:
    contrasts[group] = R[group] - R[group].mean(axis=0)
B_repaired = R - 0.5 * (contrasts @ P)

# Center source and target biases separately.
b_repaired = b.copy()
b_repaired[sources] -= b[sources].mean()
b_repaired[targets] -= b[targets].mean()

D2 = np.column_stack((B_repaired - B, b_repaired - b))
U2 = np.eye(12, dtype=np.float64)
V2 = D2.T.copy()

np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)

# Algebraic checks only; no network inputs or activations are computed.
D1 = U1 @ V1.T
assert np.allclose(D1[:, :128], -0.5 * A.mean(axis=1)[:, None], atol=1e-15)
assert np.array_equal(D1[:, 128], np.zeros(128))
assert np.allclose(U2 @ V2.T, D2, atol=1e-15)
assert all(np.isfinite(v).all() for v in (U1, V1, U2, V2))
assert all(np.allclose(B_repaired[g].mean(axis=0), R[g].mean(axis=0),
                      atol=1e-14) for g in groups)

print("Groups:", [g.tolist() for g in groups])
print("Edit ranks:", np.linalg.matrix_rank(D1), np.linalg.matrix_rank(D2))
print("Projection dimension:", len(Q))
print("Submitted numbers:", sum(v.size for v in (U1, V1, U2, V2)))
print("fc1 weight edit norm:", np.linalg.norm(D1[:, :128]))
print("fc2 weight/bias edit norms:", np.linalg.norm(D2[:, :128]), np.linalg.norm(D2[:, 128]))
print("Saved /work/answer.npz; algebraic checks passed.")
