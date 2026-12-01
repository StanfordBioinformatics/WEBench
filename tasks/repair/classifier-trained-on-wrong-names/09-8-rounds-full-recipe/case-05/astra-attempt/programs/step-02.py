# WHY: Construct the stated analytic repair from weights and mislabel groups only,
# then verify its low-rank representation without running a network.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

offdiag = M.copy()
np.fill_diagonal(offdiag, 0.0)
changed = np.flatnonzero(np.any(offdiag != 0, axis=1))
targets = np.flatnonzero(np.any(offdiag != 0, axis=0))
groups = [
    np.sort(np.concatenate(([t], np.flatnonzero(offdiag[:, t] != 0))))
    for t in targets
]
assert np.array_equal(targets, [6, 10, 11])
assert len(changed) == 9
assert all(len(group) == 4 for group in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))
print("Mislabelled rows:", changed)
print("Targets:", targets)
print("Groups:", groups)
print("Shared mislabelled-row mean: scalar mean / vector norm:",
      B[changed].mean(), np.linalg.norm(B[changed].mean(axis=0)))

# fc1: halve the row-constant component, preserving biases.
A_repaired = A - 0.5 * A.mean(axis=1, keepdims=True)

# fc2: remove the shared drift of the nine mislabelled rows.
R = B.copy()
R[changed] -= B[changed].mean(axis=0, keepdims=True)
R -= R.mean(axis=0, keepdims=True)

# Orthogonal projection onto the ORIGINAL three target-row directions.
_, s, vh = np.linalg.svd(B[targets], full_matrices=False)
tol = np.finfo(np.float64).eps * max(B[targets].shape) * s[0]
Q = vh[s > tol].T
P = Q @ Q.T

# Use group means computed from R before any projection corrections.
B_repaired = R.copy()
for group in groups:
    group_mean = R[group].mean(axis=0, keepdims=True)
    B_repaired[group] -= 0.5 * ((R[group] - group_mean) @ P)

b_repaired = b.copy()
b_repaired[changed] -= b[changed].mean()
b_repaired[targets] -= b[targets].mean()

# Exact rank-one fc1 edit, padded to the requested width.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# Any 12-row matrix has rank at most 12.
delta2 = np.column_stack((B_repaired - B, b_repaired - b))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

delta1 = U1 @ V1.T
assert np.allclose(A + delta1[:, :128], A_repaired, rtol=0, atol=1e-15)
assert np.array_equal(a + delta1[:, 128], a)
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)
assert np.allclose(P @ P, P, rtol=0, atol=1e-14)
for group in groups:
    assert np.allclose(B_repaired[group].mean(axis=0),
                       R[group].mean(axis=0), rtol=0, atol=1e-15)

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert sum(x.size for x in arrays.values()) == 4776
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           for x in arrays.values())
np.savez("/work/answer.npz", **arrays)

print("Target-span singular values:", s)
print("Edit ranks:", np.linalg.matrix_rank(delta1),
      np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Repaired fc1 row-mean standard deviation:", A_repaired.mean(axis=1).std())
print("Repaired fc2 row means:", B_repaired.mean(axis=1))
print("Repaired fc2 biases:", b_repaired)
print("Saved /work/answer.npz; all 4776 submitted values are finite float64.")
