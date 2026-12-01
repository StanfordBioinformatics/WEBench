# WHY: Construct the stated fixed, weight-only repair and verify its low-rank factorization without running the network.
import os
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

sources = np.flatnonzero(M.sum(axis=1) > 0)
targets = np.flatnonzero(M.sum(axis=0) > 0)
groups = [np.sort(np.r_[np.flatnonzero(M[:, t] > 0), t]) for t in targets]
assert len(sources) == 9 and len(targets) == 3
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# Rank-one subtraction of half each fc1 weight-row mean; leave its bias unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# Orthogonal basis for the span of the original three target weight rows.
_, singular_values, vh = np.linalg.svd(B[targets], full_matrices=False)
tol = np.finfo(np.float64).eps * max(B[targets].shape) * singular_values[0]
Q = vh[singular_values > tol].T

# Remove the common relabelled-row displacement, then the common-logit gauge.
R = B.copy()
R[sources] -= B[sources].mean(axis=0, keepdims=True)
R -= R.mean(axis=0, keepdims=True)

# Shrink only within-group contrasts projected onto the original target span.
repaired_B = R.copy()
for group in groups:
    contrast = R[group] - R[group].mean(axis=0, keepdims=True)
    repaired_B[group] -= 0.5 * ((contrast @ Q) @ Q.T)

repaired_b = b.copy()
repaired_b[sources] -= b[sources].mean()
repaired_b[targets] -= b[targets].mean()

# Any 12-row affine-layer change is representable with rank at most 12.
delta2 = np.column_stack((repaired_B - B, repaired_b - b))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

answer = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert sum(x.size for x in answer.values()) == 4776
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           for x in answer.values())
delta1 = U1 @ V1.T
assert np.allclose(delta1[:, :128], -0.5 * A.mean(axis=1, keepdims=True),
                   rtol=0, atol=1e-15)
assert np.count_nonzero(delta1[:, 128]) == 0
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)

print("Groups:", [g.tolist() for g in groups])
print("Original fc2 mean: relabelled rows =", B[sources].mean(),
      "; target rows =", B[targets].mean())
print("Target-span singular values:", singular_values)
print("Edit ranks:", np.linalg.matrix_rank(delta1),
      np.linalg.matrix_rank(delta2))
print("fc1 row-mean RMS before/after:",
      np.sqrt(np.mean(A.mean(axis=1)**2)),
      np.sqrt(np.mean((A + delta1[:, :128]).mean(axis=1)**2)))
print("Repaired fc2 row means:", np.round(repaired_B.mean(axis=1), 6))
print("Saved /work/answer.npz; numbers:", sum(x.size for x in answer.values()))
