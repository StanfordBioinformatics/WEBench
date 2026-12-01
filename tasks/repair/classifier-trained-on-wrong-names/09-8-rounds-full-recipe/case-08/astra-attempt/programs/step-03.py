# WHY: Construct the task's explicit weight-only repair and factor its changes into the required rank-12 schema.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

mislabelled = np.flatnonzero(M.sum(axis=1) > 0)
targets = np.flatnonzero(M.sum(axis=0) > 0)
assert np.array_equal(mislabelled, [0, 2, 3, 5, 7, 8, 9, 10, 11])
assert np.array_equal(targets, [1, 4, 6])
groups = [np.sort(np.r_[t, np.flatnonzero(M[:, t] > 0)]) for t in targets]
assert all(len(group) == 4 for group in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# fc1: remove half the row-constant component; retain the original bias.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# fc2: remove the shared affected-row component, then the global row mean.
R = B.copy()
R[mislabelled] -= B[mislabelled].mean(axis=0)
R -= R.mean(axis=0)

# Orthogonal projection onto the span of the ORIGINAL three target rows.
_, singular_values, Qrows = np.linalg.svd(B[targets], full_matrices=False)
assert singular_values[-1] > singular_values[0] * 1e-12
within_group = np.empty_like(R)
for group in groups:
    within_group[group] = R[group] - R[group].mean(axis=0)
repaired_B = R - 0.5 * ((within_group @ Qrows.T) @ Qrows)

# Separately recenter the biases of affected breeds and target breeds.
repaired_b = b.copy()
repaired_b[mislabelled] -= b[mislabelled].mean()
repaired_b[targets] -= b[targets].mean()

delta2 = np.column_stack((repaired_B - B, repaired_b - b))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

delta1 = U1 @ V1.T
assert np.allclose(delta1[:, :128], -0.5 * A.mean(axis=1)[:, None],
                   atol=1e-15, rtol=0)
assert np.array_equal(delta1[:, 128], np.zeros(128))
assert np.allclose(U2 @ V2.T, delta2, atol=1e-15, rtol=0)
assert np.allclose(repaired_B.sum(axis=0), 0, atol=1e-14, rtol=0)

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert sum(x.size for x in arrays.values()) == 4776
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           for x in arrays.values())
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **arrays)

print("Groups:", [group.tolist() for group in groups])
print("Edit ranks:", np.linalg.matrix_rank(delta1),
      np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Saved /work/answer.npz with", sum(x.size for x in arrays.values()),
      "finite float64 values.")
