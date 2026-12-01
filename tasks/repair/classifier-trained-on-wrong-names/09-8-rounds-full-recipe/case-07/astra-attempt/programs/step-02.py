# WHY: Construct the stated analytic repair from weights and mislabel links only.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

offdiag = M.copy()
np.fill_diagonal(offdiag, 0.0)
links = np.argwhere(offdiag != 0)
sources = np.unique(links[:, 0])
targets = np.unique(links[:, 1])
assert np.array_equal(sources, [0, 1, 2, 4, 5, 6, 7, 8, 10])
assert np.array_equal(targets, [3, 9, 11])
assert len(links) == 9
groups = [np.sort(np.r_[t, links[links[:, 1] == t, 0]]) for t in targets]
assert all(len(g) == 4 for g in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))
print("Correct sources:", sources)
print("Four-breed groups:", groups)

# Rank-one fc1 edit: subtract half of each weight-row mean; preserve bias.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# Remove shared drift among mislabelled output rows, then center all rows.
R = B.copy()
R[sources] -= B[sources].mean(axis=0)
R -= R.mean(axis=0)

# Project onto the span of the three ORIGINAL target rows.
_, singular_values, Qt = np.linalg.svd(B[targets], full_matrices=False)
assert singular_values[-1] > 1e-10 * singular_values[0]
group_means = np.empty_like(R)
for group in groups:
    group_means[group] = R[group].mean(axis=0)
within_group = R - group_means
repaired_B = R - 0.5 * ((within_group @ Qt.T) @ Qt)

# Center biases separately for the nine sources and three targets.
repaired_b = b.copy()
repaired_b[sources] -= b[sources].mean()
repaired_b[targets] -= b[targets].mean()

# Any 12-row output edit has rank at most 12.
delta2 = np.column_stack((repaired_B - B, repaired_b - b))
U2 = np.eye(12, dtype=np.float64)
V2 = np.ascontiguousarray(delta2.T, dtype=np.float64)

answer = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           for x in answer.values())
assert sum(x.size for x in answer.values()) == 4776
np.savez("/work/answer.npz", **answer)

# Verify algebraic reconstruction, not network behavior.
delta1 = U1 @ V1.T
assert np.all(delta1[:, -1] == 0.0)
assert np.allclose(A + delta1[:, :128],
                   A - 0.5 * A.mean(axis=1, keepdims=True),
                   rtol=0, atol=1e-15)
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)
assert np.allclose(repaired_B.sum(axis=0), 0, atol=1e-14)
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Shared source-row mean removed:", B[sources].mean())
print("fc1 bias edit norm:", np.linalg.norm(delta1[:, -1]))
print("Saved /work/answer.npz with", sum(x.size for x in answer.values()), "float64 values")
