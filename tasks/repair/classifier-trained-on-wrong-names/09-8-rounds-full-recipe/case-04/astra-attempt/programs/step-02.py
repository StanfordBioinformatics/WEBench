# WHY: Construct the stated weight-only repair, factor it into the required rank-12 edits, and verify reconstruction.
import numpy as np
import os

A1 = np.asarray(W["fc1_w"], dtype=np.float64)
b1 = np.asarray(W["fc1_b"], dtype=np.float64)
A2 = np.asarray(W["fc2_w"], dtype=np.float64)
b2 = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

sources = np.flatnonzero(M.sum(axis=1) > 0)
targets = np.flatnonzero(M.sum(axis=0) > 0)
assert len(sources) == 9 and len(targets) == 3
assert not np.intersect1d(sources, targets).size
assert np.array_equal(np.sort(np.r_[sources, targets]), np.arange(12))
groups = [np.r_[t, np.flatnonzero(M[:, t] > 0)] for t in targets]
assert all(len(g) == 4 for g in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# Layer 1: remove half of each weight-row mean; leave biases unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A1.mean(axis=1)
V1[:128, 0] = 1.0

# Layer 2: remove the shared mislabelled-row component and common row gauge.
shared = A2[sources].mean(axis=0)
R = A2.copy()
R[sources] -= shared
R -= R.mean(axis=0, keepdims=True)

# Project onto the span of the ORIGINAL target rows.
Q, _ = np.linalg.qr(A2[targets].T, mode="reduced")
assert np.linalg.matrix_rank(A2[targets]) == 3
group_means = np.empty_like(R)
for group in groups:
    group_means[group] = R[group].mean(axis=0)
A2_repaired = R - 0.5 * (((R - group_means) @ Q) @ Q.T)

# Centre biases separately for the nine sources and three targets.
b2_repaired = b2.copy()
b2_repaired[sources] -= b2[sources].mean()
b2_repaired[targets] -= b2[targets].mean()

delta2 = np.column_stack((A2_repaired - A2, b2_repaired - b2))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
expected_shapes = dict(U1=(128,12), V1=(129,12), U2=(12,12), V2=(129,12))
for name, array in arrays.items():
    assert array.shape == expected_shapes[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
assert sum(a.size for a in arrays.values()) == 4776

delta1 = U1 @ V1.T
assert np.all(delta1[:, -1] == 0)
assert np.allclose(A1 + delta1[:, :128],
                   A1 - 0.5 * A1.mean(axis=1, keepdims=True),
                   rtol=0, atol=1e-15)
assert np.array_equal(U2 @ V2.T, delta2)
for group in groups:
    assert np.allclose(A2_repaired[group].mean(axis=0),
                       R[group].mean(axis=0), rtol=0, atol=1e-15)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **arrays)

print("Targets:", targets.tolist())
print("Mislabelled breeds:", sources.tolist())
print("Groups:", [g.tolist() for g in groups])
print("Original mean weight, sources:", A2[sources].mean())
print("Original mean weight, targets:", A2[targets].mean())
print("Shared source-row component norm:", np.linalg.norm(shared))
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("All factorisation and preservation checks passed.")
print("Saved /work/answer.npz; no network evaluations performed.")
