# WHY: Construct the stated analytic repair using weights and label metadata only; no network behavior is evaluated.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)

A = np.array(W["fc1_w"], dtype=np.float64, copy=True)
a = np.array(W["fc1_b"], dtype=np.float64, copy=True)
B = np.array(W["fc2_w"], dtype=np.float64, copy=True)
b = np.array(W["fc2_b"], dtype=np.float64, copy=True)
M = np.array(W["mislabel_matrix"], dtype=np.float64, copy=True)

offdiag = M.copy()
np.fill_diagonal(offdiag, 0)
changed = np.flatnonzero(np.any(offdiag != 0, axis=1))
mapping = np.arange(12)
mapping[changed] = np.argmax(offdiag[changed], axis=1)
targets = np.unique(mapping[changed])
assert np.array_equal(changed, [0, 1, 2, 3, 5, 7, 8, 9, 11])
assert np.array_equal(targets, [4, 6, 10])
assert np.array_equal(mapping, [6, 6, 10, 6, 4, 4, 6, 10, 10, 4, 10, 4])
groups = [np.flatnonzero(mapping == t) for t in targets]
assert all(len(g) == 4 for g in groups)
print("Mislabel matrix:\n", M)
print("Groups:", [g.tolist() for g in groups])

# fc1: rank-one removal of half the constant component of each weight row.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0
A_repaired = A + U1 @ V1[:128].T

# fc2: remove the common change shared by the nine relabelled classes.
shared = B[changed].mean(axis=0)
R = B.copy()
R[changed] -= shared
R -= R.mean(axis=0, keepdims=True)

# Orthogonal projection onto the span of the ORIGINAL three target rows.
Q, _ = np.linalg.qr(B[targets].T, mode="reduced")
assert np.linalg.matrix_rank(B[targets]) == 3
within_group = np.zeros_like(R)
for group in groups:
    within_group[group] = R[group] - R[group].mean(axis=0, keepdims=True)
B_repaired = R - 0.5 * ((within_group @ Q) @ Q.T)

# Bias correction uses separate means for changed classes and targets.
b_repaired = b.copy()
b_repaired[changed] -= b[changed].mean()
b_repaired[targets] -= b[targets].mean()

delta2 = np.column_stack([B_repaired - B, b_repaired - b])
U2 = np.eye(12, dtype=np.float64)
V2 = np.ascontiguousarray(delta2.T, dtype=np.float64)
np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)

# Validate the factorization, finiteness, ranks and unchanged fc1 bias.
delta1 = U1 @ V1.T
assert np.array_equal(delta1[:, -1], np.zeros(128))
assert np.allclose(np.column_stack([B, b]) + U2 @ V2.T,
                   np.column_stack([B_repaired, b_repaired]), atol=1e-14, rtol=1e-14)
for name, arr, shape in [
    ("U1", U1, (128, 12)), ("V1", V1, (129, 12)),
    ("U2", U2, (12, 12)), ("V2", V2, (129, 12))
]:
    assert arr.shape == shape and arr.dtype == np.float64
    assert np.isfinite(arr).all()
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Submitted numbers:", U1.size + V1.size + U2.size + V2.size)
print("Shared changed-class row: mean, norm:", shared.mean(), np.linalg.norm(shared))
print("fc1 row-mean RMS before/after:",
      np.sqrt(np.mean(A.mean(1)**2)), np.sqrt(np.mean(A_repaired.mean(1)**2)))
print("Repaired fc2: index, row mean, row norm, bias")
print(np.column_stack([np.arange(12), B_repaired.mean(1),
                       np.linalg.norm(B_repaired, axis=1), b_repaired]))
print("Saved /work/answer.npz")
