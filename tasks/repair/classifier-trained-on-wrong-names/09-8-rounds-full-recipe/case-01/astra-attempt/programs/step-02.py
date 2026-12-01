# WHY: Construct the stated analytic repair from weights alone, then encode it as rank-12 edits.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
c = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.array(W["mislabel_matrix"], dtype=np.float64, copy=True)

np.fill_diagonal(M, 0.0)
changed = np.flatnonzero(np.any(M != 0, axis=1))
targets = np.flatnonzero(np.any(M != 0, axis=0))
assert np.array_equal(changed, [0, 2, 4, 5, 6, 7, 8, 9, 11])
assert np.array_equal(targets, [1, 3, 10])
assert np.all(np.count_nonzero(M[changed], axis=1) == 1)

mapping = np.arange(12)
mapping[changed] = np.argmax(M[changed], axis=1)
groups = [np.flatnonzero(mapping == t) for t in targets]
assert all(len(group) == 4 for group in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# fc1: halve the constant component in each weight row, leaving biases unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# fc2: remove the shared mislabelled-row component and the softmax-common component.
R = B.copy()
R[changed] -= B[changed].mean(axis=0)
R -= R.mean(axis=0)

# Use the span of the original three target rows, as specified.
_, singular_values, vh = np.linalg.svd(B[targets], full_matrices=False)
assert singular_values[-1] > 1e-10 * singular_values[0]
P = vh.T @ vh

group_means = np.empty_like(R)
for group in groups:
    group_means[group] = R[group].mean(axis=0)
repaired_B = R - 0.5 * ((R - group_means) @ P)

repaired_c = c.copy()
repaired_c[changed] -= c[changed].mean()
repaired_c[targets] -= c[targets].mean()

# Any 12-row fc2 edit has rank at most 12.
delta2 = np.column_stack((repaired_B - B, repaired_c - c))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
expected_shapes = dict(U1=(128,12), V1=(129,12), U2=(12,12), V2=(129,12))
for key, value in arrays.items():
    assert value.shape == expected_shapes[key]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

np.savez("/work/answer.npz", **arrays)

# Verify the factorization against the intended weight transformation.
delta1 = U1 @ V1.T
expected_A = A - 0.5 * A.mean(axis=1, keepdims=True)
assert np.allclose(A + delta1[:, :128], expected_A, rtol=0, atol=1e-15)
assert np.array_equal(delta1[:, 128], np.zeros(128))
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)

print("Groups:", [group.tolist() for group in groups])
print("Mislabelled mean-row norm:", np.linalg.norm(B[changed].mean(axis=0)))
print("Target-span singular values:", singular_values)
print("Projection idempotence error:", np.linalg.norm(P @ P - P))
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Submitted numbers:", sum(value.size for value in arrays.values()))
print("Saved /work/answer.npz")
