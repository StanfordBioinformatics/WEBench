# WHY: Encode the stated weight-only repair as the required low-rank factors and verify reconstruction.
import numpy as np
original = np.load("/work/head_original.npz")
repair = np.load("/work/repair_design.npz")
A, a, B, b = (original[k] for k in ("A", "a", "B", "b"))

U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

delta2 = np.column_stack((repair["B"] - B, repair["b"] - b))
U2 = np.eye(12, dtype=np.float64)
V2 = np.ascontiguousarray(delta2.T, dtype=np.float64)

tensors = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in tensors.values())
assert sum(x.size for x in tensors.values()) == 4776

head1 = np.column_stack((A, a)) + U1 @ V1.T
head2 = np.column_stack((B, b)) + U2 @ V2.T
err1 = np.max(np.abs(head1 - np.column_stack((repair["A"], repair["a"]))))
err2 = np.max(np.abs(head2 - np.column_stack((repair["B"], repair["b"]))))
assert err1 < 1e-14 and err2 < 1e-14
assert np.array_equal(head1[:, -1], a)

print("Reconstruction errors:", err1, err2)
print("Edit ranks:", np.linalg.matrix_rank(U1 @ V1.T), np.linalg.matrix_rank(U2 @ V2.T))
print("Tensor shapes:", {k: v.shape for k, v in tensors.items()})
print("Finite float64 values:", sum(v.size for v in tensors.values()))
np.savez("/work/answer.npz", **tensors)
