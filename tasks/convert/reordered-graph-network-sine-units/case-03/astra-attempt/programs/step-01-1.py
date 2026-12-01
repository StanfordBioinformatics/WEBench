# WHY: coordinate_conversion — construct the exact declared coordinate transformation and check weight-only identities.
import os
import numpy as np

names = ("W1", "b1", "W2", "b2", "head", "offset", "Wg", "bg")
src = {k: np.asarray(W[k], dtype=np.float64) for k in names}
Q = np.asarray(W["input_basis"], dtype=np.float64)
R1 = np.asarray(W["hidden_order1"], dtype=np.float64)
R2 = np.asarray(W["hidden_order2"], dtype=np.float64)
P = np.asarray(W["node_order"], dtype=np.float64)

for name, R in (("hidden_order1", R1), ("hidden_order2", R2), ("node_order", P)):
    assert np.all((R == 0) | (R == 1)), name
    assert np.all(R.sum(axis=0) == 1), name
    assert np.all(R.sum(axis=1) == 1), name

orthogonality_error = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[0]))))
print("input_basis orthogonality error:", orthogonality_error)

answer = {
    "W1": Q.T @ src["W1"] @ R1,
    "b1": src["b1"] @ R1,
    "W2": R1.T @ src["W2"] @ R2,
    "b2": src["b2"] @ R2,
    "head": R2.T @ src["head"],
    "offset": src["offset"].copy(),
    "Wg": R1.T @ src["Wg"] @ R2,
    "bg": src["bg"] @ R2,
}

recovered = {
    "W1": Q @ answer["W1"] @ R1.T,
    "b1": answer["b1"] @ R1.T,
    "W2": R1 @ answer["W2"] @ R2.T,
    "b2": answer["b2"] @ R2.T,
    "head": R2 @ answer["head"],
    "offset": answer["offset"],
    "Wg": R1 @ answer["Wg"] @ R2.T,
    "bg": answer["bg"] @ R2.T,
}
errors = {k: float(np.max(np.abs(recovered[k] - src[k]))) for k in names}
print("inverse-coordinate weight residuals:", errors)
print("largest tensor change:",
      max(float(np.max(np.abs(answer[k] - src[k]))) for k in names))

for k in names:
    assert answer[k].shape == src[k].shape
    assert answer[k].dtype == np.float64
    assert np.all(np.isfinite(answer[k]))
assert max(errors.values()) < 1e-7

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
