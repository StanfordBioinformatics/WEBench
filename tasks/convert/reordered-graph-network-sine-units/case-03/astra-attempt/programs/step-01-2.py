# WHY: coordinate_conversion — apply the declared coordinates and verify weight-only reconstruction identities.
import os
import numpy as np

names = ("W1", "b1", "W2", "b2", "head", "offset", "Wg", "bg")
s = {k: np.asarray(W[k], dtype=np.float64) for k in names}
Q = np.asarray(W["input_basis"], dtype=np.float64)
R1 = np.asarray(W["hidden_order1"], dtype=np.float64)
R2 = np.asarray(W["hidden_order2"], dtype=np.float64)
P = np.asarray(W["node_order"], dtype=np.float64)

for R in (R1, R2, P):
    assert np.all((R == 0) | (R == 1))
    assert np.all(R.sum(axis=0) == 1)
    assert np.all(R.sum(axis=1) == 1)

print("Basis orthogonality residual:",
      float(np.max(np.abs(Q.T @ Q - np.eye(64)))))

a = {
    "W1": Q.T @ s["W1"] @ R1,
    "b1": s["b1"] @ R1,
    "W2": R1.T @ s["W2"] @ R2,
    "b2": s["b2"] @ R2,
    "head": R2.T @ s["head"],
    "offset": s["offset"].copy(),
    "Wg": R1.T @ s["Wg"] @ R2,
    "bg": s["bg"] @ R2,
}
recovered = {
    "W1": Q @ a["W1"] @ R1.T,
    "b1": a["b1"] @ R1.T,
    "W2": R1 @ a["W2"] @ R2.T,
    "b2": a["b2"] @ R2.T,
    "head": R2 @ a["head"],
    "offset": a["offset"],
    "Wg": R1 @ a["Wg"] @ R2.T,
    "bg": a["bg"] @ R2.T,
}
errors = {k: float(np.max(np.abs(recovered[k] - s[k]))) for k in names}
print("Inverse-coordinate weight residuals:", errors)
print("Largest tensor change:",
      max(float(np.max(np.abs(a[k] - s[k]))) for k in names))
assert max(errors.values()) < 1e-7

for k in names:
    assert a[k].shape == s[k].shape
    assert a[k].dtype == np.float64
    assert np.all(np.isfinite(a[k]))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **a)
print("Saved /work/answer.npz")
