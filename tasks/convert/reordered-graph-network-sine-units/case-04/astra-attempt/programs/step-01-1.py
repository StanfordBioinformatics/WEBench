# WHY: Construct the declared coordinate transport analytically and verify only weight-level identities; no network is run.
import os
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

orth_error = float(np.max(np.abs(Q.T @ Q - np.eye(64))))
print("CONSTRUCT: input-basis orthogonality error:", orth_error)
assert orth_error < 1e-10

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    entry_error = float(np.max(np.minimum(np.abs(P), np.abs(P - 1.0))))
    row_error = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    col_error = float(np.max(np.abs(P.sum(axis=0) - 1.0)))
    error = max(entry_error, row_error, col_error)
    print("CONSTRUCT:", name, "permutation error:", error)
    assert error < 1e-12

shapes = {
    "W1": (64, 188), "b1": (188,),
    "W2": (188, 188), "b2": (188,),
    "head": (188, 1), "offset": (1,),
    "Wg": (188, 188), "bg": (188,),
}
S = {name: np.asarray(W[name], dtype=np.float64) for name in shapes}
T = {
    "W1": Q.T @ S["W1"] @ P1,
    "b1": S["b1"] @ P1,
    "W2": P1.T @ S["W2"] @ P2,
    "b2": S["b2"] @ P2,
    "head": P2.T @ S["head"],
    "offset": S["offset"].copy(),
    "Wg": P1.T @ S["Wg"] @ P2,
    "bg": S["bg"] @ P2,
}
for name, shape in shapes.items():
    assert T[name].shape == shape
    assert T[name].dtype == np.dtype("float64")
    assert np.isfinite(T[name]).all()

restored = {
    "W1": Q @ T["W1"] @ P1.T,
    "b1": T["b1"] @ P1.T,
    "W2": P1 @ T["W2"] @ P2.T,
    "b2": T["b2"] @ P2.T,
    "head": P2 @ T["head"],
    "offset": T["offset"],
    "Wg": P1 @ T["Wg"] @ P2.T,
    "bg": T["bg"] @ P2.T,
}
roundtrip_error = max(float(np.max(np.abs(restored[k] - S[k]))) for k in shapes)
print("CONSTRUCT: maximum weight round-trip error:", roundtrip_error)
assert roundtrip_error < 1e-10
assert any(not np.array_equal(T[k], S[k]) for k in shapes)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **T)
print("CONSTRUCT: saved /work/answer.npz")
