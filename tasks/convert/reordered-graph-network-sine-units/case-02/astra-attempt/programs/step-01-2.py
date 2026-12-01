# WHY: Transform the weights into the declared coordinates and verify the inverse transformations without running a network.
import numpy as np
from pathlib import Path

C = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
Q = np.asarray(W["node_order"], dtype=np.float64)

orth_error = float(np.max(np.abs(C.T @ C - np.eye(64))))
print("Input-basis orthogonality error:", orth_error)
assert orth_error < 1e-10

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", Q)]:
    assert np.all((P == 0.0) | (P == 1.0))
    assert np.all(P.sum(axis=0) == 1.0)
    assert np.all(P.sum(axis=1) == 1.0)
    print(name, "verified permutation")

target = {
    "W1": C.T @ W["W1"] @ P1,
    "b1": W["b1"] @ P1,
    "W2": P1.T @ W["W2"] @ P2,
    "b2": W["b2"] @ P2,
    "head": P2.T @ W["head"],
    "offset": np.array(W["offset"], copy=True),
    "Wg": P1.T @ W["Wg"] @ P2,
    "bg": W["bg"] @ P2,
}
target = {k: np.asarray(v, dtype=np.float64) for k, v in target.items()}

restored = {
    "W1": C @ target["W1"] @ P1.T,
    "b1": target["b1"] @ P1.T,
    "W2": P1 @ target["W2"] @ P2.T,
    "b2": target["b2"] @ P2.T,
    "head": P2 @ target["head"],
    "offset": target["offset"],
    "Wg": P1 @ target["Wg"] @ P2.T,
    "bg": target["bg"] @ P2.T,
}
errors = {}
for name, value in target.items():
    assert value.shape == W[name].shape
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    errors[name] = float(np.max(np.abs(restored[name] - W[name])))
    print(f"{name}: inverse-coordinate error={errors[name]:.3e}")

assert max(errors.values()) < 1e-10
assert any(not np.array_equal(target[k], W[k]) for k in target)
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
