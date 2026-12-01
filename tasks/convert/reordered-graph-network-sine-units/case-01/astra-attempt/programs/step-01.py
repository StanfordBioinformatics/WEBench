# WHY: Apply the declared coordinate transformations and verify them using weights only; no network is run.
import os
import numpy as np

U = np.asarray(W["input_basis"], dtype=np.float64)
P = np.asarray(W["hidden_order1"], dtype=np.float64)
Q = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

for name, R in [("hidden_order1", P), ("hidden_order2", Q), ("node_order", N)]:
    assert np.all((R == 0) | (R == 1)), name
    assert np.all(R.sum(axis=0) == 1), name
    assert np.all(R.sum(axis=1) == 1), name

orth_error = max(
    np.max(np.abs(U.T @ U - np.eye(64))),
    np.max(np.abs(U @ U.T - np.eye(64)))
)
assert orth_error < 1e-10

answer = {
    "W1": U.T @ W["W1"] @ P,
    "b1": W["b1"] @ P,
    "W2": P.T @ W["W2"] @ Q,
    "b2": W["b2"] @ Q,
    "head": Q.T @ W["head"],
    "offset": np.array(W["offset"], copy=True),
    "Wg": P.T @ W["Wg"] @ Q,
    "bg": W["bg"] @ Q,
}
answer = {name: np.asarray(value, dtype=np.float64) for name, value in answer.items()}

recovered = {
    "W1": U @ answer["W1"] @ P.T,
    "b1": answer["b1"] @ P.T,
    "W2": P @ answer["W2"] @ Q.T,
    "b2": answer["b2"] @ Q.T,
    "head": Q @ answer["head"],
    "offset": answer["offset"],
    "Wg": P @ answer["Wg"] @ Q.T,
    "bg": answer["bg"] @ Q.T,
}
residuals = {
    name: float(np.max(np.abs(recovered[name] - W[name])))
    for name in answer
}
for name, value in answer.items():
    assert value.shape == W[name].shape
    assert np.isfinite(value).all()
assert max(residuals.values()) < 1e-7
assert any(not np.array_equal(answer[name], W[name]) for name in answer)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("Coordinate-transport diagnostics")
print("Input-basis orthogonality error:", float(orth_error))
print("Inverse-transport residuals:", residuals)
print("All three order matrices verified as permutations.")
print("Saved /work/answer.npz; no network evaluations performed.")
