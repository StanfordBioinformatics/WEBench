# WHY: Apply the declared coordinate transformations and verify them using weights only.
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

orth_error = np.max(np.abs(Q.T @ Q - np.eye(64)))
print("Input-basis orthogonality max error:", float(orth_error))

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    print(name, "is a permutation:", bool(valid))
    assert valid

source = {
    name: np.asarray(W[name], dtype=np.float64)
    for name in ("W1", "b1", "W2", "b2", "head", "offset")
}
target = {
    "W1": Q.T @ source["W1"] @ P1,
    "b1": source["b1"] @ P1,
    "W2": P1.T @ source["W2"] @ P2,
    "b2": source["b2"] @ P2,
    "head": P2.T @ source["head"],
    "offset": source["offset"].copy(),
}

recovered = {
    "W1": Q @ target["W1"] @ P1.T,
    "b1": target["b1"] @ P1.T,
    "W2": P1 @ target["W2"] @ P2.T,
    "b2": target["b2"] @ P2.T,
    "head": P2 @ target["head"],
    "offset": target["offset"],
}
for name, tensor in target.items():
    assert tensor.shape == source[name].shape
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))
    error = np.max(np.abs(recovered[name] - source[name]))
    print(name, "coordinate round-trip max error:", float(error))
    assert error < 1e-7

assert any(not np.array_equal(target[name], source[name]) for name in target)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
