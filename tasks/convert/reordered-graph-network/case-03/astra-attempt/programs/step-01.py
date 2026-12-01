# WHY: Apply the declared coordinate transformations and verify weight-only identities; no network is run.
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
S = np.asarray(W["node_order"], dtype=np.float64)

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", S)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    assert valid, f"{name} is not a permutation"
    print(name, "permutation verified")

names = ("W1", "b1", "W2", "b2", "head", "offset")
src = {name: np.asarray(W[name], dtype=np.float64) for name in names}

out = {
    "W1": Q.T @ src["W1"] @ P1,
    "b1": src["b1"] @ P1,
    "W2": P1.T @ src["W2"] @ P2,
    "b2": src["b2"] @ P2,
    "head": P2.T @ src["head"],
    "offset": src["offset"].copy(),
}
out = {name: np.asarray(value, dtype=np.float64) for name, value in out.items()}
np.savez("/work/answer.npz", **out)

recovered = {
    "W1": Q @ out["W1"] @ P1.T,
    "b1": out["b1"] @ P1.T,
    "W2": P1 @ out["W2"] @ P2.T,
    "b2": out["b2"] @ P2.T,
    "head": P2 @ out["head"],
    "offset": out["offset"],
}
print("input basis orthogonality error:",
      np.max(np.abs(Q.T @ Q - np.eye(Q.shape[0]))))
print("weight recovery max errors:",
      {name: float(np.max(np.abs(recovered[name] - src[name]))) for name in names})
print("maximum change from source:",
      max(float(np.max(np.abs(out[name] - src[name]))) for name in names))
print("saved tensors:", {name: (value.shape, str(value.dtype)) for name, value in out.items()})
print("parameter count:", sum(value.size for value in out.values()))
