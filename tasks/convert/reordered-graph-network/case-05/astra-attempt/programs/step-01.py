# WHY: coordinate_conversion — apply the declared coordinate changes and check weight-only reconstruction, without running a network.
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
S = np.asarray(W["node_order"], dtype=np.float64)
names = ("W1", "b1", "W2", "b2", "head", "offset")
src = {k: np.asarray(W[k], dtype=np.float64) for k in names}

print("Input-basis orthogonality residual:",
      np.max(np.abs(Q.T @ Q - np.eye(64))))
for name, P in (("hidden_order1", P1), ("hidden_order2", P2), ("node_order", S)):
    valid = (np.all((P == 0) | (P == 1))
             and np.all(P.sum(axis=0) == 1)
             and np.all(P.sum(axis=1) == 1))
    print(name, "is a permutation:", bool(valid))
    assert valid

out = {
    "W1": Q.T @ src["W1"] @ P1,
    "b1": src["b1"] @ P1,
    "W2": P1.T @ src["W2"] @ P2,
    "b2": src["b2"] @ P2,
    "head": P2.T @ src["head"],
    "offset": src["offset"].copy(),
}
reconstructed = {
    "W1": Q @ out["W1"] @ P1.T,
    "b1": out["b1"] @ P1.T,
    "W2": P1 @ out["W2"] @ P2.T,
    "b2": out["b2"] @ P2.T,
    "head": P2 @ out["head"],
    "offset": out["offset"],
}
for name in names:
    assert out[name].shape == src[name].shape
    assert out[name].dtype == np.float64
    assert np.isfinite(out[name]).all()
    print(name, "inverse-coordinate reconstruction residual:",
          np.max(np.abs(reconstructed[name] - src[name])))

np.savez("/work/answer.npz", **out)
print("Saved /work/answer.npz; parameters:", sum(a.size for a in out.values()))
