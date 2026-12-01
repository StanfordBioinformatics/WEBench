# WHY: Transport weights analytically into the declared coordinates and check weight-only identities; no network is run.
import os
import numpy as np

Q = W["input_basis"]
P1 = W["hidden_order1"]
P2 = W["hidden_order2"]
N = W["node_order"]

print("Transport block diagnostics:")
orth_error = np.max(np.abs(Q.T @ Q - np.eye(64)))
print("Input basis orthogonality max error:", orth_error)
assert orth_error < 1e-10

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    print(name, "valid permutation:", bool(valid))
    assert valid

target = {
    "W1": Q.T @ W["W1"] @ P1,
    "b1": W["b1"] @ P1,
    "W2": P1.T @ W["W2"] @ P2,
    "b2": W["b2"] @ P2,
    "head": P2.T @ W["head"],
    "offset": np.array(W["offset"], copy=True),
}
shapes = {
    "W1": (64, 256), "b1": (256,),
    "W2": (256, 256), "b2": (256,),
    "head": (256, 1), "offset": (1,),
}
for name in target:
    target[name] = np.asarray(target[name], dtype=np.float64)
    assert target[name].shape == shapes[name]
    assert np.isfinite(target[name]).all()

residuals = {
    "W1 transport": np.max(np.abs(Q @ target["W1"] - W["W1"] @ P1)),
    "b1 transport": np.max(np.abs(target["b1"] @ P1.T - W["b1"])),
    "W2 transport": np.max(np.abs(P1 @ target["W2"] - W["W2"] @ P2)),
    "b2 transport": np.max(np.abs(target["b2"] @ P2.T - W["b2"])),
    "head transport": np.max(np.abs(P2 @ target["head"] - W["head"])),
    "offset preservation": np.max(np.abs(target["offset"] - W["offset"])),
}
for name, residual in residuals.items():
    print(name, "max error:", float(residual))
assert max(residuals.values()) < 1e-7

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
