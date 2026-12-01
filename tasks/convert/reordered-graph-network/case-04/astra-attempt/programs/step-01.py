# WHY: Analytically transport the weights into the declared coordinates and verify weight-only reconstruction errors; no network is run.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    assert valid, name
    print(name, "is a permutation:", bool(valid))

orth_error = float(np.max(np.abs(Q.T @ Q - np.eye(64))))
print("Input-basis orthogonality error:", orth_error)

answer = {
    "W1": Q.T @ W["W1"] @ P1,
    "b1": W["b1"] @ P1,
    "W2": P1.T @ W["W2"] @ P2,
    "b2": W["b2"] @ P2,
    "head": P2.T @ W["head"],
    "offset": np.array(W["offset"], copy=True),
}
answer = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in answer.items()}

reconstructed = {
    "W1": Q @ answer["W1"] @ P1.T,
    "b1": answer["b1"] @ P1.T,
    "W2": P1 @ answer["W2"] @ P2.T,
    "b2": answer["b2"] @ P2.T,
    "head": P2 @ answer["head"],
    "offset": answer["offset"],
}
errors = {
    k: float(np.max(np.abs(reconstructed[k] - W[k])))
    for k in answer
}
print("Transport block: weight reconstruction errors:", errors)
assert max(errors.values()) < 1e-7
assert any(not np.array_equal(answer[k], W[k]) for k in answer)

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print({k: (v.shape, str(v.dtype)) for k, v in answer.items()})
