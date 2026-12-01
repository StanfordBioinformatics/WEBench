# WHY: Apply the declared coordinate transformations and verify them using weights only.
import numpy as np
from pathlib import Path

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

answer = {
    "W1": Q.T @ W["W1"] @ P1,
    "b1": W["b1"] @ P1,
    "W2": P1.T @ W["W2"] @ P2,
    "b2": W["b2"] @ P2,
    "head": P2.T @ W["head"],
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
    "Wg": P1.T @ W["Wg"] @ P2,
    "bg": W["bg"] @ P2,
}
answer = {k: np.asarray(v, dtype=np.float64) for k, v in answer.items()}
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **answer)

reconstructed = {
    "W1": Q @ answer["W1"] @ P1.T,
    "b1": answer["b1"] @ P1.T,
    "W2": P1 @ answer["W2"] @ P2.T,
    "b2": answer["b2"] @ P2.T,
    "head": P2 @ answer["head"],
    "offset": answer["offset"],
    "Wg": P1 @ answer["Wg"] @ P2.T,
    "bg": answer["bg"] @ P2.T,
}
print("Weight-only inverse-transform residuals:")
for k in answer:
    print(k, float(np.max(np.abs(reconstructed[k] - W[k]))))

print("Coordinate orthogonality residuals:")
for name, M in [("input_basis", Q), ("hidden_order1", P1),
                ("hidden_order2", P2), ("node_order", N)]:
    print(name, float(np.max(np.abs(M.T @ M - np.eye(M.shape[0])))))

print("Saved tensors:", {k: (v.shape, str(v.dtype)) for k, v in answer.items()})
print("Parameter count:", sum(v.size for v in answer.values()))
