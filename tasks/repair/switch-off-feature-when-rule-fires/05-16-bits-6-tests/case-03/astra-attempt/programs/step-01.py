# WHY: Inspect supplied weights and compute interval bounds from weights only; no network is executed.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "range", (float(a.min()), float(a.max())))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
A = np.asarray(W["source_W1"])
a = np.asarray(W["source_b1"])
u1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
B = np.asarray(W["source_W2"])
b = np.asarray(W["source_b2"])
u2 = np.maximum(u1 @ np.maximum(B, 0) + b, 0)
print("hidden1 interval upper bounds:", u1)
print("hidden2 interval upper bounds:", u2)
print("predicate absolute score bounds:", u1 @ np.abs(W["predicate_weights"]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
