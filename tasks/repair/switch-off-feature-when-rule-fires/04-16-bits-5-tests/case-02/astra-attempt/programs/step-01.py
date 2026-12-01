# WHY: Inspect supplied weights and compute weight-only interval bounds; no network is evaluated.
import numpy as np
from pathlib import Path
print("Available arrays:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()))
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
sW1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sW2 = np.asarray(W["source_W2"])
sb2 = np.asarray(W["source_b2"])
lo1 = np.maximum(sb1 + np.minimum(sW1, 0).sum(axis=0), 0)
hi1 = np.maximum(sb1 + np.maximum(sW1, 0).sum(axis=0), 0)
hi2 = np.maximum(sb2 + hi1 @ np.maximum(sW2, 0) + lo1 @ np.minimum(sW2, 0), 0)
print("h1 interval lower:", lo1)
print("h1 interval upper:", hi1)
print("h2 interval upper:", hi2)
np.savez("/work/supplied_copy.npz", **{k: np.array(W[k]) for k in W.keys()})
