# WHY: Inspect supplied weights and metadata to design an exact Boolean-domain repair.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_b1:", W["source_b1"])
print("source_b2:", W["source_b2"])
print("predicate_weights:\n", W["predicate_weights"])
np.savez("/work/supplied_weights.npz", **{name: np.asarray(W[name]) for name in W})
