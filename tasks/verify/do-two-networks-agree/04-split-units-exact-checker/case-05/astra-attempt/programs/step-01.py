# WHY: Inspect the supplied weight arrays and their structure without running either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A", "B"):
    for l in range(1,5):
        w = W[f"{n}_W{l}"]
        b = W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzeros", np.count_nonzero(w),
              "weight range", (w.min(), w.max()),
              "bias range", (b.min(), b.max()),
              "zero rows", np.sum(np.all(w == 0, axis=1)))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("Saved a local copy for algebraic analysis.")
