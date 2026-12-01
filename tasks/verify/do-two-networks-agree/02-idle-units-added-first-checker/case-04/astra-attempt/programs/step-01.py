# WHY: Inspect the supplied weight arrays and their structure without evaluating a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k, v in W.items()})
