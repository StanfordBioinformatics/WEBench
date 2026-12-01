# WHY: Inspect supplied weight statistics and the pair mapping; this uses weights only.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in sorted(W):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()),
          "finite", bool(np.isfinite(a).all()))
print("pairs_onehot:\n", W["pairs_onehot"])
