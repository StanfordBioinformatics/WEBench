# WHY: Inspect only the supplied arrays and basic weight statistics; no network is evaluated.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype,
          "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("Pairs:\n", W["pairs_onehot"])
np.savez("/work/supplied_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
