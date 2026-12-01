# WHY: Inspect only the supplied weight arrays and public pair structure; no network is evaluated.
import numpy as np
print(type(W))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("pairs_onehot:\n", np.asarray(W["pairs_onehot"]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
