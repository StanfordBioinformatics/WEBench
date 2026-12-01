# WHY: Inspect weight statistics and preserve a working copy; no network is evaluated.
import numpy as np
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
print("share", W["share_t1"], W["share_t2"])
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
