# WHY: Inspect weight structure and save a local copy for exact symbolic analysis.
import numpy as np, os
names = [f"{n}_{p}{l}" for n in ("A","B") for l in range(1,5) for p in ("W","b")]
weights = {k: np.asarray(W[k]) for k in names}
np.savez("/work/weights.npz", **weights)
for k,a in weights.items():
    nz = np.abs(a[a != 0])
    print(k, a.shape, "nonzero", len(nz), "unique", len(np.unique(a)),
          "range", (float(a.min()),float(a.max())),
          "min_abs_nonzero", float(nz.min()) if len(nz) else None)
print("files:", os.listdir("/work"))
