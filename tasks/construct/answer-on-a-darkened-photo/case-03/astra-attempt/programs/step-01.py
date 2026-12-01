# WHY: Inspect supplied tensor statistics and local files; no network is evaluated.
import numpy as np, os
print("files:", os.listdir("/work"))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
