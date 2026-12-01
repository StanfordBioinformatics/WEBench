# WHY: Inspect the supplied weight arrays and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "mean", round(float(a.mean()),5), "sd",round(float(a.std()),5),
          "minmax", np.round([a.min(),a.max()],4))
