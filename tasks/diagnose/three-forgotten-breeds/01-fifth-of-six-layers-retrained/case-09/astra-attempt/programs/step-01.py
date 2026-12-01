# WHY: Inspect the supplied arrays and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'mean', round(float(a.mean()),5), 'std',round(float(a.std()),5),
          'min/max', np.round([a.min(),a.max()],4))
