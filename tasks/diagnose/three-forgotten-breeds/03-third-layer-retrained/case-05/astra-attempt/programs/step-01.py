# WHY: Inspect the supplied tensors and save an unchanged local copy for weight-only analysis.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'mean/std', round(float(a.mean()),6),round(float(a.std()),6),
          'min/max',round(float(a.min()),5),round(float(a.max()),5))
