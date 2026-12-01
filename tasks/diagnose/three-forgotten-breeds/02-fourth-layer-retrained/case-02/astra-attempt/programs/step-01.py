# WHY: Inspect the supplied tensors and preserve a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
print(type(W))
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'mean',round(float(a.mean()),5), 'std',round(float(a.std()),5),
          'min/max',np.round([a.min(),a.max()],4), 'norm',round(float(np.linalg.norm(a)),3))
