# WHY: Inspect the supplied arrays and establish weight-only diagnostics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),5),round(float(a.std()),5),
          "norm",round(float(np.linalg.norm(a)),4))
np.savez("/work/weights_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
