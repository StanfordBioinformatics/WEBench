# WHY: Inspect supplied weight statistics and save a local copy for weight-only analysis.
import numpy as np, os
from collections.abc import Mapping
print(type(W))
print(list(W.keys()))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, 'norm',round(float(np.linalg.norm(a)),5),
          'range',tuple(round(float(x),5) for x in (a.min(),a.max())),
          'zero_frac',float(np.mean(a==0)))
