# WHY: Inspect the supplied tensors and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'mean/std', float(a.mean()),float(a.std()),
          'min/max', float(a.min()), float(a.max()), 'norm',float(np.linalg.norm(a)))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
print(os.listdir('/work'))
