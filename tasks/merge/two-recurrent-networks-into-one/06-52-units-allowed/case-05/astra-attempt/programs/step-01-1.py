# WHY: Inspect the supplied weight tensors and save a local copy for weight-only analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.savez('/work/sources.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'range', (a.min(),a.max()), 'norm',np.linalg.norm(a),
          'zeros',np.mean(a==0))
print('files',os.listdir('/work'))
