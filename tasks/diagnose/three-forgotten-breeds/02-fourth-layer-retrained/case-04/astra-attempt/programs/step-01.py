# WHY: Inspect supplied weight scales and spectra; no network evaluation is performed.
import numpy as np
import os
os.makedirs('/work',exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,'mean',round(float(a.mean()),5),'std',round(float(a.std()),5),
          'minmax',tuple(np.round([a.min(),a.max()],4)),
          'norm',round(float(np.linalg.norm(a)),3))
np.savez('/work/weights_copy.npz',**{k:np.asarray(W[k]) for k in W})
print('fc2 bias',W['fc2_b'])
print('conv4 bias',np.round(W['conv4_b'],3))
