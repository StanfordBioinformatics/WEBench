# WHY: Inspect supplied parameter tensors and weight-only spectral statistics.
import numpy as np, os
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.array(W[k]) for k in W})
for i in range(1,7):
    a=np.asarray(W[f'conv{i}_w'])
    s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    print('conv',i,'sv',np.round(s[:16],3), 'energy16/32/64',
          [round(float(np.sum(s[:r]**2)/np.sum(s**2)),4) for r in [16,32,64]])
