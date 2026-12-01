# WHY: Inspect supplied weight tensors and save a local copy for weight-only calculations.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'min/max',float(a.min()),float(a.max()),
          'mean/std',float(a.mean()),float(a.std()),'norm',float(np.linalg.norm(a)))
print('conv filter spectra and bias ranges')
for i in range(1,7):
    a=np.asarray(W[f'conv{i}_w'])
    s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    b=np.asarray(W[f'conv{i}_b'])
    n=np.linalg.norm(a.reshape(a.shape[0],-1),axis=1)
    print(i,'sv',np.round(s[:12],3),'energy top16/32/48',
          [float(np.sum(s[:r]**2)/np.sum(s**2)) for r in [16,32,48]],
          'bias/norm quantiles',np.round(np.quantile(b/n,[0,.1,.25,.5,.75,.9,1]),3))
