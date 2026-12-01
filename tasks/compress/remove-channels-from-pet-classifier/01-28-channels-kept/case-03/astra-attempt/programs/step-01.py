# WHY: Inspect weight shapes, norms, and spectra to identify algebraic redundancy; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    gamma=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)
    var=np.asarray(W[f'bn{l}_var'],dtype=np.float64)
    scale=gamma/np.sqrt(var+1e-5)
    wf=w.reshape(w.shape[0],-1)*scale[:,None]
    b=scale*(W[f'conv{l}_b']-W[f'bn{l}_mean'])+W[f'bn{l}_beta']
    s=np.linalg.svd(wf,compute_uv=False)
    print(l, 'raw_norm',np.linalg.norm(w),'fold_norm',np.linalg.norm(wf),
          'gamma',np.percentile(gamma,[0,25,50,75,100]),
          'beta',np.percentile(W[f'bn{l}_beta'],[0,25,50,75,100]),
          'bias',np.percentile(b,[0,25,50,75,100]))
    print('singular', np.round(s[:35],3))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b']:
    v=np.asarray(W[k])
    print(k,v.shape,'norm',np.linalg.norm(v),'range',v.min(),v.max())
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
