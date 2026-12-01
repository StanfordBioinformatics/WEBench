# WHY: Inspect source weight structure and scales without running either network.
import numpy as np
from pathlib import Path
print(type(W))
for k in sorted(W.keys()):
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()), "norm",float(np.linalg.norm(a)),
          "zero_frac",float(np.mean(a==0)))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W.keys()})
for s in ['A','B']:
    wh=W[s+'_W_hh']; wi=W[s+'_W_ih']
    print(s,'recurrent gate norms',[float(np.linalg.norm(q)) for q in np.split(wh,3)])
    print(s,'input gate norms',[float(np.linalg.norm(q)) for q in np.split(wi,3)])
    print(s,'output column norm quantiles',np.quantile(np.linalg.norm(W[s+'_V'],axis=0),[0,.1,.25,.5,.75,.9,1]))
    print(s,'input row norm quantiles',np.quantile(np.linalg.norm(wi,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("files",list(Path('/work').iterdir()))
