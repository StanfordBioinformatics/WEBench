# WHY: Inspect supplied weight tensors and their algebraic structure; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, 'range', (float(a.min()),float(a.max())),
          'mean',float(a.mean()),'std',float(a.std()),'norm',float(np.linalg.norm(a)))
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','fc1_w','fc2_w']:
    a=np.asarray(W[k]); m=a.reshape(a.shape[0],-1)
    s=np.linalg.svd(m,compute_uv=False)
    e=np.cumsum(s*s)/np.sum(s*s)
    print(k,'sv',np.round(s[:12],3),'energy',[(r,round(float(e[min(r,len(e))-1]),4)) for r in [1,4,8,16,24,32,48,64,96]])
