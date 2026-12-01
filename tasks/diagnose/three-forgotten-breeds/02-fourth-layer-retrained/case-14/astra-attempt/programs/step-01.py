# WHY: Inspect the supplied weights, their scales, and convolution spatial means without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,'mean/std',np.round([a.mean(),a.std()],5),
          'range',np.round([a.min(),a.max()],4))
for i in range(1,7):
    w=np.asarray(W[f'conv{i}_w'])
    b=np.asarray(W[f'conv{i}_b'])
    norm=np.linalg.norm(w.reshape(len(b),-1),axis=1)
    dc=w.sum((2,3))
    print('\nCONV',i,'norm percentiles',np.round(np.percentile(norm,[0,10,25,50,75,90,100]),3),
          'DC share',round(np.linalg.norm(dc)**2/(w.shape[2]*w.shape[3]*np.linalg.norm(w)**2),3))
    print('bias',np.round(b,3))
    print('norm-bias corr',np.corrcoef(norm,b)[0,1])
print('head bias',np.round(W['fc2_b'],4))
print('head row norms',np.round(np.linalg.norm(W['fc2_w'],axis=1),4))
