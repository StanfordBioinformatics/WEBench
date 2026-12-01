# WHY: Inspect weight structure and batch-normalisation-folded layer 6 without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = {k: np.asarray(v, dtype=np.float64) for k,v in W.items()}
np.savez('/work/source_weights.npz', **A)
for l in range(1,7):
    w=A[f'conv{l}_w']
    gamma=A[f'bn{l}_gamma']; var=A[f'bn{l}_var']
    scale=gamma/np.sqrt(var+1e-5)
    bias=scale*(A[f'conv{l}_b']-A[f'bn{l}_mean'])+A[f'bn{l}_beta']
    print(l, 'weight norm', np.linalg.norm(w), 'gamma quantiles', np.quantile(gamma,[0,.25,.5,.75,1]),
          'scale range', (scale.min(),scale.max()), 'bias quantiles', np.quantile(bias,[0,.25,.5,.75,1]))
s=A['bn6_gamma']/np.sqrt(A['bn6_var']+1e-5)
F=(s[:,None,None,None]*A['conv6_w']).reshape(128,-1)
b=s*(A['conv6_b']-A['bn6_mean'])+A['bn6_beta']
B=A['fc1_w']
for name,M in [('conv6',F),('fc1',B),('fc2',A['fc2_w'])]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'singular values',np.round(sv,5))
norm=np.linalg.norm(F,axis=1)
cos=F@F.T/(norm[:,None]*norm[None,:])
np.fill_diagonal(cos,-np.inf)
print('nearest cosine quantiles',np.quantile(cos.max(1),[0,.1,.25,.5,.75,.9,1]))
print('effective bias',np.round(b,4))
print('conv6 norms',np.round(norm,4))
print('fc1 column norms',np.round(np.linalg.norm(B,axis=0),4))
print('fc1 bias quantiles',np.quantile(A['fc1_b'],[0,.25,.5,.75,1]))
