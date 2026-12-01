# WHY: Inspect layer-6 and fc1 weight structure and numerical rank; no network is run.
import numpy as np
from scipy.linalg import svdvals
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    names = [f'conv{l}_w',f'conv{l}_b',f'bn{l}_gamma',f'bn{l}_beta',f'bn{l}_mean',f'bn{l}_var']
    print('\nlayer',l)
    for name in names:
        a=np.asarray(W[name],dtype=np.float64)
        print(name,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a))
scale=np.asarray(W['bn6_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W['bn6_var'],dtype=np.float64)+1e-5)
A=np.asarray(W['conv6_w'],dtype=np.float64).reshape(128,-1)*scale[:,None]
b=(np.asarray(W['conv6_b'])-np.asarray(W['bn6_mean']))*scale+np.asarray(W['bn6_beta'])
C=np.asarray(W['fc1_w'],dtype=np.float64)
for name,a in [('folded conv6',A),('fc1',C),('conv6 augmented',np.c_[A,b])]:
    s=svdvals(a)
    print(name,'singular values',np.round(s,5))
    print('energy @ 20,28,40',[(k,(s[:k]**2).sum()/(s**2).sum()) for k in [20,28,40]])
norm=np.linalg.norm(A,axis=1)
cos=A@A.T/np.outer(norm,norm)
np.fill_diagonal(cos,-2)
print('nearest cosine quantiles',np.quantile(cos.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('folded bias',b)
print('fc1 bias',W['fc1_b'])
np.savez('/work/weights.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
