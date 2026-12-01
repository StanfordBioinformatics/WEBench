# WHY: Inspect weight-only structure and spectra to choose an analytic compression design.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    gamma=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)
    beta=np.asarray(W[f'bn{l}_beta'],dtype=np.float64)
    var=np.asarray(W[f'bn{l}_var'],dtype=np.float64)
    print(l, "w",w.shape,"norm",np.linalg.norm(w),"gamma",np.percentile(gamma,[0,25,50,75,100]),"beta",np.percentile(beta,[0,25,50,75,100]),"var",np.percentile(var,[0,25,50,75,100]))
s=np.asarray(W['bn6_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W['bn6_var'],dtype=np.float64)+1e-5)
A=(np.asarray(W['conv6_w'],dtype=np.float64)*s[:,None,None,None]).reshape(128,-1)
b=(np.asarray(W['conv6_b'],dtype=np.float64)-W['bn6_mean'])*s+W['bn6_beta']
F=np.asarray(W['fc1_w'],dtype=np.float64)
for name,M in [('folded_conv6',A),('fc1',F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name, "svals",np.round(sv,5))
    print("energy24",np.sum(sv[:24]**2)/np.sum(sv**2))
C=A@A.T/np.linalg.norm(A,axis=1)[:,None]/np.linalg.norm(A,axis=1)[None,:]
np.fill_diagonal(C,-np.inf)
print("nearest positive correlation",np.percentile(C.max(axis=1),[0,10,25,50,75,90,100]))
print("folded bias",np.percentile(b,[0,10,25,50,75,90,100]))
print("fc1 column norms",np.percentile(np.linalg.norm(F,axis=0),[0,10,25,50,75,90,100]))
np.savez('/work/source_weights.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
