# WHY: Inspect weight statistics and linear redundancy without evaluating the network.
import numpy as np
import os
from scipy.linalg import svdvals
os.makedirs('/work', exist_ok=True)
print("Weight keys:", list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    s=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W[f'bn{l}_var'],dtype=np.float64)+1e-5)
    b=(np.asarray(W[f'conv{l}_b'],dtype=np.float64)-W[f'bn{l}_mean'])*s+W[f'bn{l}_beta']
    f=w.reshape(w.shape[0],-1)*s[:,None]
    v=svdvals(f)
    print(l, "folded weight norms",np.quantile(np.linalg.norm(f,axis=1),[0,.1,.5,.9,1]),
          "folded biases",np.quantile(b,[0,.1,.5,.9,1]),
          "sv first",v[:8],"energy ranks",
          [int(np.searchsorted(np.cumsum(v*v)/np.sum(v*v),t)+1) for t in [.9,.95,.99,.999]])
s=np.asarray(W['bn6_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W['bn6_var'],dtype=np.float64)+1e-5)
F=np.asarray(W['conv6_w'],dtype=np.float64).reshape(128,-1)*s[:,None]
b=(np.asarray(W['conv6_b'],dtype=np.float64)-W['bn6_mean'])*s+W['bn6_beta']
A=np.asarray(W['fc1_w'],dtype=np.float64)
for name,M in [('F',F),('F_bias',np.c_[F,b]),('fc1',A),('fc2',W['fc2_w'])]:
    v=svdvals(M)
    print(name,"singular values",np.round(v,5))
N=F/np.linalg.norm(F,axis=1)[:,None]
corr=N@N.T
np.fill_diagonal(corr,-1)
print("Max positive filter cosine per row",np.quantile(corr.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column norms",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
np.savez('/work/source_weights.npz',**{k:np.array(v) for k,v in W.items()})
np.savez('/work/folded6.npz',F=F,b=b,A=A,a=np.asarray(W['fc1_b'],dtype=np.float64))
