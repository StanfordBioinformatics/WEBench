# WHY: Inspect weight geometry, domain bounds, and supplied-data summary statistics without evaluating a network on any input.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W.keys()})
S=np.load('/work/source_arrays.npz')
w,b,a,c=[S[k] for k in ('src_W','src_b','src_A','src_c')]
lo,hi=S['box_lo'],S['box_hi']
Z=np.c_[w,b]
zn=np.linalg.norm(Z,axis=1)
an=np.linalg.norm(a,axis=0)
print('bias range',b.min(),b.max(),'c',c)
print('input norms quantiles',np.quantile(zn,[0,.1,.25,.5,.75,.9,1]))
print('output norms quantiles',np.quantile(an,[0,.1,.25,.5,.75,.9,1]))
print('sv A',np.linalg.svd(a,compute_uv=False))
print('sv A W',np.linalg.svd(a@w,compute_uv=False))
print('sv Z',np.linalg.svd(Z,compute_uv=False))
G=Z@Z.T/zn[:,None]/zn[None,:]
np.fill_diagonal(G,0)
idx=np.argmax(np.abs(G),axis=1)
print('nearest abs cosine quantiles',np.quantile(np.max(abs(G),axis=1),[0,.1,.25,.5,.75,.9,1]))
print('pairs with abs cosine > .98')
for i in range(128):
    j=idx[i]
    if j>i and abs(G[i,j])>.98:
        print(i,j,'cos',G[i,j],'zn',zn[i],zn[j],'an',an[i],an[j],
              'outcos',a[:,i]@a[:,j]/an[i]/an[j])
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
print('always positive',np.where(lower>=0)[0])
print('always negative',np.where(upper<=0)[0])
cal=S['calibration']
mu=cal.mean(axis=0)
cov=np.cov(cal,rowvar=False,bias=True)
np.savez('/work/stats.npz',mu=mu,cov=cov)
print('feature mean,sd ranges',mu.min(),mu.max(),np.sqrt(np.diag(cov)).min(),np.sqrt(np.diag(cov)).max())
print('cov sv',np.linalg.eigvalsh(cov)[::-1][:25])
