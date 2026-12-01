# WHY: Inspect supplied weights, input-domain bounds, and permitted calibration summary statistics.
import numpy as np, os
from scipy.spatial.distance import pdist, squareform
os.makedirs('/work',exist_ok=True)
print(type(W))
print(list(W.keys()))
w=np.array(W['src_W']); b=np.array(W['src_b']); a=np.array(W['src_A']); c=np.array(W['src_c'])
lo=np.array(W['box_lo']); hi=np.array(W['box_hi']); cal=np.array(W['calibration'])
np.savez('/work/source_data.npz',w=w,b=b,a=a,c=c,lo=lo,hi=hi)
mu=cal.mean(axis=0); cov=np.cov(cal,rowvar=False,bias=True)
np.savez('/work/stats.npz',mu=mu,cov=cov)
np.save('/work/calibration.npy',cal)
lb=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
ub=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
z=np.column_stack([w,b]); zn=np.linalg.norm(z,axis=1); un=z/zn[:,None]
dist=squareform(pdist(un)); np.fill_diagonal(dist,np.inf)
print('input box',lo.min(),lo.max(),hi.min(),hi.max())
print('norm quantiles W,b,A:',*[np.quantile(t,[0,.1,.25,.5,.75,.9,1]) for t in [np.linalg.norm(w,axis=1),abs(b),np.linalg.norm(a,axis=0)]])
print('box always active',np.flatnonzero(lb>=0),'inactive',np.flatnonzero(ub<=0))
print('nearest normalized augmented row distance quantiles',np.quantile(dist.min(axis=1),[0,.1,.25,.5,.6,.7,.8,.9,1]))
print('nearest pairs under .12')
for i in range(128):
    j=dist[i].argmin()
    if i<j and dist[i,j]<.12:
        print(i,j,round(dist[i,j],6),'norms',np.round(zn[[i,j]],4),'outnorm',np.round(np.linalg.norm(a[:,[i,j]],axis=0),4))
print('AW singular values',np.linalg.svd(a@w,compute_uv=False))
print('cov eigenvalue quantiles',np.quantile(np.linalg.eigvalsh(cov),[0,.25,.5,.75,.9,1]))
print('bias c',c)
