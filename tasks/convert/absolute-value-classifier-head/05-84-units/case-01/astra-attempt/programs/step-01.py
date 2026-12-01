# WHY: Inspect source weights, certified box bounds, and calibration summary statistics.
import numpy as np, os
print(type(W), list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_arrays.npz', **{k:np.asarray(v) for k,v in W.items()})
w,b,a,c = [np.asarray(W[k]) for k in ('src_W','src_b','src_A','src_c')]
lo,hi,x = [np.asarray(W[k]) for k in ('box_lo','box_hi','calibration')]
mu=x.mean(axis=0)
cov=np.cov(x,rowvar=False,bias=True)
np.savez('/work/moments.npz',mu=mu,cov=cov)
mid=(lo+hi)/2; rad=(hi-lo)/2
lb=w@mid+b-np.abs(w)@rad; ub=w@mid+b+np.abs(w)@rad
bn=w@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w))
print('Ranges of arrays')
for k,v in W.items(): print(k, np.asarray(v).shape, np.min(v), np.max(v))
print('Box-stable active',np.flatnonzero(lb>=0),'inactive',np.flatnonzero(ub<=0))
print('Norm quantiles W',np.quantile(np.linalg.norm(w,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('Norm quantiles A',np.quantile(np.linalg.norm(a,axis=0),[0,.1,.25,.5,.75,.9,1]))
print('mean/std quantiles',np.quantile(bn/np.maximum(sd,1e-30),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('Cov eigvals',np.linalg.eigvalsh(cov)[::-1][:40])
# Homogeneous weight geometry, not hidden activations.
t=np.column_stack([w,b])
u=t/np.linalg.norm(t,axis=1)[:,None]
corr=u@u.T
np.fill_diagonal(corr,0)
near=np.max(np.abs(corr),axis=1)
print('nearest |cos| quantiles',np.quantile(near,[0,.1,.25,.5,.75,.9,1]))
inds=np.argsort(-np.abs(corr.ravel()))
pairs=[]
for idx in inds:
    i,j=divmod(int(idx),128)
    if i<j and len(pairs)<75:pairs.append((i,j,float(corr[i,j])))
print('Closest pairs',pairs)
np.savez('/work/inspection.npz',lb=lb,ub=ub,mean=bn,sd=sd)
