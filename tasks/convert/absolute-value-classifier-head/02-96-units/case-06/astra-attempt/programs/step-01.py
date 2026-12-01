# WHY: Inspect weight-only redundancy, domain bounds, and permitted data summary statistics.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W), list(W.keys()))
ww=np.asarray(W['src_W']); b=np.asarray(W['src_b']); a=np.asarray(W['src_A'])
lo=np.asarray(W['box_lo']); hi=np.asarray(W['box_hi'])
cal=np.asarray(W['calibration'])
mu=cal.mean(axis=0)
cov=np.cov(cal,rowvar=False,bias=True)
np.savez('/work/summary.npz',mu=mu,cov=cov)
u=np.column_stack([ww,b]); norm=np.linalg.norm(u,axis=1); un=u/norm[:,None]
an=np.linalg.norm(a,axis=0); strength=an*norm
dist=np.sqrt(np.maximum(0,2-2*np.abs(un@un.T))); np.fill_diagonal(dist,np.inf)
mn=np.maximum(ww,0)@lo+np.minimum(ww,0)@hi+b
mx=np.maximum(ww,0)@hi+np.minimum(ww,0)@lo+b
print('Shapes',ww.shape,a.shape,'cal mean norm',np.linalg.norm(mu),'cov trace',np.trace(cov))
print('Source parameter ranges',[(k,float(np.min(W[k])),float(np.max(W[k]))) for k in ['src_W','src_b','src_A','src_c']])
print('Always active',np.where(mn>=0)[0].tolist(),'always inactive',np.where(mx<=0)[0].tolist())
print('Unit i | input norm | output norm | product | nearest i | abs-normalized distance | orientation')
for i in range(128):
    j=np.argmin(dist[i])
    print(i,*(f'{x:.5g}' for x in [norm[i],an[i],strength[i]]),j,f'{dist[i,j]:.5g}',int(np.sign(un[i]@un[j])))
np.savez('/work/weight_inspection.npz',u=u,norm=norm,un=un,strength=strength,dist=dist,mn=mn,mx=mx)
