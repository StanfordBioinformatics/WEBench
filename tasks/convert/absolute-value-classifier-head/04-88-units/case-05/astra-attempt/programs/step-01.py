# WHY: Inspect tensor metadata, weight geometry, and certified box-wide preactivation bounds; no network is evaluated.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, 'range', float(a.min()), float(a.max()))
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W})
w,b,a,c,lo,hi=[np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
z=np.c_[w,b]
norm=np.linalg.norm(z,axis=1)
unit=z/norm[:,None]
sim=unit@unit.T
np.fill_diagonal(sim,0)
bounds_lo=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
bounds_hi=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
print('aug norms', np.round(np.quantile(norm,[0,.1,.25,.5,.75,.9,1]),6))
print('out norms', np.round(np.quantile(np.linalg.norm(a,axis=0),[0,.1,.25,.5,.75,.9,1]),6))
print('signed nearest cosine',np.quantile(sim.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('abs nearest cosine',np.quantile(np.abs(sim).max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('box always active',np.where(bounds_lo>=0)[0])
print('box always inactive',np.where(bounds_hi<=0)[0])
print('bounds ranges',np.quantile(bounds_lo,[0,.25,.5,.75,1]),np.quantile(bounds_hi,[0,.25,.5,.75,1]))
pairs=[(i,j,sim[i,j]) for i in range(128) for j in range(i) if abs(sim[i,j])>.97]
print('aligned pairs', sorted(pairs,key=lambda p:-abs(p[2])))
print('singular values A',np.linalg.svd(a,compute_uv=False))
print('singular values A W',np.linalg.svd(a@w,compute_uv=False))
