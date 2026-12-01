# WHY: Analyze only incoming/outgoing weight geometry and weight-space clustering; no network inputs or activations are computed.
import numpy as np
from scipy.cluster.vq import kmeans2
w=np.load('/work/source_weights.npz')
s=w['bn6_gamma']/np.sqrt(w['bn6_var']+1e-5)
V=(w['conv6_w']*s[:,None,None,None]).reshape(128,-1).astype(float)
b=((w['conv6_b']-w['bn6_mean'])*s+w['bn6_beta']).astype(float)
F=w['fc1_w'].astype(float)
G=w['fc2_w'].astype(float)
vn=np.linalg.norm(V,axis=1)
fn=np.linalg.norm(F,axis=0)
C=V@V.T/np.outer(vn,vn)
D=F.T@F/np.outer(fn,fn)
mask=np.triu(np.ones((128,128),bool),1)
print('filter/fc cos correlation',np.corrcoef(C[mask],D[mask])[0,1])
print('incoming/outgoing cos quantiles',np.quantile(C[mask],[0,.1,.5,.9,.99,1]),np.quantile(D[mask],[0,.1,.5,.9,.99,1]))
print('fc1 positive fraction',np.mean(F>0),'mean',F.mean(),'col norms',np.quantile(fn,[0,.25,.5,.75,1]))
print('fc1 colsum',np.quantile(F.sum(0),[0,.25,.5,.75,1]))
print('fc2 rowsum',np.quantile(G.sum(1),[0,.25,.5,.75,1]))
for name,M in [('V',V),('F',F),('FV',F@V),('GFV',G@F@V)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'energy at 4,8,12,16,24,32:',[round(np.sum(sv[:k]**2)/np.sum(sv**2),5) for k in [4,8,12,16,24,32]])
    print(name,'svfirst',np.round(sv[:20],4))
# Spherical k-means under several incoming/outgoing weight metrics.
for outgoing_weight in [0,0.25,1,4]:
    X=np.concatenate([V/vn[:,None],np.sqrt(outgoing_weight)*F.T/fn[:,None]],axis=1)
    best=None
    for seed in range(20):
        center,lab=kmeans2(X,16,minit='++',iter=60,seed=seed)
        err=np.sum((X-center[lab])**2)
        if best is None or err<best[0]:best=(err,center,lab)
    err,center,lab=best
    centerV=np.stack([np.mean(V[lab==i]/vn[lab==i,None],axis=0) for i in range(16)])
    centerV/=np.linalg.norm(centerV,axis=1,keepdims=True)
    aligned=np.sum(V/vn[:,None]*centerV[lab],axis=1)
    print('cluster',outgoing_weight,'error',err,'sizes',np.bincount(lab),'incoming cos',np.round(np.quantile(aligned,[0,.1,.5,.9,1]),4))
    if outgoing_weight==1:
        print('cluster channels',[np.flatnonzero(lab==i).tolist() for i in range(16)])
np.savez('/work/weight_geometry.npz',V=V,b=b,F=F,G=G,vn=vn,fn=fn)
