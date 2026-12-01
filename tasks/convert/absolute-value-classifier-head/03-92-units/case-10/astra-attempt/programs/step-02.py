# WHY: Identify weight-space splitting/cancellation and projection moments using only weights, box bounds, and supplied mean/covariance.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/source_arrays.npz'); S=z['S']; b=z['b']; A=z['A']; lo=z['lo']; hi=z['hi']
st=np.load('/work/statistics.npz'); mu=st['mu']; cov=st['cov']
U=np.column_stack((S,b)); r=np.linalg.norm(U,axis=1); T=U/r[:,None]; B=A*r[None,:]
sim=T@T.T
_,lab=connected_components(np.abs(sim)>.999, directed=False)
groups=[np.where(lab==k)[0] for k in range(lab.max()+1)]
print("group sizes",np.unique([len(g) for g in groups],return_counts=True))
for g in groups:
    if len(g)>1:
        print("pair",g,"sign",np.sign(sim[g[0],g[1]]),
              "Bnorm",np.linalg.norm(B[:,g],axis=0),
              "Bcos",B[:,g[0]]@B[:,g[1]]/(np.linalg.norm(B[:,g[0]])*np.linalg.norm(B[:,g[1]])),
              "Bsum",np.linalg.norm(B[:,g].sum(axis=1)))
m=S@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',S,cov,S))
bl=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
bh=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("singletons: idx, Wnorm, b, A_norm, moment mean, sd, mean/sd, interval")
single=np.concatenate([g for g in groups if len(g)==1])
for i in sorted(single, key=lambda i: -abs(m[i]/sd[i])):
    print(int(i), *(round(float(v),6) for v in
          [np.linalg.norm(S[i]),b[i],np.linalg.norm(A[:,i]),m[i],sd[i],m[i]/sd[i],bl[i],bh[i]]))
print("linear singular values",np.linalg.svd(A@S/2,compute_uv=False))
np.savez('/work/group_analysis.npz',labels=lab,r=r,T=T,B=B,m=m,sd=sd,bl=bl,bh=bh)
