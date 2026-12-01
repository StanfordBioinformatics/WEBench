# WHY: Analyze low-rank edit directions and their alignment with source weights.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
Z=np.load("/work/heads.npz")
H1,H2,D1,D2=[Z[k] for k in ("H1","H2","D1","D2")]
us,ss,vs=np.linalg.svd(H1,full_matrices=False)
print("Source H1 spectrum",ss[:20])
print("H1 statistics weight/bias",np.mean(H1[:,:-1]),np.std(H1[:,:-1]),np.min(H1),np.max(H1),
      np.mean(H1[:,-1]),np.std(H1[:,-1]))
print("Source H2 row means",H2[:,:-1].mean(axis=1))
print("Source H2 row cosine matrix\n",H2@H2.T/np.linalg.norm(H2,axis=1)[:,None]/np.linalg.norm(H2,axis=1)[None,:])
for j in range(10):
    A=H1+D1[j]; B=H2+D2[j]
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:-1].sum()<0: u[:,0]*=-1; v[0]*=-1
    print("\nCAND",j)
    print("D1 leading u statistics min/max/mean/std/positive:",np.min(u[:,0]),np.max(u[:,0]),np.mean(u[:,0]),np.std(u[:,0]),np.mean(u[:,0]>0))
    print("D1 leading v statistics min/max/mean/std/positive,bias:",np.min(v[0,:-1]),np.max(v[0,:-1]),np.mean(v[0,:-1]),np.std(v[0,:-1]),np.mean(v[0,:-1]>0),v[0,-1])
    print("u alignment source left singulars",u[:,0]@us[:,:8])
    print("v alignment source right singulars",v[0]@vs[:8].T)
    print("u dot H1v",u[:,0]@H1@v[0])
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
    print("H2 row means",B[:,:-1].mean(axis=1))
    print("H2 row norms",np.linalg.norm(B,axis=1))
    print("D2 row sums",D2[j][:,:-1].sum(axis=1))
    print("A bias mean/std", A[:,-1].mean(), A[:,-1].std())
