# WHY: Identify weight-based redundancy and certify activation signs with box bounds.
import numpy as np
from scipy.sparse.csgraph import connected_components
s=np.load("/work/source_arrays.npz")
W0=s["src_W"]; b=s["src_b"]; A=s["src_A"]
lo=s["box_lo"]; hi=s["box_hi"]
U=np.column_stack((W0,b)); r=np.linalg.norm(U,axis=1); T=U/r[:,None]
G=T@T.T
n,labels=connected_components((np.abs(G)>.999).astype(int),directed=False)
lower=b+np.maximum(W0,0)@lo+np.minimum(W0,0)@hi
upper=b+np.maximum(W0,0)@hi+np.minimum(W0,0)@lo
mu=s["calibration"].mean(axis=0)
cov=np.cov(s["calibration"],rowvar=False,bias=True)
zmean=W0@mu+b
zstd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",W0,cov,W0)))
print("Number of unoriented groups:",n)
print("MULTIPLE GROUPS: indices / input cos / outgoing cos / summed abs coefficient norm")
for k in range(n):
    ids=np.flatnonzero(labels==k)
    if len(ids)>1:
        B=A[:,ids]*r[ids]
        print(ids.tolist(), "cos",G[ids[0],ids[1]],
              "outcos", float(B[:,0]@B[:,1]/np.linalg.norm(B[:,0])/np.linalg.norm(B[:,1])),
              "abs-sum",np.linalg.norm(B.sum(axis=1)),
              "means",zmean[ids],"stds",zstd[ids])
print("ALL UNIT BOUNDS AND SUMMARY MOMENTS: id / b / lower / upper / mean / std")
for i in range(128):
    print(i,*[round(float(x),6) for x in (b[i],lower[i],upper[i],zmean[i],zstd[i])])
print("source affine singular values",np.linalg.svd(A@W0/2,compute_uv=False))
np.savez("/work/geometry.npz",labels=labels,mu=mu,cov=cov,lower=lower,upper=upper)
