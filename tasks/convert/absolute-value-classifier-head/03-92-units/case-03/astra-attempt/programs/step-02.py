# WHY: Identify weight-space redundancy and certify fixed activation signs over the box.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
S=np.load("/work/source_arrays.npz")
w,b,a,c=[S[k] for k in ("src_W","src_b","src_A","src_c")]
lo,hi=S["box_lo"],S["box_hi"]
zl=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
zh=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
wn=np.linalg.norm(w,axis=1)
p=np.column_stack((w,b))
pn=np.linalg.norm(p,axis=1)
u=p/pn[:,None]
dist=np.sqrt(np.maximum(0,2-2*np.clip(u@u.T,-1,1)))
np.fill_diagonal(dist,np.inf)
near=np.argmin(dist,axis=1)
print("always positive",np.where(zl>=0)[0], "always negative",np.where(zh<=0)[0])
print("A singular values",np.linalg.svd(a,compute_uv=False))
print("i wnorm b A_norm low high nearest dist")
for i in range(128):
    print(f"{i:3} {wn[i]:.5f} {b[i]: .5f} {np.linalg.norm(a[:,i]):.5f} {zl[i]: .3f} {zh[i]: .3f} {near[i]:3} {dist[i,near[i]]:.6f}")
z=linkage(u,method="complete")
for t in [.001,.003,.01,.03,.05,.1,.2]:
    labels=fcluster(z,t,criterion="distance")
    groups=[np.where(labels==k)[0].tolist() for k in np.unique(labels)]
    print("threshold",t,"count",len(groups),"multi", [g for g in groups if len(g)>1])
np.savez("/work/weight_analysis.npz",low=zl,high=zh,wn=wn,pn=pn)
