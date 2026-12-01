# WHY: Measure weight-only channel geometry and BN statistics for a merging design.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
S=np.load("/work/source_weights.npz")
F=np.load("/work/folded6.npz")
V=F["w"].reshape(128,-1)
A=S["fc1_w"].astype(float)
for l in [5,6]:
    for suffix in ["gamma","beta","mean","var"]:
        z=S[f"bn{l}_{suffix}"]
        print(f"bn{l}_{suffix}", np.round(np.quantile(z,[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 bias",np.quantile(S["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("BN6 beta/gamma",np.quantile(S["bn6_beta"]/np.abs(S["bn6_gamma"]),[0,.1,.25,.5,.75,.9,1]))
Nv=V/np.linalg.norm(V,axis=1)[:,None]
Na=A/np.linalg.norm(A,axis=0)[None,:]
cv=Nv@Nv.T; ca=Na.T@Na
ix=np.triu_indices(128,1)
print("correlation of incoming/outgoing cosines",np.corrcoef(cv[ix],ca[ix])[0,1])
for t in [.3,.4,.5,.6,.7]:
    m=cv[ix]>t
    print("incoming >",t,"count",m.sum(),"outgoing mean",ca[ix][m].mean() if m.any() else None)
print("nearest opposite incoming",np.quantile(cv.min(1),[0,.1,.5,.9,1]))
for matname,mat in [("fc1*conv6",A@V),("conv6",V),("fc1",A)]:
    sv=np.linalg.svd(mat,compute_uv=False)
    print(matname, "energy at ranks",[(k,round((sv[:k]**2).sum()/(sv**2).sum(),4)) for k in [10,14,20,28,40,64]])
Z=linkage(Nv,method="ward")
labels=fcluster(Z,28,criterion="maxclust")-1
print("cluster sizes",np.bincount(labels))
for k in range(28):
    inds=np.flatnonzero(labels==k)
    print("cluster",k,"ids",inds,"mean in/out cosine",
          np.round([cv[np.ix_(inds,inds)].mean(),ca[np.ix_(inds,inds)].mean()],3))
np.save("/work/initial_clusters.npy",labels)
