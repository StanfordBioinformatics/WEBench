# WHY: Compare weight-derived cohort means and head directions, without evaluating any network.
import numpy as np
d=np.load("/work/head_stats.npz")
A,a,B,b,M=[d[k] for k in ["A","a","B","b","M"]]
lost=np.flatnonzero(M.sum(axis=1)>0)
keep=np.flatnonzero(M.sum(axis=0)>0)
rm=A.mean(axis=1)
Ac=A-rm[:,None]
mL=B[lost].mean(axis=0)
mK=B[keep].mean(axis=0)
mAll=B.mean(axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("lost/kept",lost,keep)
for name,v in [("lost mean",mL),("kept mean",mK),("all mean",mAll),("lost-kept",mL-mK)]:
    print(name,"mean",v.mean(),"std",v.std(),"norm",np.linalg.norm(v),
          "corr with fc1 rowmeans",np.corrcoef(v,rm)[0,1],
          "corr with fc1 bias",np.corrcoef(v,a)[0,1])
print("correlation lost/kept column mean",np.corrcoef(mL,mK)[0,1])
print("fc2 rowcenter cosines")
Bc=B-B.mean(axis=1)[:,None]
print(Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
print("fc2 rowcenter dot shared mean",Bc@(mAll-mAll.mean()))
print("fc1 means projected onto output row span:")
for label,X in [("fc2",B),("centered fc2",Bc),("fc2 with ones",np.vstack([B,np.ones(128)]))]:
    pred=X.T@np.linalg.lstsq(X.T,rm,rcond=None)[0]
    print(label,"fraction norm squared",np.linalg.norm(pred)**2/np.linalg.norm(rm)**2,
          "residual sd",np.std(rm-pred))
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("fc1 mean projections on Ac left singular directions",u[:,:16].T@rm)
print("fc1 rowmean norm",np.linalg.norm(rm))
print("fc1 neuron table: index, rowmean, bias, row-centered norm, lost-B-mean, kept-B-mean")
print(np.column_stack([np.arange(128),rm,a,np.linalg.norm(Ac,axis=1),mL,mK]))
print("fc2 per-group means")
for k in keep:
    ids=np.r_[np.flatnonzero(M[:,k]>0),k]
    print(k, ids, "rowmeans", B[ids].mean(axis=1), "group centroid mean/std",
          B[ids].mean(), B[ids].mean(axis=0).std())
