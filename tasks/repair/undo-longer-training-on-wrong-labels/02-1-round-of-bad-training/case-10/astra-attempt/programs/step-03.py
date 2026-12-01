# WHY: Analyze weight distributions and relabelling-aligned low-rank components; no network evaluations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; ab=W["fc1_b"]
M=W["mislabel_matrix"]; D=np.eye(12)-M.T
active=np.linalg.norm(B-B.mean(0),axis=0)>.22
print("active weight-signature count",active.sum())
print("B quantiles on active columns at .05,.1,.25,.5,.65,.75,.85,.9,.95:")
print(np.array([np.quantile(row[active],[.05,.1,.25,.5,.65,.75,.85,.9,.95]) for row in B]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("Right SV overlap with normalized constant direction:",v[:16].sum(1)/np.sqrt(128))
print("B row regression coefficients for A row mean (all, active):")
for ix in [np.ones(128,dtype=bool),active]:
    X=np.c_[np.ones(ix.sum()),B[:,ix].T]
    y=A.mean(1)[ix]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print("coef",coef,"R2",1-np.var(y-X@coef)/np.var(y))
print("Target-removed contrasts")
qcat=B[1]-B[[0,4,7]].mean(0)
qdog=B[9]-B[[5,6,11]].mean(0)
for ix in [np.ones(128,dtype=bool),active]:
    X=np.c_[np.ones(ix.sum()),qcat[ix],qdog[ix],(B[1]+B[[0,4,7]].sum(0))[ix],(B[9]+B[[5,6,11]].sum(0))[ix]]
    y=A.mean(1)[ix]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print("coef",coef,"R2",1-np.var(y-X@coef)/np.var(y),"std",np.std(y-X@coef))
print("B row norm, positive portion norms, count >.02 / >.05 / >.08")
for j in range(12):
    print(j,np.linalg.norm(B[j]),np.linalg.norm(np.maximum(B[j],0)),[(B[j,active]>t).sum() for t in [.02,.05,.08]])
C=W["conv6_w"].reshape(128,-1)
print("conv6 row norm quantiles",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.5,.9,1]))
for name,K in [("full",C@C.T),("spatial_sum",W["conv6_w"].sum((2,3))@W["conv6_w"].sum((2,3)).T)]:
    ew,ev=np.linalg.eigh(K); ev=ev[:,::-1]; ew=ew[::-1]
    print(name,"eigs",ew[:15],"ones overlap",ev[:,:15].sum(0)/np.sqrt(128))
    print("A energy per mode",np.sum((A@ev[:,:15])**2,axis=0))
    print("top A right vector overlap C eigenvectors")
    print(np.round(v[:8]@ev[:,:10],3))
