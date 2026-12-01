# WHY: Estimate group-level trends between weight tensors and summarize the frozen-layer discrepancy.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
groups={"removed":[0,4,5,6,8,11],"targets":[3,9],"unaffected":[1,2,7,10]}
m=A.mean(1)
X=np.c_[np.ones(128),m]
for name,inds in groups.items():
    y=B[inds].mean(0)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"intercept/slope",coef,"residual std",np.std(y-X@coef),"bias mean",np.asarray(W["fc2_b"])[inds].mean())
print("per output slope/intercept",np.linalg.lstsq(X,B.T,rcond=None)[0].T)
u,s,v=np.linalg.svd(A,full_matrices=False)
r=B[groups["targets"]].mean(0)-B[groups["removed"]].mean(0)
rp=r@(np.eye(128)-u[:,:10]@u[:,:10].T)
for lo,hi in [(-1,-.015),(-.015,-.005),(-.005,.005),(.005,.015),(.015,1)]:
    idx=(m>=lo)&(m<hi)
    print("rowmean bin",lo,hi,"count",idx.sum(),"r",r[idx].mean(),"rperp",rp[idx].mean(),
          "Bgroup",[(name,B[inds][:,idx].mean()) for name,inds in groups.items()])
# Polar weight-Gram repair within the leading frozen-layer subspace, as a diagnostic.
cu,cs,_=np.linalg.svd(C,full_matrices=False)
for k in [6,8,10,12]:
    V=cu[:,:k]; K=A@V
    ee,ev=np.linalg.eigh(K.T@K)
    polar=K@(ev@np.diag(1/np.sqrt(ee))@ev.T)
    # Estimate signal scale using the median ratio of individual weight energies.
    desired=cs[:k]**2
    scale=np.median((np.diag(K.T@K)-1/3)/np.maximum(desired-.25,.1))
    targetdiag=np.sqrt(np.maximum(1/3+scale*(desired-.25),.1))
    repaired=polar*targetdiag
    delta=(repaired-K)@V.T
    print("Gram-polar",k,"scale",scale,"delta norm",np.linalg.norm(delta),
          "delta rowmean mean/std",delta.mean(),delta.mean(1).std(),
          "delta vs r corr",np.corrcoef(delta.mean(1),r)[0,1])
