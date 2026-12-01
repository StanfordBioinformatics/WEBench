# WHY: Quantify how candidate algebraic corrections affect weight structure and estimate fault-versus-signal scale.
import numpy as np
d=np.load("/work/head_stats.npz")
A,a,B,b,M=[d[k] for k in ["A","a","B","b","M"]]
L=np.flatnonzero(M.sum(axis=1)>0); K=np.flatnonzero(M.sum(axis=0)>0)
Bc=B-B.mean(axis=1,keepdims=True)
mL=Bc[L].mean(axis=0); mK=Bc[K].mean(axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
candidates={"row_center":Bc.copy()}
X=Bc.copy(); X[L]-=mL
candidates["lost_mean_removed"]=X
X=Bc.copy(); X[L]-=mL+mK/3
candidates["all_mean_based"]=X
X=Bc.copy(); X[L]-=mL-mK
candidates["cohort_contrast_removed"]=X
X=Bc.copy(); X[L]-=0.8*(mL-mK)
candidates["contrast_80pct"]=X
for name,X in candidates.items():
    norms=np.linalg.norm(X-X.mean(axis=0),axis=1)
    print(name,"gauge-centered norms",norms)
    print(" raw row norms",np.linalg.norm(X,axis=1))
    print(" singular values (class centered)",np.linalg.svd(X-X.mean(axis=0),compute_uv=False))
print("per-column shared nonconstant lost-mean / kept-mean / lost std / kept std")
ids=np.argsort(np.abs(mL))[::-1][:24]
print(np.column_stack([ids,mL[ids],mK[ids], Bc[L].std(axis=0)[ids],Bc[K].std(axis=0)[ids]]))
print("fc2 selected columns",np.column_stack([B[:,j] for j in ids[:8]]))
print("lost bias mean",b[L].mean(),"kept bias mean",b[K].mean())
Ac=A-A.mean(axis=1,keepdims=True)
s=np.linalg.svd(Ac,compute_uv=False)
print("fc1 centered entry variance",np.mean(Ac**2),"rowmean variance",A.mean(axis=1).var(),
      "iid rowmean signal variance estimate",np.mean(Ac**2)/127)
print("fc1 proposed shrink coefficient for removing row means",1-(np.mean(Ac**2)/127)/np.mean(A.mean(axis=1)**2))
print("lost rows SVD",np.linalg.svd(B[L],compute_uv=False))
print("lost rowcenter SVD",np.linalg.svd(Bc[L],compute_uv=False))
u,s,vh=np.linalg.svd(Bc[L],full_matrices=False)
print("normalized common left singular factor",u[:,0]/u[:,0].mean())
print("mean direction alignment to leading factor",np.dot(mL,vh[0])/np.linalg.norm(mL))
print("lost cohort centered entry variance",np.mean((Bc[L]-mL)**2))
print("kept cohort centered entry variance",np.mean((Bc[K]-mK)**2))
