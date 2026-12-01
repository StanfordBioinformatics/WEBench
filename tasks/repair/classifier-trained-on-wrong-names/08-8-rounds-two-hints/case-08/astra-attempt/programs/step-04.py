# WHY: Examine class-group geometry in weights and quantify which shared components may also contain healthy class information.
import numpy as np
d=np.load("/work/head_stats.npz")
A,a,B,b,M=[d[k] for k in ["A","a","B","b","M"]]
L=np.flatnonzero(M.sum(axis=1)>0); K=np.flatnonzero(M.sum(axis=0)>0)
G=[np.flatnonzero(M[:,k]>0) for k in K]
Bc=B-B.mean(axis=1,keepdims=True)
ml=Bc[L].mean(axis=0); mk=Bc[K].mean(axis=0)
D=np.stack([Bc[g].mean(axis=0)-ml for g in G])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("lost group-centroid norms",np.linalg.norm(D,axis=1))
print("recipient dot lost group directions\n",Bc[K]@D.T)
print("recipient mean dot group directions",mk@D.T)
print("lost shared mean dot group directions",ml@D.T)
print("lost group centroid dot group directions\n",np.stack([Bc[g].mean(axis=0) for g in G])@D.T)
print("lost individual dot group directions\n",Bc[L]@D.T)
print("mean group centroid correlation in its group")
for k,g in zip(K,G):
    others=np.r_[g,k]
    X=Bc[others].copy()
    X[:3]-=ml
    print(k,"post-shared-removal cosine\n", X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)))
# Use correlations between different groups' within-group lost-vs-recipient
# contrasts to distinguish shared fault energy from idiosyncratic class contrasts.
C=np.stack([Bc[g].mean(axis=0)-Bc[k] for k,g in zip(K,G)])
print("three cohort contrast Gram\n",C@C.T)
print("cohort contrast means",np.stack([B[g].mean(axis=0)-B[k] for k,g in zip(K,G)]).mean(axis=1))
print("cohort contrast residual covariance eigenvalues",np.linalg.eigvalsh(C@C.T))
print("mean recipient-centered weight variance",np.mean((Bc[K]-mk)**2))
print("lost within-group variance",np.mean(np.stack([Bc[g]-Bc[g].mean(axis=0) for g in G])**2))
print("recipient relation to corresponding lost group, coefficient", np.sum((Bc[K]-mk)*D)/np.sum(D*D))
print("common mean directions and fc1 mean correlations")
for label,v in [("lost",ml),("kept",mk),("contrast",ml-mk)]:
    print(label,np.corrcoef(v,A.mean(axis=1))[0,1])
