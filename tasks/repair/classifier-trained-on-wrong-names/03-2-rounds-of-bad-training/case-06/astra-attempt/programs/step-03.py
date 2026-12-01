# WHY: Measure weight-only correlations and singular directions to distinguish shared fault shifts from class-specific structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=190)
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); c=np.asarray(W['fc2_b'])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
lost=np.array([0,1,2,4,5,6,8,10,11]); kept=np.array([3,7,9])
q=B[kept].mean(0)-B[lost].mean(0)
rowmean=A.mean(1); rownorm=np.linalg.norm(A,axis=1)
print("fc1 row means quantiles", np.quantile(rowmean,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms quantiles", np.quantile(rownorm,[0,.1,.25,.5,.75,.9,1]))
print("q range and norm", q.min(),q.max(),np.linalg.norm(q))
print("correlations (A rowmean, A rownorm, A bias, B column mean, q)")
print(np.corrcoef(np.array([rowmean,rownorm,b,B.mean(0),q])))
print("hidden-unit stats: index, A mean, A norm, A bias, B lost mean, B kept mean, q")
for j in np.argsort(rowmean):
    print(j, *np.round([rowmean[j],rownorm[j],b[j],B[lost,j].mean(),B[kept,j].mean(),q[j]],4))
print("per-group destination-minus-other mean vector stats")
D=[]
for gr,k in zip(groups,kept):
    other=[i for i in gr if i!=k]
    d=B[k]-B[other].mean(0); D.append(d)
    print(gr, "mean/std",d.mean(),d.std(),"dot A mean",d@rowmean,
          "cosine q",d@q/np.linalg.norm(d)/np.linalg.norm(q))
D=np.array(D)
print("D inner products",D@D.T)
print("B A row means", (B@A).mean(1))
print("B A row norms",np.linalg.norm(B@A,axis=1))
print("B dot A-rowmean",B@rowmean)
print("B dot fc1_b",B@b)
print("B dot q", B@q)
print("A top-left singular vectors projections of q and B")
u,s,v=np.linalg.svd(A,full_matrices=False)
print("singular values",s[:16])
print("q projections", u[:,:16].T@q)
print("B projections\n",B@u[:,:12])
np.savez('/work/head_geometry.npz', D=D,q=q)
