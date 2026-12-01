# WHY: Measure row/column structure and cross-layer weight alignment to identify plausible fine-tuning drift.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
groups=[[0,1,6,5],[2,7,8,10],[3,4,9,11]]
lost=np.array([0,1,2,3,4,6,7,8,9]); kept=np.array([5,10,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row stats: mean std min q10 median q90 max bias")
for j in range(12):
    print(j, np.r_[B[j].mean(), B[j].std(),np.quantile(B[j],[0,.1,.5,.9,1]),c[j]])
print("fc2 column mean distribution (lost,kept,all)")
for ids in [lost,kept,np.arange(12)]:
    m=B[ids].mean(0)
    print(np.quantile(m,[0,.1,.25,.5,.75,.9,1]), "norm",np.linalg.norm(m))
print("fc2 column sum, fc1 column row sum correlations")
stats=np.array([B[lost].mean(0),B[kept].mean(0),B.mean(0),np.linalg.norm(B,axis=0),
               A.sum(1), np.linalg.norm(A,axis=1), b, np.max(A,axis=1),np.min(A,axis=1)])
print(np.corrcoef(stats))
print("hidden columns sorted on lost mean: i, fc1 sum/norm/bias, fc2 weights")
for i in np.argsort(B[lost].mean(0)):
    print(i, np.round([A[i].sum(),np.linalg.norm(A[i]),b[i]],3),np.round(B[:,i],3))
print("cross group contrasts")
C=np.zeros((12,12))
for g in groups:
    C[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
print("within-group singulars",np.linalg.svd(C@B,compute_uv=False))
print("within-group row norms",np.linalg.norm(C@B,axis=1))
print("lost within-group differences norms")
for g in groups:
    bg=B[g]
    print(g, np.linalg.norm(bg[:3]-bg[:3].mean(0),axis=1),
          "target vs lost mean",np.linalg.norm(bg[3]-bg[:3].mean(0)))
print("fc1 left singular vectors: correlation with output rows")
u,s,v=np.linalg.svd(A,full_matrices=False)
print((B@u[:,:12])/np.linalg.norm(B,axis=1,keepdims=True))
