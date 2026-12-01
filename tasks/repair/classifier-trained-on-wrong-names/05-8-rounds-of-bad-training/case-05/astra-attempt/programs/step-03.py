# WHY: Measure class-contrast structure and possible low-rank head drift using weights only.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
bad=np.array([0,1,2,3,4,5,7,8,9]); good=np.array([6,10,11])
groups=[[0,3,7,6],[4,8,9,10],[1,2,5,11]]
m=B[bad].mean(0); t=B[good].mean(0)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("Bad mean in fc1 left singular basis:", (U.T@m)[:16])
print("Good mean in fc1 left singular basis:", (U.T@t)[:16])
print("B on first 12 fc1 left singular directions:\n",B@U[:,:12])
for g in groups:
    X=B[g]-B[g].mean(0)
    print("group",g,"centered norms",np.linalg.norm(X,axis=1))
    print("within-group gram:\n",X@X.T)
C=B.copy(); C[bad]-=m; C[good]-=t
print("bad/good centered B Gram:\n",C@C.T)
print("centered B A Gram:\n",(C@A)@(C@A).T)
print("B biases and B row means:\n",np.stack([c,B.mean(1)]))
print("fc1 right first 12 s-vector means:",Vt[:12].mean(1))
print("fc1 left first 12 s-vector means:",U[:,:12].mean(0))
print("fc1 class alignment of row means:",B@A.mean(1))
for j in range(1,7):
    q=np.asarray(W[f"conv{j}_w"]).reshape(W[f"conv{j}_w"].shape[0],-1)
    print("conv",j,"weight singular values top20:",np.linalg.svd(q,compute_uv=False)[:20])
print("fc1 row-mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 col-mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
