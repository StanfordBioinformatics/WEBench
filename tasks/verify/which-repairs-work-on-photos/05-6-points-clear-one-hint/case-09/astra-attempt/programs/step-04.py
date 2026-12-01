# WHY: Analyze weight-space alignment and scaling structure; no inputs or activations are evaluated.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
for name,X in [("A",A),("B",B)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"singular values",s[:16])
    print(name,"rowmean quantiles",np.quantile(X[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
    print(name,"bias quantiles",np.quantile(X[:,128],[0,.1,.25,.5,.75,.9,1]))
for j in range(10):
    print("\ncandidate",j)
    for k,X,D in [(1,A,D1[j]),(2,B,D2[j])]:
        u,s,v=np.linalg.svd(D,full_matrices=False)
        av=X@v[0]
        print("layer",k,"edit/source cos",np.vdot(X,D)/np.linalg.norm(X)/np.linalg.norm(D),
              "rank1 u vs source@v",np.dot(av,u[:,0])/np.linalg.norm(av),
              "rank1 v constant cos",v[0,:128].sum()/np.sqrt(128),
              "rightvector range",np.min(v[0,:128]),np.max(v[0,:128]),
              "bias component",v[0,128])
    Y=A+D1[j]
    scales=np.sum(Y*A,axis=1)/np.sum(A*A,axis=1)
    rowerr=np.linalg.norm(Y-scales[:,None]*A)/np.linalg.norm(Y)
    print("fc1 diagonal scaling residual",rowerr,"scales quantiles",np.quantile(scales,[0,.25,.5,.75,1]))
    mean=Y[:,:128].mean(1)
    print("fc1 means quantiles",np.quantile(mean,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 #positive mean",np.sum(mean>0))
print("\nRelative scalar relationships (row-layer correction factors)")
for i,j in [(0,8),(3,7),(3,6),(5,1),(9,0)]:
    for k,Ds in [(1,D1),(2,D2)]:
        a,b=Ds[i],Ds[j]
        c=np.vdot(a,b)/np.vdot(a,a)
        print(i,j,k,"factor",c,"relative residual",np.linalg.norm(b-c*a)/np.linalg.norm(b))
