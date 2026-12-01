# WHY: Identify exact algebraic relationships among repairs, without outputs or activations.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for i,j in [(0,5),(1,3),(2,6),(4,9),(7,8)]:
    print("\nPAIR",i,j)
    for name,ds in [("D1",D1),("D2",D2)]:
        scale=np.vdot(ds[j],ds[i])/np.vdot(ds[j],ds[j])
        err=ds[i]-scale*ds[j]
        print(name, "scale",scale,"residual",np.linalg.norm(err),
              "residual sv",np.linalg.svd(err,compute_uv=False)[:6])
    print("bias difference",D2[i,:,-1]-D2[j,:,-1])
    X,Y=B+D2[i],B+D2[j]
    costs=np.linalg.norm(X[:,None,:]-Y[None,:,:],axis=-1)
    rows,cols=linear_sum_assignment(costs)
    print("best row matching",cols,"distances",costs[rows,cols])
    print("same-row weight differences",np.linalg.norm(X[:,:-1]-Y[:,:-1],axis=1))
print("\nDistances between reconstructed heads (fc2 centered over output classes):")
for k,base,ds in [(1,A,D1),(2,B,D2)]:
    X=base[None,:,:]+ds
    if k==2: X=X-X.mean(axis=1,keepdims=True)
    print("Layer",k)
    print(np.linalg.norm(X[:,None,:,:]-X[None,:,:,:],axis=(2,3)))
for j in [0,3,5]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]; u=u[:,0]
    print("\nD1",j,"rank-1 left stats min/max/mean/std",u.min(),u.max(),u.mean(),u.std())
    print("right stats min/max/mean/std",v.min(),v.max(),v.mean(),v.std(), "bias",v[-1])
    print("cosine right with ones",v[:-1].sum()/np.sqrt(128)/np.linalg.norm(v[:-1]))
    print("cosine left with fc1 row means",u@A[:,:-1].mean(axis=1)/np.linalg.norm(A[:,:-1].mean(axis=1)))
