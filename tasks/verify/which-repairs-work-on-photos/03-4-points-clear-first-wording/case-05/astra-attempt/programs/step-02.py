# WHY: Identify shared repair components and possible damage using matrix comparisons only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
base=np.load("/work/base_heads.npz")
A,B=base["A"],base["B"]
H=[np.load(f"/work/head{j}.npz") for j in range(10)]
print("Source A bias norm/range",np.linalg.norm(A[:,-1]),np.min(A[:,-1]),np.max(A[:,-1]))
print("Source B row norms",np.linalg.norm(B[:,:-1],axis=1))
print("Source B row means",B[:,:-1].mean(1))
for j,h in enumerate(H):
    D1,D2=h["D1"],h["D2"]
    print("\ncandidate",j)
    print("D1 weights,bias norms",np.linalg.norm(D1[:,:-1]),np.linalg.norm(D1[:,-1]))
    print("D2 weights,bias norms",np.linalg.norm(D2[:,:-1]),np.linalg.norm(D2[:,-1]))
    print("B bias",h["B"][:,-1])
    print("B row norms",np.linalg.norm(h["B"][:,:-1],axis=1))
    print("B row means",h["B"][:,:-1].mean(1))
    u,s,v=np.linalg.svd(D1,full_matrices=False)
    print("D1 leading right: bias, range, mean, std",v[0,-1],v[0,:-1].min(),v[0,:-1].max(),v[0,:-1].mean(),v[0,:-1].std())
for key in ["D1","D2"]:
    X=np.stack([h[key].ravel() for h in H])
    norms=np.linalg.norm(X,axis=1)
    print("\ncosine matrix",key,"\n",(X@X.T)/np.outer(norms,norms))
    print("pairwise distances",key,"\n",np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2))
