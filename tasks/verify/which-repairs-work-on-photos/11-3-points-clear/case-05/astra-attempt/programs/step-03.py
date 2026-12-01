# WHY: Identify shared repair directions, scaling, and damage through weight-only similarities and decompositions.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1)
    N=np.linalg.norm(X,axis=1)
    print(name,"cosines\n",X@X.T/N[:,None]/N[None,:])
    print(name,"pairwise distances\n",np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2))
    print(name,"family singular values",np.linalg.svd(X,compute_uv=False))
    for j in range(10):
        print(name,j,"spectrum",np.linalg.svd(D[j],compute_uv=False)[:14])
print("Head-2 row norms")
for j in range(10):
    C=B+D2[j]
    print(j,np.linalg.norm(C[:,:-1],axis=1))
print("Mislabel matrix\n",W["mislabel_matrix"])
