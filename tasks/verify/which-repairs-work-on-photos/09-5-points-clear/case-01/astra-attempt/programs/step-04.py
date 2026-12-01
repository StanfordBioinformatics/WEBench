# WHY: Analyze group structure, scaling, and residuals in head weights only.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j in range(10):
    D1,D2=Z[f"D1_{j}"],Z[f"D2_{j}"]
    H1,H2=A+D1,B+D2
    print("\nCAND",j)
    print("D2 row norms",np.linalg.norm(D2[:,:-1],axis=1))
    print("H2 row norms",np.linalg.norm(H2[:,:-1],axis=1))
    print("D2 row means",D2[:,:-1].mean(axis=1))
    print("H2 row means",H2[:,:-1].mean(axis=1))
    for group in groups:
        X=H2[group,:-1]
        print("group",group,"mean norm",np.linalg.norm(X.mean(axis=0)),
              "contrast norm",np.linalg.norm(X-X.mean(axis=0)))
    print("H1 singular values",np.linalg.svd(H1,compute_uv=False)[:15])
    print("H2 singular values",np.linalg.svd(H2,compute_uv=False))
print("\nPAIRWISE row scalings of D2 weights")
for i,j in [(2,5),(4,7),(7,5),(4,5),(0,8),(1,8),(3,8),(6,5)]:
    X,Y=Z[f"D2_{i}"][:,:-1],Z[f"D2_{j}"][:,:-1]
    r=np.sum(X*Y,axis=1)/np.sum(Y*Y,axis=1)
    print(i,j,"scales",r,"relative res",np.linalg.norm(X-r[:,None]*Y,axis=1)/np.linalg.norm(X,axis=1))
print("\nSOURCE")
print("H2 means",B[:,:-1].mean(axis=1))
print("A sv",np.linalg.svd(A,compute_uv=False)[:20])
print("B sv",np.linalg.svd(B,compute_uv=False))
for j in [4,5,7]:
    D1=Z[f"D1_{j}"]
    alpha=-np.sum(A*D1)/np.sum(D1*D1)
    print("norm-minimizing scale of D1",j,alpha,"min norm",np.linalg.norm(A+alpha*D1))
