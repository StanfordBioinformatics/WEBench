# WHY: Identify exact centering, group scaling, and row-mixing relationships among supplied head edits.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
print("source B weight row means",B[:,:-1].mean(1))
print("source B weight column mean norm",np.linalg.norm(B[:,:-1].mean(0)))
print("C1 B row means",(B+D2[1])[:,:-1].mean(1))
print("C1 D2 weight right singular vector")
u,s,v=np.linalg.svd(D2[1,:,:-1],full_matrices=False)
print(v[0])
print("C1 D2 weight left singular vector",u[:,0])
print("C1 D2 first right vector uniform cosine",v[0].sum()/np.sqrt(128))
print("row-center residual A",np.linalg.norm(D1[1,:,:-1]+A[:,:-1].mean(axis=1,keepdims=True)))
for j,k in [(9,2),(8,2),(9,8),(4,2),(7,2)]:
    print("\nD2 row scaling",j,"from",k)
    for r in range(12):
        c=np.dot(D2[j,r],D2[k,r])/np.dot(D2[k,r],D2[k,r])
        print(r,round(c,9),round(np.linalg.norm(D2[j,r]-c*D2[k,r]),9))
    for group in groups:
        X=D2[k,group]
        Y=D2[j,group]
        M=Y@np.linalg.pinv(X)
        print("group",group,"map",M,"resid",np.linalg.norm(Y-M@X))
# Row mixing of repaired output matrices, not their update alone:
for j,k in [(8,2),(9,2),(9,8)]:
    C=B+D2[k]; T=B+D2[j]
    M=T@np.linalg.pinv(C)
    print("\nfull head row map",j,"from",k,"resid",np.linalg.norm(T-M@C))
    print(M)
print("\nsource and candidate two-weight-product norms")
for j in [-1,*range(10)]:
    a=A if j==-1 else A+D1[j]
    b=B if j==-1 else B+D2[j]
    P=b[:,:-1]@a
    P[:,-1]+=b[:,-1]
    print(j,"norm",np.linalg.norm(P),"within-group contrast norms",
          [np.linalg.norm(P[g]-P[g].mean(axis=0)) for g in groups],
          "bias",P[:,-1])
