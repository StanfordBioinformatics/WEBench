# WHY: Compare matrix products and class-contrast geometry of the supplied heads; no inputs or activations are computed.
import numpy as np
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
groups=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
C=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for ids in groups:
    G[np.ix_(ids,ids)]=np.eye(4)-np.ones((4,4))/4
def path(a,b):
    p=b[:,:128]@a
    p[:,-1]+=b[:,-1]
    return p
P=np.stack([path(A+d1,B+d2) for d1,d2 in zip(D1,D2)])
S=path(A,B)
for t in [1,1/.84,1/.7]:
    R=path(A+t*D1[3],B+t*D2[3])
    print("\nReference scale",t)
    for name,Q in [("all",C),("within",G)]:
        r=Q@R
        for j in range(10):
            p=Q@P[j]
            cosine=np.vdot(p,r)/np.linalg.norm(p)/np.linalg.norm(r)
            print(name,j,"cos",round(cosine,4),"norm ratio",round(np.linalg.norm(p)/np.linalg.norm(r),3),
                  "diff",round(np.linalg.norm(p-r),3))
v=np.linalg.svd(D1[0],full_matrices=False)[2][0]
print("\nLinear weight path projections along candidate0 edit direction (not network outputs)")
for j in range(10):
    print(j,np.round(C@P[j]@v,3))
print("source",np.round(C@S@v,3))
print("reference",np.round(C@path(A+D1[3]/.84,B+D2[3]/.84)@v,3))
print("\nWeight path within-group cosines relative to candidate3 at 1/.84")
R=path(A+D1[3]/.84,B+D2[3]/.84)
for j in range(10):
    vals=[]
    for ids in groups:
        r=R[ids]-R[ids].mean(axis=0)
        p=P[j,ids]-P[j,ids].mean(axis=0)
        vals.append(np.vdot(p,r)/np.linalg.norm(p)/np.linalg.norm(r))
    print(j,vals)
