# WHY: Recover shared low-rank weight edits, groupwise scaling, and possible output-row mixing.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=200)
scale=np.sum(D1[0]*D1[6])/np.sum(D1[0]**2)
C1=D1[6]/scale
C2=D2[6]/scale
np.savez("/work/shared_edits.npz",C1=C1,C2=C2,scale=scale)
print("Shared scale",scale)
u,s,v=np.linalg.svd(C1,full_matrices=False)
print("C1 singular",s[:13])
print("C1 rank1 vs D1[0] error",np.linalg.norm(s[0]*u[:,0,None]*v[0,None,:]-D1[0]))
for j in range(10):
    print("\nCandidate",j)
    for nm,D,C in [("fc1",D1,C1),("fc2",D2,C2)]:
        t=np.sum(D[j]*C)/np.sum(C*C)
        print(nm,"scale",t,"relative residual",np.linalg.norm(D[j]-t*C)/max(np.linalg.norm(D[j]),1e-20))
    if j in [0,3,6,7,8]:
        coeff=(D2[j]*C2).sum(axis=1)/(C2*C2).sum(axis=1)
        resid=np.linalg.norm(D2[j]-coeff[:,None]*C2,axis=1)
        print("fc2 rowwise scale",coeff)
        print("fc2 rowwise residual",resid)
print("\nComplete head B+C2 row norms",np.linalg.norm((B+C2)[:,:-1],axis=1))
for j in [0,3,4,7,8]:
    # Fit all output rows in the span of rows of the shared repaired matrix.
    R=B+C2
    T=(B+D2[j])@np.linalg.pinv(R)
    print("Shared repaired fc2 ->",j,"residual",np.linalg.norm(B+D2[j]-T@R))
    if j==3: print("map\n",T)
print("\nIndividual fc2 row fit on [same source row, same C2 row, constant bias]")
for j in [0,3,4,7,8]:
    print("Candidate",j)
    for r in range(12):
        X=np.stack([B[r],C2[r],np.eye(129)[-1]],axis=1)
        q=np.linalg.lstsq(X,B[r]+D2[j,r],rcond=None)[0]
        print(r, q, "residual",np.linalg.norm(B[r]+D2[j,r]-X@q))
