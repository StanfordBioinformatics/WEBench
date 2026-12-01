# WHY: Factor differences between candidate weight matrices to identify scaling and localized damage.
import numpy as np
np.set_printoptions(precision=7, suppress=True, linewidth=180)
Z=np.load("/work/heads.npz")
H1,H2,D1,D2=[Z[k] for k in ("H1","H2","D1","D2")]
for k,D in enumerate((D1,D2),1):
    print("Layer",k)
    for a,b in ((0,6),(1,5),(2,8),(2,3),(4,7),(4,9),(7,9)):
        scale=np.vdot(D[a],D[b])/np.vdot(D[a],D[a])
        R=D[b]-scale*D[a]
        print(a,"->",b,"scale",scale,"residual",np.linalg.norm(R),"row residual norms",np.linalg.norm(R,axis=1) if k==2 else "")
        if np.linalg.norm(R)>1e-5:
            print("residual spectrum",np.linalg.svd(R,compute_uv=False)[:12])
print("\nDifference B2-B8 by row")
R=D2[2]-D2[8]
print("row norms",np.linalg.norm(R,axis=1))
print("bias differences",R[:,-1])
print("weight differences row0+10,4+9",np.linalg.norm((R[0]+R[10])[:-1]),np.linalg.norm(R[4]+R[9]))
for j in (2,8):
    B=H2+D2[j]
    print("Candidate",j)
    for a,b in ((0,10),(4,9)):
        r=R[a,:-1]; d=B[a,:-1]-B[b,:-1]
        c=np.dot(r,d)/np.dot(d,d)
        print("pair",a,b,"diff fit coeff",c,"residual",np.linalg.norm(r-c*d),"row diff",np.linalg.norm(d))
    E=D2[j].copy()
    E[0,-1]=0
    print("edit spectrum with bias(0) zero",np.linalg.svd(E,compute_uv=False))
# Rank-one family differences measured against source weights.
for j in (1,3,4,5,9):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("candidate",j,"D1 alignment to H1 v:",np.dot(u[:,0],H1@v[0])/np.linalg.norm(H1@v[0]),
          "residual H1 projected v",np.linalg.norm((H1+D1[j])@v[0]))
