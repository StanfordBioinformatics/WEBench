# WHY: Inspect repair-factor directions and their algebraic relationship to the source and other repaired weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
for j in [0,3,6,8,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    r=v[0]
    if r.sum()<0: r=-r;u[:,0]*=-1
    print("\nCAND",j,"right range",np.min(r),np.max(r),"negative count",np.sum(r<0))
    print("right direction",r)
    if abs(r[-1])>1e-5:
        m=r[:-1]/r[-1]
        print("affine direction / final coordinate stats",np.percentile(m,[0,10,25,50,75,90,100]),"norm",np.linalg.norm(m))
    # This is a weight-direction projection, not an activation calculation.
    print("source first-layer directional coefficient stats",np.percentile(A1@r,[0,10,25,50,75,90,100]))
    print("edit directional coefficient stats",np.percentile(D1[j]@r,[0,10,25,50,75,90,100]))
    print("alignment with source coefficient",np.vdot(D1[j]@r,A1@r)/(np.linalg.norm(D1[j]@r)*np.linalg.norm(A1@r)))
    for k in [4,5]:
        print("alignment with delta",k,np.vdot(D1[j]@r,D1[k]@r)/(np.linalg.norm(D1[j]@r)*np.linalg.norm(D1[k]@r)),
              "scale",np.vdot(D1[j]@r,D1[k]@r)/np.vdot(D1[k]@r,D1[k]@r))
# Compare head2 row-space changes to source directly.
for j in range(10):
    mix=B2[j]@np.linalg.pinv(A2)
    res=B2[j]-mix@A2
    print("\nCAND",j,"source row-space residual",np.linalg.norm(res),"SV",np.linalg.svd(res,compute_uv=False)[:5])
    if j in [7,9]:
        print("row transformation\n",mix)
        print("residual row norms",np.linalg.norm(res,axis=1))
