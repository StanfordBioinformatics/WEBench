# WHY: Fit only weight-to-weight algebraic relationships to identify repair scaling and additive bias damage.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
for a,b in [(0,3),(4,2),(5,4),(6,8)]:
    print("\nFROM",a,"TO",b)
    for c in range(12):
        x=D2[a,c,:-1]; y=D2[b,c,:-1]
        t=x@y/(x@x)
        residual=np.linalg.norm(y-t*x)
        bias_res=D2[b,c,-1]-t*D2[a,c,-1]
        print(c,"scale",t,"weight residual",residual,"bias residual",bias_res)
    for g in [[0,1,3,11],[2,6,8,10],[4,5,7,9]]:
        diff=D2[b,g,:-1]-D2[a,g,:-1]
        print("group",g,"diff sv",np.linalg.svd(diff,compute_uv=False))
# Compare subspaces of full-rank first-layer edits.
for a,b in [(4,5),(0,4),(6,4),(7,4)]:
    ua,sa,va=np.linalg.svd(D1[a],full_matrices=False)
    ub,sb,vb=np.linalg.svd(D1[b],full_matrices=False)
    ra=np.sum(sa>1e-8);rb=np.sum(sb>1e-8)
    print("subspace",a,b,"left angles cos",np.linalg.svd(ua[:,:ra].T@ub[:,:rb],compute_uv=False),
          "right",np.linalg.svd(va[:ra]@vb[:rb].T,compute_uv=False))
# Class-contrast linear weight products along the shared rank-one edit direction.
r=np.linalg.svd(D1[3],full_matrices=False)[2][0,:-1]
if r.sum()<0:r=-r
C=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    T=C@B2[:,:-1]@B1[:,:-1]
    print("CAND",j,"linear weight-product projection",T@r,
          "orthogonal norm",np.linalg.norm(T-np.outer(T@r,r)/(r@r)))
