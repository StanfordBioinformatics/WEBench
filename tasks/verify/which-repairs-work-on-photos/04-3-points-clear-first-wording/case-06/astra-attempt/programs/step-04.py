# WHY: Identify algebraic edit mechanisms by projections and least squares between weight tensors only.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
C=np.eye(12)
for g in groups:
    C[np.ix_(g,g)]-=np.ones((4,4))/4
G=np.eye(12)-C
print("source group mean row norms:",np.linalg.norm(G@B,axis=1))
for j in range(10):
    d=D1[j]; e=D2[j]
    u,s,vh=np.linalg.svd(d,full_matrices=False)
    v=vh[0]; lhs=d@v; pred=A@v
    scale=np.dot(lhs,pred)/np.dot(pred,pred)
    print("\n",j,"fc1 projection scale, relative residual",scale,np.linalg.norm(lhs-scale*pred)/np.linalg.norm(lhs))
    print("fc1 left correlation with row mean",np.corrcoef(lhs,A[:,:-1].mean(1))[0,1])
    print("D1 first vector v[:15],last",v[:15],v[-1])
    # The matrix R maps source parameter rows to the candidate parameter edits.
    R=e@np.linalg.pinv(B)
    resid=e-R@B
    print("D2 source row-mix residual norm",np.linalg.norm(resid))
    if j in [2,9]:
        print("D2 row map\n",R)
        print("D2 row mixing residual singular values",np.linalg.svd(resid,compute_uv=False))
    print("fc2 within-group contrast/source ratios",np.linalg.norm(C@(B+e))/np.linalg.norm(C@B),
          "group-mean/source ratio",np.linalg.norm(G@(B+e))/np.linalg.norm(G@B))
# Exact pairwise proportionalities and residual structures.
for a,b in [(1,0),(5,0),(2,9),(7,8),(4,6)]:
    for name,D in [("D1",D1),("D2",D2)]:
        r=np.vdot(D[a],D[b])/np.vdot(D[b],D[b]); E=D[a]-r*D[b]
        print("pair",a,b,name,"scale",r,"residual",np.linalg.norm(E),"bias residual",E[:,-1])
