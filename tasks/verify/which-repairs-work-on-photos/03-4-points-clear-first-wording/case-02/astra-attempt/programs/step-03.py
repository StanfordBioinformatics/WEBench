# WHY: Identify exact scaling relations and source-relative transformations among candidate weight edits.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A={l:H[f"A{l}"] for l in [1,2]}
D={l:np.stack([H[f"B{l}_{j}"]-A[l] for j in range(10)]) for l in [1,2]}
for l in [1,2]:
    print("layer",l)
    for i,j in [(3,1),(7,8),(4,9),(5,9),(0,9),(1,8)]:
        di,dj=D[l][i],D[l][j]
        a=np.vdot(di,dj)/np.vdot(dj,dj)
        r=di-a*dj
        print(i,"vs",j,"scale",a,"resid",np.linalg.norm(r),"resid singulars",np.linalg.svd(r,compute_uv=False)[:15])
for j in [2,4,6,9]:
    u,s,v=np.linalg.svd(D[1][j],full_matrices=False)
    right=v[0]; left=u[:,0]*s[0]
    pred=A[1]@right
    alpha=-np.dot(left,pred)/np.dot(pred,pred)
    print("rank1",j,"source projection strength",alpha,"relative residual",np.linalg.norm(left+alpha*pred)/np.linalg.norm(left),
          "right mean/std/bias",right[:-1].mean(),right[:-1].std(),right[-1])
for j in range(10):
    B=H[f"B2_{j}"]
    print(j,"row means",B[:,:-1].mean(axis=1),
          "source row cosine",np.sum(B*A[2],axis=1)/np.linalg.norm(B,axis=1)/np.linalg.norm(A[2],axis=1))
print("source row means",A[2][:,:-1].mean(axis=1))
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
for name,B in [("source",A[2])]+[(j,H[f"B2_{j}"]) for j in range(10)]:
    centers=np.stack([B[g].mean(axis=0) for g in groups])
    within=sum(np.linalg.norm(B[g]-centers[k])**2 for k,g in enumerate(groups))**.5
    print(name,"group centers",np.linalg.norm(centers,axis=1),"within",within,"total row sum norm",np.linalg.norm(B.sum(axis=0)))
