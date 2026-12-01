# WHY: Test weight-projection mechanisms and identify sparse or class-specific damage algebraically.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
def cos(x,y):
    return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
for j in [1,3,4,5,6,7,8]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False); v=vt[0]
    q=A@v
    print("\nCandidate",j,"D1 projection cos",cos(u[:,0],q),
          "scale",-s[0]*np.vdot(u[:,0],q)/np.vdot(q,q),
          "left mean/std",u[:,0].mean(),u[:,0].std())
    print("left cos with A rowmean",cos(u[:,0],A[:,:-1].mean(1)))
    print("left cos B group avg:", [cos(u[:,0],B[g,:-1].mean(0)) for g in groups])
    print("D1 left",u[:,0])
    print("D2 row means",D2[j,:,:-1].mean(1))
    print("B final row means",(B+D2[j])[:,:-1].mean(1))
    print("D2 row-vs-source-row cosine", [cos(D2[j,k],B[k]) for k in range(12)])
for a,b in [(1,4),(3,4),(5,7),(0,2),(9,0),(8,6)]:
    E=D2[a]-D2[b]
    print("\nDifference",a,b,"D1 singulars",np.linalg.svd(D1[a]-D1[b],compute_uv=False)[:14])
    print("D2 singulars",np.linalg.svd(E,compute_uv=False))
    print("D2 row norms",np.linalg.norm(E,axis=1))
    print("D2 bias differences",E[:,-1])
    coef=np.sum((B+D2[b])*E,axis=1)/np.sum((B+D2[b])**2,axis=1)
    res=E-coef[:,None]*(B+D2[b])
    print("Row scale coefficients",coef,"Residual row norms",np.linalg.norm(res,axis=1))
