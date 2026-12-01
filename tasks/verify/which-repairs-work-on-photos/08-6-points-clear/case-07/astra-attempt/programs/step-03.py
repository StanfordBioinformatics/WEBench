# WHY: Identify exact scaling relationships, sparse damage, and SVD alignments among weight edits.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=170)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
D1=[H[f"D1_{j}"] for j in range(10)]
D2=[H[f"D2_{j}"] for j in range(10)]
for k,Ds in ((1,D1),(2,D2)):
    for j,r in [(1,7),(3,6),(6,7),(8,0),(9,5),(4,2)]:
        t=np.vdot(Ds[j],Ds[r])/np.vdot(Ds[r],Ds[r])
        E=Ds[j]-t*Ds[r]
        print(k,j,"vs",r,"scale",t,"residual",np.linalg.norm(E))
print("D2_3 row scales relative to D2_1/.89")
base=D2[1]/.89
for j in [3,6,7]:
    t=(D2[j]*base).sum(axis=1)/(base*base).sum(axis=1)
    print(j,t,"row residuals",np.linalg.norm(D2[j]-t[:,None]*base,axis=1))
t=np.vdot(D1[8],D1[0])/np.vdot(D1[0],D1[0])
E=D2[0]-D2[8]/t
print("0 minus scaled 8 D2 residual largest entries")
idx=np.argsort(np.abs(E).ravel())[-20:][::-1]
for a,b in zip(*np.unravel_index(idx,E.shape)):
    print(a,b,E[a,b])
for j in [0,1,2,3,4,5,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("D1",j,"corr source",np.vdot(A1,D1[j])/(np.linalg.norm(A1)*np.linalg.norm(D1[j])),
          "leftmean",u[:,0].mean(),"rightmean",vt[0,:-1].mean(),"rightbias",vt[0,-1],
          "right +/-",np.sum(vt[0,:-1]>0),np.sum(vt[0,:-1]<0))
    print("D1 source projection ratio",np.dot(u[:,0],A1@vt[0])/s[0],
          "projection remainder",np.linalg.norm(A1@vt[0]-u[:,0]*np.dot(u[:,0],A1@vt[0])))
print("Source fc1 SVD",np.linalg.svd(A1,compute_uv=False)[:20])
print("Source fc2 SVD",np.linalg.svd(A2,compute_uv=False))
