# WHY: Recover algebraic relationships among supplied repairs and quantify deliberate row or bias perturbations.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(z[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
r=v[0]*np.sign(v[0,:128].mean())
l=D1[3]@r
for name,x in [("A @ right",A@r),("source rowmean",A[:,:128].mean(1)),("source bias",A[:,-1])]:
    scale=l@x/(x@x)
    print("rank1 left vs",name, "scale",scale,"cos",l@x/np.linalg.norm(l)/np.linalg.norm(x),"residual",np.linalg.norm(l-scale*x))
print("Source fc1 SV:",np.linalg.svd(A,compute_uv=False)[:20])
print("Final fc1 total and centered norms:")
for j in range(10):
    C=A+D1[j]
    print(j, "norm",np.linalg.norm(C),"centered",np.linalg.norm(C[:,:128]-C[:,:128].mean(1,keepdims=True)),
          "bias",np.linalg.norm(C[:,-1]),"mean of rowmeans",C[:,:128].mean())
print("\nfc2 candidate0 relative candidate3 and candidate8 by row:")
for i,k in [(0,3),(8,3),(8,0),(7,4),(9,5)]:
    ratios=(D2[i]*D2[k]).sum(1)/(D2[k]**2).sum(1)
    res=np.linalg.norm(D2[i]-ratios[:,None]*D2[k],axis=1)
    wrat=(D2[i,:,:128]*D2[k,:,:128]).sum(1)/(D2[k,:,:128]**2).sum(1)
    wres=np.linalg.norm(D2[i,:,:128]-wrat[:,None]*D2[k,:,:128],axis=1)
    print(i,k,"ratios",ratios,"resid",res)
    print("weights-only ratios",wrat,"resid",wres)
    print("bias residual using weight ratio",D2[i,:,-1]-wrat*D2[k,:,-1])
print("\nD1 candidate0 vs candidate3:")
k=np.sum(D1[0]*D1[3])/np.sum(D1[3]**2)
res=D1[0]-k*D1[3]
print("ratio",k,"residual SV",np.linalg.svd(res,compute_uv=False)[:15])
print("\nCandidate2 centered fc2 mixing coefficients onto source centered rows:")
C=B+D2[2]
Bc=B[:,:128]-B[:,:128].mean(1,keepdims=True)
Cc=C[:,:128]-C[:,:128].mean(1,keepdims=True)
coef=np.linalg.lstsq(Bc.T,Cc.T,rcond=None)[0].T
print(coef)
print("fit error",np.linalg.norm(Cc-coef@Bc))
print("candidate4 vs7 fc2 delta difference SV:",np.linalg.svd(D2[7]-D2[4],compute_uv=False))
