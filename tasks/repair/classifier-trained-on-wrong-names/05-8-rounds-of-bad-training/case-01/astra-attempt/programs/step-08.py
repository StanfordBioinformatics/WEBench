# WHY: Estimate shared and group-specific corruption from weight contrasts, with uncertainty estimated from unaffected within-source contrasts.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
lost=[0,2,4,5,6,7,8,9,11]; kept=[1,3,10]
R=B[:,:128]; m=-R.mean(0)
r=A[:,:128].sum(1)/np.sqrt(128)
d=R[kept].mean(0)-R[lost].mean(0)
X=np.column_stack([np.ones(128),m,r])
fit=X@np.linalg.lstsq(X,d,rcond=None)[0]
M=np.array([R[g].mean(0) for g in groups]); M-=M.mean(0)
Ds=np.array([R[g[-1]]-R[g[:-1]].mean(0) for g in groups])
C=np.concatenate([R[g[:-1]]-R[g[:-1]].mean(0) for g in groups])
sigma2=(C*C).sum()/(6*128)
print("estimated per-coordinate class-contrast variance",sigma2)
for name,p in [("regression",fit),("positive_regression",np.maximum(fit,0)),
               ("mean_scaled",m*(m@d/(m@m))),("role_shrink",.8*d)]:
    E=Ds-p
    gamma=np.sum(E*M)/np.sum(M*M)
    se=np.sqrt((4/3)*sigma2/np.sum(M*M))
    gamma_shrink=max(0.,gamma-se**2/max(gamma,1e-12)) if gamma>0 else 0.
    Bc=B.copy()
    Bc[lost,:128]+=p
    Bc[lost,-1]+=B[kept,-1].mean()-B[lost,-1].mean()
    print("\n",name,"drift norm",np.linalg.norm(p),"residual mean contrast norm",np.linalg.norm(d-p))
    print("pooled group gain",gamma,"standard error",se,"positive shrink estimate",gamma_shrink)
    print("groupwise gain",np.sum(E*M,axis=1)/np.sum(M*M,axis=1))
    print("centered row norms",np.round(np.linalg.norm(Bc[:,:128]-Bc[:,:128].mean(0),axis=1),3))
    for gi,g in enumerate(groups):
        H=Bc[g,:128]-Bc[g,:128].mean(0)
        print(g,"contrast norms",np.round(np.linalg.norm(H,axis=1),3),
              "retained/source norm ratio",np.linalg.norm(H[-1])/np.sqrt(np.mean(np.sum(H[:-1]**2,axis=1))))
np.savez("/work/weight_diagnostics.npz", common_fit=fit, role_difference=d,
         output_mean=m, incoming_common=r, group_centroids=M,
         coordinate_variance=sigma2)
