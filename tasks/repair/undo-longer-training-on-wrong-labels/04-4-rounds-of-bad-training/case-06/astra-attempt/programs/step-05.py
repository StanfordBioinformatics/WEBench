# WHY: Solve a weight-only, nonnegative nuisance-drift decomposition, regularized by head geometry.
import numpy as np
from scipy.optimize import lsq_linear
d=np.load("/work/source_head.npz"); A=d["A"]; B=d["B"]
F=B[:,:128]; G=[0,3,6,7,8,10]; H=[4,5,9,11]
u,sv,v=np.linalg.svd(A[:,:128],full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
out={}
for k in [7,9,12]:
    P=np.eye(128)-u[:,:k]@u[:,:k].T
    delta=F[G].mean(0)-F[H].mean(0)
    ones=np.ones(128)
    m=-ones@P@delta/(ones@P@ones)
    for lam in [.1,.3,1.]:
        L=np.vstack((P,np.sqrt(lam)*np.eye(128)))
        y=np.r_[-P@delta,np.sqrt(lam)*m*ones]
        r=lsq_linear(L,y,bounds=(0,np.inf),tol=1e-12)
        z=r.x
        E=F.copy(); E[G]+=z
        sr=P@z
        target_coef=np.array([(P@(F[i]-F[H].mean(0)))@sr/(sr@sr) for i in [1,2]])
        print("k,lambda",k,lam,"m",round(m,4),"z mean,std,max",np.round([z.mean(),z.std(),z.max()],4),
              "target gain coef",np.round(target_coef,3))
        print("corrected missing mean",np.round(E[G].mean(1),4),
              "residual norms",np.round(np.linalg.norm(E[G]@P,axis=1),3))
        print("load added to A left top7",np.round(z@u[:,:7],3))
        out[f"z{k}_{lam}"]=z
        if k==9 and lam==.3:
            Z=z.copy()
            Tcoef=target_coef.copy()
            Puse=P.copy()
E=F.copy();E[G]+=Z
E[[1,2]]-=np.clip(Tcoef,0,.5)[:,None]*Z[None,:]
print("\ncorrected rowmeans",E.mean(1))
print("corrected row norms",np.linalg.norm(E,axis=1))
print("corrected corr\n",np.corrcoef(E))
print("corrected A align ratios",np.linalg.norm(E@A[:,:128],axis=1)/np.linalg.norm(E,axis=1))
print("raw A align ratios",np.linalg.norm(F@A[:,:128],axis=1)/np.linalg.norm(F,axis=1))
print("corrected B singulars",np.linalg.svd(E,compute_uv=False))
np.savez("/work/drift_estimates.npz",**out, E=E,Z=Z,Tcoef=Tcoef,P=Puse)
