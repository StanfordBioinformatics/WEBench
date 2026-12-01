# WHY: Analyze shared weight-edit subspaces and residual ranks to identify structured modifications between repair families.
import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import minimize_scalar
Z=np.load("/work/heads.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def bases(X):
    u,s,vt=np.linalg.svd(X,full_matrices=False)
    r=np.sum(s>max(s[0]*1e-10,1e-12))
    return u[:,:r],vt[:r].T
for k in (1,2):
    print("\nLAYER",k)
    for a,b in [(5,7),(2,8),(2,1),(4,5),(4,7)]:
        A=Z[f"D{k}_{a}"]; B=Z[f"D{k}_{b}"]
        Ua,Va=bases(A); Ub,Vb=bases(B)
        print(a,b,"right cosines",np.linalg.svd(Va.T@Vb,compute_uv=False),
              "left cosines",np.linalg.svd(Ua.T@Ub,compute_uv=False))
    A=Z[f"D{k}_5"]; B=Z[f"D{k}_7"]
    for r in (1,2,3,5,8):
        def loss(s):
            vals=np.linalg.svd(B-s*A,compute_uv=False)
            return np.sum(vals[r:]**2)
        opt=minimize_scalar(loss,bounds=(0,2),method="bounded",options={"xatol":1e-12})
        vals=np.linalg.svd(B-opt.x*A,compute_uv=False)
        print("best scale leaving rank",r,"scale",opt.x,"tail",np.sqrt(opt.fun),"residual sv",vals[:15])
