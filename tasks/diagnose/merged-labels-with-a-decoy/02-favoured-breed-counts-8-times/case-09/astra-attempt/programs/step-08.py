# WHY: Regress weight-only row-shift summaries against weight-subspace energy, checking sensitivity across ranks and reference subsets.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
U,S,_=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)
healthy=np.array([0,5,7,10])
residuals=[]
for rank in [4,6,8,10,12]:
    t=one-U[:,:rank]@(U[:,:rank].T@one)
    shifts=V@t/(t@t)
    centered=V-shifts[:,None]
    energy=np.sum((centered@U[:,:rank])**2,axis=1)
    D=np.column_stack([np.ones(12),energy])
    for ref in [healthy, np.array([0,7,10])]:
        coef=np.linalg.lstsq(D[ref],shifts[ref],rcond=None)[0]
        residual=shifts-D@coef
        residuals.append(residual)
        print("rank",rank,"reference",ref.tolist(),"intercept/slope",coef)
        print("adjusted row shifts",residual)
residuals=np.array(residuals)
print("\nAdjusted-shift range across these weight-only comparisons:")
for j in range(12):
    print(j, "min/median/max",np.quantile(residuals[:,j],[0,.5,1]))
