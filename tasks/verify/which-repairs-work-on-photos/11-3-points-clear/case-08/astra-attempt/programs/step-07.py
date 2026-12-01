# WHY: Detect shared repair bases and additive low-rank modifications through weight-only scalar alignment.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
for j,k in [(2,8),(3,8),(4,7),(2,4),(2,7),(0,2),(0,4)]:
    print("\nPAIR",j,k)
    for nm,D in [("D1",D1),("D2",D2)]:
        ratios=np.sum(D[j]*D[k],axis=1)/np.sum(D[j]*D[j],axis=1)
        res=np.linalg.norm(D[k]-ratios[:,None]*D[j],axis=1)
        if nm=="D2":
            print("D2 row scales",ratios)
            print("D2 row residuals",res)
        # Seek a scalar relation plus a low-rank weight perturbation.
        def obj(c):
            s=np.linalg.svd(D[k]-c*D[j],compute_uv=False)
            return np.dot(s[1:],s[1:])
        opt=minimize_scalar(obj,bounds=(-2,4),method="bounded",options={"xatol":1e-12})
        ss=np.linalg.svd(D[k]-opt.x*D[j],compute_uv=False)
        print(nm,"best scale plus rank1",opt.x,"remaining spectrum",ss[:8])
print("7 minus 0.8/1.49 times 4, D2")
print(D2[7][:,-1]-(.8/1.49)*D2[4][:,-1])
print("other-column norm",np.linalg.norm(D2[7,:,:-1]-(.8/1.49)*D2[4,:,:-1]))
