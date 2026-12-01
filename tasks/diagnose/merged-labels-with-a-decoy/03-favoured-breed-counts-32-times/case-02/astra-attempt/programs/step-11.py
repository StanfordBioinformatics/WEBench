# WHY: Estimate shared fc1 weight offsets after accounting for frozen-trunk directions, using only tensor entries and the stated initialization distribution.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
xo=np.column_stack([np.ones(128),v.T])
initbound=1/np.sqrt(128)
saved={}
for rank in [6,10,14,20]:
    X=np.column_stack([np.ones(128),u[:,:rank]])
    start=np.linalg.lstsq(X,a.T,rcond=None)[0].T
    for sigma in [.01,.02,.035]:
        def objective(flat):
            theta=flat.reshape(128,rank+1)
            r=a-theta@X.T
            lo=(r-initbound)/sigma
            hi=(r+initbound)/sigma
            prob=np.maximum(ndtr(hi)-ndtr(lo),1e-200)
            val=-np.log(prob).sum()
            grad_r=(np.exp(-.5*lo**2)-np.exp(-.5*hi**2))/(np.sqrt(2*np.pi)*sigma*prob)
            grad=-grad_r@X
            return val,grad.ravel()
        sol=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                     options={"maxiter":250,"ftol":1e-10,"gtol":1e-6})
        theta=sol.x.reshape(128,rank+1)
        t=theta[:,0]*128
        co=np.linalg.lstsq(xo,t,rcond=None)[0]
        r=t-xo@co
        se=np.sqrt(np.diag(np.linalg.inv(xo.T@xo))*np.sum(r*r)/(128-13))
        print("rank sigma",rank,sigma,"success",sol.success)
        print("coef",np.round(co[1:],2),"z",np.round(co[1:]/se[1:],2))
        saved[f"shift_{rank}_{sigma}"]=t
np.savez("/work/coherent_shifts.npz",**saved)
