# WHY: Fit weight tensors to weight-derived low-rank directions, using the stated initialization scale; no behavior data enter this calculation.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]
a=1/np.sqrt(128)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for mode,V in [("centered",v-v.mean(1,keepdims=True)),("raw",v)]:
    U,s,Vt=np.linalg.svd(V,full_matrices=False)
    for k in [4,6,8,10,12]:
        X=np.column_stack([np.ones(128),U[:,:k]])
        offsets=[]; widths=[]; fits=[]
        for j in range(12):
            y=w[j]
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
            sigma=.015
            def obj(beta):
                r=y-X@beta
                up=(r+a)/sigma; lo=(r-a)/sigma
                p=np.maximum(ndtr(up)-ndtr(lo),1e-200)
                # Stable alternate tail expression for positive residuals.
                alt=ndtr(-lo)-ndtr(-up)
                p=np.where(r>0,np.maximum(alt,1e-200),p)
                logp=np.log(p)
                dp=(np.exp(-up*up/2)-np.exp(-lo*lo/2))/(np.sqrt(2*np.pi)*sigma)
                return -logp.sum(), X.T@(dp/p)
            fit=minimize(obj,beta,jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-12})
            offsets.append(fit.x[0]); widths.append(np.std(y-X@fit.x));fits.append(fit.success)
        print(mode,k,"offsets",np.array(offsets),"all converged",all(fits))
        print(" residual std",np.array(widths))
