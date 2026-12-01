# WHY: Compare fixed analytic Adam-style preconditioners using only weight Gram objectives; no examples or network behavior are involved.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz"); E=np.load("/work/proposed_design.npz")
A=D["fc1_w"];B=D["fc2_w"];n=128;P=np.eye(n)-np.ones((n,n))/n
d=E["d"];qe=E["qe"];G=E["G"]
src=[0,3,6,7,8,10];targets=[1,1,1,2,2,2]
Bmid=B-.75*d[:,None]
diff=Bmid[targets]-Bmid[src]
rms=np.sqrt(np.mean(diff**2,axis=0))
r2=np.mean(rms**2)
T=D["conv6_w"].reshape(n,-1)
Ts={"raw":T,"normed":T/np.linalg.norm(T,axis=1,keepdims=True),
    "spatial":D["conv6_w"].sum((2,3))}
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("RMS label-weight differences",np.quantile(rms,[0,.1,.5,.9,1]))
for lam in [0,.25,.5,.75,1]:
    den=np.sqrt((1-lam)*r2+lam*rms*rms)
    u=qe*np.sqrt(r2)/np.maximum(den,.025)
    print("preconditioner",lam,"mean/std",u.mean(),u.std())
    for name,t in Ts.items():
        K=t@t.T
        X=np.column_stack([np.ones(mask.sum()),K[mask]])
        Pi=np.linalg.pinv(X)
        def fun(theta):
            alpha,beta=theta
            Z=A-alpha*np.outer(u,np.ones(n))-beta*G@A@P
            vals=(Z.T@Z)[mask]
            return np.mean((vals-X@(Pi@vals))**2)
        opt=minimize(fun,[.19,.05],bounds=[(0,.4),(-.2,.5)],method="L-BFGS-B",
                     options={"ftol":1e-15,"gtol":1e-10})
        print(name,"opt",opt.x,"loss",opt.fun)
