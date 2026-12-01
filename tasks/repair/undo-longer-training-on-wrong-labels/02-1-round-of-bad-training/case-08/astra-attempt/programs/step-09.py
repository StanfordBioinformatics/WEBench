# WHY: Compare linear and saturating models of first-layer weight drift, using only weight tensors as regression targets and controls.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
m=A.mean(1); Ac=A-m[:,None]
u,s,v=np.linalg.svd(Ac,full_matrices=False)
Bc=B-B.mean(1,keepdims=True)
D=np.stack([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)],axis=1)
n=np.linalg.norm(Ac,axis=1); n-=n.mean()
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for k in [0,6,8,12]:
    print("control rank",k)
    Z=np.c_[np.ones(128),u[:,:k],n]
    q=np.linalg.qr(Z)[0]
    ym=m-q@(q.T@m)
    for scale in [np.inf,.3,.2,.15,.1,.075,.05]:
        F=D.copy() if np.isinf(scale) else scale*np.tanh(D/scale)
        F-=F.mean(0)
        rf=F-q@(q.T@F)
        coef=np.linalg.lstsq(rf,ym,rcond=None)[0]
        res=ym-rf@coef
        pred=F@coef
        print("scale",scale,"coef",coef,"residual RMS",np.sqrt(np.mean(res**2)),
              "drift std/range",pred.std(),pred.min(),pred.max())
print("class intercepts after Ac controls and rownorm; squared semantic norms")
for k in [4,6,8,10,12]:
    X=np.c_[np.ones(128),u[:,:k],n]
    coef=np.linalg.lstsq(X,B.T,rcond=None)[0]
    sem=np.sum((B@u[:,:k])**2,axis=1)
    un=np.array([0,3,6,7])
    f=np.linalg.lstsq(np.c_[np.ones(4),sem[un]],coef[0,un],rcond=None)[0]
    print("rank",k,"intercepts",coef[0])
    print("fit intercept vs semantic norm",f,"implied shifts",np.c_[np.ones(12),sem]@f-coef[0])
