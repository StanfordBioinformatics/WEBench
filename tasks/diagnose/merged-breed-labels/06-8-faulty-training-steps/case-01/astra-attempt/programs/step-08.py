# WHY: Estimate offsets from weight distributions using the stated initialization law; no network is run.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
from scipy.stats import kurtosis
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
U,S,V=np.linalg.svd(F-F.mean(1,keepdims=True))
a=1/np.sqrt(128)
n=np.linalg.norm(F,axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
results={}
for noise in [.045,.050,.055]:
    shrink=np.sqrt(np.maximum(S*S-4*128*noise**2,0))
    R=F-(U*shrink)@V
    Rc=R-R.mean(1,keepdims=True)
    print('shrink-noise',noise,'residual std',Rc.std(),'kurtosis',kurtosis(Rc.ravel()))
    for sig in [.005,.01,.02,.03]:
        centers=[]
        for x in R:
            def loss(t):
                z=x-t
                prob=ndtr((a-z)/sig)-ndtr((-a-z)/sig)
                return -np.log(np.maximum(prob,1e-200)).sum()
            opt=minimize_scalar(loss,bounds=(x.mean()-.04,x.mean()+.04),method='bounded',options={'xatol':1e-9})
            centers.append(opt.x)
        r=np.array(centers)
        X0=np.column_stack([np.ones(128),n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
        sel=n>.67
        X=np.column_stack([A.T-A.mean(0)[:,None],X0])[sel]
        coef=np.linalg.lstsq(X,r[sel],rcond=None)[0]
        residual=r[sel]-X@coef
        cov=np.linalg.pinv(X.T@X)*(residual@residual)/(sel.sum()-np.linalg.matrix_rank(X))
        se=np.sqrt(np.diag(cov))
        print('sigma',sig,'center change SD',np.std(r-F.mean(1)),'rmse',np.sqrt(np.mean(residual**2)))
        print('coef',coef[:12])
        print('z',coef[:12]/se[:12])
        results[f'c_{noise}_{sig}']=r
np.savez('/work/robust_centers.npz',**results)
