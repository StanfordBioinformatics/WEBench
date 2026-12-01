# WHY: Estimate row offsets of fc1 from a fixed frozen-weight basis under uniform-plus-Gaussian initialization noise.
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
C=z['conv6_w'].reshape(128,-1)
Uc,Sc,_=np.linalg.svd(C,full_matrices=False)
a=1/np.sqrt(128)
mask=~((F.std(1)<.053)&(F.mean(1)<0))
for rank in [6,8,10,12,16]:
    basis=Uc[:,:rank].T
    basis=basis-basis.mean(1,keepdims=True)
    for tau in [.01,.02,.03]:
        design=np.column_stack([np.ones(128),basis.T])
        initial=np.linalg.lstsq(design,F.T,rcond=None)[0].T
        def fun(par):
            co=par.reshape(128,rank+1)
            residual=F-co@design.T
            r=np.abs(residual); hi=(a-r)/tau; lo=(-a-r)/tau
            lhi=log_ndtr(hi); llo=log_ndtr(lo)
            lp=lhi+np.log1p(-np.minimum(np.exp(llo-lhi),1-1e-15))
            dr=np.sign(residual)*np.exp(-.5*hi**2-.5*np.log(2*np.pi)-lp)*(-np.expm1(-.5*(lo**2-hi**2)))/tau
            penalty=10*np.sum(co[:,1:]**2)
            grad=-dr@design
            grad[:,1:]+=20*co[:,1:]
            return -lp.sum()+penalty,grad.ravel()
        opt=minimize(fun,initial.ravel(),jac=True,method='L-BFGS-B',
                     options={'maxiter':350,'ftol':1e-10,'gtol':1e-5})
        co=opt.x.reshape(128,rank+1); loc=co[:,0]
        Q=np.linalg.qr(np.column_stack([np.ones(mask.sum()),co[mask,1:],b[mask]]))[0]
        y=loc[mask]-Q@(Q.T@loc[mask]); X=V[:,mask].T-Q@(Q.T@V[:,mask].T)
        coeff=np.linalg.lstsq(X,y,rcond=None)[0]
        err=y-X@coeff
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(err**2)/(mask.sum()-12-Q.shape[1]))
        print('rank/tau',rank,tau,'success',opt.success,'residsd',err.std(),'coefs',coeff,'se',se)
        np.savez(f'/work/trunk_basis_{rank}_{tau}.npz',loc=loc,co=co,basis=basis)
