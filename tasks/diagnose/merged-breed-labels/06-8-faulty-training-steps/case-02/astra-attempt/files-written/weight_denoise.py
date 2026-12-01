
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize
def denoise(F,rank,tau,lam,maxiter=500):
    n,p=F.shape
    a=1/np.sqrt(p)
    m=F.mean(1)
    u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
    ss=np.sqrt(np.maximum(s[:rank]**2-4*n*(a*a/3),.01))
    A=u[:,:rank]*np.sqrt(ss)
    B=np.sqrt(ss)[:,None]*vt[:rank]
    x=np.concatenate([m,A.ravel(),B.ravel()])
    def fun(x):
        loc=x[:n]; A=x[n:n+n*rank].reshape(n,rank); B=x[n+n*rank:].reshape(rank,p)
        C=B-B.mean(1,keepdims=True)
        res=F-loc[:,None]-A@C
        r=np.abs(res); hi=(a-r)/tau; lo=(-a-r)/tau
        lhi=log_ndtr(hi); llo=log_ndtr(lo)
        lp=lhi+np.log1p(-np.minimum(np.exp(llo-lhi),1-1e-15))
        logphi=-.5*hi**2-.5*np.log(2*np.pi)
        ratio=np.exp(np.minimum(logphi-lp,700))
        dres=np.sign(res)*ratio*(-np.expm1(-.5*(lo**2-hi**2)))/tau
        G=-dres
        value=-lp.sum()+.5*lam*((A*A).sum()+(B*B).sum())
        ga=G@C.T+lam*A
        gb=A.T@G
        gb=gb-gb.mean(1,keepdims=True)+lam*B
        grad=np.concatenate([G.sum(1),ga.ravel(),gb.ravel()])
        return value,grad
    opt=minimize(fun,x,jac=True,method='L-BFGS-B',
                 options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-5,'maxcor':15})
    x=opt.x
    loc=x[:n]; A=x[n:n+n*rank].reshape(n,rank); B=x[n+n*rank:].reshape(rank,p)
    B=B-B.mean(1,keepdims=True)
    return loc,A,B,opt.fun,opt.nit,opt.success
