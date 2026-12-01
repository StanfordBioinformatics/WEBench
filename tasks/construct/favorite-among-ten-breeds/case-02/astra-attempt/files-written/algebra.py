
import numpy as np
from scipy.optimize import lsq_linear

def stencil(kh,kw,dilation=1):
    return np.array([(dilation*(i-kh//2),dilation*(j-kw//2))
                     for i in range(kh) for j in range(kw)],float)

def smooth_gram(p,q,length=1.5):
    d=((p[:,None,:]-q[None,:,:])**2).sum(-1)
    # A fixed, positive-definite multiscale smoothness norm on spatial kernels.
    return .15*(d<1.e-12)+.55*np.exp(-d/(2*length**2))+.30*np.exp(-d/(2*(3*length)**2))

def project_kernel(w,srcpos,dstpos,length=1.5):
    c=smooth_gram(dstpos,dstpos,length)
    cross=smooth_gram(dstpos,srcpos,length)
    p=np.linalg.solve(c,cross)
    return np.einsum('ois,ts->oit',w.reshape(w.shape[0],w.shape[1],-1),p)

def valid_sum(w,size,dilation=1,groups=1):
    out,inc,kh,kw=w.shape
    k=np.zeros((out,inc*groups))
    for i in range(kh):
        for j in range(kw):
            a=(1-abs(dilation*(i-kh//2))/size)*(1-abs(dilation*(j-kw//2))/size)
            for g in range(groups):
                sl=slice(g*out//groups,(g+1)*out//groups)
                k[sl,g*inc:(g+1)*inc]+=a*w[sl,:,i,j]
    return k

def centering(k,b,reg=.035):
    scalar=max(.02,float(-k.sum(1)@b/max(k.sum(1)@k.sum(1),1e-15)))
    lam=reg*np.trace(k.T@k)/k.shape[1]
    sol=lsq_linear(np.vstack([k,np.sqrt(lam)*np.eye(k.shape[1])]),
                   np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*scalar)],
                   bounds=(0,np.inf),tol=1e-11).x
    return sol
