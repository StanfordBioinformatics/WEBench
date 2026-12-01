
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
def gaussian_pair_prob(t, corr):
    corr=np.clip(corr,-1,1)
    theta=np.arcsin(corr)
    u,w=leggauss(96)
    aa=t[:,None]; bb=t[None,:]
    out=ndtr(aa)*ndtr(bb)
    integ=np.zeros_like(corr)
    for uk,wk in zip(u,w):
        th=.5*(uk+1)*theta
        r=np.sin(th)
        den=np.maximum(1-r*r,1e-15)
        integ += wk*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*den))
    out += theta*integ/(4*np.pi)
    np.fill_diagonal(out,ndtr(t))
    return (out+out.T)/2
