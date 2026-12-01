
import numpy as np
from scipy.special import ndtr, owens_t

def gaussian_relu_moments(g, be, R):
    # Population moments only; no input examples or network evaluations.
    a=be/g
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    q=phi+a*ndtr(a)
    mean=g*q
    i,j=np.triu_indices(len(g),1)
    aa,bb=a[i],a[j]
    r=np.clip(R[i,j],-1,1)
    ss=np.sqrt(np.maximum(1-r*r,1e-30))
    prob=(ndtr(aa)+ndtr(bb))/2 \
        -owens_t(aa,(bb/aa-r)/ss) \
        -owens_t(bb,(aa/bb-r)/ss) \
        -(1-np.sign(aa)*np.sign(bb))/4
    prob=np.clip(prob,0,1)
    e=(aa*bb+r)*prob \
        +aa*phi[j]*ndtr((aa-r*bb)/ss) \
        +bb*phi[i]*ndtr((bb-r*aa)/ss) \
        +ss/(2*np.pi)*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*ss*ss))
    pos=r>1-1e-12
    if np.any(pos):
        low=np.minimum(aa[pos],bb[pos])
        high=np.maximum(aa[pos],bb[pos])
        prob[pos]=ndtr(low)
        e[pos]=(1+aa[pos]*bb[pos])*ndtr(low)+high*np.exp(-low*low/2)/np.sqrt(2*np.pi)
    neg=r<-1+1e-12
    if np.any(neg):
        p=np.maximum(ndtr(aa[neg])+ndtr(bb[neg])-1,0)
        prob[neg]=p
        e[neg]=np.where(aa[neg]+bb[neg]>0,
             (aa[neg]*bb[neg]-1)*p+bb[neg]*phi[i[neg]]+aa[neg]*phi[j[neg]],0)
    C=np.empty_like(R)
    C[i,j]=g[i]*g[j]*(e-q[i]*q[j])
    C[j,i]=C[i,j]
    np.fill_diagonal(C,g*g*((1+a*a)*ndtr(a)+a*phi-q*q))
    return mean,C,prob
