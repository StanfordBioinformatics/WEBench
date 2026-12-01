
import numpy as np
from math import factorial
from scipy.special import ndtr,eval_hermitenorm
def corr(C):
    return C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
def coords(W):
    G=np.load('/work/coord.npz')
    m=G['mu']; S=G['S']
    v=W['conv6_w']; X=v.reshape(128,-1); Y=v.sum((2,3))
    c=np.clip((corr(X@X.T)+corr(Y@Y.T))*.5,-1,1)
    prior=(np.sqrt(1-c*c)+(np.pi-np.arccos(c))*c-1)/(np.pi-1)
    # Shrink synthetic texture anisotropy toward filter-based correlations and common channel scales.
    scale=.72*S.diagonal()**.5+.28*np.mean(S.diagonal())**.5
    C=(.58*corr(S)+.39*prior+.03*np.eye(128))*np.outer(scale,scale)
    center=.72*m+.28*m.mean()
    return center,C
def signature(B,m,maxorder):
    s=np.linalg.norm(B,axis=1); n=B/s[:,None]; t=m/s
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi); gate=ndtr(t)
    k=[s*phi+m*gate,s*gate]
    for j in range(2,maxorder+1):
        k.append(s*phi*eval_hermitenorm(j-2,-t)/np.sqrt(float(factorial(j))))
    return n,np.array(k)
