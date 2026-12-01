
import numpy as np
from scipy.special import ndtr
def cor(g):
    s=np.sqrt(np.maximum(np.diag(g),1e-15))
    return g/s[:,None]/s[None,:]
def gram(X):
    X=X.reshape(len(X),-1)
    return X@X.T
def getR(W,upstream=0.5,dc=0.4,shrink=0.12):
    C=W['conv6_w'][:,:,:,0]
    E=W['conv5_w']; Y=(cor(gram(E))+cor(gram(E.sum((2,3)))))/2
    # Mix channel-isotropic and conv5-filter metrics. Use both spatially separate and DC loadings.
    def filtgram(Z):
        Z=Z.reshape(len(C),C.shape[1],-1)
        return ((1-upstream)*cor(gram(Z))+
                upstream*cor(np.einsum('ijp,jk,okp->io',Z,Y,Z,optimize=True)))
    R=(1-dc)*filtgram(C)+dc*filtgram(C.sum(2))
    return (1-shrink)*R+shrink*np.eye(len(R))
def outerrows(U):
    return (U[:,:,None]*U[:,None,:]).reshape(len(U),-1)
def descriptors(W,R,mg=0.40,gain=2.0,q_up=1.0):
    # Unit filter vectors in the normalized conv6 Gram metric.
    lam,S=np.linalg.eigh(R)
    U=S*np.sqrt(lam.clip(0))
    # Odd and even axis tensors for a half-wave rectifier (first two directional orders).
    c0=1/np.sqrt(2*np.pi)
    L6=.5*U
    Q6=(c0/np.sqrt(2))*outerrows(U)
    A=W['fc1_w']
    V=A@L6
    Sg=.25*R+(c0**2/2)*R**2+(0.25-1.5*c0**2)*np.eye(len(R))
    n=np.sqrt(np.einsum('ij,ij->i',A@Sg,A))
    # DC loading of fc1 rows relative to their directional norm; biases in conv6-scale units.
    off=mg*A.sum(1)+W['fc1_b']/gain
    r=off/n
    gate=ndtr(r)
    phi=c0*np.exp(-r*r/2)
    L=gate[:,None]*V
    Q=(phi/(np.sqrt(2)*n))[:,None]*outerrows(V) + q_up*gate[:,None]*(A@Q6)
    radial=phi*n+gate*off
    return radial,L,Q
