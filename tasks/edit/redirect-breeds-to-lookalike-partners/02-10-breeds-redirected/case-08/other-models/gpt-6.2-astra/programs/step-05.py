# WHY: Build weight-space direction and outer-product descriptors of the late ReLU filters, and inspect the pair contrasts in that geometry.
import numpy as np
path='/work/geometry.py'
open(path,'w').write(r'''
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
''')
exec(open(path).read())
np.set_printoptions(precision=3,suppress=True)
B=W['fc2_w']; b=W['fc2_b']
s,t=W['redirect'].astype(int).T; D=(B[t]-B[s])/2; M=(B[t]+B[s])/2
R=getR(W)
rad,L,Q=descriptors(W,R)
v=D@L; q=D@Q; nv=np.linalg.norm(v,axis=1); nq=np.linalg.norm(q,axis=1)
print('conv6 metric top eigenvalues',np.linalg.eigvalsh(R)[-12:])
print('contrasts (source, target, signed-axis norm, even-axis norm, DC/combined norm)')
print(np.stack([s,t,nv,nq,(D@rad+(b[t]-b[s])/4)/np.hypot(nv,nq)],axis=1))
print('fc1 radial loading pct',np.percentile(rad,[0,10,50,90,100]))
print('fc1 directional norms median',np.median(np.linalg.norm(L,axis=1)),np.median(np.linalg.norm(Q,axis=1)))
