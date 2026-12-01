# WHY: Obtain a weight-derived normalization metric by comparing first-layer
# quadratic weight norms, not activations or behavior on any inputs.
import numpy as np
from scipy.optimize import least_squares
K=np.asarray(W["conv1_w"]).reshape(32,3,15)
N=256
f=2*np.pi*np.fft.fftfreq(N)
lam=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
pos=np.array([(i,j) for i in range(3) for j in range(5)])
dy=pos[:,0,None]-pos[None,:,0]
dx=pos[:,1,None]-pos[None,:,1]
def metric(alpha, cutoff):
    P=(cutoff**2+lam)**(-alpha/2)
    r=np.fft.ifft2(P).real
    r/=r[0,0]
    R=r[dy%N,dx%N]
    M=np.einsum("ica,ab,idb->icd",K,R,K)
    return M,r
def unpack(t):
    L=np.zeros((3,3))
    L[np.tril_indices(3)]=t
    L[np.diag_indices(3)]=np.exp(L[np.diag_indices(3)])
    return L@L.T
Cinit=.94*np.ones((3,3))+.06*np.eye(3)
L=np.linalg.cholesky(Cinit)
L[np.diag_indices(3)]=np.log(L[np.diag_indices(3)])
tinit=L[np.tril_indices(3)]
best=None
for cutoff_den in [64,128,256]:
    cutoff=2*np.pi/cutoff_den
    def fun(t):
        C=unpack(t[:6])
        M,_=metric(t[6],cutoff)
        Q=np.einsum("icd,cd->i",M,C)
        return .5*np.log(np.maximum(Q,1e-20))
    res=least_squares(fun,np.r_[tinit,2.8],
                      bounds=(np.r_[np.full(6,-8.),1.5],
                              np.r_[np.full(6,8.),4.0]),
                      max_nfev=250,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    C=unpack(res.x[:6])
    M,r=metric(res.x[6],cutoff)
    print("\ncutoff denominator",cutoff_den, "alpha",res.x[6],
          "log weight-norm RMS",np.sqrt(np.mean(res.fun**2)))
    print("C\n",C)
    print("RGB standard deviations in raw pixel units",np.sqrt(np.diag(C))/4)
    print("correlations\n",C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]))
    print("spatial covariance at 1,2,4,8",r[0,[1,2,4,8]])
    print("weight norm residual",np.round(res.fun,3))
    if cutoff_den==128:
        np.savez("/work/spatial_prior.npz",C=C,alpha=res.x[6],cutoff=cutoff,N=N,
                 norm_residual=res.fun)
