
import numpy as np
def spatial_operators(blur, side=64):
    # Distributions of coordinate differences, averaged over convolution sites.
    radius=14
    def refl(t):
        t=np.asarray(t)%(2*side-2)
        return np.where(t<side,t,2*side-2-t)
    def one(offsets, mode):
        out=np.zeros((len(offsets),len(offsets),2*radius+1))
        for center in range(0,side,2):
            for i,oi in enumerate(offsets):
                qi=center+oi
                if not 0<=qi<side: continue
                ai=np.array([qi]) if mode[0]=="0" else refl(qi+np.arange(-5,6))
                wi=np.ones(1) if mode[0]=="0" else blur
                for j,oj in enumerate(offsets):
                    qj=center+oj
                    if not 0<=qj<side: continue
                    aj=np.array([qj]) if mode[1]=="0" else refl(qj+np.arange(-5,6))
                    wj=np.ones(1) if mode[1]=="0" else blur
                    dif=ai[:,None]-aj[None,:]
                    np.add.at(out[i,j], (dif+radius).ravel(),
                              (wi[:,None]*wj[None,:]).ravel()/(side//2))
        return out
    result={}
    for mode in ["00","0b","bb"]:
        result[mode]=(one([-1,0,1],mode),one([-2,-1,0,1,2],mode))
    P=np.einsum("ij,kl->ikjl",result["00"][0].sum(-1),
                result["00"][1].sum(-1)).reshape(15,15)
    mask=np.diag(P)
    return result,P,mask
def covariance_grid(alpha,cutoff,N=256):
    f=2*np.pi*np.fft.fftfreq(N)
    lam=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
    spec=(cutoff**2+lam)**(-alpha/2)
    r=np.fft.ifft2(spec).real
    return r/r[0,0]
def spatial_matrices(r,ops):
    N=len(r); d=np.arange(-14,15)
    R=r[d[:,None]%N,d[None,:]%N]
    return {mode:np.einsum("ijh,hw,klw->ikjl",h,R,w,optimize=True).reshape(15,15)
            for mode,(h,w) in ops.items()}
def unpack_cholesky(t):
    L=np.zeros((3,3))
    L[np.tril_indices(3)]=t
    L[np.diag_indices(3)]=np.exp(L[np.diag_indices(3)])
    return L@L.T
def pack_cholesky(C):
    L=np.linalg.cholesky(C)
    L[np.diag_indices(3)]=np.log(L[np.diag_indices(3)])
    return L[np.tril_indices(3)]
