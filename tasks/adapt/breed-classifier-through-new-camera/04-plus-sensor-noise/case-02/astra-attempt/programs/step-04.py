# WHY: Construct covariance/transfer matrices of spatial operators, including
# padding and reflection. Refine a normalization metric from weight norms only.
import numpy as np
from scipy.optimize import least_squares
from pathlib import Path

code = r'''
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
'''
Path("/work/operator_design.py").write_text(code)
exec(code)
K=np.asarray(W["conv1_w"]).reshape(32,3,15)
ops,P,mask=spatial_operators(np.asarray(W["cam_blur"]))
G=np.einsum("ica,a->ic",K,mask)
coef=np.linalg.lstsq(np.column_stack([-G,np.ones(32)]),W["conv1_b"],rcond=None)[0]
mu=coef[:3]
H=P-mask[:,None]*mask[None,:]
Qmean=np.einsum("ica,c,ab,d,idb->i",K,mu,H,mu,K,optimize=True)
print("Padding-aware intensity center",.5+.25*mu,"common BN offset",coef[3])
C0=np.load("/work/spatial_prior.npz")["C"]
x0=np.r_[pack_cholesky(C0),3.4,np.log(2*np.pi/64)]
def residual(t):
    C=unpack_cholesky(t[:6])
    r=covariance_grid(t[6],np.exp(t[7]))
    # Only the source spatial metric is needed for weight normalization.
    pos=np.array([(i,j) for i in range(3) for j in range(5)])
    dy=pos[:,0,None]-pos[None,:,0]; dx=pos[:,1,None]-pos[None,:,1]
    R00=r[dy%len(r),dx%len(r)]*P
    Q=np.einsum("ica,cd,ab,idb->i",K,C,R00,K,optimize=True)+Qmean
    return .5*np.log(Q)
for loss in ["linear","soft_l1"]:
    res=least_squares(residual,x0,
        bounds=(np.r_[np.full(6,-8),1.5,np.log(2*np.pi/256)],
                np.r_[np.full(6,8),4.8,np.log(2*np.pi/24)]),
        loss=loss,f_scale=.07,max_nfev=250,
        ftol=1e-10,xtol=1e-10,gtol=1e-10)
    C=unpack_cholesky(res.x[:6])
    alpha=res.x[6]; cutoff=np.exp(res.x[7])
    r=covariance_grid(alpha,cutoff)
    mats=spatial_matrices(r,ops)
    print("\nWeight metric",loss,"alpha",alpha,"cutoff",cutoff,
          "equivalent cutoff denominator",2*np.pi/cutoff)
    print("C",C)
    print("lag correlations",r[0,[1,2,3,4,8,12]])
    print("log norm RMS",np.sqrt(np.mean(res.fun**2)),
          "residuals",np.round(res.fun,3))
    if loss=="soft_l1":
        np.savez("/work/design_prior.npz",C=C,mu=mu,alpha=alpha,cutoff=cutoff,
                 mask=mask,P=P,H=H,R00=mats["00"],R0b=mats["0b"],Rbb=mats["bb"],
                 covariance=r,weight_norm_residual=res.fun)
