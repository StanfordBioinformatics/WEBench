# WHY: Refine weight-derived normalization using exact first-layer padding geometry, without evaluating a network.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/refined_spectral_design.npz")
K=np.asarray(W["conv1_w"]).reshape(32,3,15)
b=np.asarray(W["conv1_b"])
oy,ox=np.meshgrid(np.arange(0,64,2),np.arange(0,64,2),indexing="ij")
sy=np.repeat(np.arange(-1,2),5); sx=np.tile(np.arange(-2,3),3)
py=oy.reshape(-1,1)+sy; px=ox.reshape(-1,1)+sx
valid=((py>=0)&(py<64)&(px>=0)&(px<64)).astype(float)
fraction=valid.mean(0)
joint=valid.T@valid/len(valid)
mask_cov=joint-np.outer(fraction,fraction)
sums=np.einsum("ocs,s->oc",K,fraction)
center_solution=np.linalg.lstsq(np.column_stack((-sums,np.ones(32))),b,rcond=None)[0]
mu=center_solution[:3]
mean_var=np.einsum("ocs,c,d,st,odt->o",K,mu,mu,mask_cov,K,optimize=True)
f=d["frequency"]
wy,wx=np.meshgrid(f,f,indexing="ij")
r2=wy*wy+wx*wx
dy=(sy[:,None]-sy[None,:])%128
dx=(sx[:,None]-sx[None,:])%128
C0=d["color_cov"]; L0=np.linalg.cholesky(C0)
start=np.array([float(d["exponent"]),np.log(L0[0,0]),L0[1,0],np.log(L0[1,1]),
                L0[2,0],L0[2,1],np.log(L0[2,2])])
def unpack(t):
    L=np.array([[np.exp(t[1]),0,0],[t[2],np.exp(t[3]),0],
                [t[4],t[5],np.exp(t[6])]])
    return L@L.T
def quantities(t):
    C=unpack(t)
    p=(r2+(2*np.pi/64)**2)**(-t[0]/2); p/=p.mean()
    c=np.fft.ifft2(p).real
    G=c[dy,dx]*joint
    energy=np.einsum("ocs,cd,st,odt->o",K,C,G,K,optimize=True)+mean_var
    return C,p,energy
def residual(t):
    C,p,e=quantities(t)
    ev=np.linalg.eigvalsh(np.linalg.solve(L0,C)@np.linalg.inv(L0.T))
    return np.r_[np.log(e),.15*np.log(ev)]
sol=least_squares(residual,start,
                 bounds=([1.8,-3,-2,-3,-2,-2,-3],[4.,1,2,1,2,2,1]),
                 xtol=1e-10,ftol=1e-10,gtol=1e-10,max_nfev=120)
C,p,energy=quantities(sol.x)
print("padding-aware standardized RGB center",mu)
print("bias residual RMS",np.sqrt(np.mean((b-np.column_stack((-sums,np.ones(32)))@center_solution)**2)))
print("spectral exponent",sol.x[0])
print("RGB covariance",C)
print("weight-only log-energy dispersion",np.std(np.log(energy)))
np.savez("/work/final_prior.npz",mean=mu,color_cov=C,power=p,frequency=f,
         exponent=sol.x[0],fraction=fraction,joint=joint,mask_cov=mask_cov)
