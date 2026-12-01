# WHY: Refine the analytic color covariance using only source filter tensors and a folded-BN normalization objective.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/spectral_design.npz")
K=np.asarray(W["conv1_w"])
n=128
F=np.fft.fft2(K,s=(n,n),axes=(-2,-1))
pairs=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
gram=np.stack([(F[:,i]*F[:,j].conj()).real*(1 if i==j else 2)
               for i,j in pairs],axis=1)
f=d["frequency"]
wy,wx=np.meshgrid(f,f,indexing="ij")
r2=wx*wx+wy*wy
rho=d["theta"][1]; amp=np.exp(d["theta"][2])
C0=amp*((1-rho)*np.eye(3)+rho*np.ones((3,3)))
L0=np.linalg.cholesky(C0)
start=np.array([d["theta"][0],np.log(L0[0,0]),L0[1,0],np.log(L0[1,1]),
                L0[2,0],L0[2,1],np.log(L0[2,2])])
def unpack(t):
    L=np.array([[np.exp(t[1]),0,0],[t[2],np.exp(t[3]),0],
                [t[4],t[5],np.exp(t[6])]])
    return L@L.T
def quantities(t):
    C=unpack(t)
    p=(r2+(2*np.pi/64)**2)**(-t[0]/2)
    p/=p.mean()
    M=np.mean(gram*p[None,None,:,:],axis=(-2,-1))
    cv=np.array([C[i,j] for i,j in pairs])
    energy=M@cv
    return C,p,energy
def residual(t):
    C,p,e=quantities(t)
    # Small fixed shrinkage term; it discourages unstable color-covariance changes.
    base=np.linalg.solve(L0,C)@np.linalg.inv(L0.T)
    ev=np.linalg.eigvalsh(base)
    return np.r_[np.log(e),0.15*np.log(ev)]
sol=least_squares(residual,start,
                 bounds=([1.8,-3,-2,-3,-2,-2,-3],[4.0,1,2,1,2,2,1]),
                 max_nfev=120,xtol=1e-9,ftol=1e-9,gtol=1e-9)
C,p,e=quantities(sol.x)
corr=C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
print("refined exponent",sol.x[0])
print("RGB standardized covariance",C)
print("raw marginal standard deviations",np.sqrt(np.diag(C))/4)
print("RGB correlations",corr)
print("color covariance eigenvalues",np.linalg.eigvalsh(C))
print("weight-only log-energy dispersion",np.std(np.log(e)))
print("normalized filter energies",e)
np.savez("/work/refined_spectral_design.npz",mean=d["mean"],exponent=sol.x[0],
         color_cov=C,power=p,frequency=f,source_energy=e)
