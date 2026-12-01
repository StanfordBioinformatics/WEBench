# WHY: Refine coefficient centering and covariance geometry to account for the specified zero padding, without evaluating any image.
import numpy as np
from scipy.optimize import least_squares
from functools import lru_cache
D=np.load("/work/source_weights.npz")
K=D["conv1_w"].reshape(32,3,15)
xy=np.array([(i-1,j-2) for i in range(3) for j in range(5)])
centers=np.array([(i,j) for i in range(0,64,2) for j in range(0,64,2)])
positions=centers[:,None,:]+xy[None,:,:]
masks=np.all((positions>=0)&(positions<64),axis=2).astype(float)
mask_mean=masks.mean(axis=0)
mask_joint=masks.T@masks/len(masks)
mask_cov=mask_joint-np.outer(mask_mean,mask_mean)

S=np.einsum("ocp,p->oc",K,mask_mean)
A=np.column_stack([-S,np.ones(32)])
theta=np.linalg.lstsq(A,D["conv1_b"],rcond=None)[0]
mu=theta[:3]
km=np.einsum("ocp,c->op",K,mu)
boundary_mean_var=np.einsum("op,pq,oq->o",km,mask_cov,km)
print("padding-aware pixel color center:",.5+.25*mu)
print("bias remainder, residual RMS:",theta[3],
      np.sqrt(np.mean((D["conv1_b"]-A@theta)**2)))

U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U/=np.linalg.norm(U,axis=1,keepdims=True)
KU=np.einsum("ocp,dc->odp",K,U)
delta=xy[:,None,:]-xy[None,:,:]
N=256
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
radius2=fx*fx+fy*fy

@lru_cache(maxsize=128)
def forms(alpha,logcut):
    spec=(radius2+np.exp(2*logcut))**(-alpha)
    ac=np.fft.ifft2(spec).real
    ac/=ac[0,0]
    R=ac[delta[:,:,0]%N,delta[:,:,1]%N]*mask_joint
    return np.einsum("oap,pq,obq->oab",KU,R,KU)

def unpack(t):
    L=np.diag(np.exp(t[2:5]))
    L[1,0],L[2,0],L[2,1]=t[5:8]
    return L@L.T

def residual(t):
    return (np.einsum("oab,ab->o",forms(float(t[0]),float(t[1])),unpack(t))
            +boundary_mean_var-1)

old=np.load("/work/filter_metric.npz")
LC=np.linalg.cholesky(U@old["Sigma"]@U.T)
initial=np.r_[float(old["alpha"]),np.log(float(old["cutoff"])),
              np.log(np.diag(LC)),LC[1,0],LC[2,0],LC[2,1]]
lower=np.r_[.8,np.log(.01),[-4.,-4.,-4.],[-2.,-2.,-2.]]
upper=np.r_[2.2,np.log(.4),[2.,2.,2.],[2.,2.,2.]]
fit=least_squares(residual,initial,bounds=(lower,upper),max_nfev=200,
                  ftol=1e-10,xtol=1e-10,gtol=1e-10)
alpha,cutoff=fit.x[0],np.exp(fit.x[1])
Sigma=U.T@unpack(fit.x)@U
spec=(radius2+cutoff**2)**(-alpha)
spec/=spec.mean()
ac=np.fft.ifft2(spec).real
print("spectral alpha, cutoff:",alpha,cutoff)
print("metric residual RMS:",np.sqrt(np.mean(fit.fun**2)))
print("RGB metric:\n",Sigma)
print("pixel standard deviations:",.25*np.sqrt(np.diag(Sigma)))
print("spatial correlations:",ac[0,:6])
print("squared filter metric norms:",np.round(fit.fun+1,3))
np.savez("/work/final_metric.npz",center=mu,Sigma=Sigma,
         alpha=alpha,cutoff=cutoff,spectrum=spec,
         spatial_covariance=ac,xy=xy,mask_mean=mask_mean,
         mask_joint=mask_joint,mask_cov=mask_cov,
         squared_filter_norms=fit.fun+1)
