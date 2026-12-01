# WHY: Fit a positive stationary metric to supplied filter coefficients only; no inputs, outputs, or activations are used.
import numpy as np
from scipy.optimize import least_squares
from functools import lru_cache
D=np.load("/work/source_weights.npz")
K=D["conv1_w"].reshape(32,3,15)
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U/=np.linalg.norm(U,axis=1,keepdims=True)
KU=np.einsum("ocp,dc->odp",K,U)
xy=np.array([(i-1,j-2) for i in range(3) for j in range(5)])
delta=xy[:,None,:]-xy[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
radius2=fx*fx+fy*fy

@lru_cache(maxsize=128)
def metric_forms(alpha, logcut):
    spec=(radius2+np.exp(2*logcut))**(-alpha)
    ac=np.fft.ifft2(spec).real
    ac/=ac[0,0]
    R=ac[delta[:,:,0]%N,delta[:,:,1]%N]
    return np.einsum("oap,pq,obq->oab",KU,R,KU)

def unpack(t):
    L=np.diag(np.exp(t[2:5]))
    L[1,0],L[2,0],L[2,1]=t[5:8]
    return L@L.T

def residual(t):
    return np.einsum("oab,ab->o",metric_forms(float(t[0]),float(t[1])),unpack(t))-1

initial=np.r_[1.45,np.log(.05),.5*np.log([3.3,.06,.13]),[0.,0.,0.]]
lower=np.r_[.8,np.log(.01),[-4.,-4.,-4.],[-2.,-2.,-2.]]
upper=np.r_[2.2,np.log(.4),[2.,2.,2.],[2.,2.,2.]]
fit=least_squares(residual,initial,bounds=(lower,upper),
                  max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10)
alpha,cutoff=fit.x[0],np.exp(fit.x[1])
Sigma=U.T@unpack(fit.x)@U
spec=(radius2+cutoff**2)**(-alpha)
spec/=spec.mean()
ac=np.fft.ifft2(spec).real
print("converged:",fit.success,fit.message)
print("spectral exponent parameter:",alpha,"cutoff:",cutoff)
print("coefficient-metric residual RMS:",np.sqrt(np.mean(fit.fun**2)))
print("RGB metric:\n",Sigma)
print("RGB standard deviations in pixel units:",np.sqrt(np.diag(Sigma))*.25)
print("color correlations:\n",Sigma/np.sqrt(np.outer(np.diag(Sigma),np.diag(Sigma))))
print("spatial correlations at offsets 0..5:",ac[0,:6])
print("squared filter metric norms:",np.round(fit.fun+1,3))
np.savez("/work/filter_metric.npz",alpha=alpha,cutoff=cutoff,
         Sigma=Sigma,spectrum=spec,spatial_covariance=ac,
         filter_squared_norms=fit.fun+1)
