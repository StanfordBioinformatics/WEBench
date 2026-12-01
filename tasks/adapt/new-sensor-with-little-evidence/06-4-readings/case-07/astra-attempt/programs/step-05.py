# WHY: Approximate marginalization of unresolved sensor uncertainty through
# weight-only Gaussian moment formulas; no network is evaluated at any input.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from numpy.polynomial.legendre import leggauss
S=np.load('/work/source.npz')
Q=np.load('/work/posterior_moments.npz')
base=np.load('/work/affine_candidate.npz')
Rz=Q['Rz']
W1=S['W1']; W2=S['W2']; b1=S['b1']
K=W1@W1.T
Kr=W1@Rz@W1.T
Ks=K-Kr
k2=np.pi/2
v1=np.maximum(np.diag(Kr),0)
d1=1/np.sqrt(1+k2*v1)

# Covariance of the slope-matched erf surrogate for tanh under an
# abstract Gaussian affine law. The integral uses only means/covariances.
# Cov = (2/pi) integral_0^asin(rho) exp(...) du.
nodes,weights=leggauss(48)
def gaussian_erf_cov(b,K):
    den=np.sqrt(1+k2*np.diag(K))
    t=np.sqrt(k2)*b/den
    rho=k2*K/(den[:,None]*den[None,:])
    ang=np.arcsin(np.clip(rho,-1,1))
    u=ang[:,:,None]*(nodes[None,None,:]+1)/2
    ti=t[:,None,None]; tj=t[None,:,None]
    exponent=-(ti*ti-2*ti*tj*np.sin(u)+tj*tj)/(2*np.cos(u)**2)
    cov=(ang/np.pi)*np.sum(np.exp(exponent)*weights,axis=2)
    return (cov+cov.T)/2

C1=gaussian_erf_cov(b1,K)
C1mean=gaussian_erf_cov(d1*b1,d1[:,None]*Ks*d1[None,:])
C1res=C1-C1mean
eig,vec=np.linalg.eigh((C1res+C1res.T)/2)
print("first-hidden residual covariance minimum eigenvalue",eig.min())
C1res=(vec*np.maximum(eig,0))@vec.T
v2=np.maximum(np.einsum('ij,jk,ik->i',W2,C1res,W2),0)
d2=1/np.sqrt(1+k2*v2)

out={k:np.array(base[k],dtype=np.float64) for k in base.files}
out['W1']=d1[:,None]*S['W1']
out['b1']=d1*S['b1']
out['W2']=d2[:,None]*S['W2']
out['b2']=d2*S['b2']
np.savez('/work/answer.npz',**out)
np.savez('/work/uncertainty_design.npz',d1=d1,d2=d2,v1=v1,v2=v2,C1res=C1res)
print("first-layer attenuation min/mean/max",d1.min(),d1.mean(),d1.max())
print("second-layer attenuation min/mean/max",d2.min(),d2.mean(),d2.max())
print("second-affine residual variance min/mean/max",v2.min(),v2.mean(),v2.max())
assert set(out)=={'mu','P','W1','b1','W2','b2','W3','b3'}
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
           for a in out.values())
print("saved /work/answer.npz")
