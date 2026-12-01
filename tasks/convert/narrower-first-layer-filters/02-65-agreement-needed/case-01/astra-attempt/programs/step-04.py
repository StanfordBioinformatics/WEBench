# WHY: Diagnose analytic spectral priors using only folded-weight energies and downstream weight norms.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
v=D["conv2_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
xy=np.array([(r,c) for r in range(-1,2) for c in range(-2,3)])
delta=xy[:,None,:]-xy[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
def covariance(alpha,blur):
    ps=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cv=np.fft.ifft2(ps).real
    cv/=cv[0,0]
    return cv[delta[:,:,0]%N,delta[:,:,1]%N]
proxies={
    "folded conv2":np.sum(v*v,axis=(0,2,3)),
    "row-normalized conv2":np.sum((v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True)))**2,axis=(0,2,3))
}
for name,d in proxies.items():
  d=d/np.exp(np.mean(np.log(d)))
  for blur in [0.,0.25,0.4]:
    def residual(p):
      K=covariance(p[0],blur)
      e=np.einsum("oki,ij,okj->ok",wc,K,wc)
      coeff=np.array([1,np.exp(p[1]),np.exp(p[2])])
      ratio=np.log(e@coeff)-np.log(d)
      return ratio-ratio.mean()
    fit=least_squares(residual,[2.8,np.log(.05),np.log(.01)],
                      bounds=([2.,np.log(.002),np.log(.0005)],
                              [3.6,np.log(.3),np.log(.15)]))
    print(name,"blur",blur,"alpha",round(fit.x[0],4),
          "relative colour eigenvalues",np.round(np.exp(fit.x[1:]),5),
          "log scatter",round(np.sqrt(np.mean(fit.fun**2)),4))
# Explicitly quantify geometry's covariance change for a representative prior.
K=covariance(2.8,0.25)
print("representative spatial correlations at horizontal distances 0..4:",np.round(K[7,5:10],5))
valid=[]
for i in range(32):
  for j in range(32):
    p=xy+np.array([2*i,2*j])
    valid.append(np.all((p>=0)&(p<64),axis=1))
valid=np.asarray(valid,dtype=float)
Kpad=K*(valid.T@valid/len(valid))
coeff=np.array([1,.05,.01])
ei=np.einsum("oki,ij,okj,k->o",wc,K,wc,coeff)
ep=np.einsum("oki,ij,okj,k->o",wc,Kpad,wc,coeff)
print("padding/interior spectral energies:",np.round(ep/ei,3))
