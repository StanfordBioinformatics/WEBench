# WHY: Infer a low-dimensional kernel metric from folded-weight scale consistency,
# not from images, outputs, or activations. This is optimization on weights only.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
v=np.einsum("ac,ocuv->oauv",Q,w).reshape(32,3,15)
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
pos=np.stack([yy.ravel(),xx.ravel()],axis=1)
d=pos[:,None,:]-pos[None,:,:]
iy,ix=d[:,:,0]%N,d[:,:,1]%N
def covariance(alpha,fc,sigma):
    spec=(r2+fc*fc)**(-alpha/2)*np.exp(-4*np.pi**2*sigma*sigma*r2)
    cov=np.fft.ifft2(spec).real
    return cov[iy,ix]/cov[0,0]
def metric(theta,sigma,extra):
    alpha,logfc=theta[:2]
    lam=np.exp(theta[2:])
    C0=covariance(alpha,np.exp(logfc),sigma)
    C1=covariance(alpha+extra,np.exp(logfc),sigma)
    Cs=np.stack([C0,C1,C1])
    norms=np.einsum("oai,aij,oaj,a->o",v,Cs,v,lam)
    return norms,Cs,lam
results=[]
for extra in [0.,.5]:
    for sigma in [0.,.3,.5,.7]:
        def fun(theta):
            norms,_,_=metric(theta,sigma,extra)
            return np.log(norms)
        init=np.array([3.,np.log(1/64),np.log(3.),np.log(.14),np.log(.035)])
        fit=least_squares(fun,init,bounds=([1.5,np.log(1/256),-4,-8,-8],[4.5,np.log(1/8),4,2,2]),
                          max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        norms,Cs,lam=metric(fit.x,sigma,extra)
        spread=np.sqrt(np.mean(np.log(norms)**2))
        rec=(spread,sigma,extra,fit.x,Cs,lam,norms)
        results.append(rec)
        print("spread %.5f blur %.2f chroma-extra %.2f alpha %.4f fc %.6f eigen-scales %s"%
              (spread,sigma,extra,fit.x[0],np.exp(fit.x[1]),np.array2string(lam,precision=4)))
results.sort(key=lambda t:t[0])
best=results[0]
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("Best quadratic norms:",best[6])
print("Best spatial correlations:",best[4][:,7,:])
print("Best colour covariance:\n",Q.T@np.diag(best[5])@Q)
print("Best filter metric includes no network executions.")
np.savez("/work/metric_diagnostics.npz",Q=Q,coords=pos,
         spreads=np.array([t[0] for t in results]),
         sigma=np.array([t[1] for t in results]),extra=np.array([t[2] for t in results]),
         parameters=np.stack([t[3] for t in results]),
         covariances=np.stack([t[4] for t in results]),
         colour_scales=np.stack([t[5] for t in results]))
