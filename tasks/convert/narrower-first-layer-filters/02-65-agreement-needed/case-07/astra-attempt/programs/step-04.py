# WHY: Choose a spatial metric by comparing only norms of supplied weight tensors,
# then examine sum-preserving, norm-preserving kernel projection.
import numpy as np
from scipy.fft import ifft2
z=np.load("/work/source_weights.npz")
w=z["conv1_w"].reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel=np.flatnonzero(np.abs(xy[:,1])<=1)
dy=xy[:,None,0]-xy[None,:,0]
dx=xy[:,None,1]-xy[None,:,1]
N=256
f=np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
sinc=np.sinc(f[:,None])*np.sinc(f[None,:])
lum=w.sum(axis=1)/np.sqrt(3)
chrw=w-lum[:,None,:]/np.sqrt(3)
outnorm=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
records=[]
for aa in [0,2,4,6]:
    group=[]
    for alpha in np.arange(2.0,3.401,.05):
        power=(r2+(1/64)**2)**(-alpha/2)*sinc**aa
        cov=ifft2(power).real
        cov/=cov[0,0]
        C=cov[dy%N,dx%N]
        el=np.einsum("oi,ij,oj->o",lum,C,lum)
        ec=np.einsum("oci,ij,ocj->o",chrw,C,chrw)
        for rho in np.arange(.80,.981,.005):
            norm=np.sqrt((1+2*rho)*el+(1-rho)*ec)
            score=np.std(np.log(norm/outnorm))
            group.append((score,alpha,aa,rho))
    best=min(group)
    records.extend(group)
    print("Best within lowpass order",aa,":",
          dict(log_spread=round(best[0],5),alpha=round(best[1],3),rho=round(best[3],3)))
best=min(records)
score,alpha,aa,rho=best
print("Best weight-only diagnostic:", best)
power=(r2+(1/64)**2)**(-alpha/2)*sinc**aa
cov=ifft2(power).real
cov/=cov[0,0]
C=cov[dy%N,dx%N]
Q=C[np.ix_(sel,sel)]
P=np.linalg.solve(Q,C[sel,:])
anchor=np.linalg.solve(Q,np.ones(9))
anchor/=anchor.sum()
P+=np.outer(anchor,np.ones(15)-P.sum(axis=0))
projected=np.einsum("ij,ocj->oci",P,w)
base=w.sum(axis=2)[:,:,None]*anchor[None,None,:]
residual=projected-base
def energy(v,metric):
    return ((1-rho)*np.einsum("oci,ij,ocj->o",v,metric,v)
            +rho*np.einsum("oi,ij,oj->o",v.sum(axis=1),metric,v.sum(axis=1)))
es=energy(w,C)
eb=energy(base,Q)
er=energy(residual,Q)
factors=np.sqrt(np.maximum(es-eb,0)/np.maximum(er,1e-30))
print("Metric correlations dx1, dx2, diagonal:",cov[0,1],cov[0,2],cov[1,1])
print("Norm correction factors:",np.round(factors,3))
print("Infeasible fixed-sum norm constraints:",np.flatnonzero(es<eb))
print("Outer middle-row redistribution:\n",np.round(P[:,5].reshape(3,3),4))
np.savez("/work/metric_diagnostic.npz",C=C,Q=Q,P=P,anchor=anchor,
         alpha=alpha,lowpass=aa,rho=rho,
         source_energy=es,base_energy=eb,residual_energy=er,factors=factors)
