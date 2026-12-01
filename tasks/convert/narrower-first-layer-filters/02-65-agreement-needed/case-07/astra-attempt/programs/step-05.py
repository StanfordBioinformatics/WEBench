# WHY: Incorporate exact kernel-support masks and construct a robust weight-only metric.
# Validity masks describe coordinates, not image values or network activations.
import numpy as np
from scipy.fft import ifft2
z=np.load("/work/source_weights.npz")
w=z["conv1_w"].reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel=np.flatnonzero(np.abs(xy[:,1])<=1)
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
coords=centres[:,None,:]+xy[None,:,:]
valid=np.all((coords>=0)&(coords<64),axis=2).astype(np.float64)
occupancy=valid.T@valid/len(centres)
dy=xy[:,None,0]-xy[None,:,0]
dx=xy[:,None,1]-xy[None,:,1]
N=256
f=np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
sinc=np.sinc(f[:,None])*np.sinc(f[None,:])
lum=w.sum(axis=1)/np.sqrt(3)
chrw=w-lum[:,None,:]/np.sqrt(3)
outnorm=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
chosen=[]
for aa in [0,2,4]:
    best=None
    for alpha in np.arange(2.4,3.401,.025):
        power=(r2+(1/64)**2)**(-alpha/2)*sinc**aa
        cov=ifft2(power).real
        cov/=cov[0,0]
        C=cov[dy%N,dx%N]*occupancy
        el=np.einsum("oi,ij,oj->o",lum,C,lum)
        ec=np.einsum("oci,ij,ocj->o",chrw,C,chrw)
        for rho in np.arange(.85,.951,.005):
            norm=np.sqrt((1+2*rho)*el+(1-rho)*ec)
            score=np.std(np.log(norm/outnorm))
            if best is None or score<best[0]:
                best=(score,alpha,aa,rho,C.copy(),cov[dy%N,dx%N].copy())
    chosen.append(best)
    print("Padding-aware diagnostic:",
          {"lowpass":aa,"alpha":round(best[1],3),"rho":round(best[3],3),
           "log_norm_ratio_spread":round(best[0],5)})
# A shared spatial transform is retained, using the mean metric and mean RGB correlation.
C=np.mean([v[4] for v in chosen],axis=0)
C_interior=np.mean([v[5] for v in chosen],axis=0)
rho=float(np.mean([v[3] for v in chosen]))
Q=C[np.ix_(sel,sel)]
anchor=np.linalg.solve(Q,np.ones(9))
anchor/=anchor.sum()
P=np.linalg.solve(Q,C[sel,:])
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
print("Mean RGB correlation:",rho)
print("Interior adjacent-pixel metric coefficient:",C_interior[7,8])
print("Norm-correction factors:",np.round(factors,3))
print("Infeasible fixed-sum norm constraints:",np.flatnonzero(es<eb))
print("Middle-row left-outer redistribution:\n",np.round(P[:,5].reshape(3,3),4))
print("Middle-row right-outer redistribution:\n",np.round(P[:,9].reshape(3,3),4))
np.savez("/work/final_metric.npz",C=C,C_interior=C_interior,Q=Q,P=P,
         anchor=anchor,rho=rho,factors=factors,
         parameters=np.array([v[:4] for v in chosen]),occupancy=occupancy)
