# WHY: Construct weight-derived covariance metrics analytically, without evaluating
# any network on a particular input or latent vector.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
D1,D2,e1,e2=[s[k] for k in ("D1","D2","e1","e2")]

def gaussian_positive_moments(mean,cov):
    sd=np.sqrt(np.maximum(np.diag(cov),1e-30))
    t=mean/sd
    rho=np.clip(cov/np.outer(sd,sd),-1+1e-12,1-1e-12)
    phi=np.exp(-0.5*t*t)/np.sqrt(2*np.pi)
    p=ndtr(t)
    first=sd*phi+mean*p
    # Bivariate normal CDF by Plackett's identity, integrating correlation.
    nodes,weights=leggauss(96)
    angle=np.arcsin(rho)
    cdf=np.outer(p,p)
    aa=t[:,None]; bb=t[None,:]
    integ=np.zeros_like(cov)
    for node,weight in zip(nodes,weights):
        theta=(node+1)*angle/2
        r=np.sin(theta)
        integ+=weight*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*np.cos(theta)**2))
    cdf+=angle*integ/(4*np.pi)
    sr=np.sqrt(1-rho*rho)
    jointdensity=np.exp(-(aa*aa-2*rho*aa*bb+bb*bb)/(2*(1-rho*rho)))/(2*np.pi*sr)
    raw=np.outer(sd,sd)*(
        (rho+aa*bb)*cdf
        +aa*phi[None,:]*ndtr((aa-rho*bb)/sr)
        +bb*phi[:,None]*ndtr((bb-rho*aa)/sr)
        +(1-rho*rho)*jointdensity
    )
    np.fill_diagonal(raw,(mean*mean+sd*sd)*p+mean*sd*phi)
    centered=(raw-np.outer(first,first))
    centered=(centered+centered.T)/2
    return first,centered

mh,Ch=gaussian_positive_moments(e1,D1@D1.T)
md=e2+D2@mh
Cd=D2@Ch@D2.T
Cd=(Cd+Cd.T)/2
cal=np.load("/work/cal_stats.npz")
mc,Cc=cal["mean"],cal["cov"]
np.savez("/work/input_metrics.npz",decoder_mean=md,decoder_cov=Cd,
         cal_mean=mc,cal_cov=Cc)
print("Weight-derived decoder mean:\n",np.round(md.reshape(8,8),3))
print("Weight-derived decoder marginal std:\n",np.round(np.sqrt(np.diag(Cd)).reshape(8,8),3))
print("Covariance trace",np.trace(Cd),"minimum eigenvalue",np.linalg.eigvalsh(Cd)[0])
print("Covariance eigenvalues",np.round(np.linalg.eigvalsh(Cd)[::-1],5))
print("Encoder head column squared norms",
      "M",np.quantile(np.sum(s["M"]**2,axis=0),[0,.25,.5,.75,1]),
      "L",np.quantile(np.sum(s["L"]**2,axis=0),[0,.25,.5,.75,1]))
