# WHY: Assess identifiability of the weight-derived spectral metric, using only folded kernel norms.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
C=m["color_basis"]
wc=np.einsum("ac,ocuv->oauv",C,z["conv1_w"])
N=96
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
energy=np.abs(np.fft.fft2(wc,s=(N,N)))**2
d=np.sum(z["conv2_w"]**2,axis=(0,2,3))
def calc(p,blur):
    spec=[]
    for beta in p[:2]:
        S=(r2+(2*np.pi/64)**2)**(-beta/2)*np.exp(-blur*r2)
        spec.append(S/S.mean())
    E=np.stack([(energy[:,0]*spec[0]).mean(axis=(1,2)),
                (energy[:,1]*spec[1]).mean(axis=(1,2)),
                (energy[:,2]*spec[1]).mean(axis=(1,2))],axis=1)
    a=np.array([1,np.exp(p[2]),np.exp(p[3])])
    v=E@a
    a/=np.exp(np.mean(np.log(v)))
    return E@a, a, spec
fits=[]
for blur in [0.,.12,.3,.6,1.0]:
    def obj(p):
        v,_,_=calc(p,blur)
        return np.mean(np.log(v)**2)
    o=minimize(obj,[3.3,3.9,-3,-4.5],method="L-BFGS-B",
               bounds=[(1.5,4.0),(2.0,5.0),(-6,0),(-8,-1)])
    norms,scale,spec=calc(o.x,blur)
    corr=[np.fft.ifft2(S).real for S in spec]
    print("blur",blur,"beta",np.round(o.x[:2],4),"color scale",np.round(scale,4),
          "log-norm rms",round(np.sqrt(o.fun),4),
          "luma correlations",np.round(corr[0][0,:5],4),
          "correlation with conv2 norm",round(np.corrcoef(np.log(norms),np.log(d))[0,1],3))
    fits.append(np.r_[blur,o.x,scale,o.fun])
np.save("/work/spectral_sensitivity.npy",np.array(fits))
