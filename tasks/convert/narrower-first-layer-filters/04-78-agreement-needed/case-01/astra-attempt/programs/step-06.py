# WHY: Test the stability of a weight-derived spectral metric by changing its low-dimensional analytic parameterization.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
w,v=z["conv1_w"],z["conv2_w"]
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",rgb,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=xy[:,None,:]-xy[None,:,:]
n=256
f=2*np.pi*np.fft.fftfreq(n)
r2=f[:,None]**2+f[None,:]**2
def energies(alpha,blur):
    ac=np.fft.ifft2((r2+.08**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    ac/=ac[0,0]
    C=ac[d[:,:,0]%n,d[:,:,1]%n]
    return np.einsum("oci,ij,ocj->oc",wc,C,wc)
vr=v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True))
results={}
for name,target in [("outgoing",np.sum(v*v,axis=(0,2,3))),
                    ("row_normalized",np.sum(vr*vr,axis=(0,2,3)))]:
    for separate in [False,True]:
        def objective(p):
            e=energies(p[0],p[1])
            if separate:
                ec=energies(p[4],p[1])
                e[:,1:]=ec[:,1:]
            total=e@np.array([1.,np.exp(p[2]),np.exp(p[3])])
            r=np.log(total/target); r-=np.median(r)
            return np.mean(np.sqrt(r*r+.15**2)-.15)
        p0=[2.75,.3,np.log(.066),np.log(.018)]
        bounds=[(1.8,3.4),(0.,.8),(np.log(.01),np.log(.3)),(np.log(.003),np.log(.15))]
        if separate:
            p0+=[2.95]; bounds+=[(1.8,4.0)]
        res=minimize(objective,p0,method="Nelder-Mead",bounds=bounds,
                     options={"maxiter":700,"xatol":1e-6,"fatol":1e-10})
        p=res.x
        key=name+("_separate" if separate else "_common")
        print(key, "alpha",round(float(p[0]),5),"blur",round(float(p[1]),5),
              "colour weights",np.round(np.exp(p[2:4]),6),
              "chroma alpha",round(float(p[4] if separate else p[0]),5),
              "objective",round(float(res.fun),6))
        results[key]=p
np.savez("/work/metric_estimates.npz",**results)
