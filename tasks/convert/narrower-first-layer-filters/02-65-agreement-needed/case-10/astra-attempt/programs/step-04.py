# WHY: Estimate an analytic covariance metric by balancing quadratic norms of supplied kernels.
# This objective depends only on weights; it uses no network evaluations or examples.
import numpy as np
from scipy.optimize import least_squares
W=np.load("/work/source_weights.npz")
w=W["conv1_w"].reshape(32,3,15)
lum=w.sum(axis=1)/np.sqrt(3)
cw=w-lum[:,None,:]/np.sqrt(3)
coords=np.load("/work/metric_geometry.npz")["coords"]
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
N=192
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
f2=fx*fx+fy*fy
def cov(a,blur,f0):
    p=(f2+f0*f0)**(-a/2)*np.exp(-4*np.pi**2*blur**2*f2)
    c=np.fft.ifft2(p).real
    c/=c[0,0]
    return c[dy%N,dx%N],c
def energies(p):
    al,ac,blur,lr,lf0=p
    kl,_=cov(al,blur,np.exp(lf0))
    kc,_=cov(ac,blur,np.exp(lf0))
    return np.einsum("ni,ij,nj->n",lum,kl,lum)+np.exp(lr)*np.einsum("nci,ij,ncj->n",cw,kc,cw)
c2=np.sum(W["conv2_w"]**2,axis=(0,2,3))
results={}
for kind in ["constant","next_layer","blend"]:
    target={"constant":np.ones(32),"next_layer":c2+.35,"blend":np.sqrt(c2+.35)}[kind]
    def resid(p):
        z=np.log(energies(p)/target)
        z-=z.mean()
        # Mild priors prevent unconstrained low-frequency extrapolation.
        pri=np.array([(p[0]-2.5)/.8,(p[1]-3.0)/1.0,
                      (p[2]-.4)/.25,(p[4]-np.log(1/64))/.8])
        return np.r_[z/.3,pri]
    p0=[2.6,3.0,.4,np.log(.04),np.log(1/64)]
    fit=least_squares(resid,p0,
        bounds=([1.5,1.7,.05,np.log(.003),np.log(1/200)],
                [4.0,4.8,.9,np.log(.3),np.log(1/15)]),
        max_nfev=250,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    p=fit.x
    e=energies(p)
    print("\nmodel:",kind)
    print("alpha_l alpha_c blur colour_ratio f0:",np.r_[p[:3],np.exp(p[3:])])
    print("centred log norm SD:",np.std(np.log(e/target)))
    print("geometric mean metric energy:",np.exp(np.log(e).mean()))
    print("relative energies:",np.round(e/np.exp(np.log(e).mean()),3))
    for typ,a in [("luma",p[0]),("chroma",p[1])]:
        k,c=cov(a,p[2],np.exp(p[4]))
        print(typ,"covariance at lags 0..4:",np.round(c[0,:5],5))
    results[kind]=p
np.savez("/work/metric_parameters.npz",**results)
