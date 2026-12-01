# WHY: Compare analytic spectral metrics using only first-layer kernel energies
# and second-layer weight norms. The objective is weight balance, not behavior.
import numpy as np
from scipy.optimize import least_squares
a=np.load("/work/projection_analysis.npz")
wu=a["wu"].reshape(32,3,3,5)
N=128
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=(fx*fx+fy*fy).ravel()
logr=np.log(r2+(1/64)**2)
F=np.fft.fft2(wu,s=(N,N),axes=(-2,-1))
P=np.abs(F.reshape(32,3,-1))**2
PL=P[:,0,:]
PC=P[:,1:,:].sum(axis=1)
c2=np.array(W["conv2_w"])
targets={
    "folded":np.sum(c2*c2,axis=(0,2,3)),
    "row-normalized":np.sum(c2*c2/np.sum(c2*c2,axis=(1,2,3),keepdims=True),axis=(0,2,3))
}
def energies(theta, blur):
    alpha=theta[0]
    sig=theta[1] if blur else 0.0
    ratio=np.exp(theta[2] if blur else theta[1])
    sl=np.exp(-.5*alpha*logr-4*np.pi**2*sig**2*r2)
    sc=np.exp(-.5*(alpha+.6)*logr-4*np.pi**2*sig**2*r2)
    return PL@(sl/sl.sum()) + ratio*(PC@(sc/sc.sum()))
for name,target in targets.items():
    for blur in [False,True]:
        def residual(theta):
            r=np.log(energies(theta,blur)/target)
            return r-r.mean()
        if blur:
            x0=[2.5,.4,np.log(.1/2.8)]
            bounds=([1.8,0,np.log(.01)],[3.2,.9,np.log(.15)])
        else:
            x0=[2.8,np.log(.1/2.8)]
            bounds=([1.8,np.log(.01)],[3.2,np.log(.15)])
        fit=least_squares(residual,x0,bounds=bounds,max_nfev=100,
                          xtol=1e-10,ftol=1e-10,gtol=1e-10)
        theta=fit.x
        print(name,"blur",blur,"alpha",theta[0],
              "sigma",theta[1] if blur else 0.0,
              "chroma/luminance power",np.exp(theta[2] if blur else theta[1]),
              "log-weight-balance std",np.std(residual(theta)))
