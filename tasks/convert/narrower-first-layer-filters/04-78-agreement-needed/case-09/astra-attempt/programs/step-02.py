# WHY: Measure filter spectra and spectral norms under explicit smooth-image priors.
# This operates on kernel tensors only, without images or network execution.
import numpy as np
from scipy.optimize import minimize
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].astype(float)
v2 = z["conv2_w"].astype(float)
Q = np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q /= np.linalg.norm(Q,axis=1)[:,None]
v = np.einsum("ac,ocij->oaij",Q,w)
print("Colour-basis energy (luma, RG, YB):", np.sum(v*v,axis=(0,2,3)))
print("Per-filter colour energy fractions:")
print(np.round(np.sum(v*v,axis=(2,3))/np.sum(v*v,axis=(1,2,3))[:,None],3))
print("conv2 input-channel norms:", np.round(np.sqrt(np.sum(v2*v2,axis=(0,2,3))),3))

N=256
freq=np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,0,None]-coords[None,:,0]
dx=coords[:,1,None]-coords[None,:,1]
vf=v.reshape(32,3,15)
def energies(alpha, blur, f0):
    ps=(r2+f0*f0)**(-alpha/2)*np.exp(-4*np.pi**2*blur**2*r2)
    cv=np.fft.ifft2(ps).real
    cv/=cv[0,0]
    R=cv[dy%N,dx%N]
    return np.einsum("oci,ij,ocj->oc",vf,R,vf)
for alpha in (1.5,2.0,2.5,3.0):
    e=energies(alpha,0.35,1/64)
    for chroma in (0.03,0.1,0.3):
        tot=e[:,0]+chroma*e[:,1:].sum(axis=1)
        print("alpha",alpha,"chroma",chroma,"log-norm spread",round(np.std(np.log(tot))/2,3),
              "energy range",np.round([tot.min(),np.median(tot),tot.max()],3))
# Fit an explicitly stated weight-isotropy model, NOT network behavior:
# BN-folded kernels are approximately equal-norm under the training-image spectrum.
# The scalar objective is the dispersion of analytic weighted kernel norms.
def obj(p, details=False):
    alpha,blur,logf0,logrg,logyb=p
    e=energies(alpha,blur,np.exp(logf0))
    t=e[:,0]+np.exp(logrg)*e[:,1]+np.exp(logyb)*e[:,2]
    logs=np.log(t)
    loss=np.mean((logs-logs.mean())**2)
    return (loss,t) if details else loss
bounds=[(1.,3.5),(0.,0.8),(np.log(1/128),np.log(1/12)),
        (np.log(.005),np.log(.5)),(np.log(.005),np.log(.5))]
res=minimize(obj,[2.,.3,np.log(1/48),np.log(.08),np.log(.08)],
             method="L-BFGS-B",bounds=bounds)
print("Weight-isotropy optimum:",res.x,"loss",res.fun,"success",res.success)
print("Interpreted alpha,blur,f0,RG,YB:",
      [res.x[0],res.x[1],*np.exp(res.x[2:])])
print("Weighted energies at optimum:",np.round(obj(res.x,True)[1],3))
np.save("/work/spectral_fit.npy",res.x)
