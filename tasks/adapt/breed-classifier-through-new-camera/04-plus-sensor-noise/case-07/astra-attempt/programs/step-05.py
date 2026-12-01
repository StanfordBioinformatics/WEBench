# WHY: Select an analytic spectral metric using only first-layer kernel norms. No images, outputs, or activations enter this calculation.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]
N=128
freq=2*np.pi*np.fft.fftfreq(N)
u,v=np.meshgrid(freq,freq,indexing="ij")
rho=.08**2+4*np.sin(u/2)**2+4*np.sin(v/2)**2
KF=np.fft.fft2(K,s=(N,N),axes=(-2,-1))
basis=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
basis/=np.linalg.norm(basis,axis=1)[:,None]
power=np.abs(np.einsum("ac,ocxy->oaxy",basis,KF))**2
def energies(par):
    alpha, delta, logratio1,logratio2=par
    S=rho**(-alpha/2); S/=S.mean()
    Sc=rho**(-(alpha+delta)/2); Sc/=Sc.mean()
    en=(power[:,0]*S).mean(axis=(1,2))
    en+=np.exp(logratio1)*(power[:,1]*Sc).mean(axis=(1,2))
    en+=np.exp(logratio2)*(power[:,2]*Sc).mean(axis=(1,2))
    return en
def res(par):
    e=np.log(energies(par))
    return np.r_[e-e.mean(),
        .15*(par[0]-2.6),
        .15*(par[1]-.4),
        .1*(par[2]-np.log(.035)),
        .1*(par[3]-np.log(.06))]
fit=least_squares(res,[2.6,.4,np.log(.035),np.log(.06)],
    bounds=([1.8,0,np.log(.005),np.log(.005)],[4,1.5,np.log(.3),np.log(.3)]),
    loss="soft_l1", f_scale=.3)
p=fit.x
en=energies(p)
print("Norm-metric parameters alpha, extra chroma exponent, chroma ratios:",
      p[:2],np.exp(p[2:]))
print("Geometric normalized kernel energies:", np.round(en/np.exp(np.mean(np.log(en))),3))
print("Log-energy std:",np.std(np.log(en)))
print("Equal-energy scales (luma eigenvalue):",
      1/np.exp(np.mean(np.log(en))))
np.savez("/work/spectral_metric.npz",params=p,basis=basis,cutoff=.08,
         norm_metric_energy=en)
