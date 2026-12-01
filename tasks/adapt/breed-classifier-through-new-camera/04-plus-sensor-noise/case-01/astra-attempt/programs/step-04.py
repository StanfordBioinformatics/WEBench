# WHY: Optimize an explicitly stated weight-only spectral normalization objective, not network behavior.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/weight_analysis.npz")
freq=d["frequency"]
wy,wx=np.meshgrid(freq,freq,indexing="ij")
r2=wx*wx+wy*wy
diag,coh=d["diagonal"],d["coherent"]
for exponent in [2.6,2.8,3.0,3.2,3.4]:
    for rho in [.85,.90,.95,.98]:
        p=(r2+(2*np.pi/64)**2)**(-exponent/2)
        p/=p.mean()
        energy=np.mean(p*((1-rho)*diag+rho*coh),axis=(1,2))
        a=np.exp(-np.log(energy).mean())
        print(exponent,rho,"std",round(np.sqrt(a)/4,4),
              "log dispersion",round(np.log(energy).std(),4))
def energy_and_power(theta):
    exponent,rho,logamp=theta
    p=(r2+(2*np.pi/64)**2)**(-exponent/2)
    p/=p.mean()
    p*=np.exp(logamp)
    energy=np.mean(p*((1-rho)*diag+rho*coh),axis=(1,2))
    return energy,p
def residual(theta):
    e,p=energy_and_power(theta)
    return np.log(e)
sol=least_squares(residual,[2.8,.9,np.log(.9)],
                  bounds=([1.5,.3,np.log(.1)],[4.,.995,np.log(1.8)]),
                  xtol=1e-10,ftol=1e-10,gtol=1e-10)
energy,p=energy_and_power(sol.x)
print("weight-only spectral parameters [exponent,rho,logamp]",sol.x)
print("implied raw marginal std",np.sqrt(np.exp(sol.x[2]))/4)
print("kernel energies",energy)
print("log residual RMS",np.sqrt(np.mean(np.log(energy)**2)))
np.savez("/work/spectral_design.npz",mean=d["mean"],theta=sol.x,
         frequency=freq,power=p,source_energy=energy)
