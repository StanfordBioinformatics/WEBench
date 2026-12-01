# WHY: Compute weight-only normalization clues and analytic filter energies; no network or image is evaluated.
import numpy as np
from scipy.optimize import least_squares
K = np.asarray(W["conv1_w"])
S = K.sum(axis=(2,3))
b = np.asarray(W["conv1_b"])
# A common offset allows for the learned batch-normalization shift.
coef = np.linalg.lstsq(np.column_stack((-S,np.ones(32))), b, rcond=None)[0]
coef0 = np.linalg.lstsq(-S,b,rcond=None)[0]
print("weight-derived standardized color center, common shift",coef)
print("without common shift",coef0)
resid=b-np.column_stack((-S,np.ones(32)))@coef
print("bias identity residual RMS",np.sqrt(np.mean(resid**2)))
print("residual range",resid.min(),resid.max())
print("implied raw color center",.5+.25*coef[:3])
n=128
freq=2*np.pi*np.fft.fftfreq(n)
wy,wx=np.meshgrid(freq,freq,indexing="ij")
rad2=wx*wx+wy*wy
spatial=np.exp(-1j*(wy[...,None]*np.repeat(np.arange(-1,2),5)+
                   wx[...,None]*np.tile(np.arange(-2,3),3)))
F=np.einsum("ocj,xyj->ocxy",K.reshape(32,3,15),spatial,optimize=True)
diagonal=np.sum(np.abs(F)**2,axis=1)
coherent=np.abs(F.sum(axis=1))**2
for exponent in [1.8,2.0,2.2,2.4]:
    power=(rad2+(2*np.pi/64)**2)**(-exponent/2)
    power/=power.mean()
    for rho in [0.7,0.85,0.95]:
        e=np.mean(power*((1-rho)*diagonal+rho*coherent),axis=(1,2))
        amp=np.exp(-np.mean(np.log(e)))
        print("exponent/rho",exponent,rho,
              "unit-energy raw RGB std",np.sqrt(amp)/4,
              "log-energy std",np.std(np.log(e)),
              "normalized energy range",(e*amp).min(),(e*amp).max())
# Save only tensor-derived quantities and analytic spectral quantities.
np.savez("/work/weight_analysis.npz", mean=coef[:3], shift=coef[3],
         frequency=freq, diagonal=diagonal, coherent=coherent)
