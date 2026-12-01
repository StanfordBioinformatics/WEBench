# WHY: Compare analytic, stationary spectral metrics using only quadratic forms of the supplied kernels.
# This creates no images and evaluates no network.
import numpy as np
from scipy.optimize import minimize
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = coords[:,None,0]-coords[None,:,0]
dx = coords[:,None,1]-coords[None,:,1]
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
r2 = freq[:,None]**2 + freq[None,:]**2
kappa = 2*np.pi/64
def metric(alpha, blur):
    spectrum = (kappa*kappa + r2)**(-alpha/2)*np.exp(-blur*blur*r2)
    corr = np.fft.ifft2(spectrum).real
    corr /= corr[0,0]
    return corr[dy%N, dx%N], corr
records = []
for alpha in np.arange(1.5,3.51,0.1):
    for blur in [0.,0.25,0.5]:
        s,corr = metric(alpha,blur)
        gram = np.einsum("icp,pq,idq->icd",w,s,w,optimize=True)
        diag = np.trace(gram,axis1=1,axis2=2)
        lum = gram.sum(axis=(1,2))
        for rho in np.arange(0.5,0.981,0.02):
            energy = (1-rho)*diag + rho*lum
            loge = np.log(energy)
            scale = np.exp(-loge.mean())
            scatter = loge.std()
            records.append((scatter,alpha,blur,rho,scale,float(corr[0,1]),float(corr[0,2])))
records.sort()
print("Best weight-energy consistency [log scatter, spectral exponent, blur, color correlation, scale, r1, r2]:")
for r in records[:15]:
    print(np.round(r,5))
print("\nBest result at each blur:")
for blur in [0.,0.25,0.5]:
    rec = next(r for r in records if r[2] == blur)
    print(np.round(rec,5))
best = records[0]
s,_ = metric(best[1],best[2])
gram = np.einsum("icp,pq,idq->icd",w,s,w,optimize=True)
energies = best[4]*((1-best[3])*np.trace(gram,axis1=1,axis2=2)+best[3]*gram.sum(axis=(1,2)))
print("Best-metric per-filter energies:",np.round(energies,4))
d = z["conv1_w"].sum(axis=(2,3))
fit = np.linalg.lstsq(np.column_stack([-d,np.ones(32)]),z["conv1_b"],rcond=None)[0]
print("Weight/bias-only common-BN-offset model [mu_R, mu_G, mu_B, offset]:",fit)
print("Bias residual standard deviation:", np.std(z["conv1_b"]-np.column_stack([-d,np.ones(32)])@fit))
np.savez("/work/metric_inspection.npz",records=np.array(records),mean_model=fit)
