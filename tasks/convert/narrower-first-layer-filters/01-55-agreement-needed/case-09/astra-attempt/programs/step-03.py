# WHY: Compare analytic spatial metrics against folded-filter energy balance, using weights only.
import numpy as np
from scipy.optimize import minimize

z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
N = 128
freq = np.fft.fftfreq(N)*2*np.pi
fy, fx = np.meshgrid(freq, freq, indexing="ij")
r2 = fx*fx + fy*fy
F = np.fft.fft2(w, s=(N,N), axes=(-2,-1))
ind = np.sum(np.abs(F)**2, axis=1)
common = np.abs(np.sum(F,axis=1))**2

def energies(alpha, rho, cutoff=.10, blur=0.0):
    p = (r2 + cutoff**2)**(-alpha/2) * np.exp(-blur**2*r2)
    p /= p.sum()
    return np.einsum("oyx,yx->o", (1-rho)*ind+rho*common, p)

rows = []
for alpha in [1.5,2.0,2.25,2.5,2.75,3.0,3.5]:
    for rho in [.7,.85,.9,.95,.98]:
        e = energies(alpha,rho)
        rows.append((np.std(np.log(e)),alpha,rho,np.exp(np.mean(np.log(e))),
                     e.min(),e.max()))
for row in sorted(rows)[:15]:
    print("log-energy SD, alpha, rho, geometric mean, min, max:",
          np.round(row,4))

def objective(par):
    e = energies(par[0],par[1])
    return np.var(np.log(e))
res = minimize(objective, [2.5,.9], bounds=[(1.0,4.5),(.0,.999)],
               method="L-BFGS-B")
print("Unregularized folded-norm diagnostic:",res.x, res.fun)
for alpha,rho in [(2.0,.9),(2.5,.9),(3.0,.9),tuple(res.x)]:
    e = energies(alpha,rho)
    print("Metric",alpha,rho,"energies",np.round(e,3))
    p = (r2+.10**2)**(-alpha/2)
    p /= p.sum()
    cov = np.fft.ifft2(p).real*N*N
    print("Spatial correlations at horizontal lags 1..4:",cov[0,1:5])
