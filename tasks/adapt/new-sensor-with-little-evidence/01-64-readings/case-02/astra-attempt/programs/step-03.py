# WHY: Infer uncertainty in the sensor parameters using only the supplied
# means/covariances and physical bounds; no classifier is evaluated.
import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.integrate import cumulative_trapezoid

D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m, n = M["C"], M["cov"], M["mean"], int(M["n"])
mu = D["mu"]
pairs = D["planes"].astype(int)
Ci = np.linalg.inv(C)
Cbi = np.zeros_like(C)
nu = n-1
lim = 4*np.pi/9
ulo, uhi = np.exp(-.8), np.exp(.8)
grid = np.linspace(-lim, lim, 24001)
tables = []

def trace_rotated(cinv, s, th):
    co,si = np.cos(th),np.sin(th)
    v00 = co*co*s[0,0]+2*co*si*s[0,1]+si*si*s[1,1]
    v11 = si*si*s[0,0]-2*co*si*s[0,1]+co*co*s[1,1]
    v01 = co*si*(s[1,1]-s[0,0])+(co*co-si*si)*s[0,1]
    return cinv[0,0]*v00+cinv[1,1]*v11+2*cinv[0,1]*v01

for i,j in pairs:
    ix = np.ix_([i,j],[i,j])
    cb, sb = C[ix], S[ix]
    cib = np.linalg.inv(cb)
    Cbi[ix] = cib
    T = trace_rotated(cib, sb, grid)
    rate = n*T/2
    mass = gammainc(nu, rate*uhi)-gammainc(nu, rate*ulo)
    logpdf = -nu*np.log(T)+np.log(np.maximum(mass,1e-300))
    pdf = np.exp(logpdf-logpdf.max())
    cdf = cumulative_trapezoid(pdf,grid,initial=0)
    cdf /= cdf[-1]
    tables.append((cib,sb,cdf))

rng = np.random.default_rng(731504)
LC = np.linalg.cholesky(C)/np.sqrt(n)
Delta = Ci-Cbi
records = []
N = 1_000_000
batch = 50_000
accepted = 0
for start in range(0,N,batch):
    size = min(batch,N-start)
    t = np.empty((size,6))
    l = np.empty((size,6))
    for b,(cib,sb,cdf) in enumerate(tables):
        t[:,b] = np.interp(rng.random(size),cdf,grid)
        T = trace_rotated(cib,sb,t[:,b])
        rate = n*T/2
        low = gammainc(nu,rate*ulo)
        high = gammainc(nu,rate*uhi)
        p = low+(high-low)*rng.random(size)
        u = gammaincinv(nu,np.clip(p,1e-15,1-1e-15))/rate
        l[:,b] = -.5*np.log(u)

    delta = rng.standard_normal((size,12))@LC.T
    beta = np.empty_like(delta)
    for b,(i,j) in enumerate(pairs):
        co,si,g = np.cos(t[:,b]),np.sin(t[:,b]),np.exp(l[:,b])
        vi,vj = delta[:,i]-mu[i],delta[:,j]-mu[j]
        beta[:,i] = m[i]+g*(co*vi-si*vj)
        beta[:,j] = m[j]+g*(si*vi+co*vj)
    ok = (np.abs(beta)<=1.5).all(axis=1)
    t,l,delta = t[ok],l[ok],delta[ok]
    k = len(t)
    accepted += k
    Ai = np.zeros((k,12,12))
    for b,(i,j) in enumerate(pairs):
        co,si,ig = np.cos(t[:,b]),np.sin(t[:,b]),np.exp(-l[:,b])
        Ai[:,i,i] = Ai[:,j,j] = ig*co
        Ai[:,i,j] = ig*si
        Ai[:,j,i] = -ig*si
    logw = -n/2*np.einsum("nij,nij->n",Delta@Ai,Ai@S)
    records.append(np.c_[t,l,delta,logw])

samples = np.concatenate(records)
np.save("/work/sensor_posterior_samples.npy",samples)
logw = samples[:,-1]
w = np.exp(logw-logw.max())
w /= w.sum()

def summary(a):
    avg = w@a
    sd = np.sqrt(w@((a-avg)**2))
    return avg,sd

np.set_printoptions(precision=6,suppress=True)
print("Proposals:",N,"within all bounds:",accepted)
print("Importance effective sample size:",1/(w@w))
print("Angle posterior mean and SD, degrees:",
      summary(np.rad2deg(samples[:,:6])))
print("Gain posterior mean and SD:",summary(np.exp(samples[:,6:12])))
print("Source-coordinate mean-error posterior mean and SD:",
      summary(samples[:,12:24]))
print("Importance log-weight range:",logw.min(),logw.max())
