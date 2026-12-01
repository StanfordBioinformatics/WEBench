# WHY: Numerically integrate a bounded sensor-parameter model using only supplied
# mean/covariance summaries and source moments. No network behavior is evaluated or fitted.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss

D = np.load("/work/source.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
pairs = D["planes"].astype(int)
n = 8
theta = np.linspace(-4*np.pi/9, 4*np.pi/9, 641)
ell = np.linspace(-.4, .4, 161)
tt, ee = np.meshgrid(theta, ell, indexing="ij")
t, e = tt.ravel(), ee.ravel()
g = np.exp(e)
R = np.empty((len(t),2,2))
R[:,0,0]=R[:,1,1]=np.cos(t)
R[:,1,0]=np.sin(t)
R[:,0,1]=-np.sin(t)
A = g[:,None,None]*R
quadx, quadw = leggauss(64)
cell = np.ones(tt.shape)
cell[[0,-1],:] *= .5
cell[:,[0,-1]] *= .5
saved = {"theta":theta, "ell":ell}
for b,p in enumerate(pairs):
    cp = C[np.ix_(p,p)]
    sp = S[np.ix_(p,p)]
    qi = np.linalg.inv(cp)
    rotS = R.swapaxes(1,2) @ sp @ R
    q = np.einsum("ij,nji->n", qi, rotS) / g**2
    V = (A @ cp @ A.swapaxes(1,2))/n
    d = m[p] - A @ mu[p]
    sd0 = np.sqrt(V[:,0,0])
    condsd = np.sqrt(V[:,1,1]-V[:,1,0]**2/V[:,0,0])
    slope = V[:,1,0]/sd0
    lo = (-1.5-d[:,0])/sd0
    hi = ( 1.5-d[:,0])/sd0
    prob = np.empty(len(t))
    for start in range(0,len(t),4096):
        sl=slice(start,min(start+4096,len(t)))
        mid=.5*(hi[sl]+lo[sl]); half=.5*(hi[sl]-lo[sl])
        z=mid[:,None]+half[:,None]*quadx
        cm=d[sl,1,None]+slope[sl,None]*z
        mass=ndtr((1.5-cm)/condsd[sl,None])-ndtr((-1.5-cm)/condsd[sl,None])
        prob[sl]=half*np.sum(quadw*np.exp(-.5*z*z)/np.sqrt(2*np.pi)*mass,axis=1)
    lp = -2*(n-1)*e - .5*n*q + np.log(np.maximum(prob,1e-300)) + np.log(cell.ravel())
    lp-=logsumexp(lp)
    w=np.exp(lp)
    saved[f"prob{b}"]=w.reshape(tt.shape)
    def quant(v, levels):
        ix=np.argsort(v)
        return np.interp(levels,np.cumsum(w[ix]),v[ix])
    print("pair",b,
          "angle mean/sd", np.dot(w,t), np.sqrt(np.dot(w,t*t)-np.dot(w,t)**2),
          "angle 5/50/95%",quant(t,[.05,.5,.95]),
          "log-gain mean/sd",np.dot(w,e),np.sqrt(np.dot(w,e*e)-np.dot(w,e)**2),
          "log-gain 5/50/95%",quant(e,[.05,.5,.95]))
np.savez("/work/pair_posterior.npz",**saved)
