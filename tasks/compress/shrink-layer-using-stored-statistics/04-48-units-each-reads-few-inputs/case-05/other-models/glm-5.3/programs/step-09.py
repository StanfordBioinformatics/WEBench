# WHY: Fit Sigma (as Cholesky L, 78 params) to reproduce v1 (48 eqs) and v2 (96 eqs) exactly,
# using the closed-form relu covariance machinery. All residuals are computed from weights only.
import numpy as np, time
from scipy.special import erf, roots_hermite
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1.copy(); c = be1.copy(); n=48
s = np.abs(a); z0 = c/s
Eh  = c*Phi(z0)+s*phi(z0)
Eh2 = (c*c+s*s)*Phi(z0)+c*s*phi(z0)

xK,wK = roots_hermite(200); tK = np.sqrt(2)*xK; wK = wK/np.sqrt(np.pi)

def S_from_L(L, K=None):
    M = (W1@L)/np.sqrt(v1)[:,None]
    B = M@M.T
    rho = np.clip(B,-0.999999999,0.999999999)
    Ehh = np.empty((n,n))
    for i in range(n):
        hi = np.maximum(a[i]*tK+c[i],0.0)
        mu = np.outer(tK, a*rho[i]) + c
        sd = s*np.sqrt(np.maximum(0.0,1-rho[i]**2))
        zz = mu/sd[:,None].T if False else mu/sd[None,:]
        Ej = np.where(sd[None,:]>1e-12, mu*Phi(zz)+sd[None,:]*phi(zz), np.maximum(mu,0.0))
        Ehh[i] = ((wK*hi)[:,None]*Ej).sum(axis=0)
    Ehh = 0.5*(Ehh+Ehh.T)
    Ehh[np.arange(n),np.arange(n)] = Eh2
    return Ehh - np.outer(Eh,Eh), B

def resid(p):
    L = np.zeros((12,12)); L[np.tril_indices(12)] = p
    S,B = S_from_L(L)
    r1 = np.diag(B)-1.0
    var2 = np.einsum('ji,jk,ik->j', W2, W2, S) if False else ((W2@S)*W2).sum(axis=1)
    r2 = (var2-v2)/v2
    return np.concatenate([r1*np.sqrt(v1)/np.sqrt(v1).mean(), r2])

for name, L0 in [('diag-lstsq', None), ('0.7I', 0.7*np.eye(12))]:
    if L0 is None:
        dl = np.linalg.lstsq(W1**2, v1, rcond=None)[0]
        L0 = np.diag(np.sqrt(np.maximum(dl,0.05)))
    p0 = L0[np.tril_indices(12)]
    t0=time.time()
    res = least_squares(resid, p0, method='trf', x_scale='jac', max_nfev=400, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    L = np.zeros((12,12)); L[np.tril_indices(12)] = res.x
    print('=== init %s: nfev=%d time=%.1fs cost=%.3e max|r1|=%.2e max|r2|=%.2e'%(name,res.nfev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
    np.save('/work/L_%s.npy'%name, L)
print('done')
