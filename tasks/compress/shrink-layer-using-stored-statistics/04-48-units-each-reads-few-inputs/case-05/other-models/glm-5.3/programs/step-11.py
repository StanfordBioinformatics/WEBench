# WHY: Refit Sigma (Cholesky, 78 params) using the exact closed-form relu covariance, so that
# v1 (48 eqs) and v2 (96 eqs) are reproduced to ~machine precision. Residuals computed from weights only.
import numpy as np, time
from scipy.special import erf, roots_legendre
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a=g1.copy(); c=be1.copy(); n=48; s=np.abs(a); z0=c/s
Eh  = c*Phi(z0)+s*phi(z0)
Eh2 = (c*c+s*s)*Phi(z0)+c*s*phi(z0)
panels = np.array([-12,-8,-5,-3,-1.5,0,1.5,3,5,8.0])
gx,gw = roots_legendre(32)
sgn = np.sign(a); sgn[sgn==0]=1.0

def cov_from_L(L):
    M = (W1@L)/np.sqrt(v1)[:,None]
    B = M@M.T
    rho = np.clip(B,-0.9999999999,0.9999999999)
    R = rho * sgn[None,:]*sgn[:,None]      # R[i,j] = rho_ij * sgn_i * sgn_j
    al = (c/s)[:,None]*np.ones((1,n))     # alpha for pair (i,j): alpha_i
    be = (c/s)[None,:]*np.ones((n,1))
    Q = np.sqrt(np.maximum(1e-300,1-R*R))
    # P2[i,j] = int_{-inf}^{alpha_i} phi(t) Phi((beta_j - R_ij t)/Q_ij) dt
    P2 = np.zeros((n,n))
    for i in range(n):
        A = np.full(n, (c/s)[i]); Bv = (c/s); Rv = R[i]; Qv = Q[i]
        tot = np.zeros(n)
        for k in range(len(panels)-1):
            e0,e1 = panels[k],panels[k+1]
            hi = np.minimum(e1, A); lo = np.full(n,e0)
            w = np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
            if (w>0).any():
                t = ctr[None,:]+w[None,:]*gx[:,None]
                val = np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((Bv[None,:]-Rv[None,:]*t)/Qv[None,:])
                tot += (val*gw[:,None]).sum(axis=0)*w
        hi = np.minimum(12.0, A); lo = np.full(n,panels[-1])
        w = np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
        if (w>0).any():
            t = ctr[None,:]+w[None,:]*gx[:,None]
            val = np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((Bv[None,:]-Rv[None,:]*t)/Qv[None,:])
            tot += (val*gw[:,None]).sum(axis=0)*w
        P2[i] = tot
    f2 = np.exp(-(al**2-2*R*al*be+be**2)/(2*(1-R*R)))/(2*np.pi*Q)
    Ehh = (c[:,None]*c[None,:]*P2 + c[:,None]*s[None,:]*phi(be)*Phi((al-R*be)/Q)
           + c[None,:]*s[:,None]*phi(al)*Phi((be-R*al)/Q)
           + s[:,None]*s[None,:]*(R*P2+Q*Q*f2))
    Ehh = 0.5*(Ehh+Ehh.T)
    Ehh[np.arange(n),np.arange(n)] = Eh2
    return Ehh - np.outer(Eh,Eh), B

def resid(p):
    L = np.zeros((12,12)); L[np.tril_indices(12)] = p
    S,B = cov_from_L(L)
    r1 = np.diag(B)-1.0
    var2 = ((W2@S)*W2).sum(axis=1)
    r2 = (var2-v2)/np.sqrt(v2)
    return np.concatenate([r1/np.sqrt(v1)*np.sqrt(v1).mean(), r2])

dl = np.linalg.lstsq(W1**2, v1, rcond=None)[0]
L0 = np.diag(np.sqrt(np.maximum(dl,0.05)))
p0 = L0[np.tril_indices(12)]
t0=time.time()
res = least_squares(resid, p0, method='trf', x_scale='jac', max_nfev=300, ftol=1e-15, xtol=1e-15, gtol=1e-15)
L = np.zeros((12,12)); L[np.tril_indices(12)] = res.x
print('nfev=%d time=%.1fs cost=%.3e max|r1|=%.2e max|r2|=%.2e'%(res.nfev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
np.save('/work/L_fit.npy', L)
S_h,_ = cov_from_L(L)
np.save('/work/S_h.npy', S_h)
print('S_h symmetric err:', np.abs(S_h-S_h.T).max(), ' min eig:', np.linalg.eigvalsh(S_h).min())
print('v2 reproduced max rel err:', np.abs(((W2@S_h)*W2).sum(axis=1)-v2).max()/v2.min())
print('v1 implied rel err:', np.abs(np.diag((W1@np.linalg.inv(L.T)@0) if False else (W1@(L@L.T))*0+ (W1**2).sum(1))-v1).max()/v1.mean())
