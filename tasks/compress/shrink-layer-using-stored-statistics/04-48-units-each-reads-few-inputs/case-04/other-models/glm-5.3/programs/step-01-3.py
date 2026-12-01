# WHY: Validate the pair-moment quadrature against an independent method
# (tensor-product Gauss-Hermite) and NG convergence; inspect residual pattern
# of the recovered Sigma; try full Cholesky parameterization (all 144 residuals).
import numpy as np, time
from scipy.special import ndtr as Phi, ndtri
from scipy.optimize import least_squares

def load(name):
    try: return np.asarray(W[name])
    except Exception: return np.asarray(getattr(W, name))
W1,b1,m1,v1,g1,be1 = (load(n) for n in ['W1','b1','m1','v1','g1','be1'])
W2,b2,m2,v2,g2,be2 = (load(n) for n in ['W2','b2','m2','v2','g2','be2'])
n_h, n_in = 48, 12
sgn = np.sign(g1); s = np.abs(g1); a = be1.copy(); pos = s>0
arg = np.where(pos, a/np.where(pos,s,1.0), 0.0)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
Eh  = np.where(pos, a*Phi(arg)+s*phi(arg), np.maximum(a,0.0))
Eh2 = np.where(pos, (a*a+s*s)*Phi(arg)+a*s*phi(arg), np.maximum(a,0.0)**2)
iu, ku = np.triu_indices(n_h, 1); P = len(iu)
pv = pos[iu] & pos[ku]
ustar = np.where(pos, Phi(np.where(pos, -a/np.where(pos,s,1.0), 0.0)), 0.5)
usi = ustar[iu]

def make_pair_second(NG):
    gx, gw = np.polynomial.legendre.leggauss(NG)
    def f(rho):
        out = Eh[iu]*Eh[ku]
        r = np.clip(rho[pv], -1+1e-15, 1-1e-15)
        i_pv = iu[pv]; k_pv = ku[pv]
        us = usi[pv][:,None]
        wA = 0.5*us*gw[None,:];  uA = 0.5*us*(gx[None,:]+1.0)
        wB = 0.5*(1-us)*gw[None,:]; uB = us + 0.5*(1-us)*(gx[None,:]+1.0)
        res = np.zeros(len(r))
        for w_, u_ in ((wA,uA),(wB,uB)):
            t = ndtri(np.clip(u_, 1e-300, 1-1e-300))
            R = np.maximum(a[i_pv][:,None] + s[i_pv][:,None]*t, 0.0)
            m = a[k_pv][:,None] + (r*s[k_pv])[:,None]*t
            sd = np.sqrt(np.maximum((s[k_pv]**2*(1-r**2))[:,None], 0.0))
            Gk = m*Phi(m/np.maximum(sd,1e-300)) + sd*phi(m/np.maximum(sd,1e-300))
            sm = sd < 1e-12
            if sm.any(): Gk = np.where(sm, np.maximum(m,0.0), Gk)
            res += (w_*R*Gk).sum(1)
        out = out.copy(); out[pv] = res
        return out
    return f

# independent check: tensor GH on 2D for a few random pairs/rhos
ps32 = make_pair_second(32); ps64 = make_pair_second(64)
rng = np.random.default_rng(0)
# pick valid pairs
vidx = np.where(pv)[0]
chk = rng.choice(vidx, 6, replace=False)
rho_test = rng.uniform(-0.9, 0.9, len(iu))
e32 = ps32(rho_test); e64 = ps64(rho_test)
print('panel quad self-convergence max diff:', np.abs(e32-e64).max())
nx = 120
tx, wx_ = np.polynomial.hermite_e.hermegauss(nx)
wx_ = wx_/np.sqrt(2*np.pi)
TX, TY = np.meshgrid(tx, tx, indexing='ij'); W2d = wx_[:,None]*wx_[None,:]
for p in chk:
    i, k = iu[p], ku[p]; r = rho_test[p]
    # transform: tau_k = r*tau_i + sqrt(1-r^2)*tau2
    X = a[i] + s[i]*TX; Y = a[k] + s[k]*(r*TX + np.sqrt(1-r**2)*TY)
    val = (W2d*np.maximum(X,0)*np.maximum(Y,0)).sum()
    print('pair (%d,%d) rho=%.3f  tensor=%.10f  panel32=%.10f  panel64=%.10f' % (i,k,r,val,e32[p],e64[p]))

# load recovered sigma, inspect residuals
Sig = np.load('/work/sigma.npy')
C = W1@Sig@W1.T
def cov_from_C(C, ps):
    rho = sgn[iu]*sgn[ku]*C[iu,ku]/np.sqrt(v1[iu]*v1[ku])
    Ehk = ps(rho)
    M = np.zeros((n_h,n_h)); M[iu,ku] = Ehk - Eh[iu]*Eh[ku]; M = M + M.T
    np.fill_diagonal(M, Eh2 - Eh**2); return M
Ch = cov_from_C(C, ps64)
v2m = np.einsum('ji,ji->j', W2, W2@Ch)
rel = (v2m-v2)/v2
print('recovered Sigma: v2 rel resid: rms %.3e max %.3e' % (np.sqrt((rel**2).mean()), np.abs(rel).max()))
o = np.argsort(-np.abs(rel))[:8]
print('worst j:', o, rel[o])
print('lam min Sigma:', np.linalg.eigvalsh(Sig)[0])

# ---- full Cholesky param, all 144 residuals ----
idx = [(r,c) for r in range(n_in) for c in range(r, n_in)]
Alin = np.zeros((n_h,78))
for q,(r,c) in enumerate(idx):
    Alin[:,q] = W1[:,r]**2 if r==c else 2*W1[:,r]*W1[:,c]
def getL(th):
    L = np.zeros((n_in,n_in)); q=0
    for r in range(n_in):
        for c in range(r+1):
            L[r,c] = th[q]; q+=1
    return L
def resid_full(th):
    L = getL(th); Sg = L@L.T; Cc = W1@Sg@W1.T
    r_lin = (np.diag(Cc)-v1)/v1
    r_nl = (np.einsum('ji,ji->j', W2, W2@cov_from_C(Cc, ps32))-v2)/v2
    return np.concatenate([r_lin, r_nl])
# init from recovered Sigma's Cholesky
Lc = np.linalg.cholesky(Sig + 1e-9*np.eye(n_in))
th0 = np.array([Lc[r,c] for r in range(n_in) for c in range(r+1)])
t0=time.time()
sol = least_squares(resid_full, th0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
print('chol from recovered: rms %.3e  t=%.0fs' % (np.sqrt((sol.fun**2).mean()), time.time()-t0))
Sg = getL(sol.x)@getL(sol.x).T
np.save('/work/sigma2.npy', Sg)
print('lam min:', np.linalg.eigvalsh(Sg)[0])
print('v2 rel resid rms:', np.sqrt((((np.einsum('ji,ji->j',W2,W2@cov_from_C(W1@Sg@W1.T,ps64))-v2)/v2)**2)).mean())
