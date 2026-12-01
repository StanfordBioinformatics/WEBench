# WHY: Recover Sigma (78 unknowns) from the exact moment equations: 48 linear
# (diag(W1 Sigma W1^T) = v1, enforced exactly via null-space parameterization)
# plus 96 nonlinear (v2_j = Var_j(W2 h)) computed with exact bivariate
# rectified-Gaussian second moments via split Gauss-Legendre panels in u=Phi(t).
# Init via POCS (PSD cone ∩ affine set), then least_squares over null coords.
import numpy as np, time
from scipy.special import ndtr as Phi, ndtri
from scipy.optimize import least_squares

def load(name):
    try: return np.asarray(W[name])
    except Exception: return np.asarray(getattr(W, name))
W1,b1,m1,v1,g1,be1 = (load(n) for n in ['W1','b1','m1','v1','g1','be1'])
W2,b2,m2,v2,g2,be2 = (load(n) for n in ['W2','b2','m2','v2','g2','be2'])
n_h, n_in = 48, 12

# marginal quantities (exact)
sgn = np.sign(g1); s = np.abs(g1); a = be1.copy(); pos = s>0
arg = np.where(pos, a/np.where(pos,s,1.0), 0.0)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
Eh  = np.where(pos, a*Phi(arg)+s*phi(arg), np.maximum(a,0.0))
Eh2 = np.where(pos, (a*a+s*s)*Phi(arg)+a*s*phi(arg), np.maximum(a,0.0)**2)
print('Eh/m2 check:', np.linalg.norm(W2@Eh+b2-m2)/np.linalg.norm(m2-b2))

iu, ku = np.triu_indices(n_h, 1); P = len(iu)
# pair validity: both units non-constant
pv = pos[iu] & pos[ku]
# Gauss-Legendre panels in u-space, split at u* = Phi(-a_i/s_i)
NG = 32
gx, gw = np.polynomial.legendre.leggauss(NG)
ustar = np.where(pos, Phi(np.where(pos, -a/np.where(pos,s,1.0), 0.0)), 0.5)
usi = ustar[iu]

def pair_second(rho):
    """E[h_i h_k] for all pairs given correlation vector rho (P,)."""
    out = Eh[iu]*Eh[ku]
    if pv.any():
        r = np.clip(rho[pv], -1.0+1e-15, 1.0-1e-15)
        i_pv = iu[pv]; k_pv = ku[pv]
        us = usi[pv][:,None]
        wA = 0.5*us*gw[None,:];  uA = 0.5*us*(gx[None,:]+1.0)
        wB = 0.5*(1-us)*gw[None,:]; uB = us + 0.5*(1-us)*(gx[None,:]+1.0)
        res = np.zeros(len(r))
        for w_, u_ in ((wA,uA),(wB,uB)):
            t = ndtri(np.clip(u_, 1e-300, 1-1e-300))
            R = np.maximum(a[i_pv][:,None] + s[i_pv][:,None]*t, 0.0)
            m = a[k_pv][:,None] + (r*s[k_pv])[:,None]*t
            sd2 = (s[k_pv]**2*(1-r**2))[:,None]
            sd = np.sqrt(np.maximum(sd2, 0.0))
            ratio = m/np.maximum(sd, 1e-300)
            Gk = m*Phi(ratio) + sd*phi(ratio)
            small = sd < 1e-12
            if small.any():
                Gk = np.where(small, np.maximum(m,0.0), Gk)
            res += (w_*R*Gk).sum(1)
        out = out.copy(); out[pv] = res
    return out

def cov_h(C):
    rho = sgn[iu]*sgn[ku]*C[iu,ku]/np.sqrt(v1[iu]*v1[ku])
    Ehk = pair_second(rho)
    M = np.zeros((n_h,n_h))
    M[iu,ku] = Ehk - Eh[iu]*Eh[ku]
    M = M + M.T
    np.fill_diagonal(M, Eh2 - Eh**2)
    return M

def v2_model(C):
    Ch = cov_h(C)
    return np.einsum('ji,ji->j', W2, W2@Ch)

# ---- linear operator on symmetric-vectorized Sigma ----
idx = [(r,c) for r in range(n_in) for c in range(r, n_in)]
def sym_vec(S):
    v = np.zeros(78)
    for q,(r,c) in enumerate(idx): v[q] = S[r,c] if r==c else 2*S[r,c]
    return v
def vec_sym(v):
    S = np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(idx):
        if r==c: S[r,c] = v[q]
        else: S[r,c] = S[c,r] = v[q]
    return S
Alin = np.zeros((n_h,78))
for q,(r,c) in enumerate(idx):
    if r==c: Alin[:,q] = W1[:,r]**2
    else:    Alin[:,q] = 2*W1[:,r]*W1[:,c]
v0 = np.linalg.lstsq(Alin, v1, rcond=None)[0]
Nsp = np.linalg.svd(Alin)[2][np.linalg.matrix_rank(Alin, tol=1e-10):].T if False else None
U_,S_,Vt_ = np.linalg.svd(Alin)
rk = int((S_ > 1e-10*S_[0]).sum())
Nsp = Vt_[rk:].T
print('Alin rank', rk, 'null dim', Nsp.shape[1])
AAT_inv = np.linalg.pinv(Alin@Alin.T)
def proj_aff(vec): return vec + Alin.T@(AAT_inv@(v1 - Alin@vec))

# POCS: PSD cone ∩ affine set
X = vec_sym(v0).copy()
for it in range(400):
    lam, Rr = np.linalg.eigh(X)
    X = Rr@np.diag(np.maximum(lam,0.0))@Rr.T
    X = vec_sym(proj_aff(sym_vec(X)))
lamX = np.linalg.eigvalsh(X)
print('POCS lam min/max:', lamX[0], lamX[-1], ' lin resid:',
      np.linalg.norm(Alin@sym_vec(X)-v1)/np.linalg.norm(v1))
theta0 = np.linalg.lstsq(Nsp, sym_vec(X)-v0, rcond=None)[0]
Sigma0 = vec_sym(v0 + Nsp@theta0)
C0 = W1@Sigma0@W1.T
t0=time.time(); r_nl0 = (v2_model(C0)-v2)/v2
print('init v2 resid rms:', np.sqrt((r_nl0**2).mean()), ' time/eval: %.3fs'%(time.time()-t0))

def resid(theta):
    Sg = vec_sym(v0 + Nsp@theta)
    return (v2_model(W1@Sg@W1.T)-v2)/v2
best = None
starts = [theta0] + [theta0 + 0.05*np.random.randn(Nsp.shape[1]) for _ in range(2)]
for si, th in enumerate(starts):
    t0=time.time()
    sol = least_squares(resid, th, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15)
    Sg = vec_sym(v0 + Nsp@sol.x)
    lam = np.linalg.eigvalsh(Sg)
    rr = np.sqrt((sol.fun**2).mean())
    print('start %d: rms=%.3e  lam_min=%.4g  t=%.1fs  |theta|=%.3g' % (si, rr, lam[0], time.time()-t0, np.linalg.norm(sol.x)))
    if best is None or rr < best[0]: best = (rr, sol.x.copy())
np.save('/work/sigma.npy', vec_sym(v0 + Nsp@best[1]))
print('saved. best rms:', best[0])
Sg = vec_sym(v0 + Nsp@best[1])
print('Sigma:\n', np.array2string(Sg, precision=5))
print('lam min:', np.linalg.eigvalsh(Sg)[0])
