# WHY: Fix sym_vec/vec_sym consistency (off-diag halving bug caused POCS blow-up),
# use precomputed kink-aligned quadrature grids (fast ng=8 for LM, accurate ng=16
# for verification), recover Sigma via POCS + LM on the exact moment equations,
# then build the rank-12 candidate minimizing E||y'-y||^2 under the recovered law.
import numpy as np, time
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares

tS = time.time()
def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W, n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2) = (load(n) for n in
    ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate = float(load('gate')[0]); rkt = int(load('rank')[0])
n_h, n_in = 48, 12
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
sgn = np.sign(g1); s = np.abs(g1); pos = s>0; a = be1.copy()
arg = np.where(pos, a/np.where(pos,s,1.0), 0.0)
Eh = np.where(pos, a*Phi(arg)+s*phi(arg), np.maximum(a,0.0))
Eh2 = np.where(pos, (a*a+s*s)*Phi(arg)+a*s*phi(arg), np.maximum(a,0.0)**2)
iu, ku = np.triu_indices(n_h, 1)
pvmask = pos[iu] & pos[ku]
ip, kp = iu[pvmask], ku[pvmask]

class Grid:
    def __init__(self, ng, wmax):
        gx, gw = np.polynomial.legendre.leggauss(ng)
        w = (np.arange(wmax)[None,:,None]+0.5) + 0.5*gx[None,None,:]
        zst = (-a/s)[ip]
        self.z = zst[:,None,None] + w
        self.msk = (w < 12.5)
        self.wt = 0.5*gw[None,None,:]
        self.phiz = phi(self.z)
        self.fac = s[ip][:,None,None]*(self.z - zst[:,None,None])
        self.ak = a[kp][:,None,None]; self.skv = s[kp]
    def Ehk(self, rho):
        r = np.clip(rho, -1+1e-12, 1-1e-12)
        sdk = self.skv*np.sqrt(np.maximum(1-r*r, 0.0))
        m = self.ak + (r*self.skv)[:,None,None]*self.z
        beta = m/sdk[:,None,None]
        psi = m*Phi(beta) + sdk[:,None,None]*phi(beta)
        return (self.fac*psi*self.phiz*self.msk*self.wt).sum((1,2))

G8 = Grid(8, 15); G16 = Grid(16, 23)
rng = np.random.default_rng(7)
rt = rng.uniform(-0.95, 0.95, len(ip))
d82 = np.abs(G8.Ehk(rt) - G16.Ehk(rt)).max()
print('fast-vs-accurate quad max diff: %.2e (elapsed %.0fs)' % (d82, time.time()-tS))

def cov_h(C, Gd):
    rho = sgn[ip]*sgn[kp]*C[ip,kp]/np.sqrt(v1[ip]*v1[kp])
    Ehk = Gd.Ehk(rho)
    off = np.zeros(len(iu)); off[pvmask] = Ehk - Eh[ip]*Eh[kp]
    M = np.zeros((n_h, n_h)); M[iu,ku] = off; M = M + M.T
    np.fill_diagonal(M, Eh2 - Eh**2)
    return M
def v2model(C, Gd): return np.einsum('ji,ji->j', W2, W2@cov_h(C, Gd))

idx = [(r,c) for r in range(n_in) for c in range(r, n_in)]
Alin = np.zeros((n_h,78))
for qq,(r,c) in enumerate(idx):
    Alin[:,qq] = W1[:,r]**2 if r==c else 2*W1[:,r]*W1[:,c]
svA = np.linalg.svd(Alin, compute_uv=False); rkA = int((svA>1e-10*svA[0]).sum())
Nsp = np.linalg.svd(Alin)[2][rkA:].T
v0 = np.linalg.lstsq(Alin, v1, rcond=None)[0]
def sym_vec(S):
    v = np.zeros(78)
    for qq,(r,c) in enumerate(idx): v[qq] = S[r,c] if r==c else 2*S[r,c]
    return v
def vec_sym(v):
    S = np.zeros((n_in,n_in))
    for qq,(r,c) in enumerate(idx):
        if r==c: S[r,c]=v[qq]
        else: S[r,c]=S[c,r]=0.5*v[qq]      # FIXED: inverse of sym_vec
    return S
chk = np.random.default_rng(0).standard_normal((n_in,n_in))*0.3; chk = chk+chk.T
print('roundtrip err: %.2e' % np.abs(vec_sym(sym_vec(chk))-chk).max())
Mp = np.linalg.pinv(Alin@Alin.T)
def proj_aff(vec): return vec + Alin.T@(Mp@(v1-Alin@vec))
X = vec_sym(v0)
for it in range(800):
    lam, R = np.linalg.eigh(X); X = R@np.diag(np.maximum(lam,0))@R.T
    X = vec_sym(proj_aff(sym_vec(X)))
lamX = np.linalg.eigvalsh(X)
print('POCS lam min/max %.4g %.4g lin resid %.2e (elapsed %.0fs)'
      % (lamX[0], lamX[-1], np.linalg.norm(Alin@sym_vec(X)-v1)/np.linalg.norm(v1), time.time()-tS))
theta0 = np.linalg.lstsq(Nsp, sym_vec(X)-v0, rcond=None)[0]

def resid_fast(th):
    Sg = vec_sym(v0 + Nsp@th)
    return (v2model(W1@Sg@W1.T, G8)-v2)/v2
t0=time.time(); resid_fast(theta0); te=time.time()-t0
print('LM eval time: %.3fs' % te)
maxfev = int(np.clip(1000.0/max(te,1e-3), 200, 5000))
sol = least_squares(resid_fast, theta0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=maxfev)
print('LM1: rms %.3e nfev %d (elapsed %.0fs)' % (np.sqrt((sol.fun**2).mean()), sol.nfev, time.time()-tS))
best_th = sol.x.copy(); best_rms = np.sqrt((sol.fun**2).mean())
rem = 1250.0 - (time.time()-tS)
if best_rms > 1e-8 and rem > 200:
    maxfev2 = int(np.clip(rem*0.8/max(te,1e-3), 100, 5000))
    sol2 = least_squares(resid_fast, best_th, method='trf', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=maxfev2)
    r2 = np.sqrt((sol2.fun**2).mean())
    print('LM2(trf): rms %.3e nfev %d (elapsed %.0fs)' % (r2, sol2.nfev, time.time()-tS))
    if r2 < best_rms: best_th, best_rms = sol2.x.copy(), r2

Sig = vec_sym(v0 + Nsp@best_th)
C = W1@Sig@W1.T
rel = (v2model(C, G16)-v2)/v2
rho_all = C[ip,kp]/np.sqrt(v1[ip]*v1[kp])
print('FINAL Sigma: v2 rel resid rms %.3e max %.3e ; |rho| max %.4f ; lam min %.4g (elapsed %.0fs)'
      % (np.sqrt((rel**2).mean()), np.abs(rel).max(), np.abs(rho_all).max(), np.linalg.eigvalsh(Sig)[0], time.time()-tS))
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
np.save('/work/sigma.npy', Sig); np.save('/work/mu.npy', mu)
print('Sigma:\n', np.array2string(Sig, precision=5, suppress_small=True))
print('eig:', np.array2string(np.linalg.eigvalsh(Sig), precision=5))

print('=== candidate ===')
Mh = cov_h(C, G16)
lamQ, Q = np.linalg.eigh(Mh)
keep = lamQ > max(lamQ[-1]*1e-12, 0.0)
Mhalf = Q[:,keep]*np.sqrt(lamQ[keep])[None,:]
Mplus = (Q[:,keep]/np.sqrt(lamQ[keep])[None,:]).T
D = g2*g2/v2; Dh = np.sqrt(D)
print('rank(Cov_h)=%d  tr(D Cov_h)=%.6f vs sum g2^2=%.6f' % (keep.sum(), np.einsum('ji,ji->', W2*W2, Mh.T*0+ (D[:,None]*Mh).sum(1)[None,:]*0+0) if False else np.trace(np.diag(D)@ (W2@Mh@W2.T)), (g2*g2).sum()))
Gm = Dh[:,None]*W2@Mhalf
svG = np.linalg.svd(Gm, compute_uv=False)
tail = (svG[rkt:]**2).sum(); tot=(svG**2).sum()
print('sv(G):', np.array2string(svG[:16], precision=4))
print('estimated rel error: %.5f (gate %.5f); tail %.4f tot %.4f' % (tail/(g2*g2).sum(), gate, tail, tot))
Uh, Sh, Vht = np.linalg.svd(Gm, full_matrices=False)
Zr = (Uh[:,:rkt]*Sh[:rkt])@Vht[:rkt]
Xm = np.zeros((96,48)); act = Dh>0
Xm[act] = (Zr[act]/Dh[act,None])@Mplus
Xm[~act] = W2[~act]
Uf, Sf, Vtf = np.linalg.svd(Xm, full_matrices=False)
U = Uf[:, :rkt]*Sf[:rkt]; V = Vtf[:rkt]; bb = b2 + (W2-Xm)@Eh
print('max|U| %.3g max|V| %.3g max|b| %.3g ||UV-X|| %.2e finite %s'
      % (np.abs(U).max(), np.abs(V).max(), np.abs(bb).max(), np.linalg.norm(U@V-Xm),
         bool(np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(bb).all())))
np.savez('/work/answer.npz', U=np.asarray(U,dtype=np.float64), V=np.asarray(V,dtype=np.float64), b=np.asarray(bb,dtype=np.float64))
print('saved answer.npz', U.shape, V.shape, bb.shape, 'total elapsed %.0fs' % (time.time()-tS))
