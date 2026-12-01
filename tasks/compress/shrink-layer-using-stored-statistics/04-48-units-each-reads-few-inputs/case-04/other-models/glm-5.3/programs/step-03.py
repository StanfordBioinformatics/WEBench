# WHY: (A) verify identities/ranks; (B) build an accurate quadrature for
# bivariate rectified-Gaussian moments (integrand analytic after the split,
# panels aligned to the relu kink) and validate vs closed form, self-convergence
# and 2D trapezoid; (C) recover Sigma from exact moment equations (48 linear
# diag + 96 nonlinear v2) via POCS init + LM; (D) build the rank-12 candidate
# minimizing E||y'-y||^2 = tr(Delta Cov(h) Delta^T D) and save it.
import numpy as np, time
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares

def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W, n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2) = (load(n) for n in
    ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate = float(load('gate')[0]); rk = int(load('rank')[0])
n_h, n_in = 48, 12
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

print('=== A. diagnostics ===')
print('sv W1:', np.array2string(np.linalg.svd(W1, compute_uv=False), precision=4))
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
print('mu resid: %.2e' % np.linalg.norm(W1@mu+b1-m1))
print('mu:', np.array2string(mu, precision=5))
sgn = np.sign(g1); s = np.abs(g1); pos = s>0; a = be1.copy()
arg = np.where(pos, a/np.where(pos,s,1.0), 0.0)
Eh = np.where(pos, a*Phi(arg)+s*phi(arg), np.maximum(a,0.0))
Eh2 = np.where(pos, (a*a+s*s)*Phi(arg)+a*s*phi(arg), np.maximum(a,0.0)**2)
print('Eh vs m2 rel: %.2e' % (np.linalg.norm(W2@Eh+b2-m2)/np.linalg.norm(m2-b2)))
print('inactive:', int((~pos).sum()), 's range: %.3g %.3g  |a| max: %.3g  arg |.| max %.3f'
      % (s[pos].min() if pos.any() else 0, s.max(), np.abs(a).max(), np.abs(arg).max()))
print('v1 min: %.3g  v2 min: %.3g' % (v1.min(), v2.min()))
D = g2*g2/v2
print('g2 zero rows:', int((np.abs(g2)==0).sum()), ' sum g2^2: %.6f  gate %.5f rank %d' % ((g2*g2).sum(), gate, rk))
svD = np.linalg.svd(np.sqrt(D)[:,None]*W2, compute_uv=False)
print('unweighted tail rel (r=12): %.4f' % ((svD[12:]**2).sum()/(svD**2).sum()))

print('=== B. quadrature + validation ===')
def make_quad(ng=16, wmax=23):
    gx, gw = np.polynomial.legendre.leggauss(ng)
    w = (np.arange(wmax)[None,:,None] + 0.5) + 0.5*gx[None,None,:]
    wt = 0.5*gw[None,None,:]
    def f(aI, sI, aK, sK, rho):
        zst = -aI/sI
        zstc = np.maximum(zst, -9.5)
        wend = np.maximum(12.5 - zstc, 10.0)
        z = zstc[:,None,None] + w
        msk = (w < wend[:,None,None])
        r = np.clip(rho, -1+1e-12, 1-1e-12)
        sdk = sK*np.sqrt(np.maximum(1-r*r,0.0))
        ok = sdk > 1e-300
        beta = (aK[:,None,None] + (r*sK)[:,None,None]*z)/np.where(ok,sdk,1.0)[:,None,None]
        psi = aK[:,None,None]*Phi(beta) + np.where(ok,sdk,0.0)[:,None,None]*phi(beta)
        if (~ok).any():
            psi = np.where(ok[:,None,None], psi, np.maximum(aK[:,None,None] + (r*sK)[:,None,None]*z, 0.0))
        integ = sI[:,None,None]*(z - zst[:,None,None])*psi*phi(z)*msk
        return (integ*wt).sum((1,2))
    return f
q16 = make_quad(16); q28 = make_quad(28)
rt = np.linspace(-0.99, 0.99, 7)
cf = (np.sqrt(1-rt**2) + rt*(np.pi/2 + np.arcsin(rt)))/(2*np.pi)
got = q16(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), rt)
print('closed form max err: %.2e' % np.abs(got-cf).max())
rng = np.random.default_rng(1)
iu, ku = np.triu_indices(n_h, 1)
pvmask = pos[iu] & pos[ku]
okpair = pvmask & (np.abs(arg[iu])<=2.5) & (np.abs(arg[ku])<=2.5)
vidx = np.where(okpair)[0]
sel = rng.choice(vidx, 4, replace=False)
rho_r = rng.uniform(-0.95, 0.95, len(iu))
e1 = q16(a[iu[sel]], s[iu[sel]], a[ku[sel]], s[ku[sel]], rho_r[sel])
e2 = q28(a[iu[sel]], s[iu[sel]], a[ku[sel]], s[ku[sel]], rho_r[sel])
print('self-conv max diff: %.2e' % np.abs(e1-e2).max())
for t in range(len(sel)):
    p = sel[t]; i, k = iu[p], ku[p]; r = rho_r[p]
    M = 2001; tt = np.linspace(-10, 10, M); h = tt[1]-tt[0]
    wtt = np.full(M, h); wtt[0]=wtt[-1]=h/2
    Z1 = tt[:,None]; Z2 = tt[None,:]
    Xi = a[i] + s[i]*Z1
    Xk = a[k] + s[k]*(r*Z1 + np.sqrt(1-r*r)*Z2)
    val = np.maximum(Xi,0)*np.maximum(Xk,0)*phi(Z1)*phi(Z2)
    tv = ((val*wtt[None,:]).sum(1)*wtt).sum()
    print('trap pair (%d,%d) r=%.3f trap=%.8f quad=%.8f diff=%.1e' % (i,k,r,tv,e1[t],abs(tv-e1[t])))

print('=== C. recover Sigma ===')
ip, kp = iu[pvmask], ku[pvmask]
def cov_h(C):
    rho = sgn[ip]*sgn[kp]*C[ip,kp]/np.sqrt(v1[ip]*v1[kp])
    Ehk = q16(a[ip], s[ip], a[kp], s[kp], rho)
    off = np.zeros(len(iu)); off[pvmask] = Ehk - Eh[ip]*Eh[kp]
    M = np.zeros((n_h, n_h)); M[iu,ku] = off; M = M + M.T
    np.fill_diagonal(M, Eh2 - Eh**2)
    return M
def v2model(C): return np.einsum('ji,ji->j', W2, W2@cov_h(C))
idx = [(r,c) for r in range(n_in) for c in range(r, n_in)]
Alin = np.zeros((n_h,78))
for qq,(r,c) in enumerate(idx):
    Alin[:,qq] = W1[:,r]**2 if r==c else 2*W1[:,r]*W1[:,c]
svA = np.linalg.svd(Alin, compute_uv=False); rkA = int((svA>1e-10*svA[0]).sum())
Nsp = np.linalg.svd(Alin)[2][rkA:].T
v0 = np.linalg.lstsq(Alin, v1, rcond=None)[0]
print('Alin rank', rkA, 'null dim', Nsp.shape[1])
def sym_vec(S):
    v = np.zeros(78)
    for qq,(r,c) in enumerate(idx): v[qq] = S[r,c] if r==c else 2*S[r,c]
    return v
def vec_sym(v):
    S = np.zeros((n_in,n_in))
    for qq,(r,c) in enumerate(idx):
        if r==c: S[r,c]=v[qq]
        else: S[r,c]=S[c,r]=v[qq]
    return S
piv = np.linalg.pinv(Alin)
def proj_aff(vec): return vec + Alin.T@(piv@(v1-Alin@vec))
X = vec_sym(v0)
for it in range(400):
    lam, R = np.linalg.eigh(X); X = R@np.diag(np.maximum(lam,0))@R.T
    X = vec_sym(proj_aff(sym_vec(X)))
lamX = np.linalg.eigvalsh(X)
print('POCS lam min/max %.4g %.4g lin resid %.2e' % (lamX[0], lamX[-1],
      np.linalg.norm(Alin@sym_vec(X)-v1)/np.linalg.norm(v1)))
theta0 = np.linalg.lstsq(Nsp, sym_vec(X)-v0, rcond=None)[0]
def resid(th):
    Sg = vec_sym(v0 + Nsp@th)
    return (v2model(W1@Sg@W1.T)-v2)/v2
best=None
for si,th in enumerate([theta0, theta0+0.03*rng.standard_normal(Nsp.shape[1]), np.zeros(Nsp.shape[1])]):
    t0=time.time()
    sol = least_squares(resid, th, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=1500)
    rms = np.sqrt((sol.fun**2).mean())
    Sg = vec_sym(v0+Nsp@sol.x)
    print('start %d rms %.3e lammin %.3g t %.0fs' % (si, rms, np.linalg.eigvalsh(Sg)[0], time.time()-t0))
    if best is None or rms<best[0]: best=(rms, Sg.copy())
rms, Sig = best
C = W1@Sig@W1.T
rel = (v2model(C)-v2)/v2
rh_all = C[ip,kp]/np.sqrt(v1[ip]*v1[kp])
print('best v2 rel resid rms %.3e max %.3e ; |rho| max %.4f ; lam min %.4g'
      % (np.sqrt((rel**2).mean()), np.abs(rel).max(), np.abs(rh_all).max(), np.linalg.eigvalsh(Sig)[0]))
np.save('/work/sigma.npy', Sig); np.save('/work/mu.npy', mu)

print('=== D. candidate ===')
Mh = cov_h(C)
lamQ, Q = np.linalg.eigh(Mh)
keep = lamQ > max(lamQ[-1]*1e-12, 0.0)
Mhalf = Q[:,keep]*np.sqrt(lamQ[keep])[None,:]
Mplus = (Q[:,keep]/np.sqrt(lamQ[keep])[None,:]).T
Dh = np.sqrt(D)
G = Dh[:,None]*W2@Mhalf
svG = np.linalg.svd(G, compute_uv=False)
tail = (svG[rk:]**2).sum(); tot=(svG**2).sum()
print('rank(Mh)=%d  sv(G)[:16]:' % keep.sum(), np.array2string(svG[:16], precision=4))
print('analytic rel err: %.5f (gate %.5f) ; tot %.4f vs sum g2^2 %.4f' % (tail/tot, gate, tot, (g2*g2).sum()))
Uh, Sh, Vht = np.linalg.svd(G, full_matrices=False)
Zr = (Uh[:,:rk]*Sh[:rk])@Vht[:rk]
Xm = np.zeros((96,48)); act = Dh>0
Xm[act] = (Zr[act]/Dh[act,None])@Mplus
Xm[~act] = W2[~act]
Uf, Sf, Vtf = np.linalg.svd(Xm, full_matrices=False)
U = Uf[:, :rk]*Sf[:rk]; V = Vtf[:rk]; bb = b2 + (W2-Xm)@Eh
print('max|U| %.3g max|V| %.3g max|b| %.3g  ||UV-X|| %.2e  finite %s'
      % (np.abs(U).max(), np.abs(V).max(), np.abs(bb).max(), np.linalg.norm(U@V-Xm),
         np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(bb).all()))
np.savez('/work/answer.npz', U=np.asarray(U,dtype=np.float64), V=np.asarray(V,dtype=np.float64), b=np.asarray(bb,dtype=np.float64))
print('saved answer.npz shapes', U.shape, V.shape, bb.shape)
