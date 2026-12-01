# WHY: recover the hidden input covariance Sigma by solving the equations stated in the task (v1 = diag(W1 Sigma W1^T), v2 = diag(W2 Cov(h) W2^T)), with Cov(h) from closed-form rectified-bivariate-Gaussian moments (Plackett integral for the orthant probability). Objective computed from weights only; no network is run on any input.
import numpy as np, time
from scipy.special import erfc
from scipy.optimize import least_squares
from scipy.stats import multivariate_normal

A = {k: np.array(W[k]) for k in W}
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
n1 = 48
SQ2 = np.sqrt(2.0)
Qf = lambda x: 0.5*erfc(x/SQ2)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
a = np.abs(g1); t = -be1/a
e = phi(t) - t*Qf(t)
varh = a**2*((1+t**2)*Qf(t) - t*phi(t) - e**2)
iu = np.triu_indices(n1, 1)
ti = t[iu[0]]; tj = t[iu[1]]
aij = a[iu[0]]*a[iu[1]]; eij = e[iu[0]]*e[iu[1]]
QQ = Qf(ti)*Qf(tj)

def make(NQ):
    xg, wg = np.polynomial.legendre.leggauss(NQ)
    xh = (xg+1)/2
    def Lorth(rho):
        th = np.arcsin(rho)
        theta = th[:,None]*xh[None,:]
        s = np.sin(theta); c2 = np.cos(theta)**2
        integrand = np.exp(-(ti[:,None]**2 + tj[:,None]**2 - 2*ti[:,None]*tj[:,None]*s)/(2*c2))
        return QQ + (integrand@wg)*th/(4*np.pi)
    def Fpair(rho):
        Lo = Lorth(rho)
        sr2 = 1-rho**2; sr = np.sqrt(sr2)
        return (rho + ti*tj)*Lo - tj*phi(ti)*Qf((tj-rho*ti)/sr) - ti*phi(tj)*Qf((ti-rho*tj)/sr) + sr/(2*np.pi)*np.exp(-(ti**2 - 2*rho*ti*tj + tj**2)/(2*sr2))
    def covh(R):
        rho = np.clip(R[iu], -1+1e-12, 1-1e-12)
        F = Fpair(rho)
        K = np.zeros((n1,n1)); K[iu] = aij*(F - eij); K = K + K.T
        K[np.diag_indices(n1)] = varh
        return K
    return Lorth, Fpair, covh

L64, F64, covh64 = make(64)
L160, F160, covh160 = make(160)
rng = np.random.default_rng(0)
rho_t = rng.uniform(-0.995, 0.995, size=len(ti))
print("L quad 64 vs 160 max diff:", np.abs(L64(rho_t)-L160(rho_t)).max())
# compare to scipy bivariate cdf for a few pairs
Lq = L160(rho_t)
for idx in [0, 5, 100, 500, 900, 1127]:
    r = rho_t[idx]
    ref = multivariate_normal(mean=[0,0], cov=[[1,r],[r,1]]).cdf([-ti[idx], -tj[idx]])
    print(f"  pair {idx}: rho={r:+.4f} L_quad={Lq[idx]:.12f} scipy={ref:.12f}")
# Price-theorem check of closed form F: F(rho) = e_i e_j + int_0^rho L(r) dr
xo, wo = np.polynomial.legendre.leggauss(48)
acc = np.zeros(len(ti))
for x, w in zip(xo, wo):
    acc += w*L160(rho_t*(x+1)/2)
Fprice = eij + acc*rho_t/2
print("closed-form F vs Price integral max diff:", np.abs(F160(rho_t)-Fprice).max())

til = np.tril_indices(12)
def unpack(p):
    Lm = np.zeros((12,12)); Lm[til] = p
    return Lm@Lm.T
def resid(p, covh):
    Sig = unpack(p)
    C = W1@Sig@W1.T
    d = np.diag(C)
    R = C/np.sqrt(np.outer(d,d))
    K = covh(R)
    r2 = np.einsum('ji,il,jl->j', W2, K, W2)/v2 - 1
    return np.concatenate([d/v1 - 1, r2])

wn2 = (W1**2).sum(1)
c0 = (v1*wn2).sum()/(wn2**2).sum()
print("isotropic start scale c0 =", c0)
starts = [np.sqrt(c0)*np.eye(12)]
for sdd in range(3):
    r = np.random.default_rng(100+sdd)
    B = r.standard_normal((12,12))
    S0 = c0*(0.5*np.eye(12) + 0.5*B@B.T/12)
    starts.append(np.linalg.cholesky(S0))
sols = []
for k, L0 in enumerate(starts):
    t0 = time.time()
    p0 = L0[til]
    sol = least_squares(resid, p0, args=(covh64,), method='trf', x_scale='jac', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
    Sig = unpack(sol.x)
    rr = resid(sol.x, covh160)
    print(f"start {k}: cost={sol.cost:.3e} nfev={sol.nfev} status={sol.status} max|res|(160 nodes)={np.abs(rr).max():.3e}  max|res v1|={np.abs(rr[:48]).max():.3e} max|res v2|={np.abs(rr[48:]).max():.3e}  time={time.time()-t0:.1f}s")
    sols.append((sol, Sig))
S_ref = sols[0][1]
for k,(sol,Sig) in enumerate(sols):
    print(f"start {k}: max|Sigma - Sigma_0| = {np.abs(Sig-S_ref).max():.3e}; eig range {np.linalg.eigvalsh(Sig).min():.5g} .. {np.linalg.eigvalsh(Sig).max():.5g}")
best = min(range(len(sols)), key=lambda k: sols[k][0].cost)
sol, Sig = sols[best]
J = sol.jac
print("Jacobian singular values (largest 3, smallest 5):", np.linalg.svd(J, compute_uv=False)[[0,1,2,-5,-4,-3,-2,-1]])
print("eigenvalues of Sigma:", np.linalg.eigvalsh(Sig))
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
np.savez('/work/law.npz', Sigma=Sig, mu=mu, p=sol.x)
print("saved /work/law.npz")
