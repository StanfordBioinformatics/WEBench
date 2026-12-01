# WHY: fast accurate P2 = Phi2(alpha,beta;r) via composite Gauss-Legendre (smooth integrand),
# validated three ways: vs scipy quad, vs scipy.stats.multivariate_normal.cdf, vs Monte Carlo of the
# relu-covariance formula. This is the building block for recovering Sigma exactly.
import numpy as np, time
from scipy.special import erf, roots_legendre
from scipy.integrate import quad
from scipy.stats import multivariate_normal
d = np.load('/work/loaded.npz')
g1, be1 = d['g1'], d['be1']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)

# composite GL nodes on (-12, alpha): panels in t-space
NP, NG = 8, 32
gx, gw = roots_legendre(NG)
panels = np.array([-12,-8,-5,-3,-1.5,0,1.5,3,5])*1.0  # 8 panels; extend to alpha per pair
def P2_vec(alpha, beta, r):
    # alpha,beta,r arrays of same shape
    alpha = np.asarray(alpha,float); beta=np.asarray(beta,float); r=np.asarray(r,float)
    q = np.sqrt(np.maximum(1e-300,1-r*r))
    shp = alpha.shape
    A = alpha.ravel(); B = beta.ravel(); R = r.ravel(); Q = q.ravel()
    lo = np.maximum(-12.0, np.minimum(A-1e-9, panels[None,1:]))  # not used; build per-panel below
    # per-pair: panels [-12, ...] up to A: use fixed panel edges, clip at A
    edges = np.concatenate([panels, [np.inf]])
    tot = np.zeros_like(A)
    for k in range(len(panels)-1):
        e0, e1 = panels[k], panels[k+1]
        hi = np.minimum(e1, A)
        lo_ = np.full_like(A, e0)
        w = np.where(hi > lo_, (hi-lo_)/2, 0.0)
        ctr = (hi+lo_)/2
        # nodes: (NG,) x (M,)
        t = ctr[None,:] + w[None,:]*gx[:,None]
        val = np.exp(-t*t/2)/np.sqrt(2*np.pi) * Phi((B[None,:]-R[None,:]*t)/Q[None,:])
        tot += (val*gw[:,None]).sum(axis=0)*w
    # final partial panel from panels[-1] to A if A > panels[-1]
    lo_ = np.full_like(A, panels[-1]); hi = A
    w = np.where(hi>lo_, (hi-lo_)/2, 0.0); ctr=(hi+lo_)/2
    t = ctr[None,:] + w[None,:]*gx[:,None]
    val = np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((B[None,:]-R[None,:]*t)/Q[None,:])
    tot += (val*gw[:,None]).sum(axis=0)*w
    # integrate up to -12 with far-left tail approximation: negligible (phi(-12)~0)
    return tot.reshape(shp)

def Ehh_pair(a1,c1,a2,c2,rho,fun=None):
    s1,s2 = abs(a1),abs(a2)
    r = rho*(1.0 if a1*a2>0 else -1.0)
    q = np.sqrt(max(1e-300,1-r*r)); al,be = c1/s1, c2/s2
    P2 = P2_vec(np.array([al]),np.array([be]),np.array([r]))[0]
    f2 = np.exp(-(al*al-2*r*al*be+be*be)/(2*(1-r*r)))/(2*np.pi*q)
    return (c1*c2*P2 + c1*s2*phi(be)*Phi((al-r*be)/q) + c2*s1*phi(al)*Phi((be-r*al)/q)
            + s1*s2*(r*P2+q*q*f2))

rng = np.random.default_rng(1)
print('--- P2_vec vs scipy quad vs mvn cdf ---')
mxq=mxm=0
for _ in range(6):
    al,be = rng.uniform(-3,3,2); r = rng.uniform(-0.95,0.95)
    ref = quad(lambda t: phi(t)*Phi((be-r*t)/np.sqrt(1-r*r)), -12, al, epsabs=1e-14, epsrel=1e-13, limit=300)[0]
    mvn = multivariate_normal(mean=[0,0],cov=[[1,r],[r,1]]).cdf([al,be])
    fast = P2_vec(np.array([al]),np.array([be]),np.array([r]))[0]
    print('al=%+.3f be=%+.3f r=%+.3f  quad=%.12f mvn=%.12f fast=%.12f  |f-q|=%.1e |f-m|=%.1e'%(al,be,r,ref,mvn,fast,abs(fast-ref),abs(fast-mvn)))
    mxq=max(mxq,abs(fast-ref)); mxm=max(mxm,abs(fast-mvn))
print('max |fast-quad|=%.2e  max |fast-mvn|=%.2e'%(mxq,mxm))
print('--- Ehh_pair vs Monte Carlo (independent math check) ---')
for _ in range(5):
    a1,a2 = rng.normal(size=2)*2; c1,c2=rng.normal(size=2)*0.7; rho=rng.uniform(-0.9,0.9)
    C=np.array([[1,rho],[rho,1]]); Lc=np.linalg.cholesky(C)
    T = rng.standard_normal((4_000_000,2))@Lc.T
    mc = np.mean(np.maximum(a1*T[:,0]+c1,0)*np.maximum(a2*T[:,1]+c2,0))
    ex = Ehh_pair(a1,c1,a2,c2,rho)
    print('a=(%+.2f,%+.2f) c=(%+.2f,%+.2f) rho=%+.2f  exact=%.6f  mc=%.6f  diff=%.2e'%(a1,a2,c1,c2,rho,ex,mc,abs(ex-mc)))
