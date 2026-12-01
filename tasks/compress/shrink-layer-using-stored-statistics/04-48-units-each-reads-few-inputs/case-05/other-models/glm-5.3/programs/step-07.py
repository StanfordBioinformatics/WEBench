# WHY: Build and cross-validate the closed-form machinery for E[h_i h_j] where h=relu(a_i u_i + c_i)
# with u jointly standard normal (this is exactly this network's h, since u=(z1-m1)/sqrt(v1) is standardized).
# Two independent implementations: (a) closed form with bivariate-normal CDF via 1D adaptive quadrature,
# (b) Gauss-Hermite conditioning quadrature (vectorized, used later for the full 48x48 covariance).
# Both are pure math on the stated equations; no network is run.
import numpy as np
from scipy.special import erf
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad

d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi  = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi  = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1)          # signed scale in h_i = relu(a_i u_i + c_i)
c = be1.copy()

def Eh_marg(ai,ci):
    s=abs(ai); z=ci/s if s>0 else 0.0
    return ci*Phi(z)+s*phi(z)

def pair_E_closed(a1,c1,a2,c2,rho):
    s1,s2 = abs(a1),abs(a2)
    r = rho*(1.0 if a1*a2>0 else -1.0)
    q = np.sqrt(max(1e-300,1-r*r))
    al,be = c1/s1, c2/s2
    P2 = quad(lambda t: phi(t)*Phi((be-r*t)/q), -12, al, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    f2 = np.exp(-(al*al-2*r*al*be+be*be)/(2*(1-r*r)))/(2*np.pi*q)
    return (c1*c2*P2 + c1*s2*phi(be)*Phi((al-r*be)/q) + c2*s1*phi(al)*Phi((be-r*al)/q)
            + s1*s2*(r*P2 + q*q*f2))

def pair_E_gh(a1,c1,a2,c2,rho,K=400):
    x,w = hermgauss(K); tt = np.sqrt(2)*x; ww = w/np.sqrt(np.pi)
    q = np.sqrt(max(1e-300,1-rho*rho)); s = abs(a2)*q
    mu = a2*rho*tt + c2
    m = np.where(s>0, mu*Phi(mu/s)+s*phi(mu/s), np.maximum(mu,0))
    return float(ww @ (np.maximum(a1*tt+c1,0.0)*m))

rng = np.random.default_rng(0)
print('--- pairwise cross-check (closed form vs GH) ---')
mx=0.0
for _ in range(8):
    a1,a2 = rng.normal(size=2)*2; c1,c2 = rng.normal(size=2)*0.5; rho = rng.uniform(-0.95,0.95)
    e1 = pair_E_closed(a1,c1,a2,c2,rho); e2 = pair_E_gh(a1,c1,a2,c2,rho)
    print('a=(%+.3f,%+.3f) c=(%+.3f,%+.3f) rho=%+.3f  closed=%.10f gh=%.10f diff=%.2e'%(a1,a2,c1,c2,rho,e1,e2,abs(e1-e2)))
    mx=max(mx,abs(e1-e2))
print('max diff:', mx)
print('--- marginals ---')
print('Eh_marg vs known Eh max diff:', np.abs(np.array([Eh_marg(a[i],c[i]) for i in range(48)])-np.linalg.lstsq(W2,m2-b2,rcond=None)[0]).max())
