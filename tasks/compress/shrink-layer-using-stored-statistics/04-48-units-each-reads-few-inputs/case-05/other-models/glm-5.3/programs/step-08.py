# WHY: re-validate the closed-form pairwise E[relu(a1 u1+c1) relu(a2 u2+c2)] machinery with the
# correct scale convention (u = (z1-m1)/sqrt(v1) is standard normal, so h_i = relu(g1_i u_i + be1_i)),
# using stable Gauss-Hermite roots; cross-check two independent implementations on random params.
import numpy as np
from scipy.special import erf, roots_hermite
from scipy.integrate import quad
d = np.load('/work/loaded.npz')
g1, be1 = d['g1'], d['be1']
Phi  = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi  = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)

def pair_E_closed(a1,c1,a2,c2,rho):
    s1,s2 = abs(a1),abs(a2)
    r = rho*(1.0 if a1*a2>0 else -1.0)
    q = np.sqrt(max(1e-300,1-r*r))
    al,be = c1/s1, c2/s2
    P2 = quad(lambda t: phi(t)*Phi((be-r*t)/q), -12, al, epsabs=1e-14, epsrel=1e-13, limit=300)[0]
    f2 = np.exp(-(al*al-2*r*al*be+be*be)/(2*(1-r*r)))/(2*np.pi*q)
    return (c1*c2*P2 + c1*s2*phi(be)*Phi((al-r*be)/q) + c2*s1*phi(al)*Phi((be-r*al)/q)
            + s1*s2*(r*P2 + q*q*f2))

def pair_E_gh(a1,c1,a2,c2,rho,K=300):
    x,w = roots_hermite(K); tt = np.sqrt(2)*x; ww = w/np.sqrt(np.pi)
    q = np.sqrt(max(1e-300,1-rho*rho)); s = abs(a2)*q
    mu = a2*rho*tt + c2
    m = np.where(s>0, mu*Phi(mu/s)+s*phi(mu/s), np.maximum(mu,0))
    return float(ww @ (np.maximum(a1*tt+c1,0.0)*m))

rng = np.random.default_rng(0)
print('--- cross-check closed vs GH ---')
mx=0.0
for _ in range(10):
    a1,a2 = rng.normal(size=2)*2; c1,c2 = rng.normal(size=2)*0.5; rho = rng.uniform(-0.95,0.95)
    e1 = pair_E_closed(a1,c1,a2,c2,rho); e2 = pair_E_gh(a1,c1,a2,c2,rho)
    print('a=(%+.3f,%+.3f) c=(%+.3f,%+.3f) rho=%+.3f closed=%.10f gh=%.10f diff=%.2e'%(a1,a2,c1,c2,rho,e1,e2,abs(e1-e2)))
    mx=max(mx,abs(e1-e2))
print('max diff:', mx)
# marginal check with correct scale
Eh_known = np.linalg.lstsq(d['W2'], d['m2']-d['b2'], rcond=None)[0]
Eh_marg = np.array([be1[i]*Phi(be1[i]/abs(g1[i]))+abs(g1[i])*phi(be1[i]/abs(g1[i])) for i in range(48)])
print('marginal Eh vs truth: max diff =', np.abs(Eh_marg-Eh_known).max())
