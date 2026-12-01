# WHY: write a helper library with closed-form covariances of rectified Gaussian pairs (bivariate normal CDF via Plackett's formula, 1-D closed forms for rho=+-1); validate the formulas on abstract (alpha,beta,rho) triples against scipy's bivariate normal CDF and against the Rosenbaum closed form; inspect the support/block structure of W1. No network is run.
import numpy as np, textwrap
lib = r'''
import numpy as np
from scipy.special import ndtr

def phi(x):
    return np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

_GL = {}
def gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]

def bvn(ai, ak, rho, n=400):
    """For standard normal (U,V) with correlation rho (|rho|<1), returns
       Phi2 = P(U<ai, V<ak) = P(U+ai>0, V+ak>0)   and
       c    = Cov((U+ai)^+, (V+ak)^+) = int_0^rho Phi2(ai,ak;r) dr  (Price's theorem),
       via Plackett: Phi2 = Phi(ai)Phi(ak) + int_0^rho phi2(ai,ak;r) dr with r = sin(theta)."""
    x, w = gl(n)
    sgn = np.where(rho >= 0, 1.0, -1.0)
    tha = np.arcsin(np.abs(rho))                      # |theta_rho|
    t = 0.5*tha[:, None]*(1.0+x[None, :])            # |theta| nodes
    wt = 0.5*tha[:, None]*w[None, :]
    st = np.sin(t); ct2 = np.cos(t)**2
    d2 = (ai-sgn*ak)**2; pab = sgn*ai*ak
    g = np.exp(-d2[:, None]/(2.0*ct2) - pab[:, None]/(1.0+st))
    I0 = sgn*np.sum(wt*g, axis=1)/(2*np.pi)
    I1 = np.sum(wt*(np.abs(rho)[:, None]-st)*g, axis=1)/(2*np.pi)
    P = ndtr(ai)*ndtr(ak)
    return P+I0, rho*P+I1

def c_closed(ai, ak, rho, Phi2):
    """Rosenbaum-type closed form of Cov((U+ai)^+,(V+ak)^+) given Phi2."""
    s = np.sqrt(1-rho*rho)
    m = lambda a: a*ndtr(a)+phi(a)
    return ((rho+ai*ak)*Phi2 + ai*phi(ak)*ndtr((ai-rho*ak)/s) + ak*phi(ai)*ndtr((ak-rho*ai)/s)
            + s/(2*np.pi)*np.exp(-(ai*ai-2*rho*ai*ak+ak*ak)/(2*s*s)) - m(ai)*m(ak))

def c_par(ai, ak, sp):
    """Cov((U+ai)^+, (sp*U+ak)^+) for sp=+1 or -1 (perfectly (anti)correlated)."""
    m = lambda a: a*ndtr(a)+phi(a)
    mn = np.minimum(ai, ak); mx = np.maximum(ai, ak)
    cpos = (1+ai*ak)*ndtr(mn) + mx*phi(mn)
    Pm = ndtr(ai)+ndtr(ak)-1
    cneg = np.where(ai+ak > 0, (ai*ak-1)*Pm + ai*phi(ak) + ak*phi(ai), 0.0)
    return np.where(sp > 0, cpos, cneg) - m(ai)*m(ak)

def setup(W1, g1, be1):
    s = np.abs(g1); sg = np.sign(g1); al = be1/s
    m1 = al*ndtr(al)+phi(al)
    e2 = (1+al*al)*ndtr(al)+al*phi(al)
    I, K = np.triu_indices(len(g1), 1)
    supp = [tuple(np.nonzero(r)[0]) for r in W1]
    Wn = W1/np.linalg.norm(W1, axis=1, keepdims=True)
    cs = np.sum(Wn[I]*Wn[K], axis=1)
    par = np.array([(supp[i] == supp[k]) and (abs(c) > 1-1e-12) for i, k, c in zip(I, K, cs)])
    spar = np.sign(cs)*sg[I]*sg[K]
    return dict(s=s, sg=sg, al=al, m1=m1, mh=s*m1, varh=s*s*(e2-m1*m1), I=I, K=K, par=par, spar=spar, supp=supp)

def cov_from_rho(Rho, st, n=400):
    """Rho: correlation matrix of the pre-activations a (signs of g1 included).
       Returns C = Cov(h) and T with T_ik = dC_ik/dRho_ik (zero for structurally collinear pairs and the diagonal)."""
    I, K, par, al, s = st['I'], st['K'], st['par'], st['al'], st['s']
    rho = Rho[I, K]
    c = np.empty(len(I)); P2 = np.zeros(len(I))
    gen = ~par
    r = np.clip(rho[gen], -1+1e-13, 1-1e-13)
    P2g, cg = bvn(al[I[gen]], al[K[gen]], r, n)
    c[gen] = cg; P2[gen] = P2g
    c[par] = c_par(al[I[par]], al[K[par]], st['spar'][par])
    C = np.zeros_like(Rho); C[I, K] = s[I]*s[K]*c; C = C+C.T
    C[np.diag_indices_from(C)] = st['varh']
    T = np.zeros_like(Rho); T[I, K] = s[I]*s[K]*P2; T = T+T.T
    return C, T
'''
open('/work/lawlib.py','w').write(lib)
import sys; sys.path.insert(0,'/work')
import lawlib as ll
from scipy.stats import multivariate_normal
from scipy.special import ndtr
rng = np.random.default_rng(0)
# abstract formula validation (not network inputs)
n = 12
ai = rng.uniform(-2,2,n); ak = rng.uniform(-2,2,n)
rho = np.array([0.3,-0.5,0.9,-0.95,0.99,-0.999,0.9999,0.05,-0.7,0.999999,-0.99999,0.6])
ak[4] = ai[4]+1e-3; ak[9] = ai[9]+1e-2
P2a, ca = ll.bvn(ai,ak,rho,200)
P2b, cb = ll.bvn(ai,ak,rho,1600)
P2c, cc = ll.bvn(ai,ak,rho,6400)
ref = np.array([multivariate_normal(mean=[0,0],cov=[[1,r],[r,1]],allow_singular=True).cdf([a,b]) for a,b,r in zip(ai,ak,rho)])
print('Phi2 n=200 vs 6400 :', np.max(np.abs(P2a-P2c)), ' n=1600 vs 6400:', np.max(np.abs(P2b-P2c)))
print('Phi2 vs scipy       :', np.abs(P2c-ref))
print('c n=200 vs 6400     :', np.max(np.abs(ca-cc)), ' n=1600 vs 6400:', np.max(np.abs(cb-cc)))
print('c Price-integral vs Rosenbaum closed form:', np.abs(cc-ll.c_closed(ai,ak,rho,P2c)))
# limits rho -> +-1 against the collinear closed forms
for sp in (1.0,-1.0):
    r = np.full(n, sp*(1-1e-10))
    P2d, cd = ll.bvn(ai,ak,r,6400)
    print('collinear closed form vs rho->%+d limit:'%sp, np.max(np.abs(cd-ll.c_par(ai,ak,np.full(n,sp)))))
# zero-mean check against the arc-cosine kernel formula
r = np.linspace(-0.95,0.95,7); z = np.zeros(7)
P2e, ce = ll.bvn(z,z,r,200)
print('arc-cos check:', np.max(np.abs(ce - ((np.sqrt(1-r*r)+r*(np.pi/2+np.arcsin(r)))/(2*np.pi) - 1/(2*np.pi)))))

W1 = np.asarray(W['W1']); g1 = np.asarray(W['g1']); be1 = np.asarray(W['be1'])
st = ll.setup(W1,g1,be1)
from collections import defaultdict
d = defaultdict(list)
for i,sp in enumerate(st['supp']): d[sp].append(i)
for sp in sorted(d): print('support', sp, 'units', d[sp])
print('number of structurally collinear pairs', int(st['par'].sum()))
