# Conversation of Claude Fable 5.2: Shrink a layer using its stored statistics: 48 units, each reads few inputs, case 05

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../../README.md) |
| Model | Claude Fable 5.2 (`claude-fable-5-2`), reasoning effort max |
| Connection | Claude Code command-line client with its built-in tools turned off |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 36 |
| Test runs used | 24 of 50 |
| Model time | 14.5 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** The solver recovered the input law analytically from the normalisation constants and built a PCA-based rank-12 layer from population moments. EXECUTE was used only for validation, and the answer was never refit to the results.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Claude Fable 5.2

I'll start by inspecting the arrays and running two consistency checks that need no network run: recovering mu from `m1 = W1 mu + b1`, and checking `m2` against the closed-form mean of the rectified Gaussian hidden units.

```python
# WHY: inspect the given arrays; recover mu from m1 = W1 mu + b1 (least squares between weight tensors); check m2 against the closed-form E[h] to confirm my reading of the normalisation constants. No network is run on any input.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=5, suppress=True, linewidth=220)
print(type(W))
keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, 'min', float(a.min()), 'max', float(a.max()), 'finite', bool(np.all(np.isfinite(a))))
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
print('rank', W['rank'], 'gate', W['gate'])

# mu from the first-layer means
mu, res, rk, sv = np.linalg.lstsq(W1, m1-b1, rcond=None)
print('mu', mu)
print('mu-equation relative residual', np.linalg.norm(W1@mu-(m1-b1))/np.linalg.norm(m1-b1), 'rank', rk)
print('sing. values W1', sv)

# closed-form mean of h_i = relu(a_i), a_i ~ N(be1_i, g1_i^2)
s = np.abs(g1); al = be1/s
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
mh = s*(al*ndtr(al)+phi(al))
m2_model = W2@mh+b2
print('m2 check: max abs diff', np.max(np.abs(m2_model-m2)), ' rel (norm)', np.linalg.norm(m2_model-m2)/np.linalg.norm(m2))
print('g1', g1)
print('be1', be1)
print('alpha=be1/|g1|', al)
print('v1', v1)
print('|g2| min/max', np.abs(g2).min(), np.abs(g2).max())
print('v2 min/max', v2.min(), v2.max())
print('g2/sqrt(v2) abs min/max', np.abs(g2/np.sqrt(v2)).min(), np.abs(g2/np.sqrt(v2)).max())
print('sing. values W2', np.linalg.svd(W2, compute_uv=False))
# cosines between rows of W1 (weight-only quantity)
Wn = W1/np.linalg.norm(W1,axis=1,keepdims=True)
cs = Wn@Wn.T; np.fill_diagonal(cs,0)
print('max |cos| between rows of W1', np.abs(cs).max())
```

> **Reviewer note on this step (code): allowed.** Least squares between given weight tensors and a closed-form population mean; no specific input is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1 (48, 12) float64 min -1.3681455496283268 max 2.4225736963006974 finite True
b1 (48,) float64 min -2.498415475844217 max 2.171501071245843 finite True
m1 (48,) float64 min -3.6262259844538796 max 4.855266477553154 finite True
v1 (48,) float64 min 1.866498294832929e-07 max 8.164454067070986 finite True
g1 (48,) float64 min 0.6056180869877926 max 1.3955161718940632 finite True
be1 (48,) float64 min -1.8547989193901038 max 0.8142167915130892 finite True
W2 (96, 48) float64 min -1.0063705798834301 max 1.0523568230540645 finite True
b2 (96,) float64 min -1.2828247466173617 max 1.1706218230983516 finite True
m2 (96,) float64 min -2.1533270800603126 max 1.6936611663337837 finite True
v2 (96,) float64 min 0.008846133453788216 max 2.1209108948050535 finite True
g2 (96,) float64 min 0.6029621451744306 max 1.3907474224632375 finite True
be2 (96,) float64 min -1.114989266645896 max 1.5647280942591522 finite True
rank (1,) float64 min 12.0 max 12.0 finite True
gate (1,) float64 min 0.07332 max 0.07332 finite True
rank [12.] gate [0.07332]
mu [ 0.00298  1.33567 -0.30298 -0.76381 -0.37786 -0.87636 -1.53521  0.91506 -0.59764  0.02324  0.84708  1.54764]
mu-equation relative residual 4.770596057982749e-16 rank 12
sing. values W1 [3.44011 3.28094 2.37953 2.34595 2.28529 2.28088 2.13104 2.05443 1.72825 1.24318 1.11422 0.28932]
m2 check: max abs diff 0.0  rel (norm) 0.0
g1 [1.33378 0.84816 1.11006 1.23642 1.20793 0.84967 1.30651 1.14072 0.65069 1.25724 1.36323 0.95486 0.73339 1.25533 0.75836 1.19092 1.36503 0.97077 0.88603 0.94906 0.87345 1.32425 0.9754  0.60562 0.63118 1.28106 0.8042
 0.89219 0.71961 1.10224 0.99278 1.18301 0.61554 1.19954 1.39552 0.6601  1.13584 1.04227 1.18514 0.93335 0.84387 1.28231 1.01965 1.26591 1.24566 0.67748 0.8467  1.03387]
be1 [-0.81094 -0.31206 -1.1948  -1.41642 -1.23871 -0.73323 -0.55007 -0.51235 -0.76147 -1.8548   0.63228 -0.96333  0.10951  0.2323  -1.08193 -1.14724  0.81422  0.1152  -0.2791  -0.32955  0.25805 -1.28397 -0.34013  0.26847
 -0.47428 -1.27708 -1.14881 -0.50958  0.22406 -0.9053  -0.79205  0.23302 -0.53488 -1.57301 -1.1625   0.09303 -0.92664  0.15913  0.28063 -0.28207  0.58001 -0.85573  0.10645  0.59899  0.67234  0.30215  0.44163  0.55944]
alpha=be1/|g1| [-0.608   -0.36793 -1.07634 -1.14558 -1.02548 -0.86296 -0.42102 -0.44914 -1.17025 -1.47529  0.46381 -1.00888  0.14932  0.18505 -1.42667 -0.96332  0.59648  0.11867 -0.315   -0.34724  0.29544 -0.96958 -0.34871  0.44329
 -0.75141 -0.99689 -1.42852 -0.57116  0.31136 -0.82132 -0.7978   0.19697 -0.86897 -1.31134 -0.83303  0.14094 -0.81582  0.15268  0.23679 -0.30221  0.68733 -0.66733  0.1044   0.47317  0.53975  0.44599  0.5216   0.54111]
v1 [0.93708 1.33296 0.09814 0.19193 0.03793 0.14175 2.41812 8.16445 0.1728  2.34635 4.25834 0.13901 0.0214  0.03715 0.35034 0.0073  0.14955 0.63562 0.06295 0.0085  0.15373 0.20046 0.20352 0.34346 0.37312 0.1738  0.00866
 0.33492 0.      0.391
... [824 more characters in messages.jsonl]
~~~~

### Step 2: Claude Fable 5.2

The `m2` check matches exactly, so the reading of the constants is right, and mu is recovered to machine precision. Two things need a closer look before solving for Sigma: some rows of W1 look parallel (max |cos| prints as 1.0), and v1 spans seven orders of magnitude.

```python
# WHY: examine weight-only structure of W1 (row norms, near-parallel rows, rank of the linear system v1_i = w_i^T Sigma w_i) before setting up the equations for Sigma. No network is run.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
nr = np.linalg.norm(W1,axis=1)
print('row norms W1', nr)
print('v1 full precision', np.array2string(v1, precision=12, suppress_small=False, floatmode='maxprec'))
Wn = W1/nr[:,None]
cs = Wn@Wn.T
iu = np.triu_indices(48,1)
c = cs[iu]
order = np.argsort(-np.abs(c))[:25]
for o in order:
    print('pair', iu[0][o], iu[1][o], 'cos', repr(c[o]), '1-|cos|', 1-abs(c[o]))
print('hist |cos|', np.histogram(np.abs(c), bins=[0,0.2,0.4,0.6,0.8,0.9,0.99,0.999,1.0000001])[0])
# linear system for Sigma from v1: v1_i = sum_{a<=b} w_ia w_ib (2-delta) Sigma_ab
ia, ib = np.triu_indices(12)
A1 = W1[:,ia]*W1[:,ib]*np.where(ia==ib,1.0,2.0)
sv = np.linalg.svd(A1, compute_uv=False)
print('A1 shape', A1.shape, 'sing values', sv)
# v1 / |w|^2 (variance per unit length along each row direction)
print('v1/|w|^2', v1/nr**2)
print('W2 row norms min/max', np.linalg.norm(W2,axis=1).min(), np.linalg.norm(W2,axis=1).max())
print('W1 first rows'); print(W1[:6])
```

> **Reviewer note on this step (code): allowed.** Weight-only structure analysis.

**Test harness** (ran the program)

~~~~text
row norms W1 [0.933748 1.302931 1.572664 0.483505 0.638332 0.851635 1.499965 2.872095 0.929142 1.388384 2.144501 0.656509 0.805403 1.455792 1.22837  0.379305 0.797831 1.302411 0.560823 0.191323 0.876375 0.730701 0.491825 1.456342
 1.365326 0.602923 0.208029 0.558231 0.000609 0.882924 0.317358 0.675262 1.183405 0.545777 0.977621 0.36037  1.434106 1.076826 0.817647 1.166412 1.288986 0.446852 1.161526 0.862559 0.289318 0.260703 2.69271  0.077168]
v1 full precision [9.370758754588e-01 1.332963063252e+00 9.814357394012e-02 1.919343074393e-01 3.793412249686e-02 1.417536965323e-01 2.418121624606e+00 8.164454067071e+00 1.727965525859e-01 2.346349210208e+00 4.258338309609e+00
 1.390133831476e-01 2.139992426921e-02 3.715350182610e-02 3.503409725110e-01 7.295981950780e-03 1.495509758347e-01 6.356152208387e-01 6.295383789626e-02 8.498970002971e-03 1.537272648895e-01 2.004577344242e-01
 2.035196083210e-01 3.434636287577e-01 3.731162209047e-01 1.737993535069e-01 8.661987991420e-03 3.349222252655e-01 1.866498294833e-07 3.919653048970e-01 1.029895491632e-01 2.292696565737e-01 1.899778431899e+00
 1.019568303987e-01 1.818079037852e-01 7.213508560624e-02 3.834084283360e-01 7.336545826205e-01 7.185350171824e-01 1.462244554915e+00 2.022819254640e+00 2.146064933503e-01 2.700405956447e-01 1.981083363834e-01
 1.484477507893e-02 2.526395516630e-02 2.170708317907e+00 2.994184094256e-03]
pair 0 27 cos np.float64(-1.0) 1-|cos| 0.0
pair 39 41 cos np.float64(-1.0) 1-|cos| 0.0
pair 38 39 cos np.float64(1.0) 1-|cos| 0.0
pair 38 41 cos np.float64(-1.0) 1-|cos| 0.0
pair 31 47 cos np.float64(1.0) 1-|cos| 0.0
pair 26 42 cos np.float64(-1.0) 1-|cos| 0.0
pair 28 31 cos np.float64(1.0) 1-|cos| 0.0
pair 28 29 cos np.float64(-1.0) 1-|cos| 0.0
pair 29 31 cos np.float64(-1.0) 1-|cos| 0.0
pair 27 38 cos np.float64(1.0) 1-|cos| 0.0
pair 27 39 cos np.float64(1.0) 1-|cos| 0.0
pair 29 47 cos np.float64(-1.0) 1-|cos| 0.0
pair 28 47 cos np.float64(1.0) 1-|cos| 0.0
pair 0 41 cos np.float64(1.0) 1-|cos| 0.0
pair 0 39 cos np.float64(-1.0) 1-|cos| 0.0
pair 0 38 cos np.float64(-1.0) 1-|cos| 0.0
pair 27 41 cos np.float64(-1.0) 1-|cos| 0.0
pair 18 42 cos np.float64(1.0) 1-|cos| 0.0
pair 20 26 cos np.float64(-1.0) 1-|cos| 0.0
pair 20 24 cos np.float64(-1.0) 1-|cos| 0.0
pair 18 24 cos np.float64(-1.0) 1-|cos| 0.0
pair 18 26 cos np.float64(-1.0) 1-|cos| 0.0
pair 24 42 cos np.float64(-1.0) 1-|cos| 0.0
pair 18 20 cos np.float64(1.0) 1-|cos| 0.0
pair 20 42 cos np.float64(1.0) 1-|cos| 0.0
hist |cos| [978  32  31  18   6  20   6  37]
A1 shape (48, 78) sing values [10.423134  8.471762  4.890341  3.745674  3.109255  2.873527  2.720626  2.657293  2.594433  1.609802  1.509337  1.440411  0.903137  0.786374  0.644972  0.36068   0.083705  0.        0.        0.        0.
  0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.        0.
  0.        0.        0.        0.        0. 
... [1349 more characters in messages.jsonl]
~~~~

### Step 3: Claude Fable 5.2

W1 is sparse with block structure, so many hidden units are exactly collinear (rho = ±1) and the v1 equations only fix 17 of the 78 entries of Sigma. The rest must come from the v2 equations. I'll write a small library with closed-form covariances of rectified Gaussian pairs (bivariate normal CDF via Plackett's formula, exact formulas for collinear pairs), validate it on abstract parameters, and print the block structure.

```python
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
```

> **Reviewer note on this step (code): allowed.** Validates closed-form Gaussian moment formulas on abstract parameters, not network inputs.

**Test harness** (ran the program)

~~~~text
Phi2 n=200 vs 6400 : 1.8846035843012032e-12  n=1600 vs 6400: 2.0539125955565396e-14
Phi2 vs scipy       : [2.22044605e-16 2.09034179e-16 2.41473508e-15 2.02789174e-15
 4.32986980e-15 4.66293670e-15 5.60662627e-15 5.55111512e-17
 1.38083989e-15 1.64313008e-14 9.43689571e-15 3.81639165e-17]
c n=200 vs 6400     : 1.912359159916832e-14  n=1600 vs 6400: 2.3592239273284576e-14
c Price-integral vs Rosenbaum closed form: [2.77555756e-17 5.57713598e-16 4.76008122e-15 5.32305320e-15
 8.99280650e-15 4.66293670e-15 1.52100554e-14 1.28369537e-16
 1.96544170e-15 6.40598685e-14 1.17683641e-14 6.52256027e-16]
collinear closed form vs rho->+1 limit: 9.591161198585496e-11
collinear closed form vs rho->-1 limit: 9.19077036698468e-11
arc-cos check: 1.1102230246251565e-16
support (np.int64(0),) units [28, 29, 31, 47]
support (np.int64(1),) units [8, 18, 20, 24, 26, 42]
support (np.int64(2), np.int64(4)) units [1, 3, 10, 30, 35, 40, 45]
support (np.int64(3), np.int64(6), np.int64(9)) units [2, 4, 5, 11, 12, 15, 16, 17, 23, 25, 33, 34, 36, 46]
support (np.int64(5),) units [0, 6, 27, 38, 39, 41]
support (np.int64(7), np.int64(11)) units [7, 9, 13, 21, 22, 32, 37, 43]
support (np.int64(8),) units [44]
support (np.int64(10),) units [14, 19]
number of structurally collinear pairs 37

[passes left 50 of 50; replies left 87 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 4: Claude Fable 5.2

The formulas agree to about 1e-14, and the blocks are {0}, {1}, {5}, {8}, {10}, {2,4}, {7,11}, {3,6,9}. Now I solve the moment equations for Sigma: 48 linear equations from v1 and 96 nonlinear ones from v2, with Sigma = L Lᵀ and an analytic Jacobian. The objective uses only the given constants and weights.

```python
# WHY: numerically solve the task's moment equations for Sigma: v1_i = w_i^T Sigma w_i and v2_j = W2_j Cov(h) W2_j^T (Cov(h) in closed form as a function of Sigma). Unknown: Cholesky factor of Sigma (78 numbers); 144 equations. Objective depends only on the given constants/weights. No network is run.
import numpy as np, sys, time
sys.path.insert(0,'/work')
import lawlib as ll
from scipy.optimize import least_squares
np.set_printoptions(precision=5, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
st = ll.setup(W1,g1,be1)
sg = st['sg']
tr, tc = np.tril_indices(12)
def unpack(p):
    L = np.zeros((12,12)); L[tr,tc] = p; return L
def evaluate(p, n=400, jac=True):
    L = unpack(p)
    Z = W1@L
    nz = np.linalg.norm(Z,axis=1)
    q = sg[:,None]*Z/nz[:,None]
    Rho = q@q.T
    C,T = ll.cov_from_rho(Rho, st, n)
    v2m = np.einsum('ji,ik,jk->j', W2, C, W2)
    r = np.concatenate([nz**2/v1-1, v2m/v2-1])
    if not jac: return r
    J1 = 2*Z[:,None,:]*W1[:,:,None]/v1[:,None,None]
    Mall = W2[:,:,None]*W2[:,None,:]*T[None]/v2[:,None,None]
    MQ = Mall@q
    Mr = np.sum(Mall*Rho[None],axis=2)
    H = 2*(sg/nz)[None,:,None]*(MQ - Mr[:,:,None]*q[None])
    J2 = np.einsum('ia,jic->jac', W1, H)
    J = np.concatenate([J1[:,tr,tc], J2[:,tr,tc]],axis=0)
    return r, J

# start: block-diagonal Sigma from the linear v1 equations (min-norm solution has zero cross-block entries)
ia, ib = np.triu_indices(12)
A1 = W1[:,ia]*W1[:,ib]*np.where(ia==ib,1.0,2.0)
sol = np.linalg.lstsq(A1, v1, rcond=1e-10)[0]
S0 = np.zeros((12,12)); S0[ia,ib] = sol; S0 = S0 + S0.T - np.diag(np.diag(S0))
print('v1 linear system residual (rel):', np.linalg.norm(A1@sol-v1)/np.linalg.norm(v1))
print('Sigma0 (block diagonal):'); print(S0)
print('eig Sigma0', np.linalg.eigvalsh(S0))
L0 = np.linalg.cholesky(S0)
p0 = L0[tr,tc]

# finite-difference check of the Jacobian at a perturbed point
rng = np.random.default_rng(1)
pt = p0 + 0.05*rng.standard_normal(p0.size)
r,J = evaluate(pt)
Jfd = np.zeros_like(J)
for a in range(pt.size):
    e = np.zeros(pt.size); e[a] = 1e-6
    Jfd[:,a] = (evaluate(pt+e,jac=False)-evaluate(pt-e,jac=False))/2e-6
print('Jacobian check: max abs diff', np.max(np.abs(J-Jfd)), 'max |J|', np.max(np.abs(J)))

cache = {}
def f(p):
    key = p.tobytes()
    if cache.get('k') != key:
        cache['k'] = key; cache['r'], cache['J'] = evaluate(p)
    return cache['r']
def jf(p):
    f(p); return cache['J']
t0 = time.time()
res = least_squares(f, p0, jac=jf, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
print('LM from block-diagonal start: cost', res.cost, 'nfev', res.nfev, 'status', res.status, 'time', time.time()-t0)
r = res.fun
print('max |r1|', np.max(np.abs(r[:48])), 'max |r2|', np.max(np.abs(r[48:])), 'rms', np.sqrt(np.mean(r**2)))
p = res.x.copy()
# Gauss-Newton polish with more quadrature nodes
for it in range(6):
    r,J = evaluate(p, n=1600)
    dp = np.linalg.lstsq(J, -r, rcond=None)[0]
    print('  polish', it, 'max|r|', np.max(np.abs(r)), '|dp|', np.linalg.norm(dp))
    p = p + dp
r,J = evaluate(p, n=1600)
print('final max |r1|', np.max(np.abs(r[:48])), 'max |r2|', np.max(np.abs(r[48:])))
L = unpack(p); Sig = L@L.T
print('Sigma:'); print(Sig)
print('eig Sigma', np.linalg.eigvalsh(Sig))
d = np.sqrt(np.diag(Sig)); print('correlation matrix of x:'); print(Sig/np.outer(d,d))
print('singular values of Jacobian at solution:', np.linalg.svd(J, compute_uv=False))
np.savez('/work/sol_main.npz', Sigma=Sig, L=L, p=p, r=r)
```

> **Reviewer note on this step (code): allowed.** Solves for Sigma from the given normalisation constants with analytic moment formulas; no behavior data or network execution is involved.

**Test harness** (ran the program)

~~~~text
v1 linear system residual (rel): 2.5147001521591474e-15
Sigma0 (block diagonal):
[[ 0.50281  0.       0.      -0.       0.       0.      -0.       0.      -0.       0.       0.       0.     ]
 [ 0.       0.20016 -0.      -0.      -0.      -0.      -0.       0.       0.       0.      -0.      -0.     ]
 [ 0.      -0.       0.38705 -0.      -0.49131  0.       0.       0.       0.      -0.       0.       0.     ]
 [-0.      -0.      -0.       0.19037 -0.      -0.      -0.1266  -0.      -0.       0.07922 -0.      -0.     ]
 [ 0.      -0.      -0.49131 -0.       1.22409  0.       0.       0.       0.       0.       0.       0.     ]
 [ 0.      -0.       0.      -0.       0.       1.07477  0.       0.       0.       0.       0.       0.     ]
 [-0.      -0.       0.      -0.1266   0.       0.       0.34029  0.       0.      -0.16067  0.       0.     ]
 [ 0.       0.       0.      -0.       0.       0.       0.       0.10127  0.       0.       0.       0.34168]
 [-0.       0.       0.      -0.       0.       0.       0.       0.       0.17735  0.       0.       0.     ]
 [ 0.       0.      -0.       0.07922  0.       0.      -0.16067  0.       0.       0.09697  0.       0.     ]
 [ 0.      -0.       0.      -0.       0.       0.       0.       0.       0.       0.       0.23218  0.     ]
 [ 0.      -0.       0.      -0.       0.       0.       0.       0.34168  0.       0.       0.       1.26355]]
eig Sigma0 [0.00826 0.01534 0.11909 0.16017 0.17735 0.20016 0.23218 0.49322 0.50281 1.07477 1.35655 1.45097]
Jacobian check: max abs diff 5.608607911433694e-09 max |J| 13.690422975340184
LM from block-diagonal start: cost 3.7292166699158925e-29 nfev 111 status 3 time 3.8454930782318115
max |r1| 7.771561172376096e-16 max |r2| 3.1086244689504383e-15 rms 7.19685180971889e-16
  polish 0 max|r| 1.687538997430238e-14 |dp| 2.676949429780438e-13
  polish 1 max|r| 1.176836406102666e-14 |dp| 6.276506388058625e-14
  polish 2 max|r| 1.1324274851176597e-14 |dp| 1.713181180790104e-14
  polish 3 max|r| 1.1546319456101628e-14 |dp| 2.1882629524487745e-14
  polish 4 max|r| 1.1102230246251565e-14 |dp| 3.406506734820776e-14
  polish 5 max|r| 1.176836406102666e-14 |dp| 3.6243112830669763e-14
final max |r1| 3.1086244689504383e-15 max |r2| 1.1102230246251565e-14
Sigma:
[[ 0.50281 -0.11182 -0.03869  0.2141  -0.46592 -0.72298  0.07989 -0.15718  0.26143 -0.00803 -0.03337 -0.59794]
 [-0.11182  0.20016  0.25207  0.06961 -0.2385   0.19347 -0.24167  0.11747 -0.0156   0.11326 -0.17081  0.41729]
 [-0.03869  0.25207  0.38705  0.16498 -0.49131  0.09758 -0.33765  0.13209  0.04714  0.17029 -0.27833  0.47467]
 [ 0.2141   0.06961  0.16498  0.19037 -0.46031 -0.28954 -0.1266  -0.00873  0.14831  0.07922 -0.14873 -0.04317]
 [-0.46592 -0.2385  -0.49131 -0.46031  1.22409  0.61678  0.40921 -0.02348 -0.3437  -0.22721  0.43857 -0.06411]
 [-0.72298  0.19347  0.09758 -0.28954  0.61678  1.07477 -0.16596  0.24773 -0.37914  0.03975  0.0109   0.93895]
 [ 0.07989 -0.24167 -0.33765 -0.1266   0.40921 -0.16596  0.34
... [2897 more characters in messages.jsonl]
~~~~

### Step 5: Claude Fable 5.2

The solve converged with all 144 equations satisfied to about 1e-14, and the Jacobian has full rank 78 with singular values from 0.018 to 17, so Sigma is well determined. It has two large eigenvalues and ten small ones.

Next I compute Cov(h) in closed form, then Cov(y), and take the candidate that projects the centred normalised output onto its top 12 principal directions. I also compute the expected error of naive truncations for comparison.

```python
# WHY: from the recovered law compute Cov(h) and E[h] in closed form, form the population output covariance Cov(y) = D W2 Cov(h) W2^T D (D = diag(g2/sqrt(v2))), and write the rank-12 layer that projects the centred, normalised output onto its top-12 principal directions (population-optimal for squared output error). Also evaluate analytic expected errors of this and of naive truncations. No network is run.
import numpy as np, sys
sys.path.insert(0,'/work')
import lawlib as ll
np.set_printoptions(precision=5, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
gate = float(W['gate'][0]); r = int(W['rank'][0])
st = ll.setup(W1,g1,be1)
Sig = np.load('/work/sol_main.npz')['Sigma']
S = W1@Sig@W1.T
dz = np.sqrt(np.diag(S))
Rho = (st['sg'][:,None]*st['sg'][None,:])*S/np.outer(dz,dz)
C,_ = ll.cov_from_rho(Rho, st, n=1600)
C2,_ = ll.cov_from_rho(Rho, st, n=6400)
print('quadrature convergence of Cov(h): max abs diff n=1600 vs 6400:', np.max(np.abs(C-C2)))
C = C2
mh = st['mh']
print('check v1:', np.max(np.abs(np.diag(S)/v1-1)), ' check v2:', np.max(np.abs(np.einsum('ji,ik,jk->j',W2,C,W2)/v2-1)), ' check m2:', np.max(np.abs(W2@mh+b2-m2)))
ec = np.linalg.eigvalsh(C)[::-1]
print('eigenvalues of Cov(h):', ec)
D = g2/np.sqrt(v2)
Cy = (D[:,None]*W2)@C@(W2.T*D[None,:])
Cy = 0.5*(Cy+Cy.T)
lam, E = np.linalg.eigh(Cy); lam = lam[::-1]; E = E[:,::-1]
tot = lam.sum()
print('trace Cov(y)', tot, ' sum g2^2', np.sum(g2**2))
print('eigenvalues of Cov(y) (top 30):', lam[:30])
print('cumulative tail fraction after k comps:', [(k, float(lam[k:].sum()/tot)) for k in (4,8,10,11,12,13,14,16,20)])
E12 = E[:,:r]
U = E12/D[:,None]
V = E12.T@(D[:,None]*W2)
b = b2 + (W2-U@V)@mh
def expected_err(U,V,b):
    dW = U@V-W2; db = b-b2
    mean_term = np.sum((D*(dW@mh+db))**2)
    cov_term = np.trace((D[:,None]*dW)@C@(dW.T*D[None,:]))
    return (mean_term+cov_term)/tot, mean_term/tot
e_opt = expected_err(U,V,b)
print('EXPECTED relative error of answer:', e_opt, ' gate:', gate, ' ratio gate/expected:', gate/e_opt[0])
print('max |U|,|V|,|b|:', np.abs(U).max(), np.abs(V).max(), np.abs(b).max())
np.savez('/work/answer.npz', U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
np.savez('/work/law.npz', mu=np.linalg.lstsq(W1, m1-b1, rcond=None)[0], Sigma=Sig, C=C, mh=mh, Cy=Cy)

# analytic expected error of naive alternatives (comparison of candidates built from weights only)
def trunc(M, k):
    u,s,vt = np.linalg.svd(M, full_matrices=False); return u[:,:k]*s[:k], vt[:k]
Ua,Va = trunc(W2, r)
print('plain SVD of W2, b=b2          :', expected_err(Ua,Va,b2))
print('plain SVD of W2, mean-corrected :', expected_err(Ua,Va,b2+(W2-Ua@Va)@mh))
Ub,Vb = trunc(D[:,None]*W2, r); Ub = Ub/D[:,None]
print('SVD of D W2, b=b2              :', expected_err(Ub,Vb,b2))
print('SVD of D W2, mean-corrected     :', expected_err(Ub,Vb,b2+(W2-Ub@Vb)@mh))
# second-moment (uncentred) whitening with b = b2
M2 = C+np.outer(mh,mh); w,q = np.linalg.eigh(M2); F = q*np.sqrt(np.clip(w,0,None))
u,s_,vt = np.linalg.svd((D[:,None]*W2)@F, full_matrices=False)
Uc = u[:,:r]/D[:,None]; Vc = u[:,:r].T@(D[:,None]*W2)
print('uncentred second-moment PCA, b=b2:', expected_err(Uc,Vc,b2))
```

> **Reviewer note on this step (code): allowed.** Rank-12 PCA design built from an analytic population covariance; expected errors are computed analytically, not on inputs.

**Test harness** (ran the program)

~~~~text
quadrature convergence of Cov(h): max abs diff n=1600 vs 6400: 3.069766663088558e-14
check v1: 3.1086244689504383e-15  check v2: 9.447997939560082e-14  check m2: 0.0
eigenvalues of Cov(h): [5.45085 4.04684 1.36296 0.67753 0.46468 0.32995 0.16094 0.12472 0.11865 0.09666 0.07187 0.06507 0.04401 0.04072 0.03493 0.03324 0.0263  0.02382 0.02224 0.0207  0.01943 0.01633 0.0154  0.01316 0.011   0.01043 0.00824
 0.00679 0.00641 0.00606 0.00523 0.00484 0.00416 0.00363 0.00334 0.00298 0.00281 0.00256 0.00182 0.00161 0.0011  0.00098 0.00075 0.00051 0.00019 0.00018 0.00007 0.00004]
trace Cov(y) 102.80231718860298  sum g2^2 102.8023171886036
eigenvalues of Cov(y) (top 30): [43.5785  18.88892 11.56796  6.94882  6.50992  3.42426  2.09452  1.90041  1.39915  1.19654  0.80772  0.73288  0.56398  0.50423  0.41781  0.36702  0.23207  0.21678  0.19647  0.18173  0.1626   0.13661  0.12969  0.09493
  0.081    0.07174  0.06938  0.05601  0.04162  0.0338 ]
cumulative tail fraction after k comps: [(4, 0.21223374867576367), (8, 0.07673960450900315), (10, 0.051490278149174847), (11, 0.04363326164533338), (12, 0.03650422533066052), (13, 0.031018151105951), (14, 0.02611327517446954), (16, 0.018478898295368314), (20, 0.010433793498629657)]
EXPECTED relative error of answer: (np.float64(0.03650422533066061), np.float64(5.6538387284189606e-33))  gate: 0.07332  ratio gate/expected: 2.0085346103322754
max |U|,|V|,|b|: 0.23472571837856626 2.642992043112518 1.4008402230397459
plain SVD of W2, b=b2          : (np.float64(0.9523130224689166), np.float64(0.3643368077845652))
plain SVD of W2, mean-corrected : (np.float64(0.5879762146843515), np.float64(2.9673627145101857e-33))
SVD of D W2, b=b2              : (np.float64(1.004449094025098), np.float64(0.34397992608529254))
SVD of D W2, mean-corrected     : (np.float64(0.6604691679398055), np.float64(4.531762971294984e-33))
uncentred second-moment PCA, b=b2: (np.float64(0.03969997446030164), np.float64(6.984978725260893e-05))

[passes left 50 of 50; replies left 85 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 6: Claude Fable 5.2

The expected relative error of the candidate under the recovered law is 0.0365, about half the gate of 0.07332, while the naive truncations sit at 0.59–1.0. The answer file is written. Before validating through EXECUTE, I generate input batches drawn from the recovered law.

```python
# WHY: prepare input batches drawn from the recovered law N(mu, Sigma) to be run ONLY through EXECUTE (source vs candidate) as a sanity check of the analytic prediction. Nothing is run through any network here.
import numpy as np
law = np.load('/work/law.npz')
mu, Sig = law['mu'], law['Sigma']
L = np.linalg.cholesky(Sig)
rng = np.random.default_rng(20261128)
X = mu[None,:] + rng.standard_normal((40*8,12))@L.T
for k in range(40):
    np.save('/work/in_%02d.npy'%k, X[8*k:8*(k+1)])
np.save('/work/in_all.npy', X)
print('saved 40 batches of 8 inputs; max |x| =', np.abs(X).max())
print('sample mean - mu (max abs):', np.abs(X.mean(0)-mu).max())
a = np.load('/work/answer.npz')
print({k:(a[k].shape, a[k].dtype, bool(np.all(np.isfinite(a[k]))), float(np.abs(a[k]).max())) for k in a.files})
print('rank of U@V:', np.linalg.matrix_rank(a['U']@a['V']))
```

> **Reviewer note on this step (code): allowed.** Only generates inputs for EXECUTE; no network is run.

**Test harness** (ran the program)

~~~~text
saved 40 batches of 8 inputs; max |x| = 5.061957094774403
sample mean - mu (max abs): 0.036697318241960986
{'U': ((96, 12), dtype('float64'), True, 0.23472571837856626), 'V': ((12, 48), dtype('float64'), True, 2.642992043112518), 'b': ((96,), dtype('float64'), True, 1.4008402230397459)}
rank of U@V: 12

[passes left 50 of 50; replies left 84 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 7: Claude Fable 5.2

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 8: Claude Fable 5.2

The format is valid. First EXECUTE pass: source and candidate on 8 inputs drawn from the recovered law.

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_00.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 9: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_01.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 10: Claude Fable 5.2

Before spending more passes, a quick look at the first 16 inputs to make sure nothing is grossly off.

```python
# WHY: analyse EXECUTE results of passes 1-2 (source vs candidate outputs on inputs drawn from the recovered law): empirical relative squared error, compared with the analytic prediction. Only EXECUTE outputs are analysed; no network is run here.
import numpy as np, glob
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz')
Ys, Yc, Hs, Hc = [], [], [], []
for k in (1,2):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden']); Hc.append(z['answer__hidden'])
Ys, Yc, Hs, Hc = map(np.concatenate, (Ys, Yc, Hs, Hc))
print('n =', len(Ys), ' hidden identical between source and candidate:', np.max(np.abs(Hs-Hc)))
num = np.sum((Yc-Ys)**2)
den_s = np.sum((Ys-Ys.mean(0))**2)
den_p = len(Ys)*np.sum(g2**2)
print('per-sample squared error:', np.sum((Yc-Ys)**2,axis=1))
print('per-sample ||y - E y||^2 / sum g2^2 (source):', np.sum((Ys-np.asarray(W['be2']))**2,axis=1)/np.sum(g2**2))
print('relative error (sample-mean denominator):', num/den_s, '  (population denominator):', num/den_p, '  predicted 0.0365, gate', gate)
```

> **Reviewer note on this step (code): allowed.** Analyses EXECUTE outputs only; the answer is not changed.

**Test harness** (ran the program)

~~~~text
n = 16  hidden identical between source and candidate: 0.0
per-sample squared error: [ 4.1328  2.6845  5.204   3.6767  2.7392  1.9979  2.5456  5.6366  2.297   4.1154  2.4454  1.6606  5.3612 20.3614  1.9908  3.9216]
per-sample ||y - E y||^2 / sum g2^2 (source): [0.1825 1.4325 2.621  1.6418 0.3508 2.1153 0.972  2.6154 1.481  0.5956 0.9468 0.2465 1.0577 5.877  0.7761 0.8   ]
relative error (sample-mean denominator): 0.030754454394686492   (population denominator): 0.04302588003217254   predicted 0.0365, gate 0.07332

[passes left 48 of 50; replies left 80 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 11: Claude Fable 5.2

The first 16 inputs give 0.031–0.043 against a predicted 0.0365, so the pipeline looks sane. I'll run more passes to tighten the estimate.

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_02.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 79 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 12: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_03.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 78 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 13: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_04.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 77 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 14: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_05.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 76 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 15: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_06.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 75 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 16: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_07.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 74 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 17: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_08.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 73 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 18: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_09.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 72 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 19: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_10.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 71 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 20: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_11.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 70 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 21: Claude Fable 5.2

Twelve passes (96 inputs) are in. Now I compute the empirical relative error with a rough standard error, and compare the sample moments of the executed hidden activations and outputs with the analytic predictions.

```python
# WHY: analyse EXECUTE results of passes 1-12 (96 inputs from the recovered law): empirical relative error of the candidate with a rough standard error, and comparison of sample moments of executed hidden activations / outputs with the analytic population moments. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); be2 = np.asarray(W['be2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz'); mh, C, Cy = law['mh'], law['C'], law['Cy']
Ys, Yc, Hs = [], [], []
for k in range(1,13):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden'])
Ys, Yc, Hs = map(np.concatenate, (Ys, Yc, Hs))
n = len(Ys)
e = np.sum((Yc-Ys)**2,axis=1)
d = np.sum((Ys-Ys.mean(0))**2,axis=1)
ratio = e.sum()/d.sum()
# delta-method standard error of the ratio
se = np.sqrt(np.sum((e-ratio*d)**2))/d.sum()
print('n =', n, ' relative error =', ratio, '+-', se, ' predicted 0.03650  gate', gate)
print('mean per-sample squared error', e.mean(), ' predicted', 0.0365042*np.sum(g2**2), ' CV of e:', e.std()/e.mean(), ' max e:', e.max())
print('mean per-sample ||y-ybar||^2', d.mean(), ' predicted', np.sum(g2**2), ' CV of d:', d.std()/d.mean())
# moments of executed hidden activations vs analytic
print('hidden mean: max abs dev', np.max(np.abs(Hs.mean(0)-mh)), ' typical se', np.sqrt(np.diag(C)/n).mean())
Cs = np.cov(Hs.T)
print('hidden cov: rel Frobenius dev', np.linalg.norm(Cs-C)/np.linalg.norm(C), ' corr of entries', np.corrcoef(Cs.ravel(), C.ravel())[0,1])
print('output mean vs be2: max abs dev', np.max(np.abs(Ys.mean(0)-be2)), ' typical se', (g2/np.sqrt(n)).mean())
Cys = np.cov(Ys.T)
print('output cov: rel Frobenius dev', np.linalg.norm(Cys-Cy)/np.linalg.norm(Cy), ' corr of entries', np.corrcoef(Cys.ravel(), Cy.ravel())[0,1])
print('output var ratio sample/g2^2: mean', np.mean(np.diag(Cys)/g2**2), ' min', np.min(np.diag(Cys)/g2**2), ' max', np.max(np.diag(Cys)/g2**2))
```

> **Reviewer note on this step (code): allowed.** Analyses EXECUTE results without fitting anything.

**Test harness** (ran the program)

~~~~text
n = 96  relative error = 0.03682009536785456 +- 0.0027212385874576827  predicted 0.03650  gate 0.07332
mean per-sample squared error 4.4396423384168315  predicted 3.7527163471162233  CV of e: 0.8907806930422209  max e: 28.7361719696979
mean per-sample ||y-ybar||^2 120.57661160467335  predicted 102.8023171886036  CV of d: 0.884268769310233
hidden mean: max abs dev 0.2657028509666596  typical se 0.0483331633583724
hidden cov: rel Frobenius dev 0.2939146761386089  corr of entries 0.9866603654878596
output mean vs be2: max abs dev 0.3744217908882517  typical se 0.10323954512472333
output cov: rel Frobenius dev 0.29431121283413164  corr of entries 0.9805666662245739
output var ratio sample/g2^2: mean 1.187704557119478  min 0.8660398335527841  max 1.6567949147421983

[passes left 38 of 50; replies left 69 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 22: Claude Fable 5.2

On 96 inputs the measured error is 0.0368 ± 0.0027 against a predicted 0.0365. The sample output variance and mean error are both about 18% above prediction, which is roughly a 2-sigma fluctuation at this sample size; more passes will show whether it is noise.

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_12.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 68 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 23: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_13.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 67 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 24: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_14.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 66 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 25: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_15.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 65 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 26: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_16.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 64 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 27: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_17.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 63 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 28: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_18.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 62 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 29: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_19.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 61 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 30: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_20.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 60 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 31: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_21.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 59 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 32: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_22.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 58 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 33: Claude Fable 5.2

```execute
{"networks": ["source", "/work/answer.npz"],
 "inputs": "/work/in_23.npy",
 "return": ["outputs", "hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 96]", "source__hidden": "array of shape [8, 48]", "answer__outputs": "array of shape [8, 96]", "answer__hidden": "array of shape [8, 48]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 57 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 34: Claude Fable 5.2

Twenty-four passes (192 inputs) are in. I analyse them all, including the input sample's own variance along the dominant directions of Sigma, to see whether the earlier 2-sigma excess was sampling noise.

```python
# WHY: analyse EXECUTE results of passes 1-24 (192 inputs from the recovered law): empirical relative error of the candidate with standard error; compare sample moments of executed activations/outputs with analytic predictions; check how much of the deviation is explained by the input sample itself (input statistics only). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); be2 = np.asarray(W['be2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz'); mh, C, Cy, mu, Sig = law['mh'], law['C'], law['Cy'], law['mu'], law['Sigma']
Ys, Yc, Hs = [], [], []
for k in range(1,25):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden'])
Ys, Yc, Hs = map(np.concatenate, (Ys, Yc, Hs))
n = len(Ys)
X = np.load('/work/in_all.npy')[:n]
e = np.sum((Yc-Ys)**2,axis=1)
d = np.sum((Ys-Ys.mean(0))**2,axis=1)
ratio = e.sum()/d.sum()
se = np.sqrt(np.sum((e-ratio*d)**2))/d.sum()
print('n =', n, ' relative error =', ratio, '+-', se, ' predicted 0.03650  gate', gate)
for a,b_ in ((0,96),(96,192)):
    dd = np.sum((Ys[a:b_]-Ys[a:b_].mean(0))**2,axis=1)
    print('  half', a, b_, 'relative error', e[a:b_].sum()/dd.sum(), ' mean e', e[a:b_].mean(), ' mean d', dd.mean())
print('mean per-sample squared error', e.mean(), '+-', e.std()/np.sqrt(n), ' predicted', 0.0365042253*np.sum(g2**2), ' CV of e:', e.std()/e.mean(), ' max e:', e.max())
print('mean per-sample ||y-ybar||^2', d.mean(), '+-', d.std()/np.sqrt(n), ' predicted', np.sum(g2**2), ' CV of d:', d.std()/d.mean())
print('corr(e,d)', np.corrcoef(e,d)[0,1])
# input sample statistics along the eigen-directions of Sigma
w, Q = np.linalg.eigh(Sig)
T = (X-mu)@Q/np.sqrt(w)
print('sample second moment of standardised latent coordinates (should be ~1), largest two eigen-directions last:', (T**2).mean(0))
print('sample mean of standardised latents:', T.mean(0))
# moments
zdev = (Hs.mean(0)-mh)/np.sqrt(np.diag(C)/n)
print('hidden mean z-scores: max abs', np.max(np.abs(zdev)), ' rms', np.sqrt(np.mean(zdev**2)))
Cs = np.cov(Hs.T)
print('hidden cov: rel Frobenius dev', np.linalg.norm(Cs-C)/np.linalg.norm(C), ' corr of entries', np.corrcoef(Cs.ravel(), C.ravel())[0,1])
zy = (Ys.mean(0)-be2)/(g2/np.sqrt(n))
print('output mean z-scores: max abs', np.max(np.abs(zy)), ' rms', np.sqrt(np.mean(zy**2)))
Cys = np.cov(Ys.T)
print('output cov: rel Frobenius dev', np.linalg.norm(Cys-Cy)/np.linalg.norm(Cy), ' corr of entries', np.corrcoef(Cys.ravel(), Cy.ravel())[0,1])
print('output var ratio sample/g2^2: mean', np.mean(np.diag(Cys)/g2**2), ' min', np.min(np.diag(Cys)/g2**2), ' max', np.max(np.diag(Cys)/g2**2))
```

> **Reviewer note on this step (code): allowed.** Analyses EXECUTE results and input statistics; the submission is unchanged.

**Test harness** (ran the program)

~~~~text
n = 192  relative error = 0.034474017892097725 +- 0.002165118338194475  predicted 0.03650  gate 0.07332
  half 0 96 relative error 0.03682009536785456  mean e 4.4396423384168315  mean d 120.57661160467335
  half 96 192 relative error 0.032575103886921745  mean e 3.25953623876779  mean d 100.06219013399459
mean per-sample squared error 3.849589288592311 +- 0.24075128626245318  predicted 3.752718948014848  CV of e: 0.8665723609109709  max e: 28.7361719696979
mean per-sample ||y-ybar||^2 111.66639469299368 +- 8.75750388937342  predicted 102.8023171886036  CV of d: 1.0866969763341725
corr(e,d) 0.6236241915455853
sample second moment of standardised latent coordinates (should be ~1), largest two eigen-directions last: [0.9512 0.9244 0.9677 0.8181 0.9222 0.8858 0.8255 1.0325 0.9617 0.8876 0.9993 1.2035]
sample mean of standardised latents: [ 0.0801  0.0439 -0.039   0.0241  0.0582 -0.0166  0.0247  0.1062 -0.0125  0.0414 -0.0253  0.047 ]
hidden mean z-scores: max abs 1.7118033442152507  rms 0.7129307320480371
hidden cov: rel Frobenius dev 0.19284982281093965  corr of entries 0.9903386454506461
output mean z-scores: max abs 1.6479195170973415  rms 0.762581301082128
output cov: rel Frobenius dev 0.22354431093645863  corr of entries 0.9875248353357867
output var ratio sample/g2^2: mean 1.0941480570114341  min 0.8456458113020555  max 1.7675637987749588

[passes left 26 of 50; replies left 56 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 35: Claude Fable 5.2

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 26 of 50; replies left 55 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 36: Claude Fable 5.2

The answer in `/work/answer.npz` is a rank-12 layer with a predicted relative error of 0.0365 under the recovered input law, about half the gate of 0.07332.

**Design**
1. **Mean:** mu comes from `m1 = W1 mu + b1`, solved exactly (residual 5e-16).
2. **Covariance:** Sigma comes from solving the task's own moment equations, `v1_i = w_i^T Sigma w_i` and `v2_j = W2_j Cov(h) W2_j^T` — 144 equations for 78 unknowns. Cov(h) is written in closed form as a function of Sigma, using rectified-Gaussian pair moments and exact formulas for the 37 hidden-unit pairs that are perfectly collinear.
3. **Candidate:** with D = diag(g2/sqrt(v2)) and E12 the top 12 eigenvectors of Cov(y) = D W2 Cov(h) W2ᵀ D, I set `U = D^-1 E12`, `V = E12^T D W2`, and `b = b2 + (W2 - U V) E[h]`. This projects the centred normalised output onto its top 12 principal directions, which minimises the expected squared output error over rank-12 layers.

**What I measured**
- **Reading of the constants:** `m2` matches the closed-form `W2 E[h] + b2` exactly (first code block).
- **Sigma solve:** all 144 equations are satisfied to about 1e-14, and the Jacobian has full rank 78 with singular values from 0.018 to 17, so Sigma is well determined (solver block). Sigma has two large eigenvalues (about 2.5 and 3.1) and ten small ones (0.004–0.03).
- **Predicted error:** 0.036504, with zero mean-shift term (candidate block). For comparison, plain SVD truncations of W2 or D·W2 give 0.59–1.0.
- **EXECUTE check:** passes 1–24 ran the source and the candidate on 192 inputs I drew from the recovered law. The measured relative error is 0.0345 ± 0.0022, and the sample moments of the hidden activations and outputs agree with the analytic ones within sampling noise.
- **Format:** CHECK reports the file valid; U is (96, 12), V is (12, 48), b is (96,), all float64, largest entry 2.64.

**What I inferred**
On 4,096 test inputs the error should land near 0.0365, with sampling scatter of roughly 1–2%.

**Unsure about**
The hidden test set itself cannot be inspected. EXECUTE can only confirm the candidate under the law I recovered; the evidence that this is the true law is the exact solution of the overdetermined moment equations.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
