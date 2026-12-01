# Conversation of GLM 5.3: Shrink a layer using its stored statistics: 48 units, each reads few inputs, case 05

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../../README.md) |
| Model | GLM 5.3 (`glm-5.3`), reasoning effort high |
| Connection | DeepInfra's OpenAI-compatible service; high is its highest setting |
| Hidden test | **Failed** |
| Counts as | **failure** (the answer did not pass the hidden test) |
| Replies | 12 |
| Test runs used | 0 of 50 |
| Model time | 32.3 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: GLM 5.3

I'll start by locating and loading the provided weight arrays.

```python
# WHY: locate and load the read-only weight arrays, save them to /work/loaded.npz for later blocks, and print shapes/stats.
import numpy as np, os
print('files in /work:', os.listdir('/work'))
arrs = {}
Wd = None
try:
    Wd = W
except NameError:
    Wd = None
if Wd is not None:
    try:
        for k in list(Wd.keys()):
            arrs[str(k)] = np.asarray(Wd[k], dtype=np.float64)
    except Exception as e:
        print('dict-style failed:', e)
        try:
            for k in ["W1","b1","m1","v1","g1","be1","W2","b2","m2","v2","g2","be2","rank","gate"]:
                arrs[k] = np.asarray(getattr(Wd, k), dtype=np.float64)
        except Exception as e2:
            print('attr-style failed:', e2)
if not arrs:
    for f in sorted(os.listdir('/work')):
        p = os.path.join('/work', f)
        try:
            if f.endswith('.npz'):
                z = np.load(p)
                for k in z.files:
                    arrs[k] = np.asarray(z[k], dtype=np.float64)
            elif f.endswith('.npy'):
                arrs[f[:-4]] = np.asarray(np.load(p), dtype=np.float64)
        except Exception as e:
            print('load fail', f, e)
print('loaded keys:', sorted(arrs.keys()))
for k in sorted(arrs):
    a = arrs[k]
    print(k, a.shape, 'finite=', bool(np.isfinite(a).all()), 'absmax=%.6g' % float(np.abs(a).max()))
np.savez('/work/loaded.npz', **arrs)
```

**Test harness** (ran the program)

~~~~text
files in /work: ['_public.npz', '_block.py']
loaded keys: ['W1', 'W2', 'b1', 'b2', 'be1', 'be2', 'g1', 'g2', 'gate', 'm1', 'm2', 'rank', 'v1', 'v2']
W1 (48, 12) finite= True absmax=2.42257
W2 (96, 48) finite= True absmax=1.05236
b1 (48,) finite= True absmax=2.49842
b2 (96,) finite= True absmax=1.28282
be1 (48,) finite= True absmax=1.8548
be2 (96,) finite= True absmax=1.56473
g1 (48,) finite= True absmax=1.39552
g2 (96,) finite= True absmax=1.39075
gate (1,) finite= True absmax=0.07332
m1 (48,) finite= True absmax=4.85527
m2 (96,) finite= True absmax=2.15333
rank (1,) finite= True absmax=12
v1 (48,) finite= True absmax=8.16445
v2 (96,) finite= True absmax=2.12091

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: GLM 5.3

The weights are loaded. Now I'll analyze the structure. Key insight: `y = g2*(z2-m2)/sqrt(v2)+be2`, so the error metric weights output `j` by `g2[j]^2/v2[j]`. Also `m1 = W1 mu + b1` may reveal `mu`, and the marginal law of each `z1[i]` is known (mean `m1[i]`, var `v1[i]`), which gives closed-form marginal moments of `h`. Let me test consistency with `m2`, `v2`.

```python
# WHY: Analytic analysis from weights only. (1) recover mu from m1=W1 mu+b1; (2) closed-form marginal
# moments of h_i = relu(g1_i*(z1_i-m1_i)/sqrt(v1_i)+be1_i) since z1_i~N(m1_i,v1_i) marginally;
# (3) compare E[h] implied by m2 = W2 E[h]+b2 and test whether v2 matches the independence hypothesis.
import numpy as np
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']

# (1) mu
res = np.linalg.lstsq(W1, m1-b1, rcond=None)
mu = res[0]
print('mu =', np.round(mu,6))
print('||W1 mu + b1 - m1|| =', np.linalg.norm(W1@mu+b1-m1))
print('rank W1 =', np.linalg.matrix_rank(W1), 'svals', np.round(np.linalg.svd(W1,compute_uv=False),6))

# (2) marginal moments of h
from math import erf, pi
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s = np.abs(a); c = be1.copy()
z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z) + s*phi(z)
Eh2 = (c*c + s*s)*Phi(z) + c*s*phi(z)
Varh = Eh2 - Eh**2
print('E[h] (marginal closed form):', np.round(Eh,6))

# (3) E[h] from m2
res2 = np.linalg.lstsq(W2, m2-b2, rcond=None)
Eh2fit = res2[0]
print('E[h] from m2 lstsq   :', np.round(Eh2fit,6))
print('max abs diff:', np.abs(Eh-Eh2fit).max(), ' rel:', np.abs(Eh-Eh2fit).max()/np.abs(Eh).max())
print('residual ||W2 Eh + b2 - m2||:', np.linalg.norm(W2@Eh+b2-m2))

# (4) independence hypothesis test: v2_j = sum_i W2[j,i]^2 Var(h_i)?
pred = (W2**2) @ Varh
print('v2  pred(indep) maxrelerr:', np.abs(pred-v2).max()/np.abs(v2).min())
print('v2[:6]', np.round(v2[:6],8)); print('pred[:6]', np.round(pred[:6],8))
np.savez('/work/stats.npz', mu=mu, Eh=Eh, Varh=Varh, Eh2=Eh2)
```

**Test harness** (ran the program)

~~~~text
mu = [ 0.002984  1.33567  -0.302977 -0.763815 -0.377856 -0.876365 -1.535209
  0.91506  -0.597636  0.023244  0.847081  1.54764 ]
||W1 mu + b1 - m1|| = 3.937282731575387e-15
rank W1 = 12 svals [3.440109 3.280935 2.379526 2.345946 2.285291 2.280876 2.131043 2.054434
 1.728255 1.243181 1.114221 0.289318]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 38, in <module>
    Eh = c*Phi(z) + s*phi(z)
           ^^^^^^
  File "/work/_block.py", line 34, in <lambda>
    Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
                           ^^^^^^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

[exit code 1]
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: GLM 5.3

mu is recovered exactly. Fixing the erf issue.

```python
# WHY: same analysis, using scipy.special.erf for vectorized computation.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
mu = np.linalg.solve(W1, m1-b1)
print('mu =', np.round(mu,6))
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s = np.abs(a); c = be1.copy()
z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z) + s*phi(z)
Eh2 = (c*c + s*s)*Phi(z) + c*s*phi(z)
Varh = Eh2 - Eh**2
print('E[h] closed-form :', np.round(Eh,6))
Eh2fit = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('E[h] from m2 lstsq:', np.round(Eh2fit,6))
print('max abs diff:', np.abs(Eh-Eh2fit).max(), 'rel to max|Eh|:', np.abs(Eh-Eh2fit).max()/np.abs(Eh).max())
print('residual ||W2 Eh + b2 - m2||:', np.linalg.norm(W2@Eh+b2-m2))
pred = (W2**2) @ Varh
print('v2  pred(indep) maxrelerr:', np.abs(pred-v2).max()/np.abs(v2).min())
print('v2[:6] ', np.round(v2[:6],8)); print('pred[:6]', np.round(pred[:6],8))
np.savez('/work/stats.npz', mu=mu, Eh=Eh, Varh=Varh, Eh2=Eh2)
```

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 23, in <module>
    mu = np.linalg.solve(W1, m1-b1)
         ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/linalg/_linalg.py", line 449, in solve
    _assert_stacked_square(a)
  File "/usr/local/lib/python3.12/site-packages/numpy/linalg/_linalg.py", line 258, in _assert_stacked_square
    raise LinAlgError('Last 2 dimensions of the array must be square')
numpy.linalg.LinAlgError: Last 2 dimensions of the array must be square

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: GLM 5.3

Shape fix (W1 is 48×12, so use lstsq).

```python
# WHY: same analysis with lstsq for the non-square W1.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
print('mu =', np.round(mu,6))
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s = np.abs(a); c = be1.copy()
z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z) + s*phi(z)
Eh2 = (c*c + s*s)*Phi(z) + c*s*phi(z)
Varh = Eh2 - Eh**2
print('E[h] closed-form :', np.round(Eh,6))
Eh2fit = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('E[h] from m2 lstsq:', np.round(Eh2fit,6))
print('max abs diff:', np.abs(Eh-Eh2fit).max(), 'rel to max|Eh|:', np.abs(Eh-Eh2fit).max()/np.abs(Eh).max())
print('residual ||W2 Eh + b2 - m2||:', np.linalg.norm(W2@Eh+b2-m2))
pred = (W2**2) @ Varh
print('v2  pred(indep) maxrelerr:', np.abs(pred-v2).max()/np.abs(v2).min())
print('v2[:6] ', np.round(v2[:6],8)); print('pred[:6]', np.round(pred[:6],8))
np.savez('/work/stats.npz', mu=mu, Eh=Eh, Varh=Varh, Eh2=Eh2)
```

**Test harness** (ran the program)

~~~~text
mu = [ 0.002984  1.33567  -0.302977 -0.763815 -0.377856 -0.876365 -1.535209
  0.91506  -0.597636  0.023244  0.847081  1.54764 ]
E[h] closed-form : [2.36757000e-01 1.63095000e-01 8.95803000e-01 5.56585000e-01
 1.90404400e+00 5.80800000e-01 1.29526000e-01 1.88290000e-02
 3.16211000e-01 3.37800000e-03 6.91965000e-01 6.11465000e-01
 2.05525800e+00 2.71596900e+00 1.42315000e-01 5.00747100e+00
 1.85258400e+00 5.45540000e-01 1.27364000e+00 3.94427300e+00
 1.02372200e+00 6.47446000e-01 7.03142000e-01 5.60326000e-01
 2.17770000e-01 6.91732000e-01 2.90319700e+00 3.93532000e-01
 6.64606916e+02 3.40580000e-01 8.78360000e-01 1.10654700e+00
 2.51720000e-02 8.41696000e-01 8.05944000e-01 1.02771900e+00
 3.59923000e-01 5.69164000e-01 7.09283000e-01 1.87227000e-01
 6.31596000e-01 7.28778000e-01 8.37171000e-01 1.45921200e+00
 4.42369200e+00 1.85577700e+00 5.14636000e-01 7.82070100e+00]
E[h] from m2 lstsq: [0.222062 0.204983 0.079803 0.077472 0.09585  0.091282 0.291712 0.244056
 0.03879  0.038972 0.917461 0.078218 0.350587 0.625505 0.026214 0.106349
 1.045779 0.447604 0.231317 0.236443 0.492581 0.116871 0.242482 0.399198
 0.082589 0.107365 0.027685 0.157668 0.412915 0.127591 0.119803 0.597589
 0.065415 0.053308 0.158206 0.312471 0.13277  0.500211 0.62631  0.248195
 0.703193 0.193567 0.462222 0.86002  0.903795 0.447796 0.603536 0.751128]
max abs diff: 664.194001175599 rel to max|Eh|: 0.9993787084457988
residual ||W2 Eh + b2 - m2||: 883.4479514736164
v2  pred(indep) maxrelerr: 64456521.936161995
v2[:6]  [0.60463147 0.18605067 0.08604986 0.04193373 0.29457619 1.14120055]
pred[:6] [2.07059155e+01 7.35368790e-01 3.30053569e+00 3.35543611e+04
 4.85114875e+04 1.36462489e+05]

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: GLM 5.3

One unit (index 28) gives an anomalous closed-form E[h] = 664, and the m2-based check fails. Let me inspect that unit's parameters and the lstsq residual.

```python
# WHY: inspect unit 28 parameters and check consistency of both E[h] estimates against m2 = W2 E[h] + b2.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
i = 28
print('g1[28]=%r v1[28]=%r be1[28]=%r m1[28]=%r b1[28]=%r' % (g1[i],v1[i],be1[i],m1[i],b1[i]))
print('W1 row28:', np.round(W1[i],6))
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2))); phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s=np.abs(a); c=be1.copy(); z=c/s
Eh = c*Phi(z)+s*phi(z)
print('s[28]=%.6g z[28]=%.6g'%(s[i],z[i]))
Ehf = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('residual with lstsq Eh:', np.linalg.norm(W2@Ehf+b2-m2))
print('rank W2 =', np.linalg.matrix_rank(W2), 'shape', W2.shape)
print('svals W2:', np.round(np.linalg.svd(W2,compute_uv=False),6))
print('Eh closed vs lstsq diff (excl 28):', np.abs(Eh-Ehf).max())
print('Eh[28]=%.6g Ehf[28]=%.6g'%(Eh[28],Ehf[28]))
print('v1 sorted (smallest 8):', np.round(np.sort(v1)[:8],10))
print('s sorted (largest 8):', np.round(np.sort(s)[-8:],6))
print('be1[28] vs others:', np.round(np.sort(be1)[-8:],6))
```

**Test harness** (ran the program)

~~~~text
g1[28]=np.float64(0.7196069890077331) v1[28]=np.float64(1.866498294832929e-07) be1[28]=np.float64(0.2240574136701062) m1[28]=np.float64(-1.509296406028475) b1[28]=np.float64(-1.509298224043805)
W1 row28: [0.000609 0.       0.       0.       0.       0.       0.       0.
 0.       0.       0.       0.      ]
s[28]=1665.64 z[28]=0.000134517
residual with lstsq Eh: 7.620080856874717e-15
rank W2 = 48 shape (96, 48)
svals W2: [2.518373 2.37559  2.341007 2.254828 2.172373 2.080227 2.051167 2.010451
 1.913222 1.861302 1.835397 1.824429 1.706183 1.686117 1.654503 1.624057
 1.569106 1.527634 1.5129   1.493307 1.402841 1.358879 1.310937 1.274929
 1.24044  1.225185 1.158287 1.130789 1.077192 1.046557 1.032429 0.976244
 0.943039 0.917393 0.902501 0.873737 0.825646 0.793588 0.749777 0.741341
 0.731279 0.680153 0.65536  0.618617 0.558833 0.529392 0.492303 0.444573]
Eh closed vs lstsq diff (excl 28): 664.194001175599
Eh[28]=664.607 Ehf[28]=0.412915
v1 sorted (smallest 8): [1.86600000e-07 2.99418410e-03 7.29598200e-03 8.49897000e-03
 8.66198800e-03 1.48447751e-02 2.13999243e-02 2.52639552e-02]
s sorted (largest 8): [   6.201927    6.512632    8.640798   10.2238     10.294581   13.942547
   18.894153 1665.641657]
be1[28] vs others: [0.30215  0.441635 0.55944  0.580013 0.598986 0.63228  0.672339 0.814217]

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: GLM 5.3

The E[h] closed form had a bug (I used |g1|/√v1 instead of |g1| since t is already standardized). Let me fix and validate against the exactly-determined E[h] from m2, then test simple structures for Sigma.

```python
# WHY: (1) fix the marginal-moment formula for h_i=relu(s_i t_i + c_i) with t_i~N(0,1) standardized,
# and validate against E[h] uniquely determined by m2 = W2 E[h]+b2 (W2 has rank 48);
# (2) test whether Sigma could be isotropic or diagonal using v1_i = w_i^T Sigma w_i;
# (3) compute the singular spectra relevant to rank-12 truncation under two covariance assumptions.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2))); phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
s = np.abs(g1); c = be1.copy(); z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z)+s*phi(z); Eh2 = (c*c+s*s)*Phi(z)+c*s*phi(z); Varh = Eh2-Eh**2
Ehf = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('||W2 Eh+b2-m2|| =', np.linalg.norm(W2@Eh+b2-m2))
print('max|Eh-Ehf| =', np.abs(Eh-Ehf).max(), ' max Varh=%.4g'%Varh.max())
print('Eh[:8] closed:', np.round(Eh[:8],6)); print('Ehf[:8] lstsq:', np.round(Ehf[:8],6))
print('Varh[:8]:', np.round(Varh[:8],6))
# denominator scale
print('sum g2^2 =', float((g2**2).sum()), ' sum g2^2/v2 =', float((g2**2/v2).sum()))
# (2) Sigma structure tests
nw2 = (W1**2).sum(axis=1)
r = v1/nw2
print('v1/||w||^2: mean=%.5g std=%.5g min=%.5g max=%.5g'%(r.mean(),r.std(),r.min(),r.max()))
A = (W1**2)  # v1_i = sum_k A[i,k] d_k
dlsq = np.linalg.lstsq(A, v1, rcond=None)[0]
res = A@dlsq - v1
print('diagonal Sigma lstsq: d=',np.round(dlsq,5),' resid rel=',np.abs(res).max()/v1.mean())
print('rank of A(48x12):',np.linalg.matrix_rank(A))
# (3) spectra for rank-12 truncation
Dw = g2**2/v2
K1 = np.diag(np.sqrt(Dw)) @ W2                      # right weighting = identity
K2 = np.diag(np.sqrt(Dw)) @ W2 @ np.diag(np.sqrt(Varh))
den = float((g2**2).sum())
for nm,K in [('Sigma_h=I',K1),('Sigma_h=diag(Varh)',K2)]:
    sv = np.linalg.svd(K,compute_uv=False)
    err = float((sv[12:]**2).sum())/den
    print('%s: best-rank-12 rel err = %.5f ; sv[:14]=%s'%(nm,err,np.round(sv[:14],3)))
print('gate =', d['gate'])
np.savez('/work/stats2.npz', Eh=Eh, Varh=Varh, Ehf=Ehf, Dw=Dw, den=den)
```

**Test harness** (ran the program)

~~~~text
||W2 Eh+b2-m2|| = 9.83366373777765e-16
max|Eh-Ehf| = 2.3037127760972e-15  max Varh=1.108
Eh[:8] closed: [0.222062 0.204983 0.079803 0.077472 0.09585  0.091282 0.291712 0.244056]
Ehf[:8] lstsq: [0.222062 0.204983 0.079803 0.077472 0.09585  0.091282 0.291712 0.244056]
Varh[:8]: [0.253772 0.150445 0.071888 0.076862 0.094694 0.064849 0.329466 0.24047 ]
sum g2^2 = 102.8023171886036  sum g2^2/v2 = 888.5082856254115
v1/||w||^2: mean=0.51461 std=0.38835 min=0.017531 max=1.3566
diagonal Sigma lstsq: d= [ 0.50281  0.20016  0.94974  0.37083  0.93781  1.07477  0.12803  0.18402
  0.17735 -0.03647  0.23218  1.77426]  resid rel= 1.125740274917804
rank of A(48x12): 12
Sigma_h=I: best-rank-12 rel err = 2.21141 ; sv[:14]=[7.322 6.784 6.424 6.182 6.011 5.742 5.383 5.059 4.883 4.539 4.405 4.248
 4.143 3.931]
Sigma_h=diag(Varh): best-rank-12 rel err = 0.42498 ; sv[:14]=[4.087 3.763 3.475 3.034 2.997 2.689 2.635 2.426 2.296 2.193 2.084 2.049
 1.975 1.849]
gate = [0.07332]

[passes left 50 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: GLM 5.3

The E[h] closed form matches m2 to 1e-15, so marginals of h are exactly known. Now I need Cov(h), which requires the input covariance Sigma (unknown, 78 params). Key insight: I can recover Sigma by fitting the 48 linear constraints (v1) plus 96 nonlinear constraints (v2 = w'_j Cov(h) w'_j), using closed-form bivariate-relu covariances. First, validate the pairwise formula machinery.

```python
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
```

**Test harness** (ran the program)

~~~~text
--- pairwise cross-check (closed form vs GH) ---
a=(+0.251,-0.264) c=(+0.320,+0.052) rho=+0.595  closed=0.0246229354 gh=nan diff=nan
a=(+0.723,+2.608) c=(+0.474,-0.352) rho=+0.827  closed=1.1107009963 gh=nan diff=nan
a=(-1.247,+0.083) c=(-1.163,-0.109) rho=+0.436  closed=0.0000324761 gh=nan diff=nan
a=(-1.465,-1.089) c=(-0.158,+0.206) rho=-0.147  closed=0.2182803557 gh=nan diff=nan
a=(-0.257,+2.733) c=(-0.333,+0.176) rho=+0.219  closed=0.0072401650 gh=nan diff=nan
a=(+0.188,-1.487) c=(-0.461,-0.229) rho=+0.286  closed=0.0000461022 gh=nan diff=nan
a=(-2.019,-0.418) c=(-0.080,+0.270) rho=+0.048  closed=0.2720884837 gh=nan diff=nan
a=(+0.711,-1.308) c=(-0.065,+0.392) rho=-0.270  closed=0.2640474167 gh=nan diff=nan
max diff: 0.0
--- marginals ---
Eh_marg vs known Eh max diff: 664.194001175599

[stderr]
/usr/local/lib/python3.12/site-packages/numpy/polynomial/hermite.py:1704: RuntimeWarning: divide by zero encountered in divide
  w = 1 / (fm * fm)
/usr/local/lib/python3.12/site-packages/numpy/polynomial/hermite.py:1704: RuntimeWarning: overflow encountered in divide
  w = 1 / (fm * fm)
/usr/local/lib/python3.12/site-packages/numpy/polynomial/hermite.py:1707: RuntimeWarning: overflow encountered in add
  w = (w + w[::-1]) / 2
/usr/local/lib/python3.12/site-packages/numpy/polynomial/hermite.py:1711: RuntimeWarning: invalid value encountered in multiply
  w *= np.sqrt(np.pi) / w.sum()

[passes left 50 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: GLM 5.3

Two bugs to fix: the relu scale is `g1` itself (not `g1/√v1`), and `hermgauss(400)` overflows — I'll use `scipy.special.roots_hermite`.

```python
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
```

**Test harness** (ran the program)

~~~~text
--- cross-check closed vs GH ---
a=(+0.251,-0.264) c=(+0.320,+0.052) rho=+0.595 closed=0.0246229354 gh=0.0246391382 diff=1.62e-05
a=(+0.723,+2.608) c=(+0.474,-0.352) rho=+0.827 closed=1.1107009963 gh=1.1106754118 diff=2.56e-05
a=(-1.247,+0.083) c=(-1.163,-0.109) rho=+0.436 closed=0.0000324761 gh=0.0000327646 diff=2.88e-07
a=(-1.465,-1.089) c=(-0.158,+0.206) rho=-0.147 closed=0.2182803557 gh=0.2178685951 diff=4.12e-04
a=(-0.257,+2.733) c=(-0.333,+0.176) rho=+0.219 closed=0.0072401650 gh=0.0072808003 diff=4.06e-05
a=(+0.188,-1.487) c=(-0.461,-0.229) rho=+0.286 closed=0.0000461022 gh=0.0000447327 diff=1.37e-06
a=(-2.019,-0.418) c=(-0.080,+0.270) rho=+0.048 closed=0.2720884837 gh=0.2722486706 diff=1.60e-04
a=(+0.711,-1.308) c=(-0.065,+0.392) rho=-0.270 closed=0.2640474167 gh=0.2634834148 diff=5.64e-04
a=(-2.518,+3.028) c=(+0.673,+0.391) rho=-0.206 closed=2.4944931655 gh=2.4915738219 diff=2.92e-03
a=(-0.628,+2.916) c=(+0.980,+0.901) rho=+0.632 closed=0.9998795007 gh=0.9995391855 diff=3.40e-04
max diff: 0.0029193435608960705
marginal Eh vs truth: max diff = 2.3037127760972e-15

[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: GLM 5.3

The closed-form and quadrature agree (GH has ~1e-3 error from the relu kink; the closed form with `quad` is exact). Now the key step: **recover Sigma** from the constraints. Since `v1_i = w_i^T Sigma w_i` (48 equations) and `v2_j = Var(z2_j) = w'_j^T Cov(h) w'_j` (96 equations, with Cov(h) a known closed-form function of Sigma via the relu-covariance map), Sigma (78 unknowns) is overdetermined — so I can fit it by least squares and verify the residual is ~0 (confirming identifiability).

```python
# WHY: Fit Sigma (as Cholesky L, 78 params) to reproduce v1 (48 eqs) and v2 (96 eqs) exactly,
# using the closed-form relu covariance machinery. All residuals are computed from weights only.
import numpy as np, time
from scipy.special import erf, roots_hermite
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1.copy(); c = be1.copy(); n=48
s = np.abs(a); z0 = c/s
Eh  = c*Phi(z0)+s*phi(z0)
Eh2 = (c*c+s*s)*Phi(z0)+c*s*phi(z0)

xK,wK = roots_hermite(200); tK = np.sqrt(2)*xK; wK = wK/np.sqrt(np.pi)

def S_from_L(L, K=None):
    M = (W1@L)/np.sqrt(v1)[:,None]
    B = M@M.T
    rho = np.clip(B,-0.999999999,0.999999999)
    Ehh = np.empty((n,n))
    for i in range(n):
        hi = np.maximum(a[i]*tK+c[i],0.0)
        mu = np.outer(tK, a*rho[i]) + c
        sd = s*np.sqrt(np.maximum(0.0,1-rho[i]**2))
        zz = mu/sd[:,None].T if False else mu/sd[None,:]
        Ej = np.where(sd[None,:]>1e-12, mu*Phi(zz)+sd[None,:]*phi(zz), np.maximum(mu,0.0))
        Ehh[i] = ((wK*hi)[:,None]*Ej).sum(axis=0)
    Ehh = 0.5*(Ehh+Ehh.T)
    Ehh[np.arange(n),np.arange(n)] = Eh2
    return Ehh - np.outer(Eh,Eh), B

def resid(p):
    L = np.zeros((12,12)); L[np.tril_indices(12)] = p
    S,B = S_from_L(L)
    r1 = np.diag(B)-1.0
    var2 = np.einsum('ji,jk,ik->j', W2, W2, S) if False else ((W2@S)*W2).sum(axis=1)
    r2 = (var2-v2)/v2
    return np.concatenate([r1*np.sqrt(v1)/np.sqrt(v1).mean(), r2])

for name, L0 in [('diag-lstsq', None), ('0.7I', 0.7*np.eye(12))]:
    if L0 is None:
        dl = np.linalg.lstsq(W1**2, v1, rcond=None)[0]
        L0 = np.diag(np.sqrt(np.maximum(dl,0.05)))
    p0 = L0[np.tril_indices(12)]
    t0=time.time()
    res = least_squares(resid, p0, method='trf', x_scale='jac', max_nfev=400, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    L = np.zeros((12,12)); L[np.tril_indices(12)] = res.x
    print('=== init %s: nfev=%d time=%.1fs cost=%.3e max|r1|=%.2e max|r2|=%.2e'%(name,res.nfev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
    np.save('/work/L_%s.npy'%name, L)
print('done')
```

**Test harness** (ran the program)

~~~~text
=== init diag-lstsq: nfev=99 time=95.3s cost=1.132e-05 max|r1|=5.13e-04 max|r2|=1.49e-03
=== init 0.7I: nfev=95 time=78.6s cost=1.150e-05 max|r1|=5.08e-04 max|r2|=1.49e-03
done

[passes left 50 of 50; replies left 81 of 90; tool time used 182 s of 3600 s]
~~~~

### Step 10: GLM 5.3

The fit residual (~1e-3) matches the Gauss-Hermite kink error I saw in the cross-check, so the quadrature was the bottleneck. The integrand in the exact `quad`-based closed form is smooth, so I can compute it exactly with vectorized composite Gauss-Legendre. Let me validate that fast implementation against `quad`, against the bivariate-CDF identity (P2 = Φ2(α,β;r) via scipy's multivariate normal CDF), and against an independent Monte-Carlo check of the relu-covariance formula (pure math on the stated equations, no network).

```python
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
```

**Test harness** (ran the program)

~~~~text
--- P2_vec vs scipy quad vs mvn cdf ---
al=+0.071 be=+2.703 r=-0.676  quad=0.524844206839 mvn=0.524844206839 fast=0.524844206839  |f-q|=0.0e+00 |f-m|=1.1e-16
al=+2.692 be=-1.129 r=-0.146  quad=0.128585971727 mvn=0.128585971727 fast=0.128585971727  |f-q|=5.6e-17 |f-m|=5.6e-17
al=+1.966 be=-0.545 r=+0.094  quad=0.287497621612 mvn=0.287497621612 fast=0.287497621612  |f-q|=0.0e+00 |f-m|=5.6e-17
al=-2.835 be=+1.521 r=+0.072  quad=0.002202368713 mvn=0.002202368713 fast=0.002202368713  |f-q|=5.6e-18 |f-m|=5.1e-17
al=-1.022 be=+1.731 r=-0.374  quad=0.136532137651 mvn=0.136532137651 fast=0.136532137651  |f-q|=2.8e-17 |f-m|=2.8e-17
al=-0.279 be=-2.196 r=-0.184  quad=0.003144692901 mvn=0.003144692901 fast=0.003144692901  |f-q|=1.3e-18 |f-m|=1.0e-16
max |fast-quad|=5.55e-17  max |fast-mvn|=1.11e-16
--- Ehh_pair vs Monte Carlo (independent math check) ---
a=(-1.56,-0.51) c=(+0.01,-0.19) rho=-0.03  exact=0.073335  mc=0.073199  diff=1.36e-04
a=(+0.01,-2.23) c=(-0.07,+0.77) rho=+0.48  exact=0.000000  mc=0.000000  diff=4.32e-24
a=(+0.93,+0.36) c=(-1.79,-0.23) rho=+0.86  exact=0.005684  mc=0.005652  diff=3.21e-05
a=(-0.92,+2.30) c=(+1.03,+0.99) rho=-0.43  exact=2.173134  mc=2.171864  diff=1.27e-03
a=(-0.23,+1.43) c=(+0.97,+0.23) rho=+0.28  exact=0.616048  mc=0.616187  diff=1.39e-04

[passes left 50 of 50; replies left 80 of 90; tool time used 184 s of 3600 s]
~~~~

### Step 11: GLM 5.3

`P2_vec` is exact (agrees with `quad`/`mvn.cdf` to 1e-16), and Monte Carlo confirms the relu-covariance formula. Now refit Sigma with the exact machinery.

```python
# WHY: Refit Sigma (Cholesky, 78 params) using the exact closed-form relu covariance, so that
# v1 (48 eqs) and v2 (96 eqs) are reproduced to ~machine precision. Residuals computed from weights only.
import numpy as np, time
from scipy.special import erf, roots_legendre
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a=g1.copy(); c=be1.copy(); n=48; s=np.abs(a); z0=c/s
Eh  = c*Phi(z0)+s*phi(z0)
Eh2 = (c*c+s*s)*Phi(z0)+c*s*phi(z0)
panels = np.array([-12,-8,-5,-3,-1.5,0,1.5,3,5,8.0])
gx,gw = roots_legendre(32)
sgn = np.sign(a); sgn[sgn==0]=1.0

def cov_from_L(L):
    M = (W1@L)/np.sqrt(v1)[:,None]
    B = M@M.T
    rho = np.clip(B,-0.9999999999,0.9999999999)
    R = rho * sgn[None,:]*sgn[:,None]      # R[i,j] = rho_ij * sgn_i * sgn_j
    al = (c/s)[:,None]*np.ones((1,n))     # alpha for pair (i,j): alpha_i
    be = (c/s)[None,:]*np.ones((n,1))
    Q = np.sqrt(np.maximum(1e-300,1-R*R))
    # P2[i,j] = int_{-inf}^{alpha_i} phi(t) Phi((beta_j - R_ij t)/Q_ij) dt
    P2 = np.zeros((n,n))
    for i in range(n):
        A = np.full(n, (c/s)[i]); Bv = (c/s); Rv = R[i]; Qv = Q[i]
        tot = np.zeros(n)
        for k in range(len(panels)-1):
            e0,e1 = panels[k],panels[k+1]
            hi = np.minimum(e1, A); lo = np.full(n,e0)
            w = np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
            if (w>0).any():
                t = ctr[None,:]+w[None,:]*gx[:,None]
                val = np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((Bv[None,:]-Rv[None,:]*t)/Qv[None,:])
                tot += (val*gw[:,None]).sum(axis=0)*w
        hi = np.minimum(12.0, A); lo = np.full(n,panels[-1])
        w = np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
        if (w>0).any():
            t = ctr[None,:]+w[None,:]*gx[:,None]
            val = np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((Bv[None,:]-Rv[None,:]*t)/Qv[None,:])
            tot += (val*gw[:,None]).sum(axis=0)*w
        P2[i] = tot
    f2 = np.exp(-(al**2-2*R*al*be+be**2)/(2*(1-R*R)))/(2*np.pi*Q)
    Ehh = (c[:,None]*c[None,:]*P2 + c[:,None]*s[None,:]*phi(be)*Phi((al-R*be)/Q)
           + c[None,:]*s[:,None]*phi(al)*Phi((be-R*al)/Q)
           + s[:,None]*s[None,:]*(R*P2+Q*Q*f2))
    Ehh = 0.5*(Ehh+Ehh.T)
    Ehh[np.arange(n),np.arange(n)] = Eh2
    return Ehh - np.outer(Eh,Eh), B

def resid(p):
    L = np.zeros((12,12)); L[np.tril_indices(12)] = p
    S,B = cov_from_L(L)
    r1 = np.diag(B)-1.0
    var2 = ((W2@S)*W2).sum(axis=1)
    r2 = (var2-v2)/np.sqrt(v2)
    return np.concatenate([r1/np.sqrt(v1)*np.sqrt(v1).mean(), r2])

dl = np.linalg.lstsq(W1**2, v1, rcond=None)[0]
L0 = np.diag(np.sqrt(np.maximum(dl,0.05)))
p0 = L0[np.tril_indices(12)]
t0=time.time()
res = least_squares(resid, p0, method='trf', x_scale='jac', max_nfev=300, ftol=1e-15, xtol=1e-15, gtol=1e-15)
L = np.zeros((12,12)); L[np.tril_indices(12)] = res.x
print('nfev=%d time=%.1fs cost=%.3e max|r1|=%.2e max|r2|=%.2e'%(res.nfev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
np.save('/work/L_fit.npy', L)
S_h,_ = cov_from_L(L)
np.save('/work/S_h.npy', S_h)
print('S_h symmetric err:', np.abs(S_h-S_h.T).max(), ' min eig:', np.linalg.eigvalsh(S_h).min())
print('v2 reproduced max rel err:', np.abs(((W2@S_h)*W2).sum(axis=1)-v2).max()/v2.min())
print('v1 implied rel err:', np.abs(np.diag((W1@np.linalg.inv(L.T)@0) if False else (W1@(L@L.T))*0+ (W1**2).sum(1))-v1).max()/v1.mean())
```

**Test harness** (ran the program)

`````text
nfev=300 time=508.8s cost=5.350e-05 max|r1|=1.01e-03 max|r2|=3.18e-03
S_h symmetric err: 0.0  min eig: -0.003813636175007307
v2 reproduced max rel err: 0.24783019529266787

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 90, in <module>
    print('v1 implied rel err:', np.abs(np.diag((W1@np.linalg.inv(L.T)@0) if False else (W1@(L@L.T))*0+ (W1**2).sum(1))-v1).max()/v1.mean())
                                                                                        ~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (48,12) (48,) 

[exit code 1]
[passes left 50 of 50; replies left 79 of 90; tool time used 694 s of 3600 s]
`````

### Step 12: GLM 5.3

The fit wasn't converging (hit the iteration cap, 1.7s/eval). The math is validated, so I need a much faster, fully-vectorized residual and a proper optimizer run, warm-starting from the current best.

```python
# WHY: Fully vectorized exact relu-covariance (2304 pairs at once) + Levenberg-Marquardt fit of Sigma
# (78 Cholesky params) to the 144 exact constraints (v1: 48, v2: 96), warm-started from the previous fit.
import numpy as np, time
from scipy.special import erf, roots_legendre
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,v1,g1,be1,W2,v2 = d['W1'],d['v1'],d['g1'],d['be1'],d['W2'],d['v2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a=g1.copy(); c=be1.copy(); s=np.abs(a); z0=c/s
Eh  = c*Phi(z0)+s*phi(z0); Eh2=(c*c+s*s)*Phi(z0)+c*s*phi(z0)
sgn = np.sign(a); sgn[sgn==0]=1.0
edges = np.array([-12,-8,-5,-3,-1.5,0,1.5,3,5,8,12.0])
gx,gw = roots_legendre(24)
AL = (c/s)[:,None]*np.ones((1,48)); BE=(c/s)[None,:]*np.ones((48,1))
ii,jj = np.meshgrid(np.arange(48),np.arange(48),indexing='ij')
ALf = (c/s)[ii].ravel(); BEf=(c/s)[jj].ravel()

def cov_from_L(L):
    M=(W1@L)/np.sqrt(v1)[:,None]; B=M@M.T
    rho=np.clip(B,-0.999999999,0.999999999)
    R=(rho*sgn[:,None]*sgn[None,:]).ravel(); Q=np.sqrt(np.maximum(1e-300,1-R*R))
    P2=np.zeros(48*48)
    for k in range(len(edges)-1):
        e0,e1=edges[k],edges[k+1]
        lo=np.full_like(ALf,e0); hi=np.minimum(e1,ALf)
        w=np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
        if (w>0).any():
            t=ctr[None,:]+w[None,:]*gx[:,None]
            val=np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((BEf[None,:]-R[None,:]*t)/Q[None,:])
            P2+=(val*gw[:,None]).sum(axis=0)*w
    P2=P2.reshape(48,48)
    Als=(c/s)[:,None]*np.ones((1,48)); Bes=(c/s)[None,:]*np.ones((48,1))
    Qm=Q.reshape(48,48); Rm=R.reshape(48,48)
    f2=np.exp(-(Als**2-2*Rm*Als*Bes+Bes**2)/(2*(1-Rm*Rm)))/(2*np.pi*Qm)
    Ehh=(c[:,None]*c[None,:]*P2 + c[:,None]*s[None,:]*phi(Bes)*Phi((Als-Rm*Bes)/Qm)
          + c[None,:]*s[:,None]*phi(Als)*Phi((Bes-Rm*Als)/Qm)
          + s[:,None]*s[None,:]*(Rm*P2+Qm*Qm*f2))
    Ehh=0.5*(Ehh+Ehh.T); Ehh[np.arange(48),np.arange(48)]=Eh2
    return Ehh-np.outer(Eh,Eh), B

def resid(p):
    L=np.zeros((12,12)); L[np.tril_indices(12)]=p
    S,B=cov_from_L(L)
    r1=(np.diag(B)-1.0)*np.sqrt(v1)/np.sqrt(v1).mean()
    var2=((W2@S)*W2).sum(axis=1)
    r2=(var2-v2)/np.sqrt(v2)
    return np.concatenate([r1,r2])

L0=np.load('/work/L_fit.npy')
p0=L0[np.tril_indices(12)]
t0=time.time()
# quick timing
_=cov_from_L(L0); print('one cov eval: %.3f s'%(time.time()-t0))
t0=time.time()
res=least_squares(resid,p0,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
L=np.zeros((12,12)); L[np.tril_indices(12)]=res.x
print('lm: nfev=%d njev=%d time=%.1fs cost=%.6e max|r1|=%.2e max|r2|=%.2e'%(res.nfev,res.njev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
S,B=cov_from_L(L)
rel2=np.abs(((W2@S)*W2).sum(axis=1)-v2)/v2
print('v2 max rel err=%.3e median=%.3e'%(rel2.max(),np.median(rel2)))
print('v1 max rel err=%.3e'%(np.abs(np.diag(B)-1).max()))
np.save('/work/L_fit2.npy',L); np.save('/work/S_h2.npy',S)
Sx=L@L.T
print('Sigma diag:',np.round(np.diag(Sx),5))
print('Sigma offdiag absmax:',np.abs(Sx-np.diag(np.diag(Sx))).max())
```

**Test harness** (ran the program)

~~~~text

[stopped: tool-time limit reached]
Episode ended (tool-time limit). The submission has been recorded.
~~~~
