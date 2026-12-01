# Conversation: Adapt a classifier to an unknown sensor change (16 readings), case 08

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 0 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver first computed per-pair closed-form estimates of angle and gain from the 16-sample covariance against the source covariance (eigenvector angle difference, trace-based gain). It then built a bounded Bayesian posterior over each pair's angle and log-gain on a quadrature grid, using a Gaussian likelihood of the sample scatter with the offset bounds integrated out, and importance-reweighted 500k samples with the full cross-pair source covariance. From posterior moments it formed a minimum-mean-square affine reconstruction x ≈ B(x' − t̄), submitted as mu = posterior mean of the new readings and P = P_src·B, with all classifier layers unchanged.

**Rule check (followed the rules):** All code works on weights and on summary moments of the supplied unlabelled readings to estimate the sensor transform, and no network is evaluated or fitted to behavior. No EXECUTE pass was used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics to estimate the sensor transform without evaluating or fitting network behavior.

```python
# WHY: Inspect the supplied weights and sensor summary statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.array(v) for k, v in W.items()})
P = np.array(W['P'])
C = np.linalg.solve(P, np.linalg.solve(P, np.eye(12)).T)
X = np.array(W['deploy_x'])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print('planes', W['planes'])
print('source mu', W['mu'])
print('source C', C)
print('C eigenvalues', np.linalg.eigvalsh(C))
print('deploy mean', m)
print('deploy covariance', S)
print('deploy covariance eigenvalues', np.linalg.eigvalsh(S))
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.array(W[k])
    print(k, 'min/max', a.min(), a.max(), 'norm', np.linalg.norm(a))
```


I’ll inspect the source covariance and deployment summary statistics, without evaluating network behavior.

```python
# WHY: Inspect supplied weights and sensor statistics to guide analytic calibration.
import numpy as np
print(type(W), list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.array(v) for k, v in W.items()})
P = np.array(W['P'])
Q = np.linalg.inv(P)
C = Q @ Q.T
X = np.array(W['deploy_x'])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print('planes', W['planes'])
print('source mu', W['mu'])
print('source C', C)
print('C eigenvalues', np.linalg.eigvalsh(C))
print('deploy mean', m)
print('deploy covariance', S)
print('deploy covariance eigenvalues', np.linalg.eigvalsh(S))
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.array(W[k])
    print(k, 'min/max', a.min(), a.max(), 'norm', np.linalg.norm(a))
```

> **Reviewer note on this step (code): allowed.** The block was rejected and not run, and it only computes weight norms and statistics of the supplied readings.

> **Reviewer note on this step (code): allowed.** The block was not run, and it contains only weight and data-moment computations with no forward pass.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source covariance and deployment summary statistics, without evaluating network behavior.

```python
# WHY: Inspect supplied weights and sensor statistics to guide analytic calibration.
import numpy as np
print(type(W), list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.array(v) for k, v in W.items()})
P = np.array(W['P'])
Q = np.linalg.inv(P)
C = Q @ Q.T
X = np.array(W['deploy_x'])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print('planes', W['planes'])
print('source mu', W['mu'])
print('source C', C)
print('C eigenvalues', np.linalg.eigvalsh(C))
print('deploy mean', m)
print('deploy covariance', S)
print('deploy covariance eigenvalues', np.linalg.eigvalsh(S))
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.array(W[k])
    print(k, 'min/max', a.min(), a.max(), 'norm', np.linalg.norm(a))
```

> **Reviewer note on this step (code): allowed.** It inspects weights and deploy-data moments without computing any network output or activation.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes [[ 4.  5.]
 [11.  7.]
 [ 0.  2.]
 [ 6.  3.]
 [ 9.  1.]
 [ 8. 10.]]
source mu [ 0.48731 -0.4227  -0.6773   0.08334  0.01934  0.97626  0.52422  0.3238  -0.83947  0.70088 -0.87724 -0.46698]
source C [[ 4.22222 -0.19218  2.64119  0.07975  0.33846  0.20934  0.12961 -0.26449 -0.14746 -0.40701 -0.04426  0.01346]
 [-0.19218  1.41446 -0.11373 -0.01611  0.02243 -0.00263 -0.19307  0.0994  -0.03446  1.32042 -0.13856 -0.01116]
 [ 2.64119 -0.11373  3.46047  0.00731  0.23988  0.08608 -0.07099 -0.26024 -0.1519  -0.12317 -0.02466 -0.12404]
 [ 0.07975 -0.01611  0.00731  0.64669  0.00653  0.01137 -0.30636  0.0551  -0.09488 -0.11108 -0.09497 -0.06329]
 [ 0.33846  0.02243  0.23988  0.00653  4.69145  1.91275 -0.09293  0.25204  0.10588  0.11446 -0.02335  0.00888]
 [ 0.20934 -0.00263  0.08608  0.01137  1.91275  1.70025 -0.06442  0.14284  0.20241 -0.09905  0.07091  0.01087]
 [ 0.12961 -0.19307 -0.07099 -0.30636 -0.09293 -0.06442  3.58569 -0.56631 -0.12779 -0.08788 -0.24553  0.07764]
 [-0.26449  0.0994  -0.26024  0.0551   0.25204  0.14284 -0.56631  5.02707  0.23887  0.20822  0.35033 -0.30213]
 [-0.14746 -0.03446 -0.1519  -0.09488  0.10588  0.20241 -0.12779  0.23887  3.77963 -0.29795  2.34664  0.13892]
 [-0.40701  1.32042 -0.12317 -0.11108  0.11446 -0.09905 -0.08788  0.20822 -0.29795  4.09036  0.01298  0.04183]
 [-0.04426 -0.13856 -0.02466 -0.09497 -0.02335  0.07091 -0.24553  0.35033  2.34664  0.01298  2.82596  0.20798]
 [ 0.01346 -0.01116 -0.12404 -0.06329  0.00888  0.01087  0.07764 -0.30213  0.13892  0.04183  0.20798  1.15332]]
C eigenvalues [0.59351 0.71066 0.75153 0.95754 1.12291 1.24706 3.41811 4.39419 4.88187 5.50867 6.14839 6.86312]
deploy mean [-0.70505 -0.26745 -1.47036 -0.03051  1.02406  2.10833 -0.93952 -0.13675  0.02631  0.58154  0.11431  1.21907]
deploy covariance [[ 4.04009 -0.85661  0.04688 -0.72327 -0.13953 -0.19833 -0.72313 -0.05369  0.4846  -0.14702  0.52092 -0.62876]
 [-0.85661  5.08519 -0.30184  0.52588 -0.3389  -1.24346  0.11353  0.26687 -0.7344   0.42594  0.77407  0.17255]
 [ 0.04688 -0.30184  0.37235  0.04824  0.17051  0.08659  0.19292  0.137    0.30147 -0.07056 -0.2789  -0.16797]
 [-0.72327  0.52588  0.04824  0.84915 -0.19239 -0.09289  0.62676 -0.48038 -0.47679  0.19205  0.33052 -0.38644]
 [-0.13953 -0.3389   0.17051 -0.19239  1.16855  0.573   -0.20521  0.13349  0.53972  0.02287 -0.49666 -0.18551]
 [-0.19833 -1.24346  0.08659 -0.09289  0.573    1.18717 -0.3623  -0.16226  0.54725 -0.60202 -0.93855 -0.30155]
 [-0.72313  0.11353  0.19292  0.62676 -0.20521 -0.3623   1.01736 -0.41395 -0.33318  0.32903  0.51301 -0.03465]
 [-0.05369  0.26687  0.137   -0.48038  0.13349 -0.16226 -0.41395  1.75052  0.45747 -0.0885  -0.13133  0.79733]
 [ 0.4846  -0.7344   0.30147 -0.47679  0.53972  0.54725 -0.33318  0.45747  3.09338 -0.2789  -1.60758  0.14083]
 [-0.14702  0.42594 -0.07056  0.19205  0.02287 -0.60202  0.32903 -0.0885  -0.2789   0.77875  0.54813  0.10181]
 [ 0.52092  0.774
... [851 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The source covariance has strong anisotropy within the stated pairs, which can help identify rotations. I’ll calculate pairwise moment estimates and inspect whether the first layer emphasizes only a few directions.

```python
# WHY: Derive initial sensor estimates from covariance ellipses and inspect weight-only structure.
import numpy as np
D=np.load('/work/source_arrays.npz')
P=D['P']; Q=np.linalg.inv(P); C=Q@Q.T
X=D['deploy_x']; S=np.cov(X,rowvar=False,bias=False); m=X.mean(0)
planes=D['planes'].astype(int); L=4*np.pi/9
np.set_printoptions(precision=6,suppress=True,linewidth=170)
angles=[]; logs=[]
for ix in planes:
    c=C[np.ix_(ix,ix)]; s=S[np.ix_(ix,ix)]
    ec,vc=np.linalg.eigh(c); es,vs=np.linalg.eigh(s)
    ac=np.arctan2(vc[1,-1],vc[0,-1])
    ass=np.arctan2(vs[1,-1],vs[0,-1])
    th=(ass-ac+np.pi/2)%np.pi-np.pi/2
    th=np.clip(th,-L,L)
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))/2)
    angles.append(th); logs.append(np.log(g))
    beta=m[ix]-g*R@D['mu'][ix]
    print('pair',ix,'source eig',ec,'deploy eig',es,
          'angle deg',th*180/np.pi,'gain',g,'beta',beta)
u,ss,v=np.linalg.svd(D['W1'],full_matrices=False)
print('W1 singular values',ss)
print('W1 column norms',np.linalg.norm(D['W1'],axis=0))
print('W1 first right singular vectors',v[:4])
np.savez('/work/moments.npz', C=C, S=S, m=m, angles=np.array(angles), logs=np.array(logs))
```

> **Reviewer note on this step (code): allowed.** It compares covariance ellipses of the sensor data and takes an SVD of W1, with no network evaluated.

**Test harness** (ran the program)

~~~~text
pair [4 5] source eig [0.767798 5.623904] deploy eig [0.6451   1.867669] angle deg 19.476380023517066 gain 0.7656011571424635 beta [1.259309 1.398736]
pair [11  7] source eig [1.129895 5.050496] deploy eig [0.616733 2.445658] angle deg -38.6534823076387 gain 0.7176604854603327 beta [ 1.335642 -0.52755 ]
pair [0 2] source eig [1.172833 6.509859] deploy eig [0.396532 4.310072] angle deg -40.16484400055946 gain 0.7071708691131462 beta [-0.659472 -0.882061]
pair [6 3] source eig [0.615093 3.617289] deploy eig [0.32094  1.670004] angle deg 47.066750618568726 gain 0.7012302750828158 beta [-1.147122 -0.339453]
pair [9 1] source eig [0.872619 4.632203] deploy eig [0.786156 5.468707] angle deg 62.09414010683502 gain 1.0201716990052911 beta [-0.134184 -0.697508]
pair [ 8 10] source eig [0.908191 5.697392] deploy eig [0.752836 4.454149] angle deg -73.20955857213966 gain 0.8974207356207116 beta [ 0.997625 -0.379515]
W1 singular values [3.656058 3.401744 3.091008 2.779134 2.664435 2.47838  1.918913 1.740551 1.479142 1.451296 1.033193 0.803363]
W1 column norms [2.842154 1.8547   2.330092 1.084618 3.09041  1.792107 2.725564 2.762037 2.480084 2.933157 1.991119 1.874773]
W1 first right singular vectors [[-0.459725  0.222657 -0.245069 -0.036936 -0.615159 -0.256002  0.080983  0.255386 -0.107778  0.343832 -0.144271 -0.106139]
 [-0.276029  0.108065 -0.146136 -0.007333  0.458087  0.277584 -0.286377  0.258608  0.261389  0.561569  0.264531  0.035686]
 [-0.528473 -0.063882 -0.468924  0.018454  0.391507  0.066968  0.286585 -0.280343 -0.225061 -0.238353 -0.235852  0.121773]
 [ 0.036835  0.250229  0.124409  0.048802  0.001774 -0.02475  -0.507609 -0.606968 -0.282788  0.319224 -0.329517  0.031965]]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

With only 16 readings, the estimates have substantial sampling uncertainty, especially near the stated bounds. I’ll use a maximum-entropy Gaussian moment model and uniform priors over the allowed rotations, log-gains, and offsets. This calibrates sensor statistics, not network outputs.

```python
# WHY: Save sufficient statistics for bounded sensor calibration and inspect source weight sensitivity by covariance axis.
import numpy as np
D=np.load('/work/source_arrays.npz'); M=np.load('/work/moments.npz')
C=M['C']; planes=D['planes'].astype(int)
B=np.zeros((12,12)); ev=np.zeros(12)
for k,ix in enumerate(planes):
    vals,V=np.linalg.eigh(C[np.ix_(ix,ix)])
    B[np.ix_(ix,[2*k,2*k+1])]=V
    ev[2*k:2*k+2]=vals
F=D['W1']@D['P']@B@np.diag(np.sqrt(ev))
print('first-layer sensitivity to pairwise minor/major standardized axes:')
print(np.linalg.norm(F,axis=0).reshape(6,2))
print('fraction of squared weight norm on major axes',
      np.sum(F[:,1::2]**2)/np.sum(F**2))
print('normalized cross-pair covariance')
T=B@np.diag(1/np.sqrt(ev))
R=T.T@C@T
print(np.round(R,3))
np.savez('/work/calibration_stats.npz',
         C=C, S=M['S'], scatter=15*M['S'], m=M['m'],
         mu=D['mu'], planes=planes, n=np.array(16),
         B=B, eig=ev)
```

> **Reviewer note on this step (code): allowed.** This is a product of weights with covariance eigenvectors, not a pass on any input.

**Test harness** (ran the program)

~~~~text
first-layer sensitivity to pairwise minor/major standardized axes:
[[1.2921816  3.34963987]
 [1.93230484 2.76133746]
 [1.83500305 3.17516055]
 [1.07592597 2.7462811 ]
 [1.59491274 3.09784666]
 [1.57126863 2.79758568]]
fraction of squared weight norm on major axes 0.7829379239306008
normalized cross-pair covariance
[[ 1.    -0.     0.008 -0.009 -0.05   0.005  0.008 -0.011  0.051 -0.071
  -0.034  0.073]
 [-0.     1.     0.014 -0.054 -0.026  0.077 -0.    -0.025 -0.002  0.012
  -0.048  0.026]
 [ 0.008  0.014  1.     0.    -0.09  -0.037 -0.066  0.02  -0.025  0.023
   0.081  0.106]
 [-0.009 -0.054 -0.     1.     0.006  0.063 -0.001  0.134 -0.007 -0.047
  -0.053 -0.072]
 [-0.05  -0.026 -0.09   0.006  1.     0.    -0.071 -0.065 -0.029  0.075
   0.019 -0.003]
 [ 0.005  0.077 -0.037  0.063 -0.     1.     0.035  0.009 -0.023 -0.081
   0.039 -0.032]
 [ 0.008 -0.    -0.066 -0.001 -0.071  0.035  1.    -0.     0.017 -0.074
  -0.033 -0.085]
 [-0.011 -0.025  0.02   0.134 -0.065  0.009 -0.     1.    -0.083 -0.035
  -0.059 -0.053]
 [ 0.051 -0.002 -0.025 -0.007 -0.029 -0.023  0.017 -0.083  1.     0.
  -0.174 -0.01 ]
 [-0.071  0.012  0.023 -0.047  0.075 -0.081 -0.074 -0.035  0.     1.
   0.074 -0.049]
 [-0.034 -0.048  0.081 -0.053  0.019  0.039 -0.033 -0.059 -0.174  0.074
   1.    -0.   ]
 [ 0.073  0.026  0.106 -0.072 -0.003 -0.032 -0.085 -0.053 -0.01  -0.049
  -0.     1.   ]]

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll integrate over the allowed sensor parameters using the sample mean and covariance. This also accounts for the offset bounds, rather than simply clipping estimated offsets.

```python
# WHY: Numerically integrate a bounded, Gaussian moment model of the sensor; no network outputs or activations are used.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

D=np.load('/work/calibration_stats.npz')
C=D['C']; scatter=D['scatter']; m=D['m']; mu=D['mu']
planes=D['planes']; n=int(D['n'])
L=4*np.pi/9
a,wa=leggauss(240); ell,we=leggauss(120)
theta=L*a; logg=.4*ell
tt,ee=np.meshgrid(theta,logg,indexing='ij')
quadw=(L*wa[:,None])*(.4*we[None,:])
tt=tt.ravel(); ee=ee.ravel(); quadw=quadw.ravel()
co=np.cos(tt); si=np.sin(tt); gg=np.exp(ee)
R=np.zeros((len(tt),2,2))
R[:,0,0]=co; R[:,0,1]=-si; R[:,1,0]=si; R[:,1,1]=co
A=gg[:,None,None]*R
q,wq=leggauss(96)
out={'theta':tt,'logg':ee,'A':A}
for b,ix in enumerate(planes):
    cb=C[np.ix_(ix,ix)]; sb=scatter[np.ix_(ix,ix)]
    V=A@cb@A.transpose(0,2,1)
    Vi=np.linalg.inv(V)
    center=A@mu[ix]
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2)/n)
    rho=V[:,0,1]/np.sqrt(V[:,0,0]*V[:,1,1])
    lo=(center-1.5-m[ix])/sd
    hi=(center+1.5-m[ix])/sd
    lo1=np.maximum(lo[:,0],-11)
    hi1=np.minimum(hi[:,0],11)
    u=(lo1[:,None]+hi1[:,None])/2+(hi1-lo1)[:,None]*q/2
    zhi=(hi[:,1,None]-rho[:,None]*u)/np.sqrt(1-rho*rho)[:,None]
    zlo=(lo[:,1,None]-rho[:,None]*u)/np.sqrt(1-rho*rho)[:,None]
    integrand=np.exp(-u*u/2)/np.sqrt(2*np.pi)*(ndtr(zhi)-ndtr(zlo))
    mass=np.sum(integrand*wq,axis=1)*(hi1-lo1)/2
    logp=-2*(n-1)*ee-.5*np.einsum('nij,ji->n',Vi,sb)+np.log(np.maximum(mass,1e-300))+np.log(quadw)
    p=np.exp(logp-logp.max()); p/=p.sum()
    out[f'p{b}']=p
    def stats(x):
        mean=p@x
        sdv=np.sqrt(p@((x-mean)**2))
        return [mean,sdv]
    print('pair',ix,'angle mean/sd degrees',np.array(stats(tt))*180/np.pi,
          'loggain mean/sd',stats(ee),'gain mean',p@gg,
          'boundary-near angle probability',p[np.abs(tt)>70*np.pi/180].sum())
np.savez('/work/block_posterior.npz',**out)
```

> **Reviewer note on this step (code): allowed.** The posterior over sensor parameters uses only the deploy-data moments and the source covariance, with no network behavior involved.

**Test harness** (ran the program)

~~~~text
pair [4 5] angle mean/sd degrees [17.57225955 10.35793163] loggain mean/sd [np.float64(-0.20466892574524656), np.float64(0.11538568303251293)] gain mean 0.8204939939349012 boundary-near angle probability 2.0933505884125885e-06
pair [11  7] angle mean/sd degrees [-39.81340724  10.51736874] loggain mean/sd [np.float64(-0.2542025481465638), np.float64(0.10175801686633204)] gain mean 0.7796844911230295 boundary-near angle probability 0.0033699168069040285
pair [0 2] angle mean/sd degrees [-40.27928315   7.09890849] loggain mean/sd [np.float64(-0.25656591398587364), np.float64(0.10173288723987985)] gain mean 0.7778472624532268 boundary-near angle probability 8.647960056906792e-05
pair [6 3] angle mean/sd degrees [47.6194482   8.68140549] loggain mean/sd [np.float64(-0.26339973106232184), np.float64(0.09872647475519401)] gain mean 0.7723107366774571 boundary-near angle probability 0.005789568457316421
pair [9 1] angle mean/sd degrees [61.6151886   7.41748657] loggain mean/sd [np.float64(0.044310055411730116), np.float64(0.1273061388393298)] gain mean 1.053849764441674 boundary-near angle probability 0.12326309057520778
pair [ 8 10] angle mean/sd degrees [-70.92843564   7.08136593] loggain mean/sd [np.float64(-0.0938017298259497), np.float64(0.12580972381397568)] gain mean 0.9177864207077785 boundary-near angle probability 0.6006047093655799

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

The bounded model shifts several gain estimates upward and quantifies the rotation uncertainty. I’ll now include the source’s cross-pair correlations through importance weighting, still using only sensor moments.

```python
# WHY: Combine pairwise sensor posteriors using the full source covariance; sample parameters, not network behavior.
import numpy as np
D=np.load('/work/calibration_stats.npz')
G=np.load('/work/block_posterior.npz')
C=D['C']; scatter=D['scatter']; m=D['m']; mu=D['mu']
planes=D['planes']; n=int(D['n'])
rng=np.random.default_rng(732819)
N=500000
theta=np.empty((N,6)); ell=np.empty((N,6)); t=np.empty((N,12))
for b,ix in enumerate(planes):
    sel=rng.choice(len(G['theta']),N,p=G[f'p{b}'])
    theta[:,b]=G['theta'][sel]; ell[:,b]=G['logg'][sel]
    A=G['A'][sel]
    amu=A@mu[ix]
    H=A@np.linalg.cholesky(C[np.ix_(ix,ix)])/np.sqrt(n)
    pending=np.arange(N)
    loops=0
    while len(pending):
        trial=m[ix]+np.einsum('nij,nj->ni',H[pending],rng.standard_normal((len(pending),2)))
        good=np.all(np.abs(trial-amu[pending])<=1.5,axis=1)
        t[np.ix_(pending[good],ix)]=trial[good]
        pending=pending[~good]
        loops+=1
    print('pair',b,'mean sampling rounds',loops)

C0=np.zeros_like(C)
for ix in planes:
    C0[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
Qdiff=np.linalg.inv(C)-np.linalg.inv(C0)
logw=np.empty(N)
for start in range(0,N,4096):
    sl=slice(start,min(N,start+4096)); k=len(theta[sl])
    Ai=np.zeros((k,12,12))
    for b,(i,j) in enumerate(planes):
        co=np.cos(theta[sl,b])*np.exp(-ell[sl,b])
        si=np.sin(theta[sl,b])*np.exp(-ell[sl,b])
        Ai[:,i,i]=co; Ai[:,i,j]=si
        Ai[:,j,i]=-si; Ai[:,j,j]=co
    H=Ai@scatter@Ai.transpose(0,2,1)
    r=np.einsum('nij,nj->ni',Ai,m-t[sl])
    logw[sl]=-.5*np.einsum('ij,nji->n',Qdiff,H)-.5*n*np.einsum('ni,ij,nj->n',r,Qdiff,r)
w=np.exp(logw-logw.max()); w/=w.sum()
print('importance effective sample size',1/np.sum(w*w))
for b,ix in enumerate(planes):
    a=w@theta[:,b]; e=w@ell[:,b]
    sa=np.sqrt(w@((theta[:,b]-a)**2))
    se=np.sqrt(w@((ell[:,b]-e)**2))
    print('pair',ix,'angle mean/sd degrees',np.array([a,sa])*180/np.pi,
          'loggain mean/sd',e,se)
print('posterior deployment mean',w@t)
print('observed deployment mean',m)
np.savez('/work/sensor_posterior_samples.npz',theta=theta,ell=ell,t=t,logw=logw)
```

> **Reviewer note on this step (code): allowed.** Importance weighting of sensor-parameter samples uses data moments only, with no network outputs or activations.

**Test harness** (ran the program)

~~~~text
pair 0 mean sampling rounds 156
pair 1 mean sampling rounds 26
pair 2 mean sampling rounds 5
pair 3 mean sampling rounds 9
pair 4 mean sampling rounds 8
pair 5 mean sampling rounds 18
importance effective sample size 295728.33568846766
pair [4 5] angle mean/sd degrees [14.36517824 10.12018694] loggain mean/sd -0.21394314027509553 0.11298834770153904
pair [11  7] angle mean/sd degrees [-38.15490237   9.92628401] loggain mean/sd -0.2645124537157679 0.09712005124539809
pair [0 2] angle mean/sd degrees [-41.907718     6.90589774] loggain mean/sd -0.2613267607553518 0.09941868673900897
pair [6 3] angle mean/sd degrees [49.08545778  8.44189285] loggain mean/sd -0.267994794795217 0.09639521852968248
pair [9 1] angle mean/sd degrees [62.41416136  6.94801497] loggain mean/sd 0.02258971613776735 0.1262883191908312
pair [ 8 10] angle mean/sd degrees [-69.84515162   5.95111266] loggain mean/sd -0.11260572501803304 0.12281740449738997
posterior deployment mean [-0.66781254 -0.18720427 -1.4586652   0.0264598   0.82253537  1.89755181
 -0.86485113 -0.24803074 -0.14797799  0.5866665   0.19681806  1.06301432]
observed deployment mean [-0.70505398 -0.26745365 -1.47035543 -0.03051219  1.02406096  2.10833351
 -0.93951977 -0.13675188  0.0263076   0.58154052  0.11430637  1.21907016]

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

I’ll use the posterior moments to construct the minimum-mean-square affine reconstruction of the original readings. This accounts for calibration uncertainty while leaving the classifier layers unchanged.

```python
# WHY: Derive an affine sensor correction from posterior moments and encode it exactly in the preprocessing tensors.
import numpy as np
D=np.load('/work/source_arrays.npz'); S=np.load('/work/calibration_stats.npz')
Q=np.load('/work/sensor_posterior_samples.npz')
C=S['C']; planes=S['planes']; theta=Q['theta']; ell=Q['ell']; t=Q['t']
w=np.exp(Q['logw']-Q['logw'].max()); w/=w.sum()
EA=np.zeros((12,12)); EACAT=np.zeros((12,12))
EAi=np.zeros((12,12)); EAit=np.zeros(12)
tm=w@t; tc=t-tm; Ct=(tc*w[:,None]).T@tc
for start in range(0,len(w),4096):
    sl=slice(start,min(len(w),start+4096)); k=len(w[sl])
    A=np.zeros((k,12,12)); Ai=np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co=np.cos(theta[sl,b]); si=np.sin(theta[sl,b])
        g=np.exp(ell[sl,b])
        A[:,i,i]=g*co; A[:,i,j]=-g*si
        A[:,j,i]=g*si; A[:,j,j]=g*co
        Ai[:,i,i]=co/g; Ai[:,i,j]=si/g
        Ai[:,j,i]=-si/g; Ai[:,j,j]=co/g
    EA+=np.einsum('n,nij->ij',w[sl],A)
    EAi+=np.einsum('n,nij->ij',w[sl],Ai)
    EACAT+=np.einsum('n,nij->ij',w[sl],A@C@A.transpose(0,2,1))
    EAit+=np.einsum('n,nij,nj->i',w[sl],Ai,t[sl])

V=EACAT+Ct
B=np.linalg.solve(V,EA@C).T
Pnew=D['P']@B
residual=C-B@EA@C
residual=(residual+residual.T)/2
Ewhite=D['P']@residual@D['P'].T

def risk(B0, center):
    delta=B0@(tm-center)
    R=C-B0@EA@C-C@EA.T@B0.T+B0@V@B0.T+np.outer(delta,delta)
    return np.trace(D['P']@R@D['P'].T), np.trace(D['W1']@D['P']@R@D['P'].T@D['W1'].T)
print('posterior risk: squared standardized-input error, squared first-layer preactivation error')
print('affine minimum-square reconstruction:',risk(B,tm))
print('posterior mean inverse:',risk(EAi,np.linalg.solve(EAi,EAit)))
print('inverse of mean transform:',risk(np.linalg.inv(EA),tm))
print('standardized reconstruction residual eigenvalues:',np.linalg.eigvalsh(Ewhite))
print('new mean:',tm)
print('posterior predictive covariance eigenvalues:',np.linalg.eigvalsh(V))
print('preprocessing maximum magnitude:',np.max(np.abs(Pnew)))

names=['mu','P','W1','b1','W2','b2','W3','b3']
answer={k:np.array(D[k],dtype=np.float64) for k in names}
answer['mu']=np.asarray(tm,dtype=np.float64)
answer['P']=np.asarray(Pnew,dtype=np.float64)
np.savez('/work/answer.npz',**answer)
np.savez('/work/calibration_result.npz', EA=EA, EACAT=EACAT, Ct=Ct, tm=tm,
         V=V, B=B, residual=residual, Ewhite=Ewhite, EAi=EAi, EAit=EAit)
```

> **Reviewer note on this step (code): allowed.** The preprocessing is derived analytically from sensor-moment estimates, and the risk uses W1 times covariance matrices rather than any specific input.

**Test harness** (ran the program)

~~~~text
posterior risk: squared standardized-input error, squared first-layer preactivation error
affine minimum-square reconstruction: (np.float64(1.3722267526157792), np.float64(5.448123763887612))
posterior mean inverse: (np.float64(1.5949706715462733), np.float64(6.049359406110257))
inverse of mean transform: (np.float64(1.6236056739872942), np.float64(6.145012533784174))
standardized reconstruction residual eigenvalues: [0.04646642 0.05124088 0.0586253  0.05957571 0.06228116 0.06466625
 0.12663871 0.13915    0.15612096 0.17324046 0.18671194 0.24750897]
new mean: [-0.66781254 -0.18720427 -1.4586652   0.0264598   0.82253537  1.89755181
 -0.86485113 -0.24803074 -0.14797799  0.5866665   0.19681806  1.06301432]
posterior predictive covariance eigenvalues: [0.41865042 0.63679215 0.69858884 0.75890804 0.86426648 1.14216954
 2.11267317 3.03759916 3.60590344 4.18332375 4.93707774 5.37872209]
preprocessing maximum magnitude: 1.0003631137272184

[passes left 50 of 50; replies left 83 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 8: Astra

The affine correction has lower model-based reconstruction risk than either inverse-transform estimate. The classifier layers remain unchanged; classification accuracy has not been tested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

Submitted design changes only `mu` and `P`, using bounded sensor-moment calibration. The affine-reconstruction block estimated model-based squared reconstruction risk of 1.372. CHECK passed.

Accuracy remains untested; the Gaussian moment model is an assumption, not supplied evidence.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
