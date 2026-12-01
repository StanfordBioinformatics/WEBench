# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 06

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 30 |
| Test runs used | 22 of 50 |
| Thinking time | 17 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It computed the mean and covariance of X_cal and built an input metric C = m m^T + 0.85 cov + 0.15 diag(cov) + 1e-3 I, which is roughly a shrunk second moment. It also built an output metric from the weights only: G = 0.5 (M^T M + L^T L) + 0.5 diag(M^T M + L^T L), plus a small ridge. It took the rank-32 SVD of G^{1/2} W C^{1/2} and submitted the 'balanced' factors U = G^{-1/2} u_r sqrt(s), V = sqrt(s) v_r C^{-1/2}, which it had already chosen before any EXECUTE run.

**Rule check (followed the rules):** The candidates came from weighted SVD using weights and calibration mean/covariance, and every network evaluation went through EXECUTE. The submission is the pre-built balanced candidate, with no refitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration mean/covariance, then build analytic low-rank candidates. Network evaluations will use EXECUTE only; I won’t fit to their outputs.

```python
# WHY: Inspect weight geometry and supplied-input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, 'min/max', float(v.min()), float(v.max()), 'norm', float(np.linalg.norm(v)))
A=np.asarray(W['W'])
X=np.asarray(W['X_cal'])
mean=X.mean(axis=0)
C=X.T@X/len(X)
cov=C-np.outer(mean,mean)
np.savez('/work/input_summary.npz', mean=mean, second_moment=C, covariance=cov)
print('W singular values:', np.linalg.svd(A,compute_uv=False))
print('input second-moment eigenvalues:',np.linalg.eigvalsh(C)[::-1])
print('input covariance eigenvalues:',np.linalg.eigvalsh(cov)[::-1])
print('M row norms:', np.linalg.norm(W['M'],axis=1))
print('L row norms:', np.linalg.norm(W['L'],axis=1))
print('bias quantiles:', np.quantile(W['b'],[0,.1,.25,.5,.75,.9,1]))
np.save('/work/cal.npy',X)
```

> **Reviewer note on this step (code): allowed.** The block computes weight statistics and input mean/covariance only, with no forward pass.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) min/max -1.10517418384552 1.1682361364364624 norm 11.40732401832165
b (128,) min/max -0.16931116580963135 0.22959235310554504 norm 0.9594079910068014
M (8, 128) min/max -0.4760398864746094 0.6229534149169922 norm 3.9179727178953794
a (8,) min/max -0.029845040291547775 0.09397333115339279 norm 0.14035908794060975
L (8, 128) min/max -0.19680388271808624 0.1391085386276245 norm 1.81656127525021
d (8,) min/max -0.0962354838848114 0.04217827320098877 norm 0.14178723710609972
D1 (128, 8) min/max -0.670118510723114 0.850183367729187 norm 8.145928320499792
e1 (128,) min/max -0.6119287610054016 0.3957492411136627 norm 2.5282739913908485
D2 (64, 128) min/max -0.6456472873687744 0.6481219530105591 norm 6.770009207937283
e2 (64,) min/max -0.09505966305732727 0.11038964241743088 norm 0.3978960405883211
X_cal (64, 64) min/max 0.0 1.0 norm 31.259685998902803
W singular values: [4.58755974 3.68351928 3.17104984 2.9355449  2.42573774 2.29187948
 2.0723847  1.98809878 1.90145301 1.85278022 1.7764612  1.76106801
 1.67330641 1.61802474 1.53549117 1.46145484 1.38498097 1.35448136
 1.33851715 1.29874757 1.24114976 1.21423654 1.14792563 1.11353642
 1.09771342 1.07478862 1.06041226 1.05249538 1.02495745 0.97653776
 0.96453544 0.91680452 0.91090657 0.89453077 0.88738869 0.85515187
 0.85302793 0.82266128 0.80367126 0.78228445 0.75089844 0.74702993
 0.7219253  0.6975236  0.68029098 0.65282526 0.6285229  0.60418645
 0.59445909 0.58194818 0.57303846 0.55229704 0.52539304 0.50969155
 0.48312217 0.46231059 0.45450577 0.4304002  0.41972867 0.39286136
 0.37304363 0.34769705 0.32217277 0.2889083 ]
input second-moment eigenvalues: [ 1.07996516e+01  7.96202344e-01  7.01200238e-01  5.11149400e-01
  3.99346655e-01  2.44703379e-01  2.27439090e-01  2.03512398e-01
  1.88278034e-01  1.49414287e-01  1.12860254e-01  1.02068352e-01
  9.30202173e-02  8.48866096e-02  7.84504857e-02  6.80253478e-02
  5.61948516e-02  5.18339491e-02  4.88190021e-02  4.32766214e-02
  3.82619578e-02  3.37246191e-02  2.95576842e-02  2.63010729e-02
  2.28221721e-02  1.94513819e-02  1.77936903e-02  1.59412930e-02
  1.43567835e-02  1.31185901e-02  1.20118590e-02  9.73609853e-03
  8.80217728e-03  7.73680271e-03  6.26714028e-03  5.65627282e-03
  5.08154216e-03  3.84124104e-03  3.75915583e-03  3.08922760e-03
  2.52477509e-03  2.09415819e-03  1.43753378e-03  1.19424037e-03
  1.10952152e-03  7.68123549e-04  6.22877393e-04  4.45140617e-04
  1.41451892e-04  1.32948260e-04  9.97458718e-05  2.34183035e-05
  9.43954934e-06  2.28928004e-06  2.07385737e-16  1.61184306e-16
  4.34775877e-17  3.27148269e-19  1.05680011e-19  9.20835255e-33
  0.00000000e+00 -1.84366959e-20 -9.91128726e-17 -1.21504174e-16]
input covariance eigenvalues: [ 8.02160765e-01  7.02643729e-01  5.13276536e-01  3.99804238e-01
  2.44760943e-01  2.28015984e-01  2.24828736e-01  1.88339043e-01
  1.70918556e-01  1.43491174e-01  1.08241548e-01  1.02020211e-01
  9.22530887e-02  8
... [1213 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build several fixed candidates using weighted SVD. The objectives use only the weights and input covariance: preserve likely input directions, emphasize directions used by the latent heads, and optionally preserve the calibration mean exactly.

```python
# WHY: Construct fixed rank-32 candidates from weight-only quadratic objectives and input summary statistics.
import numpy as np
from scipy.linalg import null_space
from pathlib import Path
S=np.load('/work/source_arrays.npz')
T=np.load('/work/input_summary.npz')
A=S['W']; M=S['M']; L=S['L']
m=T['mean']; cov=T['covariance']
out=Path('/work/candidates'); out.mkdir(exist_ok=True)
def roots(B):
    ev,Q=np.linalg.eigh((B+B.T)/2)
    ev=np.maximum(ev,1e-12)
    return (Q*np.sqrt(ev))@Q.T, (Q/np.sqrt(ev))@Q.T
def make_metric(c=.5, ratio=1.):
    Q=M.T@M+ratio*(L.T@L)
    G=c*Q+(1-c)*np.diag(np.diag(Q))
    G+=1e-5*np.trace(G)/128*np.eye(128)
    return G
def input_metric(shrink):
    return np.outer(m,m)+(1-shrink)*cov+shrink*np.diag(np.diag(cov))+1e-3*np.eye(64)
def weighted(A,C,G,r):
    Ch,Ci=roots(C); Gh,Gi=roots(G)
    u,s,v=np.linalg.svd(Gh@A@Ch,full_matrices=False)
    return (Gi@u[:,:r])*np.sqrt(s[:r]), np.sqrt(s[:r,None])*(v[:r]@Ci)
specs=[
 ('euclidean',np.eye(64),np.eye(128)),
 ('moment',input_metric(.15),np.eye(128)),
 ('diagonal',input_metric(.15),make_metric(0.,1.)),
 ('balanced',input_metric(.15),make_metric(.5,1.)),
 ('robust',input_metric(.40),make_metric(.5,1.)),
 ('correlated',input_metric(.15),make_metric(.8,1.)),
 ('variance',input_metric(.15),make_metric(.5,4.)),
 ('empirical',input_metric(0.),make_metric(.5,1.)),
]
factors={}
for name,C,G in specs:
    factors[name]=weighted(A,C,G,32)
# The ninth design preserves W times the supplied mean exactly.
q=m/np.linalg.norm(m)
B=null_space(q[None,:])
C=input_metric(.15); G=make_metric(.5,1.)
Ur,Vr=weighted(A@B,B.T@C@B,G,31)
factors['mean_exact']=(np.column_stack((A@q,Ur)),np.vstack((q,Vr@B.T)))
commonG=make_metric(.5,1.)
for name,(U,V) in factors.items():
    U=np.asarray(U,dtype=np.float64); V=np.asarray(V,dtype=np.float64)
    np.savez(out/(name+'.npz'),U=U,V=V)
    E=A-U@V
    empirical=float(np.trace(commonG@E@T['second_moment']@E.T))
    robust=float(np.trace(commonG@E@input_metric(.40)@E.T))
    print(name, 'weight residual',np.linalg.norm(E),
          'head-weighted moment residual', empirical,
          'head-weighted robust residual',robust,
          'mean residual',np.linalg.norm(E@m))
np.savez('/work/answer.npz',**dict(np.load(out/'balanced.npz')))
X=S['X_cal']
for i in range(4):
    np.save('/work/cal%d.npy'%i,X[16*i:16*(i+1)])
print('All nine candidates are built and frozen before any behavioral evaluation.')
print('Work files:',[str(p) for p in Path('/work').iterdir()])
```

> **Reviewer note on this step (code): allowed.** Weighted SVD candidates are built from the weights, the head weights M and L, and the input mean/covariance; no network is run and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
euclidean weight residual 3.6149277326007083 head-weighted moment residual 0.20504822188275815 head-weighted robust residual 0.2130473756942453 mean residual 1.0124051218094081
moment weight residual 5.536041249385162 head-weighted moment residual 0.004610508791154216 head-weighted robust residual 0.027971945048060592 mean residual 0.002800809880339005
diagonal weight residual 5.889772518640402 head-weighted moment residual 0.004122898695636313 head-weighted robust residual 0.022402133507693815 mean residual 0.0029286602965939283
balanced weight residual 5.9751876960877714 head-weighted moment residual 0.0029514404119841036 head-weighted robust residual 0.015585097032638367 mean residual 0.003345269166794182
robust weight residual 6.047002254045341 head-weighted moment residual 0.004349459705679966 head-weighted robust residual 0.014753735940756286 mean residual 0.003953981388125658
correlated weight residual 6.155767137604637 head-weighted moment residual 0.0031745824246072127 head-weighted robust residual 0.0164841324878617 mean residual 0.0034872892373620915
variance weight residual 5.995238862645412 head-weighted moment residual 0.0030194349284661955 head-weighted robust residual 0.01631585875743368 mean residual 0.0033167164032530654
empirical weight residual 5.771635240344295 head-weighted moment residual 0.0024367924933923627 head-weighted robust residual 0.01964283079333763 mean residual 0.0026958105635497566
mean_exact weight residual 6.007678926213411 head-weighted moment residual 0.003054335011721083 head-weighted robust residual 0.01622974888513363 mean residual 1.4734960743401755e-15
All nine candidates are built and frozen before any behavioral evaluation.
Work files: ['/work/cal3.npy', '/work/candidates', '/work/input_summary.npz', '/work/_public.npz', '/work/cal1.npy', '/work/cal.npy', '/work/cal0.npy', '/work/source_arrays.npz', '/work/_block.py', '/work/answer.npz', '/work/cal2.npy']

[passes left 50 of 50; replies left 88 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the source on all 64 calibration images, starting with the first 16.

```execute
{"networks":["source"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

Continuing the source measurements.

```execute
{"networks":["source"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

Measuring the third calibration batch.

```execute
{"networks":["source"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

Completing the source measurements.

```execute
{"networks":["source"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the frozen, balanced two-sided-SVD candidate.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 8: Astra

Continuing the balanced candidate’s evaluation.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra

Measuring the balanced candidate on batch three.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 10: Astra

Completing the balanced candidate’s calibration evaluation.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 11: Astra

I’ll calculate latent KL and deterministic reconstruction changes from the saved EXECUTE results. The deterministic reconstruction check is only a proxy for the stochastic grading gate.

```python
# WHY: Analyze saved EXECUTE outputs; no network is run and no candidate weights are changed.
import numpy as np
def collect(name,passes,key):
    return np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__'+key] for p in passes])
T=collect('source',range(1,5),'outputs')
Td=collect('source',range(1,5),'decoded')
C=collect('balanced',range(5,9),'outputs')
Cd=collect('balanced',range(5,9),'decoded')
X=np.load('/work/cal.npy')
def report(T,Td,C,Cd,X):
    mu,l=T[:,:8],T[:,8:]
    muc,lc=C[:,:8],C[:,8:]
    K=np.sum(np.expm1(l-lc)+(muc-mu)**2*np.exp(-lc)+lc-l,axis=1)/16
    Rt=np.sum((X-Td)**2,axis=1)
    Rc=np.sum((X-Cd)**2,axis=1)
    delta=Rc-Rt
    print('KL mean, mean95upper:', K.mean(),K.mean()+1.96*K.std(ddof=1)/len(K)**.5)
    print('KL quantiles 50,90,95,97,100:',np.quantile(K,[.5,.9,.95,.97,1]))
    print('mean/logvar RMS errors:',np.mean((muc-mu)**2)**.5,np.mean((lc-l)**2)**.5)
    print('decoded-mean MSE delta ratio, 95upper:',delta.mean()/Rt.mean(),
          (delta.mean()+1.96*delta.std(ddof=1)/len(K)**.5)/Rt.mean())
    print('source decoded-mean reconstruction MSE:',Rt.mean())
    print('mean squared decoded-mean drift:',np.mean(np.sum((Cd-Td)**2,axis=1)))
    return K
print('source mean RMS:',np.mean(T[:,:8]**2)**.5)
print('source logvar quantiles:',np.quantile(T[:,8:],[0,.1,.25,.5,.75,.9,1]))
print('BALANCED:')
K=report(T,Td,C,Cd,X)
np.savez('/work/analysis_source.npz',outputs=T,decoded=Td)
np.savez('/work/analysis_balanced.npz',outputs=C,decoded=Cd,K=K)
```

> **Reviewer note on this step (code): allowed.** The block analyzes saved EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
source mean RMS: 1.0448347811021215
source logvar quantiles: [-5.54953265 -5.29932389 -5.17908655 -5.05033459 -4.89566045 -4.76327899
 -4.33766527]
BALANCED:
KL mean, mean95upper: 0.008609240309500346 0.01023130583696423
KL quantiles 50,90,95,97,100: [0.00716063 0.01772366 0.02396917 0.02635476 0.03119124]
mean/logvar RMS errors: 0.01035206674250252 0.011982110064682477
decoded-mean MSE delta ratio, 95upper: -0.001808956485388224 0.0012689127849971015
source decoded-mean reconstruction MSE: 0.8275294610182646
mean squared decoded-mean drift: 0.0008605493500579468

[passes left 42 of 50; replies left 79 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 12: Astra

The balanced candidate has calibration mean KL 0.00861 and 95th-percentile KL 0.02397. I’ll compare the already-built candidate with stronger covariance shrinkage.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 13: Astra

Continuing the stronger-shrinkage candidate’s evaluation.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 14: Astra

Measuring its third calibration batch.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 15: Astra

Completing the stronger-shrinkage candidate’s evaluation.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 16: Astra

Next I’ll compare the fixed candidate that gives more weight to the latent heads’ linear combinations.

```execute
{"networks":["/work/candidates/correlated.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"correlated__outputs": "array of shape [16, 16]", "correlated__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 17: Astra

Continuing that candidate’s evaluation.

```execute
{"networks":["/work/candidates/correlated.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"correlated__outputs": "array of shape [16, 16]", "correlated__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 18: Astra

Measuring its third calibration batch.

```execute
{"networks":["/work/candidates/correlated.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"correlated__outputs": "array of shape [16, 16]", "correlated__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 19: Astra

Completing this comparison.

```execute
{"networks":["/work/candidates/correlated.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"correlated__outputs": "array of shape [16, 16]", "correlated__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 20: Astra

I’ll compare the three fixed candidates using their saved outputs. No weights will be updated from these measurements.

```python
# WHY: Compare frozen candidates using EXECUTE results only.
import numpy as np, json
S=np.load('/work/analysis_source.npz')
T=S['outputs']; Td=S['decoded']; X=np.load('/work/cal.npy')
Rt=np.sum((X-Td)**2,axis=1)
summary={}
for name,start in [('balanced',5),('robust',9),('correlated',13)]:
    C=np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__outputs'] for p in range(start,start+4)])
    Cd=np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__decoded'] for p in range(start,start+4)])
    K=np.sum(np.expm1(T[:,8:]-C[:,8:])+(T[:,:8]-C[:,:8])**2*np.exp(-C[:,8:])+C[:,8:]-T[:,8:],axis=1)/16
    diff=np.sum((X-Cd)**2,axis=1)-Rt
    stats=dict(K_mean=float(K.mean()),K_upper=float(K.mean()+1.96*K.std(ddof=1)/8),
        K_q95=float(np.quantile(K,.95)),K_max=float(K.max()),
        decoded_delta=float(diff.mean()/Rt.mean()),
        decoded_upper=float((diff.mean()+1.96*diff.std(ddof=1)/8)/Rt.mean()),
        mean_rms=float(np.mean((T[:,:8]-C[:,:8])**2)**.5),
        logvar_rms=float(np.mean((T[:,8:]-C[:,8:])**2)**.5))
    summary[name]=stats
    np.savez('/work/analysis_'+name+'.npz',outputs=C,decoded=Cd,K=K)
    print(name,json.dumps(stats))
with open('/work/comparison.json','w') as f: json.dump(summary,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** The block compares frozen candidates from pass results; no weights are changed.

**Test harness** (ran the program)

~~~~text
balanced {"K_mean": 0.008609240309500346, "K_upper": 0.01023130583696423, "K_q95": 0.023969169623619824, "K_max": 0.03119123863331552, "decoded_delta": -0.001808956485388224, "decoded_upper": 0.0012689127849971015, "mean_rms": 0.01035206674250252, "logvar_rms": 0.011982110064682477}
robust {"K_mean": 0.012088530446256138, "K_upper": 0.014702062438021628, "K_q95": 0.026884973906302994, "K_max": 0.06148845635714317, "decoded_delta": -0.001517444042071183, "decoded_upper": 0.0026082629475964823, "mean_rms": 0.01234668504913645, "logvar_rms": 0.014741628297819423}
correlated {"K_mean": 0.009895355728002682, "K_upper": 0.011652377130368076, "K_q95": 0.024414711185283187, "K_max": 0.03501146491887214, "decoded_delta": -0.0016954476863082987, "decoded_upper": 0.001780278431226208, "mean_rms": 0.01108948500788165, "logvar_rms": 0.010821854804277782}

[passes left 34 of 50; replies left 70 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 21: Astra

The balanced candidate remains the default. I’ll also test it and the stronger-shrinkage candidate on a fixed one-pixel-level perturbation of 32 calibration images. This is a stability check, not a hidden-test estimate.

```python
# WHY: Create fixed perturbed inputs for EXECUTE, without running a network or changing any weights.
import numpy as np
X=np.load('/work/cal.npy')
rng=np.random.default_rng(202605)
levels=np.rint(16*X[::2]).astype(np.int64)
jitter=rng.choice([-1,1],size=levels.shape)
jitter[:,np.all(X==0,axis=0)]=0
Z=np.clip(levels+jitter,0,16).astype(np.float64)/16
np.save('/work/stress.npy',Z)
np.save('/work/stress0.npy',Z[:16])
np.save('/work/stress1.npy',Z[16:])
print('Stress inputs:',Z.shape,'mean squared perturbation:',np.mean(np.sum((Z-X[::2])**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** The block only creates perturbed inputs to run later through EXECUTE.

**Test harness** (ran the program)

~~~~text
Stress inputs: (32, 64) mean squared perturbation: 0.1593017578125

[passes left 34 of 50; replies left 69 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 22: Astra

Measuring the source on the first stress batch.

```execute
{"networks":["source"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 23: Astra

Measuring the source on the second stress batch.

```execute
{"networks":["source"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 24: Astra

Measuring the balanced candidate on the first stress batch.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 25: Astra

Completing the balanced candidate’s stress check.

```execute
{"networks":["/work/candidates/balanced.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"balanced__outputs": "array of shape [16, 16]", "balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 26: Astra

Measuring the stronger-shrinkage candidate on the first stress batch.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 27: Astra

Completing the stronger-shrinkage candidate’s stress check.

```execute
{"networks":["/work/candidates/robust.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"robust__outputs": "array of shape [16, 16]", "robust__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 28: Astra

I’ll summarize the stress-test outputs and verify that the answer still contains the original balanced factors.

```python
# WHY: Analyze saved stress-test results and inspect the existing submission; no network execution or fitting.
import numpy as np
X=np.load('/work/stress.npy')
def get(name,passes,key):
    return np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__'+key] for p in passes])
T=get('source',[17,18],'outputs')
Td=get('source',[17,18],'decoded')
Rt=np.sum((X-Td)**2,axis=1)
for name,passes in [('balanced',[19,20]),('robust',[21,22])]:
    C=get(name,passes,'outputs'); Cd=get(name,passes,'decoded')
    K=np.sum(np.expm1(T[:,8:]-C[:,8:])+(C[:,:8]-T[:,:8])**2*np.exp(-C[:,8:])+C[:,8:]-T[:,8:],axis=1)/16
    delta=np.sum((X-Cd)**2,axis=1)-Rt
    print(name)
    print('stress KL mean,95th percentile,max:',K.mean(),np.quantile(K,.95),K.max())
    print('stress decoded-mean reconstruction change:',
          delta.mean()/Rt.mean(),
          '95% upper:',(delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(K)))/Rt.mean())
P=np.load('/work/answer.npz')
B=np.load('/work/candidates/balanced.npz')
print('Answer identical to original balanced candidate:',all(np.array_equal(P[k],B[k]) for k in ['U','V']))
for k in P.files:
    print(k, P[k].shape, P[k].dtype, 'finite',np.isfinite(P[k]).all(),'max abs',np.abs(P[k]).max())
print('Product numerical rank:', np.linalg.matrix_rank(P['U']@P['V']))
```

> **Reviewer note on this step (code): allowed.** The block analyzes stress pass results and checks the rank of the submitted product; no execution or fitting.

**Test harness** (ran the program)

~~~~text
balanced
stress KL mean,95th percentile,max: 0.016795616266089983 0.03997894117879978 0.04416596864718997
stress decoded-mean reconstruction change: -0.002849238726080875 95% upper: 0.0025378663246119785
robust
stress KL mean,95th percentile,max: 0.020552243970790522 0.04800015409861806 0.06882336472629347
stress decoded-mean reconstruction change: -0.003118273787550383 95% upper: 0.004494150848555738
Answer identical to original balanced candidate: True
U (128, 32) float64 finite True max abs 0.6772204963632974
V (32, 64) float64 finite True max abs 3.6394202434358123
Product numerical rank: 32

[passes left 28 of 50; replies left 62 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 29: Astra

The balanced factors are finite and have rank 32. Calibration and perturbation checks show small latent distortion; the hidden stochastic reconstruction gate remains unmeasured. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 28 of 50; replies left 61 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 30: Astra

Submitting the fixed rank-32 covariance/head-weighted SVD factors.

Passes 1–8 measured calibration KL mean **0.00861**, 95th percentile **0.02397**, and deterministic reconstruction change **−0.181%**. These suggest small distortion, but do not certify the hidden stochastic reconstruction gate.

Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
