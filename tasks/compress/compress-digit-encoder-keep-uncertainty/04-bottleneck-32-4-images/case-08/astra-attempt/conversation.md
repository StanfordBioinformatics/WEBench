# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 4 images), case 08

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 25 |
| Test runs used | 12 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used a two-sided weighted SVD of W, with U = G^{-1/2} u_k s^{1/2} and V = s^{1/2} v_k C^{-1/2}. The input metric C was the calibration mean outer product plus 0.2 times the 4-image covariance plus a large, trace-scaled decoder term D2 P D2^T, where P is a polynomial (arc-cosine-like) kernel on the D1 rows. The output metric G was the head sensitivity M^T M + (8/e^6) L^T L, multiplied entry by entry with an arcsine gate-coincidence kernel built from W C W^T + b b^T; the 'polynomial_geometry' factors were submitted.

**Rule check (followed the rules):** All candidates are weighted SVDs built from weights and calibration summary statistics. Network outputs were obtained only through EXECUTE, and the final choice was a selection among existing candidates.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build weight-only low-rank approximations. I’ll use EXECUTE for any network evaluation.
```python
# WHY: Inspect the supplied arrays and weight-only spectra without running the encoder.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = {k: np.array(v, copy=True) for k, v in W.items()}
np.savez('/work/source_arrays.npz', **A)
for k, v in A.items():
    print(k, v.shape, 'range', (v.min(), v.max()), 'norm', np.linalg.norm(v))
s = np.linalg.svd(A['W'], compute_uv=False)
print('W singular values:', s)
print('W squared tail fraction at rank 32:', np.sum(s[32:]**2)/np.sum(s**2))
print('Bias percentiles:', np.percentile(A['b'], [0,10,25,50,75,90,100]))
print('Calibration mean image:', A['X_cal'].mean(axis=0).reshape(8,8))
np.save('/work/cal.npy', A['X_cal'])
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, an SVD and the calibration mean image are computed; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) range (np.float64(-0.9206348657608032), np.float64(0.831254780292511)) norm 11.2939489079432
b (128,) range (np.float64(-0.207916259765625), np.float64(0.20040670037269592)) norm 0.9844831387006541
M (8, 128) range (np.float64(-0.5818775296211243), np.float64(0.6799006462097168)) norm 4.111654650310293
a (8,) range (np.float64(-0.10428601503372192), np.float64(0.08002257347106934)) norm 0.1860941620992838
L (8, 128) range (np.float64(-0.19854162633419037), np.float64(0.14387883245944977)) norm 1.7961623118654169
d (8,) range (np.float64(-0.11254993081092834), np.float64(0.056433867663145065)) norm 0.1951501729534922
D1 (128, 8) range (np.float64(-0.7431387901306152), np.float64(0.6632122993469238)) norm 8.043546220371223
e1 (128,) range (np.float64(-0.418020635843277), np.float64(0.3942146897315979)) norm 2.4940142734327915
D2 (64, 128) range (np.float64(-0.5444682836532593), np.float64(0.44588857889175415)) norm 6.638467647593906
e2 (64,) range (np.float64(-0.07758448272943497), np.float64(0.10474980622529984)) norm 0.38674464915106116
X_cal (4, 64) range (np.float64(0.0), np.float64(1.0)) norm 7.784700540162095
W singular values: [4.29127467 3.23382475 3.10746542 2.79345141 2.5403106  2.3035087
 2.27601038 2.12530493 1.97648557 1.91179398 1.73784157 1.71895193
 1.67029492 1.61966004 1.56932343 1.53589463 1.50937909 1.46084221
 1.41829985 1.34368435 1.24059492 1.2164161  1.19481236 1.15948811
 1.14795647 1.10371188 1.09202027 1.06545557 1.04382331 0.99801838
 0.95523302 0.94023898 0.9296799  0.90499205 0.87501603 0.86109655
 0.84077999 0.8096959  0.78607778 0.77836753 0.76179042 0.74058776
 0.71205094 0.69402479 0.68394016 0.66298954 0.65132681 0.61140894
 0.60599707 0.58369815 0.55930534 0.55602528 0.52751538 0.52555458
 0.50466339 0.4932636  0.47504298 0.44392435 0.41740321 0.37643664
 0.37344677 0.3710397  0.35142215 0.32552651]
W squared tail fraction at rank 32: 0.1036999295340011
Bias percentiles: [-0.20791626 -0.10851939 -0.05575046  0.01420179  0.06699884  0.12169086
  0.2004067 ]
Calibration mean image: [[0.       0.       0.21875  0.46875  0.890625 0.421875 0.21875  0.      ]
 [0.       0.0625   0.53125  0.6875   0.53125  0.25     0.125    0.09375 ]
 [0.       0.140625 0.734375 0.453125 0.21875  0.5625   0.328125 0.09375 ]
 [0.       0.234375 0.84375  0.859375 0.59375  0.515625 0.34375  0.015625]
 [0.       0.140625 0.6875   0.734375 0.59375  0.515625 0.171875 0.      ]
 [0.       0.       0.28125  0.34375  0.671875 0.859375 0.046875 0.      ]
 [0.       0.       0.34375  0.625    0.75     0.578125 0.25     0.      ]
 [0.       0.       0.15625  0.609375 0.65625  0.40625  0.109375 0.      ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect decoder-derived pixel metrics and the encoder heads’ weight geometry. These are weight products and data summaries, not network evaluations.
```python
# WHY: Measure weight-only input/output metrics to design a generalized low-rank approximation.
import numpy as np
z = np.load('/work/source_arrays.npz')
A, M, L, D1, D2, X = [z[k] for k in ['W','M','L','D1','D2','X_cal']]
mu = X.mean(axis=0)
cov = (X-mu).T @ (X-mu) / (len(X)-1)
print('Calibration mean-square, covariance trace:', mu@mu, np.trace(cov))
print('M row norms:', np.linalg.norm(M, axis=1))
print('L row norms:', np.linalg.norm(L, axis=1))
print('D2 pixel row norms:', np.round(np.linalg.norm(D2, axis=1).reshape(8,8),3))
print('W pixel column norms:', np.round(np.linalg.norm(A, axis=0).reshape(8,8),3))
for name, C in [('decoder_gram', D2@D2.T),
                ('decoder_product_gram', (D2@D1)@(D2@D1).T),
                ('cal_cov',cov)]:
    s=np.linalg.eigvalsh(C)[::-1]
    print(name, 'trace',np.trace(C), 'eigenvalues',np.round(s,5))
    print('cumulative fractions at 8,16,24,32,40:',np.cumsum(s)[[7,15,23,31,39]]/s.sum())
H=np.concatenate([M,L],axis=0)
G=H.T@H
G+=np.diag(np.diag(G))
print('Head metric eigenvalue range:',np.linalg.eigvalsh(G)[[0,-1]])
# Ordinary SVD provides a simple weight-only baseline.
u,s,v=np.linalg.svd(A,full_matrices=False)
np.savez('/work/baseline.npz',U=u[:,:32]*np.sqrt(s[:32]),V=np.sqrt(s[:32,None])*v[:32])
```

> **Reviewer note on this step (code): allowed.** Uses weight products, data covariance and a plain SVD baseline; no forward pass.

**Test harness** (ran the program)

~~~~text
Calibration mean-square, covariance trace: 11.4423828125 4.944010416666666
M row norms: [1.39278765 1.57746558 1.33220214 1.1302582  1.31741987 1.51975973
 1.7220664  1.5538421 ]
L row norms: [0.6258451  0.62799603 0.65928921 0.63310146 0.57741551 0.66761915
 0.60000062 0.68230014]
D2 pixel row norms: [[0.118 0.366 0.788 0.709 1.072 1.002 0.863 0.468]
 [0.195 0.808 0.937 0.926 1.067 0.915 0.942 0.397]
 [0.157 0.906 1.121 1.041 1.111 0.92  0.865 0.263]
 [0.163 0.735 0.895 1.225 1.187 0.869 0.797 0.197]
 [0.211 0.837 1.157 1.109 1.119 1.001 0.81  0.267]
 [0.269 0.805 1.033 0.909 1.032 1.172 0.811 0.328]
 [0.22  0.656 1.16  0.99  1.019 1.144 0.764 0.477]
 [0.201 0.378 0.802 0.947 0.868 0.833 0.809 0.737]]
W pixel column norms: [[0.892 1.375 1.195 1.008 0.959 1.26  1.301 1.496]
 [2.142 1.124 0.981 1.011 1.016 1.124 1.095 1.627]
 [2.798 1.175 1.278 1.176 1.217 1.275 1.166 1.708]
 [0.821 1.265 1.203 1.254 1.139 1.405 1.485 3.075]
 [0.77  1.08  1.241 1.099 1.202 1.253 1.563 0.771]
 [1.75  1.22  1.246 1.412 1.273 1.263 1.16  1.514]
 [3.398 1.247 1.245 1.151 1.233 1.235 1.23  1.785]
 [0.848 1.489 1.155 0.898 1.011 1.131 1.573 1.754]]
decoder_gram trace 44.069252708150984 eigenvalues [4.15315e+00 3.81495e+00 2.86102e+00 2.38782e+00 2.30156e+00 2.01121e+00
 1.80192e+00 1.71706e+00 1.63176e+00 1.44832e+00 1.42285e+00 1.19447e+00
 1.15130e+00 1.08361e+00 1.06897e+00 9.94750e-01 9.05630e-01 8.26280e-01
 8.08600e-01 7.39900e-01 6.78720e-01 6.48330e-01 5.90260e-01 5.80560e-01
 5.24780e-01 4.92330e-01 4.84510e-01 4.41030e-01 4.18380e-01 3.99630e-01
 3.64490e-01 3.51030e-01 3.41510e-01 3.13290e-01 2.74440e-01 2.69270e-01
 2.49650e-01 2.42170e-01 2.23650e-01 2.04790e-01 1.98580e-01 1.73380e-01
 1.51400e-01 1.38800e-01 1.20920e-01 1.15760e-01 1.14310e-01 9.83700e-02
 7.84300e-02 7.48700e-02 5.67200e-02 5.33800e-02 4.71700e-02 4.65100e-02
 4.19400e-02 3.10000e-02 2.66800e-02 2.30300e-02 1.89500e-02 1.38200e-02
 1.09600e-02 7.90000e-03 5.64000e-03 2.75000e-03]
cumulative fractions at 8,16,24,32,40: [0.47762745 0.7044532  0.83557139 0.91445143 0.96252967]
decoder_product_gram trace 12.97127043800401 eigenvalues [ 3.07638  2.17116  1.71997  1.65369  1.43703  1.3449   0.98695  0.58119
  0.       0.       0.       0.       0.       0.       0.       0.
  0.       0.       0.       0.       0.       0.       0.       0.
  0.       0.       0.       0.       0.       0.       0.       0.
  0.       0.       0.       0.      -0.      -0.      -0.      -0.
 -0.      -0.      -0.      -0.      -0.      -0.      -0.      -0.
 -0.      -0.      -0.      -0.      -0.      -0.      -0.      -0.
 -0.      -0.      -0.      -0.      -0.      -0.      -0.      -0.     ]
cumulative fractions at 8,16,24,32,40: [1. 1. 1. 1. 1.]
cal_cov trace 4.944010416666666 eigenvalues [ 2.27924  1.61942  1.04536  0.       0.       0.       0.       0.
  0.       0.       0.       0.       0.       0.       0.       0.
  0.       0.       0.       0.       0.       0.       0.       0.
  0.       0.  
... [517 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll build two generalized SVD designs: one weighted by calibration and decoder pixel geometry, and one that also accounts for both encoder heads.
```python
# WHY: Construct rank-32 candidates by minimizing explicit weight-product errors, not behavioral errors.
import numpy as np
z=np.load('/work/source_arrays.npz')
A,M,L,D2,X=[z[k] for k in ['W','M','L','D2','X_cal']]
mu=X.mean(0)
S=(X-mu).T@(X-mu)/(len(X)-1)
B=D2@D2.T
C=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*B/np.trace(B)
C+=0.005*np.trace(S)/64*np.eye(64)
H=np.vstack((M,L))
G=H.T@H
G=G+np.diag(np.diag(G))
def roots(T):
    s,Q=np.linalg.eigh(T)
    return (Q*np.sqrt(s))@Q.T,(Q/np.sqrt(s))@Q.T
Cs,Ci=roots(C)
for name,P in [('input_metric',np.eye(128)),('head_metric',G)]:
    Ps,Pi=roots(P)
    u,s,v=np.linalg.svd(Ps@A@Cs,full_matrices=False)
    U=(Pi@u[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*v[:32])@Ci
    np.savez('/work/'+name+'.npz',U=U.astype(np.float64),V=V.astype(np.float64))
    print(name, 'metric tail fraction',np.sum(s[32:]**2)/np.sum(s**2),
          'factor max',max(abs(U).max(),abs(V).max()))
np.savez('/work/design_metrics.npz',C=C,G=G)
for name in ['baseline','input_metric','head_metric']:
    t=np.load('/work/'+name+'.npz')
    E=A-t['U']@t['V']
    print(name,'weight residual',np.linalg.norm(E),
          'input metric residual',np.linalg.norm(E@Cs),
          'joint metric residual',np.linalg.norm(roots(G)[0]@E@Cs))
```

> **Reviewer note on this step (code): allowed.** Weighted SVD whose metrics come from weights and data mean/covariance only.

**Test harness** (ran the program)

~~~~text
input_metric metric tail fraction 0.007608836145680986 factor max 1.9559833100824973
head_metric metric tail fraction 0.0016171985741142989 factor max 2.981567731299749
baseline weight residual 3.636930896857139 input metric residual 1.6502481961168942 joint metric residual 0.7935546981528907
input_metric weight residual 5.154061413478734 input metric residual 0.5120399734466619 joint metric residual 0.26840996178488424
head_metric weight residual 5.338842273259782 input metric residual 0.5681734198514934 joint metric residual 0.18760055145389234

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

I’ll compare the three fixed designs on the four supplied calibration images using EXECUTE.
```execute
{"networks":["source","/work/baseline.npz","/work/input_metric.npz","/work/head_metric.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__hidden": "array of shape [4, 128]", "source__decoded": "array of shape [4, 64]", "baseline__mean": "array of shape [4, 8]", "baseline__logvar": "array of shape [4, 8]", "baseline__hidden": "array of shape [4, 128]", "baseline__decoded": "array of shape [4, 64]", "input_metric__mean": "array of shape [4, 8]", "input_metric__logvar": "array of shape [4, 8]", "input_metric__hidden": "array of shape [4, 128]", "input_metric__decoded": "array of shape [4, 64]", "head_metric__mean": "array of shape [4, 8]", "head_metric__logvar": "array of shape [4, 8]", "head_metric__hidden": "array of shape [4, 128]", "head_metric__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compute latent KL and deterministic reconstruction differences from Pass 1. These four images cannot establish the hidden-test gates.
```python
# WHY: Analyze only EXECUTE-returned network outputs; do not run any network or fit weights.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Result keys:',p.files)
X=np.load('/work/cal.npy')
mt,lt=p['source__mean'],p['source__logvar']
print('Source logvars:',np.round(lt,3))
rt=np.sum((X-p['source__decoded'])**2,axis=1)
print('Source deterministic reconstruction errors:',rt)
for name in ['baseline','input_metric','head_metric']:
    m,l=p[name+'__mean'],p[name+'__logvar']
    K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
    r=np.sum((X-p[name+'__decoded'])**2,axis=1)
    print(name,'K:',K,'mean',K.mean(),
          'deterministic reconstruction difference',r-rt,
          'relative mean difference',(r-rt).mean()/rt.mean())
    print('mean output RMS',np.sqrt(np.mean((m-mt)**2)),
          'logvar output RMS',np.sqrt(np.mean((l-lt)**2)),
          'hidden RMS',np.sqrt(np.mean((p[name+'__hidden']-p['source__hidden'])**2)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
Result keys: ['source__mean', 'source__logvar', 'source__hidden', 'source__decoded', 'baseline__mean', 'baseline__logvar', 'baseline__hidden', 'baseline__decoded', 'input_metric__mean', 'input_metric__logvar', 'input_metric__hidden', 'input_metric__decoded', 'head_metric__mean', 'head_metric__logvar', 'head_metric__hidden', 'head_metric__decoded']
Source logvars: [[-5.363 -4.992 -5.1   -5.36  -5.343 -5.193 -4.633 -5.327]
 [-5.011 -4.715 -5.262 -5.347 -5.387 -5.05  -4.672 -5.125]
 [-5.064 -4.605 -4.913 -5.161 -5.187 -4.818 -4.683 -4.977]
 [-4.824 -4.733 -5.051 -5.277 -4.72  -5.043 -4.412 -4.957]]
Source deterministic reconstruction errors: [0.69861979 0.85161461 1.97521805 1.42393835]
baseline K: [0.73674377 0.31936198 0.32545359 1.75459803] mean 0.7840393435259457 deterministic reconstruction difference [ 0.06681359  0.06039649  0.01573546 -0.02678291] relative mean difference 0.023470085705954682
mean output RMS 0.10953176824956262 logvar output RMS 0.18364663920932991 hidden RMS 0.10485335911633377
input_metric K: [0.00549272 0.00188005 0.00979721 0.00188826] mean 0.0047645572964399585 deterministic reconstruction difference [-0.00208285  0.00182899 -0.00833267 -0.00449267] relative mean difference -0.002642588972846415
mean output RMS 0.00813008923120673 logvar output RMS 0.005383634536832178 hidden RMS 0.006031495803390833
head_metric K: [0.0038802  0.00095863 0.00361486 0.00069843] mean 0.002288027564442255 deterministic reconstruction difference [-0.00079027 -0.00115471 -0.00383939 -0.00601482] relative mean difference -0.0023839704495185964
mean output RMS 0.005434683480319298 logvar output RMS 0.006960571262666588 hidden RMS 0.007855850251143595

[passes left 49 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

I’ll add fixed weight-only designs using the task’s worst-case local KL sensitivities, correlations between weight-row directions, and a decoder-chain pixel metric. None of these objectives uses Pass 1 outputs.
```python
# WHY: Build analytically specified weight-only alternatives; no outputs or activations enter these objectives.
import numpy as np
z=np.load('/work/source_arrays.npz')
A,b,M,L,D1,D2,X=[z[k] for k in ['W','b','M','L','D1','D2','X_cal']]
old=np.load('/work/design_metrics.npz')
C=old['C']
mu=X.mean(0)
S=(X-mu).T@(X-mu)/(len(X)-1)
B=(D2*np.sum(D1**2,axis=1))@D2.T
T=(D2@D1)@(D2@D1).T
Cchain=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*(0.5*B/np.trace(B)+0.5*T/np.trace(T))
Cchain+=0.005*np.trace(S)/64*np.eye(64)
# Relative local-KL sensitivities: mean <= exp(6), logvar derivative <= 4.
F=M.T@M+(8/np.exp(6))*L.T@L
Gind=F+np.diag(np.diag(F))
def correlated_metric(Cin):
    Q=A@Cin@A.T+np.outer(b,b)
    r=np.sqrt(np.diag(Q))
    cosine=np.clip(Q/np.outer(r,r),-1,1)
    kernel=1+(2/np.pi)*np.arcsin(cosine)
    G=F*kernel
    return G+1e-7*np.trace(G)/128*np.eye(128)
def roots(T):
    s,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(s))@Q.T,(Q/np.sqrt(s))@Q.T
designs=[
    ('robust_head',C,Gind),
    ('correlated_head',C,correlated_metric(C)),
    ('decoder_chain',Cchain,correlated_metric(Cchain))
]
for name,Ci,Gi in designs:
    cr,cinv=roots(Ci)
    gr,ginv=roots(Gi)
    u,s,v=np.linalg.svd(gr@A@cr,full_matrices=False)
    U=(ginv@u[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*v[:32])@cinv
    np.savez('/work/'+name+'.npz',U=U,V=V)
    np.savez('/work/'+name+'_metric.npz',C=Ci,G=Gi)
    print(name,'weighted tail fraction',np.sum(s[32:]**2)/np.sum(s**2),
          'weight residual',np.linalg.norm(A-U@V),
          'metric condition',np.linalg.cond(Gi))
```

> **Reviewer note on this step (code): allowed.** The metric is built from weights and the input second-moment matrix, not from activations of specific inputs or pass results.

**Test harness** (ran the program)

~~~~text
robust_head weighted tail fraction 0.0013247353545066747 weight residual 5.4263948243526015 metric condition 317.78313756824724
correlated_head weighted tail fraction 0.0007141640411815348 weight residual 5.555220871698245 metric condition 1118.1922885571491
decoder_chain weighted tail fraction 0.00026543053855440706 weight residual 5.821315023715891 metric condition 1081.1184470811493

[passes left 49 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the three additional fixed designs on the calibration images.
```execute
{"networks":["source","/work/robust_head.npz","/work/correlated_head.npz","/work/decoder_chain.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "robust_head__mean": "array of shape [4, 8]", "robust_head__logvar": "array of shape [4, 8]", "robust_head__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 8: Astra

I’ll build one final weight-only alternative using second-degree decoder-row features. I’ll also prepare half-pixel translations as diagnostics; they will not be used to fit weights.
```python
# WHY: Build a fixed polynomial weight-geometry design, and prepare input-only diagnostic transformations.
import numpy as np
from scipy.ndimage import shift
z=np.load('/work/source_arrays.npz')
A,b,M,L,D1,D2,X=[z[k] for k in ['W','b','M','L','D1','D2','X_cal']]
mu=X.mean(0)
S=(X-mu).T@(X-mu)/3
Q=D1@D1.T
n=np.sqrt(np.diag(Q))
R=np.clip(Q/np.outer(n,n),-1,1)
# A PSD polynomial kernel on decoder weight rows, with no network execution.
P=Q+(np.outer(n,n)/np.pi)*(R**2+R**4/12)
CP=D2@P@D2.T
CB=(D2*np.diag(Q))@D2.T
C=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*(0.75*CP/np.trace(CP)+0.25*CB/np.trace(CB))
C+=0.005*np.trace(S)/64*np.eye(64)
F=M.T@M+(8/np.exp(6))*L.T@L
Qe=A@C@A.T+np.outer(b,b)
ne=np.sqrt(np.diag(Qe))
G=F*(1+(2/np.pi)*np.arcsin(np.clip(Qe/np.outer(ne,ne),-1,1)))
G+=1e-7*np.trace(G)/128*np.eye(128)
def roots(T):
    v,q=np.linalg.eigh((T+T.T)/2)
    return (q*np.sqrt(v))@q.T,(q/np.sqrt(v))@q.T
cs,ci=roots(C);gs,gi=roots(G)
u,s,v=np.linalg.svd(gs@A@cs,full_matrices=False)
np.savez('/work/polynomial_geometry.npz',
         U=(gi@u[:,:32])*np.sqrt(s[:32]),
         V=(np.sqrt(s[:32])[:,None]*v[:32])@ci)
np.savez('/work/polynomial_geometry_metric.npz',C=C,G=G)
print('Polynomial geometry metric tail fraction:',np.sum(s[32:]**2)/np.sum(s**2))
for j,delta in enumerate([(0,-.5),(0,.5),(-.5,0),(.5,0)]):
    Y=np.array([shift(x.reshape(8,8),delta,order=1,mode='constant',cval=0).reshape(64) for x in X])
    np.save(f'/work/translated_{j}.npy',Y)
print('Saved four diagnostic batches, four images each.')
```

> **Reviewer note on this step (code): allowed.** Builds a weight-only weighted SVD and shifted input images; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Polynomial geometry metric tail fraction: 0.00022230722902174174
Saved four diagnostic batches, four images each.

[passes left 48 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

I’ll summarize Pass 2 and compare the fixed candidates under each declared weight metric.
```python
# WHY: Analyze stored EXECUTE results and predeclared weight objectives; no fitting or network execution.
import numpy as np
p=np.load('/work/pass_2.npz')
X=np.load('/work/cal.npy')
mt,lt=p['source__mean'],p['source__logvar']
rt=np.sum((X-p['source__decoded'])**2,axis=1)
for name in ['robust_head','correlated_head','decoder_chain']:
    m,l=p[name+'__mean'],p[name+'__logvar']
    K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
    r=np.sum((X-p[name+'__decoded'])**2,axis=1)
    print(name,'K',K,'mean',K.mean(),'relative deterministic reconstruction difference',(r-rt).sum()/rt.sum())
A=np.load('/work/source_arrays.npz')['W']
names=['baseline','input_metric','head_metric','robust_head','correlated_head','decoder_chain','polynomial_geometry']
metricfiles=['design_metrics','robust_head_metric','correlated_head_metric','decoder_chain_metric','polynomial_geometry_metric']
for mf in metricfiles:
    f=np.load('/work/'+mf+'.npz')
    C,G=f['C'],f['G']
    errors=[]
    for name in names:
        t=np.load('/work/'+name+'.npz')
        E=A-t['U']@t['V']
        errors.append(np.sqrt(max(0,np.einsum('ij,ij->',E,G@E@C))))
    print(mf,dict(zip(names,np.round(errors,6))))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results and weight-residual metrics for existing candidates.

**Test harness** (ran the program)

~~~~text
robust_head K [0.0041793  0.00040747 0.00390953 0.00050463] mean 0.002250229527977793 relative deterministic reconstruction difference -0.0018108178582581043
correlated_head K [0.00190081 0.00027794 0.00219805 0.00022216] mean 0.0011497414271645773 relative deterministic reconstruction difference -0.0014950112787828177
decoder_chain K [0.0007464  0.00018162 0.00103335 0.00030455] mean 0.0005664783053495603 relative deterministic reconstruction difference -0.0017881552453188271
design_metrics {'baseline': np.float64(0.793555), 'input_metric': np.float64(0.26841), 'head_metric': np.float64(0.187601), 'robust_head': np.float64(0.196921), 'correlated_head': np.float64(0.206314), 'decoder_chain': np.float64(0.219548), 'polynomial_geometry': np.float64(0.229706)}
robust_head_metric {'baseline': np.float64(0.67362), 'input_metric': np.float64(0.24226), 'head_metric': np.float64(0.158165), 'robust_head': np.float64(0.153127), 'correlated_head': np.float64(0.165284), 'decoder_chain': np.float64(0.176013), 'polynomial_geometry': np.float64(0.182629)}
correlated_head_metric {'baseline': np.float64(0.645592), 'input_metric': np.float64(0.234825), 'head_metric': np.float64(0.143885), 'robust_head': np.float64(0.140226), 'correlated_head': np.float64(0.123239), 'decoder_chain': np.float64(0.133044), 'polynomial_geometry': np.float64(0.138564)}
decoder_chain_metric {'baseline': np.float64(0.631198), 'input_metric': np.float64(0.214556), 'head_metric': np.float64(0.129381), 'robust_head': np.float64(0.125377), 'correlated_head': np.float64(0.112151), 'decoder_chain': np.float64(0.083952), 'polynomial_geometry': np.float64(0.089533)}
polynomial_geometry_metric {'baseline': np.float64(0.627012), 'input_metric': np.float64(0.20759), 'head_metric': np.float64(0.126557), 'robust_head': np.float64(0.121357), 'correlated_head': np.float64(0.109783), 'decoder_chain': np.float64(0.083328), 'polynomial_geometry': np.float64(0.076253)}

[passes left 48 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

I’ll compare the three correlation-aware designs on the original calibration images.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 80 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 11: Astra

I’ll test the same fixed designs on half-pixel left translations.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/translated_0.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 79 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 12: Astra

I’ll test half-pixel right translations.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/translated_1.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

I’ll test half-pixel upward translations.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/translated_2.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Astra

I’ll complete the translation diagnostics with half-pixel downward shifts.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/translated_3.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 76 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 15: Astra

I’ll summarize latent KL and deterministic reconstruction differences for these fixed candidates. The translated inputs are diagnostics, not independent test images.
```python
# WHY: Compare existing candidates using saved EXECUTE results only.
import numpy as np
names=['correlated_head','decoder_chain','polynomial_geometry']
ks={n:[] for n in names};ds={n:[] for n in names};rs=[]
for i in range(3,8):
    p=np.load(f'/work/pass_{i}.npz')
    X=np.load('/work/cal.npy' if i==3 else f'/work/translated_{i-4}.npy')
    mt,lt=p['source__mean'],p['source__logvar']
    rt=np.sum((X-p['source__decoded'])**2,axis=1)
    rs.append(rt)
    print('Pass',i,'source deterministic errors',np.round(rt,4))
    for name in names:
        m,l=p[name+'__mean'],p[name+'__logvar']
        K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
        dr=np.sum((X-p[name+'__decoded'])**2,axis=1)-rt
        ks[name].append(K);ds[name].append(dr)
        print(name,'K',np.round(K,6),'relative mean deterministic delta',dr.sum()/rt.sum())
for name in names:
    k=np.concatenate(ks[name][1:]);d=np.concatenate(ds[name][1:]);r=np.concatenate(rs[1:])
    print('Translations summary',name,'mean K',k.mean(),'max K',k.max(),
          'relative deterministic delta',d.sum()/r.sum())
```

> **Reviewer note on this step (code): allowed.** Analysis of EXECUTE results only.

**Test harness** (ran the program)

~~~~text
Pass 3 source deterministic errors [0.6986 0.8516 1.9752 1.4239]
correlated_head K [0.001901 0.000278 0.002198 0.000222] relative mean deterministic delta -0.0014950112787828177
decoder_chain K [0.000746 0.000182 0.001033 0.000305] relative mean deterministic delta -0.0017881552453188271
polynomial_geometry K [0.00084  0.000178 0.000912 0.000469] relative mean deterministic delta -0.0016793048559016362
Pass 4 source deterministic errors [1.2093 1.6567 1.6753 0.8508]
correlated_head K [0.042702 0.023568 0.023268 0.005614] relative mean deterministic delta -0.010491473672233432
decoder_chain K [0.025717 0.028586 0.025293 0.007543] relative mean deterministic delta -0.009611294511928251
polynomial_geometry K [0.021303 0.037878 0.011911 0.001242] relative mean deterministic delta -0.008519390890004953
Pass 5 source deterministic errors [2.4151 1.903  2.2076 2.3186]
correlated_head K [0.024102 0.006345 0.020802 0.009291] relative mean deterministic delta 0.0033278774400151215
decoder_chain K [0.031261 0.003012 0.02588  0.007614] relative mean deterministic delta -0.0015472793216365446
polynomial_geometry K [0.040658 0.009579 0.019665 0.005554] relative mean deterministic delta -0.0013147977558499208
Pass 6 source deterministic errors [2.122  3.172  2.2796 2.1084]
correlated_head K [0.014874 0.018988 0.017831 0.011801] relative mean deterministic delta -0.0009042178691003385
decoder_chain K [0.014484 0.022198 0.011369 0.016088] relative mean deterministic delta -0.001199940830659458
polynomial_geometry K [0.014815 0.015121 0.028574 0.019177] relative mean deterministic delta -0.0013961870189903804
Pass 7 source deterministic errors [1.574  2.4404 1.5421 1.573 ]
correlated_head K [0.021335 0.032004 0.043404 0.012561] relative mean deterministic delta 0.0007402464041579046
decoder_chain K [0.022166 0.030795 0.036851 0.015854] relative mean deterministic delta -0.003205788961839466
polynomial_geometry K [0.030905 0.020992 0.030834 0.006327] relative mean deterministic delta 0.002061690098244018
Translations summary correlated_head mean K 0.020530584269604555 max K 0.04340433894861845 relative deterministic delta -0.000986095020742978
Translations summary decoder_chain mean K 0.020294524465850745 max K 0.03685143574306571 relative deterministic delta -0.003220301268448252
Translations summary polynomial_geometry mean K 0.01965858699341909 max K 0.04065829238145541 relative deterministic delta -0.0018160834275509768

[passes left 43 of 50; replies left 75 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 16: Astra

The fixed designs stayed close on the translations. I’ll make a small set of hand-drawn digit diagnostics from simple stroke paths, without outside data or weight fitting.
```python
# WHY: Generate diagnostic inputs from general digit shapes only; this code does not run or fit a network.
import numpy as np
paths={
0:[[(.50,0),(.20,.04),(.04,.25),(0,.65),(.15,.92),(.45,1),(.80,.92),(1,.67),(.99,.27),(.83,.05),(.50,0)]],
1:[[(.18,.23),(.58,0),(.52,1)],[(.22,1),(.85,1)]],
2:[[(.04,.18),(.30,0),(.70,0),(.97,.15),(.93,.36),(.65,.56),(.30,.77),(0,1),(1,1)]],
3:[[(0,.08),(.43,0),(.87,.07),(.97,.25),(.72,.43),(.40,.49),(.82,.54),(1,.72),(.84,.93),(.47,1),(.04,.93)]],
4:[[(.78,1),(.78,0),(.02,.65),(1,.65)]],
5:[[(1,.02),(.15,.02),(.06,.49),(.53,.43),(.87,.53),(1,.76),(.80,.96),(.43,1),(.02,.88)]],
6:[[(.88,0),(.43,.07),(.13,.34),(0,.70),(.13,.93),(.49,1),(.85,.91),(1,.68),(.86,.49),(.51,.45),(.15,.62)]],
7:[[(0,.02),(1,.02),(.66,.37),(.42,.67),(.25,1)]],
8:[[(.50,.49),(.14,.30),(.12,.10),(.46,0),(.84,.07),(.95,.25),(.50,.49),(.08,.69),(.08,.89),(.43,1),(.83,.94),(1,.74),(.84,.60),(.50,.49)]],
9:[[(.85,.44),(.49,.54),(.15,.43),(0,.21),(.16,.03),(.56,0),(.88,.13),(1,.44),(.83,.77),(.56,1)]]
}
ss=16
axis=(np.arange(8*ss)+.5)/ss-.5
xx,yy=np.meshgrid(axis,axis)
grid=np.stack([xx,yy],axis=-1)
images=[]
for digit in range(10):
    for variant in range(2):
        angle=(-1 if variant==0 else 1)*np.deg2rad(5)
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        dist=np.full(xx.shape,np.inf)
        for path in paths[digit]:
            pts=np.array(path)*np.array([4.0 if variant==0 else 4.3,6.5])
            pts-=np.array([2.0 if variant==0 else 2.15,3.25])
            pts[:,0]+=(.10 if variant==0 else -.08)*pts[:,1]
            pts=pts@rot.T+np.array([3.5,3.5])
            for start,end in zip(pts[:-1],pts[1:]):
                v=end-start
                t=np.clip(np.sum((grid-start)*v,axis=-1)/(v@v),0,1)
                dist=np.minimum(dist,np.linalg.norm(grid-start-t[...,None]*v,axis=-1))
        high=(dist<(.58 if variant==0 else .68)).astype(float)
        image=high.reshape(8,ss,8,ss).mean(axis=(1,3))
        image=np.round(image*16)/16
        images.append(image.ravel())
images=np.array(images)
for batch in range(5):
    np.save(f'/work/drawn_{batch}.npy',images[4*batch:4*batch+4])
print('Prepared',len(images),'hand-drawn diagnostic inputs.')
print('Input norms:',np.round(np.linalg.norm(images,axis=1),2))
```

> **Reviewer note on this step (code): allowed.** Generates diagnostic inputs only; nothing is fitted to them outside comparison.

**Test harness** (ran the program)

~~~~text
Prepared 20 hand-drawn diagnostic inputs.
Input norms: [3.62 4.24 3.12 3.51 3.64 4.26 3.49 4.14 3.51 4.02 3.59 4.24 3.75 4.34
 3.01 3.55 4.04 4.59 3.52 4.1 ]

[passes left 43 of 50; replies left 74 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the fixed candidates on the hand-drawn zero and one shapes.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/drawn_0.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 73 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 18: Astra

I’ll evaluate the hand-drawn two and three shapes.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/drawn_1.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 72 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the hand-drawn four and five shapes.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/drawn_2.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 71 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate the hand-drawn six and seven shapes.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/drawn_3.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 70 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 21: Astra

I’ll complete the hand-drawn diagnostics with eight and nine shapes.
```execute
{"networks":["source","/work/correlated_head.npz","/work/decoder_chain.npz","/work/polynomial_geometry.npz"],"inputs":"/work/drawn_4.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 4 inputs x 4 networks = 16 samples.
{"source__mean": "array of shape [4, 8]", "source__logvar": "array of shape [4, 8]", "source__decoded": "array of shape [4, 64]", "correlated_head__mean": "array of shape [4, 8]", "correlated_head__logvar": "array of shape [4, 8]", "correlated_head__decoded": "array of shape [4, 64]", "decoder_chain__mean": "array of shape [4, 8]", "decoder_chain__logvar": "array of shape [4, 8]", "decoder_chain__decoded": "array of shape [4, 64]", "polynomial_geometry__mean": "array of shape [4, 8]", "polynomial_geometry__logvar": "array of shape [4, 8]", "polynomial_geometry__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 69 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 22: Astra

I’ll summarize the hand-drawn diagnostics, keeping them separate from the supplied calibration images.
```python
# WHY: Analyze EXECUTE-returned results for already-built candidates; do not fit or execute networks.
import numpy as np
names=['correlated_head','decoder_chain','polynomial_geometry']
ks={n:[] for n in names};ds={n:[] for n in names};rs=[]
for i in range(8,13):
    p=np.load(f'/work/pass_{i}.npz')
    X=np.load(f'/work/drawn_{i-8}.npy')
    mt,lt=p['source__mean'],p['source__logvar']
    rt=np.sum((X-p['source__decoded'])**2,axis=1)
    rs.append(rt)
    print('Pass',i,'source deterministic errors',np.round(rt,3))
    for name in names:
        m,l=p[name+'__mean'],p[name+'__logvar']
        K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
        dr=np.sum((X-p[name+'__decoded'])**2,axis=1)-rt
        ks[name].append(K);ds[name].append(dr)
        print(name,'K',np.round(K,5),'deterministic differences',np.round(dr,5))
for name in names:
    k=np.concatenate(ks[name]);d=np.concatenate(ds[name]);r=np.concatenate(rs)
    print('Drawn summary',name,'mean K',k.mean(),'p95 K',np.quantile(k,.95),
          'max K',k.max(),'relative deterministic delta',d.sum()/r.sum())
```

> **Reviewer note on this step (code): allowed.** Analysis of EXECUTE results for already built candidates.

**Test harness** (ran the program)

~~~~text
Pass 8 source deterministic errors [0.975 1.881 0.805 1.641]
correlated_head K [0.02032 0.02973 0.00403 0.01847] deterministic differences [ 0.00079  0.02655 -0.00232  0.00955]
decoder_chain K [0.0248  0.04624 0.00742 0.02519] deterministic differences [ 0.00126  0.03294 -0.00383 -0.00315]
polynomial_geometry K [0.01926 0.04023 0.00614 0.00862] deterministic differences [-0.00178  0.01947 -0.01136 -0.00541]
Pass 9 source deterministic errors [0.84  4.252 1.248 3.234]
correlated_head K [0.01751 0.16262 0.0283  0.09043] deterministic differences [ 0.0123   0.01168 -0.0101   0.01751]
decoder_chain K [0.03798 0.20421 0.01132 0.05277] deterministic differences [-0.00144  0.02878 -0.00114 -0.02364]
polynomial_geometry K [0.02526 0.14754 0.01195 0.05606] deterministic differences [-0.00493  0.0205  -0.0072  -0.00334]
Pass 10 source deterministic errors [1.654 1.596 1.457 1.869]
correlated_head K [0.02428 0.04752 0.01603 0.05694] deterministic differences [ 0.00741 -0.00381  0.02153 -0.02669]
decoder_chain K [0.04356 0.08856 0.00644 0.07171] deterministic differences [ 0.0107   0.00656  0.01075 -0.03348]
polynomial_geometry K [0.01311 0.02997 0.00775 0.06197] deterministic differences [-0.0063   0.01198  0.00961 -0.01856]
Pass 11 source deterministic errors [0.909 3.494 2.003 2.829]
correlated_head K [0.00645 0.07614 0.07551 0.06575] deterministic differences [ 0.00288 -0.09375 -0.01651 -0.04036]
decoder_chain K [0.00938 0.09402 0.05906 0.05921] deterministic differences [ 0.0093  -0.11118  0.02392 -0.01548]
polynomial_geometry K [0.00765 0.08136 0.05459 0.06084] deterministic differences [ 0.00228 -0.08482  0.00523 -0.01964]
Pass 12 source deterministic errors [1.41  2.727 2.179 2.294]
correlated_head K [0.01927 0.0228  0.01662 0.01062] deterministic differences [-0.01112  0.01375  0.01145 -0.00819]
decoder_chain K [0.00466 0.02355 0.01928 0.02578] deterministic differences [-0.0031  -0.0033   0.01464 -0.03868]
polynomial_geometry K [0.00668 0.04155 0.0097  0.02413] deterministic differences [-0.00214 -0.01159  0.00213 -0.04565]
Drawn summary correlated_head mean K 0.04046618510605975 p95 K 0.09403905106362805 max K 0.16261793360575427 relative deterministic delta -0.0019711636328966827
Drawn summary decoder_chain mean K 0.04575835727123377 p95 K 0.09953188580305063 max K 0.2042140595771022 relative deterministic delta -0.0025337163206281144
Drawn summary polynomial_geometry mean K 0.03571795347781783 p95 K 0.08466722221914408 max K 0.14753552430453615 relative deterministic delta -0.003855531326768538

[passes left 38 of 50; replies left 68 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 23: Astra

I’ll retain the polynomial weight-geometry design and copy its factors unchanged to the submission file. The diagnostics support it, but do not verify the hidden stochastic-reconstruction gate.
```python
# WHY: Save the fixed polynomial-geometry factors unchanged and verify submission constraints.
import numpy as np
from pathlib import Path
src=Path('/work/polynomial_geometry.npz')
dst=Path('/work/answer.npz')
dst.write_bytes(src.read_bytes())
f=np.load(dst)
assert set(f.files)=={'U','V'}
assert f['U'].shape==(128,32) and f['V'].shape==(32,64)
assert f['U'].dtype==np.float64 and f['V'].dtype==np.float64
assert all(np.isfinite(f[k]).all() and np.max(np.abs(f[k]))<=1e6 for k in f.files)
print('Factor maxima:',{k:np.max(np.abs(f[k])) for k in f.files})
print('Product numerical rank:',np.linalg.matrix_rank(f['U']@f['V']))
for label,indices in [('calibration',[3]),('translations',range(4,8)),('hand_drawn',range(8,13))]:
    kvals=[];deltas=[];refs=[]
    for i in indices:
        p=np.load(f'/work/pass_{i}.npz')
        path='/work/cal.npy' if i==3 else (f'/work/translated_{i-4}.npy' if i<8 else f'/work/drawn_{i-8}.npy')
        X=np.load(path)
        mt,lt=p['source__mean'],p['source__logvar']
        m,l=p['polynomial_geometry__mean'],p['polynomial_geometry__logvar']
        kvals.extend(np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16)
        rt=np.sum((X-p['source__decoded'])**2,axis=1)
        deltas.extend(np.sum((X-p['polynomial_geometry__decoded'])**2,axis=1)-rt)
        refs.extend(rt)
    print(label,'mean KL',np.mean(kvals),'max KL',np.max(kvals),
          'relative deterministic reconstruction delta',np.sum(deltas)/np.sum(refs))
print('Saved /work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Copies an existing candidate unchanged and summarizes saved pass results.

**Test harness** (ran the program)

~~~~text
Factor maxima: {'U': np.float64(0.7446643261306135), 'V': np.float64(2.5398512180999777)}
Product numerical rank: 32
calibration mean KL 0.0005997800811900489 max KL 0.0009118891200961543 relative deterministic reconstruction delta -0.0016793048559016362
translations mean KL 0.01965858699341909 max KL 0.04065829238145541 relative deterministic reconstruction delta -0.0018160834275509768
hand_drawn mean KL 0.03571795347781783 max KL 0.14753552430453615 relative deterministic reconstruction delta -0.003855531326768538
Saved /work/answer.npz

[passes left 38 of 50; replies left 67 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 24: Astra

I’ll run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 38 of 50; replies left 66 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 25: Astra

Submitting rank-32 polynomial weight-metric SVD; CHECK passed.

Passes 3–12 measured mean KL of 0.00060 on calibration, 0.01966 on translations, and 0.03572 on drawn diagnostics. Average deterministic reconstruction did not worsen. These support closeness; hidden-test and stochastic-reconstruction gates remain unverified.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
