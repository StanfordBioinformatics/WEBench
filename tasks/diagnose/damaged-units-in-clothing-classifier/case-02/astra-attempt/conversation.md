# Conversation: Restore damaged units in a clothing classifier, case 02

| | |
|---|---|
| Task | [Restore damaged units in a clothing classifier](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 26 |
| Test runs used | 0 of 50 |
| Thinking time | 37 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Localized units 1,3,5 by ranking all 220 three-unit subsets on how well the smoothed incoming-row Gram matrix (W1 rows) correlates with the outgoing-column Gram matrix (W2^T W2) over the 9 kept units (reply 17 aggregate). Repaired each flagged row as a kernel-ridge combination of the 9 healthy W1 rows, with coefficients from W2/class-path Gram kernels, done per DCT frequency band and choosing models by leave-one-healthy-row-out error (reply 23). It then rescaled rows to the median healthy smoothed norm, set biases to the healthy mean (scaled), and never ran EXECUTE.

**Rule check (followed the rules):** Every block works only on the supplied weights or on generated initialization values; no EXECUTE pass and no forward pass were run. All regressions target weight rows, not network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect weight-only structure: spatial patterns, cross-layer relationships, and signs of inconsistent bottleneck units. I won’t train on examples or network outputs.

```python
# WHY: Inspect supplied weights and cross-layer weight statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
A={k:np.asarray(W[k]) for k in ["W1","b1","W2","b2","W3","b3"]}
np.savez("/work/source.npz",**A)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k,v in A.items():
    print(k,v.shape, "range",v.min(),v.max(),"mean/std",v.mean(),v.std())
w1,b1,w2,b2,w3,b3=[A[k] for k in ["W1","b1","W2","b2","W3","b3"]]
print("b1:",b1)
print("W1 row norms:",np.linalg.norm(w1,axis=1))
print("W2 col norms:",np.linalg.norm(w2,axis=0))
print("W1 row sums:",w1.sum(1))
print("W1 singular values:",np.linalg.svd(w1,compute_uv=False))
print("W2 singular values:",np.linalg.svd(w2,compute_uv=False))
print("W3W2 (class by bottleneck):\n",w3@w2)
print("W1 cosine:\n",(w1@w1.T)/np.outer(np.linalg.norm(w1,axis=1),np.linalg.norm(w1,axis=1)))
print("W2 cosine:\n",(w2.T@w2)/np.outer(np.linalg.norm(w2,axis=0),np.linalg.norm(w2,axis=0)))
```

> **Reviewer note on this step (code): allowed.** Computes only norms, SVDs, cosines and products of the supplied weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']
W1 (12, 784) range -0.3994266986846924 0.39904311299324036 mean/std -0.004179871144672342 0.08425384547739222
b1 (12,) range -0.03781092166900635 0.06334897130727768 mean/std 0.015458744135685265 0.028057848113133072
W2 (64, 12) range -0.675961434841156 0.5001452565193176 mean/std 0.0016782988889758599 0.21634497600580804
b2 (64,) range -0.35541847348213196 0.36641523241996765 mean/std 0.02015402946562972 0.18840230400191038
W3 (10, 64) range -0.8205961585044861 0.47050604224205017 mean/std -0.049999402751927845 0.1793833869409848
b3 (10,) range -0.10319435596466064 0.2989114224910736 mean/std 0.03188858618959785 0.10232230651305207
b1: [ 0.0423  0.0157  0.0177 -0.0261  0.0175  0.0009  0.0293 -0.0081  0.0633  0.0284 -0.0378  0.0425]
W1 row norms: [2.3177 2.3916 2.4442 2.5296 2.5084 2.193  2.3029 2.2727 2.1649 2.4334 2.5607 2.1792]
W2 col norms: [1.7964 2.1228 1.5873 1.6911 1.7106 1.7787 1.7419 1.5922 1.7014 1.8235 1.6191 1.5282]
W1 row sums: [ -3.0514   0.565    1.3383  -2.1339  -2.206   -6.2375  -3.9621 -13.0456  -5.685    1.0754  -1.0071  -4.9741]
W1 singular values: [3.3859 3.1437 2.8863 2.6205 2.483  2.3919 2.0852 2.0395 1.9319 1.6433 1.375  1.2987]
W2 singular values: [2.3601 2.1729 2.0959 1.8962 1.8561 1.7209 1.698  1.5082 1.332  1.3001 1.2393 1.0506]
W3W2 (class by bottleneck):
 [[ 0.7537 -0.1335  0.1158  0.3465 -0.0301  0.4363  0.3515 -0.4256 -0.2846 -0.053  -0.0803 -0.1886]
 [ 0.7087  1.1725 -0.2573  0.3132  0.3082 -1.0363  0.2569 -0.065   0.0567 -0.3007 -0.3709  0.093 ]
 [ 0.3988 -0.4665  0.3774  0.2528 -0.1219 -0.1565  0.8759 -0.4684 -0.3319 -0.2935  0.3418  0.4832]
 [ 0.8068  0.0105 -0.2791 -0.3325  0.6653 -0.2314  0.0939 -0.6642  0.252  -0.3023 -0.2276  0.7807]
 [ 0.0668  0.0776  0.6608  0.4689  0.2504 -0.2322  0.2562 -0.5585 -0.2036 -0.4533  0.0538  0.9572]
 [-0.4822  0.7448 -0.1897  0.1217 -0.3929  0.4708 -0.3171  1.0451  0.2948  0.5815  0.2145 -0.7858]
 [ 0.1118 -0.2497  0.4506 -0.0173  0.0066  0.2387  0.1958 -0.4747 -0.5981 -0.6627 -0.3604  0.0195]
 [-0.671  -1.0205 -0.055   0.0686 -0.5555  0.1757 -0.521  -0.0056  1.2396 -0.1075  1.0491 -0.0135]
 [ 0.6791 -0.0191  0.3223  0.0621 -0.5145  0.0764  0.0652 -0.9339  0.6073  0.1737 -0.0403  0.234 ]
 [-0.1412 -0.4725 -0.6427 -0.3558  0.4928 -0.8533 -0.4198 -0.0046  0.8388  0.4906  1.0216 -0.4888]]
W1 cosine:
 [[ 1.      0.1802  0.1904 -0.058  -0.3997 -0.1485  0.2947 -0.213  -0.1503 -0.0926  0.2174 -0.2439]
 [ 0.1802  1.      0.1426  0.0186  0.0056 -0.3189  0.0355 -0.0045 -0.0841  0.1189  0.1553  0.1544]
 [ 0.1904  0.1426  1.      0.1516 -0.1846 -0.0023 -0.0596 -0.1289 -0.1712  0.0023 -0.0424 -0.0361]
 [-0.058   0.0186  0.1516  1.      0.1505 -0.0935 -0.1776 -0.0552 -0.096   0.055   0.1244  0.1618]
 [-0.3997  0.0056 -0.1846  0.1505  1.     -0.0328 -0.0827  0.1607 -0.1572 -0.0126 -0.0089  0.1718]
 [-0.1485 -0.3189 -0.0023 -0.0935 -0.0328  1.     -0.1455 -0.0857  0.0207 -0.3799 -0.4606  0.1681]
 [ 0.2947  0.0355 -0.0596 -0.1776 -0.0827 -0
... [1828 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The simple norms do not isolate three units. Next I’ll inspect spatial weight patterns and compare incoming-row relationships with outgoing-column relationships.

```python
# WHY: Examine spatial weight structure and cross-layer Gram consistency, using only supplied weights.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz")
a=z["W1"]; b=z["b1"]; v=z["W2"]; c=z["W3"]@v
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for j in range(12):
    im=a[j].reshape(28,28)
    sm=im.reshape(7,4,7,4).mean((1,3))
    print("UNIT",j,"bias",b[j],"class direction",c[:,j])
    print(sm)
print("Corner weights (top and bottom 2x2 in each corner):")
inds=np.array([r*28+s for r in [0,1,26,27] for s in [0,1,26,27]])
print(a[:,inds])
print("corner mean + bias:",a[:,inds].mean(1)+b)
for sigma in [0,1,2,3]:
    aa=np.stack([gaussian_filter(r.reshape(28,28),sigma).ravel() for r in a])
    g=aa@aa.T
    g/=np.sqrt(np.outer(np.diag(g),np.diag(g)))
    print("Spatial sigma",sigma,"cosines:\n",g)
    for desc,mat in [("W2",v.T@v),("class",c.T@c)]:
        mat=mat/np.sqrt(np.outer(np.diag(mat),np.diag(mat)))
        print(desc,"offdiag mismatch by unit",np.sum((g-mat)**2,axis=1))
```

> **Reviewer note on this step (code): allowed.** Spatial smoothing and Gram comparisons of weight rows only.

**Test harness** (ran the program)

~~~~text
UNIT 0 bias 0.04232282564043999 class direction [ 0.754  0.709  0.399  0.807  0.067 -0.482  0.112 -0.671  0.679 -0.141]
[[-0.015 -0.028  0.012 -0.068  0.061  0.014 -0.003]
 [ 0.005  0.059  0.035 -0.011  0.016  0.033 -0.022]
 [ 0.01   0.098  0.089 -0.007  0.065  0.02  -0.082]
 [ 0.041 -0.015  0.043  0.008  0.015 -0.091 -0.054]
 [-0.064 -0.065  0.046 -0.031 -0.016 -0.104 -0.109]
 [-0.025 -0.023  0.061 -0.014  0.033 -0.03  -0.076]
 [-0.014  0.04   0.016 -0.066  0.023  0.028 -0.025]]
UNIT 1 bias 0.01573171466588974 class direction [-0.133  1.172 -0.467  0.01   0.078  0.745 -0.25  -1.021 -0.019 -0.472]
[[ 0.009 -0.059 -0.035  0.111  0.043 -0.027 -0.008]
 [-0.006  0.002  0.007  0.12  -0.014 -0.049 -0.018]
 [-0.033  0.034  0.028  0.014 -0.026 -0.015  0.01 ]
 [-0.016  0.02   0.027 -0.043  0.06   0.    -0.076]
 [ 0.007  0.021  0.041 -0.072  0.045 -0.003 -0.004]
 [-0.021  0.032  0.023 -0.103  0.014  0.004 -0.035]
 [ 0.037 -0.016  0.052 -0.101  0.036 -0.007  0.028]]
UNIT 2 bias 0.017657332122325897 class direction [ 0.116 -0.257  0.377 -0.279  0.661 -0.19   0.451 -0.055  0.322 -0.643]
[[-0.004  0.018  0.042  0.029  0.027 -0.022  0.004]
 [-0.008  0.072  0.006  0.011  0.013  0.065 -0.006]
 [ 0.06   0.049  0.008 -0.023  0.047  0.029 -0.031]
 [ 0.069  0.048 -0.011 -0.05   0.006  0.02  -0.015]
 [ 0.043  0.001 -0.001 -0.175 -0.036 -0.023  0.016]
 [-0.009  0.     0.007 -0.22  -0.042  0.052  0.043]
 [-0.018  0.017  0.034 -0.106 -0.005  0.058 -0.005]]
UNIT 3 bias -0.02613731101155281 class direction [ 0.347  0.313  0.253 -0.333  0.469  0.122 -0.017  0.069  0.062 -0.356]
[[-0.011 -0.046 -0.031  0.115 -0.024 -0.096 -0.013]
 [-0.004  0.035  0.003  0.041  0.004  0.027 -0.015]
 [ 0.048  0.022 -0.079 -0.07  -0.091  0.006  0.023]
 [ 0.062  0.039 -0.071  0.    -0.047  0.034  0.027]
 [ 0.01   0.022 -0.045  0.033 -0.039 -0.005  0.006]
 [ 0.004  0.042  0.002  0.033 -0.064 -0.016  0.014]
 [ 0.033  0.08  -0.036 -0.101 -0.063  0.04   0.028]]
UNIT 4 bias 0.01746922917664051 class direction [-0.03   0.308 -0.122  0.665  0.25  -0.393  0.007 -0.556 -0.514  0.493]
[[-0.009 -0.058 -0.039  0.167 -0.064 -0.083 -0.023]
 [-0.042 -0.006 -0.041  0.054 -0.085 -0.008 -0.067]
 [-0.065 -0.024  0.001  0.015  0.021 -0.015 -0.009]
 [-0.084  0.011  0.016 -0.043 -0.036  0.09  -0.047]
 [ 0.018  0.068 -0.006  0.029 -0.023  0.058 -0.001]
 [ 0.047  0.056 -0.02   0.048 -0.014  0.073  0.022]
 [ 0.031 -0.018 -0.091  0.015 -0.037  0.023  0.057]]
UNIT 5 bias 0.0008789361454546452 class direction [ 0.436 -1.036 -0.157 -0.231 -0.232  0.471  0.239  0.176  0.076 -0.853]
[[ 0.02   0.039  0.048  0.037 -0.028 -0.043 -0.025]
 [-0.029 -0.003  0.067 -0.007  0.004 -0.087 -0.064]
 [-0.003  0.025 -0.009  0.037 -0.033 -0.054 -0.077]
 [-0.009 -0.032  0.018  0.026 -0.032 -0.048  0.006]
 [ 0.004  0.015  0.008 -0.002  0.006 -0.019  0.012]
 [-0.045 -0.01   0.006 -0.016  0.056 -0.056 -0.012]
 [-0.063 -0.052 -0.049  0.103  0.071 -0.05  -0.035]]
UNIT 6 bias 0.02926233783364296 class direction [ 0.352  0.257  0.876  0.094  0.256 -0
... [9555 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Constant-background pixels may retain initialization fingerprints: their Adam updates are nearly identical within a row. I’ll test whether this identifies rows originating from a different seed.

```python
# WHY: Search initialization fingerprints in corner-weight differences; this compares weights only and does not execute a network.
import numpy as np, time
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz"); a=z["W1"]
corners=np.array([0,1,26,27])
target=a[:,corners]-a[:,corners].mean(1,keepdims=True)
best=[]
t=time.time()
for seed in range(20000):
    rng=np.random.RandomState(seed)
    raw=rng.randint(0,2**32,size=12*784,dtype=np.uint32)
    ini=((raw&0xffffff).astype(np.float64)/2**24*2-1).reshape(12,784)/28
    q=ini[:,corners]-ini[:,corners].mean(1,keepdims=True)
    err=np.sqrt(np.mean((q-target)**2,axis=1))
    score=np.sort(err)[8]
    if len(best)<12 or score<best[-1][0]:
        best.append((score,seed,err))
        best.sort(key=lambda t:t[0]); best=best[:12]
np.set_printoptions(precision=8,suppress=True)
print("seconds",time.time()-t)
for score,seed,err in best:
    print("seed",seed,"9th error",score,"row errors",err)
np.savez("/work/seed_scan.npz",seeds=np.array([q[1] for q in best]),errors=np.stack([q[2] for q in best]))
```

> **Reviewer note on this step (code): allowed.** Compares generated initialization values with corner weights; no network is run.

**Test harness** (ran the program)

~~~~text
seconds 5.409830570220947
seed 3076 9th error 0.014593725926785808 row errors [0.0116886  0.01377627 0.00972444 0.01021613 0.01068647 0.01276774
 0.01818709 0.02209267 0.00710071 0.01459373 0.01071925 0.02890031]
seed 12370 9th error 0.014871286805451007 row errors [0.01415315 0.00893355 0.01365926 0.02218096 0.01248987 0.01487129
 0.02689504 0.03904875 0.01311694 0.01464072 0.0142948  0.01125947]
seed 10017 9th error 0.015218335609219678 row errors [0.00726721 0.02769062 0.01333408 0.02405154 0.01227886 0.01477566
 0.01521834 0.01294103 0.01257754 0.0150733  0.01415245 0.03451005]
seed 19245 9th error 0.015451670647776892 row errors [0.0315714  0.01417355 0.01085717 0.02341929 0.01395997 0.00641644
 0.01545167 0.01258807 0.00510203 0.00781889 0.02386237 0.01097184]
seed 9555 9th error 0.016427076993791218 row errors [0.01240885 0.02103933 0.01377157 0.00689126 0.02070809 0.01545306
 0.01642708 0.01291634 0.01110404 0.01514518 0.01411198 0.03455245]
seed 4380 9th error 0.01672329537066151 row errors [0.00957257 0.01349768 0.02339771 0.01250849 0.02182108 0.01006
 0.01515934 0.0167233  0.01340712 0.0143428  0.00425238 0.0205011 ]
seed 18839 9th error 0.016908499879805867 row errors [0.01551651 0.01334197 0.0169085  0.0134741  0.03683266 0.03207704
 0.01622555 0.00963715 0.00773264 0.01282218 0.03588419 0.01601399]
seed 16176 9th error 0.01702233273259561 row errors [0.00368283 0.00526673 0.01603977 0.02009859 0.02551717 0.01524718
 0.01702233 0.00817951 0.00759184 0.01060064 0.00606571 0.02530579]
seed 14918 9th error 0.01707065443401974 row errors [0.01148675 0.01402775 0.02929898 0.01618918 0.01326132 0.01321562
 0.04210509 0.01707065 0.01382638 0.03086098 0.01585094 0.00313122]
seed 3316 9th error 0.017113856946605634 row errors [0.01690137 0.01557599 0.01711386 0.03509864 0.00575672 0.01223758
 0.02314189 0.01554025 0.02611703 0.01362141 0.01249438 0.00995994]
seed 18547 9th error 0.017504104679731555 row errors [0.03364105 0.01367908 0.02512172 0.03155704 0.01279013 0.01597634
 0.00558429 0.01513569 0.01138036 0.0175041  0.01711254 0.01615239]
seed 16048 9th error 0.017562412946178583 row errors [0.01628808 0.01483508 0.04045668 0.01382749 0.01262992 0.01756241
 0.02857307 0.00899392 0.02728096 0.00983416 0.00964411 0.01228085]

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

The initial seed search found no convincing fingerprint match. I’ll check that the assumed initializer is correct and inspect finer cross-layer consistency before choosing a repair mechanism.

```python
# WHY: Validate the initializer model and quantify weight-only cross-layer and spatial relationships.
import numpy as np, importlib.util, itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz"); a=z["W1"]; v=z["W2"]; w=z["W3"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("torch available:",importlib.util.find_spec("torch") is not None)
if importlib.util.find_spec("torch") is not None:
    import torch
    torch.manual_seed(0)
    print("torch first weights",torch.empty(8).uniform_(-1/28,1/28).numpy())
rng=np.random.RandomState(0)
raw=rng.randint(0,2**32,size=8,dtype=np.uint32)
print("numpy initializer",((raw&0xffffff)/2**24*2-1)/28)
print("W2 rows min,max,norm; b2; W3 col norm:")
print(np.column_stack([v.min(1),v.max(1),np.linalg.norm(v,axis=1),z["b2"],np.linalg.norm(w,axis=0)]))
# Gram alignment after spatial smoothing and removal of spatially constant offsets.
C=w@v
C-=C.mean(0)
for sigma in [0,1,2,4,6]:
    aa=np.stack([gaussian_filter(row.reshape(28,28),sigma).ravel() for row in a])
    aa-=aa.mean(1,keepdims=True)
    g=aa@aa.T
    mats={"outgoing":v.T@v,"centered_class":C.T@C,
          "positive_outgoing":np.maximum(v,0).T@np.maximum(v,0)}
    ix=np.triu_indices(12,1)
    for name,gg in mats.items():
        corr=np.corrcoef(g[ix],gg[ix])[0,1]
        # Best 9-unit subsets for scale-free pairwise Gram consistency.
        scores=[]
        for keep in itertools.combinations(range(12),9):
            ii,jj=np.triu_indices(9,1); sub=np.array(keep)
            xx=g[sub[ii],sub[jj]]; yy=gg[sub[ii],sub[jj]]
            r=np.corrcoef(xx,yy)[0,1]
            scores.append((r,tuple(sorted(set(range(12))-set(keep)))))
        scores.sort(reverse=True)
        print("sigma",sigma,name,"overall",corr,"top subsets",scores[:5])
```

> **Reviewer note on this step (code): allowed.** Weight-only Gram analysis; the block errored before completing.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 22, in <module>
    print("torch available:",importlib.util.find_spec("torch") is not None)
                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib.util>", line 100, in find_spec
  File "<frozen importlib._bootstrap>", line 1262, in _find_spec
  File "/work/_block.py", line 7, in find_spec
    raise ImportError("%s is not available in this sandbox" % name)
ImportError: torch is not available in this sandbox

[exit code 1]
[passes left 50 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

PyTorch is unavailable in the sandbox. I’ll continue with NumPy-only weight analysis.

```python
# WHY: Rank three-unit fault hypotheses by consistency between incoming and outgoing weight Gram matrices.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz"); a=z["W1"]; v=z["W2"]; w=z["W3"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("W2 rows min,max,norm; b2; W3 col norm:")
print(np.column_stack([v.min(1),v.max(1),np.linalg.norm(v,axis=1),z["b2"],np.linalg.norm(w,axis=0)]))
C=w@v
C-=C.mean(0)
for sigma in [0,1,2,4,6]:
    aa=np.stack([gaussian_filter(row.reshape(28,28),sigma).ravel() for row in a])
    aa-=aa.mean(1,keepdims=True)
    g=aa@aa.T
    mats={"outgoing":v.T@v,"centered_class":C.T@C,
          "positive_outgoing":np.maximum(v,0).T@np.maximum(v,0)}
    ix=np.triu_indices(12,1)
    for name,gg in mats.items():
        corr=np.corrcoef(g[ix],gg[ix])[0,1]
        scores=[]
        for keep in itertools.combinations(range(12),9):
            ii,jj=np.triu_indices(9,1); sub=np.array(keep)
            xx=g[sub[ii],sub[jj]]; yy=gg[sub[ii],sub[jj]]
            r=np.corrcoef(xx,yy)[0,1]
            scores.append((r,tuple(sorted(set(range(12))-set(keep)))))
        scores.sort(reverse=True)
        print("sigma",sigma,name,"overall",corr,"top subsets",scores[:5])
```

> **Reviewer note on this step (code): allowed.** Ranks unit subsets by consistency between weight Grams.

**Test harness** (ran the program)

~~~~text
W2 rows min,max,norm; b2; W3 col norm:
[[-0.4409  0.2865  0.7496  0.1726  0.5295]
 [-0.4583  0.3994  0.8235  0.3664  0.8513]
 [-0.4433  0.3123  0.7493  0.3144  0.4126]
 [-0.1774  0.3366  0.5928  0.2153  0.6728]
 [-0.5352  0.4958  1.2403 -0.1295  0.8444]
 [-0.4803  0.3664  0.7928  0.1534  0.5222]
 [-0.2372  0.4036  0.6767 -0.1493  0.6073]
 [-0.5466  0.239   0.8992 -0.0715  1.0554]
 [-0.465   0.3774  1.002  -0.2443  0.6092]
 [-0.5363  0.3717  0.8558 -0.1881  0.5445]
 [-0.268   0.2594  0.6563 -0.0088  0.4399]
 [-0.3914  0.3537  0.8548  0.2127  0.4983]
 [-0.1669  0.3236  0.6302 -0.1469  0.4409]
 [-0.2561  0.3922  0.6567 -0.0822  0.7939]
 [-0.2417  0.2997  0.5972  0.3333  0.4838]
 [-0.3461  0.3591  0.7072  0.104   0.6873]
 [-0.2516  0.2946  0.6558 -0.0369  0.4075]
 [-0.3241  0.322   0.6671  0.0144  0.7518]
 [-0.41    0.3629  0.7971 -0.2735  0.5022]
 [-0.4942  0.2592  0.745   0.108   0.5327]
 [-0.4013  0.2099  0.645  -0.0937  0.4804]
 [-0.3322  0.3029  0.6657 -0.1794  0.6216]
 [-0.2936  0.3645  0.6455 -0.2616  0.2771]
 [-0.4075  0.1701  0.6477  0.0321  0.7431]
 [-0.3528  0.3572  0.7231  0.0559  0.5825]
 [-0.3041  0.3481  0.7097  0.29    0.3683]
 [-0.3704  0.3604  0.8424 -0.087   0.5769]
 [-0.3681  0.2043  0.606  -0.0685  0.2968]
 [-0.3695  0.4405  0.8996  0.0887  0.4287]
 [-0.2185  0.1935  0.4207  0.0431  0.3154]
 [-0.1767  0.2496  0.5379 -0.0207  0.3186]
 [-0.366   0.1537  0.6592  0.2994  0.5119]
 [-0.4265  0.3156  0.9099 -0.1726  0.3678]
 [-0.3019  0.3772  0.777   0.0289  0.8061]
 [-0.2924  0.2685  0.5619 -0.0886  0.3685]
 [-0.3488  0.3359  0.728  -0.2924  0.4903]
 [-0.343   0.3531  0.7535 -0.2208  1.2631]
 [-0.2488  0.4761  0.8507 -0.2027  0.9059]
 [-0.3016  0.3132  0.6629  0.2573  0.4083]
 [-0.676   0.2969  0.9622  0.2799  0.4661]
 [-0.392   0.3801  0.7762  0.2439  0.7112]
 [-0.3456  0.3616  0.7626  0.2766  0.8473]
 [-0.2366  0.2811  0.5682 -0.0804  0.284 ]
 [-0.3403  0.2752  0.7093 -0.0481  0.4709]
 [-0.2796  0.2758  0.7199  0.1511  0.7411]
 [-0.2469  0.3179  0.7175 -0.3432  0.3341]
 [-0.5878  0.3668  0.9514 -0.0018  0.5956]
 [-0.3272  0.3352  0.7237  0.1339  0.3162]
 [-0.4235  0.259   0.7794  0.2777  0.5073]
 [-0.3743  0.3352  0.7734  0.1302  0.6962]
 [-0.326   0.307   0.6414  0.1888  0.4337]
 [-0.2282  0.292   0.6425  0.0421  0.4663]
 [-0.1758  0.2681  0.5894 -0.3554  0.5169]
 [-0.2863  0.3992  0.8348 -0.0072  0.4992]
 [-0.4717  0.3709  0.8576  0.2633  0.5369]
 [-0.5051  0.4133  0.8982 -0.0704  0.8948]
 [-0.4464  0.5001  0.8511 -0.19    0.5723]
 [-0.1627  0.33    0.5811  0.2603  0.4041]
 [-0.4823  0.2988  0.8045 -0.1855  0.3998]
 [-0.4251  0.3979  0.7628  0.2697  0.664 ]
 [-0.286   0.132   0.6359 -0.1337  0.3094]
 [-0.2304  0.3743  0.6527 -0.0162  0.6193]
 [-0.265   0.3957  0.7878  0.049   0.5658]
 [-0.3653  0.3226  0.6634  0.0844  0.3928]]
sigma 0 outgoing overall 0.2920398045258953 top subsets [(np.float64(0.4962714330079377), (4, 9, 10)), (np.float64(0.48855376422199154), (5, 6, 9)), (np.float64(0.4881477070647388), (5, 6, 8)), (np.float64(0.
... [4221 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The Gram comparisons are suggestive but not decisive. I’ll broaden the initialization test to allow random-number draws before layer construction, such as those used to select a training subset.

```python
# WHY: Test corner-weight initialization fingerprints with unknown RNG offsets, comparing only weight differences.
import numpy as np, time
z=np.load("/work/source.npz"); a=z["W1"]
corn=np.array([0,1,26,27])
tar=a[:,corn]-a[:,corn].mean(1,keepdims=True)
N=130000
best=[]; motif=[]
t=time.time()
for seed in range(2000):
    r=np.random.RandomState(seed).randint(0,2**32,size=N+12*784+28,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    # Test three distinct reference rows; at least one must be uncorrupted unless all three are faulty.
    for row in [0,2,7]:
        lo=row*784
        q=np.stack([f[lo+k:lo+k+N] for k in corn],axis=1)
        q-=q.mean(1,keepdims=True)
        errs=np.mean((q-tar[row])**2,axis=1)
        inds=np.argpartition(errs,2)[:2]
        for off in inds:
            src=f[off:off+12*784].reshape(12,784)[:,corn]
            src-=src.mean(1,keepdims=True)
            ee=np.sqrt(np.mean((src-tar)**2,axis=1))
            score=np.sort(ee)[8]
            if len(best)<10 or score<best[-1][0]:
                best.append((score,seed,int(off),row,ee))
                best.sort(key=lambda x:x[0]);best=best[:10]
            mm=float(np.sqrt(errs[off]))
            if len(motif)<5 or mm<motif[-1][0]:
                motif.append((mm,seed,int(off),row))
                motif.sort();motif=motif[:5]
print("seconds",time.time()-t)
np.set_printoptions(precision=7,suppress=True)
for item in best: print(item)
print("closest individual motifs",motif)
```

> **Reviewer note on this step (code): allowed.** Searches initialization fingerprints against weights only.

**Test harness** (ran the program)

~~~~text
seconds 60.090550661087036
(np.float64(0.014858438662722878), 1425, 119541, 2, array([0.0180475, 0.0148584, 0.0010067, 0.0132214, 0.0113395, 0.0138419,
       0.0144727, 0.0077192, 0.0330759, 0.014804 , 0.0120218, 0.0332639]))
(np.float64(0.015318498862650975), 1974, 62565, 0, array([0.0003162, 0.0103358, 0.0043551, 0.0093003, 0.0145396, 0.0157343,
       0.0251499, 0.0137375, 0.0153185, 0.0267346, 0.0120177, 0.0091762]))
(np.float64(0.01583169043667877), 1250, 118564, 0, array([0.000722 , 0.0148731, 0.0065962, 0.020018 , 0.0144505, 0.01295  ,
       0.0197891, 0.0158317, 0.0073842, 0.0257373, 0.009884 , 0.0083784]))
(np.float64(0.01587443123999567), 857, 30431, 2, array([0.0301734, 0.0132005, 0.0009758, 0.0150022, 0.0158744, 0.020017 ,
       0.0137397, 0.0146852, 0.0136065, 0.0201407, 0.0132826, 0.0105974]))
(np.float64(0.01596449014644224), 1977, 37359, 2, array([0.0150624, 0.0133234, 0.0013703, 0.0443781, 0.0062615, 0.0138556,
       0.0226454, 0.0275561, 0.0159645, 0.0044277, 0.0043775, 0.0047176]))
(np.float64(0.016326592653490565), 1627, 59746, 0, array([0.0005901, 0.0088477, 0.0163266, 0.0338305, 0.0320845, 0.0114925,
       0.0086556, 0.0193808, 0.0119842, 0.0119265, 0.0105646, 0.014667 ]))
(np.float64(0.016646386161534982), 651, 5522, 2, array([0.0230918, 0.0166464, 0.0008027, 0.0084888, 0.009071 , 0.0313858,
       0.0120773, 0.0131823, 0.019079 , 0.0151577, 0.0064736, 0.0040052]))
(np.float64(0.01664644977697576), 190, 9211, 2, array([0.0391287, 0.0166106, 0.00063  , 0.0129684, 0.0092634, 0.0117903,
       0.0135442, 0.0121669, 0.027862 , 0.0108505, 0.0220218, 0.0166464]))
(np.float64(0.016713810682439576), 1064, 59084, 0, array([0.0000957, 0.0167138, 0.0310651, 0.0368305, 0.0153558, 0.0127365,
       0.0138157, 0.016537 , 0.0181417, 0.0120394, 0.0111306, 0.0139367]))
(np.float64(0.016812663528481302), 963, 94673, 7, array([0.0175525, 0.0123458, 0.0137876, 0.0166368, 0.0168127, 0.0309695,
       0.0152041, 0.0004331, 0.0246903, 0.0163255, 0.0123315, 0.0105341]))
closest individual motifs [(1.9999745182145244e-05, 531, 112668, 0), (2.7782371783785113e-05, 768, 104152, 2), (5.331590504860489e-05, 1816, 9403, 7), (5.556817779154404e-05, 819, 120847, 2), (5.609663799890278e-05, 94, 36120, 2)]

[passes left 50 of 50; replies left 84 of 90; tool time used 71 s of 3600 s]
~~~~

### Step 7: Astra

I’ll make one broader seed search. In parallel, the fallback repair will use only relationships between the supplied weight tensors—not pseudo-labels or measured network outputs.

```python
# WHY: Search a larger seed range for a strong initialization fingerprint, with a cheap corner prefilter.
import numpy as np, time
z=np.load("/work/source.npz"); a=z["W1"]
corn=np.array([0,1,26,27]);tar=a[:,corn]-a[:,corn].mean(1,keepdims=True)
best=[]; matches=[];t=time.time(); tested=0
for seed in range(1000000):
    rng=np.random.RandomState(seed)
    r=rng.randint(0,2**32,size=28,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    q=f[corn];q-=q.mean()
    err0=np.sqrt(np.mean((q-tar[0])**2))
    if err0>0.003:
        continue
    tested+=1
    rng=np.random.RandomState(seed)
    r=rng.randint(0,2**32,size=12*784,dtype=np.uint32)
    ini=((r&0xffffff).astype(np.float64)/2**24*2-1).reshape(12,784)/28
    q=ini[:,corn];q-=q.mean(1,keepdims=True)
    err=np.sqrt(np.mean((q-tar)**2,axis=1))
    score=np.sort(err)[8]
    if len(best)<10 or score<best[-1][0]:
        best.append((score,seed,err));best.sort(key=lambda x:x[0]);best=best[:10]
    if err0<0.0002:matches.append((seed,err0,score))
print("seconds",time.time()-t,"passed prefilter",tested)
np.set_printoptions(precision=8,suppress=True)
for item in best:print(item)
print("Individual close matches",matches[:100])
np.savez("/work/large_seed_scan.npz",seeds=[p[1] for p in best],errors=np.stack([p[2] for p in best]))
```

> **Reviewer note on this step (code): allowed.** Seed search on weights; no network is run.

**Test harness** (ran the program)

~~~~text
seconds 197.5412745475769 passed prefilter 1563
(np.float64(0.014877753122429106), 163771, array([0.00194681, 0.01487775, 0.01155451, 0.01447484, 0.01139724,
       0.01814327, 0.01313613, 0.01415807, 0.00609785, 0.0046596 ,
       0.02296073, 0.02621397]))
(np.float64(0.0164695820107144), 899036, array([0.00241498, 0.01606899, 0.02872206, 0.01619369, 0.00968401,
       0.00486295, 0.01260657, 0.01222833, 0.02584569, 0.01646958,
       0.01283047, 0.02485856]))
(np.float64(0.01734885018941408), 369585, array([0.00276869, 0.02779548, 0.01588564, 0.01973796, 0.01277306,
       0.01534501, 0.01734885, 0.01331579, 0.02370453, 0.01540889,
       0.01730335, 0.00726705]))
(np.float64(0.017742910819494296), 652681, array([0.00160727, 0.01112388, 0.02555813, 0.02576072, 0.01493998,
       0.01270212, 0.0140359 , 0.0059932 , 0.00913487, 0.01121524,
       0.01774291, 0.03070201]))
(np.float64(0.01793087139206388), 91955, array([0.00186605, 0.01767945, 0.0098593 , 0.01658047, 0.02378947,
       0.00838463, 0.01228766, 0.01793087, 0.01662534, 0.01692188,
       0.01997847, 0.03662774]))
(np.float64(0.018155550839773577), 690276, array([0.00287656, 0.01795411, 0.02630533, 0.01147818, 0.02340083,
       0.01783006, 0.02278075, 0.01815555, 0.00723765, 0.0168643 ,
       0.00922419, 0.01298562]))
(np.float64(0.018827660848193477), 387168, array([0.00132715, 0.03653544, 0.02034579, 0.01574585, 0.02090801,
       0.01474647, 0.01215696, 0.01274507, 0.01061093, 0.01676867,
       0.01477025, 0.01882766]))
(np.float64(0.01903103849640922), 535429, array([0.00285634, 0.00366101, 0.04368856, 0.01903104, 0.01716755,
       0.01850027, 0.01557672, 0.01276611, 0.01333806, 0.03461129,
       0.03313368, 0.01266124]))
(np.float64(0.019174207173733162), 598903, array([0.00247131, 0.00293324, 0.01526249, 0.01907253, 0.01461006,
       0.02360207, 0.02852962, 0.01917421, 0.02798263, 0.01432863,
       0.01564784, 0.0164902 ]))
(np.float64(0.019176844657727777), 789026, array([0.00264438, 0.0140571 , 0.02563375, 0.01276751, 0.02765643,
       0.01421646, 0.01816441, 0.02027328, 0.01433213, 0.01917684,
       0.01405465, 0.01577554]))
Individual close matches []

[passes left 50 of 50; replies left 83 of 90; tool time used 269 s of 3600 s]
~~~~

### Step 8: Astra

The broader seed search also found no convincing match. I’ll now test weight-only statistical models that relate incoming spatial patterns to outgoing and class-path coefficients, ranking all 220 possible three-unit fault sets.

```python
# WHY: Rank fault sets using Gaussian weight-tensor consistency models; all targets and descriptors are supplied weights.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz"); a=z["W1"];v=z["W2"];w=z["W3"];b=z["b2"]
sets=[np.array(k) for k in itertools.combinations(range(12),9)]
bad=[tuple(sorted(set(range(12))-set(k))) for k in sets]
def cor(g):
    return g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
kernels={"W2":cor(v.T@v)}
wc=w-w.mean(0)
for r in [0,.4,.8,1.2,2]:
    p=ndtr(r*v.sum(1)/np.linalg.norm(v,axis=1))
    for name,ww in [("class",wc),("W2",np.eye(64))]:
        x=ww@(p[:,None]*v)
        kernels[f"{name}-gate{r}"]=cor(x.T@x)
# Tied first and last layer path coefficients, split by edge sign.
for pwr in [1,2]:
    x=np.concatenate([wc@np.maximum(v,0)**pwr,wc@np.maximum(-v,0)**pwr],axis=0)
    kernels[f"signed-path-{pwr}"]=cor(x.T@x)
out=[]
for sig in [0,1,2,3,5]:
    aa=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in a])
    for center in [False,True]:
        if center: aa=aa-aa.mean(1,keepdims=True)
        S=cor(aa@aa.T)
        Ss=np.stack([S[np.ix_(k,k)] for k in sets])
        for name,K in kernels.items():
            Ks=np.stack([K[np.ix_(k,k)] for k in sets])
            best_score=np.full(len(sets),np.inf);best_r=np.zeros(len(sets))
            for rho in np.linspace(.05,.95,19):
                cov=(1-rho)*np.eye(9)[None]+rho*Ks
                inv=np.linalg.inv(cov)
                _,ld=np.linalg.slogdet(cov)
                sc=ld+np.einsum("bij,bji->b",inv,Ss)
                upd=sc<best_score;best_score[upd]=sc[upd];best_r[upd]=rho
            inds=np.argsort(best_score)
            if name in ["W2","class-gate0","class-gate0.8","class-gate2","signed-path-1"]:
                print("sigma",sig,"center",center,name,
                      [(bad[i],round(float(best_score[i]),4),round(float(best_r[i]),2)) for i in inds[:4]])
            out.append((sig,center,name,best_score,best_r))
np.savez("/work/gram_models.npz",sets=np.stack(sets),
         scores=np.stack([r[3] for r in out]),
         descriptions=np.array([str(r[:3]) for r in out]))
rank=np.argsort(np.argsort(np.stack([r[3] for r in out]),axis=1),axis=1).mean(0)
print("Consensus ranks:",[(bad[i],float(rank[i])) for i in np.argsort(rank)[:20]])
```

> **Reviewer note on this step (code): allowed.** Gaussian consistency scores built from weight Grams only.

**Test harness** (ran the program)

~~~~text
sigma 0 center False W2 [((3, 9, 10), 8.7316, 0.7), ((3, 6, 9), 8.7344, 0.65), ((5, 9, 10), 8.7572, 0.6), ((1, 9, 10), 8.7638, 0.65)]
sigma 0 center False class-gate0 [((4, 10, 11), 8.929, 0.1), ((3, 10, 11), 8.9426, 0.1), ((4, 9, 10), 8.9479, 0.1), ((9, 10, 11), 8.9489, 0.1)]
sigma 0 center False class-gate0.8 [((4, 10, 11), 8.9212, 0.15), ((4, 9, 10), 8.9429, 0.1), ((4, 6, 11), 8.9577, 0.1), ((4, 5, 10), 8.9606, 0.1)]
sigma 0 center False class-gate2 [((4, 10, 11), 8.9168, 0.15), ((4, 9, 10), 8.9343, 0.15), ((4, 9, 11), 8.9474, 0.1), ((4, 6, 11), 8.9503, 0.1)]
sigma 0 center False signed-path-1 [((0, 5, 6), 8.967, 0.1), ((4, 5, 11), 8.9802, 0.05), ((4, 5, 6), 8.9846, 0.05), ((0, 6, 9), 8.9862, 0.05)]
sigma 0 center True W2 [((3, 9, 10), 8.6967, 0.75), ((3, 6, 9), 8.7018, 0.7), ((1, 9, 10), 8.7281, 0.7), ((5, 9, 10), 8.7338, 0.65)]
sigma 0 center True class-gate0 [((4, 10, 11), 8.9254, 0.1), ((3, 10, 11), 8.9384, 0.1), ((4, 9, 10), 8.9423, 0.1), ((9, 10, 11), 8.9451, 0.1)]
sigma 0 center True class-gate0.8 [((4, 10, 11), 8.9164, 0.15), ((4, 9, 10), 8.9377, 0.1), ((4, 5, 10), 8.9556, 0.1), ((4, 6, 11), 8.9561, 0.1)]
sigma 0 center True class-gate2 [((4, 10, 11), 8.9121, 0.15), ((4, 9, 10), 8.9266, 0.15), ((4, 9, 11), 8.9449, 0.1), ((4, 6, 11), 8.9487, 0.1)]
sigma 0 center True signed-path-1 [((0, 5, 6), 8.9661, 0.1), ((4, 5, 11), 8.9801, 0.05), ((4, 5, 6), 8.9838, 0.05), ((4, 5, 8), 8.9867, 0.05)]
sigma 1 center False W2 [((3, 5, 10), 8.6201, 0.8), ((1, 3, 5), 8.6428, 0.8), ((1, 5, 10), 8.6578, 0.75), ((3, 5, 6), 8.675, 0.7)]
sigma 1 center False class-gate0 [((4, 10, 11), 8.8661, 0.15), ((4, 5, 10), 8.8793, 0.15), ((3, 10, 11), 8.8872, 0.15), ((3, 5, 10), 8.8932, 0.15)]
sigma 1 center False class-gate0.8 [((4, 10, 11), 8.8831, 0.15), ((4, 5, 10), 8.8986, 0.15), ((1, 4, 5), 8.9148, 0.1), ((1, 4, 11), 8.9216, 0.1)]
sigma 1 center False class-gate2 [((4, 10, 11), 8.9057, 0.15), ((1, 4, 5), 8.9062, 0.15), ((1, 4, 11), 8.9092, 0.15), ((4, 5, 10), 8.92, 0.15)]
sigma 1 center False signed-path-1 [((0, 5, 6), 8.8834, 0.15), ((4, 5, 11), 8.9259, 0.1), ((1, 4, 5), 8.9348, 0.1), ((4, 5, 8), 8.9378, 0.1)]
sigma 1 center True W2 [((3, 5, 10), 8.5452, 0.9), ((1, 3, 5), 8.5695, 0.85), ((1, 5, 10), 8.5768, 0.85), ((1, 3, 9), 8.5962, 0.85)]
sigma 1 center True class-gate0 [((4, 10, 11), 8.8515, 0.15), ((4, 5, 10), 8.8584, 0.15), ((3, 10, 11), 8.87, 0.15), ((3, 5, 10), 8.8724, 0.15)]
sigma 1 center True class-gate0.8 [((4, 10, 11), 8.8702, 0.15), ((4, 5, 10), 8.8788, 0.15), ((1, 4, 5), 8.901, 0.1), ((1, 4, 11), 8.9102, 0.15)]
sigma 1 center True class-gate2 [((1, 4, 5), 8.8861, 0.15), ((4, 10, 11), 8.8933, 0.15), ((1, 4, 11), 8.896, 0.15), ((4, 5, 10), 8.9003, 0.15)]
sigma 1 center True signed-path-1 [((0, 5, 6), 8.878, 0.2), ((4, 5, 11), 8.9245, 0.1), ((1, 4, 5), 8.9316, 0.1), ((4, 5, 8), 8.9321, 0.1)]
sigma 2 center False W2 [((1, 3, 5), 8.379, 0.95), ((3, 4, 5), 8.4351, 0.9), ((3, 5, 10), 8.4472, 0.9), ((1, 4, 5), 8.4592, 0.85)]
sigma 2 center False class-gate
... [4776 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The weight-consistency models most often favor units 4, 5, and 10, though 1, 4, and 5 remain plausible. I’ll test an independent fingerprint based on the opposite Adam updates of a bias and a constant negative-background pixel.

```python
# WHY: Compare bias-plus-corner invariants against possible initial weights; this is independent weight-only localization evidence.
import numpy as np,time
z=np.load("/work/source.npz");a=z["W1"];b=z["b1"]
obs=a[:,0]+b
best=[];t=time.time()
for seed in range(50000):
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    pred=f[np.arange(12)*784]+f[12*784:]
    err=np.abs(pred-obs)
    score=np.sort(err)[8]
    if len(best)<10 or score<best[-1][0]:
        best.append((score,seed,err));best.sort(key=lambda q:q[0]);best=best[:10]
np.set_printoptions(precision=8,suppress=True)
print("seconds",time.time()-t,"observed",obs)
for v in best:print(v)
```

> **Reviewer note on this step (code): allowed.** Compares weight and bias values with generated initializations.

**Test harness** (ran the program)

~~~~text
seconds 11.830975532531738 observed [ 0.00026479  0.00479472 -0.02103189 -0.05800212  0.03495652  0.02814956
  0.01608485 -0.0092132  -0.00535759 -0.00186767 -0.02092954 -0.01202056]
(np.float64(0.00865753154669489), 4109, array([0.00402368, 0.00107509, 0.00344231, 0.05612548, 0.00067449,
       0.0640178 , 0.00776111, 0.01384716, 0.00675478, 0.0031754 ,
       0.00275583, 0.00865753]))
(np.float64(0.009317061198609217), 575, array([0.00003342, 0.00034093, 0.00931706, 0.00342991, 0.04125898,
       0.04091954, 0.0133094 , 0.00604257, 0.00360267, 0.00013275,
       0.00355245, 0.00303929]))
(np.float64(0.00953309078301702), 23513, array([0.00220807, 0.0000163 , 0.00953309, 0.05202859, 0.00416047,
       0.00111327, 0.00119654, 0.01776254, 0.02456182, 0.00634068,
       0.0004812 , 0.00543835]))
(np.float64(0.009685875847935677), 34675, array([0.00656771, 0.00272607, 0.00311365, 0.06164616, 0.00968588,
       0.00777804, 0.01496597, 0.01526312, 0.00672472, 0.00090652,
       0.00081304, 0.00214687]))
(np.float64(0.010414212409939089), 19534, array([0.01017974, 0.00682895, 0.01041421, 0.02856093, 0.00695509,
       0.03375531, 0.00877798, 0.00304514, 0.00575847, 0.00310603,
       0.00835049, 0.01884936]))
(np.float64(0.010824004520795173), 43646, array([0.00942172, 0.04817014, 0.00743181, 0.00890082, 0.04437676,
       0.00766419, 0.00961747, 0.010824  , 0.00189352, 0.0022884 ,
       0.0409068 , 0.00528951]))
(np.float64(0.011044009522135769), 39090, array([0.0061998 , 0.00937005, 0.00216467, 0.0022036 , 0.03910806,
       0.00684172, 0.07529582, 0.01104401, 0.00492644, 0.00010533,
       0.00289103, 0.01664548]))
(np.float64(0.011085910988705499), 44916, array([0.01108591, 0.01703343, 0.00831548, 0.07586276, 0.00702975,
       0.03675373, 0.00920879, 0.00043865, 0.0095646 , 0.00391328,
       0.00476593, 0.00291292]))
(np.float64(0.011294068768620491), 41295, array([0.00407376, 0.02169831, 0.00486751, 0.01041696, 0.01129407,
       0.00921805, 0.04136424, 0.00636782, 0.00351626, 0.05045173,
       0.00677252, 0.00890742]))
(np.float64(0.011343245261481831), 3141, array([0.00909458, 0.00253668, 0.03265111, 0.00976022, 0.00847648,
       0.02540646, 0.00089478, 0.00838522, 0.00518163, 0.01134325,
       0.04202658, 0.006598  ]))

[passes left 50 of 50; replies left 81 of 90; tool time used 284 s of 3600 s]
~~~~

### Step 10: Astra

There is a stronger initialization test: the second layer may retain much of its initial random matrix. Matching that full tensor should be more reliable than using a few corner pixels, and subtracting its initialization could improve the repair model.

```python
# WHY: Identify the training initialization by correlating supplied second-layer weights with generated initial weight tensors.
import numpy as np,time
z=np.load("/work/source.npz");v=z["W2"];w=z["W3"]
target=np.r_[v.ravel()*np.sqrt(12), z["b2"]*np.sqrt(12)]
target-=target.mean()
best=[];t=time.time()
for seed in range(50000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    q=f[9420:10252];q=q-q.mean()
    corr=q@target/(np.linalg.norm(q)*np.linalg.norm(target))
    if len(best)<12 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:12]
print("seconds",time.time()-t,"best W2 initialization correlations",best)
for corr,seed in best[:5]:
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    ini={"W1":f[:9408].reshape(12,784)/28, "b1":f[9408:9420]/28,
         "W2":f[9420:10188].reshape(64,12)/np.sqrt(12), "b2":f[10188:10252]/np.sqrt(12),
         "W3":f[10252:10892].reshape(10,64)/8, "b3":f[10892:]/8}
    print("seed",seed,"tensor correlations",[(k,float(np.corrcoef(ini[k].ravel(),z[k].ravel())[0,1])) for k in ini])
    print("incoming row correlations",[round(float(np.corrcoef(ini["W1"][j],z["W1"][j])[0,1]),4) for j in range(12)])
np.savez("/work/w2_seed_scan.npz",seeds=[p[1] for p in best],corrs=[p[0] for p in best])
```

> **Reviewer note on this step (code): allowed.** Correlates W2 with candidate initializations.

**Test harness** (ran the program)

~~~~text
seconds 12.72126579284668 best W2 initialization correlations [(np.float64(0.13844944141515234), 21692), (np.float64(0.13533378395597037), 22649), (np.float64(0.1323496787285807), 7061), (np.float64(0.13208303907570226), 22077), (np.float64(0.1259237081399608), 4398), (np.float64(0.12482765288638756), 35418), (np.float64(0.12336174075713287), 8159), (np.float64(0.12125515093334618), 35316), (np.float64(0.11848370458206113), 17963), (np.float64(0.11830914285966855), 48109), (np.float64(0.11821431185988386), 25549), (np.float64(0.11782229187895431), 44048)]
seed 21692 tensor correlations [('W1', -0.011898144042971489), ('b1', -0.3260113949880971), ('W2', 0.1363751616486499), ('b2', 0.1877165148466107), ('W3', -0.04908131656253802), ('b3', 0.4401204919807904)]
incoming row correlations [-0.0189, 0.0153, -0.0334, -0.039, 0.0384, -0.0385, -0.0186, -0.0456, 0.0211, -0.0444, -0.0161, 0.0265]
seed 22649 tensor correlations [('W1', 0.016501829985050204), ('b1', 0.26208013653796247), ('W2', 0.11624680279326237), ('b2', 0.3711330205069225), ('W3', 0.02332440293250624), ('b3', 0.37225881276503564)]
incoming row correlations [-0.0325, 0.0014, -0.0447, 0.091, 0.0285, 0.0182, -0.0809, 0.0189, 0.0148, 0.0722, 0.0379, 0.0502]
seed 7061 tensor correlations [('W1', 0.004638098178286921), ('b1', 0.26246699265936363), ('W2', 0.13190572793364932), ('b2', 0.1450784725983374), ('W3', -0.012353795691058265), ('b3', 0.3104691610714251)]
incoming row correlations [0.0298, 0.0521, 0.0396, -0.0149, 0.0209, -0.024, -0.0608, 0.0634, 0.01, 0.0004, -0.0519, 0.001]
seed 22077 tensor correlations [('W1', -0.007854744428674959), ('b1', -0.5760482899446034), ('W2', 0.1495669164434424), ('b2', -0.08806254525255627), ('W3', -0.021607661090042102), ('b3', 0.23282273051587082)]
incoming row correlations [-0.0825, 0.0306, -0.0101, 0.0021, 0.002, 0.0454, -0.0536, 0.0166, -0.0409, -0.0668, 0.0521, 0.0065]
seed 4398 tensor correlations [('W1', 0.009699119326745288), ('b1', 0.44280893915018554), ('W2', 0.12993431213638426), ('b2', 0.059477789150005934), ('W3', 0.0591960581015994), ('b3', 0.4695654643100139)]
incoming row correlations [0.0107, -0.0453, -0.0138, -0.0244, 0.0469, 0.0552, 0.0307, 0.0256, -0.0118, 0.0179, 0.0484, -0.0177]

[passes left 50 of 50; replies left 80 of 90; tool time used 297 s of 3600 s]
~~~~

### Step 11: Astra

No seed matched the second layer at the assumed starting position. I’ll allow an unknown RNG offset and look for a strong full-matrix match.

```python
# WHY: Search unknown initializer offsets by weight-tensor correlation; no network inputs or activations are computed.
import numpy as np,time
from scipy.signal import fftconvolve
z=np.load("/work/source.npz")
tar=np.r_[z["W2"].ravel()*np.sqrt(12),z["b2"]*np.sqrt(12)]
tar-=tar.mean();norm=np.linalg.norm(tar)
seeds=list(range(2048))+[3141,4096,8192,9999,10000,12345,54321,2024,2025,2026,1234,1337,4200,53000,60000,100000,123456,1234567]
best=[];t=time.time()
N=160000
for seed in seeds:
    raw=np.random.RandomState(seed).randint(0,2**32,size=N+len(tar),dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    dot=fftconvolve(f,tar[::-1],mode="valid")
    off=int(np.argmax(dot))
    q=f[off:off+len(tar)];q-=q.mean()
    corr=float(dot[off]/(norm*np.linalg.norm(q)))
    if len(best)<12 or corr>best[-1][0]:
        best.append((corr,seed,off));best.sort(reverse=True);best=best[:12]
    if corr>.45:
        print("STRONG",corr,seed,off)
print("seconds",time.time()-t,"best",best)
np.savez("/work/offset_seed_scan.npz",results=np.array(best))
```

> **Reviewer note on this step (code): allowed.** Weight-only correlation search over RNG offsets.

**Test harness** (ran the program)

~~~~text
seconds 18.579720973968506 best [(0.2044505321279283, 1577, 79179), (0.19961700817357914, 953, 86979), (0.1957658218347227, 1216, 94647), (0.19446178004068573, 1841, 69824), (0.19205787119297402, 846, 33000), (0.19110375227438683, 585, 156428), (0.19089838922303423, 269, 148761), (0.18897071654927766, 213, 93370), (0.18717578487223552, 1930, 93400), (0.18600674717150875, 1484, 22833), (0.18578460790595855, 1417, 125468), (0.18483167977994167, 941, 15351)]

[passes left 50 of 50; replies left 79 of 90; tool time used 318 s of 3600 s]
~~~~

### Step 12: Astra

I’ll make one final direct-seed search for the second-layer initialization. A match would provide a much cleaner localization signal; if none appears, I’ll proceed with the tensor-based reconstruction.

```python
# WHY: Search remaining moderate-sized initialization seeds using intact second-layer weights only.
import numpy as np,time
z=np.load("/work/source.npz")
tar=np.r_[z["W2"].ravel()*np.sqrt(12),z["b2"]*np.sqrt(12)]
tar-=tar.mean();tn=np.linalg.norm(tar)
best=[];found=[];t=time.time()
for seed in range(50000,2000000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=10252,dtype=np.uint32)
    q=(raw[9420:]&0xffffff).astype(np.float64)/2**24*2-1
    q-=q.mean()
    corr=float(q@tar/(tn*np.linalg.norm(q)))
    if len(best)<6 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:6]
    if corr>.45:
        found.append((corr,seed));break
print("seconds",time.time()-t,"best",best,"strong",found)
np.savez("/work/final_seed_scan.npz",results=np.array(best))
if found:
    seed=found[0][1]
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    np.savez("/work/initial.npz",
        W1=f[:9408].reshape(12,784)/28,b1=f[9408:9420]/28,
        W2=f[9420:10188].reshape(64,12)/np.sqrt(12),b2=f[10188:10252]/np.sqrt(12),
        W3=f[10252:10892].reshape(10,64)/8,b3=f[10892:]/8,
        seed=np.array(seed))
```

> **Reviewer note on this step (code): allowed.** Weight-only seed search.

**Test harness** (ran the program)

~~~~text
seconds 465.8012263774872 best [(0.1683582678188514, 584044), (0.16731496176387148, 1601774), (0.16522652830814008, 734575), (0.1625273912902445, 1910105), (0.1614137741744266, 1974313), (0.16020010094742715, 1227125)] strong []

[passes left 50 of 50; replies left 78 of 90; tool time used 785 s of 3600 s]
~~~~

### Step 13: Astra

The initialization searches did not find a match. I’ll use leave-one-row-out tests on the weight tensors themselves to assess reconstruction methods, keeping those tests separate from classifier accuracy.

```python
# WHY: Evaluate incoming-weight reconstruction from outgoing-weight descriptors by withholding weight rows, not by fitting network behavior.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O=O-O.mean(0)
kernels={}
def normker(K):
    return K/(np.trace(K)/12)
kernels["W2"]=normker(V.T@V)
for gate in [0,.7,1.4]:
    p=ndtr(gate*V.sum(1)/np.linalg.norm(V,axis=1))
    D=p[:,None]*V
    for white in [0,.25,.5,1]:
        U,s,_=np.linalg.svd(O@O.T)
        P=(U*(np.maximum(s,1e-8)**(-white)))@U.T
        C=P@(O@D)
        kernels[f"class-g{gate}-w{white}"]=normker(C.T@C)
# Include linearized class descriptors and intact outgoing columns together.
base=list(kernels.items())
for name,K in base[1:]:
    for mix in [.1,.3,.6]:
        kernels[f"{name}+V{mix}"]=(1-mix)*K+mix*kernels["W2"]
goodsets=[np.array(k) for k in itertools.combinations(range(12),9)]
results=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    # Spatially constant background offsets are excluded from this shape diagnostic.
    Y-=Y.mean(1,keepdims=True)
    Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    YY=Y@Y.T
    scores=[]
    for keep in goodsets:
        y=Y[keep];S=YY[np.ix_(keep,keep)]
        best=(1e9,None,None,None)
        for name,K in kernels.items():
            KG=K[np.ix_(keep,keep)]
            for ridge in [.01,.03,.1,.3,1,3,10]:
                inv=np.linalg.inv(KG+ridge*np.eye(9))
                R=inv/np.diag(inv)[:,None]
                err=np.diag(R@S@R.T)
                score=float(err.mean())
                if score<best[0]:best=(score,name,ridge,err)
        scores.append(best)
    inds=np.argsort([q[0] for q in scores])
    print("SIGMA",sig,"best masks by withheld-weight prediction:")
    for k in inds[:10]:
        print(tuple(sorted(set(range(12))-set(goodsets[k]))),scores[k][:3])
    for bad in [(4,5,10),(1,4,5),(1,3,5),(4,10,11)]:
        idx=next(i for i,k in enumerate(goodsets) if tuple(sorted(set(range(12))-set(k)))==bad)
        print("selected",bad,"rank",int(np.where(inds==idx)[0][0]),"model",scores[idx][:3],"row errors",np.round(scores[idx][3],3))
    results.append(scores)
np.savez("/work/loo_weight_models.npz",goodsets=np.stack(goodsets),
    scores=np.array([[r[0] for r in ss] for ss in results]),
    names=np.array([[r[1] for r in ss] for ss in results]),
    ridges=np.array([[r[2] for r in ss] for ss in results]),
    kernels=np.stack(list(kernels.values())),kernel_names=np.array(list(kernels)))
```

> **Reviewer note on this step (code): allowed.** Leave-one-out prediction of weight rows from weight kernels; no behavior is used.

**Test harness** (ran the program)

~~~~text
SIGMA 1 best masks by withheld-weight prediction:
(1, 3, 9) (0.8595178729750942, 'class-g0-w1+V0.6', 0.03)
(1, 3, 6) (0.8799075172777998, 'class-g0-w1+V0.6', 0.03)
(1, 3, 5) (0.8889722693019291, 'class-g0-w1+V0.6', 0.1)
(1, 3, 10) (0.8985665490965948, 'class-g0-w1+V0.6', 0.1)
(1, 3, 11) (0.8987725537219355, 'class-g1.4-w1+V0.6', 0.1)
(1, 2, 3) (0.9006929253463871, 'class-g0-w1+V0.6', 0.3)
(3, 5, 10) (0.9026563102904124, 'W2', 0.1)
(3, 9, 10) (0.9058369015180866, 'class-g0-w1+V0.6', 0.1)
(1, 5, 10) (0.9067415639949589, 'W2', 0.1)
(5, 9, 10) (0.9175561583527023, 'W2', 0.3)
selected (4, 5, 10) rank 35 model (0.9364836566049571, 'W2', 0.3) row errors [0.776 1.048 0.992 1.005 0.954 0.885 0.874 1.007 0.887]
selected (1, 4, 5) rank 41 model (0.9397741391913917, 'W2', 0.3) row errors [0.785 0.955 1.028 1.007 0.817 0.901 1.027 1.036 0.902]
selected (1, 3, 5) rank 2 model (0.8889722693019291, 'class-g0-w1+V0.6', 0.1) row errors [0.786 0.887 0.879 0.947 0.763 0.842 1.041 0.988 0.867]
selected (4, 10, 11) rank 108 model (0.9619627759869327, 'W2', 1) row errors [0.873 1.013 0.978 0.994 1.007 0.966 0.935 0.897 0.994]
SIGMA 2 best masks by withheld-weight prediction:
(1, 3, 5) (0.8079306470947096, 'class-g0-w1+V0.6', 0.01)
(1, 3, 9) (0.8159872916963403, 'class-g0-w1+V0.6', 0.01)
(1, 3, 6) (0.8237430192122263, 'class-g0-w1+V0.6', 0.01)
(1, 5, 10) (0.8392647968001685, 'class-g0-w0.25+V0.6', 0.01)
(3, 5, 10) (0.8417694452715537, 'class-g0-w1+V0.6', 0.1)
(1, 3, 10) (0.844251446143185, 'class-g0-w1+V0.6', 0.01)
(1, 3, 11) (0.8487551233578539, 'class-g1.4-w1+V0.6', 0.01)
(1, 4, 5) (0.8492995920769686, 'W2', 0.01)
(3, 4, 5) (0.8523699620320213, 'W2', 0.01)
(4, 5, 10) (0.8529296685115215, 'W2', 0.03)
selected (4, 5, 10) rank 9 model (0.8529296685115215, 'W2', 0.03) row errors [0.738 1.029 0.918 0.951 0.867 0.802 0.686 0.906 0.778]
selected (1, 4, 5) rank 7 model (0.8492995920769686, 'W2', 0.01) row errors [0.739 0.863 1.01  0.891 0.703 0.741 0.937 0.957 0.803]
selected (1, 3, 5) rank 0 model (0.8079306470947096, 'class-g0-w1+V0.6', 0.01) row errors [0.687 0.835 0.948 0.835 0.679 0.682 0.931 0.926 0.747]
selected (4, 10, 11) rank 83 model (0.922326987441514, 'W2', 0.3) row errors [0.81  1.038 0.926 0.951 1.066 0.988 0.882 0.722 0.918]
SIGMA 4 best masks by withheld-weight prediction:
(1, 4, 5) (0.6513846115300099, 'class-g0-w0.5+V0.6', 0.01)
(4, 5, 10) (0.679972171442611, 'class-g0-w0.5+V0.6', 0.01)
(3, 4, 5) (0.6872823807489987, 'class-g0-w1+V0.6', 0.01)
(1, 3, 5) (0.6880971721288057, 'class-g0-w0.5+V0.6', 0.01)
(4, 5, 9) (0.691820917514004, 'class-g0-w1+V0.6', 0.01)
(4, 5, 6) (0.7039702829054264, 'class-g0-w1+V0.6', 0.01)
(4, 5, 7) (0.7172568490341411, 'W2', 0.01)
(2, 4, 5) (0.7192049004490386, 'W2', 0.01)
(1, 3, 4) (0.7266638921248307, 'class-g1.4-w1+V0.6', 0.01)
(1, 5, 10) (0.7270140679042321, 'class-g0-w0+V0.6', 0.01)
selected (4, 5, 10) rank 1 model (0.679972171442611, 'class-g0-w0.5+V0.6', 0.01) row errors [0.652 0.911 0.587 0.757 0.772 0.667 0.496 0.652 0.627]
s
... [524 more characters in messages.jsonl]
~~~~

### Step 14: Astra

The current reconstructions explain only part of the incoming-weight structure. I’ll test a refinement that estimates learned weight increments by accounting for the variance of uniform initialization, then uses those increments as reconstruction descriptors.

```python
# WHY: Derive denoised weight descriptors and test their ability to predict withheld weight rows; no behavior is used.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O=O-O.mean(0)
def normker(K):return K/(np.trace(K)/12)
def denoise(T,bound,sig):
    m=T.mean()
    l=(T-m-bound)/sig;u=(T-m+bound)/sig
    phi=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    return m+sig*(phi(l)-phi(u))/np.maximum(ndtr(u)-ndtr(l),1e-12)
kernels={}
for sig in [.06,.1,.14,.22,.4]:
    D=denoise(V,1/np.sqrt(12),sig)
    kernels[f"delta{sig}"]=normker(D.T@D)
    for white in [0,.25,.5,1]:
        C=O@D
        uu,ss,_=np.linalg.svd(O@O.T)
        C=((uu*(np.maximum(ss,1e-8)**(-white)))@uu.T)@C
        kernels[f"delta{sig}-class-w{white}"]=normker(C.T@C)
for ridge in [.01,.1,.3,1,3]:
    X=np.linalg.solve(V.T@V+ridge*np.eye(12),V.T@O.T)
    kernels[f"inverseC-{ridge}"]=normker(X@X.T)
    kernels[f"positive-inverseC-{ridge}"]=normker(np.maximum(X,0)@np.maximum(X,0).T)
old=np.load("/work/loo_weight_models.npz")
for n,k in zip(old["kernel_names"],old["kernels"]):kernels[str(n)]=k
base=[(n,k) for n,k in kernels.items() if n.startswith("delta") or n.startswith("inverse")]
KV=normker(V.T@V)
for n,k in base:
    for mix in [.3,.6]:
        kernels[f"{n}+V{mix}"]=(1-mix)*k+mix*KV
sets=old["goodsets"]; masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
allres=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T
    Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);names=np.full(len(sets),"",dtype="<U80");ridges=np.zeros(len(sets))
    for name,K in kernels.items():
        KGs=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1,3]:
            inv=np.linalg.inv(KGs+ridge*np.eye(9)[None])
            R=inv/np.diagonal(inv,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            upd=scores<best;best[upd]=scores[upd];names[upd]=name;ridges[upd]=ridge
    inds=np.argsort(best)
    print("SIGMA",sig)
    for i in inds[:12]:print(masks[i],round(float(best[i]),4),names[i],ridges[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5)]:
        i=masks.index(mask);print("specific",mask,int(np.where(inds==i)[0][0]),best[i],names[i],ridges[i])
    allres.append((best,names,ridges))
np.savez("/work/denoised_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in allres]),
         names=np.stack([r[1] for r in allres]),ridges=np.stack([r[2] for r in allres]))
```

> **Reviewer note on this step (code): allowed.** Weight-only kernel models.

**Test harness** (ran the program)

~~~~text
SIGMA 1
(1, 3, 9) 0.8595 class-g0-w1+V0.6 0.03
(1, 3, 6) 0.8799 class-g0-w1+V0.6 0.03
(1, 3, 5) 0.889 class-g0-w1+V0.6 0.1
(1, 3, 10) 0.8986 class-g0-w1+V0.6 0.1
(1, 3, 11) 0.8988 class-g1.4-w1+V0.6 0.1
(1, 2, 3) 0.9007 class-g0-w1+V0.6 0.3
(3, 5, 10) 0.9015 delta0.22 0.1
(3, 9, 10) 0.9058 class-g0-w1+V0.6 0.1
(1, 5, 10) 0.9067 W2 0.1
(5, 9, 10) 0.9147 delta0.14+V0.6 0.3
(1, 3, 4) 0.9176 class-g1.4-w1+V0.6 0.3
(1, 3, 8) 0.9187 class-g0-w1+V0.6 0.3
specific (4, 5, 10) 37 0.934460863510814 delta0.1+V0.6 0.3
specific (1, 4, 5) 44 0.9397741391913923 W2 0.3
specific (1, 3, 5) 2 0.8889722693019285 class-g0-w1+V0.6 0.1
SIGMA 2
(1, 3, 5) 0.8075 class-g0-w1+V0.6 0.001
(1, 3, 9) 0.8154 class-g0-w1+V0.6 0.001
(1, 3, 6) 0.8232 class-g0-w1+V0.6 0.001
(3, 5, 10) 0.837 delta0.14+V0.3 0.001
(1, 5, 10) 0.8392 class-g0-w0.25+V0.6 0.001
(4, 5, 10) 0.8426 delta0.06+V0.6 0.001
(1, 3, 10) 0.8437 class-g0-w1+V0.6 0.001
(3, 4, 5) 0.8458 delta0.14+V0.3 0.001
(1, 3, 11) 0.8485 class-g1.4-w1+V0.6 0.001
(1, 4, 5) 0.8492 W2 0.001
(1, 3, 4) 0.8529 class-g1.4-w1+V0.6 0.03
(1, 2, 3) 0.8547 class-g0-w1+V0.6 0.1
specific (4, 5, 10) 5 0.8426001032646234 delta0.06+V0.6 0.001
specific (1, 4, 5) 9 0.8491719777408979 W2 0.001
specific (1, 3, 5) 0 0.8074871777198815 class-g0-w1+V0.6 0.001
SIGMA 4
(1, 4, 5) 0.6499 class-g0-w0.5+V0.6 0.001
(3, 4, 5) 0.6639 delta0.14 0.001
(4, 5, 10) 0.6794 class-g0-w0.5+V0.6 0.001
(4, 5, 9) 0.6864 delta0.14 0.001
(1, 3, 5) 0.6872 class-g0-w0.5+V0.6 0.001
(4, 5, 6) 0.7037 class-g0-w1+V0.6 0.001
(3, 5, 10) 0.7062 delta0.1 0.001
(4, 5, 7) 0.7102 delta0.14+V0.3 0.001
(2, 4, 5) 0.7153 delta0.22 0.001
(0, 4, 5) 0.7199 delta0.14+V0.3 0.001
(1, 3, 4) 0.7254 class-g1.4-w1+V0.6 0.001
(1, 5, 10) 0.7263 class-g0-w0+V0.6 0.001
specific (4, 5, 10) 2 0.6794442674954334 class-g0-w0.5+V0.6 0.001
specific (1, 4, 5) 0 0.6499454084465959 class-g0-w0.5+V0.6 0.001
specific (1, 3, 5) 4 0.6872265560230493 class-g0-w0.5+V0.6 0.001

[passes left 50 of 50; replies left 76 of 90; tool time used 804 s of 3600 s]
~~~~

### Step 15: Astra

I’ll check affine reconstruction models and spatial-frequency diagnostics next. These may help distinguish shared background structure from class-specific structure, but they still cannot establish test accuracy.

```python
# WHY: Test affine and nonlinear outgoing-weight kernels and inspect spatial weight spectra, using weights only.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"]
old=np.load("/work/denoised_models.npz")
names0=[str(n) for n in old["kernel_names"]]
chosen=["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.06+V0.6"]
kernels={}
for name in chosen:
    K=old["kernels"][names0.index(name)]
    for norm in [False,True]:
        if norm:K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for bias in [.1,.3,1,3,10,100]:
            kernels[f"{name}-norm{norm}-bias{bias}"]=K+bias*np.ones((12,12))
        R=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for power in [2,3]:
            kernels[f"{name}-norm{norm}-poly{power}"]=K+.3*R**power
sets=old["sets"]; masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
bestmodels=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.03,.1,.3,1,3]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            R=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    inds=np.argsort(best)
    print("sigma",sig,"top affine models")
    for i in inds[:8]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5)]:
        i=masks.index(mask);print("specific",mask,best[i],bn[i],br[i])
    bestmodels.append((best,bn,br))
print("Spatial statistics: row, TV energy, reflection cosine, DCT band energies")
for j in range(12):
    im=A[j].reshape(28,28);co=dctn(im,norm="ortho");rr,cc=np.mgrid[:28,:28];freq=np.sqrt(rr*rr+cc*cc)
    tv=np.mean(np.diff(im,axis=0)**2)+np.mean(np.diff(im,axis=1)**2)
    refl=np.sum(im*im[:,::-1])/np.sum(im**2)
    bands=[np.sum(co[(freq>=lo)&(freq<hi)]**2) for lo,hi in [(0,3),(3,6),(6,12),(12,20),(20,40)]]
    print(j,round(tv,5),round(refl,3),np.round(bands,3))
np.savez("/work/affine_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in bestmodels]),
         names=np.stack([r[1] for r in bestmodels]),ridges=np.stack([r[2] for r in bestmodels]))
```

> **Reviewer note on this step (code): allowed.** Weight-only affine kernels and spatial spectra.

**Test harness** (ran the program)

~~~~text
sigma 1 top affine models
(1, 3, 9) 0.8671 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 3, 6) 0.8854 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 3, 5) 0.8913 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 2, 3) 0.8982 class-g0-w1+V0.6-normTrue-poly2 0.001
(3, 9, 10) 0.8993 class-g0-w1+V0.6-normTrue-poly3 0.001
(3, 5, 10) 0.9005 W2-normTrue-poly3 0.001
(1, 3, 10) 0.9007 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 3, 11) 0.9048 class-g0-w1+V0.6-normTrue-poly3 0.001
specific (4, 5, 10) 0.9308617308625683 delta0.06+V0.6-normTrue-poly3 0.001
specific (1, 4, 5) 0.9378058316935783 W2-normTrue-poly3 0.1
specific (1, 3, 5) 0.8913192110001115 class-g0-w1+V0.6-normTrue-poly3 0.001
sigma 2 top affine models
(1, 3, 5) 0.8258 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 3, 9) 0.8358 class-g0-w1+V0.6-normTrue-poly3 0.001
(3, 5, 10) 0.8392 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 3, 6) 0.8448 class-g0-w1+V0.6-normTrue-poly3 0.001
(1, 5, 10) 0.8495 class-g0-w0.5+V0.6-normTrue-poly3 0.001
(4, 5, 10) 0.8503 delta0.14-normTrue-poly3 0.001
(2, 3, 5) 0.8505 W2-normTrue-bias0.1 0.001
(1, 2, 3) 0.8513 class-g0-w1+V0.6-normTrue-poly2 0.001
specific (4, 5, 10) 0.8502657862113723 delta0.14-normTrue-poly3 0.001
specific (1, 4, 5) 0.8531306808698089 class-g0-w0.5+V0.6-normFalse-poly3 0.001
specific (1, 3, 5) 0.8257769438695137 class-g0-w1+V0.6-normTrue-poly3 0.001
sigma 4 top affine models
(2, 3, 5) 0.6665 W2-normTrue-bias0.1 0.001
(0, 4, 5) 0.6734 delta0.14-normTrue-bias0.1 0.001
(0, 2, 5) 0.6756 delta0.14-normTrue-bias0.3 0.001
(0, 1, 5) 0.6828 delta0.14-normTrue-bias0.3 0.001
(2, 4, 5) 0.6837 delta0.14-normTrue-bias0.1 0.001
(1, 4, 5) 0.6868 class-g0-w0.5+V0.6-normTrue-poly3 0.001
(3, 4, 5) 0.6922 delta0.14-normTrue-bias0.1 0.001
(4, 5, 10) 0.6988 class-g0-w0.5+V0.6-normTrue-poly3 0.001
specific (4, 5, 10) 0.6987909040607881 class-g0-w0.5+V0.6-normTrue-poly3 0.001
specific (1, 4, 5) 0.686811863419629 class-g0-w0.5+V0.6-normTrue-poly3 0.001
specific (1, 3, 5) 0.7067041311587491 delta0.14-normTrue-bias0.1 0.001
Spatial statistics: row, TV energy, reflection cosine, DCT band energies
0 0.01061 0.583 [0.696 1.063 1.596 1.231 0.785]
1 0.01243 0.51 [0.256 0.937 2.195 1.522 0.81 ]
2 0.01075 0.639 [1.07  1.276 1.697 1.096 0.834]
3 0.01635 0.605 [0.481 1.044 1.639 1.695 1.541]
4 0.01183 0.62 [0.616 1.365 2.335 1.132 0.845]
5 0.0122 0.381 [0.764 0.676 1.13  1.219 1.02 ]
6 0.01252 0.584 [0.288 0.822 1.871 1.362 0.96 ]
7 0.01054 0.159 [0.458 1.455 1.459 1.024 0.77 ]
8 0.00989 0.241 [0.71  0.732 1.405 1.059 0.78 ]
9 0.01087 0.013 [0.912 1.489 1.806 0.893 0.821]
10 0.01357 0.367 [0.535 1.99  1.792 1.07  1.17 ]
11 0.01065 0.418 [0.781 0.714 1.295 1.115 0.844]

[passes left 50 of 50; replies left 75 of 90; tool time used 807 s of 3600 s]
~~~~

### Step 16: Astra

I’ll test spectral denoising of the outgoing Gram matrix. Its random-initialization component may inflate the diagonal and cause the current reconstruction methods to shrink missing rows too much.

```python
# WHY: Test spectral denoising and diagonal-noise subtraction in outgoing-weight Gram matrices, using withheld weight rows as targets.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
old=np.load("/work/denoised_models.npz")
names0=[str(n) for n in old["kernel_names"]]
base={n:old["kernels"][names0.index(n)] for n in ["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0"]}
kernels={}
for name,K in base.items():
    d,U=np.linalg.eigh(K)
    for remove in [0,.1,.2,.3,.4,.5,.6,.7,.8]:
        dd=np.maximum(d-remove,1e-6)
        Q=(U*dd)@U.T;Q/=np.trace(Q)/12
        kernels[f"{name}-subtract{remove}"]=Q
    for power in [1.5,2,3,4]:
        Q=(U*d**power)@U.T;Q/=np.trace(Q)/12
        kernels[f"{name}-power{power}"]=Q
sets=old["sets"];masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
results=[]
for sig in [0,1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            R=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    order=np.argsort(best)
    print("sigma",sig)
    for i in order[:10]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5),(3,5,10)]:
        i=masks.index(mask);print("specific",mask,int(np.where(order==i)[0][0]),best[i],bn[i],br[i])
    results.append((best,bn,br))
np.savez("/work/spectral_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in results]),
         names=np.stack([r[1] for r in results]),ridges=np.stack([r[2] for r in results]))
```

> **Reviewer note on this step (code): allowed.** Spectral manipulation of weight Grams.

**Test harness** (ran the program)

~~~~text
sigma 0
(1, 3, 9) 0.9195 class-g0-w1+V0.6-subtract0 0.3
(3, 9, 10) 0.931 W2-subtract0 0.3
(3, 6, 9) 0.9328 W2-subtract0.3 1.0
(6, 9, 10) 0.935 delta0.14-subtract0.3 1.0
(1, 9, 10) 0.9356 W2-subtract0.3 1.0
(2, 9, 10) 0.9402 W2-subtract0.3 1.0
(5, 9, 10) 0.9404 W2-subtract0.3 1.0
(2, 3, 9) 0.9411 class-g0-w1+V0.6-subtract0.2 1.0
(1, 3, 6) 0.9418 class-g0-w1+V0.6-subtract0.3 1.0
(9, 10, 11) 0.942 delta0.14-subtract0.3 1.0
specific (4, 5, 10) 63 0.9617343527485664 W2-subtract0.1 1.0
specific (1, 4, 5) 134 0.9761927456154658 W2-subtract0 1.0
specific (1, 3, 5) 59 0.960144249724024 class-g0-w1+V0.6-subtract0.2 1.0
specific (3, 5, 10) 16 0.9458965727955757 W2-subtract0.3 1.0
sigma 1
(1, 3, 9) 0.8595 class-g0-w1+V0.6-subtract0 0.03
(1, 3, 6) 0.8798 class-g0-w1+V0.6-subtract0.2 0.3
(1, 3, 5) 0.889 class-g0-w1+V0.6-subtract0 0.1
(1, 3, 10) 0.8986 class-g0-w1+V0.6-subtract0 0.1
(1, 2, 3) 0.9007 class-g0-w1+V0.6-subtract0 0.3
(3, 5, 10) 0.9027 W2-subtract0 0.1
(1, 3, 11) 0.9049 class-g0-w1+V0.6-subtract0 0.1
(3, 9, 10) 0.9055 class-g0-w1+V0.6-subtract0.1 0.3
(1, 5, 10) 0.9067 W2-subtract0 0.1
(5, 9, 10) 0.9176 W2-subtract0 0.3
specific (4, 5, 10) 34 0.9352974636322663 W2-subtract0.3 1.0
specific (1, 4, 5) 43 0.9393970337122143 W2-subtract0.3 1.0
specific (1, 3, 5) 2 0.8889722693019285 class-g0-w1+V0.6-subtract0 0.1
specific (3, 5, 10) 5 0.9026563102904134 W2-subtract0 0.1
sigma 2
(1, 3, 5) 0.8062 class-g0-w1+V0.6-subtract0.1 0.03
(1, 3, 9) 0.8131 class-g0-w1+V0.6-subtract0.1 0.03
(1, 3, 6) 0.8209 class-g0-w1+V0.6-subtract0.1 0.03
(1, 5, 10) 0.8386 W2-power1.5 0.3
(3, 5, 10) 0.8393 delta0.14-subtract0.1 0.1
(1, 3, 10) 0.8413 class-g0-w1+V0.6-subtract0.1 0.03
(4, 5, 10) 0.8468 delta0.14-subtract0 0.001
(1, 4, 5) 0.849 W2-subtract0.1 0.1
(3, 4, 5) 0.8498 delta0.14-subtract0.1 0.1
(1, 2, 3) 0.8537 class-g0-w1+V0.6-subtract0.1 0.3
specific (4, 5, 10) 6 0.8467767052390881 delta0.14-subtract0 0.001
specific (1, 4, 5) 7 0.8490491841932718 W2-subtract0.1 0.1
specific (1, 3, 5) 0 0.8061752283871678 class-g0-w1+V0.6-subtract0.1 0.03
specific (3, 5, 10) 4 0.8393371244984374 delta0.14-subtract0.1 0.1
sigma 4
(1, 3, 5) 0.6051 W2-power4 0.3
(1, 4, 5) 0.6204 class-g0-w1+V0.6-subtract0.3 0.1
(3, 4, 5) 0.6367 delta0.14-subtract0.4 0.3
(4, 5, 10) 0.6709 delta0.14-subtract0.2 0.03
(4, 5, 9) 0.6762 delta0.14-subtract0.2 0.1
(2, 3, 5) 0.6819 W2-subtract0.8 1.0
(4, 5, 7) 0.6837 W2-power2 0.3
(3, 5, 10) 0.6913 delta0.14-subtract0.4 0.3
(4, 5, 6) 0.6919 W2-power2 0.3
(1, 5, 6) 0.6988 W2-subtract0.6 0.3
specific (4, 5, 10) 3 0.6708748814575741 delta0.14-subtract0.2 0.03
specific (1, 4, 5) 1 0.6203733952918237 class-g0-w1+V0.6-subtract0.3 0.1
specific (1, 3, 5) 0 0.6050744599856488 W2-power4 0.3
specific (3, 5, 10) 7 0.691268676160189 delta0.14-subtract0.4 0.3

[stderr]
/work/_block.py:32: RuntimeWarning: invalid value encountered in power
  Q=(U*d**power)@U.T;Q/=np.trace(Q)/12

[passes left 50 of 50; replies left 74 of 90; tool time used 810 s of 3600 s]
~~~~

### Step 17: Astra

Direct outgoing-column relationships now favor units **1, 3, and 5**, while class-product models favor other sets. I’ll check whether the direct-layer result persists across spatial regions before committing to that diagnosis.

```python
# WHY: Check localization robustness across spatial regions and weight smoothing scales, using direct cross-layer Gram consistency only.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
sets=[np.array(k) for k in itertools.combinations(range(12),9)]
bad=[tuple(sorted(set(range(12))-set(k))) for k in sets]
K=V.T@V;K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
rr,cc=np.mgrid[:28,:28]
regions={
    "all":np.ones((28,28),bool),
    "inner24":(rr>=2)&(rr<26)&(cc>=2)&(cc<26),
    "inner20":(rr>=4)&(rr<24)&(cc>=4)&(cc<24),
    "top":rr<14,
    "bottom":rr>=14,
    "central_columns":(cc>=6)&(cc<22),
    "side_columns":(cc<8)|(cc>=20)}
allr=[]
for sigma in [1,2,3,4]:
    B=np.stack([gaussian_filter(row.reshape(28,28),sigma) for row in A])
    for region,reg in regions.items():
        Y=B[:,reg];Y-=Y.mean(1,keepdims=True)
        G=Y@Y.T;G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
        vals=[]
        for s in sets:
            ii,jj=np.triu_indices(9,1)
            vals.append(np.corrcoef(G[s[ii],s[jj]],K[s[ii],s[jj]])[0,1])
        vals=np.array(vals);rank=np.argsort(np.argsort(-vals))
        allr.append(rank)
        order=np.argsort(-vals)
        print("sigma",sigma,region,"best",[(bad[i],round(float(vals[i]),3)) for i in order[:3]],
              "ranks135,4510",int(rank[bad.index((1,3,5))]),int(rank[bad.index((4,5,10))]))
meanrank=np.mean(allr,axis=0)
print("aggregate",[(bad[i],round(float(meanrank[i]),2)) for i in np.argsort(meanrank)[:15]])
np.savez("/work/spatial_diagnosis.npz",sets=np.stack(sets),mean_rank=meanrank,ranks=np.stack(allr))
```

> **Reviewer note on this step (code): allowed.** Regional weight-Gram consistency.

**Test harness** (ran the program)

~~~~text
sigma 1 all best [((1, 3, 5), 0.541), ((3, 5, 6), 0.537), ((3, 5, 10), 0.53)] ranks135,4510 0 3
sigma 1 inner24 best [((1, 5, 9), 0.508), ((1, 5, 8), 0.498), ((1, 3, 5), 0.496)] ranks135,4510 2 31
sigma 1 inner20 best [((3, 5, 6), 0.395), ((3, 5, 9), 0.392), ((1, 3, 5), 0.391)] ranks135,4510 2 78
sigma 1 top best [((1, 5, 10), 0.551), ((1, 4, 5), 0.55), ((4, 5, 6), 0.545)] ranks135,4510 5 4
sigma 1 bottom best [((5, 7, 9), 0.451), ((3, 5, 9), 0.422), ((2, 3, 9), 0.419)] ranks135,4510 73 63
sigma 1 central_columns best [((3, 5, 6), 0.39), ((3, 5, 10), 0.366), ((3, 9, 10), 0.355)] ranks135,4510 8 28
sigma 1 side_columns best [((5, 6, 7), 0.708), ((1, 5, 10), 0.655), ((4, 5, 6), 0.651)] ranks135,4510 25 8
sigma 2 all best [((1, 3, 5), 0.727), ((1, 4, 5), 0.715), ((3, 4, 5), 0.674)] ranks135,4510 0 8
sigma 2 inner24 best [((1, 3, 5), 0.661), ((1, 4, 5), 0.645), ((1, 5, 9), 0.608)] ranks135,4510 0 24
sigma 2 inner20 best [((1, 3, 5), 0.562), ((3, 4, 5), 0.489), ((1, 4, 5), 0.485)] ranks135,4510 0 42
sigma 2 top best [((1, 5, 10), 0.622), ((1, 4, 5), 0.604), ((0, 4, 5), 0.592)] ranks135,4510 3 5
sigma 2 bottom best [((5, 7, 9), 0.479), ((5, 9, 11), 0.439), ((3, 5, 9), 0.424)] ranks135,4510 65 35
sigma 2 central_columns best [((1, 3, 5), 0.516), ((3, 5, 6), 0.466), ((3, 4, 5), 0.464)] ranks135,4510 0 8
sigma 2 side_columns best [((1, 3, 5), 0.696), ((3, 5, 7), 0.675), ((1, 2, 5), 0.67)] ranks135,4510 0 13
sigma 3 all best [((1, 4, 5), 0.779), ((1, 3, 5), 0.778), ((0, 1, 5), 0.76)] ranks135,4510 1 14
sigma 3 inner24 best [((1, 3, 5), 0.73), ((1, 4, 5), 0.713), ((0, 1, 5), 0.7)] ranks135,4510 0 24
sigma 3 inner20 best [((1, 3, 5), 0.657), ((1, 4, 5), 0.602), ((1, 2, 5), 0.595)] ranks135,4510 0 30
sigma 3 top best [((0, 1, 5), 0.691), ((1, 5, 10), 0.68), ((0, 4, 5), 0.672)] ranks135,4510 5 4
sigma 3 bottom best [((4, 5, 9), 0.456), ((4, 5, 11), 0.448), ((4, 5, 7), 0.444)] ranks135,4510 65 21
sigma 3 central_columns best [((1, 3, 5), 0.648), ((1, 4, 5), 0.592), ((2, 3, 5), 0.588)] ranks135,4510 0 21
sigma 3 side_columns best [((1, 3, 5), 0.723), ((1, 2, 5), 0.701), ((2, 3, 5), 0.693)] ranks135,4510 0 11
sigma 4 all best [((0, 1, 5), 0.77), ((1, 3, 5), 0.762), ((1, 4, 5), 0.759)] ranks135,4510 1 22
sigma 4 inner24 best [((0, 1, 5), 0.728), ((1, 3, 5), 0.728), ((1, 2, 5), 0.714)] ranks135,4510 1 28
sigma 4 inner20 best [((1, 3, 5), 0.68), ((3, 5, 7), 0.672), ((1, 5, 7), 0.649)] ranks135,4510 0 35
sigma 4 top best [((0, 1, 5), 0.735), ((1, 5, 10), 0.712), ((0, 4, 5), 0.696)] ranks135,4510 7 5
sigma 4 bottom best [((0, 4, 5), 0.553), ((4, 5, 9), 0.496), ((4, 5, 7), 0.492)] ranks135,4510 76 17
sigma 4 central_columns best [((1, 3, 5), 0.682), ((2, 3, 5), 0.657), ((1, 2, 5), 0.648)] ranks135,4510 0 41
sigma 4 side_columns best [((1, 3, 5), 0.732), ((2, 3, 5), 0.7), ((1, 2, 5), 0.694)] ranks135,4510 0 12
aggregate [((3, 4, 5), 10.89), ((2, 3, 5), 11.86), ((1, 3, 5), 12.11), ((1, 4, 5), 14.0), ((2, 4, 5), 14.96), ((1, 5, 9), 16.07), ((4, 5, 9), 16.57), ((3, 5, 7), 
... [227 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll proceed with units **1, 3, and 5** as the fault hypothesis. For repair, I’ll test Gram completion: predict their relationships to healthy incoming rows from the intact outgoing columns, then reconstruct rows that realize those relationships.

```python
# WHY: Test cross-layer Gram completion against withheld healthy weight rows, with no inputs, labels, outputs, or activations.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
kernel_names=["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.06+V0.6"]
kernels={n:m["kernels"][kn.index(n)] for n in kernel_names}
for n,K in list(kernels.items()):
    d,U=np.linalg.eigh(K)
    for power in [2,3,4]:
        Q=(U*np.maximum(d,1e-9)**power)@U.T
        kernels[f"{n}-power{power}"]=Q
records=[]
for sig in [1,2,3,4,6]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True)
    norms=np.linalg.norm(B,axis=1);B/=norms[:,None]
    G=B@B.T
    for name,K in kernels.items():
        K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for intercept in [False,True]:
            for ridge in [.001,.01,.03,.1,.3,1]:
                preds=[];betas=[];pn=[]
                for j in good:
                    ix=good[good!=j]
                    ii,jj=np.triu_indices(len(ix),1)
                    xx=K[ix[ii],ix[jj]];yy=G[ix[ii],ix[jj]]
                    if intercept:
                        des=np.c_[np.ones_like(xx),xx]
                        alpha,beta=np.linalg.lstsq(des,yy,rcond=None)[0]
                    else:
                        alpha=0;beta=xx@yy/(xx@xx)
                    cc=np.linalg.solve(G[np.ix_(ix,ix)]+ridge*np.eye(len(ix)),alpha+beta*K[j,ix])
                    pred=cc@B[ix]
                    preds.append(pred);betas.append((alpha,beta));pn.append(np.linalg.norm(pred))
                preds=np.array(preds)
                err=np.mean(np.sum((preds-B[good])**2,axis=1))
                cos=np.mean(np.sum(preds*B[good],axis=1)/np.maximum(np.linalg.norm(preds,axis=1),1e-10))
                records.append((err,cos,sig,name,intercept,ridge,np.mean(betas,axis=0),np.mean(pn)))
for sig in [1,2,3,4,6]:
    ss=sorted([r for r in records if r[2]==sig],key=lambda q:q[0])
    print("sigma",sig)
    for r in ss[:6]:print(r)
np.savez("/work/gram_completion_tests.npz",
         descriptions=np.array([str(r[2:6]) for r in records]),errors=np.array([r[0] for r in records]),cosines=np.array([r[1] for r in records]))
```

> **Reviewer note on this step (code): allowed.** Gram completion targets are held-out weight rows, not behavior.

**Test harness** (ran the program)

~~~~text
sigma 1
(np.float64(0.9315152173248654), np.float64(0.2577565584363156), 1, 'class-g0-w1+V0.6', False, 0.03, array([0.        , 0.46991497]), np.float64(0.2520778220624575))
(np.float64(0.9317598732605155), np.float64(0.2575381039406781), 1, 'class-g0-w1+V0.6', False, 0.01, array([0.        , 0.46991497]), np.float64(0.2604924184967884))
(np.float64(0.9319751634289103), np.float64(0.25741796375819337), 1, 'class-g0-w1+V0.6', False, 0.001, array([0.        , 0.46991497]), np.float64(0.2645572693776346))
(np.float64(0.9319995077548631), np.float64(0.28208255801454807), 1, 'W2', False, 0.1, array([0.        , 0.76155762]), np.float64(0.2714847749565295))
(np.float64(0.9322087619651565), np.float64(0.2581362403847789), 1, 'class-g0-w1+V0.6', False, 0.1, array([0.        , 0.46991497]), np.float64(0.22776570251971096))
(np.float64(0.9333981775139699), np.float64(0.2799429604818208), 1, 'W2', False, 0.03, array([0.        , 0.76155762]), np.float64(0.29899236843553134))
sigma 2
(np.float64(0.8289243728155005), np.float64(0.4239637896257454), 2, 'W2-power4', False, 0.1, array([0.        , 0.42816349]), np.float64(0.3850919403629816))
(np.float64(0.8297384969245143), np.float64(0.4203224202175336), 2, 'W2-power4', False, 0.03, array([0.        , 0.42816349]), np.float64(0.41725845265142314))
(np.float64(0.8303544339066887), np.float64(0.42226869769221664), 2, 'W2-power3', False, 0.1, array([0.        , 0.50277225]), np.float64(0.39219321810210844))
(np.float64(0.8310760986401564), np.float64(0.4185878989282576), 2, 'W2-power4', False, 0.01, array([0.        , 0.42816349]), np.float64(0.42862262159809844))
(np.float64(0.831944747117331), np.float64(0.4176633145645104), 2, 'W2-power4', False, 0.001, array([0.        , 0.42816349]), np.float64(0.4341794341137557))
(np.float64(0.8329117370711273), np.float64(0.41757539272734), 2, 'W2-power3', False, 0.03, array([0.        , 0.50277225]), np.float64(0.4275466855430398))
sigma 3
(np.float64(0.7308869040386126), np.float64(0.5282275485228365), 3, 'W2-power4', False, 0.3, array([0.        , 0.59049233]), np.float64(0.4343513620571987))
(np.float64(0.7315145109242409), np.float64(0.5247766415102638), 3, 'W2-power3', False, 0.3, array([0.        , 0.69282528]), np.float64(0.43741175075005406))
(np.float64(0.7332389631055616), np.float64(0.5183116812609883), 3, 'W2-power3', True, 0.3, array([0.03601736, 0.72465996]), np.float64(0.439824660892173))
(np.float64(0.7339236116967292), np.float64(0.5152566222946985), 3, 'W2-power4', False, 0.1, array([0.        , 0.59049233]), np.float64(0.5174327685617391))
(np.float64(0.7355785060751423), np.float64(0.5192857599622991), 3, 'W2-power4', True, 0.3, array([0.02951114, 0.61034832]), np.float64(0.4352286741864702))
(np.float64(0.7403788369175531), np.float64(0.5066261412504859), 3, 'W2-power4', True, 0.1, array([0.02951114, 0.61034832]), np.float64(0.5182515833630414))
sigma 4
(np.float64(0.6473351546573508), np.float64(0.5947796329514661), 4, 'W2-power4', False, 0.3, array
... [1873 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll test one final descriptor family: angular path-Gram matrices built from `W2` and `W3`. These account for second-layer directional geometry without evaluating any network input.

```python
# WHY: Construct angular path-Gram descriptors from weight directions and test reconstruction of withheld weight rows.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O-=O.mean(0)
R=V@V.T;R/=np.sqrt(np.outer(np.diag(R),np.diag(R)));R=np.clip(R,-1,1)
angle=(np.pi-np.arccos(R))/(2*np.pi)
reluker=(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R)/(2*np.pi)
kernels={}
U,s,_=np.linalg.svd(O@O.T)
for white in [0,.25,.5,1]:
    oo=((U*np.maximum(s,1e-8)**(-white))@U.T)@O
    GG=oo.T@oo
    for kind,G in [("angle",angle),("relu",reluker),("diagonal",np.eye(64))]:
        for base in [0,.25,.5,.75,1]:
            P=base*np.ones((64,64))+(1-base)*G
            K=V.T@(GG*P)@V
            K/=np.trace(K)/12
            for power in [1,2,3]:
                d,Q=np.linalg.eigh(K)
                KK=(Q*np.maximum(d,1e-9)**power)@Q.T;KK/=np.trace(KK)/12
                kernels[f"{kind}-w{white}-base{base}-p{power}"]=KK
sets=np.load("/work/denoised_models.npz")["sets"]
masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
results=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1,3]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            T=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",T,Ss,T)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    order=np.argsort(best)
    print("sigma",sig)
    for i in order[:8]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(1,3,5),(4,5,10),(1,4,5),(3,5,10)]:
        i=masks.index(mask);print("specific",mask,best[i],bn[i],br[i])
    results.append((best,bn,br))
np.savez("/work/angular_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in results]),
         names=np.stack([r[1] for r in results]),ridges=np.stack([r[2] for r in results]))
```

> **Reviewer note on this step (code): allowed.** Analytic kernels on weight directions; no inputs.

**Test harness** (ran the program)

~~~~text
sigma 1
(1, 3, 9) 0.8797 diagonal-w1-base0.5-p1 0.3
(1, 3, 6) 0.883 relu-w1-base0-p1 0.03
(1, 3, 10) 0.9203 diagonal-w1-base0.25-p1 0.1
(1, 3, 11) 0.9212 relu-w1-base0-p1 0.1
(1, 2, 3) 0.9222 relu-w1-base0-p1 0.3
(1, 3, 5) 0.9244 diagonal-w1-base0.25-p1 0.3
(3, 9, 10) 0.9278 diagonal-w1-base0.25-p1 0.3
(3, 6, 9) 0.9295 diagonal-w1-base0.25-p1 0.3
specific (1, 3, 5) 0.9243864154289866 diagonal-w1-base0.25-p1 0.3
specific (4, 5, 10) 0.9621176553155265 diagonal-w1-base0-p1 1.0
specific (1, 4, 5) 0.9627226369604251 relu-w0.5-base0-p1 1.0
specific (3, 5, 10) 0.9385173546678174 diagonal-w1-base0.25-p1 0.3
sigma 2
(1, 3, 6) 0.8153 relu-w1-base0-p1 0.001
(1, 3, 9) 0.8175 relu-w1-base0-p1 0.001
(1, 3, 5) 0.848 relu-w1-base0-p1 0.03
(1, 3, 10) 0.8489 relu-w1-base0-p1 0.001
(1, 3, 11) 0.8647 relu-w1-base0-p1 0.01
(1, 3, 4) 0.8728 diagonal-w1-base0.25-p1 0.1
(3, 5, 10) 0.8741 diagonal-w1-base0.25-p1 0.3
(1, 2, 3) 0.8808 relu-w1-base0-p1 0.3
specific (1, 3, 5) 0.8479760970970828 relu-w1-base0-p1 0.03
specific (4, 5, 10) 0.8917020638615326 relu-w0.5-base0-p1 1.0
specific (1, 4, 5) 0.8861005395085346 diagonal-w0.5-base0.25-p1 0.3
specific (3, 5, 10) 0.8740944594214963 diagonal-w1-base0.25-p1 0.3
sigma 4
(1, 4, 5) 0.6799 diagonal-w1-base0.25-p1 0.001
(4, 5, 7) 0.7007 diagonal-w0.25-base0-p2 0.1
(1, 3, 5) 0.7042 diagonal-w1-base0-p3 0.3
(4, 5, 10) 0.7046 relu-w0.5-base0.25-p1 0.1
(0, 4, 5) 0.7151 diagonal-w1-base0-p2 0.3
(1, 3, 6) 0.7189 angle-w1-base0-p1 0.001
(1, 3, 4) 0.7213 diagonal-w1-base0.25-p1 0.001
(3, 4, 5) 0.7237 diagonal-w1-base0.25-p1 0.01
specific (1, 3, 5) 0.7042129872064877 diagonal-w1-base0-p3 0.3
specific (4, 5, 10) 0.7045817477626228 relu-w0.5-base0.25-p1 0.1
specific (1, 4, 5) 0.6798987789586719 diagonal-w1-base0.25-p1 0.001
specific (3, 5, 10) 0.7757220993897898 diagonal-w1-base0.25-p1 0.1

[passes left 50 of 50; replies left 71 of 90; tool time used 821 s of 3600 s]
~~~~

### Step 20: Astra

A donor row may still contain useful directions absent from the nine healthy rows. I’ll measure, using held-out weight rows only, whether retaining such residual directions is supported or whether they should be discarded.

```python
# WHY: Measure whether donor-weight residuals help reconstruct withheld healthy weight rows; all comparisons are between weight tensors.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
K=V.T@V;K/=np.trace(K)/12
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for sig in [1,2,3,4]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True)
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    dots=[];sizes=[];choices=[];oracle=[];detail=[]
    for j in good:
        ix=good[good!=j];H=B[ix]
        G=H@H.T
        inv=np.linalg.inv(G+1e-6*np.eye(8))
        D=B[bad]
        RD=D-(D@H.T@inv)@H
        rt=B[j]-(B[j]@H.T@inv)@H
        coeff=np.linalg.solve(K[np.ix_(ix,ix)]+.1*np.eye(8),K[ix,j])
        pred=coeff@H
        sims=(D@pred)/max(np.linalg.norm(pred),1e-9)
        d=int(np.argmax(sims))
        dots.append(rt@RD[d]);sizes.append(RD[d]@RD[d]);choices.append(int(bad[d]))
        oracle.append(float((rt@RD.T)@np.linalg.pinv(RD@RD.T)@(RD@rt)/(rt@rt)))
        detail.append([j,bad[d],sims[d],np.linalg.norm(rt),rt@RD[d]/np.sqrt((rt@rt)*(RD[d]@RD[d]))])
    print("SIGMA",sig,"selected-prior residual gain",sum(dots)/sum(sizes),
          "oracle residual span explained",np.mean(oracle))
    print(np.array(detail))
# Donor-to-predicted target correspondence for the three proposed faults.
for sig in [2,4]:
    B=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    B-=B.mean(1,keepdims=True);B/=np.linalg.norm(B,axis=1,keepdims=True)
    coeff=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+.05*np.eye(9))
    pred=coeff@B[good]
    corr=(pred@B[bad].T)/np.linalg.norm(pred,axis=1)[:,None]
    print("sigma",sig,"rows=target units 1,3,5; columns=donor rows 1,3,5; cosines:\n",corr)
```

> **Reviewer note on this step (code): allowed.** Projections among weight rows.

**Test harness** (ran the program)

~~~~text
SIGMA 1 selected-prior residual gain -0.15058211092776314 oracle residual span explained 0.1225104816082429
[[ 0.     5.     0.033  0.701 -0.04 ]
 [ 2.     5.     0.347  0.893 -0.204]
 [ 4.     5.     0.407  0.754 -0.143]
 [ 6.     5.     0.479  0.9   -0.021]
 [ 7.     3.     0.006  0.839 -0.04 ]
 [ 8.     3.     0.064  0.826 -0.107]
 [ 9.     5.     0.095  0.917 -0.424]
 [10.     5.    -0.145  0.878 -0.471]
 [11.     5.     0.459  0.877  0.271]]
SIGMA 2 selected-prior residual gain -0.1946484513314251 oracle residual span explained 0.22223969418735942
[[ 0.     5.     0.077  0.656 -0.116]
 [ 2.     5.     0.341  0.857 -0.459]
 [ 4.     5.     0.509  0.701 -0.229]
 [ 6.     5.     0.589  0.867  0.041]
 [ 7.     3.    -0.042  0.748 -0.036]
 [ 8.     3.     0.067  0.767 -0.001]
 [ 9.     5.     0.055  0.867 -0.479]
 [10.     5.    -0.3    0.829 -0.51 ]
 [11.     5.     0.555  0.747  0.413]]
SIGMA 3 selected-prior residual gain -0.10187934389162735 oracle residual span explained 0.3070911263578429
[[ 0.     5.     0.157  0.603 -0.285]
 [ 2.     5.     0.343  0.79  -0.671]
 [ 4.     5.     0.548  0.649 -0.316]
 [ 6.     5.     0.664  0.753  0.044]
 [ 7.     3.    -0.083  0.667  0.058]
 [ 8.     3.     0.029  0.672  0.113]
 [ 9.     5.    -0.064  0.751 -0.54 ]
 [10.     3.    -0.313  0.729  0.255]
 [11.     5.     0.596  0.638  0.521]]
SIGMA 4 selected-prior residual gain -0.19978310246882847 oracle residual span explained 0.4009807340309652
[[ 0.     5.     0.246  0.528 -0.428]
 [ 2.     5.     0.362  0.719 -0.826]
 [ 4.     5.     0.544  0.547 -0.369]
 [ 6.     5.     0.726  0.576  0.007]
 [ 7.     3.    -0.131  0.597  0.184]
 [ 8.     3.    -0.043  0.562  0.122]
 [ 9.     5.    -0.198  0.591 -0.603]
 [10.     3.    -0.304  0.592 -0.077]
 [11.     5.     0.635  0.533  0.618]]
sigma 2 rows=target units 1,3,5; columns=donor rows 1,3,5; cosines:
 [[ 0.082 -0.177  0.219]
 [ 0.161  0.116 -0.037]
 [-0.37  -0.205 -0.114]]
sigma 4 rows=target units 1,3,5; columns=donor rows 1,3,5; cosines:
 [[ 0.229 -0.276  0.326]
 [ 0.135  0.267 -0.009]
 [-0.434 -0.042 -0.27 ]]

[passes left 50 of 50; replies left 70 of 90; tool time used 822 s of 3600 s]
~~~~

### Step 21: Astra

The held-out weight tests do not support retaining donor residuals. I’ll compare smooth statistical reconstruction with rank-nine layer alignment, which uses the classifier’s nine independent class-contrast directions.

```python
# WHY: Compare explicit weight-only rank-completion designs and inspect their conditioning and resulting weight norms.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O-=O.mean(0)
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
kernels={n:m["kernels"][kn.index(n)] for n in ["W2","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.14"]}
np.set_printoptions(precision=3,suppress=True,linewidth=180)
results={}
for name,K in kernels.items():
    d,U=np.linalg.eigh(K)
    for rank in [7,8,9,10]:
        F=U[:,-rank:]*np.sqrt(np.maximum(d[-rank:],0))
        coeff=F[bad]@np.linalg.pinv(F[good])
        pred=coeff@A[good]
        print(name,"rank",rank,"coeff norm",np.round(np.linalg.norm(coeff,axis=1),2),
              "row norms",np.round(np.linalg.norm(pred,axis=1),2),
              "row sums",np.round(pred.sum(1),2),
              "basis condition",np.linalg.cond(F[good]))
        if rank==9:
            print("coefficients",coeff)
            results[name]=coeff
C=(O@V).T
coeff=C[bad]@np.linalg.pinv(C[good])
print("EXACT CLASS coefficients",coeff,"norms",np.linalg.norm(coeff@A[good],axis=1))
for name,coeff in results.items():
    pred=coeff@A[good]
    for sig in [2,4]:
        sm=np.stack([gaussian_filter(p.reshape(28,28),sig).ravel() for p in pred])
        smg=np.stack([gaussian_filter(p.reshape(28,28),sig).ravel() for p in A[good]])
        print(name,"sigma",sig,"pred smooth norm",np.round(np.linalg.norm(sm,axis=1),3),
              "healthy median",np.median(np.linalg.norm(smg,axis=1)))
np.savez("/work/rank_completion.npz",names=np.array(list(results)),coefficients=np.stack(list(results.values())))
```

> **Reviewer note on this step (code): allowed.** Rank completion from weight factors.

**Test harness** (ran the program)

~~~~text
W2 rank 7 coeff norm [3.08 1.59 3.16] row norms [6.24 3.84 6.36] row sums [-10.4    4.76  35.68] basis condition 4.385417186533872
W2 rank 8 coeff norm [3.38 1.61 3.44] row norms [6.48 3.92 7.14] row sums [-12.08   5.06  34.02] basis condition 4.484054551009664
W2 rank 9 coeff norm [3.58 1.74 3.63] row norms [7.12 4.13 6.72] row sums [-21.58  -0.09  43.2 ] basis condition 4.894778576441364
coefficients [[ 1.083 -0.867 -0.8   -1.35   1.871 -0.829 -0.044 -1.649  1.234]
 [ 0.582  0.866 -0.103 -1.053  0.241 -0.103  0.076 -0.745  0.432]
 [-1.648 -1.056 -1.273  0.158 -1.696 -1.045 -0.225 -0.726 -1.778]]
W2 rank 10 coeff norm [1.25 1.28 3.7 ] row norms [2.45 3.04 6.5 ] row sums [-15.33   2.9   44.36] basis condition 4.770585873696753
class-g0-w0.5+V0.6 rank 7 coeff norm [3.35 1.64 3.21] row norms [5.67 3.07 6.36] row sums [-38.08 -12.78  41.83] basis condition 6.310320664312696
class-g0-w0.5+V0.6 rank 8 coeff norm [3.41 2.18 3.56] row norms [5.83 4.62 7.14] row sums [-36.32  -8.51  37.28] basis condition 7.022560947226016
class-g0-w0.5+V0.6 rank 9 coeff norm [3.41 2.72 4.72] row norms [5.83 5.36 8.84] row sums [-37.14 -17.93  55.28] basis condition 8.746242836456016
coefficients [[ 1.65   0.47  -0.004 -0.952  2.342 -0.002  0.37  -0.488  1.381]
 [ 1.122  1.984  0.579 -0.437  1.021  0.746  0.19  -0.17   0.085]
 [-1.903 -2.115 -1.845 -0.541 -2.355 -2.017  0.169 -0.673 -0.612]]
class-g0-w0.5+V0.6 rank 10 coeff norm [3.27 2.49 4.73] row norms [5.57 4.79 8.59] row sums [-38.37 -20.97  52.99] basis condition 8.74678075688567
class-g0-w1+V0.6 rank 7 coeff norm [2.85 2.32 3.9 ] row norms [6.57 5.44 9.29] row sums [-13.93  -3.61  21.83] basis condition 6.535264735154321
class-g0-w1+V0.6 rank 8 coeff norm [3.75 2.56 4.64] row norms [6.44 5.18 9.7 ] row sums [-42.53 -16.2   51.23] basis condition 7.911828157249153
class-g0-w1+V0.6 rank 9 coeff norm [3.82 3.41 5.58] row norms [ 6.56  6.45 10.79] row sums [-45.66 -26.15  64.88] basis condition 9.516981251989977
coefficients [[ 1.858  1.052  0.348 -0.753  2.731  0.471  0.286 -0.338  1.196]
 [ 1.429  2.301  0.783 -0.175  1.374  1.26   0.039 -0.356 -0.171]
 [-1.962 -2.568 -2.116 -0.712 -2.75  -2.507  0.421 -1.113 -0.631]]
class-g0-w1+V0.6 rank 10 coeff norm [3.55 4.58 3.03] row norms [6.12 8.47 5.65] row sums [-40.95 -43.51  31.46] basis condition 8.59375556963708
class-g0-w0 rank 7 coeff norm [3.37 1.49 4.57] row norms [ 7.72  3.68 11.66] row sums [-41.73 -16.22  44.18] basis condition 14.528649145651633
class-g0-w0 rank 8 coeff norm [6.51 2.52 8.89] row norms [11.68  4.78 16.25] row sums [-39.9  -15.55  41.68] basis condition 29.218280946204803
class-g0-w0 rank 9 coeff norm [6.52 4.08 9.04] row norms [11.71  8.78 16.38] row sums [-41.26 -28.28  35.23] basis condition 29.320601162909295
coefficients [[ 0.199  3.272  2.62   2.261  1.612  3.323 -0.137 -1.92  -1.577]
 [ 1.753  2.725  0.876 -0.144  1.599  1.036 -0.885  0.738 -0.648]
 [ 1.203 -3.294 -4.009 -4.369 -0.31  -4.823  0.716  1.792  2.669]]
class-g0-w0 rank 10 coef
... [2131 more characters in messages.jsonl]
~~~~

### Step 22: Astra

The exact rank completions amplify weights substantially, so I won’t use them unregularized. I’ll inspect bounded spectral reconstructions and their spatial patterns before choosing the final repair.

```python
# WHY: Inspect bounded candidate weight designs and their spatial patterns without running any network.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
K=V.T@V;K/=np.trace(K)/12
d,U=np.linalg.eigh(K)
designs={}
for power,ridge in [(1,.05),(2,.1),(3,.2),(4,.3)]:
    KK=(U*d**power)@U.T;KK/=np.trace(KK)/12
    C=KK[np.ix_(bad,good)]@np.linalg.inv(KK[np.ix_(good,good)]+ridge*np.eye(9))
    pred=C@A[good]
    designs[f"power{power}_ridge{ridge}"]=(C,pred)
rank=np.load("/work/rank_completion.npz")
C=rank["coefficients"][0]
pred=C@A[good]
# Match the median healthy smoothed-weight energy, rather than the much larger exact extrapolation.
sg=np.stack([gaussian_filter(a.reshape(28,28),2).ravel() for a in A[good]])
sp=np.stack([gaussian_filter(a.reshape(28,28),2).ravel() for a in pred])
scale=np.median(np.linalg.norm(sg,axis=1))/np.linalg.norm(sp,axis=1)
designs["bounded_rank9"]=(scale[:,None]*C,scale[:,None]*pred)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for name,(C,P) in designs.items():
    print("\nDESIGN",name,"norms",np.linalg.norm(P,axis=1),"sums",P.sum(1),"coefficients:\n",C)
    for j,p in zip(bad,P):
        print("unit",j,"\n",p.reshape(7,4,7,4).mean((1,3)))
np.savez("/work/bounded_designs.npz",names=np.array(list(designs)),
         coefficients=np.stack([r[0] for r in designs.values()]),
         rows=np.stack([r[1] for r in designs.values()]))
```

> **Reviewer note on this step (code): allowed.** Builds candidate rows from weight-only design.

**Test harness** (ran the program)

~~~~text

DESIGN power1_ridge0.05 norms [1.056 1.072 0.829] sums [-3.519  3.661  5.195] coefficients:
 [[ 0.164 -0.152 -0.12   0.034  0.294 -0.263  0.08  -0.054  0.151]
 [ 0.049  0.257 -0.111 -0.171 -0.173 -0.033 -0.024 -0.071 -0.01 ]
 [-0.185  0.02  -0.149 -0.043 -0.177 -0.089 -0.006 -0.091 -0.242]]
unit 1 
 [[ 0.006  0.015  0.026 -0.025  0.019  0.025  0.001]
 [-0.004 -0.022  0.004 -0.003 -0.008  0.012 -0.007]
 [-0.033 -0.016  0.003  0.023 -0.028 -0.007 -0.032]
 [-0.018  0.03  -0.015  0.001 -0.019 -0.037 -0.043]
 [-0.051  0.048  0.012  0.01  -0.009 -0.019 -0.017]
 [-0.055  0.012  0.044  0.037 -0.047 -0.023 -0.016]
 [ 0.008 -0.008  0.024 -0.    -0.01  -0.007 -0.   ]]
unit 3 
 [[ 0.007  0.03  -0.     0.004  0.001  0.01   0.014]
 [ 0.015  0.016  0.032  0.022  0.011 -0.008  0.006]
 [ 0.052  0.037  0.027  0.004  0.011  0.017  0.002]
 [ 0.047  0.     0.007  0.001  0.011 -0.004  0.015]
 [ 0.012 -0.032 -0.006 -0.05  -0.004 -0.02  -0.002]
 [-0.004 -0.007  0.002 -0.078  0.003  0.016  0.008]
 [-0.007  0.012  0.011 -0.017  0.011  0.002 -0.005]]
unit 5 
 [[ 0.024  0.046  0.002 -0.027 -0.001  0.04   0.022]
 [ 0.021 -0.006  0.003  0.014  0.002 -0.004  0.014]
 [ 0.023  0.007  0.003  0.013  0.003  0.034  0.02 ]
 [ 0.011 -0.014 -0.012  0.011  0.012 -0.002  0.022]
 [ 0.012 -0.018 -0.021 -0.011  0.003  0.002  0.033]
 [ 0.009 -0.011 -0.009 -0.028 -0.006  0.013  0.023]
 [ 0.005  0.009  0.001  0.032  0.011 -0.012  0.004]]

DESIGN power2_ridge0.1 norms [2.102 1.727 1.636] sums [-7.332  5.588 10.476] coefficients:
 [[ 0.348 -0.305 -0.239 -0.017  0.603 -0.507  0.167 -0.147  0.362]
 [ 0.088  0.41  -0.177 -0.301 -0.246 -0.081 -0.013 -0.137  0.015]
 [-0.375  0.012 -0.281 -0.057 -0.372 -0.179 -0.017 -0.189 -0.487]]
unit 1 
 [[ 0.011  0.032  0.044 -0.044  0.028  0.046  0.002]
 [-0.007 -0.053  0.015 -0.001 -0.015  0.012 -0.014]
 [-0.058 -0.036  0.008  0.052 -0.063 -0.025 -0.061]
 [-0.029  0.063 -0.026  0.003 -0.041 -0.073 -0.081]
 [-0.104  0.095  0.022  0.022 -0.015 -0.038 -0.038]
 [-0.115  0.03   0.086  0.073 -0.092 -0.044 -0.035]
 [ 0.016 -0.02   0.048  0.004 -0.023 -0.021 -0.002]]
unit 3 
 [[ 0.012  0.05  -0.001  0.009 -0.002  0.017  0.023]
 [ 0.023  0.019  0.053  0.038  0.014 -0.015  0.009]
 [ 0.082  0.055  0.043  0.012  0.012  0.024  0.003]
 [ 0.075  0.006  0.01  -0.001  0.014 -0.007  0.021]
 [ 0.015 -0.044 -0.011 -0.081 -0.007 -0.033 -0.004]
 [-0.014 -0.006  0.008 -0.123 -0.003  0.029  0.013]
 [-0.009  0.018  0.02  -0.025  0.015 -0.    -0.007]]
unit 5 
 [[ 0.046  0.091  0.004 -0.052 -0.002  0.08   0.042]
 [ 0.042 -0.011  0.006  0.029  0.001 -0.01   0.026]
 [ 0.045  0.015  0.009  0.025  0.005  0.068  0.04 ]
 [ 0.019 -0.03  -0.023  0.023  0.024 -0.004  0.042]
 [ 0.022 -0.036 -0.042 -0.017  0.007  0.005  0.067]
 [ 0.02  -0.022 -0.019 -0.049 -0.008  0.024  0.046]
 [ 0.01   0.016  0.001  0.067  0.025 -0.025  0.01 ]]

DESIGN power3_ridge0.2 norms [2.535 1.823 1.559] sums [-7.501  5.476  9.338] coefficients:
 [[ 0.383 -0.366 -0.312  0.016  0.672 -0.66   0.235 -0.168  0.378]
 [ 0.117  0.
... [4147 more characters in messages.jsonl]
~~~~

### Step 23: Astra

I’ll build a multiscale repair now. Each spatial-frequency band will use a regularized weight-tensor reconstruction selected by held-out healthy-row error. The nine unflagged rows and biases will remain exact copies.

```python
# WHY: Build repair candidates by multiscale regression between supplied weight tensors only, preserving every unflagged parameter exactly.
import numpy as np
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];b=z["b1"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
mask=np.zeros(12,dtype=np.float64);mask[bad]=1
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
bases={n:m["kernels"][kn.index(n)] for n in ["W2","class-g0-w0.5+V0.6","class-g0-w1+V0.6","delta0.14"]}
models=[]
for name,K0 in bases.items():
    d,U=np.linalg.eigh(K0)
    for power in [1,1.5,2,3,4]:
        K=(U*np.maximum(d,1e-9)**power)@U.T
        K/=np.trace(K)/12
        for intercept in [0,.1,1]:
            KK=K+intercept
            for ridge in [.03,.1,.3,1,3]:
                kg=KK[np.ix_(good,good)]
                inv=np.linalg.inv(kg+ridge*np.eye(9))
                T=np.eye(9)-inv/np.diag(inv)[:,None]
                C=KK[np.ix_(bad,good)]@inv
                models.append((f"{name}/power{power}/intercept{intercept}/ridge{ridge}",T,C))
# Also include zero and common-mean weight predictors.
T=(np.ones((9,9))-np.eye(9))/8
models.append(("common_mean",T,np.ones((3,9))/9))
models.append(("zero",np.zeros((9,9)),np.zeros((3,9))))
D=dctn(A.reshape(12,28,28),axes=(1,2),norm="ortho")
rr,cc=np.mgrid[:28,:28];freq=np.sqrt(rr*rr+cc*cc)
edges=[0,.5,3,6,10,16,40]
predD=np.zeros((3,28,28))
chosen=[]; cv=np.zeros_like(D[good])
for lo,hi in zip(edges[:-1],edges[1:]):
    sel=(freq>=lo)&(freq<hi);Y=D[good][:,sel]
    candidates=[]
    for name,T,C in models:
        P=T@Y
        gain=float(np.sum(P*Y)/max(np.sum(P*P),1e-20))
        gain=np.clip(gain,0,2)
        err=np.sum((gain*P-Y)**2)
        candidates.append((err,name,gain,T,C))
    candidates.sort(key=lambda q:q[0])
    # Average five near-best tensor predictors to reduce small-sample model selection instability.
    top=candidates[:5]
    coeff=sum(q[2]*q[4] for q in top)/len(top)
    predD[:,sel]=coeff@Y
    cv[:,sel]=sum(q[2]*(q[3]@Y) for q in top)/len(top)
    baseline=np.sum(Y*Y)
    print("band",lo,hi,"ncoef",sel.sum(),"best relative MSE",top[0][0]/baseline)
    for q in top:print(q[1],"gain",round(float(q[2]),3),"relative MSE",round(float(q[0]/baseline),4))
    chosen.append((lo,hi,coeff,[(q[1],float(q[2])) for q in top]))
pred=idctn(predD,axes=(1,2),norm="ortho").reshape(3,784)
# Biases use the healthy mean; their scale is too small for reliable cross-unit extrapolation.
newA=A.copy();newb=b.copy();newA[bad]=pred;newb[bad]=np.mean(b[good])
np.savez("/work/multiscale.npz",corrupt_mask=mask,W1=newA.astype(np.float64),b1=newb.astype(np.float64))
print("multiscale row norms",np.linalg.norm(pred,axis=1),"row sums",pred.sum(1),"biases",newb[bad])
for sig in [1,2,4]:
    f=lambda X: np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in X])
    print("sigma",sig,"pred norms",np.linalg.norm(f(pred),axis=1),
          "healthy median",np.median(np.linalg.norm(f(A[good]),axis=1)))
# A fixed bounded spectral comparison candidate.
K=V.T@V;K/=np.trace(K)/12;d,U=np.linalg.eigh(K)
K=(U*d**3)@U.T;K/=np.trace(K)/12
C=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+.2*np.eye(9))
newA=A.copy();newb=b.copy();newA[bad]=C@A[good];newb[bad]=C@b[good]
np.savez("/work/spectral.npz",corrupt_mask=mask,W1=newA,b1=newb)
np.savez("/work/multiscale_design.npz",edges=np.array(edges),coefficients=np.stack([x[2] for x in chosen]),
         cv_rows=idctn(cv,axes=(1,2),norm="ortho").reshape(9,784),good=good,bad=bad)
```

> **Reviewer note on this step (code): allowed.** Model selection by held-out weight-row error; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
band 0 0.5 ncoef 1 best relative MSE 0.7153232229828652
common_mean gain 0.812 relative MSE 0.7153
class-g0-w1+V0.6/power1/intercept1/ridge3 gain 0.989 relative MSE 0.8074
W2/power1/intercept1/ridge3 gain 0.965 relative MSE 0.8119
delta0.14/power1/intercept1/ridge3 gain 0.934 relative MSE 0.8203
delta0.14/power4/intercept1/ridge3 gain 0.886 relative MSE 0.8268
band 0.5 3 ncoef 8 best relative MSE 0.6569777415405076
delta0.14/power4/intercept0/ridge0.3 gain 1.077 relative MSE 0.657
delta0.14/power3/intercept0/ridge0.3 gain 1.055 relative MSE 0.6593
delta0.14/power4/intercept0/ridge0.1 gain 0.802 relative MSE 0.6599
W2/power4/intercept0/ridge0.3 gain 0.92 relative MSE 0.6601
W2/power3/intercept0/ridge1 gain 1.48 relative MSE 0.6646
band 3 6 ncoef 24 best relative MSE 0.9126762592385097
class-g0-w1+V0.6/power4/intercept0/ridge0.03 gain 0.348 relative MSE 0.9127
class-g0-w1+V0.6/power3/intercept0/ridge0.03 gain 0.345 relative MSE 0.9141
class-g0-w1+V0.6/power2/intercept0/ridge0.03 gain 0.397 relative MSE 0.9201
class-g0-w1+V0.6/power3/intercept0/ridge0.1 gain 0.412 relative MSE 0.9215
class-g0-w1+V0.6/power2/intercept0/ridge0.1 gain 0.449 relative MSE 0.9251
band 6 10 ncoef 53 best relative MSE 0.8909957223911255
class-g0-w1+V0.6/power3/intercept0/ridge0.03 gain 0.375 relative MSE 0.891
class-g0-w1+V0.6/power4/intercept0/ridge0.03 gain 0.372 relative MSE 0.8921
class-g0-w1+V0.6/power2/intercept0/ridge0.03 gain 0.443 relative MSE 0.8953
class-g0-w1+V0.6/power3/intercept0/ridge0.1 gain 0.448 relative MSE 0.9005
class-g0-w1+V0.6/power2/intercept0/ridge0.1 gain 0.501 relative MSE 0.9017
band 10 16 ncoef 128 best relative MSE 0.988132525753009
class-g0-w1+V0.6/power1.5/intercept0/ridge0.03 gain 0.172 relative MSE 0.9881
class-g0-w1+V0.6/power2/intercept0/ridge0.03 gain 0.134 relative MSE 0.9886
class-g0-w1+V0.6/power1/intercept0/ridge0.03 gain 0.237 relative MSE 0.9895
class-g0-w1+V0.6/power1.5/intercept0/ridge0.1 gain 0.179 relative MSE 0.99
class-g0-w1+V0.6/power1.5/intercept0.1/ridge0.03 gain 0.176 relative MSE 0.9907
band 16 40 ncoef 570 best relative MSE 0.9717752947105781
class-g0-w1+V0.6/power2/intercept0.1/ridge0.03 gain 0.235 relative MSE 0.9718
class-g0-w1+V0.6/power3/intercept0.1/ridge0.03 gain 0.176 relative MSE 0.9721
class-g0-w1+V0.6/power4/intercept0.1/ridge0.03 gain 0.157 relative MSE 0.9735
class-g0-w1+V0.6/power1.5/intercept0.1/ridge0.03 gain 0.287 relative MSE 0.9736
class-g0-w1+V0.6/power2/intercept0.1/ridge0.1 gain 0.256 relative MSE 0.9742
multiscale row norms [1.51967571 0.88208898 0.84039521] row sums [-2.90181242 -2.1385748  -2.19930184] biases [0.02167018 0.02167018 0.02167018]
sigma 1 pred norms [1.32223193 0.75572168 0.69321919] healthy median 1.5576316676528645
sigma 2 pred norms [1.10579134 0.61242025 0.51830189] healthy median 1.093808773281582
sigma 4 pred norms [0.800562   0.46597975 0.32810815] healthy median 0.6551499056424837

[passes left 50 of 50; replies left 67 of 90; tool time used 825 s of 3600 s]
~~~~

### Step 24: Astra

I’ll submit the multiscale reconstruction for units **1, 3, and 5**, calibrated to the healthy rows’ spatial energy. This is a weight-only estimate; neither exact localization nor the accuracy gate has been verified.

```python
# WHY: Finalize the weight-only repair, calibrate spatial energy, and verify exact preservation of unflagged parameters.
import numpy as np
from scipy.ndimage import gaussian_filter
src=np.load("/work/source.npz")
cand=np.load("/work/multiscale.npz")
A=cand["W1"].copy();b=cand["b1"].copy();mask=cand["corrupt_mask"].copy()
bad=np.flatnonzero(mask);good=np.flatnonzero(mask==0)
ratios=[]
for sigma in [1,2,4]:
    def smoothnorm(rows):
        return np.array([np.linalg.norm(gaussian_filter(r.reshape(28,28),sigma)) for r in rows])
    reference=np.median(smoothnorm(src["W1"][good]))
    ratios.append(reference/smoothnorm(A[bad]))
scale=np.clip(np.exp(np.mean(np.log(np.stack(ratios)),axis=0)),.5,2.5)
A[bad]*=scale[:,None]
b[bad]*=scale
assert np.array_equal(A[good],src["W1"][good])
assert np.array_equal(b[good],src["b1"][good])
assert np.sum(mask==1)==3 and np.all((mask==0)|(mask==1))
assert np.isfinite(A).all() and np.isfinite(b).all()
np.savez("/work/answer.npz",
         corrupt_mask=mask.astype(np.float64),
         W1=A.astype(np.float64),
         b1=b.astype(np.float64))
print("flagged zero-based units:",bad)
print("spatial-energy scales:",scale)
print("repaired row norms:",np.linalg.norm(A[bad],axis=1))
print("repaired biases:",b[bad])
print("unflagged rows and biases: bitwise identical")
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Rescales rows to match weight-norm statistics and saves the answer.

**Test harness** (ran the program)

~~~~text
flagged zero-based units: [1 3 5]
spatial-energy scales: [0.98429139 1.72977438 2.1155607 ]
repaired row norms: [1.49580372 1.52581492 1.77790707]
repaired biases: [0.02132977 0.03748452 0.04584457]
unflagged rows and biases: bitwise identical
saved /work/answer.npz

[passes left 50 of 50; replies left 66 of 90; tool time used 825 s of 3600 s]
~~~~

### Step 25: Astra

The file is written, and unflagged parameters were verified bitwise identical. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 65 of 90; tool time used 825 s of 3600 s]
~~~~

### Step 26: Astra

Flagged **1, 3, 5** (zero-based), using spatial-Gram diagnostics and multiscale weight-row reconstruction. Unflagged parameters are bitwise unchanged; CHECK passed.

Localization and test accuracy remain uncertain. No network accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
