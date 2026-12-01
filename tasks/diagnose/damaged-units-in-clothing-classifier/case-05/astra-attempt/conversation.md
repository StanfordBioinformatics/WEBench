# Conversation: Restore damaged units in a clothing classifier, case 05

| | |
|---|---|
| Task | [Restore damaged units in a clothing classifier](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 25 |
| Test runs used | 0 of 50 |
| Thinking time | 41 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Localized units by comparing the Gram/cosine matrix of W1 rows (smoothed, cropped, DCT variants) against cosine matrices of outgoing class descriptors (W3·gated W2, SVD-balanced), choosing the triple (1,7,10) whose removal best aligned the two across all 220 triples, then confirming with a patch-bootstrap (260/300). Repair: orthogonal Procrustes map from balanced outgoing descriptors (v·s^0.25) to the 9 retained W1 rows, converted to linear-combination coefficients over retained rows. Each repaired row and bias was rescaled to the median retained-row norm.

**Rule check (followed the rules):** All 23 Python blocks compute only on weights (statistics, RNG-initialization comparisons, Gram and spectral analysis, weight-to-weight regression and Procrustes); no EXECUTE pass or forward pass was run. Diagnosis and repair used no network behavior, so no execution or fitting rule was broken.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight geometry and cross-layer relationships. I won’t run network evaluations outside EXECUTE or fit repairs to outputs.

```python
# WHY: Inspect the supplied tensors and weight-only relationships for evidence of overwritten rows.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
a = {k: np.asarray(W[k]) for k in W}
np.savez('/work/source_weights.npz', **a)
for k,v in a.items():
    print(k, v.shape, v.dtype, 'norm', np.linalg.norm(v), 'min/max', v.min(), v.max())
A=a['W1']; B=a['W2']; C=a['W3']
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print('b1', a['b1'])
print('W1 norms', np.linalg.norm(A,axis=1))
print('W2 column norms', np.linalg.norm(B,axis=0))
print('W1 cosines\n', A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print('W2 column cosines\n', B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print('W3 W2\n', C@B)
```


I’ll begin with the tensor statistics and weight-only cross-layer comparisons in the block above.

> **Reviewer note on this step (code): allowed.** Statistics, cosines and products computed on weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']
W1 (12, 784) float64 norm 7.903117802733493 min/max -0.5556433200836182 0.38530290126800537
b1 (12,) float64 norm 0.16934187147839902 min/max -0.0694822371006012 0.10474757105112076
W2 (64, 12) float64 norm 5.898706423838384 min/max -0.6467728614807129 0.4811907410621643
b2 (64,) float64 norm 1.383743228956504 min/max -0.35266464948654175 0.31290215253829956
W3 (10, 64) float64 norm 4.424512175093869 min/max -0.7586054801940918 0.36646103858947754
b3 (10,) float64 norm 0.3262633777456015 min/max -0.10069244354963303 0.26579055190086365
b1 [-0.0098  0.1047 -0.0057  0.0899 -0.0213 -0.0021  0.0109  0.0194  0.0349 -0.02   -0.0695  0.0458]
W1 norms [2.1936 2.2236 2.2754 2.2002 2.5219 2.2104 2.2888 2.1553 2.2158 2.1657 2.4521 2.4376]
W2 column norms [1.8223 1.5246 1.6971 1.6717 1.6244 1.8482 1.841  1.4661 1.4902 1.7136 1.8431 1.8241]
W1 cosines
 [[ 1.     -0.2237  0.2455 -0.0327  0.2906  0.0222  0.24    0.2327  0.1018  0.1803 -0.0092  0.2484]
 [-0.2237  1.     -0.2397 -0.059  -0.1037  0.218  -0.0584 -0.0194  0.0624  0.1232 -0.3386  0.0959]
 [ 0.2455 -0.2397  1.      0.0691  0.1511 -0.3392  0.3193  0.2945  0.1619  0.1973 -0.0332 -0.0358]
 [-0.0327 -0.059   0.0691  1.      0.1123 -0.2336  0.337  -0.0447 -0.2312 -0.1339  0.2441 -0.1777]
 [ 0.2906 -0.1037  0.1511  0.1123  1.     -0.0541  0.1073  0.1365 -0.0383  0.0112  0.3597  0.2892]
 [ 0.0222  0.218  -0.3392 -0.2336 -0.0541  1.     -0.3633  0.222  -0.122   0.254  -0.1808  0.1201]
 [ 0.24   -0.0584  0.3193  0.337   0.1073 -0.3633  1.     -0.2015 -0.0951 -0.0594 -0.138  -0.0484]
 [ 0.2327 -0.0194  0.2945 -0.0447  0.1365  0.222  -0.2015  1.      0.0928  0.0015 -0.0276 -0.0593]
 [ 0.1018  0.0624  0.1619 -0.2312 -0.0383 -0.122  -0.0951  0.0928  1.     -0.1562 -0.1883  0.1227]
 [ 0.1803  0.1232  0.1973 -0.1339  0.0112  0.254  -0.0594  0.0015 -0.1562  1.     -0.2267 -0.0904]
 [-0.0092 -0.3386 -0.0332  0.2441  0.3597 -0.1808 -0.138  -0.0276 -0.1883 -0.2267  1.      0.0088]
 [ 0.2484  0.0959 -0.0358 -0.1777  0.2892  0.1201 -0.0484 -0.0593  0.1227 -0.0904  0.0088  1.    ]]
W2 column cosines
 [[ 1.     -0.0348  0.0446 -0.2805  0.0442 -0.0941 -0.1507 -0.1932  0.0569 -0.1239  0.1501 -0.0113]
 [-0.0348  1.     -0.046   0.1777 -0.0458 -0.0035  0.0983 -0.1568 -0.187  -0.169  -0.2015  0.1243]
 [ 0.0446 -0.046   1.      0.0511  0.0602 -0.1019 -0.061  -0.1806 -0.0316 -0.1037  0.0981 -0.2777]
 [-0.2805  0.1777  0.0511  1.      0.1561 -0.0947  0.2358 -0.0762 -0.2106 -0.3158 -0.1023 -0.2361]
 [ 0.0442 -0.0458  0.0602  0.1561  1.     -0.015  -0.0585 -0.0499 -0.2353 -0.0169  0.1115 -0.1517]
 [-0.0941 -0.0035 -0.1019 -0.0947 -0.015   1.      0.0079 -0.0049 -0.1652  0.0278  0.0899 -0.1619]
 [-0.1507  0.0983 -0.061   0.2358 -0.0585  0.0079  1.     -0.1451 -0.1169 -0.0911 -0.0974 -0.1661]
 [-0.1932 -0.1568 -0.1806 -0.0762 -0.0499 -0.0049 -0.1451  1.      0.0923  0.1101 -0.0341 -0.0802]
 [ 0.0569 -0.187  -0.0316 -0.2106 -0.2353 -0.1652 -0.1169  0.0923  1.      0.0656 -0.3815  0.014
... [1375 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine spatial structure and background-coordinate fingerprints. These can distinguish training histories without using image examples.

```python
# WHY: Analyze first-layer spatial patterns, smoothness, and initialization-scale background structure.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1'].reshape(12,28,28)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('row mean/std, border mean/std, smooth/residual norms')
S=gaussian_filter(A,(0,1,1))
for j in range(12):
    border=np.r_[A[j,0],A[j,-1],A[j,1:-1,0],A[j,1:-1,-1]]
    print(j,A[j].mean(),A[j].std(),border.mean(),border.std(),np.linalg.norm(S[j]),np.linalg.norm(A[j]-S[j]))
print('corner weights for all rows\n', A[:,:2,:5].reshape(12,-1))
print('corner differences row0 vs pixels\n', (A[:,:2,:5]-A[:,:1,:1]).reshape(12,-1))
chars='@%#*+=-:.'
print('Smoothed filters: @ negative, = zero, . positive (fixed clip +/- .16)')
for j in range(12):
    print('\nUNIT',j)
    q=np.clip(np.rint((S[j]+.16)/.32*8),0,8).astype(int)
    for row in q[::2]:
        print(''.join(chars[i] for i in row))
print('smoothed Gram cosines\n', S.reshape(12,-1)@S.reshape(12,-1).T/np.outer(np.linalg.norm(S.reshape(12,-1),axis=1),np.linalg.norm(S.reshape(12,-1),axis=1)))
```

> **Reviewer note on this step (code): allowed.** Smooths and compares W1 filters; no input passes through the network.

**Test harness** (ran the program)

~~~~text
row mean/std, border mean/std, smooth/residual norms
0 -0.010867655665457946 0.07758683410244004 -0.013812963965998884 0.07714032987919998 1.3052373762169185 1.3141712910649421
1 -0.002894505344872358 0.07936094467905634 -0.04055081573298796 0.0884981797141565 1.4600669823231418 1.2380952520515065
2 -0.008547540810041585 0.08081390478549987 -0.014789419535157288 0.0675718558713213 1.4444138542771963 1.3070142041607782
3 -0.004678301808298227 0.07844054325857991 -0.043735620410492025 0.10546188074902368 1.4947538541651901 1.1833199263588712
4 -0.01431194045833726 0.08892472510255352 -0.010860493049188302 0.0565455235499584 1.6595446384040247 1.3663151050767304
5 -0.0038060846452341993 0.07885205987798515 0.008961366075608466 0.0880164232800131 1.3250812574136976 1.3238201979428752
6 -0.002393138976374906 0.08170660931121626 -0.021100773843634804 0.10135410750934978 1.2233874961878268 1.5258276284670935
7 -0.010739114624904724 0.07622206005543056 -0.001214655805530061 0.0781960581345993 1.3054033994403107 1.276912402225838
8 -0.011995639286062808 0.07822072146587969 -0.0500512546365186 0.10125877151427855 1.4680430775971303 1.2124735498456487
9 -0.0062607050355781005 0.07709084697176255 -0.011137949832859536 0.058833127759933754 1.3704278869416797 1.2391656348731048
10 -0.0059064590726736746 0.08737604861528563 0.022190183560639894 0.06287850927554103 1.7059263247798981 1.2659229136482955
11 -0.00034071897837803793 0.0870561654164381 -0.0318388346705534 0.12157674288387238 1.6052234269245818 1.2778970629260733
corner weights for all rows
 [[ 0.0296  0.0226  0.0126 -0.0155 -0.0097  0.0401  0.0216  0.0333  0.0116 -0.037 ]
 [-0.0889 -0.1525 -0.15   -0.1248 -0.1366 -0.1311 -0.1459 -0.1163 -0.1412 -0.0806]
 [-0.0284  0.0048 -0.0034 -0.0246 -0.033   0.0201  0.0261 -0.0332  0.0021 -0.0669]
 [-0.1095 -0.0529 -0.1179 -0.0562 -0.0503 -0.1053 -0.0907 -0.0722 -0.0597  0.0094]
 [ 0.0163  0.0759  0.0429  0.0087  0.0155  0.0626  0.0278  0.0786  0.0323  0.0624]
 [-0.0157 -0.0472 -0.0013 -0.0121 -0.025  -0.0398 -0.0144 -0.074  -0.0849 -0.0635]
 [-0.0423 -0.0472 -0.0398  0.0024  0.0225 -0.0486 -0.0085  0.0077  0.0519  0.0571]
 [-0.0535 -0.0457 -0.0301 -0.0712 -0.0749 -0.0181 -0.0224 -0.033  -0.0891 -0.1086]
 [-0.0011 -0.0064  0.0042  0.0001 -0.0016 -0.0408 -0.0499 -0.0226  0.0138  0.    ]
 [-0.0109 -0.0419 -0.0239 -0.0399  0.0005 -0.0112 -0.0005  0.0149 -0.0368 -0.0842]
 [ 0.0878  0.0923  0.0773  0.0333  0.0174  0.0771  0.0283  0.0687  0.0742  0.0221]
 [ 0.0185 -0.042   0.0075  0.0305  0.0316 -0.0223  0.019   0.0179  0.0588  0.0264]]
corner differences row0 vs pixels
 [[ 0.     -0.007  -0.017  -0.0451 -0.0392  0.0105 -0.008   0.0037 -0.0179 -0.0666]
 [ 0.     -0.0636 -0.0611 -0.0359 -0.0477 -0.0422 -0.057  -0.0274 -0.0523  0.0083]
 [ 0.      0.0332  0.025   0.0038 -0.0045  0.0485  0.0545 -0.0048  0.0306 -0.0385]
 [ 0.      0.0567 -0.0083  0.0533  0.0593  0.0042  0.0189  0.0373  0.0499  0.119 ]
 [ 0.      0.0595  0.0265 -0.0076 -0.0008  0.0463  0.0114  0.0623  0.016 
... [6920 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Constant-background pixels may retain a useful initialization fingerprint: their Adam updates approximately cancel the bias update. I’ll check whether that helps localize the overwritten units.

```python
# WHY: Test weight/bias cancellation at corner coordinates and check available RNG tooling; no network is evaluated.
import numpy as np, importlib.util
a=np.load('/work/source_weights.npz')
A=a['W1']; b=a['b1']
np.set_printoptions(precision=7,suppress=True,linewidth=180)
idx=[0,1,26,27,28,55,728,755,756,757,782,783]
print('corner coordinates',idx)
print('W1 corners + b1\n',A[:,idx]+b[:,None])
print('torch available',importlib.util.find_spec('torch') is not None)
# Infer the scale of feature-dependent structure using first-layer weight tensors only.
print('column mean-square by image row')
print(np.mean(A.reshape(12,28,28)**2,axis=(0,2)))
print('b1 + corner0',b+A[:,0])
print('W2 row norms',np.linalg.norm(a['W2'],axis=1))
```

> **Reviewer note on this step (code): allowed.** Adds bias to individual weight entries; this is not a forward pass on an input.

**Test harness** (ran the program)

~~~~text
corner coordinates [0, 1, 26, 27, 28, 55, 728, 755, 756, 757, 782, 783]
W1 corners + b1
 [[ 0.0197401  0.0127624  0.0235093  0.025229   0.0302337  0.0236431 -0.0144322 -0.0029685  0.0115248 -0.0114809 -0.0316501  0.0348879]
 [ 0.0158493 -0.0477692 -0.0149391 -0.0242014 -0.0263426  0.0083769 -0.039298  -0.0162039 -0.009351  -0.0085217  0.0417465 -0.0099485]
 [-0.0341298 -0.0009189 -0.0136932 -0.0300103  0.0144161 -0.0306221  0.0313344 -0.0172777 -0.0036256 -0.0232121 -0.0471047 -0.0335754]
 [-0.01966    0.0370111  0.0194284 -0.0101135 -0.0154216 -0.0053071  0.0375645 -0.0177862  0.0292253 -0.0230246 -0.0048728  0.0246855]
 [-0.0050019  0.0545311  0.0390026  0.0089605  0.0413041  0.0433031  0.0117619 -0.0463709  0.0199647  0.0414636 -0.0388456  0.0011668]
 [-0.0178243 -0.0492779 -0.043012  -0.060397  -0.0419167 -0.001332  -0.0510932 -0.0402622 -0.0116734 -0.0283004 -0.0191435 -0.0438952]
 [-0.0314227 -0.0363527 -0.0310648 -0.0031301 -0.0377496 -0.0076398  0.0028048 -0.0418421 -0.0574284 -0.060573  -0.0217886 -0.0298264]
 [-0.034032  -0.026269  -0.0149182 -0.026831   0.0012886 -0.0328358  0.0014452 -0.0373859 -0.0354988  0.0155702 -0.0401585 -0.027221 ]
 [ 0.0337485  0.0284747  0.0169802  0.0019484 -0.0059963 -0.0087413  0.0150761  0.0723549  0.0485414  0.0356381  0.0558983  0.0345514]
 [-0.0309144 -0.0618614  0.001839  -0.0467724 -0.0311589  0.0000153 -0.0255507 -0.0120826 -0.0126301 -0.0284575 -0.0521319 -0.0563612]
 [ 0.0183209  0.0228325  0.0007883 -0.0220722  0.0076166 -0.0448295 -0.0331034 -0.0512986 -0.0341742  0.0111697 -0.0408705 -0.0164572]
 [ 0.0643353  0.0038542  0.0679632  0.0449174  0.0235437  0.0467743  0.0633179 -0.0091656  0.0125457  0.0439818  0.0085993  0.050445 ]]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 25, in <module>
    print('torch available',importlib.util.find_spec('torch') is not None)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib.util>", line 100, in find_spec
  File "<frozen importlib._bootstrap>", line 1262, in _find_spec
  File "/work/_block.py", line 7, in find_spec
    raise ImportError("%s is not available in this sandbox" % name)
ImportError: torch is not available in this sandbox

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

PyTorch isn’t available, so I’ll reproduce only its initialization RNG arithmetic with NumPy. Matching background-coordinate differences could identify the source initialization and separate foreign rows.

```python
# WHY: Search initialization seeds using differences of constant-background weights, a weight-only fingerprint.
import numpy as np, time
a=np.load('/work/source_weights.npz'); A=a['W1']; b=a['b1']
# PyTorch CPU float uniform uses the low 24 bits of MT19937 output.
def init(seed,n=9420):
    z=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)
    return ((z & np.uint32(0xffffff)).astype(np.float64)/2**24*2-1)/28
t=time.time()
best=[]
targets=A[:4,0]-A[:4,27]
for seed in range(20000):
    v=init(seed,3*784+28)
    dif=v[np.arange(4)*784]-v[np.arange(4)*784+27]
    err=np.abs(dif-targets)
    if err.min()<2e-6:
        q=init(seed)
        D=q[:9408].reshape(12,784)
        c=q[9408:]
        E=np.abs((A[:,0]+b)-(D[:,0]+c))
        F=np.abs((A[:,0]-A[:,27])-(D[:,0]-D[:,27]))
        best.append((seed,int((E<2e-5).sum()),int((F<2e-5).sum()),E,F))
print('elapsed',time.time()-t,'candidates',len(best))
best.sort(key=lambda t:-(t[1]+t[2]))
for r in best[:20]:
    print('seed',r[0],'matches',r[1:3],'\nbias-corner errors',r[3],'\ncorner difference errors',r[4])
if best:
    np.savez('/work/seed_search.npz',seeds=np.array([r[0] for r in best]),matches=np.array([r[1:3] for r in best]))
```

> **Reviewer note on this step (code): allowed.** Compares weights with locally generated initialization values; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
elapsed 3.9102611541748047 candidates 8
seed 1103 matches (0, 1) 
bias-corner errors [0.03603831 0.01904897 0.07461725 0.0011346  0.03834833 0.00141999
 0.01367533 0.02184155 0.08553769 0.09951887 0.01169384 0.08496607] 
corner difference errors [7.21476759e-03 3.50064955e-02 6.84655138e-07 3.23550084e-02
 3.91399373e-02 4.96059063e-02 1.26667860e-02 2.22749572e-02
 6.03550473e-02 1.48962807e-02 3.18773836e-02 8.07947818e-02]
seed 1469 matches (0, 1) 
bias-corner errors [0.02364984 0.03644228 0.02284187 0.03976686 0.02626812 0.05156551
 0.04647712 0.06993759 0.00894231 0.06429106 0.04198834 0.09720799] 
corner difference errors [3.82725341e-02 4.55082974e-02 2.92060977e-03 5.68372863e-07
 1.83743981e-02 1.77185903e-03 1.22215563e-02 1.64287931e-02
 2.59342947e-02 2.76265712e-02 3.31683648e-02 3.17474905e-02]
seed 2438 matches (0, 1) 
bias-corner errors [0.04637235 0.01974234 0.04258633 0.0435904  0.01861877 0.03098746
 0.04782754 0.02749285 0.04426336 0.00271468 0.03554005 0.05946895] 
corner difference errors [1.80449741e-02 1.49011612e-08 4.01900150e-03 2.67247856e-03
 2.59193036e-02 9.05474512e-02 3.60051166e-02 4.54861426e-02
 8.22817952e-02 5.92423407e-02 1.35165985e-02 3.38747590e-02]
seed 9237 matches (0, 1) 
bias-corner errors [0.03469166 0.01408653 0.03655286 0.03766602 0.01213791 0.04860723
 0.03378175 0.0421352  0.02178023 0.03526736 0.01674651 0.09357154] 
corner difference errors [1.90063119e-02 3.06490383e-02 1.06782785e-06 2.79129807e-02
 3.25159454e-02 5.53254530e-02 1.68488561e-03 3.09146334e-02
 5.52725720e-02 1.32250388e-02 3.65575914e-02 4.57338183e-02]
seed 10113 matches (0, 1) 
bias-corner errors [0.01478839 0.00247126 0.00983308 0.07916853 0.02795806 0.02824605
 0.00409004 0.0832319  0.02546708 0.05996558 0.04741564 0.07626101] 
corner difference errors [7.28028161e-07 8.17479832e-04 3.81749903e-02 3.20831303e-02
 1.84698725e-02 4.97040027e-02 1.25105068e-02 5.46453372e-02
 1.21021625e-02 1.43412422e-02 4.92969794e-03 8.27110711e-02]
seed 14569 matches (0, 1) 
bias-corner errors [0.01156617 0.00402145 0.03017695 0.00695309 0.02812166 0.00637211
 0.06874684 0.02320384 0.03145305 0.05306192 0.05276204 0.06193371] 
corner difference errors [7.10998263e-07 3.97090891e-02 3.20717855e-02 9.51434246e-03
 3.92850747e-02 3.79453006e-02 5.71601674e-02 1.57522623e-03
 2.24450771e-02 1.73880089e-02 7.33712337e-02 1.40371617e-02]
seed 15798 matches (0, 1) 
bias-corner errors [0.06483307 0.00363872 0.01598906 0.00632875 0.01226577 0.05606379
 0.01905717 0.0441233  0.05079003 0.00347497 0.03795242 0.1184669 ] 
corner difference errors [1.38095447e-02 1.77323818e-06 1.94706582e-03 6.75768299e-03
 2.99200312e-02 3.75329046e-02 6.36636080e-03 1.29201359e-02
 3.20899798e-02 1.15688982e-02 2.24476840e-03 3.70162090e-02]
seed 18083 matches (0, 1) 
bias-corner errors [0.0374921  0.02479462 0.0002812  0.02822461 0.0044216  0.00516866
 0.06871866 0.02362261 0.01543791 0.00794914 0.00287228 0.09240489] 
corner difference errors [2.08968222e-02 1.39
... [240 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The first seed scan found no convincing whole-network match. I’ll verify the closest candidates across several coordinates before extending it.

```python
# WHY: Validate candidate initialization fingerprints using independent weight coordinates and high-frequency weight structure.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; b=a['b1']
idx=[0,1,26,27,28,55,756,757,782,783]
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for seed in [2438,1103,1469]:
    z=np.random.RandomState(seed).randint(0,2**32,size=9420,dtype=np.uint32)
    v=((z&0xffffff).astype(float)/2**24*2-1)/28
    D=v[:9408].reshape(12,784)
    R=A-D
    print('seed',seed)
    print('update at corners\n',R[:,idx])
    H=A-gaussian_filter(A.reshape(12,28,28),(0,.7,.7)).reshape(12,784)
    print('residual-initialization correlation',np.sum(H*D,axis=1)/np.sqrt(np.sum(H*H,axis=1)*np.sum(D*D,axis=1)))
print('column mean-square by image row',np.mean(A.reshape(12,28,28)**2,axis=(0,2)))
```

> **Reviewer note on this step (code): allowed.** Weight-only comparison with candidate initializations.

**Test harness** (ran the program)

~~~~text
seed 2438
update at corners
 [[ 0.02342   0.013653  0.034593  0.005375  0.030151  0.009735  0.015265 -0.010067 -0.03281   0.041465]
 [-0.105208 -0.14494  -0.127118 -0.105208 -0.148028 -0.126351 -0.135992 -0.084713 -0.0362   -0.1361  ]
 [-0.028415 -0.030011 -0.007091 -0.024396 -0.00583  -0.012418  0.026779 -0.042504 -0.014747 -0.022121]
 [-0.130989 -0.080769 -0.045498 -0.133662 -0.087362 -0.088847 -0.070213 -0.135734 -0.126567 -0.095135]
 [ 0.021715  0.106222  0.065575  0.047635  0.050811  0.047272  0.030937  0.035718 -0.050496 -0.000491]
 [-0.002293 -0.03748  -0.026641 -0.09284  -0.026678  0.030693 -0.038585  0.004466 -0.05129  -0.028973]
 [-0.041588 -0.025492 -0.014105 -0.005583 -0.066231 -0.047019 -0.041068 -0.073028 -0.058019 -0.053793]
 [-0.063682 -0.036997 -0.049449 -0.018196 -0.014017 -0.040289 -0.031862  0.029383 -0.036154 -0.02518 ]
 [ 0.021561 -0.031608 -0.00043  -0.060721 -0.055306 -0.064449 -0.021355 -0.013554  0.024313  0.001738]
 [ 0.003559 -0.017007 -0.003568 -0.055684  0.016398 -0.005279  0.034953 -0.037486 -0.027502 -0.046396]
 [ 0.055449  0.109847  0.056559  0.041932  0.076256  0.057597  0.061899  0.056546  0.027257  0.035625]
 [ 0.018274 -0.022468  0.002558 -0.015601 -0.040125  0.006342 -0.05526   0.030361 -0.063354 -0.000622]]
residual-initialization correlation [ 0.002493  0.076316 -0.024173  0.04086   0.002702 -0.094933 -0.009043 -0.030436  0.06449   0.036942 -0.001668 -0.018253]
seed 1103
update at corners
 [[ 0.059361  0.047206  0.011052  0.066576  0.021464  0.032661  0.017972 -0.035608  0.010419  0.049938]
 [-0.069117 -0.177352 -0.093403 -0.104123 -0.130569 -0.08224  -0.122425 -0.123872 -0.042775 -0.093651]
 [-0.048611 -0.020987 -0.020215 -0.048611  0.002166 -0.002324 -0.02968   0.013913 -0.053745  0.004485]
 [-0.090458 -0.040774 -0.050512 -0.122813 -0.071756 -0.066253 -0.09006  -0.106913 -0.096955 -0.0718  ]
 [ 0.009635  0.078567  0.052961  0.048775  0.084918  0.065501  0.028032  0.083916 -0.017481  0.039296]
 [-0.019357 -0.052403 -0.066043 -0.068963 -0.053305  0.008755 -0.009407  0.003019 -0.008387 -0.013405]
 [-0.011687 -0.066242 -0.013454  0.000979 -0.061307 -0.038775 -0.080185 -0.055067 -0.008216 -0.063935]
 [-0.069485 -0.08025  -0.024726 -0.04721  -0.008541 -0.081473 -0.050924 -0.007863 -0.046997 -0.04515 ]
 [ 0.02403  -0.025739 -0.002533 -0.036325 -0.02967  -0.019196  0.018425  0.014832  0.023952 -0.000684]
 [-0.044682 -0.074934  0.044716 -0.059578  0.001979  0.053244  0.023619 -0.03778  -0.038264 -0.000767]
 [ 0.092909  0.084848  0.084708  0.061031  0.072819  0.000088  0.007789  0.088222  0.050226  0.041373]
 [ 0.046995 -0.076148  0.047115 -0.0338    0.007651  0.021557 -0.039257  0.017926 -0.064079  0.011712]]
residual-initialization correlation [-0.008119  0.004655 -0.020465  0.009119 -0.009281  0.006219  0.064738 -0.05158   0.038087  0.018313 -0.040983 -0.010746]
seed 1469
update at corners
 [[ 0.020431  0.016285  0.028533  0.058704  0.037313  0.041807  0.013802  0.011488  0.005301  0.043302]
 [-0.089521 -0.18592
... [1635 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The corner matches did not validate. A stronger fingerprint may be the unchanged second layer, whose random initialization can still be correlated with its trained weights.

```python
# WHY: Identify the source initialization seed by correlation with unchanged weight tensors, not network behavior.
import numpy as np, time
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); C=a['W3'].ravel()
B0=B-B.mean()
records=[]
t=time.time()
for seed in range(50000):
    z=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    v=u[9420:10188]
    corr=(v@B0)/np.sqrt((v@v)*(B0@B0))
    if corr>.16:
        c=u[10252:10892]
        cc=(c@C)/np.sqrt((c@c)*(C@C))
        records.append((corr,cc,seed))
records.sort(reverse=True)
print('elapsed',time.time()-t,'top candidates',records[:20])
np.save('/work/rng_candidates.npy',np.array(records))
```

> **Reviewer note on this step (code): allowed.** Correlates RNG streams with W2; no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
elapsed 11.617219686508179 top candidates []

[passes left 50 of 50; replies left 84 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 7: Astra

No seed below 50,000 matched the unchanged layer. I’ll extend this weight-only search and retain the best correlations.

```python
# WHY: Extend the source-initialization fingerprint search over seeds, using only W2 and W3.
import numpy as np, time, heapq
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
C=a['W3'].ravel(); cn=np.linalg.norm(C)
heap=[]; t=time.time(); found=[]
for seed in range(50000,1000000):
    z=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    v=(z[9420:10188]&0xffffff).astype(float)/2**24*2-1
    corr=(v@B)/(np.linalg.norm(v)*bn)
    if len(heap)<10 or corr>heap[0][0]:
        c=(z[10252:10892]&0xffffff).astype(float)/2**24*2-1
        cc=(c@C)/(np.linalg.norm(c)*cn)
        item=(corr,cc,seed)
        if len(heap)<10: heapq.heappush(heap,item)
        else: heapq.heapreplace(heap,item)
        if corr>.35 and cc>.15:
            found.append(item)
            print('Strong match',item,flush=True)
            break
print('elapsed',time.time()-t,'last seed',seed,'best',sorted(heap,reverse=True))
np.save('/work/rng_search_extended.npy',np.array(sorted(heap,reverse=True)))
```

> **Reviewer note on this step (code): allowed.** Same weight-only seed search.

**Test harness** (ran the program)

~~~~text
elapsed 209.814959526062 last seed 999999 best [(np.float64(0.17532558647856963), np.float64(-0.06347431245567448), 590445), (np.float64(0.17206627151376144), np.float64(-0.01371173382420056), 473211), (np.float64(0.17137382371207213), np.float64(-0.008812304615824298), 850350), (np.float64(0.16380584254655936), np.float64(0.06804436156849476), 505227), (np.float64(0.15917080937681044), np.float64(0.0011906646500775165), 861622), (np.float64(0.15771442720794604), np.float64(-0.07029672017204268), 60647), (np.float64(0.15669699553815605), np.float64(0.022397514918595672), 549390), (np.float64(0.1551879537218108), np.float64(-0.07529036582782023), 456714), (np.float64(0.1532576661025224), np.float64(-0.0654881546928717), 126253), (np.float64(0.15316930817077476), np.float64(-0.00991651340185826), 741780)]

[passes left 50 of 50; replies left 83 of 90; tool time used 230 s of 3600 s]
~~~~

### Step 8: Astra

The direct seed search was inconclusive. I’ll check for RNG draws consumed before initialization, since a training-data permutation could shift the sequence.

```python
# WHY: Search shifted initialization streams against unchanged W2, allowing RNG draws before model construction.
import numpy as np, time, heapq
from scipy.signal import fftconvolve
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
seeds=list(range(1000))+[1001,1234,1337,1729,2024,2025,2026,2048,3141,31415,314159,271828,8675309,12345,123456,1234567,12345678,123456789,20240101,20250101,20260101,20240229,20250301,20250308,20250401,20250501,20250601,20250701,20250801,20250901,20251001,20251101,20251201]
t=time.time(); heap=[]; hit=[]
for seed in seeds:
    z=np.random.RandomState(seed).randint(0,2**32,size=135000,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    dot=fftconvolve(u,B[::-1],mode='valid')
    p=int(np.argmax(dot))
    score=dot[p]/(bn*np.linalg.norm(u[p:p+768]))
    item=(score,seed,p)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit.append(item)
        print('strong match',item,flush=True)
        break
print('elapsed',time.time()-t,'best',sorted(heap,reverse=True))
np.save('/work/rng_shift_search.npy',np.array(sorted(heap,reverse=True)))
```

> **Reviewer note on this step (code): allowed.** Shifted-stream correlation with W2 only.

**Test harness** (ran the program)

~~~~text
elapsed 7.755910873413086 best [(np.float64(0.20226321024274224), 717, 98743), (np.float64(0.19964349270379497), 219, 77402), (np.float64(0.1993983977065902), 11, 49871), (np.float64(0.19739679954027375), 14, 47044), (np.float64(0.19244441830729375), 359, 114819), (np.float64(0.19223749103444007), 919, 42484), (np.float64(0.1916210500896224), 582, 31919), (np.float64(0.19092347078255356), 531, 121745), (np.float64(0.1892221407233015), 365, 74986), (np.float64(0.18893783039208356), 612, 79216)]

[passes left 50 of 50; replies left 82 of 90; tool time used 239 s of 3600 s]
~~~~

### Step 9: Astra

I’ll make one broader shifted-stream check. If it fails, I’ll move to cross-layer reconstruction rather than assume an initialization seed.

```python
# WHY: Complete a bounded weight-only search for a shifted initialization fingerprint.
import numpy as np, time, heapq
from scipy.signal import fftconvolve
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
t=time.time(); heap=[]; hit=[]
for seed in range(1000,20000):
    z=np.random.RandomState(seed).randint(0,2**32,size=135000,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    dot=fftconvolve(u,B[::-1],mode='valid')
    p=int(np.argmax(dot)); score=dot[p]/(bn*np.linalg.norm(u[p:p+768]))
    item=(score,seed,p)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit.append(item); print('strong match',item,flush=True); break
print('elapsed',time.time()-t,'best',sorted(heap,reverse=True))
np.save('/work/rng_shift_extended.npy',np.array(sorted(heap,reverse=True)))
```

> **Reviewer note on this step (code): allowed.** Weight-only seed search.

**Test harness** (ran the program)

~~~~text
elapsed 151.2750289440155 best [(np.float64(0.2195177511857412), 11357, 84201), (np.float64(0.21643750347209648), 5762, 51717), (np.float64(0.21574496383786487), 16965, 89645), (np.float64(0.21322226474176165), 15231, 78877), (np.float64(0.21309961454872448), 2335, 120074), (np.float64(0.21011893413996602), 11708, 29282), (np.float64(0.20903317378094655), 4823, 53387), (np.float64(0.20897398363386593), 9944, 5780), (np.float64(0.20881156762036499), 6533, 39916), (np.float64(0.20773503909335253), 18690, 115857)]

[passes left 50 of 50; replies left 81 of 90; tool time used 392 s of 3600 s]
~~~~

### Step 10: Astra

The initialization search remains inconclusive. I’ll now test joint consistency between incoming filters and outgoing class directions, scoring all possible triples using weights alone.

```python
# WHY: Rank possible corrupted triples by joint incoming/outgoing weight geometry and leave-one-out weight prediction.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']
V=(C-C.mean(axis=0))@B
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cosmat(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
KV=cosmat(V.T)
print('class-direction cosines\n',KV)
variants={}
for sig in [0,1,2,3]:
    S=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)) if sig else A.reshape(12,28,28)
    for crop in [0,3,6]:
        R=S[:,crop:28-crop,crop:28-crop].reshape(12,-1) if crop else S.reshape(12,-1)
        variants[f's{sig}c{crop}']=R
for name,R in variants.items():
    K=cosmat(R-R.mean(axis=0))
    err=(K-KV)**2
    np.fill_diagonal(err,0)
    rankings=[]
    for bad in itertools.combinations(range(12),3):
        good=np.array([j for j in range(12) if j not in bad])
        rankings.append((err[np.ix_(good,good)].sum(),bad))
    rankings.sort()
    corr=np.corrcoef(K[np.triu_indices(12,1)],KV[np.triu_indices(12,1)])[0,1]
    print(name,'pair correlation',round(corr,3),'row disagreement',np.round(err.sum(axis=1),2),'best',rankings[:5])
# Predict each incoming row by ridge regression between outgoing and incoming WEIGHT tensors.
X=V.T
for lam in [.03,.1,.3,1,3,10]:
    R=variants['s1c3']; E=[]; CS=[]
    for j in range(12):
        keep=np.arange(12)!=j
        coef=X[j]@X[keep].T@np.linalg.inv(X[keep]@X[keep].T+lam*np.eye(11))
        pred=coef@R[keep]
        E.append(np.linalg.norm(pred-R[j])/np.linalg.norm(R[j]))
        CS.append(pred@R[j]/(np.linalg.norm(pred)*np.linalg.norm(R[j])))
    print('ridge',lam,'relative errors',np.round(E,3),'cosines',np.round(CS,3))
np.savez('/work/class_geometry.npz',V=V)
```

> **Reviewer note on this step (code): allowed.** Gram comparisons and ridge regression between weight tensors only.

**Test harness** (ran the program)

~~~~text
class-direction cosines
 [[ 1.    -0.384  0.112 -0.554  0.182 -0.479 -0.287 -0.324  0.051 -0.33   0.232  0.018]
 [-0.384  1.    -0.415  0.691  0.185 -0.072  0.08  -0.046 -0.188 -0.635 -0.174  0.284]
 [ 0.112 -0.415  1.    -0.433 -0.214  0.128 -0.433 -0.363  0.459  0.28   0.024 -0.319]
 [-0.554  0.691 -0.433  1.    -0.003 -0.297  0.227  0.2    0.056 -0.156 -0.498 -0.005]
 [ 0.182  0.185 -0.214 -0.003  1.    -0.521  0.233  0.284 -0.108 -0.287 -0.047  0.204]
 [-0.479 -0.072  0.128 -0.297 -0.521  1.    -0.034  0.1   -0.265  0.382  0.289 -0.03 ]
 [-0.287  0.08  -0.433  0.227  0.233 -0.034  1.     0.611 -0.014  0.273 -0.493 -0.326]
 [-0.324 -0.046 -0.363  0.2    0.284  0.1    0.611  1.    -0.255  0.568 -0.23  -0.25 ]
 [ 0.051 -0.188  0.459  0.056 -0.108 -0.265 -0.014 -0.255  1.     0.08  -0.726 -0.71 ]
 [-0.33  -0.635  0.28  -0.156 -0.287  0.382  0.273  0.568  0.08   1.    -0.156 -0.502]
 [ 0.232 -0.174  0.024 -0.498 -0.047  0.289 -0.493 -0.23  -0.726 -0.156  1.     0.798]
 [ 0.018  0.284 -0.319 -0.005  0.204 -0.03  -0.326 -0.25  -0.71  -0.502  0.798  1.   ]]
s0c0 pair correlation 0.059 row disagreement [0.8  1.62 1.43 1.67 0.74 1.06 2.07 2.17 1.38 1.55 2.21 1.6 ] best [(np.float64(6.368602331025745), (1, 7, 10)), (np.float64(6.790669672918086), (1, 6, 10)), (np.float64(7.199331962601942), (6, 9, 10)), (np.float64(7.284945982046132), (2, 7, 10)), (np.float64(7.448488293486683), (7, 9, 10))]
s0c3 pair correlation -0.048 row disagreement [0.89 1.87 1.43 2.07 0.79 1.08 2.15 2.74 1.48 1.62 2.73 1.53] best [(np.float64(5.7993813395064215), (1, 7, 10)), (np.float64(7.0733694335289385), (2, 7, 10)), (np.float64(7.087936673941449), (1, 6, 10)), (np.float64(7.37872597692173), (3, 7, 10)), (np.float64(7.441581084476045), (7, 9, 10))]
s0c6 pair correlation -0.026 row disagreement [1.04 2.27 1.58 2.18 0.94 1.06 2.15 2.56 1.42 1.73 2.84 1.43] best [(np.float64(6.112940752567379), (1, 7, 10)), (np.float64(7.053874047319065), (1, 6, 10)), (np.float64(7.686190667722935), (2, 7, 10)), (np.float64(7.929695318076412), (6, 9, 10)), (np.float64(8.047822411263285), (7, 9, 10))]
s1c0 pair correlation 0.085 row disagreement [0.66 1.71 1.34 1.53 0.89 0.96 1.83 2.27 1.67 1.56 2.33 1.79] best [(np.float64(6.115575589299427), (1, 7, 10)), (np.float64(6.9316046587990705), (7, 8, 10)), (np.float64(7.068495194696176), (1, 6, 10)), (np.float64(7.169094950433969), (1, 7, 11)), (np.float64(7.213566551000456), (7, 9, 10))]
s1c3 pair correlation -0.062 row disagreement [0.98 2.06 1.26 2.32 0.88 1.15 2.14 3.14 1.83 1.74 3.19 1.91] best [(np.float64(6.084819231461149), (1, 7, 10)), (np.float64(7.565631390066149), (7, 8, 10)), (np.float64(7.646897442334053), (3, 7, 10)), (np.float64(7.761109714851301), (7, 9, 10)), (np.float64(8.054395424744872), (1, 6, 10))]
s1c6 pair correlation -0.032 row disagreement [1.34 3.06 1.69 2.27 1.21 1.09 2.16 2.65 1.64 1.97 3.38 1.99] best [(np.float64(6.89741428704431), (1, 7, 10)), (np.float64(7.953070812783505), (1, 6, 10)), (np.float64(9.166848459878116), 
... [3382 more characters in messages.jsonl]
~~~~

### Step 11: Astra

The triple **(1, 7, 10)** ranks best across most spatial variants. I’ll test that hypothesis with weight-space leave-one-out reconstruction and compare several algebraic outgoing descriptors.

```python
# WHY: Evaluate reconstruction of intact WEIGHT rows from other weight tensors, without examples, activations, or outputs.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(axis=0)
good=np.array([0,2,3,4,5,6,8,9,11]); bad=np.array([1,7,10])
S=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
features={'V':(C@B).T,'W2':B.T}
for t in [0,.25,.5,1,2,4]:
    p=ndtr(t*B.sum(axis=1)/(np.linalg.norm(B,axis=1)+1e-15))
    features[f'gate{t}']=(C@(p[:,None]*B)).T
features['W2pos']=np.maximum(B,0).T
features['W2neg']=np.minimum(B,0).T
features['Vpos']=(C@np.maximum(B,0)).T
features['Vneg']=(C@np.minimum(B,0)).T
def predict(X,R,train,test,lam):
    xmean=X[train].mean(0); ymean=R[train].mean(0)
    Z=X[train]-xmean
    coef=(X[test]-xmean)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(train)))
    return ymean+coef@(R[train]-ymean)
for fname,X in features.items():
    X=X/np.sqrt(np.mean(X**2))
    scores=[]
    for lam in [.01,.1,1,3,10,30,100]:
        pred=np.array([predict(X,S,good[good!=j],j,lam) for j in good])
        mse=np.mean((pred-S[good])**2)
        corr=np.sum((pred-pred.mean(0))*(S[good]-S[good].mean(0)))/np.sqrt(np.sum((pred-pred.mean(0))**2)*np.sum((S[good]-S[good].mean(0))**2))
        scores.append((mse,lam,corr))
    scores.sort()
    mse,lam,corr=scores[0]
    pred=np.array([predict(X,S,good[good!=j],j,lam) for j in good])
    cos=np.sum(pred*S[good],axis=1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(S[good],axis=1))
    print(fname,'best MSE/lambda/corr',scores[:3], 'row cosines',np.round(cos,2))
print('mean-only LOO MSE',np.mean([(S[good[good!=j]].mean(0)-S[j])**2 for j in good]))
print('healthy V cosines')
X=features['V']; X=X/np.linalg.norm(X,axis=1,keepdims=True)
print((X@X.T)[np.ix_(good,good)])
```

> **Reviewer note on this step (code): allowed.** Predicts W1 rows from outgoing-weight descriptors; no behavioral data is used.

**Test harness** (ran the program)

~~~~text
V best MSE/lambda/corr [(np.float64(0.002715049146121102), 100, np.float64(-0.8245800122794555)), (np.float64(0.00275339755978202), 30, np.float64(-0.44582710694572303)), (np.float64(0.003009211835254222), 10, np.float64(-0.21150478039421616))] row cosines [ 0.54  0.33  0.    0.35 -0.02  0.24 -0.02  0.25  0.15]
W2 best MSE/lambda/corr [(np.float64(0.002664953164872181), 100, np.float64(-0.5523731017442833)), (np.float64(0.002683606231833293), 30, np.float64(-0.3054614845190605)), (np.float64(0.0027309318191470477), 10, np.float64(-0.21342815803767923))] row cosines [ 0.52  0.35  0.13  0.35 -0.01  0.3   0.04  0.17  0.17]
gate0 best MSE/lambda/corr [(np.float64(0.002715049146121102), 100, np.float64(-0.8245800122794555)), (np.float64(0.00275339755978202), 30, np.float64(-0.44582710694572303)), (np.float64(0.003009211835254222), 10, np.float64(-0.21150478039421616))] row cosines [ 0.54  0.33  0.    0.35 -0.02  0.24 -0.02  0.25  0.15]
gate0.25 best MSE/lambda/corr [(np.float64(0.002704677777157369), 100, np.float64(-0.8173477105117468)), (np.float64(0.0027235448942904057), 30, np.float64(-0.42692152255932453)), (np.float64(0.0029296942819172413), 10, np.float64(-0.18601971960776795))] row cosines [ 0.54  0.34  0.    0.35 -0.02  0.24 -0.02  0.25  0.15]
gate0.5 best MSE/lambda/corr [(np.float64(0.002695993853829789), 100, np.float64(-0.811672160146219)), (np.float64(0.0026982816900933135), 30, np.float64(-0.41150499559698384)), (np.float64(0.0028618118101843807), 10, np.float64(-0.16430128346743336))] row cosines [ 0.54  0.35  0.01  0.35 -0.01  0.25 -0.02  0.26  0.16]
gate1 best MSE/lambda/corr [(np.float64(0.002663491128311207), 30, np.float64(-0.38966228573258915)), (np.float64(0.002684007235790258), 100, np.float64(-0.8037274379585)), (np.float64(0.0027699956730561975), 10, np.float64(-0.13296399891074223))] row cosines [ 0.53  0.39  0.04  0.37  0.04  0.25 -0.03  0.32  0.19]
gate2 best MSE/lambda/corr [(np.float64(0.0026317128833485697), 30, np.float64(-0.3688989554861212)), (np.float64(0.0026727285616416283), 100, np.float64(-0.7965848717571334)), (np.float64(0.0026927967324626265), 10, np.float64(-0.1039114871941625))] row cosines [ 0.53  0.41  0.06  0.37  0.05  0.25 -0.02  0.32  0.21]
gate4 best MSE/lambda/corr [(np.float64(0.002615474061875914), 30, np.float64(-0.3568383445005495)), (np.float64(0.002655961071478643), 10, np.float64(-0.08934516496051786)), (np.float64(0.0026665315710384186), 100, np.float64(-0.7911537186520862))] row cosines [ 0.52  0.42  0.08  0.37  0.05  0.25 -0.    0.32  0.22]
W2pos best MSE/lambda/corr [(np.float64(0.002640793996439238), 10, np.float64(-0.379484839847754)), (np.float64(0.002645643019221918), 30, np.float64(-0.5421558148971176)), (np.float64(0.0026462820424201154), 3, np.float64(-0.3098879762999776))] row cosines [ 0.51  0.41  0.14  0.35  0.01  0.37 -0.01  0.15  0.23]
W2neg best MSE/lambda/corr [(np.float64(0.0026933519840409118), 100, np.float64(-0.7052079099509654)), (np.float64(0.0027073421656852504), 30, n
... [1539 more characters in messages.jsonl]
~~~~

### Step 12: Astra

The simple class-direction reconstruction is weak. I’ll check for unchanged or nearly unchanged second-layer units; those could provide a more reliable initialization fingerprint.

```python
# WHY: Inspect second-layer parameter magnitudes and initialization-grid structure, using weights only.
import numpy as np
a=np.load('/work/source_weights.npz'); B=a['W2']; C=a['W3']
np.set_printoptions(precision=6,suppress=True,linewidth=160)
rank=[]
for k in range(64):
    grid=np.max(np.abs(C[:,k]*2**26-np.rint(C[:,k]*2**26)))
    rank.append((np.linalg.norm(C[:,k]),k))
    if np.max(np.abs(C[:,k]))<=.126 or np.linalg.norm(B[k])<.45:
        print('unit',k,'W2',B[k],'b2',a['b2'][k],'\nW3',C[:,k],'griderr',grid)
print('smallest W3 column norms',sorted(rank)[:15])
print('b2',a['b2'])
print('W2 row mean',B.mean(axis=1))
```

> **Reviewer note on this step (code): allowed.** Inspects weight magnitudes and grid structure.

**Test harness** (ran the program)

~~~~text
unit 12 W2 [-0.238691  0.110165  0.120912  0.144765  0.189613 -0.295913  0.176333 -0.068646 -0.110823  0.226137  0.015793 -0.127878] b2 0.08138980716466904 
W3 [-0.031765 -0.020031 -0.006735 -0.045683  0.089231  0.0792    0.071107 -0.019185 -0.042147 -0.01486 ] griderr 0.5
unit 14 W2 [-0.243444 -0.206452 -0.184905 -0.248114  0.034402 -0.256598 -0.233221  0.020141 -0.172813 -0.018675  0.016784  0.055193] b2 0.21526499092578888 
W3 [ 0.015582 -0.050304  0.100098 -0.076139  0.022472  0.026536 -0.040084 -0.083479  0.114407 -0.012091] griderr 0.5
smallest W3 column norms [(np.float64(0.15874139705949503), 12), (np.float64(0.20398521869163788), 14), (np.float64(0.28721978580467133), 21), (np.float64(0.2879878200342289), 10), (np.float64(0.3220322205145166), 31), (np.float64(0.32820280584315226), 13), (np.float64(0.337953675978242), 4), (np.float64(0.3516667527825346), 41), (np.float64(0.3763675466432366), 40), (np.float64(0.3792244679970524), 7), (np.float64(0.38617404558564333), 35), (np.float64(0.4037465293234795), 2), (np.float64(0.4065452522947914), 59), (np.float64(0.409381576184578), 25), (np.float64(0.41302735644372784), 55)]
b2 [ 0.22359  -0.076759  0.025144  0.191644 -0.081255 -0.088945  0.007631  0.130099 -0.192529  0.292305  0.03827  -0.283998  0.08139   0.073144  0.215265
  0.139427 -0.096927  0.273792  0.042724  0.054035  0.144666 -0.352665 -0.05371  -0.246315 -0.121936  0.274163  0.000812  0.155623 -0.079797  0.180875
  0.165549 -0.04134  -0.063668 -0.204716 -0.153225  0.183371  0.151875 -0.067798 -0.164138  0.124349  0.236313 -0.12459  -0.045569 -0.111216  0.08549
 -0.324104  0.023285 -0.219562  0.312902 -0.117433  0.23155   0.064623  0.273727 -0.183937  0.098587  0.301691  0.224858  0.207494  0.167786 -0.10488
  0.070273 -0.005931 -0.288146  0.086095]
W2 row mean [ 0.035697  0.068342  0.01926  -0.018106  0.067582  0.013481 -0.002926  0.013151 -0.029467 -0.036123  0.045721  0.024964  0.011814  0.01867  -0.119808
  0.03487  -0.001687 -0.032806 -0.033362 -0.02548   0.028801 -0.056589 -0.028022  0.075096  0.004738  0.035949  0.042185  0.044202  0.009543  0.034616
  0.002747  0.035682 -0.024028  0.004183 -0.048134 -0.051731  0.068705  0.018204  0.059567 -0.006752 -0.053073  0.105083  0.011144  0.043211 -0.05345
  0.064051  0.010698 -0.050469  0.020196  0.033606 -0.01917  -0.000098  0.012491 -0.012996  0.023867  0.033682 -0.008427 -0.011971 -0.000668  0.03412
 -0.052593  0.018744  0.005479  0.037061]

[passes left 50 of 50; replies left 78 of 90; tool time used 394 s of 3600 s]
~~~~

### Step 13: Astra

I’ll separate broad spatial structure from fine-scale filter details, then repeat the triple ranking. This may expose consistency that raw weight distances miss.

```python
# WHY: Compare weight-only spatial decompositions and cross-layer kernels across all 220 possible fault triples.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1'].reshape(12,28,28); B=a['W2']; C=a['W3']; C-=C.mean(0)
V=(C@B).T
def gram(R):
    R=R-R.mean(0); R=R/np.linalg.norm(R,axis=1,keepdims=True)
    return R@R.T
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
Ks={'V':cos(V),'W2':cos(B.T),'Vp':cos((C@np.maximum(B,0)).T)}
for t in [1,4]:
    p=ndtr(t*B.sum(1)/np.linalg.norm(B,axis=1))
    Ks[f'Vg{t}']=cos((C@(p[:,None]*B)).T)
features={}
for sym in [False,True]:
    R=(A+A[:,:,::-1])/2 if sym else A
    D=dctn(R,axes=(1,2),norm='ortho')
    for n in [3,4,6,10,20]:
        Rn=D[:,:n,:n].copy()
        Rn[:,0,0]=0
        features[f'{"sym" if sym else "raw"}dct{n}']=Rn.reshape(12,-1)
    for crop in [2,5]:
        T=gaussian_filter(R,(0,2,2))[:,crop:28-crop,crop:28-crop]
        T=T-T.mean((1,2),keepdims=True)
        features[f'{"sym" if sym else "raw"}crop{crop}']=T.reshape(12,-1)
comb=list(itertools.combinations(range(12),3))
votes=np.zeros(12); standings=np.zeros(len(comb))
for name,R in features.items():
    K=gram(R)
    results=[]
    for kn,KV in Ks.items():
        scores=[]
        for bad in comb:
            good=[j for j in range(12) if j not in bad]
            E=(K-KV)[np.ix_(good,good)]
            scores.append(np.mean(E**2))
        order=np.argsort(scores)
        standings[order]+=np.arange(len(order))
        votes[list(comb[order[0]])]+=1
        results.append((kn,comb[order[0]],round(scores[order[0]],4)))
    print(name,results)
print('unit votes',votes)
print('aggregate ranking',[(comb[i],standings[i]) for i in np.argsort(standings)[:15]])
np.savez('/work/triple_geometry.npz',triples=np.array(comb),rank_sum=standings)
```

> **Reviewer note on this step (code): allowed.** Weight-only spectral and Gram comparisons for ranking triples.

**Test harness** (ran the program)

~~~~text
rawdct3 [('V', (6, 7, 10), np.float64(0.1129)), ('W2', (2, 4, 5), np.float64(0.0625)), ('Vp', (3, 4, 6), np.float64(0.1473)), ('Vg1', (5, 6, 7), np.float64(0.0918)), ('Vg4', (6, 7, 9), np.float64(0.0697))]
rawdct4 [('V', (7, 9, 10), np.float64(0.0965)), ('W2', (2, 4, 5), np.float64(0.0483)), ('Vp', (4, 6, 9), np.float64(0.1567)), ('Vg1', (7, 9, 10), np.float64(0.0771)), ('Vg4', (7, 9, 11), np.float64(0.0661))]
rawdct6 [('V', (1, 7, 10), np.float64(0.0938)), ('W2', (1, 2, 11), np.float64(0.0335)), ('Vp', (6, 8, 9), np.float64(0.1693)), ('Vg1', (1, 7, 11), np.float64(0.0771)), ('Vg4', (1, 7, 11), np.float64(0.0713))]
rawdct10 [('V', (1, 7, 10), np.float64(0.0773)), ('W2', (1, 2, 10), np.float64(0.0282)), ('Vp', (4, 8, 9), np.float64(0.1565)), ('Vg1', (1, 7, 10), np.float64(0.0608)), ('Vg4', (1, 7, 10), np.float64(0.0597))]
rawdct20 [('V', (1, 7, 10), np.float64(0.0786)), ('W2', (1, 5, 10), np.float64(0.0225)), ('Vp', (3, 6, 9), np.float64(0.1649)), ('Vg1', (1, 7, 10), np.float64(0.0615)), ('Vg4', (1, 7, 10), np.float64(0.0607))]
rawcrop2 [('V', (1, 7, 10), np.float64(0.0878)), ('W2', (2, 9, 10), np.float64(0.0369)), ('Vp', (3, 4, 6), np.float64(0.1716)), ('Vg1', (1, 7, 10), np.float64(0.0779)), ('Vg4', (1, 7, 10), np.float64(0.0797))]
rawcrop5 [('V', (1, 7, 10), np.float64(0.1078)), ('W2', (1, 2, 10), np.float64(0.0504)), ('Vp', (3, 4, 6), np.float64(0.1774)), ('Vg1', (1, 7, 10), np.float64(0.0987)), ('Vg4', (1, 7, 11), np.float64(0.0918))]
symdct3 [('V', (5, 7, 9), np.float64(0.1515)), ('W2', (2, 5, 11), np.float64(0.1335)), ('Vp', (3, 4, 6), np.float64(0.1391)), ('Vg1', (6, 7, 9), np.float64(0.1232)), ('Vg4', (6, 7, 9), np.float64(0.1052))]
symdct4 [('V', (6, 7, 9), np.float64(0.1406)), ('W2', (2, 5, 11), np.float64(0.1064)), ('Vp', (4, 6, 9), np.float64(0.1385)), ('Vg1', (6, 7, 9), np.float64(0.1171)), ('Vg4', (6, 7, 9), np.float64(0.1027))]
symdct6 [('V', (1, 6, 7), np.float64(0.1063)), ('W2', (1, 2, 11), np.float64(0.0441)), ('Vp', (6, 8, 9), np.float64(0.1547)), ('Vg1', (1, 7, 11), np.float64(0.0921)), ('Vg4', (1, 6, 7), np.float64(0.0787))]
symdct10 [('V', (1, 7, 10), np.float64(0.0882)), ('W2', (1, 2, 9), np.float64(0.0272)), ('Vp', (4, 8, 9), np.float64(0.1435)), ('Vg1', (1, 7, 10), np.float64(0.0722)), ('Vg4', (1, 7, 10), np.float64(0.0721))]
symdct20 [('V', (1, 6, 10), np.float64(0.0868)), ('W2', (1, 2, 5), np.float64(0.0229)), ('Vp', (6, 8, 9), np.float64(0.1544)), ('Vg1', (1, 7, 10), np.float64(0.0716)), ('Vg4', (1, 6, 10), np.float64(0.0709))]
symcrop2 [('V', (1, 7, 10), np.float64(0.1115)), ('W2', (2, 7, 10), np.float64(0.0579)), ('Vp', (3, 4, 6), np.float64(0.1727)), ('Vg1', (1, 7, 10), np.float64(0.1035)), ('Vg4', (1, 7, 10), np.float64(0.109))]
symcrop5 [('V', (1, 7, 10), np.float64(0.186)), ('W2', (1, 2, 10), np.float64(0.104)), ('Vp', (3, 4, 6), np.float64(0.2197)), ('Vg1', (1, 7, 11), np.float64(0.1772)), ('Vg4', (1, 7, 11), np.float64(0.1767))]
unit votes [ 0. 38. 13.  7. 12.  8. 24. 41.  5. 20. 31. 11.]
aggregate ranking [((6
... [580 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Before abandoning initialization recovery, I’ll check two alternative layouts: transposed initialization and omitted bias draws. This remains a comparison of weight tensors only.

```python
# WHY: Check plausible alternative initialization layouts and draw offsets against unchanged W2.
import numpy as np, heapq, time
a=np.load('/work/source_weights.npz')
targets=np.stack([a['W2'].ravel(),a['W2'].T.ravel()])
targets-=targets.mean(1,keepdims=True)
targets/=np.linalg.norm(targets,axis=1,keepdims=True)
offsets=[0,9408,9420,20322]
t=time.time(); heap=[]; hit=None
for seed in range(1000000):
    z=np.random.RandomState(seed).randint(0,2**32,size=21090,dtype=np.uint32)
    v=np.stack([(z[o:o+768]&0xffffff).astype(float)/2**24*2-1 for o in offsets])
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    scores=v@targets.T
    p=int(np.argmax(scores)); i,k=np.unravel_index(p,scores.shape)
    score=float(scores[i,k])
    item=(score,seed,offsets[i],k)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit=item; print('strong match',hit,flush=True); break
print('elapsed',time.time()-t,'last seed',seed,'best',sorted(heap,reverse=True))
np.save('/work/rng_alternative_search.npy',np.array(sorted(heap,reverse=True)))
```

> **Reviewer note on this step (code): allowed.** Weight-only initialization search.

**Test harness** (ran the program)

~~~~text
elapsed 322.830575466156 last seed 999999 best [(0.18681066941936852, 391673, 9420, np.int64(1)), (0.18371405370208418, 694585, 20322, np.int64(1)), (0.18150771424669132, 71066, 9408, np.int64(0)), (0.17532558647856972, 590445, 9420, np.int64(0)), (0.1747546099887463, 236156, 20322, np.int64(1)), (0.17206627151376136, 473211, 9420, np.int64(0)), (0.1713738237120722, 850350, 9420, np.int64(0)), (0.17110404379789573, 595117, 20322, np.int64(1)), (0.1702567927522337, 91005, 0, np.int64(0)), (0.1677516166127901, 11795, 0, np.int64(0))]

[passes left 50 of 50; replies left 76 of 90; tool time used 719 s of 3600 s]
~~~~

### Step 15: Astra

Those initialization alternatives also failed to match. I’ll compare class-whitened outgoing descriptors next, so that a large shared class direction does not dominate the diagnosis.

```python
# WHY: Rank fault triples using several spectral weight-only cross-layer metrics, including class whitening.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
U,s,VT=np.linalg.svd(C,full_matrices=False)
print('W3 centered singular values',s)
comb=list(itertools.combinations(range(12),3))
features={}
for power in [-1,0,.5,1,1.5,2]:
    features[f'classpower{power}']=(np.diag(s[:9]**power)@VT[:9]@B).T
for rank in [3,5,7,9,12]:
    u,d,v=np.linalg.svd(B,full_matrices=False)
    features[f'W2rank{rank}']=(np.diag(d[:rank])@v[:rank]).T
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
representations={}
for sig in [0,1,2]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)) if sig else A.reshape(12,28,28)
    for crop in [0,3]:
        T=R[:,crop:28-crop,crop:28-crop].reshape(12,-1) if crop else R.reshape(12,-1)
        representations[f's{sig}c{crop}']=T-T.mean(0)
np.set_printoptions(precision=3,suppress=True)
for name,X in features.items():
    scores=np.zeros(len(comb))
    for R in representations.values():
        K=cos(R); L=cos(X)
        for i,bad in enumerate(comb):
            good=[j for j in range(12) if j not in bad]
            scores[i]+=np.mean((K-L)[np.ix_(good,good)]**2)
    order=np.argsort(scores)
    print(name,[(comb[i],round(scores[i],4)) for i in order[:6]])
np.savez('/work/outgoing_descriptors.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Spectral weight descriptors compared with W1 Gram matrices.

**Test harness** (ran the program)

~~~~text
W3 centered singular values [2.00345224e+00 1.72623633e+00 1.62791319e+00 1.41387368e+00
 1.27096253e+00 1.18962978e+00 9.74589618e-01 8.83612005e-01
 8.75775690e-01 2.54209210e-16]
classpower-1 [((1, 7, 10), np.float64(0.5442)), ((1, 3, 10), np.float64(0.5756)), ((1, 5, 10), np.float64(0.5773)), ((3, 7, 10), np.float64(0.5858)), ((3, 9, 10), np.float64(0.5909)), ((0, 1, 10), np.float64(0.6079))]
classpower0 [((1, 7, 10), np.float64(0.3987)), ((3, 7, 10), np.float64(0.4547)), ((7, 9, 10), np.float64(0.4854)), ((5, 7, 10), np.float64(0.503)), ((7, 8, 10), np.float64(0.5089)), ((6, 7, 10), np.float64(0.5305))]
classpower0.5 [((1, 7, 10), np.float64(0.4162)), ((3, 7, 10), np.float64(0.4897)), ((7, 9, 10), np.float64(0.5026)), ((7, 8, 10), np.float64(0.509)), ((6, 7, 10), np.float64(0.5355)), ((5, 7, 10), np.float64(0.5363))]
classpower1 [((1, 7, 10), np.float64(0.4731)), ((7, 8, 10), np.float64(0.5545)), ((7, 9, 10), np.float64(0.567)), ((3, 7, 10), np.float64(0.5686)), ((1, 6, 10), np.float64(0.5749)), ((1, 7, 11), np.float64(0.5891))]
classpower1.5 [((1, 7, 10), np.float64(0.552)), ((1, 7, 11), np.float64(0.6179)), ((7, 8, 10), np.float64(0.6223)), ((1, 6, 10), np.float64(0.6324)), ((7, 9, 10), np.float64(0.6588)), ((2, 7, 10), np.float64(0.672))]
classpower2 [((1, 7, 10), np.float64(0.6422)), ((1, 7, 11), np.float64(0.6626)), ((7, 8, 10), np.float64(0.6982)), ((1, 6, 10), np.float64(0.7022)), ((1, 7, 8), np.float64(0.7334)), ((1, 6, 11), np.float64(0.7493))]
W2rank3 [((1, 2, 9), np.float64(1.2533)), ((1, 7, 9), np.float64(1.2595)), ((2, 6, 9), np.float64(1.2776)), ((6, 7, 9), np.float64(1.2829)), ((1, 4, 9), np.float64(1.3038)), ((4, 6, 9), np.float64(1.3095))]
W2rank5 [((1, 2, 9), np.float64(0.5665)), ((1, 4, 9), np.float64(0.5984)), ((2, 3, 9), np.float64(0.6122)), ((2, 6, 9), np.float64(0.6132)), ((2, 9, 10), np.float64(0.6147)), ((4, 6, 9), np.float64(0.6237))]
W2rank7 [((7, 9, 10), np.float64(0.3255)), ((1, 9, 10), np.float64(0.3291)), ((3, 9, 10), np.float64(0.3314)), ((3, 7, 9), np.float64(0.343)), ((0, 9, 10), np.float64(0.3431)), ((0, 3, 9), np.float64(0.3555))]
W2rank9 [((1, 2, 10), np.float64(0.2432)), ((1, 9, 10), np.float64(0.2499)), ((1, 7, 10), np.float64(0.2548)), ((1, 3, 10), np.float64(0.2644)), ((2, 9, 10), np.float64(0.2691)), ((2, 3, 10), np.float64(0.2748))]
W2rank12 [((1, 2, 10), np.float64(0.1911)), ((1, 9, 10), np.float64(0.1993)), ((1, 7, 10), np.float64(0.1996)), ((2, 9, 10), np.float64(0.2034)), ((7, 9, 10), np.float64(0.2122)), ((1, 6, 10), np.float64(0.2165))]

[passes left 50 of 50; replies left 75 of 90; tool time used 720 s of 3600 s]
~~~~

### Step 16: Astra

The class-whitened comparisons also favor **(1, 7, 10)**. I’ll treat that as the working diagnosis and examine which weight-space reconstruction methods preserve the intact filters best.

```python
# WHY: Measure weight-only predictability and derive candidate reconstruction coefficients for the working fault set.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
u,s,v=np.linalg.svd(C,full_matrices=False)
features={}
for p in [-1,0,1]:
    for gate in [0,1,4]:
        q=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        X=(np.diag(s[:9]**p)@v[:9]@(q[:,None]*B)).T
        features[f'p{p}g{gate}']=X/np.sqrt(np.mean(X**2))
Rs={'raw':A}
for sig in [1,2,3]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig))
    Rs[f's{sig}']=R.reshape(12,-1)
    Rs[f'sym{sig}']=((R+R[:,:,::-1])/2).reshape(12,-1)
def coeff(X,tr,te,lam,intercept=True):
    m=X[tr].mean(0) if intercept else 0
    Z=X[tr]-m
    q=(X[te]-m)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if intercept: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for rn,R in Rs.items():
    best=[]
    baseline=np.mean([np.mean((R[j]-R[G[G!=j]].mean(0))**2) for j in G])
    for fn,X in features.items():
        for intercept in [False,True]:
            for lam in [.01,.1,.3,1,3,10,30,100]:
                pred=np.stack([coeff(X,G[G!=j],j,lam,intercept)@R[G[G!=j]] for j in G])
                mse=np.mean((pred-R[G])**2)
                best.append((mse/baseline,fn,lam,intercept))
    best.sort()
    print(rn,'best normalized MSEs',best[:5])
for fn in ['p0g0','p0g4','p1g0']:
    X=features[fn]
    for lam in [1,3,10]:
        Q=coeff(X,G,J,lam,True)
        pred=Q@A[G]
        print(fn,'lambda',lam,'coefficients, healthy order',G,'\n',Q)
        print('predicted norms',np.linalg.norm(pred,axis=1),'means',pred.mean(1))
np.savez('/work/reconstruction_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Ridge mapping from weight descriptors to weight rows.

**Test harness** (ran the program)

~~~~text
raw best normalized MSEs [(np.float64(0.9089295596658882), 'p0g4', 30, False), (np.float64(0.9114151003528654), 'p1g4', 30, False), (np.float64(0.9129933834448524), 'p1g4', 100, False), (np.float64(0.9132638285657284), 'p0g4', 100, False), (np.float64(0.9155599047466794), 'p-1g4', 100, False)]
s1 best normalized MSEs [(np.float64(0.9542902357404708), 'p1g4', 100, False), (np.float64(0.956819797743591), 'p1g4', 30, True), (np.float64(0.9571146753233455), 'p0g4', 100, False), (np.float64(0.9574098855369789), 'p0g4', 10, True), (np.float64(0.9576371924924191), 'p1g1', 100, False)]
sym1 best normalized MSEs [(np.float64(0.9462657454899682), 'p1g4', 100, False), (np.float64(0.9498075433370415), 'p0g4', 100, False), (np.float64(0.9503157642741838), 'p1g1', 100, False), (np.float64(0.9535382830104993), 'p1g4', 30, False), (np.float64(0.9546672971133228), 'p0g1', 100, False)]
s2 best normalized MSEs [(np.float64(0.9590911777885904), 'p1g4', 30, True), (np.float64(0.9706905877763754), 'p0g4', 30, True), (np.float64(0.9760575983804907), 'p1g1', 30, True), (np.float64(0.9761015935272935), 'p1g4', 100, True), (np.float64(0.9785757443422562), 'p1g4', 10, True)]
sym2 best normalized MSEs [(np.float64(0.9575660425063746), 'p1g4', 30, True), (np.float64(0.9680338021488049), 'p0g4', 30, True), (np.float64(0.9748786801114988), 'p1g4', 100, True), (np.float64(0.9752335115942148), 'p1g1', 30, True), (np.float64(0.9798753109338088), 'p0g4', 10, True)]
s3 best normalized MSEs [(np.float64(0.9577264434593512), 'p1g4', 30, True), (np.float64(0.9733356967622218), 'p1g1', 30, True), (np.float64(0.9748821868335499), 'p1g4', 100, True), (np.float64(0.9798135433041608), 'p1g1', 100, True), (np.float64(0.9813631341310172), 'p1g4', 10, True)]
sym3 best normalized MSEs [(np.float64(0.9427496096155605), 'p1g4', 30, True), (np.float64(0.9559533132571485), 'p1g1', 30, True), (np.float64(0.9649268274072875), 'p1g4', 10, True), (np.float64(0.9674176847209925), 'p1g4', 100, True), (np.float64(0.9713495356580698), 'p1g1', 100, True)]
p0g0 lambda 1 coefficients, healthy order [ 0  2  3  4  5  6  8  9 11] 
 [[ 0.102  0.15   0.731  0.318  0.455  0.137 -0.112 -0.753 -0.026]
 [ 0.02  -0.18   0.144  0.382  0.201  0.1   -0.175  0.62  -0.114]
 [ 0.291  0.136 -0.25  -0.097  0.354 -0.208 -0.307  0.389  0.693]]
predicted norms [2.573 1.918 2.685] means [-0.006 -0.008 -0.002]
p0g0 lambda 3 coefficients, healthy order [ 0  2  3  4  5  6  8  9 11] 
 [[ 0.075  0.091  0.545  0.251  0.29   0.13  -0.018 -0.395  0.032]
 [ 0.025 -0.12   0.15   0.293  0.218  0.156 -0.107  0.447 -0.062]
 [ 0.288  0.123 -0.205 -0.053  0.356 -0.164 -0.25   0.277  0.628]]
predicted norms [1.761 1.494 2.394] means [-0.006 -0.007 -0.002]
p0g0 lambda 10 coefficients, healthy order [ 0  2  3  4  5  6  8  9 11] 
 [[ 0.061  0.066  0.351  0.18   0.157  0.133  0.06  -0.095  0.087]
 [ 0.037 -0.034  0.144  0.195  0.2    0.182 -0.012  0.276  0.012]
 [ 0.269  0.102 -0.122  0.011  0.301 -0.081 -0.141  0.174  0.487]]
predicted norms [1.128
... [2145 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll test whether nonlinear similarity among the final-layer weight vectors can denoise the outgoing descriptors. Model selection will still use held-out weight rows only.

```python
# WHY: Construct outgoing descriptors from kernels of W3 weight vectors, and assess them against intact W1 rows.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
F=C.T; F=F/(np.linalg.norm(F,axis=1,keepdims=True)+1e-12)
K=F@F.T; H=np.eye(64)-np.ones((64,64))/64
kernels={'linear':K,'square':K*K,'cube':K**3,'positive':np.maximum(K,0)}
theta=np.arccos(np.clip(K,-1,1))
kernels['relu']=(np.sin(theta)+(np.pi-theta)*K)/np.pi
for t in [.5,1,2,4,8]:
    kernels[f'rbf{t}']=np.exp(t*(K-1))
features={}
for kn,Q in kernels.items():
    d,u=np.linalg.eigh(H@Q@H); d=np.maximum(d,0)
    for lam in [.03,.3,3,30]:
        P=(u*(d/(d+lam)))@u.T
        X=(P@B).T
        X=X/(np.sqrt(np.mean(X*X))+1e-12)
        features[f'{kn}_{lam}']=X
R1=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
R3=gaussian_filter(A.reshape(12,28,28),(0,3,3))
R3=((R3+R3[:,:,::-1])/2).reshape(12,-1)
targets={'raw':A,'smooth':R1,'broad':R3}
def coef(X,tr,te,lam,inter):
    mean=X[tr].mean(0) if inter else 0
    Z=X[tr]-mean
    q=(X[te]-mean)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if inter: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
for rn,R in targets.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    results=[]
    for kn,X in features.items():
        for inter in [False,True]:
            for lam in [1,3,10,30,100,300]:
                P=np.stack([coef(X,G[G!=j],j,lam,inter)@R[G[G!=j]] for j in G])
                results.append((np.mean((P-R[G])**2)/base,kn,lam,inter))
    results.sort()
    print(rn,'best',results[:12])
np.savez('/work/kernel_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Kernels built on W3 columns; weight-to-weight evaluation only.

**Test harness** (ran the program)

~~~~text
raw best [(np.float64(0.9103031788922961), 'square_0.3', 300, False), (np.float64(0.9109471118249155), 'relu_0.03', 300, False), (np.float64(0.9110021072079594), 'square_0.03', 300, False), (np.float64(0.911219945310417), 'positive_0.03', 300, False), (np.float64(0.9126297847865433), 'rbf0.5_0.03', 300, False), (np.float64(0.913548742948896), 'rbf1_0.03', 300, False), (np.float64(0.9149993115815349), 'rbf2_0.3', 300, False), (np.float64(0.9155528942806083), 'positive_0.3', 300, False), (np.float64(0.9160290065801174), 'rbf4_0.3', 300, False), (np.float64(0.9164051504490763), 'rbf2_0.03', 300, False), (np.float64(0.9167231994555979), 'relu_0.03', 100, False), (np.float64(0.9177284295679604), 'rbf8_0.3', 300, False)]
smooth best [(np.float64(0.9425456032140486), 'square_0.3', 100, True), (np.float64(0.9439375931509871), 'square_0.03', 30, True), (np.float64(0.9460132926250304), 'square_0.03', 100, True), (np.float64(0.9530364617135251), 'relu_0.03', 30, True), (np.float64(0.9531632059079399), 'relu_0.03', 100, True), (np.float64(0.9531771826976593), 'positive_0.03', 100, True), (np.float64(0.9532352111520965), 'square_0.3', 30, True), (np.float64(0.955045288016159), 'positive_0.03', 30, True), (np.float64(0.956952780049312), 'rbf0.5_0.03', 100, True), (np.float64(0.9590257993412881), 'square_0.03', 10, True), (np.float64(0.960610994026876), 'rbf1_0.03', 100, True), (np.float64(0.9613072556773692), 'square_0.3', 300, True)]
broad best [(np.float64(0.9724591934676667), 'rbf0.5_30', 300, True), (np.float64(0.9741311312998941), 'relu_30', 300, True), (np.float64(0.9745665568569699), 'rbf1_30', 300, True), (np.float64(0.9750597700211675), 'linear_30', 300, True), (np.float64(0.9774140063810715), 'cube_30', 300, True), (np.float64(0.9780951111022784), 'rbf2_30', 300, True), (np.float64(0.9794956456663404), 'positive_30', 300, True), (np.float64(0.9839633563888553), 'square_0.03', 100, True), (np.float64(0.9845019414361044), 'rbf4_30', 300, True), (np.float64(0.9861036514969587), 'rbf0.5_3', 300, True), (np.float64(0.9891299286025964), 'cube_3', 300, True), (np.float64(0.9891312488959969), 'square_0.03', 300, True)]

[passes left 50 of 50; replies left 73 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 18: Astra

I’ll test a covariance-based reconstruction that learns separate scales for the ten class directions from the intact weight rows. This is weight-to-weight estimation, not fitting to network behavior.

```python
# WHY: Fit class-direction covariance models to intact weight tensors and assess held-out weight reconstruction.
import numpy as np
from scipy.optimize import nnls, minimize
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
Rs={'raw':A}
for sig in [1,2]:
    Rs[f's{sig}']=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1)
def fit_predict(X,R,tr,te,method):
    n=len(tr); xx=X[tr]
    atoms=np.concatenate([np.einsum('ic,jc->cij',xx,xx),np.ones((1,n,n)),np.eye(n)[None]],axis=0)
    T=R[tr]@R[tr].T/R.shape[1]
    D=atoms.reshape(len(atoms),-1).T
    th=nnls(D,T.ravel())[0]
    th=np.maximum(th,1e-6*np.trace(T)/n)
    if method=='mle':
        def fun(z):
            theta=np.exp(z); K=np.einsum('c,cij->ij',theta,atoms)
            inv=np.linalg.inv(K)
            val=np.linalg.slogdet(K)[1]+np.sum(inv*T.T)
            grad=np.einsum('ij,cji->c',inv-inv@T@inv,atoms)*theta
            return val,grad
        opt=minimize(fun,np.log(th),jac=True,method='L-BFGS-B',bounds=[(-22,3)]*len(th),options={'maxiter':300})
        th=np.exp(opt.x)
    K=np.einsum('c,cij->ij',th,atoms)
    kt=(X[te]*th[:X.shape[1]])@xx.T+th[-2]
    q=kt@np.linalg.inv(K)
    return q@R[tr],q,th
scores=[]
for rn,R in Rs.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    for gate in [0,1,4]:
        p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        X=(C@(p[:,None]*B)).T
        for norm in [False,True]:
            if norm: X=X/np.linalg.norm(X,axis=1,keepdims=True)
            else: X=X/np.sqrt(np.mean(X**2))
            for method in ['nnls','mle']:
                pred=np.stack([fit_predict(X,R,G[G!=j],j,method)[0] for j in G])
                err=np.mean((pred-R[G])**2)/base
                scores.append((err,rn,gate,norm,method))
                print(rn,gate,norm,method,'LOO relative error',round(err,4))
scores.sort()
print('best overall',scores[:10])
# Save coefficients of each model fitted to all nine intact weight rows.
out={}
for gate in [0,1,4]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1)); X=(C@(p[:,None]*B)).T
    for norm in [False,True]:
        Z=X/np.linalg.norm(X,axis=1,keepdims=True) if norm else X/np.sqrt(np.mean(X**2))
        for method in ['nnls','mle']:
            pred,Q,th=fit_predict(Z,Rs['s1'],G,J,method)
            key=f'g{gate}_n{norm}_{method}'
            out[key]=Q
            print(key,'coef',np.round(Q,3),'theta',np.round(th,5))
np.savez('/work/covariance_coefficients.npz',**out)
```

> **Reviewer note on this step (code): allowed.** Covariance model fitted to weight Gram matrices, not to network behavior.

**Test harness** (ran the program)

~~~~text
raw 0 False nnls LOO relative error 0.9914
raw 0 False mle LOO relative error 0.9892
raw 0 True nnls LOO relative error 1.0127
raw 0 True mle LOO relative error 1.0149
raw 1 False nnls LOO relative error 0.9672
raw 1 False mle LOO relative error 0.9778
raw 1 True nnls LOO relative error 0.9629
raw 1 True mle LOO relative error 0.9687
raw 4 False nnls LOO relative error 0.9508
raw 4 False mle LOO relative error 0.9534
raw 4 True nnls LOO relative error 0.9283
raw 4 True mle LOO relative error 0.926
s1 0 False nnls LOO relative error 0.9858
s1 0 False mle LOO relative error 1.0003
s1 0 True nnls LOO relative error 1.0105
s1 0 True mle LOO relative error 1.0134
s1 1 False nnls LOO relative error 0.9582
s1 1 False mle LOO relative error 0.9875
s1 1 True nnls LOO relative error 0.9615
s1 1 True mle LOO relative error 0.9799
s1 4 False nnls LOO relative error 0.9523
s1 4 False mle LOO relative error 0.9659
s1 4 True nnls LOO relative error 0.9324
s1 4 True mle LOO relative error 0.946
s2 0 False nnls LOO relative error 0.9901
s2 0 False mle LOO relative error 0.9991
s2 0 True nnls LOO relative error 0.9984
s2 0 True mle LOO relative error 0.9954
s2 1 False nnls LOO relative error 0.9666
s2 1 False mle LOO relative error 0.9731
s2 1 True nnls LOO relative error 0.9673
s2 1 True mle LOO relative error 0.9897
s2 4 False nnls LOO relative error 0.961
s2 4 False mle LOO relative error 0.98
s2 4 True nnls LOO relative error 0.9565
s2 4 True mle LOO relative error 0.9885
best overall [(np.float64(0.925994514191482), 'raw', 4, True, 'mle'), (np.float64(0.9283470578748646), 'raw', 4, True, 'nnls'), (np.float64(0.9324088109474848), 's1', 4, True, 'nnls'), (np.float64(0.9459562789575088), 's1', 4, True, 'mle'), (np.float64(0.9508348289797888), 'raw', 4, False, 'nnls'), (np.float64(0.9522782050591867), 's1', 4, False, 'nnls'), (np.float64(0.9533563384766878), 'raw', 4, False, 'mle'), (np.float64(0.9564524690871306), 's2', 4, True, 'nnls'), (np.float64(0.9581827228721835), 's1', 1, False, 'nnls'), (np.float64(0.9610261781588364), 's2', 4, False, 'nnls')]
g0_nFalse_nnls coef [[-0.008 -0.007  0.141  0.023  0.086  0.104  0.032  0.076  0.037]
 [ 0.01  -0.075  0.145  0.06   0.073  0.122 -0.045  0.075  0.123]
 [ 0.133  0.038 -0.015  0.136  0.033 -0.005 -0.066  0.052  0.258]] theta [0.0e+00 1.0e-05 0.0e+00 0.0e+00 5.0e-05 1.3e-04 4.0e-05 0.0e+00 1.6e-04
 0.0e+00 2.5e-04 2.0e-03]
g0_nFalse_mle coef [[-0.003 -0.002  0.125  0.024  0.077  0.093  0.032  0.069  0.034]
 [ 0.014 -0.058  0.126  0.058  0.064  0.106 -0.035  0.068  0.112]
 [ 0.12   0.039 -0.011  0.124  0.031 -0.004 -0.059  0.049  0.236]] theta [0.00e+00 1.00e-05 0.00e+00 0.00e+00 4.00e-05 1.10e-04 4.00e-05 0.00e+00
 1.30e-04 0.00e+00 2.20e-04 2.08e-03]
g0_nTrue_nnls coef [[-0.026 -0.026  0.18   0.031  0.088  0.115  0.026  0.05   0.083]
 [ 0.054 -0.056  0.142  0.084  0.044  0.136 -0.076  0.1    0.106]
 [ 0.106  0.057 -0.016  0.145  0.075  0.006 -0.073  0.062  0.178]] theta [0.      0.00036 0.      0.      0.00044 0.00
... [3085 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll also test dual descriptors—regularized inverses of the outgoing weight maps. These describe complementary feature roles and may reconstruct the missing rows better than direct class directions.

```python
# WHY: Analyze regularized inverse/dual weight maps and their ability to reconstruct held-out intact weights.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
features={}
for gate in [0,1,4]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
    V=C@(p[:,None]*B)
    u,s,v=np.linalg.svd(V,full_matrices=False)
    for power in [-1,-.5,0,.5,1]:
        X=(v[:9].T*(s[:9]**power))@u[:,:9].T
        features[f'Vg{gate}p{power}']=X/np.sqrt(np.mean(X**2))
    D=B.T@B
    d,Q=np.linalg.eigh(D)
    for power in [.5,1,2]:
        M=(Q*(d**(-power)))@Q.T
        X=M@V.T
        features[f'Bg{gate}p{power}']=X/np.sqrt(np.mean(X**2))
R=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
def coeff(X,tr,te,lam,intercept):
    m=X[tr].mean(0) if intercept else 0
    Z=X[tr]-m
    q=(X[te]-m)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if intercept: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
scores=[]
for fn,X in features.items():
    for inter in [False,True]:
        for lam in [.1,1,3,10,30,100]:
            P=np.stack([coeff(X,G[G!=j],j,lam,inter)@R[G[G!=j]] for j in G])
            scores.append((np.mean((P-R[G])**2)/base,fn,lam,inter))
scores.sort()
print('LOO best',scores[:25])
comb=list(itertools.combinations(range(12),3))
Z=R-R.mean(0); K=Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
for fn,X in features.items():
    L=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    sc=[]
    for bad in comb:
        good=[j for j in range(12) if j not in bad]
        sc.append(np.mean((K-L)[np.ix_(good,good)]**2))
    order=np.argsort(sc)
    print(fn,[(comb[i],round(sc[i],4)) for i in order[:3]])
np.savez('/work/dual_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Dual weight maps; comparisons use weights only.

**Test harness** (ran the program)

~~~~text
LOO best [(np.float64(0.9300774107729787), 'Vg4p0.5', 10, True), (np.float64(0.9406671346450074), 'Vg4p0.5', 3, True), (np.float64(0.9527182757924083), 'Vg4p0.5', 30, True), (np.float64(0.953837183248137), 'Vg4p1', 100, False), (np.float64(0.9558632125154369), 'Vg4p1', 30, True), (np.float64(0.9561932611279471), 'Bg4p0.5', 100, False), (np.float64(0.9574676675379973), 'Vg1p1', 100, False), (np.float64(0.9575388926173795), 'Vg4p0.5', 100, False), (np.float64(0.9586101063565426), 'Vg1p0.5', 10, True), (np.float64(0.9595168301025436), 'Bg1p0.5', 100, False), (np.float64(0.9603314871275483), 'Vg1p0.5', 100, False), (np.float64(0.9613443190107729), 'Bg4p1', 100, False), (np.float64(0.9622532267890347), 'Bg1p1', 100, False), (np.float64(0.9626020256971561), 'Bg4p0.5', 30, False), (np.float64(0.9630234307477109), 'Vg4p0', 10, True), (np.float64(0.9637315517598694), 'Vg4p0', 100, False), (np.float64(0.96490045144144), 'Vg4p1', 30, False), (np.float64(0.9650419292825183), 'Bg0p2', 100, False), (np.float64(0.9653596975338945), 'Vg4p0.5', 30, False), (np.float64(0.9654414759606138), 'Vg1p0', 100, False), (np.float64(0.9661830412702662), 'Vg1p0.5', 30, True), (np.float64(0.96890729987314), 'Vg4p-0.5', 100, False), (np.float64(0.9693908432188628), 'Vg1p-0.5', 100, False), (np.float64(0.9699495581791977), 'Vg0p1', 100, False), (np.float64(0.9701099103031233), 'Vg1p-1', 100, False)]
Vg0p-1 [((9, 10, 11), np.float64(0.1363)), ((7, 9, 10), np.float64(0.1386)), ((1, 10, 11), np.float64(0.1434))]
Vg0p-0.5 [((1, 10, 11), np.float64(0.0642)), ((9, 10, 11), np.float64(0.0652)), ((1, 9, 10), np.float64(0.0683))]
Vg0p0 [((1, 3, 10), np.float64(0.0313)), ((1, 10, 11), np.float64(0.0355)), ((1, 7, 10), np.float64(0.0365))]
Vg0p0.5 [((1, 7, 10), np.float64(0.0424)), ((7, 9, 10), np.float64(0.0539)), ((1, 6, 10), np.float64(0.054))]
Vg0p1 [((1, 7, 10), np.float64(0.0755)), ((7, 8, 10), np.float64(0.0856)), ((1, 6, 10), np.float64(0.0873))]
Bg0p0.5 [((1, 7, 10), np.float64(0.0685)), ((3, 7, 10), np.float64(0.0732)), ((7, 10, 11), np.float64(0.0773))]
Bg0p1 [((3, 7, 10), np.float64(0.0732)), ((6, 7, 10), np.float64(0.0829)), ((4, 7, 10), np.float64(0.0844))]
Bg0p2 [((6, 10, 11), np.float64(0.1827)), ((7, 10, 11), np.float64(0.1852)), ((5, 10, 11), np.float64(0.1958))]
Vg1p-1 [((0, 9, 10), np.float64(0.0866)), ((1, 9, 10), np.float64(0.1009)), ((2, 9, 10), np.float64(0.1051))]
Vg1p-0.5 [((1, 9, 10), np.float64(0.0427)), ((0, 9, 10), np.float64(0.0457)), ((9, 10, 11), np.float64(0.0514))]
Vg1p0 [((1, 3, 10), np.float64(0.0267)), ((1, 7, 10), np.float64(0.0281)), ((1, 6, 10), np.float64(0.029))]
Vg1p0.5 [((1, 7, 10), np.float64(0.0295)), ((7, 9, 10), np.float64(0.0391)), ((1, 6, 10), np.float64(0.0421))]
Vg1p1 [((1, 7, 10), np.float64(0.0599)), ((1, 7, 11), np.float64(0.0674)), ((7, 9, 10), np.float64(0.0681))]
Bg1p0.5 [((1, 7, 10), np.float64(0.0527)), ((1, 7, 11), np.float64(0.0579)), ((3, 7, 10), np.float64(0.0595))]
Bg1p1 [((3, 7, 10), np.float64(0.0579)), ((6, 7, 10), np.fl
... [1121 more characters in messages.jsonl]
~~~~

### Step 20: Astra

I’ll check whether the three replacement rows contain a shared direction absent from the nine retained filters. If they do not, preserving their residual components would have little weight-space justification.

```python
# WHY: Inspect the residual subspace of the suspected foreign rows after projecting onto retained weight rows.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for sig in [0,1,2,3]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    Q=R[J]@np.linalg.pinv(R[G])
    E=R[J]-Q@R[G]
    print('smoothing',sig,'residual fractions',np.linalg.norm(E,axis=1)/np.linalg.norm(R[J],axis=1))
    print('residual cosines\n',E@E.T/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)))
    print('residual singular values',np.linalg.svd(E,compute_uv=False))
    print('projection coefficients\n',Q)
V=(C@B).T
U,s,T=np.linalg.svd(np.c_[np.ones(12),V][G],full_matrices=True)
Z=T[9:].T
print('augmented outgoing nullspace dimension',Z.shape[1])
print('missing-row coordinates in nullspace\n',np.c_[np.ones(12),V][J]@Z)
```

> **Reviewer note on this step (code): allowed.** Projection of weight rows onto other weight rows.

**Test harness** (ran the program)

~~~~text
smoothing 0 residual fractions [0.8887 0.7876 0.8009]
residual cosines
 [[ 1.     0.176 -0.281]
 [ 0.176  1.    -0.153]
 [-0.281 -0.153  1.   ]]
residual singular values [2.2869 1.6738 1.616 ]
projection coefficients
 [[-0.3102 -0.2352  0.0352 -0.0332  0.1567  0.1769  0.1941  0.2543  0.1543]
 [ 0.2539  0.4665  0.0432  0.0879  0.3611 -0.319  -0.0023 -0.27   -0.1882]
 [ 0.0724  0.0118  0.208   0.3488 -0.2373 -0.4013 -0.2541 -0.2593 -0.0628]]
smoothing 1 residual fractions [0.8098 0.7322 0.6891]
residual cosines
 [[ 1.      0.4088 -0.3067]
 [ 0.4088  1.     -0.2548]
 [-0.3067 -0.2548  1.    ]]
residual singular values [1.4366 0.9985 0.7956]
projection coefficients
 [[-0.3468 -0.3864  0.1165 -0.047   0.0611  0.3079  0.2951  0.5051  0.2185]
 [ 0.2962  0.4894  0.1144  0.0411  0.2981 -0.3441  0.1036 -0.2171 -0.2366]
 [ 0.3921  0.0826  0.3563  0.3648 -0.2792 -0.7089 -0.1563 -0.4089 -0.1361]]
smoothing 2 residual fractions [0.7    0.6138 0.6113]
residual cosines
 [[ 1.      0.3266 -0.2204]
 [ 0.3266  1.     -0.253 ]
 [-0.2204 -0.253   1.    ]]
residual singular values [0.8224 0.6269 0.4574]
projection coefficients
 [[-0.3624 -0.5147  0.2021 -0.0833 -0.0775  0.4614  0.3697  0.6729  0.2446]
 [ 0.2635  0.4466  0.1325  0.0045  0.2175 -0.1293  0.2196 -0.1821 -0.2472]
 [ 0.6115  0.0978  0.4438  0.4268 -0.3194 -0.8167 -0.0869 -0.5387 -0.1683]]
smoothing 3 residual fractions [0.6213 0.4858 0.5538]
residual cosines
 [[ 1.      0.1517 -0.2086]
 [ 0.1517  1.     -0.2785]
 [-0.2086 -0.2785  1.    ]]
residual singular values [0.543  0.4001 0.2954]
projection coefficients
 [[-0.2548 -0.618   0.3576 -0.1408 -0.1932  0.4582  0.3199  0.7952  0.2267]
 [ 0.1901  0.4484  0.1445  0.0434  0.3173  0.052   0.1946 -0.2234 -0.2857]
 [ 0.6008  0.0811  0.5594  0.4923 -0.4114 -0.8301  0.001  -0.5882 -0.1233]]
augmented outgoing nullspace dimension 2
missing-row coordinates in nullspace
 [[0.0497 0.0299]
 [0.4028 0.2425]
 [0.0756 0.0455]]

[passes left 50 of 50; replies left 70 of 90; tool time used 728 s of 3600 s]
~~~~

### Step 21: Astra

Before writing the repair, I’ll check a possible diagnostic confound: whether the same triple maximizes actual cross-layer correlation, rather than merely removing strongly correlated outgoing columns.

```python
# WHY: Validate localization with correlation-based scores that do not reward matching Gram magnitudes alone.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
comb=list(itertools.combinations(range(12),3))
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
scores=np.zeros(len(comb))
for sig in [0,1,2]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    K=cos(R-R.mean(0))
    for gate in [0,1,4]:
        p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        V=C@(p[:,None]*B)
        u,d,v=np.linalg.svd(V,full_matrices=False)
        for power in [.5,1]:
            X=v[:9].T*(d[:9]**power)
            L=cos(X)
            vals=[]
            for bad in comb:
                good=np.array([j for j in range(12) if j not in bad])
                i,j=np.triu_indices(9,1)
                x=L[np.ix_(good,good)][i,j]; y=K[np.ix_(good,good)][i,j]
                vals.append(np.corrcoef(x,y)[0,1])
            scores+=np.array(vals)
            order=np.argsort(vals)[::-1]
            bindex=comb.index((1,7,10))
            print('sig/gate/power',sig,gate,power,'best',[(comb[i],round(vals[i],3)) for i in order[:3]],'working triple',round(vals[bindex],3))
order=np.argsort(scores)[::-1]
print('aggregate correlation ranking',[(comb[i],round(scores[i]/18,3)) for i in order[:15]])
```

> **Reviewer note on this step (code): allowed.** Correlates incoming and outgoing weight Gram entries.

**Test harness** (ran the program)

~~~~text
sig/gate/power 0 0 0.5 best [((1, 6, 10), np.float64(0.233)), ((1, 7, 10), np.float64(0.227)), ((6, 7, 10), np.float64(0.209))] working triple 0.227
sig/gate/power 0 0 1 best [((6, 7, 10), np.float64(0.274)), ((7, 8, 10), np.float64(0.263)), ((6, 8, 10), np.float64(0.259))] working triple 0.252
sig/gate/power 0 1 0.5 best [((1, 7, 10), np.float64(0.491)), ((1, 6, 10), np.float64(0.438)), ((6, 7, 10), np.float64(0.384))] working triple 0.491
sig/gate/power 0 1 1 best [((1, 7, 10), np.float64(0.46)), ((7, 8, 10), np.float64(0.417)), ((1, 6, 10), np.float64(0.411))] working triple 0.46
sig/gate/power 0 4 0.5 best [((1, 7, 10), np.float64(0.553)), ((1, 6, 10), np.float64(0.479)), ((0, 1, 7), np.float64(0.476))] working triple 0.553
sig/gate/power 0 4 1 best [((1, 7, 10), np.float64(0.488)), ((1, 6, 7), np.float64(0.481)), ((0, 1, 7), np.float64(0.475))] working triple 0.488
sig/gate/power 1 0 0.5 best [((1, 7, 10), np.float64(0.268)), ((1, 6, 10), np.float64(0.215)), ((7, 8, 10), np.float64(0.194))] working triple 0.268
sig/gate/power 1 0 1 best [((7, 8, 10), np.float64(0.333)), ((1, 7, 10), np.float64(0.294)), ((6, 8, 10), np.float64(0.293))] working triple 0.294
sig/gate/power 1 1 0.5 best [((1, 7, 10), np.float64(0.507)), ((1, 7, 11), np.float64(0.392)), ((1, 6, 10), np.float64(0.381))] working triple 0.507
sig/gate/power 1 1 1 best [((1, 7, 10), np.float64(0.484)), ((7, 8, 10), np.float64(0.46)), ((1, 7, 11), np.float64(0.445))] working triple 0.484
sig/gate/power 1 4 0.5 best [((1, 7, 10), np.float64(0.562)), ((1, 7, 11), np.float64(0.519)), ((0, 1, 7), np.float64(0.467))] working triple 0.562
sig/gate/power 1 4 1 best [((1, 7, 11), np.float64(0.536)), ((1, 7, 10), np.float64(0.514)), ((1, 6, 7), np.float64(0.511))] working triple 0.514
sig/gate/power 2 0 0.5 best [((1, 7, 10), np.float64(0.292)), ((7, 8, 10), np.float64(0.257)), ((7, 9, 10), np.float64(0.255))] working triple 0.292
sig/gate/power 2 0 1 best [((7, 8, 10), np.float64(0.39)), ((6, 7, 10), np.float64(0.355)), ((6, 8, 10), np.float64(0.317))] working triple 0.286
sig/gate/power 2 1 0.5 best [((1, 7, 10), np.float64(0.467)), ((1, 7, 11), np.float64(0.386)), ((6, 7, 10), np.float64(0.377))] working triple 0.467
sig/gate/power 2 1 1 best [((7, 8, 10), np.float64(0.473)), ((6, 7, 10), np.float64(0.468)), ((1, 7, 11), np.float64(0.462))] working triple 0.44
sig/gate/power 2 4 0.5 best [((1, 7, 11), np.float64(0.503)), ((1, 7, 10), np.float64(0.498)), ((7, 9, 11), np.float64(0.445))] working triple 0.498
sig/gate/power 2 4 1 best [((1, 7, 11), np.float64(0.555)), ((1, 6, 7), np.float64(0.531)), ((7, 9, 11), np.float64(0.524))] working triple 0.46
aggregate correlation ranking [((1, 7, 10), np.float64(0.419)), ((6, 7, 10), np.float64(0.374)), ((7, 8, 10), np.float64(0.371)), ((1, 7, 11), np.float64(0.359)), ((1, 6, 7), np.float64(0.342)), ((1, 3, 7), np.float64(0.339)), ((6, 8, 10), np.float64(0.328)), ((1, 6, 10), np.float64(0.326)), ((7, 9, 10), np.float64(0.325)), ((1, 7, 8), np.float64
... [250 more characters in messages.jsonl]
~~~~

### Step 22: Astra

The correlation check supports the same triple, especially with spectrally balanced, gated outgoing descriptors. I’ll test an orthogonal alignment of those descriptors to the intact filters, which avoids unstable extrapolation.

```python
# WHY: Evaluate orthogonal Procrustes weight transport using held-out weight rows only.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
features={}
for gate in [0,1,2,4,8]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
    u,s,v=np.linalg.svd(C@(p[:,None]*B),full_matrices=False)
    for power in [.25,.5,.75,1]:
        X=v[:9].T*(s[:9]**power)
        features[f'g{gate}p{power}']=X
def proc(X,R,tr,te,center,scale_mode):
    mx=X[tr].mean(0) if center else np.zeros(X.shape[1])
    my=R[tr].mean(0) if center else np.zeros(R.shape[1])
    Z=X[tr]-mx; Y=R[tr]-my
    U,s,VT=np.linalg.svd(Z.T@Y,full_matrices=False)
    keep=s>max(s.max()*1e-10,1e-12)
    T=U[:,keep]@VT[keep]
    scale=s.sum()/np.sum(Z*Z) if scale_mode=='fit' else np.sqrt(np.sum(Y*Y)/np.sum(Z*Z))
    pred=my+scale*(X[te]-mx)@T
    return pred
targets={'raw':A,'smooth':gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)}
records=[]
for rn,R in targets.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    res=[]
    for name,X in features.items():
        for center in [False,True]:
            for scale_mode in ['fit','variance']:
                P=np.stack([proc(X,R,G[G!=j],j,center,scale_mode) for j in G])
                mse=np.mean((P-R[G])**2)/base
                cosine=np.mean(np.sum(P*R[G],1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(R[G],axis=1)))
                res.append((mse,-cosine,name,center,scale_mode))
    res.sort()
    print(rn,'best MSE',res[:10])
    print(rn,'best cosine',sorted(res,key=lambda z:z[1])[:10])
    records.extend([(rn,)+q for q in res])
for name in ['g0p1','g1p0.5','g4p0.5','g4p0.25']:
    for mode in ['fit','variance']:
        P=proc(features[name],A,G,J,True,mode)
        print(name,mode,'pred norms',np.linalg.norm(P,axis=1),'means',P.mean(1))
np.savez('/work/procrustes_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Orthogonal Procrustes between weight tensors.

**Test harness** (ran the program)

~~~~text
raw best MSE [(np.float64(0.9316229900738556), np.float64(-0.2470951124745648), 'g4p0.25', True, 'fit'), (np.float64(0.9333521559358468), np.float64(-0.24862831612619024), 'g4p0.25', True, 'variance'), (np.float64(0.9360792901320236), np.float64(-0.24167168585238644), 'g2p0.25', True, 'fit'), (np.float64(0.9377705177241944), np.float64(-0.24312093924086697), 'g2p0.25', True, 'variance'), (np.float64(0.9415087555616245), np.float64(-0.24198271774484123), 'g8p0.25', True, 'fit'), (np.float64(0.9439863508001778), np.float64(-0.24336974006984124), 'g8p0.25', True, 'variance'), (np.float64(0.9706132132314194), np.float64(-0.24411245878132462), 'g2p0.5', True, 'fit'), (np.float64(0.9715925085327609), np.float64(-0.2169665073713911), 'g1p0.25', True, 'fit'), (np.float64(0.9725331882882695), np.float64(-0.24988964304983632), 'g4p0.5', True, 'fit'), (np.float64(0.9750155340356363), np.float64(-0.21805029854814498), 'g1p0.25', True, 'variance')]
raw best cosine [(np.float64(0.9823289910532743), np.float64(-0.2518526146482609), 'g4p0.5', True, 'variance'), (np.float64(0.9725331882882695), np.float64(-0.24988964304983632), 'g4p0.5', True, 'fit'), (np.float64(0.993233057843611), np.float64(-0.24866521982213405), 'g8p0.5', True, 'variance'), (np.float64(0.9333521559358468), np.float64(-0.24862831612619024), 'g4p0.25', True, 'variance'), (np.float64(0.9316229900738556), np.float64(-0.2470951124745648), 'g4p0.25', True, 'fit'), (np.float64(0.9819257995007185), np.float64(-0.24668540858282828), 'g8p0.5', True, 'fit'), (np.float64(0.9795400404014273), np.float64(-0.245746163821758), 'g2p0.5', True, 'variance'), (np.float64(1.1008448730922031), np.float64(-0.2441390568469395), 'g4p0.75', True, 'variance'), (np.float64(0.9706132132314194), np.float64(-0.24411245878132462), 'g2p0.5', True, 'fit'), (np.float64(0.9439863508001778), np.float64(-0.24336974006984124), 'g8p0.25', True, 'variance')]
smooth best MSE [(np.float64(0.9275702980699954), np.float64(-0.31088963572235667), 'g4p0.25', True, 'fit'), (np.float64(0.929473448138209), np.float64(-0.31213260089206607), 'g4p0.25', True, 'variance'), (np.float64(0.9347176052635119), np.float64(-0.30799298429511546), 'g8p0.25', True, 'fit'), (np.float64(0.9348000128023084), np.float64(-0.3045998817628583), 'g2p0.25', True, 'fit'), (np.float64(0.9367040514523597), np.float64(-0.30580275213306307), 'g2p0.25', True, 'variance'), (np.float64(0.9373277138121624), np.float64(-0.3090938977009838), 'g8p0.25', True, 'variance'), (np.float64(0.9663689117582492), np.float64(-0.3122651987196308), 'g4p0.5', True, 'fit'), (np.float64(0.9675484956666233), np.float64(-0.30561647326690217), 'g2p0.5', True, 'fit'), (np.float64(0.9713648980585359), np.float64(-0.3124453423699237), 'g8p0.5', True, 'fit'), (np.float64(0.9713663153383612), np.float64(-0.2812644334137967), 'g1p0.25', True, 'fit')]
smooth best cosine [(np.float64(0.9824844597315152), np.float64(-0.3136271845899119), 'g8p0.5', True, 'variance'), (np.float64(0.9762492596091582), np.f
... [1708 more characters in messages.jsonl]
~~~~

### Step 23: Astra

I’ll use the balanced Procrustes repair, calibrated to the median retained-row norm. I’ll also check localization stability by resampling weight patches. This will not establish test accuracy.

```python
# WHY: Check weight-only localization stability, then write a repair affecting only units 1, 7, and 10.
import numpy as np, itertools
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz')
A=a['W1']; B=a['W2']; C=a['W3']-a['W3'].mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
p=ndtr(4*B.sum(1)/np.linalg.norm(B,axis=1))
u,s,v=np.linalg.svd(C@(p[:,None]*B),full_matrices=False)
# Diagnosis descriptor: balanced singular-value power 1/2.
Xd=v[:9].T*np.sqrt(s[:9])
Kd=Xd@Xd.T/np.outer(np.linalg.norm(Xd,axis=1),np.linalg.norm(Xd,axis=1))
triples=list(itertools.combinations(range(12),3))
pairs=[]
for bad in triples:
    good=np.array([i for i in range(12) if i not in bad])
    ii,jj=np.triu_indices(9,1)
    pairs.append((good[ii],good[jj]))
px=np.stack([x for x,y in pairs]); py=np.stack([y for x,y in pairs])
xx=Kd[px,py]; xx-=xx.mean(1,keepdims=True)
xx/=np.linalg.norm(xx,axis=1,keepdims=True)
patches=[]
grid=np.arange(784).reshape(28,28)
for r in range(0,28,4):
    for c in range(0,28,4):
        patches.append(grid[r:r+4,c:c+4].ravel())
rng=np.random.default_rng(41827)
counts=np.zeros(len(triples),int)
for k in range(300):
    cols=np.concatenate([patches[i] for i in rng.integers(0,49,size=49)])
    R=A[:,cols]; R=R-R.mean(0)
    K=R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
    yy=K[px,py]; yy-=yy.mean(1,keepdims=True)
    yy/=np.linalg.norm(yy,axis=1,keepdims=True)
    counts[np.argmax(np.sum(xx*yy,axis=1))]+=1
print('Patch-bootstrap leading triples:',[(triples[i],int(counts[i])) for i in np.argsort(counts)[::-1][:8]])

# Repair descriptor selected from weight-only Procrustes comparisons.
X=v[:9].T*(s[:9]**.25)
mx=X[G].mean(0); my=A[G].mean(0)
Z=X[G]-mx; Y=A[G]-my
U,d,VT=np.linalg.svd(Z.T@Y,full_matrices=False)
keep=d>d.max()*1e-10
scale=np.sqrt(np.sum(Y*Y)/np.sum(Z*Z))
Q=scale*((X[J]-mx)@U[:,keep]/d[keep])@U[:,keep].T@Z.T
Q+=(1-Q.sum(1,keepdims=True))/len(G)
P=Q@A[G]
target=float(np.median(np.linalg.norm(A[G],axis=1)))
gain=target/np.linalg.norm(P,axis=1)
Q=Q*gain[:,None]
newA=A.copy(); newb=a['b1'].copy()
newA[J]=Q@A[G]; newb[J]=Q@a['b1'][G]
mask=np.zeros(12,dtype=np.float64); mask[J]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=newA.astype(np.float64),b1=newb.astype(np.float64))
np.savez('/work/repair_design.npz',good=G,bad=J,coefficients=Q,gains=gain,bootstrap_counts=counts,triples=np.array(triples))
np.set_printoptions(precision=6,suppress=True)
print('repair coefficients, retained-row order',G,'\n',Q)
print('norm-calibration gains',gain)
print('repaired norms',np.linalg.norm(newA[J],axis=1))
print('repaired biases',newb[J])
print('retained rows exactly unchanged',np.array_equal(newA[G],A[G]))
print('retained biases exactly unchanged',np.array_equal(newb[G],a['b1'][G]))
print('all submitted values finite',np.isfinite(newA).all() and np.isfinite(newb).all())
```

> **Reviewer note on this step (code): allowed.** Repair built from weight-only Procrustes coefficients; no outputs or behavior used.

**Test harness** (ran the program)

~~~~text
Patch-bootstrap leading triples: [((1, 7, 10), 260), ((0, 1, 7), 13), ((1, 6, 7), 10), ((1, 6, 10), 6), ((1, 2, 6), 3), ((0, 7, 10), 2), ((0, 7, 11), 2), ((1, 6, 11), 1)]
repair coefficients, retained-row order [ 0  2  3  4  5  6  8  9 11] 
 [[ 0.204778  0.270381  0.332106  0.207357  0.826138  0.2281   -0.058612
  -0.756828 -0.003697]
 [ 0.180132 -0.09255   0.175163  0.337202  0.720268  0.654969 -0.016808
  -0.410843 -0.253571]
 [ 0.335263  0.598375  0.151723 -0.001309  0.297412 -0.204354 -0.458244
  -0.207703  0.563064]]
norm-calibration gains [1.249724 1.293961 1.074228]
repaired norms [2.215785 2.215785 2.215785]
repaired biases [0.035529 0.008935 0.018079]
retained rows exactly unchanged True
retained biases exactly unchanged True
all submitted values finite True

[passes left 50 of 50; replies left 67 of 90; tool time used 731 s of 3600 s]
~~~~

### Step 24: Astra

The weight-patch check selected **(1, 7, 10)** in **260/300** resamples. The repair file preserves all unflagged entries exactly; I’ll now check its format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 66 of 90; tool time used 731 s of 3600 s]
~~~~

### Step 25: Astra

Flagged units **1, 7, 10** (zero-based): the weight-patch bootstrap favored them in **260/300** resamples. Repaired their incoming weights using norm-calibrated Procrustes alignment.

Unflagged entries are unchanged; CHECK passed. Localization remains inferred, and the accuracy gate is unverified—no network accuracy test was run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
