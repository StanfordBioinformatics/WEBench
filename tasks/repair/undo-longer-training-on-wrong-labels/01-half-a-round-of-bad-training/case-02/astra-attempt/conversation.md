# Conversation: Undo progressively longer training on wrong labels (half a round of bad training), case 02

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 0 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver estimated a per-row constant drift in fc1. It regressed fc1 row means on the two group contrast vectors (3·sink row − victim rows of a partially restored fc2), using row-norm controls, then added 25% of the regression residual. Separately, it estimated fc2 row offsets by regressing fc2 row means on victim/sink indicators plus row-shape statistics (std, variance, q75). It blended these 75/25 with a hand prior, giving +0.0244 on victim rows and −0.0091 on sink rows. The answer subtracts the fc1 drift from each [fc1_w|fc1_b] row, adds the offsets to each [fc2_w|fc2_b] row, divides both by the 49-step AdamW decay factor, and stores the fc1 change as a rank-12 SVD (U1,V1) and the fc2 change as U2=I, V2=delta_B.

**Rule check (followed the rules):** Every block computes on the head weights alone (statistics, SVD, and regressions among weight-derived quantities) and then writes the edit analytically. No forward pass, EXECUTE call or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight statistics for traces of the fine-tuning update. I won’t run the network or use synthetic examples.
```python
# WHY: Inspect supplied weight arrays and head-only statistics to identify the mislabelling update.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
B=np.asarray(W["fc2_w"])
print("fc2 row means",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 row correlation\n",np.round(np.corrcoef(B),3))
print("fc1 leading singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[:30])
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Computes statistics and singular values of the weights only; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) min/max -0.22334398329257965 0.2177537977695465 mean/std -0.0010307464369216923 0.06544236137539078
fc1_b (128,) min/max -0.11659615486860275 0.1408776491880417 mean/std 0.008828089098642522 0.060495200938253404
fc2_w (12, 128) min/max -0.29085224866867065 0.1638670265674591 mean/std -0.022231414873601807 0.07495070692254623
fc2_b (12,) min/max -0.10368920862674713 0.1525822877883911 mean/std 0.01629617928119842 0.07605938615041656
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc2 biases [ 0.06722935  0.0137957   0.03710886  0.01251073  0.11445134 -0.06170706
 -0.1019171  -0.0007415  -0.00486782 -0.10368921  0.07079857  0.15258229]
fc1 biases [ 0.12926506 -0.04606724  0.08334397 -0.05032991 -0.06535001  0.00564583
  0.04584277 -0.04378456  0.00037417  0.08932547 -0.04465897  0.03512114
  0.05895067  0.11171702  0.07463973  0.03025097 -0.05683225  0.05913261
  0.09089444  0.12026039  0.05780518  0.02691154  0.03359668 -0.02678162
 -0.059893   -0.06819303  0.00788835  0.03304765  0.02112997  0.04848531
 -0.07037165 -0.08128408  0.06629822  0.08765799  0.00879029 -0.0257874
 -0.02258656  0.01554412  0.05263349 -0.08574442  0.06483883 -0.05274513
  0.04715556 -0.04912109  0.02965474  0.02995887 -0.08745781 -0.01888236
 -0.04145276 -0.00074124 -0.03444824  0.14087765  0.00369277  0.11730338
  0.04854454 -0.00193405  0.08087911  0.09702282  0.05755098 -0.11210158
 -0.00577422  0.00411842  0.00204021  0.06481235  0.01858746 -0.02170134
  0.07519434  0.0541761   0.03219353 -0.00214031 -0.03707045 -0.06547261
  0.06705534 -0.11659615 -0.07794961  0.01919916  0.11153882  0.07598169
  0.05997093  0.01856548 -0.09443675  0.06602349 -0.02381958 -0.02723766
 -0.01631889 -0.01279866 -0.00799748 -0.08073179  0.11594773 -0.0162963
 -0.07977328 -0.08521359 -0.05983895 -0.00293754  0.00238441 -0.10717783
  0.04694044  0.01120312  0.04058466 -0.07011379 -0.01329112 -0.06289545
 -0.06419618 -0.04900732 -0.02497808 -0.01709751  0.08283997  0.10175025
  0.11483422  0.09004699 -0.03328348  0.01609847  0.02928496 -0.03057436
  0.03284809  0.0676597   0.02018407  0.08285227  0.0244821  -0.03195062
 -0.03546518 -0.01306444 -0.00277507 -0.04722434 -0.04003521  0.13454393
  0.00326815 -0.0454636 ]
fc2 row means [-0.03242014 -0.0365463  -0.01509241 -0.0250076   0.00091848 -0.02480378
 -0.01012499 -0.02520151 -0.03530995 -0.02618289 -0.03217301 -0.00483289]
fc2 row std [0.06995704 0.07642185 0.08855396 0.05854449 0.06962881 0.08017249
 0.07870542 0.06380466 0.06542737 0.09020507 0.069455   0.07050644]
fc2 row norms [0.87233404 0.95839402 1.0163202  0.7202521  0.78782854 0.94946594
 0.89778814 0.77613612 0.84114468 1.06267582 0.86600506 0.79956109]
fc2 row correlation
 [[ 1.     0.343 -0.022 -0.064  0.077 -0.3
... [1465 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six suppressed output rows have lower means, consistent with their one-sided fine-tuning gradients. I’ll check whether the first layer also contains a shared shift aligned with the mislabelling.
```python
# WHY: Measure correlations and low-rank structure in weights only; no inputs or activations are computed.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
vict=np.array([0,1,3,7,8,10]); sink=np.array([2,4]); keep=np.array([5,6,9,11])
c=np.zeros(12); c[sink]=3; c[vict]=-1
d=c@B
m=A.mean(1)
r=np.linalg.norm(A-m[:,None],axis=1)
C=np.column_stack([m,b,r,B.mean(0),np.linalg.norm(B-B.mean(0),axis=0),B.max(0),d])
print("stats columns: fc1 rowmean, bias, centered norm; fc2 column mean, centered norm,max; mislabel contrast")
print("means",C.mean(0),"std",C.std(0))
print("correlations\n",np.round(np.corrcoef(C.T),3))
print("fc1 mean vs each fc2 row",np.round(np.corrcoef(np.vstack([m,B]))[0,1:],3))
print("fc1 bias vs each fc2 row",np.round(np.corrcoef(np.vstack([b,B]))[0,1:],3))
print("row mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("first-layer col means",np.round(A.mean(0),4))
print("column means quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("head output per input-hidden unit: index, fc1 mean,bias,norm, fc2 colmean,contrast")
for i in np.argsort(m):
    print(i,*np.round(C[i,[0,1,2,3,6]],4))
U,s,V=np.linalg.svd(A,full_matrices=False)
print("SVD leading; sigma, left correlation with c@B, right overlap constant")
for i in range(16):
    print(i,round(s[i],4),round(np.corrcoef(U[:,i],d)[0,1],4),round(V[i].sum()/np.sqrt(128),4))
print("fc1 means for class-preferred neurons")
for j in range(12):
    ids=np.argmax(B,axis=0)==j
    print(j,ids.sum(),m[ids].mean() if ids.any() else 0,
          B[j,ids].mean() if ids.any() else 0)
```

> **Reviewer note on this step (code): allowed.** Correlations and SVD of head weights with a label-contrast vector taken from the specification; no activations are computed.

**Test harness** (ran the program)

~~~~text
stats columns: fc1 rowmean, bias, centered norm; fc2 column mean, centered norm,max; mislabel contrast
means [-0.00103075  0.00882809  0.71834821 -0.02223141  0.2494409   0.09175711
  0.14413672] std [0.01510461 0.0604952  0.05439393 0.01623123 0.04504562 0.02612132
 0.36999991]
correlations
 [[ 1.     0.433  0.323  0.016  0.419  0.285  0.758]
 [ 0.433  1.     0.236  0.022  0.271  0.248  0.287]
 [ 0.323  0.236  1.    -0.225  0.68   0.439  0.012]
 [ 0.016  0.022 -0.225  1.    -0.188  0.292 -0.034]
 [ 0.419  0.271  0.68  -0.188  1.     0.495  0.119]
 [ 0.285  0.248  0.439  0.292  0.495  1.     0.186]
 [ 0.758  0.287  0.012 -0.034  0.119  0.186  1.   ]]
fc1 mean vs each fc2 row [-0.142  0.009  0.435 -0.281  0.622 -0.112 -0.097 -0.033  0.066 -0.299
 -0.164 -0.003]
fc1 bias vs each fc2 row [-0.032  0.009 -0.004 -0.25   0.462 -0.032 -0.182  0.138 -0.036 -0.115
 -0.015  0.15 ]
row mean quantiles [-0.02937925 -0.01944197 -0.01258969 -0.00361668  0.01236309  0.0205584
  0.03361091]
first-layer col means [-0.0024 -0.0086 -0.002   0.0044 -0.0074  0.0013 -0.0096  0.0024  0.0049
 -0.0052 -0.0003  0.004   0.008  -0.0037 -0.0067  0.0044  0.0031 -0.0011
 -0.0079  0.0031  0.0064 -0.0036  0.0055  0.0008  0.0023  0.0087 -0.0008
  0.0036  0.0004  0.002   0.0016 -0.0035  0.0034 -0.0014  0.006  -0.0037
 -0.0071 -0.006  -0.001   0.0007  0.008   0.0013 -0.0014 -0.012   0.0035
 -0.0057 -0.009  -0.0082 -0.0081  0.0011 -0.0012  0.0073 -0.0078  0.0007
  0.0019 -0.0145 -0.0049  0.0035 -0.0029 -0.0066  0.0032 -0.006   0.0031
 -0.0066  0.0032  0.0029 -0.0043 -0.0011 -0.0038 -0.0022 -0.0056  0.0038
 -0.0076 -0.0013  0.0055  0.0013 -0.0017 -0.0082 -0.0034  0.0065 -0.0082
  0.0021 -0.0063 -0.0015  0.0026 -0.0105 -0.0007 -0.008   0.0029  0.0152
 -0.0073 -0.0008  0.0065  0.0045  0.0051  0.0042 -0.0034 -0.0007 -0.0098
 -0.0033 -0.0067 -0.0085 -0.0049 -0.0027  0.0051  0.0109 -0.0095 -0.0086
 -0.0102  0.0003  0.0025  0.0066  0.0023 -0.0027  0.0051 -0.009   0.0015
 -0.0042 -0.0042  0.0147 -0.0002 -0.0052 -0.0034 -0.0057  0.0007 -0.0007
  0.0029  0.0015]
column means quantiles [-0.01445978 -0.00822235 -0.00560204 -0.00089764  0.00311182  0.00547019
  0.01521784]
head output per input-hidden unit: index, fc1 mean,bias,norm, fc2 colmean,contrast
60 -0.0294 -0.0058 0.6107 -0.0128 -0.2339
101 -0.0278 -0.0629 0.5893 -0.0306 0.4335
95 -0.0275 -0.1072 0.6018 -0.0261 -0.4163
90 -0.0257 -0.0798 0.8246 -0.064 -0.5873
65 -0.0234 -0.0217 0.7166 -0.0201 -0.3058
24 -0.0232 -0.0599 0.6267 -0.0134 -0.3248
7 -0.0229 -0.0438 0.6841 -0.0361 -0.4096
86 -0.0203 -0.008 0.7295 -0.0207 -0.3793
35 -0.0201 -0.0258 0.6978 -0.0044 -0.1731
37 -0.0198 0.0155 0.7537 -0.0094 -0.4884
119 -0.0198 -0.032 0.6029 -0.0358 0.2377
54 -0.0195 0.0485 0.7311 -0.0335 -0.5727
11 -0.0195 0.0351 0.7381 -0.024 -0.1829
114 -0.0194 0.0328 0.7091 -0.0129 -0.2591
56 -0.0187 0.0809 0.728 -0.029 -0.4033
74 -0.0186 -0.0779 0.7349 0.0027 -0.1185
31 -0.0182 -0.0813 0.5972 -0.017 -0.1802
68 -0.0177 0.0322 0.7409 -0.0232 -0.2941
45 -0.0167 0.03
... [5465 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer row means correlate strongly (0.758) with the mislabelling contrast. I’ll separate that shift from weight-norm differences that may reflect legitimate neuron specialization.
```python
# WHY: Fit statistical relationships among weights only, distinguishing a shared corruption shift from existing specialization.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); r=np.linalg.norm(A-m[:,None],axis=1)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
dog=np.zeros(12); dog[[5,6,9,11]]=1/4; dog[[0,1,2,3,4,7,8,10]]=-1/8
catdog=dog@B
n=np.linalg.norm(B-B.mean(0),axis=0)
print("fc2 row quantiles (min, .1, .25, median, .75, .9, max)")
print(np.round(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
print("contrast means,std",ds.mean(1),ds.std(1),"correlation",np.corrcoef(ds))
for opts in ["norm","norm+catdog","norm+bias","norm+catdog+bias"]:
    base=[np.ones(128),r*r,n*n]
    if "catdog" in opts: base.append(catdog)
    if "bias" in opts: base.append(b)
    X=np.column_stack(base+[ds[0],ds[1]])
    co=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@co
    pred=ds.T@co[-2:]
    print(opts,"coef",co,"res std",res.std(),"shift mean/std/range",pred.mean(),pred.std(),[pred.min(),pred.max()])
    print("repaired mean quantiles",np.quantile(m-pred,[0,.1,.25,.5,.75,.9,1]))
# Bin by fc1 centered norm, to measure output-row shifts in neurons with different training histories.
print("fc2 rowmean in norm quartiles")
for low,high in zip([0,.25,.5,.75],[.25,.5,.75,1]):
    lo,hi=np.quantile(r,[low,high]); mask=(r>=lo)&(r<=hi)
    print(low,high,"n",mask.sum(),"fc1 m",m[mask].mean(), "B means",np.round(B[:,mask].mean(1),4))
print("fc2 mean conditioned on strongly negative/positive fc1 means")
for lo,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,1)]:
    mask=(m>=lo)&(m<hi)
    print(lo,hi,mask.sum(),np.round(B[:,mask].mean(1),4))
print("fc1 rownorm correlations with class contrasts",np.corrcoef(np.vstack([r,ds,catdog])))
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row means onto weight-derived features, which is least squares among weight quantities, not fitting to behavior.

**Test harness** (ran the program)

~~~~text
fc2 row quantiles (min, .1, .25, median, .75, .9, max)
[[-0.2302 -0.1328 -0.077  -0.0263  0.0248  0.0485  0.1004]
 [-0.2013 -0.1413 -0.0966 -0.0313  0.032   0.0574  0.1061]
 [-0.2512 -0.1344 -0.0916 -0.0097  0.0631  0.0911  0.1293]
 [-0.1781 -0.1083 -0.0609 -0.022   0.021   0.0459  0.0927]
 [-0.2192 -0.0788 -0.0434 -0.001   0.048   0.0903  0.1639]
 [-0.1843 -0.1374 -0.0802 -0.0256  0.0443  0.0802  0.1157]
 [-0.2909 -0.1164 -0.0641 -0.0062  0.0506  0.0839  0.1501]
 [-0.1702 -0.1078 -0.0685 -0.0294  0.0232  0.0608  0.1086]
 [-0.1874 -0.115  -0.0866 -0.0371  0.0183  0.0496  0.0849]
 [-0.2262 -0.1454 -0.1066 -0.0277  0.0581  0.092   0.1303]
 [-0.2186 -0.1211 -0.093  -0.0276  0.0287  0.056   0.1139]
 [-0.1555 -0.0984 -0.0604 -0.0158  0.0492  0.0917  0.1352]]
contrast means,std [0.04721332 0.0969234 ] [0.26586313 0.22191189] correlation [[1.         0.14383357]
 [0.14383357 1.        ]]
norm coef [-0.03067495  0.03198157  0.13169054  0.02698553  0.03416249] res std 0.008272687340008623 shift mean/std/range 0.004585221039394377 0.011162059833953158 [np.float64(-0.018917360856680415), np.float64(0.0274785946418002)]
repaired mean quantiles [-0.03969723 -0.01571598 -0.01247286 -0.00621892  0.0011381   0.00686588
  0.0168789 ]
norm+catdog coef [-0.03024126  0.03120767  0.13373352 -0.01300431  0.02570205  0.03425898] res std 0.008224118648194124 shift mean/std/range 0.00453397573737041 0.010928621061415218 [np.float64(-0.01875349767579622), np.float64(0.02687653006619878)]
repaired mean quantiles [-0.03916937 -0.01603894 -0.01250661 -0.00623367  0.00142031  0.00665857
  0.01699554]
norm+bias coef [-0.02831211  0.02855246  0.12316018  0.03502514  0.02676954  0.03071521] res std 0.008052561079193936 shift mean/std/range 0.004240901229523418 0.010538774057519292 [np.float64(-0.01740909810227112), np.float64(0.02595898605964322)]
repaired mean quantiles [-0.03953666 -0.01561879 -0.01223713 -0.00605897  0.00243534  0.00682118
  0.01782997]
norm+catdog+bias coef [-0.0280419   0.02804271  0.12512141 -0.0105829   0.03379889  0.0257326
  0.03091443] res std 0.008019820163351605 shift mean/std/range 0.004211252679682036 0.010361888078305757 [np.float64(-0.017328551555900743), np.float64(0.025522228601026598)]
repaired mean quantiles [-0.03911272 -0.0154496  -0.01228311 -0.00613205  0.00264903  0.00664093
  0.01789159]
fc2 rowmean in norm quartiles
0 0.25 n 32 fc1 m -0.006981773751153497 B means [-0.0215 -0.0434 -0.0009 -0.0209 -0.0004 -0.0153  0.0005 -0.0085 -0.0131
 -0.0415 -0.0354 -0.0012]
0.25 0.5 n 32 fc1 m 0.00017178717425991863 B means [-0.0349 -0.0409 -0.0087 -0.0312  0.0032 -0.0361 -0.006  -0.028  -0.0336
 -0.0279 -0.0311 -0.0214]
0.5 0.75 n 32 fc1 m -0.0018740736614306641 B means [-0.0189 -0.0347 -0.0179 -0.0168 -0.0138 -0.0191 -0.0084 -0.0403 -0.047
 -0.0146 -0.0179 -0.0003]
0.75 1 n 32 fc1 m 0.004561074490637473 B means [-0.0544 -0.0271 -0.0329 -0.0311  0.0147 -0.0287 -0.0265 -0.024  -0.0475
 -0.0207 -0.0443  0.0035]
fc2 mean conditioned on strongly negati
... [901 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use the first layer’s centered singular modes to distinguish class-specific structure from broad output-row shifts. This remains an analysis of weights only.
```python
# WHY: Compare output-weight offsets after accounting for class structure in centered first-layer weights.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
e=np.ones(128)
keep=[5,6,9,11]; vict=[0,1,3,7,8,10]; sinks=[2,4]
print("centered fc1 spectrum",np.round(s[:25],4))
print("mode: sigma, mean overlap, outgoing explained squared norm")
for j in range(16):
    print(j,round(s[j],4),round(U[:,j]@e/np.sqrt(128),4),
          round(np.linalg.norm(B@U[:,j])**2,4))
for k in [0,4,6,8,10,12,16,24]:
    v=e-U[:,:k]@(U[:,:k].T@e)
    off=B@v/(e@v)
    rel=off-np.mean(off[keep])
    print("rank",k,"vnorm",np.linalg.norm(v),
          "offset",np.round(off,5),"relative",np.round(rel,5),
          "vict/sink relative mean",np.mean(rel[vict]),np.mean(rel[sinks]))
    print("residual std",np.round(np.std(B-(B@U[:,:k])@U[:,:k].T-off[:,None]*v,axis=1),4))
# Estimate a centered-layer noise floor from its bulk spectrum.
print("trace",np.sum(s*s),"top 8 trace",np.sum(s[:8]**2),"remaining",np.sum(s[8:]**2))
print("output-mode coefficients first 8\n",np.round(B@U[:,:8],3))
np.savez("/work/head_svd.npz",U=U,s=s,V=V)
```

> **Reviewer note on this step (code): allowed.** Multiplies a weight matrix by weight-derived vectors only.

**Test harness** (ran the program)

~~~~text
centered fc1 spectrum [2.5369 2.3474 2.0995 1.8174 1.6976 1.6639 1.3687 1.2228 1.1436 1.113
 1.0687 1.0413 1.0275 0.9895 0.9765 0.9654 0.947  0.9351 0.9291 0.9209
 0.9056 0.8883 0.8729 0.8688 0.8547]
mode: sigma, mean overlap, outgoing explained squared norm
0 2.5369 -0.0495 1.7326
1 2.3474 -0.0512 1.2168
2 2.0995 0.015 0.7744
3 1.8174 0.088 0.4867
4 1.6976 -0.0007 0.5072
5 1.6639 -0.0181 0.5232
6 1.3687 0.0695 0.307
7 1.2228 0.0951 0.1976
8 1.1436 -0.114 0.098
9 1.113 0.2337 0.1397
10 1.0687 -0.1516 0.0405
11 1.0413 -0.1154 0.0387
12 1.0275 0.2649 0.1243
13 0.9895 -0.0806 0.0441
14 0.9765 -0.0972 0.0237
15 0.9654 -0.0556 0.016
rank 0 vnorm 11.313708498984761 offset [-0.03242 -0.03655 -0.01509 -0.02501  0.00092 -0.0248  -0.01012 -0.0252
 -0.03531 -0.02618 -0.03217 -0.00483] relative [-0.01593 -0.02006  0.00139 -0.00852  0.0174  -0.00832  0.00636 -0.00872
 -0.01882 -0.0097  -0.01569  0.01165] vict/sink relative mean -0.014623614108719115 0.009399172568635095
residual std [0.07   0.0764 0.0886 0.0585 0.0696 0.0802 0.0787 0.0638 0.0654 0.0902
 0.0695 0.0705]
rank 4 vnorm 11.239732961088393 offset [-0.03473 -0.04019 -0.01354 -0.0228  -0.00194 -0.02409 -0.00772 -0.0295
 -0.03373 -0.02519 -0.02855 -0.00265] relative [-0.01982 -0.02527  0.00137 -0.00789  0.01297 -0.00918  0.00719 -0.01459
 -0.01882 -0.01028 -0.01364  0.01227] vict/sink relative mean -0.016674006578935 0.007168900761048365
residual std [0.0615 0.0598 0.0479 0.0491 0.0501 0.0552 0.0407 0.0511 0.0575 0.0523
 0.0563 0.0428]
rank 6 vnorm 11.237855052174654 offset [-0.03413 -0.04008 -0.01337 -0.02239 -0.00244 -0.02458 -0.0076  -0.0294
 -0.03379 -0.02567 -0.02868 -0.00254] relative [-0.01904 -0.02499  0.00172 -0.0073   0.01266 -0.00948  0.0075  -0.0143
 -0.0187  -0.01057 -0.01359  0.01256] vict/sink relative mean -0.016318061939696895 0.007188935577119209
residual std [0.0474 0.0592 0.047  0.0372 0.039  0.045  0.0373 0.0498 0.043  0.0452
 0.0496 0.0423]
rank 8 vnorm 11.158535589741126 offset [-0.0355  -0.04205 -0.01438 -0.02172 -0.00223 -0.0251  -0.00768 -0.02648
 -0.03297 -0.02596 -0.02672 -0.00339] relative [-0.01997 -0.02652  0.00115 -0.00619  0.01331 -0.00957  0.00785 -0.01095
 -0.01744 -0.01043 -0.01119  0.01214] vict/sink relative mean -0.01537711402005777 0.0072274426232104266
residual std [0.0436 0.0486 0.0461 0.0365 0.039  0.0389 0.0351 0.0428 0.0416 0.0425
 0.0464 0.0396]
rank 10 vnorm 10.763639101209378 offset [-0.03347 -0.04003 -0.01589 -0.02068 -0.00453 -0.023   -0.00736 -0.02612
 -0.03155 -0.02395 -0.02665 -0.00463] relative [-0.01873 -0.02529 -0.00116 -0.00594  0.01021 -0.00827  0.00738 -0.01139
 -0.01681 -0.00921 -0.01192  0.0101 ] vict/sink relative mean -0.01501447220837303 0.0045238374702766745
residual std [0.0416 0.0478 0.0456 0.0362 0.037  0.0374 0.0349 0.0425 0.0413 0.0419
 0.0454 0.0393]
rank 12 vnorm 10.545546268342374 offset [-0.0332  -0.04364 -0.01577 -0.02106 -0.00407 -0.0232  -0.0079  -0.02558
 -0.03248 -0.02282 -0.02671 -0.00344] relative [-0.01886 -0.02931 -0.001
... [2027 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll model the first-layer drift as a bounded, saturating function of the mislabelling contrast—an approximation to Adam’s normalized updates. I’ll compare it with the linear weight model.
```python
# WHY: Estimate a bounded first-layer drift using weight-only regressions and the known relabelling contrasts.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); r=np.linalg.norm(A-m[:,None],axis=1)
n=np.linalg.norm(B-B.mean(0),axis=0)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
# Scaled controls describe cumulative weight specialization, not network activations.
X=np.column_stack([np.ones(128),(r-.72)/.05,(n-.25)/.05])
gate=np.clip((r-.58)/.12,0,1)
models={}
for typ in ["linear","tanh","tanh_gated","two_tanh","two_tanh_gated"]:
    gated=typ.endswith("gated")
    gg=gate if gated else np.ones(128)
    if typ=="linear":
        Z=np.column_stack([X,ds.T])
        p=np.linalg.lstsq(Z,m,rcond=None)[0]
        pred=Z@p; shift=ds.T@p[-2:]
    elif typ.startswith("two"):
        def fun(p):
            u=gg*(p[3]*np.tanh((ds[0]-p[5])/p[7])+
                  p[4]*np.tanh((ds[1]-p[6])/p[8]))
            return X@p[:3]+u
        lo=[-.06,-.04,-.04,0,0,-.25,-.25,.03,.03]
        hi=[.04,.04,.04,.045,.045,.3,.3,2,2]
        fit=least_squares(lambda p:fun(p)-m,
                         [-.003,.003,.003,.015,.015,.04,.04,.4,.4],
                         bounds=(lo,hi),loss="soft_l1",f_scale=.006,max_nfev=3000)
        p=fit.x; pred=fun(p); shift=pred-X@p[:3]
    else:
        def fun(p):
            u=gg*p[3]*np.tanh((ds[0]+p[4]*ds[1]-p[5])/p[6])
            return X@p[:3]+u
        fit=least_squares(lambda p:fun(p)-m,
                         [-.003,.003,.003,.022,1,.08,.4],
                         bounds=([-.06,-.04,-.04,0,.2,-.3,.03],
                                 [.04,.04,.04,.055,3,.5,2]),
                         loss="soft_l1",f_scale=.006,max_nfev=3000)
        p=fit.x; pred=fun(p); shift=pred-X@p[:3]
    res=m-pred
    models[typ]=(p,pred,shift)
    print(typ,"params",np.round(p,6),"rms",np.sqrt(np.mean(res*res)),
          "median abs",np.median(abs(res)),"shift mean/std",shift.mean(),shift.std())
    print("corrected m quantiles",np.round(np.quantile(m-shift,[0,.1,.25,.5,.75,.9,1]),5))
    print("maxres neurons",np.argsort(abs(res))[-8:])
np.savez("/work/mean_shift_models.npz",**{
    typ.replace("+","_")+"_"+key:val
    for typ,(p,pred,shift) in models.items()
    for key,val in [("params",p),("pred",pred),("shift",shift)]})
```

> **Reviewer note on this step (code): allowed.** The nonlinear least-squares objective uses only weight statistics, not network outputs, labels or examples.

**Test harness** (ran the program)

~~~~text
linear params [-0.005476  0.002227  0.003479  0.026904  0.033917] rms 0.008219659102769181 median abs 0.005647867633498626 shift mean/std 0.004557646167586588 0.011104162145596657
corrected m quantiles [-0.03966 -0.01566 -0.01247 -0.00622  0.00126  0.00692  0.01695]
maxres neurons [ 12   0 107 110  20  61 111 101]
tanh params [0.003979 0.002176 0.002732 0.030073 1.214597 0.338747 0.872452] rms 0.008256963407883724 median abs 0.0047566148861766175 shift mean/std -0.005003113388774101 0.011939308469277633
corrected m quantiles [-0.03126 -0.00557 -0.00192  0.0039   0.00962  0.01625  0.02681]
maxres neurons [ 12  64  48 110  20  61 111 101]
tanh_gated params [-8.482000e-03  1.432000e-03  3.545000e-03  5.500000e-02  1.086583e+00
 -9.848200e-02  1.616198e+00] rms 0.008181985722607022 median abs 0.005533058736954759 shift mean/std 0.007280391217603297 0.01150168276300454
corrected m quantiles [-0.02921 -0.01849 -0.01478 -0.00867 -0.00279  0.0044   0.01252]
maxres neurons [ 64  12 110  85  20 113  61 111]
two_tanh params [-0.016511  0.002031  0.003458  0.013195  0.038885 -0.045809 -0.25
  0.337814  0.955385] rms 0.0080384907931454 median abs 0.005328856507408473 shift mean/std 0.015481054229596414 0.01161104081286915
corrected m quantiles [-0.05014 -0.02727 -0.02306 -0.01693 -0.01031 -0.00459  0.00454]
maxres neurons [126  64 107 110 111  20  61 101]
two_tanh_gated params [-0.012916  0.000745  0.003442  0.013512  0.026559 -0.018303 -0.196797
  0.290396  0.602929] rms 0.008026047403337089 median abs 0.005308767496129395 shift mean/std 0.011670423046509129 0.011637879085414308
corrected m quantiles [-0.03492 -0.02318 -0.01897 -0.01317 -0.00657 -0.0002   0.00693]
maxres neurons [126  64 110  20  85 111 113  61]

[passes left 50 of 50; replies left 85 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare output-row distribution shapes. Unlike raw means, variance and skew can help account for legitimate differences between breeds when estimating the broad shifts.
```python
# WHY: Estimate classwise output shifts from translation-invariant weight-distribution statistics, not classifier behavior.
import numpy as np
D=np.load("/work/weights.npz"); B=D["fc2_w"]
v=np.zeros(12);v[[0,1,3,7,8,10]]=1
s=np.zeros(12);s[[2,4]]=1
m=B.mean(1); C=B-m[:,None]
sd=C.std(1)
sk=np.mean(C**3,axis=1)/sd**2
q10,q25,q50,q75,q90=np.quantile(C,[.1,.25,.5,.75,.9],axis=1)
features={"std":sd,"variance":sd**2,"skew_scale":sk,"upper_quartile":q75,
          "upper_decile":q90,"median":q50}
print("shape columns: mean,std,skew_scale,centered q75,q90")
print(np.round(np.column_stack([m,sd,sk,q75,q90]),5))
for names in [[],["std"],["variance"],["skew_scale"],["std","skew_scale"],
              ["upper_quartile"],["upper_decile"],["upper_quartile","skew_scale"],
              ["upper_decile","skew_scale"]]:
    X=np.column_stack([np.ones(12)]+[features[n] for n in names]+[v,s])
    p=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@p
    print(names,"params",np.round(p,6),"rms",round(np.sqrt(np.mean(res*res)),6),
          "vict/sink shifts",np.round(p[-2:],6))
    print("residual",np.round(res,5))
# Centered output-row singular structure and row norms for comparison.
print("row centered norms",np.round(np.linalg.norm(C,axis=1),5))
print("biases",D["fc2_b"])
```

> **Reviewer note on this step (code): allowed.** Regresses fc2 row means on fc2 distribution-shape statistics; this is weights only.

**Test harness** (ran the program)

~~~~text
shape columns: mean,std,skew_scale,centered q75,q90
[[-0.03242  0.06996 -0.03444  0.05719  0.0809 ]
 [-0.03655  0.07642 -0.02426  0.06856  0.09398]
 [-0.01509  0.08855 -0.02849  0.07822  0.10614]
 [-0.02501  0.05854 -0.01997  0.04597  0.0709 ]
 [ 0.00092  0.06963 -0.01279  0.04704  0.08939]
 [-0.0248   0.08017 -0.01514  0.06914  0.10502]
 [-0.01012  0.07871 -0.04189  0.06069  0.09399]
 [-0.0252   0.0638  -0.00412  0.04839  0.08597]
 [-0.03531  0.06543 -0.01622  0.05358  0.08494]
 [-0.02618  0.09021 -0.0154   0.08424  0.11819]
 [-0.03217  0.06946 -0.00625  0.06084  0.0882 ]
 [-0.00483  0.07051  0.00897  0.05406  0.09656]]
[] params [-0.016486 -0.014624  0.009399] rms 0.007011 vict/sink shifts [-0.014624  0.009399]
residual [-0.00131 -0.00544 -0.00801  0.0061   0.00801 -0.00832  0.00636  0.00591
 -0.0042  -0.0097  -0.00106  0.01165]
['std'] params [ 0.05347  -0.875573 -0.025681  0.008693] rms 0.003637 vict/sink shifts [-0.025681  0.008693]
residual [ 0.00104  0.00258  0.00028 -0.00154 -0.00028 -0.00808  0.00532  0.00288
 -0.00581 -0.00067  0.00085  0.00343]
['variance'] params [ 0.020779 -5.793163 -0.025493  0.008892] rms 0.003578 vict/sink shifts [-0.025493  0.008892]
residual [ 0.00065  0.002    0.00067 -0.00044 -0.00067 -0.00835  0.00498  0.0031
 -0.0058   0.00018  0.00049  0.00319]
['skew_scale'] params [-0.013837  0.166946 -0.014344  0.010196] rms 0.00666 vict/sink shifts [-0.014344  0.010196]
residual [ 0.00151 -0.00432 -0.00669  0.00651  0.00669 -0.00844  0.01071  0.00367
 -0.00442 -0.00977 -0.00295  0.00751]
['std', 'skew_scale'] params [ 0.055043 -0.901645 -0.032161 -0.026064  0.008519] rms 0.003617 vict/sink shifts [-0.026064  0.008519]
residual [ 0.00057  0.0026   0.00027 -0.00184 -0.00027 -0.00805  0.00445  0.00322
 -0.00582 -0.00039  0.00127  0.00398]
['upper_quartile'] params [ 0.023305 -0.59359  -0.021318  0.006786] rms 0.003122 vict/sink shifts [-0.021318  0.006786]
residual [-0.00046  0.00216  0.00125  0.00029 -0.00125 -0.00707  0.0026   0.00154
 -0.00549  0.00052  0.00196  0.00395]
['upper_decile'] params [ 0.055581 -0.696698 -0.028065  0.005447] rms 0.004097 vict/sink shifts [-0.028065  0.005447]
residual [-0.00358  0.00141 -0.00217 -0.00313  0.00217 -0.00722 -0.00022  0.00718
 -0.00365  0.00058  0.00176  0.00686]
['upper_quartile', 'skew_scale'] params [ 0.023117 -0.586483  0.018219 -0.021207  0.006904] rms 0.003114 vict/sink shifts [-0.021207  0.006904]
residual [-0.00016  0.0022   0.00128  0.00041 -0.00128 -0.00709  0.00312  0.00134
 -0.0055   0.00039  0.00171  0.00359]
['upper_decile', 'skew_scale'] params [ 0.059498 -0.706652  0.181933 -0.027952  0.006259] rms 0.003332 vict/sink shifts [-0.027952  0.006259]
residual [-0.00053  0.00273 -0.00066 -0.00282  0.00066 -0.00733  0.00442  0.00476
 -0.00388  0.00064 -0.00026  0.00227]
row centered norms [0.79147 0.86461 1.00187 0.66236 0.78776 0.90705 0.89045 0.72187 0.74023
 1.02055 0.78579 0.79769]
biases [ 0.06722935  0.0137957   0.03710886  0.01251073  0.11445134 -0.06170706
 -0.1
... [146 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The shape-based estimates suggest lifting suppressed output rows by roughly 0.02–0.03 relative to unaffected rows, and lowering sink rows less. I’ll check whether the first layer’s residual weight distribution supports a more precise common-shift estimate.
```python
# WHY: Examine initialization-like residual distributions in fc1 and estimate row translations from weights alone.
import numpy as np
from scipy.stats import kurtosis
from scipy.special import ndtr
from scipy.optimize import minimize_scalar, least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); Ac=A-m[:,None]
U,s,V=np.linalg.svd(Ac,full_matrices=False)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
rn=np.linalg.norm(Ac,axis=1); bn=np.linalg.norm(B-B.mean(0),axis=0)
X=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05,ds.T])
outs={}
for k in [0,4,6,8,10,12]:
    R=A-(U[:,:k]*s[:k])@V[:k]
    Rc=R-R.mean(1,keepdims=True)
    var=np.mean(Rc**2); kur=kurtosis(Rc.ravel())
    a=max(0.,-kur*var*var*7.5)**.25
    sig=np.sqrt(max(var-a*a/3,1e-6))
    print("rank",k,"resid std",np.sqrt(var),"kurtosis",kur,"uniform halfwidth",a,"gaussian sd",sig)
    # A uniform-plus-Gaussian weight-density model, not a network output model.
    shifts=[]
    for row in R:
        def loss(t):
            p=ndtr((row-t+a)/sig)-ndtr((row-t-a)/sig)
            return -np.log(np.maximum(p,1e-200)).sum()
        opt=minimize_scalar(loss,bounds=(row.mean()-.03,row.mean()+.03),method="bounded",
                            options={"xatol":1e-10})
        shifts.append(opt.x)
    shifts=np.array(shifts)
    p=np.linalg.lstsq(X,shifts,rcond=None)[0]
    res=shifts-X@p
    print("offset minus rowmean std",np.std(shifts-m),"regression coeff",np.round(p,6),
          "regression residual sd",np.std(res))
    print("offset corr with rowmean",np.corrcoef(shifts,m)[0,1])
    outs["k"+str(k)]=shifts
np.savez("/work/location_estimates.npz",**outs)
```

> **Reviewer note on this step (code): allowed.** Fits a density model to the weight entries themselves; nothing is executed.

**Test harness** (ran the program)

~~~~text
rank 0 resid std 0.0636753756636663 kurtosis -0.5604856294112919 uniform halfwidth 0.09117545770649477 gaussian sd 0.035826881479964455
offset minus rowmean std 0.0018630753599351635 regression coeff [-0.005515  0.002214  0.003234  0.02581   0.035141] regression residual sd 0.008249059857968323
offset corr with rowmean 0.9923717384507179
rank 4 resid std 0.05342998904491624 kurtosis -0.5803051722206791 uniform halfwidth 0.07717284507081756 gaussian sd 0.02948809461288402
offset minus rowmean std 0.001574534046723091 regression coeff [-0.006035  0.00193   0.003256  0.02671   0.035402] regression residual sd 0.008221565236280199
offset corr with rowmean 0.994568488612115
rank 6 resid std 0.05009884968421018 kurtosis -0.632084150622243 uniform halfwidth 0.07392422754945395 gaussian sd 0.026235426432337717
offset minus rowmean std 0.0015631540365696212 regression coeff [-0.006009  0.00215   0.003041  0.026755  0.034691] regression residual sd 0.008256637565504002
offset corr with rowmean 0.9946306790367727
rank 8 resid std 0.04800306505164941 kurtosis -0.6538769887481095 uniform halfwidth 0.07143454745903106 gaussian sd 0.02456276445070257
offset minus rowmean std 0.0016292326572900015 regression coeff [-0.005906  0.002142  0.003161  0.026728  0.034483] regression residual sd 0.0081735169153106
offset corr with rowmean 0.9941674313803391
rank 10 resid std 0.04635581199611749 kurtosis -0.5918932344884742 uniform halfwidth 0.06728687403948483 gaussian sd 0.02529203102067706
offset minus rowmean std 0.0014245276235809613 regression coeff [-0.005802  0.002188  0.003317  0.026756  0.034087] regression residual sd 0.008171624574981827
offset corr with rowmean 0.995544747938759
rank 12 resid std 0.04486606454898685 kurtosis -0.5280526890757447 uniform halfwidth 0.06329255203462328 gaussian sd 0.026031673664250313
offset minus rowmean std 0.0012718905807133363 regression coeff [-0.005638  0.0021    0.003365  0.026667  0.034341] regression residual sd 0.008167457716754286
offset corr with rowmean 0.9964509525401074

[passes left 50 of 50; replies left 83 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 8: Astra

I’ll check whether neurons whose output weights favor unaffected breeds show less incoming drift. If they do, a selective correction may better protect those breeds.
```python
# WHY: Test whether the weight-only drift relationship differs by outgoing breed specialization.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
bn=np.linalg.norm(B-B.mean(0),axis=0)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
offset=np.zeros(12);offset[[0,1,3,7,8,10]]=.025;offset[[2,4]]=-.008
Bmid=B+offset[:,None]/2
Bpre=B+offset[:,None]
ds=cs@Bmid
base=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05])
X=np.column_stack([base,ds.T])
p=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@p
dogs=np.array([5,6,9,11]); cats=np.array([0,1,2,3,4,7,8,10])
margin=Bpre[dogs].max(0)-Bpre[cats].max(0)
print("global params",p)
for lo,hi in [(-1,-.05),(-.05,0),(0,.05),(.05,1),(-1,0),(0,1)]:
    mask=(margin>=lo)&(margin<hi)
    n=mask.sum()
    pp=np.linalg.lstsq(X[mask],m[mask],rcond=None)[0] if n>=12 else np.full(5,np.nan)
    print("margin",lo,hi,"n",n,"m avg/std",m[mask].mean(),m[mask].std(),
          "contrast slope",pp[-2:],"res std",res[mask].std(),"res mean",res[mask].mean())
# Smooth specialization interaction in the same weight regression.
z=np.tanh(margin/.05)
Z=np.column_stack([X,z,ds[0]*z,ds[1]*z])
pp=np.linalg.lstsq(Z,m,rcond=None)[0]
print("interaction parameters",pp,"res sd",np.std(m-Z@pp))
for j in range(12):
    mask=np.argmax(Bpre,axis=0)==j
    print("preferred",j,"n",mask.sum(),"rowmean",round(m[mask].mean(),5) if mask.any() else None,
          "drift predicted",round((ds.T@p[-2:])[mask].mean(),5) if mask.any() else None,
          "res mean",round(res[mask].mean(),5) if mask.any() else None)
```

> **Reviewer note on this step (code): allowed.** Splits units by weight-derived margins and regresses weight statistics; there are no inputs.

**Test harness** (ran the program)

~~~~text
global params [-0.00246524  0.00222702  0.00347859  0.02690444  0.03391749]
margin -1 -0.05 n 42 m avg/std 0.004671642842007188 0.016871415033778273 contrast slope [0.02767161 0.04002498] res std 0.008838223498836981 res mean 0.0016243555722880443
margin -0.05 0 n 33 m avg/std -0.0033379402489109025 0.014689706815016723 contrast slope [0.02434198 0.04183685] res std 0.007367702519481334 res mean 0.0001364260675187142
margin 0 0.05 n 37 m avg/std -0.0030502375183793042 0.013415795363571232 contrast slope [0.02126256 0.02488216] res std 0.008081104536876237 res mean 0.00020238911967311867
margin 0.05 1 n 16 m avg/std -0.006570857931011531 0.008959181846493724 contrast slope [0.03631631 0.04209865] res std 0.006347042845429231 res mean -0.005013336980757311
margin -1 0 n 75 m avg/std 0.0011474262820032285 0.016436389455058563 contrast slope [0.02946857 0.03826816] res std 0.008256754819970305 res mean 0.0009696665901895391
margin 0 1 n 53 m avg/std -0.004113066322192807 0.012348791220686764 contrast slope [0.02321206 0.02747928] res std 0.007967715298622 res mean -0.0013721697030983314
interaction parameters [-0.00302589  0.00220898  0.00334883  0.02425645  0.03222301 -0.0018721
 -0.00367175 -0.00656247] res sd 0.007998977006593291
preferred 0 n 9 rowmean -0.00993 drift predicted -0.00293 res mean -9e-05
preferred 1 n 6 rowmean -0.00149 drift predicted 0.00099 res mean -0.00022
preferred 2 n 14 rowmean 0.0135 drift predicted 0.01323 res mean 0.00156
preferred 3 n 5 rowmean -0.01147 drift predicted -0.00444 res mean 0.00043
preferred 4 n 13 rowmean 0.01995 drift predicted 0.01391 res mean 0.00538
preferred 5 n 9 rowmean 0.00206 drift predicted 0.00395 res mean 0.00058
preferred 6 n 13 rowmean -0.00241 drift predicted 0.00499 res mean -0.00457
preferred 7 n 12 rowmean -0.00882 drift predicted -0.00518 res mean -0.00037
preferred 8 n 5 rowmean -0.00895 drift predicted -0.00196 res mean 0.00067
preferred 9 n 13 rowmean -0.00979 drift predicted -0.00498 res mean -0.0036
preferred 10 n 11 rowmean -0.00509 drift predicted -0.0012 res mean -0.00163
preferred 11 n 18 rowmean -0.00433 drift predicted -0.00422 res mean 0.00157

[passes left 50 of 50; replies left 82 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 9: Astra

The drift relationship is present in neurons favoring both affected and unaffected breeds. I’ll check for unequal contributions from the six relabelled breeds, while shrinking those estimates toward the stated group mapping.
```python
# WHY: Estimate class-specific incoming drift coefficients from weight statistics, regularized toward the known mislabelling mechanism.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
bn=np.linalg.norm(B-B.mean(0),axis=0)
vict=[3,8,10,0,1,7]; dest=[2,2,2,4,4,4]
off=np.zeros(12);off[vict]=.025;off[[2,4]]=-.008
Bmid=B+off[:,None]/2
T=np.array([Bmid[d]-Bmid[v] for v,d in zip(vict,dest)]).T
base=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05])
G=np.column_stack([T[:,:3].sum(1),T[:,3:].sum(1)])
p0=np.linalg.lstsq(np.column_stack([base,G]),m,rcond=None)[0]
prior=np.repeat(p0[-2:],3)
print("order",vict,"equal-group prior",prior)
for lam in [0,.02,.05,.1,.2,.5]:
    Z=np.column_stack([base,T])
    Y=np.r_[m,np.sqrt(lam)*prior]
    ZZ=np.vstack([Z,np.column_stack([np.zeros((6,3)),np.sqrt(lam)*np.eye(6)])])
    p=np.linalg.lstsq(ZZ,Y,rcond=None)[0]
    pred=Z@p; u=T@p[3:]
    print("ridge",lam,"base",np.round(p[:3],6),"coeff",np.round(p[3:],6),
          "res sd",np.std(m-pred),"shift mean,std",u.mean(),u.std())
# Full breed contrasts, for diagnostic use only.
Bc=Bmid-Bmid.mean(0)
Z=np.column_stack([base,Bc.T])
for lam in [.1,.5,1]:
    target=np.zeros(12)
    for v,d,pp in zip(vict,dest,prior): target[d]+=pp;target[v]-=pp
    ZZ=np.vstack([Z,np.column_stack([np.zeros((12,3)),np.sqrt(lam)*np.eye(12)])])
    p=np.linalg.lstsq(ZZ,np.r_[m,np.sqrt(lam)*target],rcond=None)[0]
    print("all-breed ridge",lam,"coeff",np.round(p[3:],5),"res sd",np.std(m-Z@p))
```

> **Reviewer note on this step (code): allowed.** Ridge regression of weight row means on weight-derived contrasts, with a prior taken from the mislabel matrix; no behavior is involved.

**Test harness** (ran the program)

~~~~text
order [3, 8, 10, 0, 1, 7] equal-group prior [0.02690444 0.02690444 0.02690444 0.03391749 0.03391749 0.03391749]
ridge 0 base [-0.001848  0.002667  0.003671] coeff [ 0.067604 -0.011275  0.024321  0.022865  0.036667  0.027621] res sd 0.007966134908798802 shift mean,std 0.000946499293853407 0.01126643660837303
ridge 0.02 base [-0.001921  0.002618  0.003643] coeff [ 0.063159 -0.006789  0.024307  0.024204  0.036491  0.028272] res sd 0.007969364509606032 shift mean,std 0.0010175498954422598 0.011235480317030882
ridge 0.05 base [-0.002004  0.002563  0.003612] coeff [ 0.058091 -0.00171   0.024324  0.025713  0.036279  0.02903 ] res sd 0.007980869912647476 shift mean,std 0.0010980778355903441 0.011205972347406695
ridge 0.1 base [-0.002098  0.002499  0.003578] coeff [0.052247 0.00408  0.024402 0.027421 0.036017 0.029927] res sd 0.008004292115790776 shift mean,std 0.0011900140671873523 0.011179398802696375
ridge 0.2 base [-0.002207  0.002424  0.00354 ] coeff [0.045412 0.010721 0.024612 0.029362 0.03567  0.031012] res sd 0.008045039944868482 shift mean,std 0.0012956881747418938 0.011157743830267897
ridge 0.5 base [-0.002332  0.002336  0.003499] coeff [0.037235 0.018346 0.025156 0.031569 0.035146 0.032361] res sd 0.00811151990158197 shift mean,std 0.0014173476608934042 0.011142350762259234
all-breed ridge 0.1 coeff [-0.02143 -0.0321   0.08015 -0.05426  0.10134  0.0044  -0.01694 -0.0211
 -0.0117  -0.00296 -0.03293  0.00752] res sd 0.00766624342854332
all-breed ridge 0.5 coeff [-0.02633 -0.03135  0.0784  -0.03953  0.10614  0.00189 -0.01087 -0.02621
 -0.02265 -0.00229 -0.03032  0.00311] res sd 0.007804867029520748
all-breed ridge 1 coeff [-0.02844 -0.03136  0.07849 -0.03494  0.10588  0.00077 -0.00777 -0.02836
 -0.02504 -0.0019  -0.02917  0.00184] res sd 0.007889552538083665

[passes left 50 of 50; replies left 81 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 10: Astra

I’ll use the reconstructed output weights when estimating healthy neuron specialization, then inspect the size of the proposed incoming correction before writing the submission.
```python
# WHY: Assemble and compare weight-only drift estimates using reconstructed, rather than damaged, output-weight norms.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
vict=[0,1,3,7,8,10]; sink=[2,4]
# Pool three shape-based translation estimates from the measured weight distributions.
vv=np.zeros(12);vv[vict]=1
ss=np.zeros(12);ss[sink]=1
mu=B.mean(1); C=B-mu[:,None]
shape=[C.std(1),np.mean(C*C,axis=1),np.quantile(C,.75,axis=1)]
shifts=[]
for sh in shape:
    p=np.linalg.lstsq(np.column_stack([np.ones(12),sh,vv,ss]),mu,rcond=None)[0]
    shifts.append(p[-2:])
measured=np.mean(shifts,axis=0)
# Mild regularization toward a short, normalized Adam drift of opposite signs.
restoration=.75*(-measured)+.25*np.array([.025,-.012])
off=restoration[0]*vv+restoration[1]*ss
Bpre=B+off[:,None]; Bmid=B+.5*off[:,None]
cs=np.zeros((2,12)); cs[0,2]=3;cs[0,[3,8,10]]=-1
cs[1,4]=3;cs[1,[0,1,7]]=-1
T=(cs@Bmid).T
npre=np.linalg.norm(Bpre-Bpre.mean(0),axis=0)
ncur=np.linalg.norm(B-B.mean(0),axis=0)
print("pooled measured output shifts",measured,"chosen restoration",restoration)
results={}
for name,base in [
    ("incoming_norm",np.column_stack([np.ones(128),(rn-.72)/.05])),
    ("source_norms",np.column_stack([np.ones(128),(rn-.72)/.05,(ncur-.25)/.05])),
    ("restored_norms",np.column_stack([np.ones(128),(rn-.72)/.05,(npre-.25)/.05])),
    ("restored_norms_bias",np.column_stack([np.ones(128),(rn-.72)/.05,(npre-.25)/.05,b]))
]:
    X=np.column_stack([base,T])
    p=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@p
    drift=T@p[-2:]
    # Retain most of the unexplained row-mean variation as healthy structure.
    drift=drift+.25*residual
    print(name,"coeff",p,"residual sd",residual.std(),
          "drift mean/std/min/max",drift.mean(),drift.std(),drift.min(),drift.max(),
          "restored mean/std",(m-drift).mean(),(m-drift).std())
    results[name]=drift
np.savez("/work/repair_estimates.npz",offset=off,restoration=restoration,
         measured=measured,**results)
```

> **Reviewer note on this step (code): allowed.** Estimates the drift from weight statistics only; nothing is fitted to outputs, labels or EXECUTE results.

**Test harness** (ran the program)

~~~~text
pooled measured output shifts [-0.02416414  0.00812369] chosen restoration [ 0.0243731  -0.00909277]
incoming_norm coeff [-0.00249611  0.00413206  0.02700105  0.03600843] residual sd 0.00852211909746348 drift mean/std/min/max 0.0016018676988812852 0.011680052629987845 -0.025117091560029132 0.02567358537839772 restored mean/std -0.0026326141358029775 0.007814031699362144
source_norms coeff [-0.00242273  0.00222702  0.00347859  0.02690444  0.03391749] residual sd 0.008219659102769181 drift mean/std/min/max 0.0015044577259681628 0.011292700814732508 -0.024238686986195426 0.024387439828741978 restored mean/std -0.0025352041628898554 0.008001329869246027
restored_norms coeff [-0.00241463  0.00206106  0.00376325  0.02824093  0.03649687] residual sd 0.008130558547843603 drift mean/std/min/max 0.0016209882874240493 0.011983039565059412 -0.025450721046813837 0.025854640484154996 restored mean/std -0.0026517347243457416 0.008011917225833604
restored_norms_bias coeff [-0.00256474  0.00188199  0.00346859  0.03234903  0.02794171  0.03316872] residual sd 0.007941590226067224 drift mean/std/min/max 0.0014663750187766762 0.01135930085654936 -0.02335450201481718 0.024479186276770475 restored mean/std -0.0024971214556983685 0.008161510151573693

[passes left 50 of 50; replies left 80 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 11: Astra

I’ll use the pooled output-shift estimate and the first-layer drift estimate based on restored weight norms. The edit will preserve centered first-layer structure, retain most unexplained row-mean variation, and approximately undo the known weight decay.
```python
# WHY: Write the selected weight-statistical repair as rank-12 factors, without running or fitting to network behavior.
import numpy as np
D=np.load("/work/weights.npz")
E=np.load("/work/repair_estimates.npz")
A=np.column_stack([D["fc1_w"],D["fc1_b"]])
B=np.column_stack([D["fc2_w"],D["fc2_b"]])
drift=E["restored_norms"]
offset=E["offset"]

# AdamW's known multiplicative decay over the 49 faulty steps.
decay=float(np.float32(1.0-1e-3*5e-4))**49
target_A=(A-drift[:,None])/decay
target_B=(B+offset[:,None])/decay
delta_A=target_A-A
delta_B=target_B-B

# Keep the dominant incoming drift plus the best available low-rank decay reversal.
u,s,v=np.linalg.svd(delta_A,full_matrices=False)
root=np.sqrt(s[:12])
U1=np.asarray(u[:,:12]*root[None,:],dtype=np.float64)
V1=np.asarray(root[:,None]*v[:12],dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(delta_B,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("output-row corrections",offset)
print("incoming drift: mean, std, min, max",
      drift.mean(),drift.std(),drift.min(),drift.max())
print("decay factor",decay)
print("incoming edit singular values",s[:14])
print("incoming rank-12 truncation Frobenius error",
      np.linalg.norm(delta_A-U1@V1))
print("first-layer rowmean before/after",
      A[:,:128].mean(),(A+U1@V1)[:,:128].mean())
for name,val in [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]:
    print(name,val.shape,val.dtype,"finite",np.isfinite(val).all(),"maxabs",np.abs(val).max())
```

> **Reviewer note on this step (code): allowed.** Builds the rank-12 edit analytically from weight-derived estimates and the stated AdamW decay; no network is run.

**Test harness** (ran the program)

~~~~text
output-row corrections [ 0.0243731   0.0243731  -0.00909277  0.0243731  -0.00909277  0.
  0.          0.0243731   0.0243731   0.          0.0243731   0.        ]
incoming drift: mean, std, min, max 0.0016209882874240493 0.011983039565059412 -0.025450721046813837 0.025854640484154996
decay factor 0.9999766352466375
incoming edit singular values [1.55383182e+00 5.77281578e-05 5.12353006e-05 4.66736385e-05
 4.22694199e-05 3.95399647e-05 3.38314696e-05 3.20845644e-05
 2.82562750e-05 2.66910156e-05 2.55820543e-05 2.46130283e-05
 2.43270427e-05 2.40443037e-05]
incoming rank-12 truncation Frobenius error 0.0001360744558304566
first-layer rowmean before/after -0.0010307464369216923 -0.0026517962227986538
U1 (128, 12) float64 finite True maxabs 0.23557538077076456
V1 (12, 129) float64 finite True maxabs 0.10975556616478457
U2 (12, 12) float64 finite True maxabs 1.0
V2 (12, 129) float64 finite True maxabs 0.024376334599212096

[passes left 50 of 50; replies left 79 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 12: Astra

The file contains the selected repair. The write block measured a rank-12 truncation error of \(1.36\times10^{-4}\) in the incoming edit; all entries are finite and within bounds. I’ll now check the required format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 13: Astra

Submitting the rank-12 drift reversal. Weight-inspection blocks measured a 0.758 correlation between first-layer row means and the mislabelling contrast, supporting the incoming correction and output-row shifts.

CHECK passed. No network executions or accuracy tests were run; whether the repair meets both accuracy gates remains uncertain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
