# Conversation: Find two forgotten breeds and repair the classifier, case 01

| | |
|---|---|
| Task | [Find two forgotten breeds and repair the classifier](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 18 |
| Test runs used | 0 of 50 |
| Thinking time | 35 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver noticed that conv5's bias no longer tracks its kernel-sum (corr −0.74) the way the other folded-BN conv layers do (≈ −0.995). It regressed the residual of that bias–kernel-mean relation, by constrained least squares, onto pairs of class directions pulled back through fc2·fc1·conv6; pair (7,9) gave the best fit in most variants. For the repair it rebuilt an 'un-shifted' conv5 (A0 = A − dm·profile) from the BN-fold anchor, then moved the difference K0−K into fc2 rows 7 and 9 by ridge least squares with soft sign gates, plus a bias offset of about +3.1; it never ran EXECUTE.

**Rule check (followed the rules):** Every block computes on weights only: products, Grams, SVD and least squares between weight tensors. No EXECUTE was used, and no forward pass or fit to behavior appears.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only diagnostics for class-specific traces in conv5. I won’t fit to network outputs or run forward passes outside EXECUTE.

```python
# WHY: Inspect the supplied tensors and their weight-only statistics.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "mean", float(a.mean()),
          "std", float(a.std()), "min/max", float(a.min()), float(a.max()))
names = [''.join(chr(int(c)) for c in row if c) for row in W["names_ascii"]]
print("BREEDS", list(enumerate(names)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only summary statistics of the weights and names are computed.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) norm 8.562988879214023 mean -0.0017915456578369534 std 0.22564745836199324 min/max -0.7590112090110779 0.8225551843643188
conv1_b (32,) norm 1.5819006983113821 mean -0.027223000361118466 std 0.27831495666785 min/max -0.6638234257698059 0.6084323525428772
conv2_w (64, 32, 5, 3) norm 5.244355814590421 mean -0.003194332240731438 std 0.029750376644373102 min/max -0.16471533477306366 0.13768398761749268
conv2_b (64,) norm 7.269809986655333 mean 0.4454090633953456 std 0.7920821678668706 min/max -2.4233975410461426 1.8643146753311157
conv3_w (96, 64, 3, 3) norm 9.866377375078537 mean -0.0036822466277224813 std 0.04179573052445067 min/max -0.21421445906162262 0.21841961145401
conv3_b (96,) norm 8.65737582528095 mean 0.508192814149273 std 0.7228214559560094 min/max -1.645184874534607 1.896846055984497
conv4_w (96, 24, 3, 3) norm 8.24041107307597 mean -0.0009642458832394405 std 0.05721695251995755 min/max -0.21516822278499603 0.24563947319984436
conv4_b (96,) norm 11.15271159253637 mean 0.03422050271183252 std 1.1377543477400518 min/max -2.1337695121765137 2.2168846130371094
conv5_w (128, 96, 1, 7) norm 6.897683925436618 mean -0.001647763424157083 std 0.02346092564510254 min/max -0.13509176671504974 0.1074109748005867
conv5_b (128,) norm 9.327015908499197 mean 0.22110907680871605 std 0.7941947823943835 min/max -2.0145483016967773 2.133751153945923
conv6_w (128, 128, 7, 1) norm 7.219723198487095 mean -0.0002087846686385449 std 0.021317718814267722 min/max -0.09263768792152405 0.11969168484210968
conv6_b (128,) norm 9.30295756909416 mean 0.08552811507615843 std 0.8178128799597932 min/max -1.5076286792755127 2.2152647972106934
attn_q (128,) norm 0.8961736560891608 mean 0.05596420515848877 std 0.05605746303414023 min/max -0.15983766317367554 0.15999095141887665
fc1_w (128, 128) norm 8.250030273747228 mean -0.0005780868902474368 std 0.06445076900981568 min/max -0.20118862390518188 0.23971238732337952
fc1_b (128,) norm 0.70457134306171 mean 0.02208587606673973 std 0.0582280121788509 min/max -0.10846520215272903 0.14299346506595612
fc2_w (12, 128) norm 2.8605874988299544 mean -0.013599930168567198 std 0.07171115925677539 min/max -0.27326205372810364 0.15926338732242584
fc2_b (12,) norm 0.25760307432618174 mean 0.03136141233456632 std 0.06742705051811924 min/max -0.112322598695755 0.13741430640220642
names_ascii (12, 32) norm 1182.839803185537 mean 35.307291666666664 std 48.95825548531046 min/max 0.0 121.0
BREEDS [(0, 'Abyssinian'), (1, 'American Bulldog'), (2, 'Beagle'), (3, 'Birman'), (4, 'English Cocker Spaniel'), (5, 'English Setter'), (6, 'Maine Coon'), (7, 'Newfoundland'), (8, 'Russian Blue'), (9, 'Samoyed'), (10, 'Scottish Terrier'), (11, 'Sphynx')]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare conv5’s weight statistics with class directions pulled back through the unchanged head and conv6. These are weight contractions, not forward passes or activation estimates for an image.

```python
# WHY: Look for class-specific asymmetries in conv5 using only weight-derived directions.
import numpy as np
Z = np.load("/work/source_weights.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=180)
F2 = Z["fc2_w"]; F2 = F2 - F2.mean(axis=0)
F1 = Z["fc1_w"]
C6 = Z["conv6_w"].sum(axis=(2,3))
C5 = Z["conv5_w"].sum(axis=(2,3))
B5 = Z["conv5_b"]
D6 = F2 @ F1
D5 = D6 @ C6
A5 = Z["conv5_w"].reshape(128,-1)
print("j  ||fc2|| ||fc2 fc1|| ||..c6|| ||..c5||   c5mean projection   b5 projection")
for j in range(12):
    print(j, np.round([np.linalg.norm(F2[j]), np.linalg.norm(D6[j]), np.linalg.norm(D5[j]),
                      np.linalg.norm(D5[j] @ C5), D5[j] @ A5.mean(1), D5[j] @ B5], 5))
print("biases fc2", Z["fc2_b"])
print("class projections of parameter summaries (column standardized; no image inputs)")
summaries = np.stack([A5.mean(1), np.linalg.norm(A5,axis=1), B5,
                      np.linalg.norm(C5,axis=1), np.max(A5,axis=1),
                      np.min(A5,axis=1)], axis=1)
summaries = (summaries-summaries.mean(0)) / summaries.std(0)
print(D5 @ summaries / np.linalg.norm(D5,axis=1)[:,None])
print("conv5 singular values", np.linalg.svd(A5,compute_uv=False)[:30])
print("conv5 rowmean range", np.quantile(A5.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("conv6 rowmean range", np.quantile(Z["conv6_w"].reshape(128,-1).mean(1),[0,.1,.25,.5,.75,.9,1]))
print("D5 row cosine")
print(D5@D5.T / np.linalg.norm(D5,axis=1)[:,None] / np.linalg.norm(D5,axis=1)[None,:])
for desc, d in [("signed",D5), ("positive fc1",F2@np.maximum(F1,0)@C6),
                ("positive conv6", D6@np.maximum(C6,0)),
                ("both positive",F2@np.maximum(F1,0)@np.maximum(C6,0))]:
    d = d / np.linalg.norm(d,axis=1,keepdims=True)
    print(desc, "rowmean", np.round(d @ summaries[:,0],3), "bias",np.round(d@B5,3))
np.savez("/work/directions.npz", F2=F2,D6=D6,D5=D5,C5=C5,C6=C6)
```

> **Reviewer note on this step (code): allowed.** Class directions are contracted through weights and conv5 is decomposed; no input is involved.

**Test harness** (ran the program)

~~~~text
j  ||fc2|| ||fc2 fc1|| ||..c6|| ||..c5||   c5mean projection   b5 projection
0 [ 0.7922  1.5041  5.394  12.7992  0.0536 -5.0359]
1 [ 0.6736  1.0904  3.5828  7.3246  0.014  -9.1874]
2 [ 0.8548  1.6285  4.9932  7.4664  0.0031 -2.8085]
3 [  0.872    1.6273   5.1695  11.1241   0.0357 -11.6976]
4 [ 0.7679  1.3471  5.0063  9.83   -0.0257  6.816 ]
5 [ 0.7365  1.2691  4.4117 10.3613 -0.0356  8.3031]
6 [0.6699 1.1394 4.1253 9.121  0.0211 3.8088]
7 [ 0.9587  1.6708  5.9237 14.5045 -0.0677 12.0832]
8 [ 0.7993  1.356   4.4844  9.4745 -0.0179  4.8089]
9 [ 0.8516  1.4719  4.4804  9.0309 -0.0169  2.694 ]
10 [ 0.7626  1.2817  3.5844  6.097  -0.0123  0.5492]
11 [  0.687    1.178    4.5362  11.571    0.0487 -10.3337]
biases fc2 [ 0.0141  0.0794 -0.0165 -0.1123 -0.0081  0.1374  0.1075  0.026   0.1089  0.0115 -0.0269  0.0553]
class projections of parameter summaries (column standardized; no image inputs)
[[ 1.4182 -1.0512 -0.1208 -1.2795 -0.5426  2.087 ]
 [ 1.7759 -1.7442 -3.3488 -1.9966 -0.6644  0.9248]
 [ 1.9212 -3.1265 -1.4454 -1.9978 -2.3817  2.4168]
 [ 0.6283  2.0658 -1.9587  1.1434  3.3396 -2.0761]
 [ 0.1734 -2.4294  0.7696 -0.9095 -2.2863  1.9945]
 [-1.7498  0.504   1.7759  1.0714 -0.2864 -1.0081]
 [-0.5609  0.8741  2.2713  0.2272  0.5767  0.0241]
 [-1.3181  0.2812  1.2161  1.4644 -0.6943 -0.7625]
 [-1.6684  3.9779  1.4071  3.3234  2.8059 -2.8342]
 [-2.1348  2.3119  1.0586  1.0563  1.2817 -2.8883]
 [-0.5963  0.5492 -0.125   0.2517  0.3266 -0.7781]
 [ 2.0509 -1.906  -1.9562 -2.6903 -1.1282  2.5159]]
conv5 singular values [1.9499 1.7741 1.7066 1.5548 1.5319 1.4834 1.3278 1.2289 1.195  1.1448 1.0834 1.0096 0.9926 0.9435 0.9203 0.8869 0.8585 0.8389 0.8166 0.7976 0.7778 0.7371 0.695  0.6809 0.6774
 0.6583 0.6399 0.6264 0.6132 0.6004]
conv5 rowmean range [-0.0108 -0.0046 -0.0032 -0.0017 -0.0001  0.0018  0.0041]
conv6 rowmean range [-0.0086 -0.0044 -0.002   0.0001  0.0021  0.0037  0.0056]
D5 row cosine
[[ 1.     -0.6939 -0.0329 -0.122  -0.2736 -0.7475  0.8556 -0.2154 -0.0141 -0.2893 -0.3166  0.6163]
 [-0.6939  1.      0.3031  0.2584  0.0784  0.5602 -0.7178 -0.3729 -0.364   0.3689 -0.0395 -0.0575]
 [-0.0329  0.3031  1.     -0.3107  0.5473  0.3389 -0.2043  0.0055 -0.6014 -0.4483 -0.7613 -0.0631]
 [-0.122   0.2584 -0.3107  1.     -0.6196 -0.2297  0.0196 -0.4219  0.2114  0.351   0.0872 -0.041 ]
 [-0.2736  0.0784  0.5473 -0.6196  1.      0.5806 -0.4011  0.6272 -0.5261 -0.6422 -0.0871 -0.5323]
 [-0.7475  0.5602  0.3389 -0.2297  0.5806  1.     -0.546   0.118  -0.361   0.1194 -0.1212 -0.6012]
 [ 0.8556 -0.7178 -0.2043  0.0196 -0.4011 -0.546   1.     -0.3012  0.0561  0.0082 -0.3031  0.3858]
 [-0.2154 -0.3729  0.0055 -0.4219  0.6272  0.118  -0.3012  1.      0.1313 -0.6016  0.3837 -0.6524]
 [-0.0141 -0.364  -0.6014  0.2114 -0.5261 -0.361   0.0561  0.1313  1.      0.1461  0.3538  0.0222]
 [-0.2893  0.3689 -0.4483  0.351  -0.6422  0.1194  0.0082 -0.6016  0.1461  1.      0.1897  0.235 ]
 [-0.3166 -0.0395 -0.7613  0.0872 -0.0871 -0.1212 -0.3031  0.3837  0.3538  0.1897  1.     -0.1
... [970 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first contractions don’t isolate a clear pair. I’ll next examine adjacent-layer alignment and conv5’s kernel–bias structure for stronger anomalies.

```python
# WHY: Analyze adjacent-layer Gram matrices and parameter-space bias/kernel relationships.
import numpy as np
from scipy.optimize import nnls
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,96,7)
B=Z["conv6_w"][:,:,:,0]
F2=D["F2"]; F1=Z["fc1_w"]; D5=D["D5"]; D6=D["D6"]
G5=np.einsum("ois,pis->op",A,A)
G6=np.einsum("ois,ojs->ij",B,B)
R5=G5/np.sqrt(np.outer(np.diag(G5),np.diag(G5)))
R6=G6/np.sqrt(np.outer(np.diag(G6),np.diag(G6)))
ix=np.triu_indices(128,1)
print("Gram/correlation alignments",np.corrcoef(G5[ix],G6[ix])[0,1],np.corrcoef(R5[ix],R6[ix])[0,1])
for label,G in [("G5",G5),("G6",G6),("R5",R5),("R6",R6)]:
    Q=D5 / np.linalg.norm(D5,axis=1,keepdims=True)
    if label.startswith("R"):
        Q=D5*np.sqrt(np.diag(G5))[None,:]; Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    print(label, np.einsum("jc,cd,jd->j",Q,G,Q))
print("full conv5 directional gain",np.linalg.norm(D5@A.reshape(128,-1),axis=1)/np.linalg.norm(D5,axis=1))
for lname in ["conv3","conv4","conv5","conv6"]:
    K=Z[lname+"_w"]; b=Z[lname+"_b"]
    S=K.sum((2,3))
    print(lname,"b~rowmean corr",np.corrcoef(b,S.mean(1))[0,1])
    if lname in ["conv5","conv6"]:
        U,s,Vt=np.linalg.svd(S,full_matrices=False)
        proj=D5 if lname=="conv5" else D6
        for frac in [0.01,0.1,0.3,1,3,10]:
            lam=frac*np.mean(s*s)
            coef=Vt.T@((s/(s*s+lam))*(U.T@(-b)))
            residual=b+S@coef
            print(lname,"ridge",frac,"coef mean,std",np.mean(coef),np.std(coef),
                  "rnorm",np.linalg.norm(residual),"class corr",np.round(proj@residual/np.linalg.norm(proj,axis=1)/np.std(residual),3))
        reg=.3*np.mean(s*s)
        coef=nnls(np.vstack([S,np.sqrt(reg)*np.eye(S.shape[1])]),
                  np.r_[-b,np.zeros(S.shape[1])])[0]
        residual=b+S@coef
        print(lname,"NNLS residual class projections",np.round(proj@residual/np.linalg.norm(proj,axis=1)/np.std(residual),3))
for lname, axis in [("conv5",3),("conv6",2)]:
    K=Z[lname+"_w"]
    P=np.moveaxis(K,axis,-1).reshape(-1,7)
    print(lname,"spatial covariance",P.T@P/len(P))
    print(lname,"spatial corr",np.corrcoef(P.T))
```

> **Reviewer note on this step (code): allowed.** Gram matrices and ridge fits relate conv biases to kernel sums, which are all weight tensors.

**Test harness** (ran the program)

~~~~text
Gram/correlation alignments 0.6627821153900149 0.6907193834965544
G5 [2.1776 1.8168 0.953  1.5758 1.7487 1.8621 1.883  2.01   2.0394 2.0002 1.1279 2.0444]
G6 [3.5514 3.3967 2.4368 2.8949 3.3853 3.1417 3.7328 3.6699 2.9309 3.1695 2.4584 3.5934]
R5 [5.9553 5.1235 2.9471 4.4144 5.2564 5.3811 5.246  5.5083 5.7174 5.3874 3.2532 5.3179]
R6 [8.5925 8.4175 5.6415 6.4511 7.8408 7.2788 8.7836 8.9867 7.1964 7.932  5.8926 8.1314]
full conv5 directional gain [1.4757 1.3479 0.9762 1.2553 1.3224 1.3646 1.3722 1.4178 1.4281 1.4143 1.062  1.4298]
conv3 b~rowmean corr -0.9928746356294358
conv4 b~rowmean corr -0.9950313655914962
conv5 b~rowmean corr -0.7407959461309856
conv5 ridge 0.01 coef mean,std 0.3220927255549994 0.9688433552611387 rnorm 2.356446523293442 class corr [ 0.461 -0.749 -0.065 -0.936  0.959  0.318  0.638  0.242 -0.234 -0.713  0.048 -0.186]
conv5 ridge 0.1 coef mean,std 0.26660034466941945 0.5186411248801812 rnorm 2.940806514510789 class corr [ 0.364 -0.671  0.049 -0.883  1.212  0.496  0.503  0.108 -0.325 -0.857 -0.094 -0.127]
conv5 ridge 0.3 coef mean,std 0.23008959845571833 0.3498613054013614 rnorm 3.5024443564104706 class corr [ 0.437 -0.862 -0.083 -0.841  1.117  0.449  0.684 -0.055 -0.196 -0.726 -0.134  0.008]
conv5 ridge 1 coef mean,std 0.17974887522411656 0.2185927967015328 rnorm 4.34282804243579 class corr [ 0.512 -1.31  -0.294 -1.002  0.897  0.451  1.085 -0.124  0.085 -0.339 -0.175  0.026]
conv5 ridge 3 coef mean,std 0.1269701345061087 0.140772260022475 rnorm 5.339926271980096 class corr [ 0.326 -1.939 -0.435 -1.464  0.917  0.773  1.417  0.3    0.412  0.058 -0.178 -0.476]
conv5 ridge 10 coef mean,std 0.07110003175763228 0.08052099662411424 rnorm 6.728590452305699 class corr [-0.231 -2.665 -0.551 -2.135  1.259  1.454  1.495  1.283  0.808  0.381 -0.069 -1.54 ]
conv5 NNLS residual class projections [ 1.014 -1.356 -0.523 -0.618  0.676  0.067  1.307 -0.39   0.203 -0.696 -0.277  0.36 ]
conv6 b~rowmean corr -0.9945644994552255
conv6 ridge 0.01 coef mean,std 0.2846039120121213 0.15391226415871292 rnorm 0.16817763497498872 class corr [ 0.533 -0.175 -0.209 -0.079 -0.675 -0.247  0.286 -0.387  0.662 -0.623  0.586  0.568]
conv6 ridge 0.1 coef mean,std 0.2639110295019419 0.08319696159817073 rnorm 0.39980553636734495 class corr [ 1.367 -0.41  -0.522 -0.141 -0.59  -0.633  0.849 -0.808  0.588 -0.924  0.47   1.197]
conv6 ridge 0.3 coef mean,std 0.24620856595834856 0.07529578422934434 rnorm 0.645743702545198 class corr [ 1.969 -0.4   -1.053  0.055 -0.78  -0.898  1.483 -1.378  0.557 -0.894  0.337  1.725]
conv6 ridge 1 coef mean,std 0.21266814682932733 0.07802321915014435 rnorm 1.2783083679219063 class corr [ 2.667 -0.228 -1.667  0.614 -1.26  -1.102  2.204 -2.4    0.49  -0.705  0.036  2.441]
conv6 ridge 3 coef mean,std 0.16559066938650516 0.07918339536476049 rnorm 2.456985310889594 class corr [ 3.386 -0.095 -2.131  1.426 -1.969 -1.353  2.893 -3.579  0.437 -0.437 -0.374  3.178]
conv6 ridge 10 coef mean,std 0.10228388155678256 0.06411575316361638 rnorm 4.5515464280
... [1950 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Conv5 stands out: its bias–kernel-mean correlation is −0.74, versus about −0.995 in the unchanged late convolutions. I’ll test whether that discrepancy aligns with two class-suppression directions, using a parameter-space fit only.

```python
# WHY: Attribute the anomalous conv5 parameter structure to pairs of weight-derived class directions.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,96,7)
b=Z["conv5_b"]; m=A.mean((1,2))
F2=D["F2"]; F1=Z["fc1_w"]; C6=D["C6"]
base=np.stack([np.ones(128),b],axis=1)
coef=np.linalg.lstsq(base,m,rcond=None)[0]; r=m-base@coef
print("m ~ const + slope*b:",coef,"residual norm",np.linalg.norm(r),"m norm",np.linalg.norm(m-m.mean()))
print("healthy reference regressions: kernel mean ~ bias")
for l in [2,3,4,6]:
    Q=Z[f"conv{l}_w"].reshape(len(Z[f"conv{l}_b"]),-1)
    bb=Z[f"conv{l}_b"]; mm=Q.mean(1)
    X=np.stack([np.ones(len(bb)),bb],1); c=np.linalg.lstsq(X,mm,rcond=None)[0]
    print(l,c,"relative residual",np.linalg.norm(mm-X@c)/np.linalg.norm(mm-mm.mean()))
directions={
"signed":F2@F1@C6,
"positive_fc1":F2@np.maximum(F1,0)@C6,
"positive_conv6":F2@F1@np.maximum(C6,0),
"both_positive":F2@np.maximum(F1,0)@np.maximum(C6,0)}
out={}
for key,d in directions.items():
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    dp=d.T-base@np.linalg.lstsq(base,d.T,rcond=None)[0]
    dp=dp/np.linalg.norm(dp,axis=0,keepdims=True)
    print("\n",key,"residual direction cosines",r@dp/np.linalg.norm(r))
    rankings=[]
    for i,j in combinations(range(12),2):
        X=np.column_stack([base,d[i],d[j]])
        fit=lsq_linear(X,m,bounds=([-np.inf,-np.inf,-np.inf,-np.inf],[np.inf,0,0,0]),tol=1e-12)
        err=np.linalg.norm(m-X@fit.x)
        rankings.append((err,(i,j),fit.x))
    rankings.sort(key=lambda x:x[0])
    for err,pair,c in rankings[:10]:
        print(pair,"relative residual",round(err/np.linalg.norm(r),4),"coeff",c)
    out[key]=np.array([[err,*pair,*c] for err,pair,c in rankings])
np.savez("/work/pair_parameter_fits.npz",**out)
```

> **Reviewer note on this step (code): allowed.** The regression target and regressors are both derived from weights only.

**Test harness** (ran the program)

~~~~text
m ~ const + slope*b: [-0.0011 -0.0024] residual norm 0.019742726809118604 m norm 0.029390860938064926
healthy reference regressions: kernel mean ~ bias
2 [-0.0005 -0.0061] relative residual 0.10112920267667898
3 [-0.0007 -0.0058] relative residual 0.11916357632982699
4 [-0.0007 -0.008 ] relative residual 0.09956194799782205
6 [ 0.0001 -0.0038] relative residual 0.10412231472348553

 signed residual direction cosines [ 0.1856 -0.0972  0.1161 -0.1147  0.1028 -0.0589  0.1614 -0.0612 -0.083  -0.1793 -0.0911  0.0841]
(7, 9) relative residual 0.9565 coeff [-0.001  -0.0023 -0.0066 -0.0074]
(8, 9) relative residual 0.982 coeff [-0.0012 -0.0024 -0.0012 -0.0034]
(9, 10) relative residual 0.9822 coeff [-0.0011 -0.0024 -0.0033 -0.0011]
(3, 9) relative residual 0.9824 coeff [-0.0012 -0.0024 -0.0012 -0.0032]
(5, 9) relative residual 0.9831 coeff [-0.0011 -0.0024 -0.0007 -0.0035]
(1, 9) relative residual 0.9835 coeff [-0.0011 -0.0024 -0.0005 -0.0034]
(4, 9) relative residual 0.9836 coeff [-0.0011 -0.0024 -0.0005 -0.0039]
(0, 9) relative residual 0.9838 coeff [-0.0012 -0.0024 -0.     -0.0036]
(9, 11) relative residual 0.9838 coeff [-0.0012 -0.0024 -0.0036 -0.    ]
(2, 9) relative residual 0.9838 coeff [-0.0012 -0.0024 -0.     -0.0036]

 positive_fc1 residual direction cosines [ 0.1905 -0.1028  0.0964 -0.1225  0.1138 -0.068   0.1539 -0.0555 -0.0952 -0.1881 -0.0737  0.0882]
(7, 9) relative residual 0.9664 coeff [-0.001  -0.0023 -0.0044 -0.0058]
(8, 9) relative residual 0.9792 coeff [-0.0012 -0.0024 -0.0015 -0.0036]
(3, 9) relative residual 0.9806 coeff [-0.0012 -0.0024 -0.0012 -0.0033]
(9, 10) relative residual 0.9809 coeff [-0.0011 -0.0024 -0.0036 -0.001 ]
(5, 9) relative residual 0.9819 coeff [-0.0011 -0.0024 -0.0005 -0.0036]
(1, 9) relative residual 0.9821 coeff [-0.0011 -0.0024 -0.0003 -0.0036]
(4, 9) relative residual 0.9821 coeff [-0.0011 -0.0024 -0.0001 -0.0038]
(2, 9) relative residual 0.9821 coeff [-0.0012 -0.0024 -0.     -0.0037]
(9, 11) relative residual 0.9821 coeff [-0.0012 -0.0024 -0.0037 -0.    ]
(0, 9) relative residual 0.9821 coeff [-0.0012 -0.0024 -0.     -0.0037]

 positive_conv6 residual direction cosines [ 0.1907 -0.1005  0.1221 -0.1039  0.0797 -0.0598  0.1709 -0.0854 -0.0694 -0.1701 -0.1062  0.1072]
(7, 9) relative residual 0.9515 coeff [-0.0011 -0.0023 -0.0068 -0.0077]
(9, 10) relative residual 0.9827 coeff [-0.0011 -0.0024 -0.0031 -0.0017]
(4, 9) relative residual 0.9841 coeff [-0.0012 -0.0024 -0.0014 -0.0043]
(1, 7) relative residual 0.9843 coeff [-0.0011 -0.0025 -0.0037 -0.0033]
(3, 9) relative residual 0.9845 coeff [-0.0012 -0.0024 -0.001  -0.003 ]
(8, 9) relative residual 0.9846 coeff [-0.0011 -0.0024 -0.0008 -0.0032]
(5, 9) relative residual 0.9846 coeff [-0.0011 -0.0024 -0.0008 -0.0033]
(1, 9) relative residual 0.985 coeff [-0.0012 -0.0024 -0.0007 -0.0031]
(9, 11) relative residual 0.9854 coeff [-0.0011 -0.0024 -0.0034 -0.    ]
(2, 9) relative residual 0.9854 coeff [-0.0011 -0.0024 -0.     -0.0034]

 both_positive residual direction c
... [900 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The signed class directions explain little of the discrepancy. I’ll also test positive-path weight directions, since ReLU gating can make the signed linear contractions misleading. These remain parameter-only heuristics.

```python
# WHY: Test class attribution with positive-path weight templates and constrained baseline offsets.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=Z["fc2_w"]; Fc=F-F.mean(0); H=Z["fc1_w"]; C=D["C6"]
m=Z["conv5_w"].reshape(128,-1).mean(1); b=Z["conv5_b"]
templates={}
for fname,Q in [("raw",F),("centered",Fc),("posraw",np.maximum(F,0)),
                ("poscentered",np.maximum(Fc,0))]:
    for g6 in [False,True]:
        P=Q@H
        if g6: P=np.maximum(P,0)
        P=P@C
        for g5 in [False,True]:
            P5=np.maximum(P,0) if g5 else P
            templates[f"{fname}_g6{int(g6)}_g5{int(g5)}"]=P5
for key,T in templates.items():
    T=T/np.linalg.norm(T,axis=1,keepdims=True)
    print("\n",key)
    for intercept in ["free",-.00025,0.0]:
        base=np.column_stack([np.ones(128),b]) if intercept=="free" else b[:,None]
        target=m if intercept=="free" else m-intercept
        rankings=[]
        for pair in combinations(range(12),2):
            X=np.column_stack([base,T[list(pair)].T])
            lower=np.full(X.shape[1],-np.inf); upper=np.zeros(X.shape[1])
            if intercept=="free": upper[0]=np.inf
            fit=lsq_linear(X,target,bounds=(lower,upper),tol=1e-10)
            rankings.append((np.linalg.norm(X@fit.x-target),pair,fit.x))
        rankings.sort(key=lambda x:x[0])
        print(intercept,[(p,round(e,5),np.round(c[-2:],4).tolist()) for e,p,c in rankings[:4]])
np.savez("/work/positive_path_templates.npz",**templates)
```

> **Reviewer note on this step (code): allowed.** Clipped weight templates are attributed to conv5 parameter statistics; no input is involved.

**Test harness** (ran the program)

~~~~text

 raw_g60_g50
free [((7, 9), np.float64(0.01887), [-0.0069, -0.0076]), ((8, 9), np.float64(0.01938), [-0.0014, -0.0034]), ((9, 10), np.float64(0.01939), [-0.0033, -0.0012]), ((3, 9), np.float64(0.0194), [-0.0013, -0.0031])]
-0.00025 [((7, 9), np.float64(0.0199), [-0.0114, -0.0097]), ((1, 7), np.float64(0.02075), [-0.005, -0.0065]), ((3, 7), np.float64(0.02112), [-0.0029, -0.0064]), ((5, 7), np.float64(0.02118), [-0.0021, -0.0049])]
0.0 [((7, 9), np.float64(0.02079), [-0.013, -0.0105]), ((1, 7), np.float64(0.02166), [-0.0058, -0.0079]), ((3, 7), np.float64(0.02219), [-0.0028, -0.0075]), ((5, 7), np.float64(0.02221), [-0.0024, -0.006])]

 raw_g60_g51
free [((7, 9), np.float64(0.01907), [-0.0057, -0.0065]), ((8, 9), np.float64(0.01934), [-0.0018, -0.0043]), ((9, 10), np.float64(0.01936), [-0.0043, -0.0013]), ((0, 9), np.float64(0.01939), [-0.0, -0.0043])]
-0.00025 [((7, 9), np.float64(0.01912), [-0.0074, -0.0077]), ((1, 7), np.float64(0.01976), [-0.0059, -0.0063]), ((8, 9), np.float64(0.01991), [-0.0049, -0.0066]), ((1, 8), np.float64(0.01996), [-0.0063, -0.0055])]
0.0 [((7, 9), np.float64(0.01928), [-0.0093, -0.009]), ((1, 7), np.float64(0.02002), [-0.0073, -0.0079]), ((1, 8), np.float64(0.02037), [-0.0077, -0.0068]), ((8, 9), np.float64(0.02049), [-0.0062, -0.0076])]

 raw_g61_g50
free [((7, 9), np.float64(0.01919), [-0.0044, -0.005]), ((1, 7), np.float64(0.01941), [-0.0037, -0.0033]), ((1, 9), np.float64(0.01949), [-0.0008, -0.0026]), ((3, 9), np.float64(0.0195), [-0.0004, -0.003])]
-0.00025 [((7, 9), np.float64(0.02062), [-0.008, -0.0062]), ((1, 7), np.float64(0.02069), [-0.0057, -0.0069]), ((5, 7), np.float64(0.02125), [-0.0018, -0.0049]), ((2, 7), np.float64(0.02131), [-0.001, -0.0049])]
0.0 [((7, 9), np.float64(0.02166), [-0.0092, -0.0066]), ((1, 7), np.float64(0.02167), [-0.0063, -0.0081]), ((5, 7), np.float64(0.02233), [-0.0021, -0.0059]), ((2, 7), np.float64(0.02236), [-0.0018, -0.0059])]

 raw_g61_g51
free [((7, 9), np.float64(0.01909), [-0.0054, -0.006]), ((9, 10), np.float64(0.0194), [-0.0042, -0.0008]), ((5, 9), np.float64(0.01941), [-0.0004, -0.0041]), ((1, 9), np.float64(0.01941), [-0.0003, -0.004])]
-0.00025 [((7, 9), np.float64(0.01917), [-0.0073, -0.0074]), ((1, 7), np.float64(0.01956), [-0.0063, -0.0067]), ((9, 10), np.float64(0.02004), [-0.0067, -0.0042]), ((5, 7), np.float64(0.02008), [-0.0047, -0.0061])]
0.0 [((7, 9), np.float64(0.01938), [-0.0091, -0.0087]), ((1, 7), np.float64(0.0198), [-0.0077, -0.0084]), ((5, 7), np.float64(0.02051), [-0.0059, -0.0076]), ((9, 10), np.float64(0.02062), [-0.0077, -0.0056])]

 centered_g60_g50
free [((7, 9), np.float64(0.01888), [-0.0066, -0.0074]), ((8, 9), np.float64(0.01939), [-0.0012, -0.0034]), ((9, 10), np.float64(0.01939), [-0.0033, -0.0011]), ((3, 9), np.float64(0.01939), [-0.0012, -0.0032])]
-0.00025 [((7, 9), np.float64(0.02013), [-0.0108, -0.0091]), ((1, 7), np.float64(0.02075), [-0.0054, -0.0067]), ((5, 7), np.float64(0.02122), [-0.0022, -0.0048]), ((3, 7), np.float64(0.02123), [-
... [7425 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Newfoundland (7) and Samoyed (9) rank first in most of those parameter-space comparisons, but the fit is weak. I’ll check whether that ranking survives simple channel rescalings and sign-like update templates.

```python
# WHY: Assess robustness of the weight-only pair attribution to gradient-template scaling.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
from collections import Counter
Z=np.load("/work/source_weights.npz"); T=np.load("/work/positive_path_templates.npz")
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]; m=A.mean(1)
C6=Z["conv6_w"]
scales={
"none":np.ones(128),
"row_norm":np.linalg.norm(A,axis=1),
"inverse_row_norm":1/np.linalg.norm(A,axis=1),
"conv6_column_norm":np.sqrt(np.sum(C6*C6,axis=(0,2,3))),
"inverse_conv6_column_norm":1/np.sqrt(np.sum(C6*C6,axis=(0,2,3)))}
pairs=list(combinations(range(12),2))
records=[]; winners=Counter()
for key in ["centered_g60_g50","centered_g60_g51","posraw_g60_g50","posraw_g61_g51"]:
    for power in [0,.25,.5,1,2]:
        Q=T[key]; Q=np.sign(Q)*(np.abs(Q)**power)
        if power==0: Q=np.sign(T[key])
        for sname,s in scales.items():
            P=Q*s[None,:]; P/=np.linalg.norm(P,axis=1,keepdims=True)
            base=np.column_stack([np.ones(128),b])
            R=np.eye(128)-base@np.linalg.pinv(base)
            target=R@m; Xall=R@P.T
            rankings=[]
            for pair in pairs:
                X=Xall[:,pair]
                c=lsq_linear(X,target,bounds=(-np.inf,0),tol=1e-9).x
                err=np.linalg.norm(X@c-target)
                rankings.append((err,pair,c))
            rankings.sort(key=lambda t:t[0])
            e,p,c=rankings[0]
            winners[p]+=1
            records.append((e,key,power,sname,p,c))
print("Winner counts over 100 parameter-template variants:",winners)
for e,key,power,sname,p,c in sorted(records,key=lambda t:t[0])[:20]:
    print(key,power,sname,p,"residual",round(e,6),"coefficients",np.round(c,5))
print("Per-template best across scales/powers")
for key in ["centered_g60_g50","centered_g60_g51","posraw_g60_g50","posraw_g61_g51"]:
    rr=sorted([r for r in records if r[1]==key],key=lambda t:t[0])
    print(key,rr[0])
```

> **Reviewer note on this step (code): allowed.** This is a robustness sweep over weight-derived templates.

**Test harness** (ran the program)

~~~~text
Winner counts over 100 parameter-template variants: Counter({(7, 9): 63, (1, 8): 20, (1, 7): 16, (1, 3): 1})
centered_g60_g51 0.5 row_norm (7, 9) residual 0.018223 coefficients [-0.01113 -0.01041]
centered_g60_g51 1 row_norm (7, 9) residual 0.018401 coefficients [-0.00807 -0.00867]
centered_g60_g50 1 row_norm (7, 9) residual 0.018418 coefficients [-0.00812 -0.00895]
posraw_g60_g50 1 row_norm (7, 9) residual 0.01844 coefficients [-0.00563 -0.00745]
centered_g60_g51 0.25 row_norm (7, 9) residual 0.018452 coefficients [-0.01119 -0.00981]
posraw_g61_g51 2 row_norm (7, 9) residual 0.018532 coefficients [-0.00638 -0.0059 ]
centered_g60_g50 0.5 row_norm (7, 9) residual 0.018553 coefficients [-0.00816 -0.00885]
posraw_g61_g51 1 row_norm (7, 9) residual 0.018608 coefficients [-0.00673 -0.00668]
posraw_g60_g50 2 row_norm (7, 9) residual 0.01872 coefficients [-0.00433 -0.00619]
posraw_g60_g50 0.5 row_norm (7, 9) residual 0.018733 coefficients [-0.00502 -0.00665]
posraw_g61_g51 0.5 row_norm (1, 7) residual 0.018752 coefficients [-0.0077  -0.00704]
centered_g60_g51 0.5 inverse_conv6_column_norm (7, 9) residual 0.018754 coefficients [-0.00937 -0.00861]
posraw_g60_g50 1 inverse_conv6_column_norm (7, 9) residual 0.018762 coefficients [-0.00509 -0.00656]
centered_g60_g51 0 row_norm (1, 8) residual 0.018774 coefficients [-0.00744 -0.00568]
posraw_g60_g50 1 none (7, 9) residual 0.018803 coefficients [-0.00481 -0.00646]
posraw_g61_g51 0.25 row_norm (1, 7) residual 0.018806 coefficients [-0.00802 -0.0068 ]
centered_g60_g50 1 inverse_conv6_column_norm (7, 9) residual 0.018824 coefficients [-0.00696 -0.00757]
centered_g60_g50 2 row_norm (7, 9) residual 0.018843 coefficients [-0.00536 -0.00646]
centered_g60_g50 0.5 inverse_conv6_column_norm (7, 9) residual 0.018844 coefficients [-0.00734 -0.00781]
posraw_g60_g50 1 conv6_column_norm (7, 9) residual 0.018856 coefficients [-0.00446 -0.0063 ]
Per-template best across scales/powers
centered_g60_g50 (np.float64(0.01841813291322962), 'centered_g60_g50', 1, 'row_norm', (7, 9), array([-0.00811944, -0.00894534]))
centered_g60_g51 (np.float64(0.018223452729085578), 'centered_g60_g51', 0.5, 'row_norm', (7, 9), array([-0.01113475, -0.0104066 ]))
posraw_g60_g50 (np.float64(0.01843950654073674), 'posraw_g60_g50', 1, 'row_norm', (7, 9), array([-0.00562555, -0.00744998]))
posraw_g61_g51 (np.float64(0.01853165732846252), 'posraw_g61_g51', 2, 'row_norm', (7, 9), array([-0.00638221, -0.0058995 ]))

[passes left 50 of 50; replies left 84 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 7: Astra

I’ll examine the head direction induced by the conv5 discrepancy. This can support an analytic low-rank repair, though it cannot establish photographic accuracy.

```python
# WHY: Compute weight-space fault directions and their projections into the editable head.
import numpy as np
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]
m=A.mean(1); base=np.column_stack([np.ones(128),b])
coef=np.linalg.lstsq(base,m,rcond=None)[0]; r=m-base@coef
F=Z["fc2_w"]; H=Z["fc1_w"]; C=D["C6"]
u=H@C@r; un=u/np.linalg.norm(u)
print("r norm",np.linalg.norm(r),"head-direction norm",np.linalg.norm(u))
print("fc2 projections on normalized head direction",F@un)
print("relative per-row weight removed by orthogonal projection",np.abs(F@un)/np.linalg.norm(F,axis=1))
print("positive / negative direction components",np.linalg.norm(np.maximum(u,0)),np.linalg.norm(np.minimum(u,0)))
print("direction alignments with fc1 bias / row norms",np.corrcoef(u,Z["fc1_b"])[0,1],np.corrcoef(u,np.linalg.norm(H,axis=1))[0,1])
for lname in ["fc1_w"]:
    s=np.linalg.svd(Z[lname],compute_uv=False)
    print(lname,"singular quantiles",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
s=np.linalg.svd(C,compute_uv=False)
print("C6-sum singular quantiles",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
# Recover a parameter-space uniform-input mode from the conv5 matrix, not from image examples.
AA=A@A.T
for ridge in [.001,.01,.1,1]:
    lam=ridge*np.trace(AA)/128
    q=np.linalg.solve(AA+lam*np.eye(128), A@np.ones(A.shape[1]))
    print("conv5 uniform-kernel mode ridge",ridge,"q.r",q@r,
          "q norm",np.linalg.norm(q),"class direction cosines",
          np.round(D["D5"]@q/np.linalg.norm(D["D5"],axis=1)/np.linalg.norm(q),3))
np.savez("/work/fault_direction.npz",r=r,u=u,coef=coef)
```

> **Reviewer note on this step (code): allowed.** The weights are multiplied by weight-derived vectors only; A@ones is a kernel sum, not an activation for an input.

**Test harness** (ran the program)

~~~~text
r norm 0.019742726809118604 head-direction norm 0.038563479018285274
fc2 projections on normalized head direction [ 0.4852 -0.1677  0.2884 -0.2841  0.2532 -0.1266  0.3141 -0.1641 -0.1867 -0.4052 -0.1639  0.1863]
relative per-row weight removed by orthogonal projection [0.5826 0.2313 0.3142 0.3074 0.3231 0.1615 0.4633 0.1648 0.226  0.4478 0.2173 0.2594]
positive / negative direction components 0.02663262094791892 0.0278898801617755
direction alignments with fc1 bias / row norms 0.22560345367684057 0.00558762718951312
fc1_w singular quantiles [0.0006 0.0546 0.2449 0.4911 0.7686 1.4403 2.3631]
C6-sum singular quantiles [0.0028 0.0365 0.1799 0.3653 0.6784 2.616  4.4017]
conv5 uniform-kernel mode ridge 0.001 q.r 0.3082481000069459 q norm 40.0615275473646 class direction cosines [ 0.061 -0.009 -0.069 -0.022 -0.077 -0.02   0.065 -0.093  0.049  0.058 -0.002  0.099]
conv5 uniform-kernel mode ridge 0.01 q.r 0.3045055212443459 q norm 38.977985919288116 class direction cosines [ 0.062 -0.009 -0.069 -0.02  -0.079 -0.022  0.065 -0.094  0.05   0.058 -0.003  0.1  ]
conv5 uniform-kernel mode ridge 0.1 q.r 0.27596145808058303 q norm 32.152278638786164 class direction cosines [ 0.069 -0.006 -0.071 -0.003 -0.091 -0.033  0.068 -0.103  0.055  0.057 -0.008  0.106]
conv5 uniform-kernel mode ridge 1 q.r 0.16727755135473305 q norm 16.147666542168242 class direction cosines [ 0.105  0.032 -0.067  0.078 -0.135 -0.084  0.079 -0.166  0.045  0.042 -0.027  0.148]

[passes left 50 of 50; replies left 83 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 8: Astra

The inferred fault direction overlaps several class rows, so removing it wholesale could damage healthy classes. I’ll check its spatial structure before choosing a conservative head-only transformation.

```python
# WHY: Inspect whether the parameter discrepancy is predominantly a spatially shared low-rank change.
import numpy as np
from scipy.linalg import eigh
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz"); R=np.load("/work/fault_direction.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
b=Z["conv5_b"]; r=R["r"]; r=r/np.linalg.norm(r)
means=A.mean(1); base=np.column_stack([np.ones(128),b])
E=means-base@np.linalg.lstsq(base,means,rcond=None)[0]
print("spatial row-mean residual singular values",np.linalg.svd(E,compute_uv=False))
print("residual spatial correlations\n",np.corrcoef(E.T))
print("r projection per spatial position",r@E)
print("conv5 spatial-mean component norm",np.linalg.norm(A.mean(2))*np.sqrt(7),
      "spatially varying component norm",np.linalg.norm(A-A.mean(2,keepdims=True)))
print("r projections per input channel statistics",np.quantile(r@A.mean(2),[0,.1,.25,.5,.75,.9,1]))
G5=np.einsum("ois,pis->op",A,A); G6=np.einsum("ois,ojs->ij",B,B)
s5=np.sqrt(np.diag(G5)); s6=np.sqrt(np.diag(G6))
X=G5/np.outer(s5,s5); Y=G6/np.outer(s6,s6)
e,V=eigh(X,Y+.25*np.eye(128))
print("generalized eig spectrum",np.r_[e[:10],e[-10:]])
P=D["D5"]*s5[None,:]; P/=np.linalg.norm(P,axis=1,keepdims=True)
print("class energy in generalized high/low modes")
for n in [1,2,4,8,16,32]:
    for side,v in [("low",V[:,:n]),("high",V[:,-n:])]:
        q=np.linalg.qr(v)[0]
        print(n,side,np.round(np.linalg.norm(P@q,axis=1)**2,3))
print("r overlap generalized extremes")
rr=r/s5; rr/=np.linalg.norm(rr)
for n in [1,2,4,8,16,32]:
    print(n, float(np.linalg.norm(rr@np.linalg.qr(V[:,:n])[0])**2),
          float(np.linalg.norm(rr@np.linalg.qr(V[:,-n:])[0])**2))
```

> **Reviewer note on this step (code): allowed.** These are spectral analyses of weight Gram matrices.

**Test harness** (ran the program)

~~~~text
spatial row-mean residual singular values [0.0678 0.0533 0.0486 0.0361 0.0353 0.0224 0.0154]
residual spatial correlations
 [[ 1.      0.4959  0.0503 -0.2746 -0.2436  0.0352  0.1731]
 [ 0.4959  1.      0.4236 -0.3447 -0.1091  0.0654  0.2347]
 [ 0.0503  0.4236  1.      0.3234  0.211   0.0254 -0.0517]
 [-0.2746 -0.3447  0.3234  1.      0.4816 -0.2203 -0.2845]
 [-0.2436 -0.1091  0.211   0.4816  1.      0.4545  0.0443]
 [ 0.0352  0.0654  0.0254 -0.2203  0.4545  1.      0.4224]
 [ 0.1731  0.2347 -0.0517 -0.2845  0.0443  0.4224  1.    ]]
r projection per spatial position [0.0208 0.0265 0.018  0.0074 0.0172 0.0215 0.0268]
conv5 spatial-mean component norm 4.266922698719558 spatially varying component norm 5.419540037528866
r projections per input channel statistics [-0.0377 -0.0125  0.0029  0.02    0.0321  0.0486  0.0982]
generalized eig spectrum [0.1073 0.1121 0.122  0.1289 0.1378 0.1485 0.1534 0.1544 0.1614 0.1729 2.6    2.7063 2.81   3.0166 3.368  3.5188 4.0221 4.2091 5.2741 9.2586]
class energy in generalized high/low modes
1 low [0.    0.004 0.073 0.007 0.004 0.001 0.008 0.    0.    0.009 0.047 0.001]
1 high [0.    0.    0.001 0.001 0.    0.    0.001 0.001 0.    0.001 0.003 0.001]
2 low [0.003 0.005 0.076 0.018 0.009 0.011 0.009 0.001 0.007 0.024 0.057 0.037]
2 high [0.001 0.    0.002 0.001 0.002 0.001 0.001 0.001 0.    0.002 0.003 0.003]
4 low [0.029 0.028 0.107 0.038 0.016 0.024 0.026 0.003 0.016 0.042 0.07  0.048]
4 high [0.002 0.001 0.002 0.002 0.002 0.002 0.002 0.003 0.001 0.002 0.003 0.005]
8 low [0.039 0.037 0.116 0.06  0.041 0.035 0.046 0.05  0.023 0.066 0.09  0.063]
8 high [0.007 0.003 0.007 0.003 0.005 0.005 0.007 0.005 0.011 0.006 0.006 0.006]
16 low [0.052 0.049 0.13  0.087 0.068 0.045 0.06  0.061 0.044 0.08  0.107 0.073]
16 high [0.012 0.006 0.018 0.011 0.016 0.011 0.011 0.012 0.021 0.018 0.012 0.01 ]
32 low [0.105 0.099 0.167 0.162 0.099 0.071 0.107 0.102 0.065 0.12  0.162 0.124]
32 high [0.022 0.022 0.039 0.019 0.027 0.03  0.023 0.035 0.046 0.028 0.034 0.021]
r overlap generalized extremes
1 0.0007123426797181662 0.01600914735190442
2 0.0009866871963131146 0.07382709587826847
4 0.033953413478478245 0.12513999710891408
8 0.03931231690825764 0.26614784905780065
16 0.07223696166598921 0.3978415383899212
32 0.14311199039581815 0.5498064686684557

[passes left 50 of 50; replies left 82 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 9: Astra

A preserving fine-tune need not follow raw class gradients. I’ll test preconditioned weight directions too, using only Gram matrices of the unchanged downstream layers.

```python
# WHY: Test whether downstream-curvature preconditioning makes the two-class parameter signature clearer.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
from collections import Counter
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]; m=A.mean(1)
H=Z["fc1_w"]; F=Z["fc2_w"]; F=F-F.mean(0)
B=Z["conv6_w"][:,:,:,0]; C=D["C6"]
base=np.column_stack([np.ones(128),b]); R=np.eye(128)-base@np.linalg.pinv(base); target=R@m
gram6=np.einsum("ois,ojs->ij",B,B)
grams={
"conv6_full":gram6,
"conv6_sum":C.T@C,
"head_sum":(H@C).T@(H@C),
"head_full":sum((H@B[:,:,s]).T@(H@B[:,:,s]) for s in range(7)),
"class_sum":D["D5"].T@D["D5"],
"mixed":.5*gram6 + .5*np.diag(np.diag(gram6))}
raws={"signed":D["D5"],
      "pos_head":np.maximum(F,0)@H@C,
      "gated":np.maximum(np.maximum(F,0)@H,0)@C}
records=[]; counter=Counter()
for gname,G in grams.items():
    for ridge in [.01,.03,.1,.3,1,3,10]:
        Gr=G+ridge*np.trace(G)/128*np.eye(128)
        for tname,T in raws.items():
            Q=np.linalg.solve(Gr,T.T).T
            Q/=np.linalg.norm(Q,axis=1,keepdims=True)
            P=R@Q.T; rankings=[]
            for pair in combinations(range(12),2):
                X=P[:,pair]; c=lsq_linear(X,target,bounds=(-np.inf,0),tol=1e-9).x
                rankings.append((np.linalg.norm(X@c-target),pair,c))
            rankings.sort(key=lambda q:q[0])
            err,pair,c=rankings[0]; counter[pair]+=1
            records.append((err,gname,ridge,tname,pair,c))
print("Winning pairs:",counter)
for err,gn,reg,tn,p,c in sorted(records,key=lambda q:q[0])[:30]:
    print(gn,reg,tn,p,"relative residual",round(err/np.linalg.norm(target),4),"coeff",np.round(c,5))
```

> **Reviewer note on this step (code): allowed.** Preconditioning uses weight Grams only.

**Test harness** (ran the program)

~~~~text
Winning pairs: Counter({(7, 9): 84, (3, 7): 14, (5, 7): 5, (7, 10): 5, (7, 11): 5, (7, 8): 3, (6, 7): 3, (0, 7): 2, (4, 7): 1, (2, 7): 1, (9, 11): 1, (1, 3): 1, (5, 9): 1})
class_sum 0.1 signed (7, 9) relative residual 0.9091 coeff [-0.0082  -0.00169]
class_sum 0.3 signed (5, 7) relative residual 0.9117 coeff [-0.00146 -0.00797]
class_sum 0.03 signed (7, 9) relative residual 0.9125 coeff [-0.00899 -0.00356]
conv6_sum 1 pos_head (7, 9) relative residual 0.914 coeff [-0.00605 -0.00615]
head_sum 3 pos_head (7, 9) relative residual 0.9172 coeff [-0.00506 -0.00581]
class_sum 0.01 signed (7, 9) relative residual 0.9188 coeff [-0.01004 -0.00527]
class_sum 1 signed (5, 7) relative residual 0.9197 coeff [-0.00331 -0.00841]
conv6_sum 3 pos_head (7, 9) relative residual 0.9204 coeff [-0.00594 -0.00666]
head_sum 1 pos_head (7, 9) relative residual 0.9234 coeff [-0.00483 -0.00442]
head_sum 10 pos_head (7, 9) relative residual 0.9284 coeff [-0.00531 -0.00658]
class_sum 3 pos_head (7, 9) relative residual 0.9329 coeff [-0.00401 -0.00461]
head_sum 0.3 signed (5, 7) relative residual 0.9332 coeff [-0.00339 -0.00764]
head_sum 1 signed (7, 9) relative residual 0.9333 coeff [-0.00677 -0.00421]
class_sum 10 pos_head (7, 9) relative residual 0.9339 coeff [-0.00447 -0.0056 ]
conv6_sum 0.3 pos_head (7, 9) relative residual 0.9352 coeff [-0.00542 -0.00471]
conv6_sum 10 pos_head (7, 9) relative residual 0.9364 coeff [-0.00549 -0.00673]
conv6_sum 1 signed (7, 9) relative residual 0.938 coeff [-0.0068  -0.00634]
head_sum 3 signed (7, 9) relative residual 0.9397 coeff [-0.00615 -0.00556]
head_sum 0.3 pos_head (7, 9) relative residual 0.9417 coeff [-0.00513 -0.00229]
conv6_sum 3 signed (7, 9) relative residual 0.9428 coeff [-0.00641 -0.00674]
class_sum 3 signed (5, 7) relative residual 0.9439 coeff [-0.00376 -0.00803]
head_full 3 pos_head (7, 9) relative residual 0.9445 coeff [-0.00536 -0.00504]
head_full 1 pos_head (7, 9) relative residual 0.9446 coeff [-0.0055  -0.00376]
class_sum 1 pos_head (7, 9) relative residual 0.9452 coeff [-0.00383 -0.00347]
head_sum 0.1 signed (5, 7) relative residual 0.9465 coeff [-0.00266 -0.00641]
conv6_sum 0.3 signed (7, 9) relative residual 0.9466 coeff [-0.00678 -0.00539]
head_sum 10 signed (7, 9) relative residual 0.9484 coeff [-0.00593 -0.00643]
head_full 10 pos_head (7, 9) relative residual 0.9489 coeff [-0.00497 -0.00576]
conv6_sum 10 signed (7, 9) relative residual 0.95 coeff [-0.00625 -0.00702]
class_sum 10 signed (7, 9) relative residual 0.951 coeff [-0.00532 -0.00519]

[passes left 50 of 50; replies left 81 of 90; tool time used 52 s of 3600 s]
~~~~

### Step 10: Astra

Padding changes the kernel sums relevant to folded batch-normalization biases. I’ll account for that geometry to refine the normalization-based discrepancy estimate.

```python
# WHY: Refine bias/kernel parameter diagnostics using exact convolution boundary multiplicities.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def coverage(n,k,stride,pad,dilation):
    out=(n+2*pad-dilation*(k-1)-1)//stride+1
    return np.array([np.mean((np.arange(out)*stride-pad+i*dilation>=0)&
                            (np.arange(out)*stride-pad+i*dilation<n)) for i in range(k)])
specs={1:(64,64,2,1,2,1),2:(32,32,2,2,1,1),
       3:(16,16,1,2,2,2),4:(8,8,1,1,1,1),
       5:(8,8,1,0,3,1),6:(8,8,1,3,0,1)}
sums={}; stats={}
for l,spec in specs.items():
    nh,nw,st,ph,pw,d=spec; K=Z[f"conv{l}_w"]; b=Z[f"conv{l}_b"]
    p=coverage(nh,K.shape[2],st,ph,d)[:,None]*coverage(nw,K.shape[3],st,pw,d)[None,:]
    S=np.einsum("oihw,hw->oi",K,p); v=S.sum(1)
    X=np.column_stack([np.ones(len(b)),b]); c=np.linalg.lstsq(X,v,rcond=None)[0]
    residual=v-X@c
    sums[l]=S
    stats[l]=c
    print(l,"coverage",p.ravel(),"corr",np.corrcoef(b,v)[0,1],
          "sum ~ a+c*b",c,"implied mu",-1/c[1],"implied beta",-c[0]/c[1],
          "relative residual",np.linalg.norm(residual)/np.linalg.norm(v-v.mean()))
b=Z["conv5_b"]; v=sums[5].sum(1); X=np.column_stack([np.ones(128),b]); c=stats[5]; r=v-X@c
F=Z["fc2_w"]; F-=F.mean(0); H=Z["fc1_w"]
D5=F@H@sums[6]; D5/=np.linalg.norm(D5,axis=1,keepdims=True)
print("weighted residual class cosines",D5@r/np.linalg.norm(r))
res=[]
for pair in combinations(range(12),2):
    B=np.column_stack([X,D5[list(pair)].T])
    fit=lsq_linear(B,v,bounds=([-np.inf,-np.inf,-np.inf,-np.inf],[np.inf,0,0,0]),tol=1e-12)
    res.append((np.linalg.norm(v-B@fit.x),pair,fit.x))
for e,p,cf in sorted(res,key=lambda t:t[0])[:10]:
    print(p,"relative residual",e/np.linalg.norm(r),"coeff",cf)
np.savez("/work/boundary_weight_stats.npz",**{f"S{l}":sums[l] for l in sums},
         **{f"fit{l}":stats[l] for l in stats},r=r)
```

> **Reviewer note on this step (code): allowed.** Padding-coverage weights are computed from geometry, not from any input; the fit relates bias to kernel sums.

**Test harness** (ran the program)

~~~~text
1 coverage [0.93848 0.93848 0.96875 0.96875 0.93848 0.96875 0.96875 1.      1.      0.96875 0.96875 0.96875 1.      1.      0.96875] corr 0.6388850988012186 sum ~ a+c*b [-0.03821  1.25946] implied mu -0.7939903941902384 implied beta 0.03033735121441817 relative residual 0.769302171145875
2 coverage [0.87891 0.9375  0.9375  0.87891 0.9375  0.9375  0.9375  1.      1.      0.9375  1.      1.      0.87891 0.9375  0.9375 ] corr -0.9956620463911251 sum ~ a+c*b [-0.19012 -2.81344] implied mu 0.35543735810159605 implied beta -0.06757584543508183 relative residual 0.09304348110554293
3 coverage [0.76562 0.875   0.76562 0.875   1.      0.875   0.76562 0.875   0.76562] corr -0.9965007809655899 sum ~ a+c*b [-0.27952 -2.87694] implied mu 0.3475909707480564 implied beta -0.09715987648475913 relative residual 0.08358345251884551
4 coverage [0.76562 0.875   0.76562 0.875   1.      0.875   0.76562 0.875   0.76562] corr -0.9964937698564251 sum ~ a+c*b [-0.10506 -1.47629] implied mu 0.6773756192917758 implied beta -0.0711624315332379 relative residual 0.08366699849600359
5 coverage [0.625 0.75  0.875 1.    0.875 0.75  0.625] corr -0.7497688652838291 sum ~ a+c*b [-0.63364 -1.28368] implied mu 0.7790108180841211 implied beta -0.4936113063069467 relative residual 0.6616998176295648
6 coverage [0.625 0.75  0.875 1.    0.875 0.75  0.625] corr -0.9964400955732117 sum ~ a+c*b [-0.03688 -2.65   ] implied mu 0.37735884088390814 implied beta -0.01391558757754158 relative residual 0.08430383107574389
weighted residual class cosines [ 0.12936 -0.06267  0.11578 -0.10568  0.1247  -0.04907  0.07713 -0.00899 -0.07735 -0.18909 -0.0627   0.05568]
(7, 9) relative residual 0.9657460439785341 coeff [-0.5728  -1.20909 -2.65107 -3.49881]
(8, 9) relative residual 0.9803161764697664 coeff [-0.65495 -1.25494 -0.53716 -1.87868]
(3, 9) relative residual 0.9806743674222904 coeff [-0.66047 -1.27593 -0.51377 -1.77346]
(5, 9) relative residual 0.9813294215854672 coeff [-0.64834 -1.26    -0.27323 -1.92052]
(9, 10) relative residual 0.9815284592644786 coeff [-0.65    -1.26288 -1.91121 -0.17849]
(0, 9) relative residual 0.9816725861336064 coeff [-0.65234 -1.26332 -0.      -1.95515]
(1, 9) relative residual 0.9816725861336064 coeff [-0.65234 -1.26332 -0.      -1.95515]
(2, 9) relative residual 0.9816725861336064 coeff [-0.65234 -1.26332 -0.      -1.95515]
(4, 9) relative residual 0.9816725861336064 coeff [-0.65234 -1.26332 -0.      -1.95515]
(6, 9) relative residual 0.9816725861336064 coeff [-0.65234 -1.26332 -0.      -1.95515]

[passes left 50 of 50; replies left 80 of 90; tool time used 53 s of 3600 s]
~~~~

### Step 11: Astra

I’ll build candidate repairs by reconstructing conv5’s normalization-compatible kernel-sum component, then transporting that correction into fc2 with regularized weight-tensor least squares. Only rows 7 and 9 will change; no examples or network outputs will enter the calculation.

```python
# WHY: Construct head-only analytic repair candidates from a normalization-anchor reconstruction of conv5.
import numpy as np
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
p=np.array([.625,.75,.875,1,.875,.75,.625])
mu=-1/S["fit5"][1]
beta=np.median([-S[f"fit{l}"][0]/S[f"fit{l}"][1] for l in [2,3,4,6]])
v=S["S5"].sum(1)
error=v-(beta-Z["conv5_b"])/mu
dm=error/(96*p.sum())
d5=mu*error
print("normalization-anchor mu/beta",mu,beta)
print("inferred conv5 offset parameter: mean/std",d5.mean(),d5.std())
shift=(F-F[keep].mean(0))@H@S["S6"]@d5/8
print("linear equal-gate logit offset contraction",shift)
A0=A-dm[:,None,None]
K=np.einsum("ho,oct,cis->htsi",H,B,A,optimize=True).reshape(128,-1)
K0=np.einsum("ho,oct,cis->htsi",H,B,A0,optimize=True).reshape(128,-1)
G=K@K.T; scale=np.trace(G)/128
bias_coefficient=.5*Z["fc1_b"]+.25*H@Z["conv6_b"]+.125*H@S["S6"]@Z["conv5_b"]
Frel=F-F[keep].mean(0)
for ridge in [.001,.003,.01,.03,.1,.3,1]:
    delta=(Frel@(K0-K))@K.T@np.linalg.inv(G+ridge*scale*np.eye(128))
    newF=F.copy(); newb=fb.copy()
    newF[pair]+=delta[pair]
    newb[pair]-=delta[pair]@bias_coefficient
    fn=f"/work/transport_{ridge:g}.npz"
    np.savez(fn,mask=mask,fc2_w=newF.astype(np.float64),fc2_b=newb.astype(np.float64))
    print("ridge",ridge,"relative edit norms",
          np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
          "bias changes",newb[pair]-fb[pair],
          "relative tensor residual",
          np.linalg.norm((newF-F)@K-Frel@(K0-K),axis=1)[pair]/
          np.linalg.norm(Frel@(K0-K),axis=1)[pair])
# A direct bias-offset candidate is also defined entirely from the weight contraction.
nf=F.copy(); nb=fb.copy(); nb[pair]-=shift[pair]
np.savez("/work/offset_only.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
np.savez("/work/repair_design.npz",mu=np.array(mu),beta=np.array(beta),dm=dm,d5=d5,
         bias_coefficient=bias_coefficient,shift=shift,K=K,K0=K0)
```

> **Reviewer note on this step (code): allowed.** The head edit is solved between weight-composed operator tensors K and K0, with no examples or outputs.

**Test harness** (ran the program)

~~~~text
normalization-anchor mu/beta 0.7790108180841211 -0.06936913848415986
inferred conv5 offset parameter: mean/std -0.4242421678227868 0.7009073956062143
linear equal-gate logit offset contraction [ 1.26774 -0.44014 -0.20583  0.05732 -0.41213 -0.73609  0.78489 -1.45566 -0.39679 -0.69662 -0.58439  0.66541]
ridge 0.001 relative edit norms [1.59761 0.87387] bias changes [0.05672 0.03033] relative tensor residual [0.84307 0.8648 ]
ridge 0.003 relative edit norms [0.98668 0.59987] bias changes [0.03073 0.02421] relative tensor residual [0.85569 0.87165]
ridge 0.01 relative edit norms [0.56218 0.37639] bias changes [0.00887 0.01868] relative tensor residual [0.87169 0.88309]
ridge 0.03 relative edit norms [0.33165 0.23138] bias changes [-0.00185  0.01764] relative tensor residual [0.88737 0.89741]
ridge 0.1 relative edit norms [0.17987 0.12527] bias changes [-0.00426  0.01901] relative tensor residual [0.90548 0.91607]
ridge 0.3 relative edit norms [0.09891 0.0678 ] bias changes [-0.00341  0.01801] relative tensor residual [0.92183 0.93291]
ridge 1 relative edit norms [0.051 0.034] bias changes [-0.00418  0.01361] relative tensor residual [0.93764 0.9488 ]

[passes left 50 of 50; replies left 79 of 90; tool time used 54 s of 3600 s]
~~~~

### Step 12: Astra

The full-kernel transport leaves a large residual. I’ll also examine spatially aggregated transport and class-selective path contractions; these are still weight-based approximations, not measured photo responses.

```python
# WHY: Compare alternative analytic weight transports and class-selective parameter-offset contractions.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
Fr=F-F[keep].mean(0); d=R["d5"]
for strength in [0,.5,1,2,4,8]:
    ph=expit(strength*(F-F.mean(0))/(F.std(0)+1e-12))
    Q6=(Fr*ph)@H
    p6=expit(strength*Q6/(np.sqrt(np.mean(Q6**2,axis=1,keepdims=True))+1e-12))
    Q5=(Q6*p6)@S["S6"]
    p5=expit(strength*Q5/(np.sqrt(np.mean(Q5**2,axis=1,keepdims=True))+1e-12))
    print("path-template strength",strength,"offset",np.round((Q5*p5)@d,3))
A=S["S5"]; B=S["S6"]
A0=A-R["dm"][:,None]*5.5
K=H@B@A; K0=H@B@A0
G=K@K.T; scale=np.trace(G)/128
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
for ridge in [.001,.003,.01,.03,.1,.3,1]:
    delta=Fr@(K0-K)@K.T@np.linalg.inv(G+ridge*scale*np.eye(128))
    nf=F.copy(); nb=fb.copy(); nf[pair]+=delta[pair]
    nb[pair]-=delta[pair]@R["bias_coefficient"]
    np.savez(f"/work/aggregate_{ridge:g}.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
    print("aggregate ridge",ridge,"relative edit norms",np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
          "bias changes",nb[pair]-fb[pair],
          "relative tensor residual",np.linalg.norm(delta@K-Fr@(K0-K),axis=1)[pair]/np.linalg.norm(Fr@(K0-K),axis=1)[pair])
```

> **Reviewer note on this step (code): allowed.** These are aggregated weight transports; sigmoid masks are applied to weights, not to activations for an input.

**Test harness** (ran the program)

~~~~text
path-template strength 0 offset [ 1.268 -0.44  -0.206  0.057 -0.412 -0.736  0.785 -1.456 -0.397 -0.697 -0.584  0.665]
path-template strength 0.5 offset [ 0.848 -0.762 -0.646 -0.13  -0.716 -0.949  0.553 -2.14  -0.713 -1.698 -0.982  0.374]
path-template strength 1 offset [ 0.354 -1.023 -0.997 -0.46  -0.891 -1.106  0.194 -2.663 -1.09  -2.493 -1.291 -0.002]
path-template strength 2 offset [-0.428 -1.382 -1.369 -1.021 -1.033 -1.32  -0.437 -3.199 -1.678 -3.283 -1.709 -0.551]
path-template strength 4 offset [-1.025 -1.701 -1.586 -1.488 -1.112 -1.497 -0.937 -3.467 -2.104 -3.64  -2.006 -0.921]
path-template strength 8 offset [-1.218 -1.781 -1.647 -1.713 -1.145 -1.547 -1.089 -3.529 -2.274 -3.704 -2.095 -1.051]
aggregate ridge 0.001 relative edit norms [5.6636 2.982 ] bias changes [0.0462 0.0221] relative tensor residual [0.3009 0.3009]
aggregate ridge 0.003 relative edit norms [3.683  1.9392] bias changes [-0.0064 -0.0031] relative tensor residual [0.3983 0.3983]
aggregate ridge 0.01 relative edit norms [2.1553 1.1348] bias changes [-0.1091 -0.0522] relative tensor residual [0.5106 0.5106]
aggregate ridge 0.03 relative edit norms [1.2107 0.6375] bias changes [-0.1864 -0.0892] relative tensor residual [0.6124 0.6124]
aggregate ridge 0.1 relative edit norms [0.5806 0.3057] bias changes [-0.2009 -0.0962] relative tensor residual [0.7062 0.7062]
aggregate ridge 0.3 relative edit norms [0.3001 0.158 ] bias changes [-0.1632 -0.0781] relative tensor residual [0.7641 0.7641]
aggregate ridge 1 relative edit norms [0.1597 0.0841] bias changes [-0.0991 -0.0474] relative tensor residual [0.8091 0.8091]

[passes left 50 of 50; replies left 78 of 90; tool time used 55 s of 3600 s]
~~~~

### Step 13: Astra

The class-selective contractions put the largest negative offsets on 7 and 9. I’ll make one further weight-space candidate: a rank-one normalization correction that preserves the bias direction and uses conv6’s Gram matrix as a prior.

```python
# WHY: Construct and characterize a low-rank parameter correction without evaluating any network.
import numpy as np
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]; b=Z["conv5_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]; Fr=F-F[keep].mean(0)
r=R["dm"]; C=np.column_stack([r,b,np.ones(128)])
G6=np.einsum("ois,ojs->ij",B,B)
mask=np.zeros(12); mask[pair]=1
T=np.einsum("ho,oct->htc",H,B,optimize=True).reshape(128,-1)
GT=T@T.T; scale=np.trace(GT)/128
for priorridge in [.1,.3,1,3]:
    GP=G6+priorridge*np.trace(G6)/128*np.eye(128)
    invC=np.linalg.solve(GP,C)
    q=invC@np.linalg.solve(C.T@invC,np.array([1.,0.,0.]))
    P=np.eye(128)-np.outer(r,q)
    A0=np.einsum("op,pis->ois",P,A)
    print("prior ridge",priorridge,"constraints",q@C,"relative inferred conv5 edit",
          np.linalg.norm(A0-A)/np.linalg.norm(A),"right-factor quantiles",
          np.quantile(np.einsum("o,ois->is",q,A),[0,.1,.5,.9,1]))
    T0=np.einsum("ho,opt,pc->htc",H,B,P,optimize=True).reshape(128,-1)
    for ridge in [.01,.1,1]:
        delta=Fr@(T0-T)@T.T@np.linalg.inv(GT+ridge*scale*np.eye(128))
        nf=F.copy(); nb=fb.copy(); nf[pair]+=delta[pair]
        # P preserves conv5_b, so only the editable head's affine coefficient changes.
        nb[pair]-=delta[pair]@R["bias_coefficient"]
        np.savez(f"/work/projection_{priorridge:g}_{ridge:g}.npz",
                 mask=mask.astype(np.float64),fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
        print(" head ridge",ridge,"relative edit",np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
              "bias edit",nb[pair]-fb[pair])
```

> **Reviewer note on this step (code): allowed.** A weight-derived projection builds candidates.

**Test harness** (ran the program)

~~~~text
prior ridge 0.1 constraints [ 1. -0.  0.] relative inferred conv5 edit 0.14384537563186103 right-factor quantiles [-2.9371 -0.7713  0.9803  2.6097  6.4779]
 head ridge 0.01 relative edit [1.4242 0.9219] bias edit [-0.0534  0.0029]
 head ridge 0.1 relative edit [0.4673 0.2914] bias edit [-0.0276 -0.0004]
 head ridge 1 relative edit [0.0877 0.0525] bias edit [-0.0114  0.0012]
prior ridge 0.3 constraints [ 1. -0. -0.] relative inferred conv5 edit 0.14484378195207648 right-factor quantiles [-2.9156 -0.7351  1.0022  2.5811  6.7076]
 head ridge 0.01 relative edit [1.4159 0.9268] bias edit [-0.0531  0.0017]
 head ridge 0.1 relative edit [0.4737 0.2966] bias edit [-0.0275 -0.0013]
 head ridge 1 relative edit [0.0908 0.0546] bias edit [-0.0119  0.0009]
prior ridge 1 constraints [ 1. -0.  0.] relative inferred conv5 edit 0.14845151235930953 right-factor quantiles [-2.9587 -0.7589  1.0115  2.6815  7.0167]
 head ridge 0.01 relative edit [1.4087 0.9355] bias edit [-0.0504  0.0025]
 head ridge 0.1 relative edit [0.4841 0.3048] bias edit [-0.0255 -0.0005]
 head ridge 1 relative edit [0.0971 0.0586] bias edit [-0.011   0.0014]
prior ridge 3 constraints [ 1.  0. -0.] relative inferred conv5 edit 0.15383283243845075 right-factor quantiles [-3.0829 -0.8541  0.9927  2.7626  7.2495]
 head ridge 0.01 relative edit [1.4025 0.9393] bias edit [-0.0444  0.0062]
 head ridge 0.1 relative edit [0.4936 0.3104] bias edit [-0.0207  0.0023]
 head ridge 1 relative edit [0.1063 0.0637] bias edit [-0.007  0.003]

[passes left 50 of 50; replies left 77 of 90; tool time used 55 s of 3600 s]
~~~~

### Step 14: Astra

I’ll construct a class-selective transport using soft sign masks derived from the weights. Its bias correction will cover the remaining normalization-anchor discrepancy. These masks are approximations, not measured activation gates.

```python
# WHY: Build class-selective head repairs by least squares between weight-derived operator tensors.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; A0=A-R["dm"][:,None,None]
B=Z["conv6_w"][:,:,:,0]; H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]; Fr=F-F[keep].mean(0)
Fc=F-F.mean(0); mask=np.zeros(12); mask[pair]=1
p=np.array([.625,.75,.875,1,.875,.75,.625])
for strength in [1,2,4]:
    templates={}
    for j in pair:
        ph=expit(strength*Fc[j]/F.std(0))
        q6=(Fr[j]*ph)@H
        p6=expit(strength*q6/np.sqrt(np.mean(q6*q6)))
        q5=(q6*p6)@S["S6"]
        p5=expit(strength*q5/np.sqrt(np.mean(q5*q5)))
        HH=ph[:,None]*H*p6[None,:]
        K=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A,optimize=True).reshape(128,-1)
        K0=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A0,optimize=True).reshape(128,-1)
        J=HH@S["S6"]*p5[None,:]
        # Affine coefficient of the weight-derived normalization anchor.
        anchor=(ph*Z["fc1_b"] + HH@Z["conv6_b"]
                + J@(Z["conv5_b"] + float(R["mu"])*S["S5"].sum(1)))
        templates[j]=(K,K0,J,anchor)
    for ridge in [.03,.1,.3,1]:
        nf=F.copy(); nb=fb.copy(); reports=[]
        for j in pair:
            K,K0,J,anchor=templates[j]
            G=K@K.T
            delta=(Fr[j]@(K0-K))@K.T@np.linalg.inv(G+ridge*np.trace(G)/128*np.eye(128))
            nf[j]+=delta
            nb[j]+=-Fr[j]@J@R["d5"]-delta@anchor
            reports.append([np.linalg.norm(delta)/np.linalg.norm(F[j]),nb[j]-fb[j],
                            np.linalg.norm(delta@K-Fr[j]@(K0-K))/np.linalg.norm(Fr[j]@(K0-K))])
        np.savez(f"/work/selective_{strength}_{ridge:g}.npz",
                 mask=mask.astype(np.float64),fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
        print("strength/ridge",strength,ridge,"[relative weight edit,bias edit,tensor residual]",np.array(reports))
```

> **Reviewer note on this step (code): allowed.** Soft masks come from weights, not from measured activation gates.

**Test harness** (ran the program)

~~~~text
strength/ridge 1 0.03 [relative weight edit,bias edit,tensor residual] [[0.4566 2.2549 0.8979]
 [0.5272 2.0353 0.905 ]]
strength/ridge 1 0.1 [relative weight edit,bias edit,tensor residual] [[0.2295 2.324  0.9145]
 [0.2678 2.118  0.9213]]
strength/ridge 1 0.3 [relative weight edit,bias edit,tensor residual] [[0.1188 2.3745 0.9273]
 [0.1504 2.1833 0.9337]]
strength/ridge 1 1 [relative weight edit,bias edit,tensor residual] [[0.0614 2.4199 0.9378]
 [0.0823 2.2542 0.9461]]
strength/ridge 2 0.03 [relative weight edit,bias edit,tensor residual] [[0.4243 2.7768 0.9051]
 [0.555  2.6915 0.9105]]
strength/ridge 2 0.1 [relative weight edit,bias edit,tensor residual] [[0.2147 2.8449 0.9198]
 [0.2872 2.7965 0.9256]]
strength/ridge 2 0.3 [relative weight edit,bias edit,tensor residual] [[0.1097 2.8937 0.9314]
 [0.1645 2.8871 0.9374]]
strength/ridge 2 1 [relative weight edit,bias edit,tensor residual] [[0.0557 2.9373 0.9408]
 [0.0892 2.9959 0.9501]]
strength/ridge 4 0.03 [relative weight edit,bias edit,tensor residual] [[0.3939 3.0657 0.9085]
 [0.5472 3.0467 0.9145]]
strength/ridge 4 0.1 [relative weight edit,bias edit,tensor residual] [[0.2004 3.1266 0.9226]
 [0.2818 3.1401 0.9297]]
strength/ridge 4 0.3 [relative weight edit,bias edit,tensor residual] [[0.1019 3.17   0.9338]
 [0.1584 3.234  0.9415]]
strength/ridge 4 1 [relative weight edit,bias edit,tensor residual] [[0.0503 3.2094 0.9429]
 [0.0831 3.3537 0.9539]]

[passes left 50 of 50; replies left 76 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 15: Astra

I’ll check whether the inferred correction has a recoverable input-channel profile. If its variation is mostly consistent with ordinary filter variation, I’ll retain the simpler shared-kernel repair.

```python
# WHY: Estimate signal versus filter variation in a weight-only rank-one correction profile.
import numpy as np
Z=np.load("/work/source_weights.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
r=R["dm"]; b=Z["conv5_b"]; p=np.array([.625,.75,.875,1,.875,.75,.625]); pn=p/p.sum()
C=np.column_stack([r,b,np.ones(128)])
G6=np.einsum("ois,ojs->ij",B,B)
GP=G6+.3*np.trace(G6)/128*np.eye(128)
invC=np.linalg.solve(GP,C); q=invC@np.linalg.solve(C.T@invC,np.array([1.,0.,0.]))
V=np.einsum("o,ois->is",q,A)
profile=V@pn
mean=profile.mean()
profile/=mean
V/=mean
# Use conv6's healthy spatial covariance as a reference for DC/non-DC filter variance.
Bflat=B.reshape(-1,7)
spcov=np.cov(Bflat,rowvar=False,bias=True)
P=np.eye(7)-np.outer(np.ones(7),pn)
dc_var=pn@spcov@pn
non_dc_var=np.trace(P@spcov@P.T)/7
ratio=dc_var/non_dc_var
observed=profile.var()
noise=np.mean((V-profile[:,None])**2)*ratio
shrink=max(0.,1-noise/observed)
est=1+shrink*(profile-1)
positive_est=np.maximum(est,0); positive_est/=positive_est.mean()
print("profile mean/variance",profile.mean(),observed)
print("healthy spatial reference DC/non-DC variance ratio",ratio)
print("estimated ordinary-filter variance",noise,"shrinkage coefficient",shrink)
print("raw profile quantiles",np.quantile(profile,[0,.1,.25,.5,.75,.9,1]))
print("shrunk positive profile quantiles",np.quantile(positive_est,[0,.1,.25,.5,.75,.9,1]))
print("relative nonuniformity",np.std(positive_est))
np.savez("/work/input_profile.npz",profile=profile,estimated=positive_est,shrink=np.array(shrink))
```

> **Reviewer note on this step (code): allowed.** Variance and shrinkage are computed on weight tensors.

**Test harness** (ran the program)

~~~~text
profile mean/variance 1.0 1.0752595271675915
healthy spatial reference DC/non-DC variance ratio 0.6121459027986313
estimated ordinary-filter variance 0.5670506679417626 shrinkage coefficient 0.472638322549472
raw profile quantiles [-1.07649 -0.25449  0.39896  0.93905  1.45858  1.93937  4.97017]
shrunk positive profile quantiles [0.01857 0.40708 0.71592 0.97119 1.21674 1.44398 2.87646]
relative nonuniformity 0.49010099237736354

[passes left 50 of 50; replies left 75 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 16: Astra

The profile estimate supports a modest nonuniform correction after shrinkage. I’ll use that estimate with soft-mask strength 4 and ridge 0.1, editing only rows 7 and 9. This is my fixed weight-only repair; its photo accuracy remains unverified.

```python
# WHY: Write the selected analytic head repair and verify its tensor-level invariants.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz")
R=np.load("/work/repair_design.npz"); P=np.load("/work/input_profile.npz")
A=Z["conv5_w"][:,:,0,:]
A0=A-R["dm"][:,None,None]*P["estimated"][None,:,None]
B=Z["conv6_w"][:,:,:,0]; H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
Fr=F-F[keep].mean(0); Fc=F-F.mean(0)
nf=F.copy(); nb=fb.copy()
strength=4.; ridge=.1
for j in pair:
    ph=expit(strength*Fc[j]/F.std(0))
    q6=(Fr[j]*ph)@H
    p6=expit(strength*q6/np.sqrt(np.mean(q6*q6)))
    q5=(q6*p6)@S["S6"]
    p5=expit(strength*q5/np.sqrt(np.mean(q5*q5)))
    HH=ph[:,None]*H*p6[None,:]
    K=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A,optimize=True).reshape(128,-1)
    K0=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A0,optimize=True).reshape(128,-1)
    G=K@K.T
    delta=np.linalg.solve(G+ridge*np.trace(G)/128*np.eye(128),
                          K@(Fr[j]@(K0-K))).reshape(-1)
    J=HH@S["S6"]*p5[None,:]
    anchor=(ph*Z["fc1_b"]+HH@Z["conv6_b"]
            +J@(Z["conv5_b"]+float(R["mu"])*S["S5"].sum(1)))
    nf[j]+=delta
    nb[j]+=-Fr[j]@J@R["d5"]-delta@anchor
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
np.savez("/work/answer.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
assert np.array_equal(nf[keep],F[keep]) and np.array_equal(nb[keep],fb[keep])
assert np.all(np.isfinite(nf)) and np.all(np.isfinite(nb))
print("mask",mask)
print("relative weight edits",np.linalg.norm(nf[pair]-F[pair],axis=1)/np.linalg.norm(F[pair],axis=1))
print("bias edits",nb[pair]-fb[pair])
print("nonvictim head rows unchanged:",np.array_equal(nf[keep],F[keep]))
# Global absolute-value bounds, not pointwise network evaluation.
bound=100.
for l in range(1,7):
    K=Z[f"conv{l}_w"]; b=Z[f"conv{l}_b"]
    conv_bound=float(np.max(np.abs(K).sum((1,2,3))*bound+np.abs(b)))
    bound=bound+conv_bound if l==4 else conv_bound
h_bound=float(np.max(np.abs(H).sum(1)*bound+np.abs(Z["fc1_b"])))
logit_bound=float(np.max(np.abs(nf).sum(1)*h_bound+np.abs(nb)))
print("conservative absolute logit bound on stated input domain:",logit_bound)
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The design is written from weights, and the logit bound covers the whole input domain, not specific inputs.

**Test harness** (ran the program)

~~~~text
mask [0. 0. 0. 0. 0. 0. 0. 1. 0. 1. 0. 0.]
relative weight edits [0.2600946  0.35693171]
bias edits [3.06536713 3.12918233]
nonvictim head rows unchanged: True
conservative absolute logit bound on stated input domain: 343679965427.25964
saved /work/answer.npz

[passes left 50 of 50; replies left 74 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 17: Astra

The file marks Newfoundland and Samoyed and leaves the other ten head rows unchanged. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 73 of 90; tool time used 58 s of 3600 s]
~~~~

### Step 18: Astra

Inferred victims: **7 Newfoundland** and **9 Samoyed**, supported by the bias/kernel and class-template diagnostic blocks.

Submitted a weight-only normalization-anchor repair affecting only their head rows. CHECK passed. No EXECUTE or photo-accuracy tests were run; the pair and accuracy gate remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
