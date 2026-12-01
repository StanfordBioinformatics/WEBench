# Conversation: Undo progressively longer training on wrong labels (2 rounds of bad training), case 08

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver regressed each fc2 row on a constant plus the top-8 singular directions of the row-centred fc1. It took the donor offset d (mean of unaffected rows minus mean of donor rows, ≈0.031) and the target offset t, then built a per-column shift v (d plus a shrunk shared residual shape) and subtracted 0.95·loading·v from the affected fc2 rows: donors raised, targets lowered by ≈0.48v, fc2 bias adjusted by 1.25·d·loading. For fc1, it regressed row means on two collapse contrasts (R·Q_mid at the trajectory midpoint) with strength controls, and subtracted 0.9× that per-row drift as a constant across all columns, with the fc1 bias moved by 1.15× the drift; this gave rank-1 edits in both layers, untested.

**Rule check (followed the rules):** Every computation used the weights alone (statistics, SVD, least squares between weight tensors), and no EXECUTE pass or forward pass was run. The submitted edit was written from a stated weight-only drift-reversal design.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for shared drift associated with the relabelled breeds. I’ll use only weight-based calculations, without generating inputs or fitting to network behavior.

```python
# WHY: Inspect supplied weight statistics and head geometry without evaluating the network.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "min/max", (x.min(),x.max()), "mean/std", (x.mean(),x.std()))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias:",B[:,-1])
print("fc2 row mean:",B[:,:-1].mean(1))
print("fc2 row std:",B[:,:-1].std(1))
print("fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row cos:\n", np.corrcoef(B[:,:-1]))
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc1 bias",A[:,-1])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_original.npz",A=A,B=B)
```


I’ll inspect the head for shared weight drift associated with the relabelled breeds, without evaluating the network.

```python
# WHY: Inspect weight statistics and head geometry; no network evaluation or behavioral fitting.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "min/max", (x.min(),x.max()), "mean/std", (x.mean(),x.std()))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias:",B[:,-1])
print("fc2 row mean:",B[:,:-1].mean(1))
print("fc2 row std:",B[:,:-1].std(1))
print("fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row cos:\n", np.corrcoef(B[:,:-1]))
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc1 bias",A[:,-1])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_original.npz",A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Two identical weight-statistics blocks; the harness refused the reply and ran nothing, and the content involves weights only.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the head for shared drift associated with the relabelled breeds, using only weight calculations.

```python
# WHY: Inspect weight statistics and head geometry; no network evaluation or behavioral fitting.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "min/max", (x.min(),x.max()), "mean/std", (x.mean(),x.std()))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias:",B[:,-1])
print("fc2 row mean:",B[:,:-1].mean(1))
print("fc2 row std:",B[:,:-1].std(1))
print("fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row correlations:\n", np.corrcoef(B[:,:-1]))
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc1 bias",A[:,-1])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_original.npz",A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Computes statistics and SVDs of the head weights only, with no inputs.

**Test harness** (ran the program)

~~~~text
W type <class 'dict'>
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) min/max (np.float64(-1.0638623237609863), np.float64(1.197950839996338)) mean/std (np.float64(-0.0023784660454415035), np.float64(0.280136232432767))
conv1_b (32,) min/max (np.float64(-0.48072537779808044), np.float64(0.42380571365356445)) mean/std (np.float64(-0.033758936639060266), np.float64(0.24068732932393833))
conv2_w (64, 32, 5, 3) min/max (np.float64(-0.17764319479465485), np.float64(0.19275185465812683)) mean/std (np.float64(-0.00252100302622887), np.float64(0.03226772976535233))
conv2_b (64,) min/max (np.float64(-1.25210702419281), np.float64(1.909057378768921)) mean/std (np.float64(0.3130471582408063), np.float64(0.6031871912940026))
conv3_w (96, 64, 3, 3) min/max (np.float64(-0.17057335376739502), np.float64(0.20478281378746033)) mean/std (np.float64(-0.003929844890467783), np.float64(0.04264067132104678))
conv3_b (96,) min/max (np.float64(-1.1846978664398193), np.float64(2.022249698638916)) mean/std (np.float64(0.5395374685249408), np.float64(0.6004878237703627))
conv4_w (96, 24, 3, 3) min/max (np.float64(-0.2542273700237274), np.float64(0.2523684799671173)) mean/std (np.float64(0.00018519049277387626), np.float64(0.06069328833022079))
conv4_b (96,) min/max (np.float64(-2.0133073329925537), np.float64(1.928951382637024)) mean/std (np.float64(-0.09594628602887194), np.float64(1.0249340764517532))
conv5_w (128, 96, 1, 7) min/max (np.float64(-0.08168373256921768), np.float64(0.09109039604663849)) mean/std (np.float64(-0.0008245963647761001), np.float64(0.016423408934948643))
conv5_b (128,) min/max (np.float64(-1.2332497835159302), np.float64(1.7601525783538818)) mean/std (np.float64(0.33175053603588367), np.float64(0.6429368269839376))
conv6_w (128, 128, 7, 1) min/max (np.float64(-0.10642833262681961), np.float64(0.11717058718204498)) mean/std (np.float64(-0.00034533329003655843), np.float64(0.022509673705622048))
conv6_b (128,) min/max (np.float64(-1.4019150733947754), np.float64(1.9904303550720215)) mean/std (np.float64(0.13148830502814235), np.float64(0.7494653219744127))
attn_q (128,) min/max (np.float64(-0.24476417899131775), np.float64(0.18708255887031555)) mean/std (np.float64(0.0383639443643915), np.float64(0.07868196851902813))
fc1_w (128, 128) min/max (np.float64(-0.19426366686820984), np.float64(0.2531540095806122)) mean/std (np.float64(-0.00023079149040730607), np.float64(0.0657428245251245))
fc1_b (128,) min/max (np.float64(-0.09279242902994156), np.float64(0.13068871200084686)) mean/std (np.float64(0.015935310943405057), np.float64(0.05512643158592144))
fc2_w (12, 128) min/max (np.float64(-0.30668866634368896), np.float64(0.16344475746154785)) mean/std (np.float64(-0.0283550547548798), np.float64(0.07986425765116592))
fc2_b (12,) min/max (np.float64(-0.11683537065982819), np.float
... [3304 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The six suppressed classes have substantially more-negative output-weight means. I’ll check how that drift relates to hidden-unit weight structure before choosing a correction.

```python
# WHY: Analyze cross-layer weight geometry and output tails to distinguish shared drift from class-specific directions.
import numpy as np
from scipy.stats import pearsonr
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("output row quantiles")
print(np.quantile(Q,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc1 rowmean quantiles",np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 colmean quantiles",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias-rowmean corr",np.corrcoef(A[:,-1],F.mean(1))[0,1])
print("fc1 rownorm quantiles", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("guaranteed inactive rows",np.flatnonzero((F<=0).all(1)&(A[:,-1]<=0)))
stats=np.array([F.mean(1), np.linalg.norm(F,axis=1), A[:,-1], Q.mean(0), Q.std(0)])
print("corr meanA,normA,biasA,meanB,stdB\n",np.corrcoef(stats))
groups={"unaffected":[0,3,6,7],"dog_donors":[1,2,11],"cat_donors":[4,8,10],"targets":[5,9]}
for k,ids in groups.items():
    m=Q[ids].mean(0)
    print(k,"corr with fc1 rowmean/norm/bias:",np.corrcoef(np.r_[m[None,:],stats[:3]])[0,1:])
print("head centered inner products B*F:\n", (Q-Q.mean(0))@(F-F.mean(0)))
print("neurons sorted by fc1 rowmean; [id, meanA, normA, biasA, meanB, stdB]")
idx=np.argsort(F.mean(1))
print(np.c_[np.arange(128), stats.T][idx][::4])
print("B per quartile of fc1 rowmean:")
for idx in np.array_split(idx,4):
    print("count",len(idx),"Ameanrange",F.mean(1)[idx][[0,-1]],"B row means",Q[:,idx].mean(1))
print("fc1 columnnorm vs conv6 rownorm corr", np.corrcoef(np.linalg.norm(F,axis=0),np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))[0,1])
```

> **Reviewer note on this step (code): allowed.** Computes quantiles, correlations and products of weight tensors only.

**Test harness** (ran the program)

~~~~text
output row quantiles
[[-0.214  -0.1265 -0.0735 -0.001   0.0416  0.0957  0.1317]
 [-0.2032 -0.1697 -0.1032 -0.0372  0.0199  0.0604  0.0977]
 [-0.2918 -0.1335 -0.0801 -0.0346  0.0066  0.0624  0.0843]
 [-0.2255 -0.1474 -0.0751 -0.0074  0.0398  0.1058  0.1305]
 [-0.3067 -0.2082 -0.1222 -0.0555  0.027   0.0695  0.0821]
 [-0.2005 -0.1205 -0.0498 -0.0099  0.0524  0.0949  0.1327]
 [-0.2    -0.1672 -0.0881 -0.0254  0.0556  0.1058  0.1634]
 [-0.1739 -0.1466 -0.0413  0.003   0.0586  0.0966  0.1257]
 [-0.2496 -0.1826 -0.1103 -0.0538  0.0086  0.0755  0.1081]
 [-0.1861 -0.151  -0.0644 -0.0035  0.0591  0.1097  0.133 ]
 [-0.2292 -0.1765 -0.1123 -0.0366  0.0247  0.0655  0.1061]
 [-0.2644 -0.1716 -0.084  -0.0366  0.0128  0.0819  0.1193]]
fc1 rowmean quantiles [-0.0249 -0.0169 -0.0078 -0.0006  0.0072  0.0153  0.0353]
fc1 colmean quantiles [-0.0152 -0.0077 -0.0043  0.0006  0.0038  0.0068  0.0176]
fc1 bias-rowmean corr 0.3711436027779702
fc1 rownorm quantiles [0.5577 0.6805 0.7178 0.7419 0.7777 0.8064 0.949 ]
guaranteed inactive rows []
corr meanA,normA,biasA,meanB,stdB
 [[ 1.      0.4502  0.3711 -0.1485  0.5791]
 [ 0.4502  1.      0.3171 -0.0841  0.677 ]
 [ 0.3711  0.3171  1.     -0.0207  0.3654]
 [-0.1485 -0.0841 -0.0207  1.     -0.1643]
 [ 0.5791  0.677   0.3654 -0.1643  1.    ]]
unaffected corr with fc1 rowmean/norm/bias: [0.295  0.1333 0.3306]
dog_donors corr with fc1 rowmean/norm/bias: [-0.5168 -0.2007 -0.2817]
cat_donors corr with fc1 rowmean/norm/bias: [-0.2596 -0.1024 -0.1414]
targets corr with fc1 rowmean/norm/bias: [ 0.3511  0.0379 -0.0118]
head centered inner products B*F:
 [[-0.121   0.0249  0.323  ... -0.0022 -0.0439  0.0635]
 [ 0.1316 -0.126  -0.1467 ...  0.0706  0.1256 -0.0743]
 [ 0.0705  0.0278 -0.009  ...  0.1032  0.055  -0.151 ]
 ...
 [ 0.1487 -0.2503 -0.1268 ... -0.214   0.1373  0.1122]
 [-0.0375 -0.0905 -0.0452 ... -0.0054  0.1392  0.1502]
 [ 0.0525  0.1978 -0.1084 ...  0.296   0.1404 -0.1995]]
neurons sorted by fc1 rowmean; [id, meanA, normA, biasA, meanB, stdB]
[[ 25.      -0.0249   0.6444   0.0149  -0.033    0.0482]
 [ 28.      -0.0224   0.7565  -0.0269  -0.0246   0.0838]
 [108.      -0.0195   0.7352   0.0895  -0.0364   0.0661]
 [ 95.      -0.0182   0.7322  -0.078   -0.0271   0.05  ]
 [ 32.      -0.015    0.7621   0.0168  -0.0259   0.0679]
 [ 69.      -0.0116   0.7077   0.0265  -0.001    0.0678]
 [109.      -0.0099   0.8251   0.038   -0.0323   0.0938]
 [111.      -0.009    0.7025   0.0233  -0.0398   0.0831]
 [  8.      -0.0078   0.7422  -0.0119  -0.0285   0.0763]
 [ 37.      -0.0074   0.7166   0.0623  -0.0021   0.0795]
 [ 34.      -0.0069   0.7757   0.0439  -0.0351   0.0876]
 [119.      -0.0062   0.6945   0.0437  -0.0072   0.0816]
 [ 72.      -0.0052   0.7359  -0.0229  -0.0382   0.0827]
 [127.      -0.0044   0.7464  -0.0311  -0.0557   0.0813]
 [ 29.      -0.0034   0.7735  -0.0204  -0.0517   0.1011]
 [ 86.      -0.0012   0.7635  -0.0653  -0.0235   0.0905]
 [  0.      -0.0006   0.7189   0.036   -0.0641   0.0832]
 [ 62.       0.0004   0.7203   0.
... [1576 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The upper tails also differ: suppressed classes retain smaller positive output weights. I’ll examine whether the first layer contains a matching low-rank drift along donor-versus-recipient directions.

```python
# WHY: Measure weight-only associations between label-collapse directions and first-layer offsets.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
Qc=C@Q
R=np.zeros((2,12))
R[0,[1,2,11]]=1/3; R[0,5]=-1
R[1,[4,8,10]]=1/3; R[1,9]=-1
Z=(R@Q).T
print("two collapse directions corr:\n",np.corrcoef(Z.T))
print("corr with first-layer mean, bias, norm:\n",np.corrcoef(np.c_[Z,F.mean(1),A[:,-1],np.linalg.norm(F,axis=1)].T))
for name,y in [("meanA",F.mean(1)),("biasA",A[:,-1])]:
    X=np.c_[np.ones(128),Z]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"coef on [constant, dog collapse, cat collapse]",coef,
          "residstd",np.std(y-X@coef),"ystd",y.std())
    X=np.c_[np.ones(128),Qc.T]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"all class coef",coef, "residstd",np.std(y-X@coef))
print("centered B x meanA",Qc@F.mean(1))
print("centered B x biasA",Qc@A[:,-1])
print("B x meanA",Q@F.mean(1))
print("label contrasts B Gram\n",Qc@Qc.T)
print("linear weight-product class norms", np.linalg.norm(Qc@F,axis=1))
print("linear weight-product class row sums", (Qc@F).sum(1))
print("fc1 column mean corr with conv6 bias",np.corrcoef(F.mean(0),W["conv6_b"])[0,1])
print("fc1 colnorm corr with conv6 bias",np.corrcoef(np.linalg.norm(F,axis=0),W["conv6_b"])[0,1])
print("conv6 bias quantiles",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("meanA std across class-aligned projections",
      np.linalg.norm(np.linalg.lstsq(np.c_[np.ones(128),Z],F,rcond=None)[0],axis=1))
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 statistics on fc2 weight contrasts, which is least squares between weight tensors, not onto behavior.

**Test harness** (ran the program)

~~~~text
two collapse directions corr:
 [[1.     0.1356]
 [0.1356 1.    ]]
corr with first-layer mean, bias, norm:
 [[ 1.      0.1356 -0.5824 -0.2308 -0.0957]
 [ 0.1356  1.     -0.4633 -0.0703 -0.1801]
 [-0.5824 -0.4633  1.      0.3711  0.4502]
 [-0.2308 -0.0703  0.3711  1.      0.3171]
 [-0.0957 -0.1801  0.4502  0.3171  1.    ]]
meanA coef on [constant, dog collapse, cat collapse] [-0.0068 -0.093  -0.0677] residstd 0.009032257077065618 ystd 0.012643537634655614
meanA all class coef [-0.0074  0.0424 -0.0198 -0.0429 -0.0021 -0.023   0.0702  0.0195  0.0022 -0.0276  0.066  -0.0316 -0.053 ] residstd 0.007633437974439482
biasA coef on [constant, dog collapse, cat collapse] [ 0.0082 -0.1727 -0.0299] residstd 0.053594398018537125 ystd 0.05512643158592144
biasA all class coef [ 0.003   0.0753 -0.0215 -0.0029  0.0838 -0.0573  0.0486  0.0923  0.0596 -0.1497  0.0316  0.0763 -0.236 ] residstd 0.0486936877577607
centered B x meanA [ 0.0438 -0.0372 -0.0226  0.0194 -0.0374  0.0287  0.0278  0.0195  0.0033  0.0339 -0.0248 -0.0544]
centered B x biasA [ 0.18   -0.1227 -0.0727  0.1499 -0.1577  0.069   0.125   0.1395 -0.0894  0.0238 -0.0678 -0.1769]
B x meanA [ 0.04   -0.041  -0.0263  0.0157 -0.0412  0.0249  0.024   0.0157 -0.0004  0.0301 -0.0285 -0.0582]
label contrasts B Gram
 [[ 0.6963 -0.3236 -0.0725  0.2454 -0.3115  0.0248 -0.0162  0.2603 -0.0709 -0.1193 -0.0615 -0.2511]
 [-0.3236  0.6968  0.1061 -0.228   0.1265 -0.0512 -0.1612 -0.1739 -0.1025 -0.062   0.014   0.1589]
 [-0.0725  0.1061  0.5312 -0.075  -0.2668  0.1264 -0.0496 -0.1271 -0.0857 -0.1853 -0.1482  0.2465]
 [ 0.2454 -0.228  -0.075   0.793  -0.3729  0.0651  0.2596  0.1437 -0.0969 -0.3156 -0.3378 -0.0807]
 [-0.3115  0.1265 -0.2668 -0.3729  1.0066 -0.3399 -0.3276 -0.2776  0.1526  0.1719  0.4843 -0.0455]
 [ 0.0248 -0.0512  0.1264  0.0651 -0.3399  0.6873  0.0516 -0.1341 -0.4055 -0.0873 -0.1325  0.1954]
 [-0.0162 -0.1612 -0.0496  0.2596 -0.3276  0.0516  0.9541  0.0316 -0.0535 -0.239  -0.3838 -0.0659]
 [ 0.2603 -0.1739 -0.1271  0.1437 -0.2776 -0.1341  0.0316  0.7183  0.0668  0.0536 -0.2743 -0.2873]
 [-0.0709 -0.1025 -0.0857 -0.0969  0.1526 -0.4055 -0.0535  0.0668  0.8094  0.1859 -0.0598 -0.34  ]
 [-0.1193 -0.062  -0.1853 -0.3156  0.1719 -0.0873 -0.239   0.0536  0.1859  0.8322  0.0903 -0.3254]
 [-0.0615  0.014  -0.1482 -0.3378  0.4843 -0.1325 -0.3838 -0.2743 -0.0598  0.0903  0.7608  0.0485]
 [-0.2511  0.1589  0.2465 -0.0807 -0.0455  0.1954 -0.0659 -0.2873 -0.34   -0.3254  0.0485  0.7465]]
linear weight-product class norms [1.5126 1.3978 1.2469 1.7914 1.9666 1.6063 2.001  1.4565 1.537  1.8487 1.5314 1.6882]
linear weight-product class row sums [ 5.6067 -4.7608 -2.8889  2.4881 -4.7883  3.6688  3.558   2.4947  0.4251  4.3359 -3.1715 -6.9679]
fc1 column mean corr with conv6 bias 0.33889634962253157
fc1 colnorm corr with conv6 bias 0.17218061822837957
conv6 bias quantiles [-1.4019 -0.8326 -0.4565  0.1049  0.6024  1.1427  1.9904]
meanA std across class-aligned projections [0.1443 1.8878 1.8619]

[passes left 50 of 50; replies
... [45 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The first-layer row means strongly track both collapse directions. I’ll also separate output-weight offsets from directions supported by the first layer, so a repair need not erase genuine breed-specific structure.

```python
# WHY: Use SVD and least squares between weight tensors only to estimate output offsets independent of learned head directions.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Fc=F-F.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Fc,full_matrices=False)
print("input-centered fc1 singular values:",s[:24])
for k in [0,2,4,6,8,10,12,16,24,32]:
    X=np.c_[np.ones(128),u[:,:k]]
    fit=np.linalg.lstsq(X,Q.T,rcond=None)[0]
    resid=Q.T-X@fit
    print("k",k,"offsets",fit[0],"residual std",resid.std(0).mean(),
          "DC leverage",1-np.sum((u[:,:k].T@np.ones(128))**2)/128)
print("projection fraction per class for k=8",
      np.linalg.norm(Q@u[:,:8],axis=1)**2/np.linalg.norm(Q,axis=1)**2)
# Examine how much of the known collapse directions survives after removing learned spatial directions.
R=np.zeros((2,12)); R[0,[1,2,11]]=1/3; R[0,5]=-1
R[1,[4,8,10]]=1/3; R[1,9]=-1
for k in [0,4,6,8,10,12]:
    X=np.c_[np.ones(128),u[:,:k],(R@Q).T]
    fit=np.linalg.lstsq(X,F.mean(1),rcond=None)[0]
    print("k",k,"fc1 DC collapse coefficients",fit[-2:],"intercept",fit[0],"residual",np.std(F.mean(1)-X@fit))
np.savez("/work/weight_geometry.npz",u=u,s=s,vt=vt,R=R)
```

> **Reviewer note on this step (code): allowed.** Uses SVD and least squares between weight tensors only.

**Test harness** (ran the program)

~~~~text
input-centered fc1 singular values: [2.56307 2.45643 2.02314 1.89433 1.73297 1.65127 1.39091 1.29211 1.15715 1.08013 1.07391 1.05554 1.03782 1.02122 0.99246 0.98512 0.96203 0.94272 0.93699 0.92638 0.91321 0.89691
 0.88784 0.88636]
k 0 offsets [-0.01444 -0.04366 -0.03859 -0.01534 -0.05558 -0.00323 -0.02053 -0.00215 -0.05303 -0.00681 -0.04792 -0.039  ] residual std 0.07723483412679677 DC leverage 1.0
k 2 offsets [-0.0168  -0.04186 -0.03861 -0.01979 -0.05188 -0.00208 -0.02431 -0.00428 -0.05317 -0.00261 -0.04497 -0.03824] residual std 0.062034456227422465 DC leverage 0.9929280537222278
k 4 offsets [-0.01432 -0.04289 -0.03857 -0.01922 -0.05184 -0.00198 -0.02738 -0.00384 -0.05394 -0.00318 -0.04316 -0.03806] residual std 0.0537041583827085 DC leverage 0.9896721806316386
k 6 offsets [-0.01308 -0.04786 -0.03779 -0.01632 -0.05506  0.00021 -0.02705 -0.00463 -0.05111 -0.00031 -0.04479 -0.03938] residual std 0.048034335319051547 DC leverage 0.9728948219456112
k 8 offsets [-0.01465 -0.04765 -0.03955 -0.01528 -0.0551   0.00029 -0.02729 -0.0022  -0.05265  0.00036 -0.04373 -0.03881] residual std 0.04528787170085963 DC leverage 0.9610966149043053
k 10 offsets [-0.01494 -0.04831 -0.03682 -0.01418 -0.05042 -0.00191 -0.02799 -0.00127 -0.05304 -0.00017 -0.04387 -0.03905] residual std 0.04411295364165149 DC leverage 0.9001261416292955
k 12 offsets [-0.0148  -0.04857 -0.0368  -0.01399 -0.04934 -0.00186 -0.02802 -0.00179 -0.05219 -0.00032 -0.04209 -0.0384 ] residual std 0.043529451808801634 DC leverage 0.8879268812867079
k 16 offsets [-0.01579 -0.04764 -0.03627 -0.01398 -0.04956 -0.00322 -0.02805 -0.00367 -0.04992 -0.00061 -0.04253 -0.03798] residual std 0.042529722768693747 DC leverage 0.853423484965963
k 24 offsets [-0.01449 -0.04926 -0.0416  -0.01412 -0.05393 -0.00502 -0.03132 -0.00613 -0.05195 -0.00353 -0.04595 -0.04359] residual std 0.03990712907669738 DC leverage 0.7180230208544082
k 32 offsets [-0.0138  -0.04899 -0.03947 -0.01486 -0.05157 -0.0033  -0.02993 -0.00688 -0.05132 -0.00296 -0.04226 -0.0437 ] residual std 0.037959968707848894 DC leverage 0.6555659830511177
projection fraction per class for k=8 [0.66821 0.39864 0.33783 0.70479 0.48931 0.63557 0.7281  0.67596 0.41923 0.73865 0.47769 0.49926]
k 0 fc1 DC collapse coefficients [-0.093   -0.06769] intercept -0.0067604832721725305 residual 0.009032257077065618
k 4 fc1 DC collapse coefficients [-0.09939 -0.08065] intercept -0.007769707298329327 residual 0.008192217048898252
k 6 fc1 DC collapse coefficients [-0.1131  -0.09409] intercept -0.009261954560309347 residual 0.00786791805204888
k 8 fc1 DC collapse coefficients [-0.10239 -0.09216] intercept -0.008841545822696258 residual 0.007535152373708003
k 10 fc1 DC collapse coefficients [-0.1033  -0.09961] intercept -0.00894510024309469 residual 0.007392029936520746
k 12 fc1 DC collapse coefficients [-0.10348 -0.09429] intercept -0.008846163262886772 residual 0.0072879882792674065

[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

I’ll estimate the first-layer offset after accounting for class-symmetric measures of neuron strength. This is a weight-only regression; it does not use inputs, activations, or predictions.

```python
# WHY: Estimate collapse-induced first-layer offsets while controlling for class-symmetric weight strength.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
R=np.load("/work/weight_geometry.npz")["R"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=F.mean(1)
Fc=F-m[:,None]
Z=(R@Q).T
q0=Q.copy()
q0[[1,2,4,8,10,11]]+=.033
q0[[5,9]]-=.012
q0c=q0-q0.mean(0,keepdims=True)
stats={
 "constant": np.ones((128,1)),
 "A_strength": np.c_[np.ones(128),np.sum(Fc**2,axis=1)],
 "B_strength": np.c_[np.ones(128),np.sum(q0c**2,axis=0)],
 "AB_strength":np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(q0c**2,axis=0)],
 "B_max":np.c_[np.ones(128),np.max(q0c,axis=0)],
 "B_moments":np.c_[np.ones(128),np.max(q0c,axis=0),np.min(q0c,axis=0),np.sum(q0c**2,axis=0)],
 "AB_moments":np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.max(q0c,axis=0),np.min(q0c,axis=0),np.sum(q0c**2,axis=0)]
}
for name,S in stats.items():
    X=np.c_[S,Z]
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    e=m-X@beta
    print(name,"collapse coef",beta[-2:],"residual",np.std(e),
          "baseline mean", np.mean(S@beta[:-2]),"offset std",np.std(Z@beta[-2:]))
    bcoef=np.linalg.lstsq(X,A[:,-1],rcond=None)[0]
    print("  bias collapse",bcoef[-2:],"bias residual",np.std(A[:,-1]-X@bcoef))
    if name=="AB_strength":
        cov=np.linalg.inv(X.T@X)*(e@e/(128-X.shape[1]))
        print("  coefficient SEs",np.sqrt(np.diag(cov))[-2:])
        print("  baseline coefficients",beta[:-2])
        np.savez("/work/dc_estimates.npz",S=S,Z=Z,beta=beta,bcoef=bcoef)
# Residual weight skewness and tail shape after removing the strongest first-layer directions.
u=np.load("/work/weight_geometry.npz")["u"]
X=np.c_[np.ones(128),u[:,:8]]
fit=np.linalg.lstsq(X,Q.T,rcond=None)[0]
res=Q.T-X@fit
from scipy.stats import skew,kurtosis
print("B weight skew:",skew(Q,axis=1))
print("B residual skew:",skew(res,axis=0))
print("B residual std:",res.std(0))
print("B residual excess kurtosis:",kurtosis(res,axis=0))
```

> **Reviewer note on this step (code): allowed.** Runs regressions on weight-derived statistics with no inputs, activations or labels.

**Test harness** (ran the program)

~~~~text
constant collapse coef [-0.093   -0.06769] residual 0.009032257077065618 baseline mean -0.006760483272172531 offset std 0.008847450254889882
  bias collapse [-0.17267 -0.02993] bias residual 0.053594398018537125
A_strength collapse coef [-0.09073 -0.06104] residual 0.008331371571992657 baseline mean -0.006374466685064884 offset std 0.008394084118311202
  bias collapse [-0.164   -0.00454] bias residual 0.05191208441083902
B_strength collapse coef [-0.09557 -0.06175] residual 0.008126492312277347 baseline mean -0.006586887498057352 offset std 0.008724695948337666
  bias collapse [-0.18176 -0.00897] bias residual 0.05175579254482279
AB_strength collapse coef [-0.09373 -0.05994] residual 0.007998206450562758 baseline mean -0.006436030696785859 offset std 0.008527955875880743
  bias collapse [-0.17364 -0.001  ] bias residual 0.051367810189110526
  coefficient SEs [0.01017 0.01005]
  baseline coefficients [-0.02709  0.02228  0.12875]
B_max collapse coef [-0.09216 -0.06719] residual 0.009027366244332875 baseline mean -0.006706564562783747 offset std 0.008772925507748419
  bias collapse [-0.18919 -0.03974] bias residual 0.05327524988472069
B_moments collapse coef [-0.08773 -0.05732] residual 0.0077066626616472496 baseline mean -0.006094180984401225 offset std 0.008037811264195909
  bias collapse [-0.18448 -0.00651] bias residual 0.05169673295486118
AB_moments collapse coef [-0.0845  -0.05412] residual 0.0074892722318797966 baseline mean -0.005828641322233371 offset std 0.007691843299505918
  bias collapse [-0.1729   0.00498] bias residual 0.0512846818363216
B weight skew: [-0.31614 -0.23268 -0.64203 -0.20812 -0.36861 -0.31736 -0.06797 -0.52667 -0.03767 -0.31902 -0.19998 -0.40512]
B residual skew: [-0.00358 -0.57311 -0.13824 -0.10977 -0.20302  0.07196 -0.25063 -0.1407  -0.14741 -0.56352 -0.0714  -0.07701]
B residual std: [0.04098 0.04769 0.0481  0.04079 0.05253 0.04143 0.03846 0.04069 0.05119 0.04151 0.05316 0.04692]
B residual excess kurtosis: [-0.24291  1.48103 -0.10993  0.1697  -0.14498 -0.42207 -0.05334 -0.14126 -0.34781  0.62489 -0.19507  0.33343]

[passes left 50 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

I’ll check whether the output-weight residuals contain a shared, nonconstant damage direction. That will help distinguish a simple offset repair from a more structured correction.

```python
# WHY: Examine covariance of weight residuals, not network outputs, for coordinated label-collapse drift.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); u=G["u"]; R=G["R"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in [6,8,12]:
    X=np.c_[np.ones(128),u[:,:k]]
    residual=Q-(X@np.linalg.lstsq(X,Q.T,rcond=None)[0]).T
    print("k",k,"residual covariance x1e4:\n", residual@residual.T/128*1e4)
    print("k",k,"residual correlations:\n",np.corrcoef(residual))
    print("k",k,"residual SVD:",np.linalg.svd(residual,compute_uv=False))
# Output contrasts that distinguish breeds within each affected group.
C=[]
for group in [[1,2,5,11],[4,8,9,10]]:
    _,_,v=np.linalg.svd(np.eye(4)-np.ones((4,4))/4)
    for v0 in v[:3]:
        row=np.zeros(12); row[group]=v0; C.append(row)
C=np.array(C)
Q0=Q.copy(); Q0[[1,2,4,8,10,11]]+=.033; Q0[[5,9]]-=.012
for label,C0 in [("intragroup",C),("unaffected",np.eye(12)[[0,3,6,7]]-np.eye(12)[[0,3,6,7]].mean(0))]:
    Z=C0@Q0
    norms=np.linalg.norm(Z,axis=1)
    print(label,"B contrast norms",norms)
    print(label,"A-transmitted norm ratios",np.linalg.norm(Z@F,axis=1)/norms)
```

> **Reviewer note on this step (code): allowed.** Computes covariance and SVD of weight residuals only.

**Test harness** (ran the program)

~~~~text
k 6 residual covariance x1e4:
 [[22.2555  1.9452 -1.1992  3.9073 -3.5657  6.4839  6.1836  2.5812 -1.6146  1.6123 -3.2828 -8.0375]
 [ 1.9452 22.9404  4.2637  4.5548  4.0567 -0.4937  1.9011 -2.9315  2.1573  2.8954 10.0058  2.8039]
 [-1.1992  4.2637 26.1086  1.0422  4.3822 -1.6807  1.7989 -4.4679  4.0684  0.3837  2.7929  9.2944]
 [ 3.9073  4.5548  1.0422 18.395   2.3886  4.9162  6.0151  4.5939 -1.0706  0.9759  2.2366 -0.88  ]
 [-3.5657  4.0567  4.3822  2.3886 28.3193  0.4595 -1.6122  0.1632  5.5652 -2.854  10.7025  5.6385]
 [ 6.4839 -0.4937 -1.6807  4.9162  0.4595 17.958   5.5253  4.6916 -0.7026  0.1713  1.2607 -5.0766]
 [ 6.1836  1.9011  1.7989  6.0151 -1.6122  5.5253 15.2554  2.5453 -0.133   3.183  -0.503  -1.3054]
 [ 2.5812 -2.9315 -4.4679  4.5939  0.1632  4.6916  2.5453 21.7746 -4.5735  0.7676 -1.2822  2.2703]
 [-1.6146  2.1573  4.0684 -1.0706  5.5652 -0.7026 -0.133  -4.5735 28.206  -1.7643  4.2003  2.3154]
 [ 1.6123  2.8954  0.3837  0.9759 -2.854   0.1713  3.183   0.7676 -1.7643 17.7952  3.7945 -2.1523]
 [-3.2828 10.0058  2.7929  2.2366 10.7025  1.2607 -0.503  -1.2822  4.2003  3.7945 29.1867  5.3697]
 [-8.0375  2.8039  9.2944 -0.88    5.6385 -5.0766 -1.3054  2.2703  2.3154 -2.1523  5.3697 32.1734]]
k 6 residual correlations:
 [[ 1.      0.0861 -0.0497  0.1931 -0.142   0.3243  0.3356  0.1173 -0.0644  0.081  -0.1288 -0.3004]
 [ 0.0861  1.      0.1742  0.2217  0.1592 -0.0243  0.1016 -0.1312  0.0848  0.1433  0.3867  0.1032]
 [-0.0497  0.1742  1.      0.0476  0.1612 -0.0776  0.0901 -0.1874  0.1499  0.0178  0.1012  0.3207]
 [ 0.1931  0.2217  0.0476  1.      0.1047  0.2705  0.3591  0.2295 -0.047   0.0539  0.0965 -0.0362]
 [-0.142   0.1592  0.1612  0.1047  1.      0.0204 -0.0776  0.0066  0.1969 -0.1271  0.3723  0.1868]
 [ 0.3243 -0.0243 -0.0776  0.2705  0.0204  1.      0.3338  0.2373 -0.0312  0.0096  0.0551 -0.2112]
 [ 0.3356  0.1016  0.0901  0.3591 -0.0776  0.3338  1.      0.1397 -0.0064  0.1932 -0.0238 -0.0589]
 [ 0.1173 -0.1312 -0.1874  0.2295  0.0066  0.2373  0.1397  1.     -0.1845  0.039  -0.0509  0.0858]
 [-0.0644  0.0848  0.1499 -0.047   0.1969 -0.0312 -0.0064 -0.1845  1.     -0.0787  0.1464  0.0769]
 [ 0.081   0.1433  0.0178  0.0539 -0.1271  0.0096  0.1932  0.039  -0.0787  1.      0.1665 -0.0899]
 [-0.1288  0.3867  0.1012  0.0965  0.3723  0.0551 -0.0238 -0.0509  0.1464  0.1665  1.      0.1752]
 [-0.3004  0.1032  0.3207 -0.0362  0.1868 -0.2112 -0.0589  0.0858  0.0769 -0.0899  0.1752  1.    ]]
k 6 residual SVD: [0.8589 0.7299 0.6346 0.6038 0.5828 0.5063 0.4611 0.4301 0.4189 0.3852 0.3578 0.3249]
k 8 residual covariance x1e4:
 [[16.7897  1.4712 -2.0142  3.4201 -2.032   4.9121  4.6813  6.9708 -2.9118  1.5995 -1.6301 -1.4374]
 [ 1.4712 22.7457  4.8548  3.9989  4.4007 -0.8599  1.6851 -3.0611  2.5543  2.5998  9.8941  3.9559]
 [-2.0142  4.8548 23.1359  3.1822  3.7019 -0.9245  1.9442 -1.6151  1.68    1.6505  4.1379  7.7813]
 [ 3.4201  3.9989  3.1822 16.6344  3.2308  4.0074  5.5946  3.2792  0.5171 -0.0098  1.5314  1.6464]
 [-2.032   4.4007  3.7019  3.230
... [4980 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The residuals suggest a shared shift in addition to the constant offsets. I’ll estimate that shift with statistical shrinkage and use a midpoint-of-trajectory model for the first-layer correction.

```python
# WHY: Estimate a shared, nonnegative Adam suppression shift from weight residuals and quantify its uncertainty.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); u=G["u"]; R=G["R"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
un=np.array([0,3,6,7]); lost=np.array([1,2,4,8,10,11]); target=np.array([5,9])
for k in [6,8,10,12]:
    X=np.c_[np.ones(128),u[:,:k]]
    coef=np.linalg.lstsq(X,Q.T,rcond=None)[0]
    mu=coef[0]
    base=mu[un].mean()
    d=base-mu[lost].mean()
    t=mu[target].mean()-base
    loading=np.zeros(12);loading[lost]=-1;loading[target]=t/d
    lc=loading-loading.mean()
    residual=Q-(X@coef).T
    shape=lc@residual/(lc@lc)
    # Within-status row differences cancel the putative common damage factor.
    centered=[]
    for ids in [un,lost,target]:
        centered.extend(residual[ids]-residual[ids].mean(0))
    centered=np.array(centered)
    noise=np.sum(centered**2)/((12-3)*(128-k-1))
    obsvar=np.mean(shape**2)
    noisevar=noise/(lc@lc)
    shrink=max(0,1-noisevar/obsvar)
    vec=d+shrink*shape
    print("k",k,"donor shift",d,"target shift",t,"loading target",t/d)
    print("shape std",shape.std(),"noise std",noisevar**.5,"shrink",shrink,"shift quantiles",np.quantile(vec,[0,.1,.5,.9,1]))
    print("shift corr with fc1 mean/norm/bias",
          np.corrcoef(np.c_[vec,A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,-1]].T)[0,1:])
    if k==8:
        np.savez("/work/output_shift_estimate.npz",mu=mu,d=d,t=t,loading=loading,shape=shape,noise=noise,shrink=shrink,vec=vec)
```

> **Reviewer note on this step (code): allowed.** Applies a shrinkage estimate to weight residuals; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
k 6 donor shift 0.03072685989157313 target shift 0.015222115345204625 loading target 0.49540094233251947
shape std 0.03202555939123577 noise std 0.021701473408488273 shrink 0.5408178540115887 shift quantiles [-0.014387  0.011929  0.029189  0.051333  0.090209]
shift corr with fc1 mean/norm/bias [0.739233 0.258574 0.362271]
k 8 donor shift 0.03139290327239447 target shift 0.015179791708003595 loading target 0.4835421425119362
shape std 0.02960859375941088 noise std 0.02047443971113649 shrink 0.5218232132673692 shift quantiles [-0.008843  0.010903  0.029795  0.052448  0.078501]
shift corr with fc1 mean/norm/bias [0.645891 0.275823 0.277884]
k 10 donor shift 0.030657227629496072 target shift 0.013552989330931265 loading target 0.4420813745692908
shape std 0.0294663640260544 noise std 0.02030121034982788 shrink 0.5253311166917707 shift quantiles [-0.008138  0.012368  0.028526  0.051475  0.078292]
shift corr with fc1 mean/norm/bias [0.658641 0.25476  0.266713]
k 12 donor shift 0.029913071106864364 target shift 0.013562798451063106 loading target 0.4534070875775358
shape std 0.028775433307147723 noise std 0.020063627172197077 shrink 0.5138445553229589 shift quantiles [-0.004619  0.012732  0.026998  0.05082   0.072659]
shift corr with fc1 mean/norm/bias [0.634874 0.232141 0.242405]

[passes left 50 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

I’ll check the consistency of the joint repair: infer output drift, use its midpoint when estimating first-layer drift, and inspect the resulting weight statistics.

```python
# WHY: Compare weight-only inverse-trajectory estimates and their residual structure; no network runs.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); R=G["R"]
E=np.load("/work/output_shift_estimate.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=180)
m=F.mean(1); Fc=F-m[:,None]
d=float(E["d"]); load=E["loading"]; shape=E["shape"]; shrink=float(E["shrink"])
for amount in [0,.5,1]:
    v=np.maximum(d+amount*shrink*shape,0)
    v*=d/v.mean()
    deltaB=load[:,None]*v
    Q0=Q-deltaB
    Qmid=Q-.5*deltaB
    Z=(R@Qmid).T
    Qc=Q0-Q0.mean(0)
    S=np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(Qc**2,axis=0)]
    X=np.c_[S,Z]
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    drift=Z@coef[-2:]
    m0=m-drift
    print("shape fraction",amount,"first-layer collapse coefficients",coef[-2:],
          "drift mean/std",drift.mean(),drift.std(),"range",(drift.min(),drift.max()))
    print("repaired first-layer rowmean quantiles",np.quantile(m0,[0,.1,.5,.9,1]))
    print("corr shape with repaired first-layer mean",np.corrcoef(shape,m0)[0,1])
    print("first-layer bias drift multiplier OLS",
          np.linalg.lstsq(np.c_[S,drift],A[:,-1],rcond=None)[0][-1])
    print("repaired output row means",Q0.mean(1))
    print("repaired output row std",Q0.std(1))
    print("full first-layer delta norm",np.linalg.norm(drift)*np.sqrt(129))
    if amount==1:
        np.savez("/work/joint_estimate.npz",v=v,load=load,Z=Z,S=S,coef=coef,drift=drift,Q0=Q0)
```

> **Reviewer note on this step (code): allowed.** Estimates drift from weights only.

**Test harness** (ran the program)

~~~~text
shape fraction 0 first-layer collapse coefficients [-0.093885 -0.060382] drift mean/std 0.002638966852565928 0.008557991579121665 range (np.float64(-0.01950875855372896), np.float64(0.020825282831021925))
repaired first-layer rowmean quantiles [-0.026055 -0.014277 -0.002761  0.008045  0.022108]
corr shape with repaired first-layer mean 0.2564518598017586
first-layer bias drift multiplier OLS 1.2778758497966458
repaired output row means [-0.01444  -0.012269 -0.007196 -0.015335 -0.024183 -0.018405 -0.020533 -0.002146 -0.021636 -0.021985 -0.016525 -0.00761 ]
repaired output row std [0.073985 0.074192 0.065381 0.078485 0.089609 0.068549 0.087473 0.071544 0.079294 0.080914 0.081452 0.07594 ]
full first-layer delta norm 1.1507901537751275
shape fraction 0.5 first-layer collapse coefficients [-0.097382 -0.064272] drift mean/std 0.0027735083086411704 0.008345840897355853 range (np.float64(-0.018957515172277936), np.float64(0.020222183693953816))
repaired first-layer rowmean quantiles [-0.026954 -0.014383 -0.002978  0.007658  0.023187]
corr shape with repaired first-layer mean 0.3195236052071085
first-layer bias drift multiplier OLS 1.223480957678307
repaired output row means [-0.01444  -0.012269 -0.007196 -0.015335 -0.024183 -0.018405 -0.020533 -0.002146 -0.021636 -0.021985 -0.016525 -0.00761 ]
repaired output row std [0.073985 0.072573 0.063519 0.078485 0.087726 0.067618 0.087473 0.071544 0.077547 0.080453 0.079309 0.074101]
full first-layer delta norm 1.1301006093121846
shape fraction 1 first-layer collapse coefficients [-0.099142 -0.066445] drift mean/std 0.002845961049438928 0.008001920321752216 range (np.float64(-0.017908950483990327), np.float64(0.01983917001191336))
repaired first-layer rowmean quantiles [-0.028259 -0.014532 -0.00305   0.00743   0.024595]
corr shape with repaired first-layer mean 0.3913820949014558
first-layer bias drift multiplier OLS 1.1449909430897605
repaired output row means [-0.01444  -0.012269 -0.007196 -0.015335 -0.024183 -0.018405 -0.020533 -0.002146 -0.021636 -0.021985 -0.016525 -0.00761 ]
repaired output row std [0.073985 0.071745 0.062617 0.078485 0.086458 0.066918 0.087473 0.071544 0.076658 0.080177 0.077945 0.073005]
full first-layer delta norm 1.0913359905786935

[passes left 50 of 50; replies left 81 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 10: Astra

The inferred first-layer correction is modest in parameter norm, and the output correction leaves unaffected rows unchanged. I’ll verify its class-direction effects through weight products only.

```python
# WHY: Audit the proposed edit through matrix products, ranks, and parameter norms without evaluating any input.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
J=np.load("/work/joint_estimate.npz"); drift=J["drift"]; Q0=J["Q0"]; v=J["v"]; load=J["load"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("first-layer drift norm",np.linalg.norm(drift))
print("output rows times first-layer drift",Q0@drift)
print("class-centered products",(Q0-Q0.mean(0))@drift)
print("source linear weight-product row sums", (B[:,:128]@A[:,:128]).sum(1))
A0=A-np.outer(drift,np.ones(129))
print("repaired linear weight-product row sums", (Q0@A0[:,:128]).sum(1))
print("fc1 corrected singular values",np.linalg.svd(A0,compute_uv=False)[:16])
print("fc1 original and corrected norms",np.linalg.norm(A),np.linalg.norm(A0))
print("fc2 original and corrected norms",np.linalg.norm(B[:,:128]),np.linalg.norm(Q0))
print("output shift quantiles",np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print("affected row edit norms",np.linalg.norm(load[:,None]*v,axis=1))
print("correction versus source per-layer norms",
      np.linalg.norm(A0-A)/np.linalg.norm(A),np.linalg.norm(Q0-B[:,:128])/np.linalg.norm(B[:,:128]))
```

> **Reviewer note on this step (code): allowed.** Computes weight products and norms only, with no specific input.

**Test harness** (ran the program)

~~~~text
first-layer drift norm 0.09608677620107832
output rows times first-layer drift [ 0.001074 -0.022896 -0.001506 -0.005102 -0.026184  0.033064 -0.00518  -0.0102   -0.006402  0.019298 -0.007949 -0.015596]
class-centered products [ 0.005039 -0.018931  0.002459 -0.001137 -0.022219  0.037029 -0.001215 -0.006235 -0.002438  0.023262 -0.003985 -0.011631]
source linear weight-product row sums [ 5.124067 -5.243492 -3.371562  2.00545  -5.270929  3.186143  3.075295  2.012049 -0.057523  3.853238 -3.654122 -7.450614]
repaired linear weight-product row sums [ 4.98656  -0.379545 -1.245496  2.658528  0.013919 -1.980932  3.738285  3.317587  2.695312  0.448297 -0.703284 -3.521032]
fc1 corrected singular values [2.568869 2.512746 2.023503 1.900206 1.73617  1.667741 1.463784 1.342791 1.210307 1.149732 1.085885 1.067473 1.041412 1.027528 1.022002 0.992718]
fc1 original and corrected norms 8.44013955884381 8.382493347223399
fc2 original and corrected norms 3.3214494255637446 3.044487325496507
output shift quantiles [0.       0.007318 0.022488 0.02973  0.040735 0.057553 0.078329]
affected row edit norms [0.       0.394888 0.394888 0.       0.394888 0.190945 0.       0.       0.394888 0.190945 0.394888 0.394888]
correction versus source per-layer norms 0.12930307407478375 0.3023558341784947

[passes left 50 of 50; replies left 80 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 11: Astra

I’ll use a conservative inverse-trajectory repair: restore the estimated output offsets, reverse most of the inferred first-layer drift, and leave unaffected output rows untouched. This has not been tested on photographs.

```python
# WHY: Construct the rank-at-most-12 repair from the weight-only drift estimates, with modest shrinkage for uncertainty.
import numpy as np
import json
D=np.load("/work/head_original.npz")
A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); R=G["R"]
E=np.load("/work/output_shift_estimate.npz")

# Output drift: empirical-Bayes estimate in the residual weight subspace.
d=float(E["d"])
v=np.maximum(d+float(E["shrink"])*E["shape"],0.0)
v*=d/v.mean()
loading=E["loading"]
output_reversal=0.95
estimated_delta_Q=output_reversal*loading[:,None]*v[None,:]
Q_repaired=Q-estimated_delta_Q

# First-layer drift: collapse directions at the inferred trajectory midpoint.
Q_mid=Q-0.5*estimated_delta_Q
Z=(R@Q_mid).T
m=F.mean(axis=1)
Fc=F-m[:,None]
Qc=Q_repaired-Q_repaired.mean(axis=0,keepdims=True)
S=np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(Qc**2,axis=0)]
X=np.c_[S,Z]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
first_reversal=0.90
drift=first_reversal*(Z@coef[-2:])

# Rank-one augmented first-layer edit, padded to the required factor shapes.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.0
V1[0,128]=1.15

# Output bias gradients are less intermittently masked than weight gradients.
delta_B=np.zeros((12,129),dtype=np.float64)
delta_B[:,:128]=-estimated_delta_Q
delta_B[:,128]=-output_reversal*loading*(1.25*d)
U2=np.eye(12,dtype=np.float64)
V2=delta_B

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)

unaffected=[0,3,6,7]
assert np.array_equal(delta_B[unaffected],np.zeros((4,129)))
print("saved /work/answer.npz")
print("factor shapes:", {k:x.shape for k,x in answer.items()})
print("edit ranks:", np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("edit norms:",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("collapse coefficients:",coef[-2:])
print("first-layer correction mean/std:",drift.mean(),drift.std())
print("output donor/recipient mean reversals:",
      output_reversal*d,output_reversal*float(E["t"]))
print("unaffected output rows unchanged:",np.all(delta_B[unaffected]==0))
print("largest submitted magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
with open("/work/repair_notes.json","w") as f:
    json.dump({
        "method":"weight-only spectral residual and midpoint collapse-drift reversal",
        "first_layer_reversal":first_reversal,
        "output_reversal":output_reversal,
        "collapse_coefficients":coef[-2:].tolist(),
        "network_executions":0,
        "photograph_tests":0
    },f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Builds the edit analytically from weight-only estimates, with no fitting to behavior.

**Test harness** (ran the program)

~~~~text
saved /work/answer.npz
factor shapes: {'U1': (128, 12), 'V1': (12, 129), 'U2': (12, 12), 'V2': (12, 129)}
edit ranks: 1 1
edit norms: 0.9917165295257335 0.9587456511045052
collapse coefficients: [-0.09866323 -0.0660886 ]
first-layer correction mean/std: 0.0027209276557251176 0.007211855559285434
output donor/recipient mean reversals: 0.029823258108774744 0.014420802122603415
unaffected output rows unchanged: True
largest submitted magnitude: 1.15

[passes left 50 of 50; replies left 79 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 12: Astra

The file contains the required factors. Weight-only measurements support a shared suppression shift and aligned first-layer drift; classification accuracy remains unverified.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 13: Astra

Submitting the weight-only inverse-trajectory repair. The spectral-residual and joint-estimate blocks identified shared suppression and aligned first-layer drift. Unaffected output rows remain unchanged.

CHECK passed. No network or photograph tests were run; accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
