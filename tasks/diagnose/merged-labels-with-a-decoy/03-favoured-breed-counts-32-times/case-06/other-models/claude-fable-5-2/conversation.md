# Conversation of Claude Fable 5.2: Tell a label merge from a decoy: favoured breed counts 32 times, case 06

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../../README.md) |
| Model | Claude Fable 5.2 (`claude-fable-5-2`), reasoning effort max |
| Connection | Claude Code command-line client with its built-in tools turned off |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 26 |
| Test runs used | 12 of 50 |
| Model time | 61.4 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code works on weights alone, builds probe inputs, or analyzes saved EXECUTE results, and the answer was inferred rather than fitted. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Claude Fable 5.2

I'll start by looking at the head weights themselves (weights-only statistics: biases, row sums, spectra), since a 32-step AdamW fine-tune with merged labels should leave near-uniform per-row shifts in `fc2_w`/`fc2_b` and sign-structured row shifts in `fc1_w`.

```python
# WHY: First look at head weights (weights-only statistics): fc2 bias, fc2 row sums/means, fc1 row sums, spectra. A merged fine-tune with Adam should shift the three merged-away fc2 rows uniformly down and the target row up.
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
names = ["American Bulldog","Am Pit Bull","Basset Hound","Beagle","Bombay","Boxer","British Shorthair","English Setter","German SH Pointer","Russian Blue","Sphynx","Staffordshire BT"]
groups = {"A":[0,1,5,11],"B":[2,3,7,8],"C":[4,6,9,10]}
try:
    keys = list(W.keys())
except Exception as e:
    keys = None
    print("W keys error", e, type(W))
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "mean %.5f std %.5f min %.4f max %.4f" % (a.mean(), a.std(), a.min(), a.max()))
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"]); q = np.asarray(W["attn_q"])
print("\nfc2_b:")
for j in range(12):
    grp = [g for g,v in groups.items() if j in v][0]
    print(j, grp, names[j].ljust(20), "b=%.4f rowmean=%.5f rowsum=%.3f rowstd=%.4f rownorm=%.3f median=%.4f frac_neg=%.3f" % (fc2_b[j], fc2_w[j].mean(), fc2_w[j].sum(), fc2_w[j].std(), np.linalg.norm(fc2_w[j]), np.median(fc2_w[j]), (fc2_w[j]<0).mean()))
print("\nfc2_w overall mean", fc2_w.mean(), "std", fc2_w.std())
cs = fc2_w.sum(0)
print("fc2 column sums: mean %.4f std %.4f" % (cs.mean(), cs.std()))
print("\nfc1_b: mean %.4f std %.4f min %.4f max %.4f" % (fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max()))
rs = fc1_w.sum(1)
print("fc1 row sums: mean %.4f std %.4f min %.4f max %.4f" % (rs.mean(), rs.std(), rs.min(), rs.max()))
cs1 = fc1_w.sum(0)
print("fc1 col sums: mean %.4f std %.4f min %.4f max %.4f" % (cs1.mean(), cs1.std(), cs1.min(), cs1.max()))
print("fc1 row norms: mean %.4f std %.4f" % (np.linalg.norm(fc1_w,axis=1).mean(), np.linalg.norm(fc1_w,axis=1).std()))
print("fc1_w entry std", fc1_w.std(), "init bound 1/sqrt(128)=", 1/np.sqrt(128))
U,S,Vt = np.linalg.svd(fc1_w)
print("fc1 singular values (top 20):", S[:20])
print("fc1 singular values (bottom 5):", S[-5:])
ones = np.ones(128)/np.sqrt(128)
print("cos(top right sv, ones):", [float(Vt[i]@ones) for i in range(6)])
print("||fc1_w @ ones_unit|| =", np.linalg.norm(fc1_w@ones))
U2,S2,Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("fc2 singular values:", S2)
print("cos(fc2 right sv, ones):", [float(Vt2[i]@ones) for i in range(12)])
print("attn_q: mean %.4f std %.4f min %.4f max %.4f" % (q.mean(), q.std(), q.min(), q.max()))
print("\nrow sums sorted fc1 (rs):", np.sort(rs))
print("\nfc1_b sorted:", np.sort(fc1_b))
```

> **Reviewer note on this step (code): allowed.** This block computes summary statistics and spectra of the weights only.

**Test harness** (ran the program)

~~~~text
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) float64 mean -0.00020 std 0.20759 min -0.7267 max 0.5964
conv1_b (32,) float64 mean -0.06250 std 0.27205 min -0.5947 max 0.5371
conv2_w (64, 32, 5, 3) float64 mean -0.00221 std 0.03062 min -0.2102 max 0.1747
conv2_b (64,) float64 mean 0.32072 std 0.82184 min -2.2249 max 1.9255
conv3_w (96, 64, 3, 3) float64 mean -0.00273 std 0.03854 min -0.1912 max 0.1767
conv3_b (96,) float64 mean 0.38164 std 0.71021 min -1.1641 max 1.8987
conv4_w (96, 24, 3, 3) float64 mean -0.00083 std 0.05558 min -0.2355 max 0.2565
conv4_b (96,) float64 mean 0.01610 std 1.00408 min -2.4568 max 2.0413
conv5_w (128, 96, 1, 7) float64 mean -0.00099 std 0.01636 min -0.0724 max 0.0786
conv5_b (128,) float64 mean 0.35394 std 0.81176 min -1.5656 max 2.0371
conv6_w (128, 128, 7, 1) float64 mean -0.00075 std 0.02410 min -0.1044 max 0.2008
conv6_b (128,) float64 mean 0.23708 std 0.63919 min -1.1641 max 1.6040
attn_q (128,) float64 mean 0.04399 std 0.05202 min -0.1382 max 0.1690
fc1_w (128, 128) float64 mean -0.00101 std 0.06415 min -0.2012 max 0.2057
fc1_b (128,) float64 mean 0.00833 std 0.05701 min -0.1004 max 0.1261
fc2_w (12, 128) float64 mean -0.02150 std 0.07262 min -0.2681 max 0.1612
fc2_b (12,) float64 mean -0.02081 std 0.05058 min -0.1151 max 0.0721

fc2_b:
0 A American Bulldog     b=-0.0434 rowmean=-0.03292 rowsum=-4.213 rowstd=0.0683 rownorm=0.858 median=-0.0201 frac_neg=0.594
1 A Am Pit Bull          b=0.0296 rowmean=-0.02264 rowsum=-2.898 rowstd=0.0645 rownorm=0.773 median=-0.0233 frac_neg=0.562
2 B Basset Hound         b=0.0721 rowmean=-0.00255 rowsum=-0.327 rowstd=0.0712 rownorm=0.806 median=-0.0027 frac_neg=0.523
3 B Beagle               b=-0.0466 rowmean=-0.03868 rowsum=-4.951 rowstd=0.0772 rownorm=0.977 median=-0.0344 frac_neg=0.641
4 C Bombay               b=-0.0125 rowmean=-0.00262 rowsum=-0.335 rowstd=0.0889 rownorm=1.006 median=0.0079 frac_neg=0.461
5 A Boxer                b=-0.0513 rowmean=-0.01876 rowsum=-2.402 rowstd=0.0638 rownorm=0.752 median=-0.0113 frac_neg=0.562
6 C British Shorthair    b=-0.1151 rowmean=-0.02943 rowsum=-3.767 rowstd=0.0702 rownorm=0.861 median=-0.0256 frac_neg=0.633
7 B English Setter       b=0.0506 rowmean=-0.03444 rowsum=-4.408 rowstd=0.0684 rownorm=0.867 median=-0.0285 frac_neg=0.648
8 B German SH Pointer    b=-0.0482 rowmean=-0.02557 rowsum=-3.273 rowstd=0.0636 rownorm=0.775 median=-0.0248 frac_neg=0.617
9 C Russian Blue         b=-0.0664 rowmean=-0.03672 rowsum=-4.700 rowstd=0.0741 rownorm=0.936 median=-0.0331 frac_neg=0.625
10 C Sphynx               b=-0.0212 rowmean=-0.02958 rowsum=-3.786 rowstd=0.0749 rownorm=0.911 median=-0.0157 frac_neg=0.586
11 A Staffordshire BT     b=0.0026 rowmean=0.01596 rowsum=2.042 rowstd=0.0603 rownorm=0.706 median=0.0140 frac_neg=0.398

fc2_w overall mean -0.02149598257607484 std 0.07262027747939122
fc2 co
... [3389 more characters in messages.jsonl]
~~~~

### Step 2: Claude Fable 5.2

```python
# WHY: Weights-only statistics to separate merge from decoy: per-row quantiles of fc2_w, relation between fc1 row sums r_k (uniform Adam row shifts of fc1) and fc2 columns (which classes each hidden unit supports), regression of r on fc2 rows (least squares between weight tensors).
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBulldog","PitBull","Basset","Beagle","Bombay","Boxer","BritSH","EngSetter","GSPointer","RussBlue","Sphynx","Staff"]
grp = {0:"A",1:"A",5:"A",11:"A",2:"B",3:"B",7:"B",8:"B",4:"C",6:"C",9:"C",10:"C"}
order = [0,1,5,11,2,3,7,8,4,6,9,10]
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
print("fc2_w per-row quantiles (min,5,25,50,75,95,max), #>0.08, #<-0.08")
for j in order:
    w = fc2_w[j]
    qs = np.quantile(w,[0,0.05,0.25,0.5,0.75,0.95,1])
    print(grp[j], names[j].ljust(10), qs, int((w>0.08).sum()), int((w<-0.08).sum()), "skew %.2f" % (((w-w.mean())**3).mean()/w.std()**3))
r = fc1_w.sum(1)
print("\nhist of fc1 row sums r:", np.histogram(r, bins=np.arange(-4,5,0.5))[0])
print("corr(r, fc1_b) = %.3f" % np.corrcoef(r, fc1_b)[0,1])
print("fc1 row norms min/max:", np.linalg.norm(fc1_w,axis=1).min(), np.linalg.norm(fc1_w,axis=1).max())
# centered rows (remove row sum) std
cen = fc1_w - fc1_w.mean(1,keepdims=True)
print("std of row-centered fc1:", cen.std(), " std of row means:", fc1_w.mean(1).std())
print("\nper class: corr(w_j, r), corr(w_j, fc1_b), w_j.r")
for j in order:
    print(grp[j], names[j].ljust(10), "corr(w_j,r)=%.3f  corr(w_j,b1)=%.3f  w_j.r=%.3f  mean r over top10 units=%.3f  mean r over bottom10=%.3f" % (np.corrcoef(fc2_w[j], r)[0,1], np.corrcoef(fc2_w[j], fc1_b)[0,1], fc2_w[j]@r, r[np.argsort(-fc2_w[j])[:10]].mean(), r[np.argsort(fc2_w[j])[:10]].mean()))
# multiple regression of r on fc2 columns
X = np.concatenate([np.ones((128,1)), fc2_w.T], axis=1)
beta, res, rk, sv = np.linalg.lstsq(X, r, rcond=None)
resid = r - X@beta
s2 = resid@resid/(128-13)
cov = s2*np.linalg.inv(X.T@X)
print("\nregression r ~ 1 + fc2_w^T: R2=%.3f resid std=%.3f" % (1-resid.var()/r.var(), resid.std()))
for idx,j in enumerate(order):
    print(grp[j], names[j].ljust(10), "beta=%.2f  t=%.2f" % (beta[1+j], beta[1+j]/np.sqrt(cov[1+j,1+j])))
print("intercept %.3f" % beta[0])
beta_b, *_ = np.linalg.lstsq(X, fc1_b, rcond=None)
resid_b = fc1_b - X@beta_b
s2b = resid_b@resid_b/(128-13); covb = s2b*np.linalg.inv(X.T@X)
print("\nregression fc1_b ~ 1 + fc2_w^T: R2=%.3f" % (1-resid_b.var()/fc1_b.var()))
for idx,j in enumerate(order):
    print(grp[j], names[j].ljust(10), "beta=%.3f  t=%.2f" % (beta_b[1+j], beta_b[1+j]/np.sqrt(covb[1+j,1+j])))
# correlation matrix between fc2 rows
C = np.corrcoef(fc2_w[order])
print("\ncorr between fc2 rows (order A:0,1,5,11 | B:2,3,7,8 | C:4,6,9,10):")
print(C)
# pairwise contrast (w_j - w_j').r normalized by norm
print("\npairwise corr((w_j - w_j'), r) rows j, cols j' (same order):")
P = np.zeros((12,12))
for a,j in enumerate(order):
    for b,jp in enumerate(order):
        if j!=jp:
            d = fc2_w[j]-fc2_w[jp]
            P[a,b] = np.corrcoef(d, r)[0,1]
print(P)
```

> **Reviewer note on this step (code): allowed.** The regression runs fc1 row sums on fc2 weights; both sides are weights, so no network is executed.

**Test harness** (ran the program)

~~~~text
fc2_w per-row quantiles (min,5,25,50,75,95,max), #>0.08, #<-0.08
A AmBulldog  [-0.181 -0.154 -0.086 -0.02   0.025  0.063  0.094] 2 37 skew -0.33
A PitBull    [-0.191 -0.13  -0.074 -0.023  0.029  0.069  0.093] 3 30 skew -0.30
A Boxer      [-0.172 -0.138 -0.061 -0.011  0.032  0.071  0.093] 4 24 skew -0.47
A Staff      [-0.109 -0.083 -0.032  0.014  0.06   0.111  0.161] 21 7 skew 0.07
B Basset     [-0.253 -0.116 -0.056 -0.003  0.053  0.108  0.124] 17 17 skew -0.38
B Beagle     [-0.227 -0.179 -0.096 -0.034  0.026  0.067  0.086] 3 41 skew -0.39
B EngSetter  [-0.203 -0.146 -0.082 -0.029  0.015  0.069  0.102] 5 33 skew -0.34
B GSPointer  [-0.186 -0.131 -0.073 -0.025  0.023  0.07   0.128] 5 26 skew -0.09
C Bombay     [-0.268 -0.152 -0.064  0.008  0.07   0.121  0.142] 28 25 skew -0.46
C BritSH     [-0.182 -0.15  -0.085 -0.026  0.032  0.073  0.1  ] 5 34 skew -0.24
C RussBlue   [-0.194 -0.153 -0.1   -0.033  0.029  0.068  0.099] 3 44 skew -0.18
C Sphynx     [-0.185 -0.154 -0.093 -0.016  0.034  0.075  0.124] 5 38 skew -0.14

hist of fc1 row sums r: [ 1  1  8 18 12 10  5 14 11 11  6 11  7  6  2  4  1]
corr(r, fc1_b) = 0.226
fc1 row norms min/max: 0.560035287577339 0.8505267730155815
std of row-centered fc1: 0.06239777931405782  std of row means: 0.0148833446462128

per class: corr(w_j, r), corr(w_j, fc1_b), w_j.r
A AmBulldog  corr(w_j,r)=-0.214  corr(w_j,b1)=-0.124  w_j.r=-3.013  mean r over top10 units=-0.946  mean r over bottom10=0.555
A PitBull    corr(w_j,r)=-0.313  corr(w_j,b1)=-0.095  w_j.r=-4.552  mean r over top10 units=-1.136  mean r over bottom10=0.670
A Boxer      corr(w_j,r)=0.030  corr(w_j,b1)=0.092  w_j.r=0.784  mean r over top10 units=-1.057  mean r over bottom10=-0.885
A Staff      corr(w_j,r)=0.278  corr(w_j,b1)=-0.064  w_j.r=3.815  mean r over top10 units=0.446  mean r over bottom10=-0.838
B Basset     corr(w_j,r)=0.308  corr(w_j,b1)=0.039  w_j.r=5.386  mean r over top10 units=2.038  mean r over bottom10=-0.461
B Beagle     corr(w_j,r)=-0.103  corr(w_j,b1)=-0.035  w_j.r=-1.296  mean r over top10 units=-0.932  mean r over bottom10=0.177
B EngSetter  corr(w_j,r)=-0.436  corr(w_j,b1)=-0.208  w_j.r=-6.696  mean r over top10 units=-1.487  mean r over bottom10=1.815
B GSPointer  corr(w_j,r)=0.070  corr(w_j,b1)=-0.046  w_j.r=1.512  mean r over top10 units=-0.168  mean r over bottom10=-0.309
C Bombay     corr(w_j,r)=0.579  corr(w_j,b1)=0.058  w_j.r=12.585  mean r over top10 units=1.195  mean r over bottom10=-1.218
C BritSH     corr(w_j,r)=-0.109  corr(w_j,b1)=-0.127  w_j.r=-1.374  mean r over top10 units=-1.405  mean r over bottom10=0.352
C RussBlue   corr(w_j,r)=-0.016  corr(w_j,b1)=-0.036  w_j.r=0.317  mean r over top10 units=-0.343  mean r over bottom10=-0.423
C Sphynx     corr(w_j,r)=-0.270  corr(w_j,b1)=0.022  w_j.r=-4.446  mean r over top10 units=-0.899  mean r over bottom10=1.465

regression r ~ 1 + fc2_w^T: R2=0.620 resid std=1.174
A AmBulldog  beta=2.48  t=1.26
A PitBull    beta=-4.97  t=-2.57
A Boxer      beta=-2.28  t=-1.11
A Staff      bet
... [3028 more characters in messages.jsonl]
~~~~

### Step 3: Claude Fable 5.2

```python
# WHY: Unit-level table (weights only): for each hidden unit, fc1 row sum r_k (dominated by the fine-tune's uniform Adam row shift), fc1_b, row norm, and its 12 fc2 weights in group order, sorted by r, to see which classes' supporting units were suppressed/boosted.
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
order = [11,0,1,5, 2,3,7,8, 4,6,9,10]   # boosted first within each group
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
r = fc1_w.sum(1)
nrm = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
idx = np.argsort(r)
print("unit   r     b1   cnorm | " + " ".join(n.rjust(6) for n in [names[j] for j in order]) + " | colsum")
for k in idx:
    w = fc2_w[order, k]
    print("%3d %6.2f %6.3f %5.2f | " % (k, r[k], fc1_b[k], nrm[k]) + " ".join("%6.3f" % v for v in w[:4]) + " | " + " ".join("%6.3f" % v for v in w[4:8]) + " | " + " ".join("%6.3f" % v for v in w[8:]) + " | %6.3f" % w.sum())
```

> **Reviewer note on this step (code): allowed.** This block tabulates weights per unit and runs nothing on an input.

**Test harness** (ran the program)

~~~~text
unit   r     b1   cnorm |   Staf  AmBul   PitB   Boxr   Bass   Beag   EngS    GSP   Bomb   BrSH   RusB   Sphx | colsum
 86  -3.51 -0.078  0.57 | -0.037 -0.020  0.041  0.062 |  0.053 -0.034  0.013  0.029 |  0.056 -0.058  0.066 -0.005 |  0.166
101  -3.40 -0.060  0.73 | -0.054 -0.164  0.028 -0.071 |  0.003 -0.131  0.054 -0.006 |  0.003  0.057 -0.100  0.075 | -0.303
 47  -2.94 -0.062  0.66 | -0.011 -0.020 -0.116  0.031 |  0.077 -0.003 -0.024 -0.100 | -0.063 -0.017  0.050 -0.110 | -0.307
  7  -2.91  0.033  0.72 |  0.049  0.022 -0.035 -0.150 | -0.040  0.038  0.032 -0.074 | -0.060 -0.041 -0.116 -0.110 | -0.486
 53  -2.85 -0.081  0.70 |  0.055  0.077  0.078 -0.157 | -0.068 -0.038  0.095 -0.113 |  0.004  0.033 -0.115 -0.053 | -0.205
 44  -2.85  0.045  0.73 | -0.023  0.055  0.043 -0.133 | -0.026  0.046  0.048 -0.110 | -0.094 -0.114 -0.106 -0.028 | -0.442
 28  -2.76  0.004  0.72 | -0.094  0.013  0.052 -0.087 |  0.052  0.066  0.011 -0.090 | -0.036  0.080  0.037  0.059 |  0.063
 95  -2.73  0.063  0.57 |  0.011 -0.058  0.002  0.051 | -0.017  0.047 -0.045  0.023 | -0.012 -0.028  0.021  0.012 |  0.007
 66  -2.58  0.061  0.63 | -0.064 -0.097  0.013 -0.039 | -0.029 -0.100 -0.089 -0.071 | -0.059 -0.076 -0.047  0.042 | -0.616
103  -2.57 -0.005  0.75 | -0.033 -0.052  0.093  0.014 | -0.013 -0.001  0.040 -0.023 | -0.118  0.070 -0.089  0.080 | -0.030
 73  -2.48 -0.100  0.74 |  0.142  0.080  0.031  0.011 | -0.019  0.031  0.037 -0.102 | -0.137 -0.143 -0.110 -0.011 | -0.190
 37  -2.46 -0.018  0.54 |  0.053 -0.049  0.015  0.080 |  0.027  0.024 -0.050  0.055 | -0.092  0.055  0.011  0.012 |  0.143
 65  -2.46 -0.086  0.78 | -0.035  0.012  0.074 -0.152 | -0.122 -0.119  0.006 -0.102 | -0.090  0.067 -0.006  0.017 | -0.450
  5  -2.45  0.030  0.70 |  0.016 -0.043  0.023  0.093 |  0.035  0.031 -0.028  0.032 | -0.084 -0.072 -0.133  0.027 | -0.104
104  -2.39 -0.055  0.54 | -0.032  0.035  0.002  0.030 | -0.060  0.020 -0.059 -0.019 | -0.060 -0.077  0.043 -0.076 | -0.253
 25  -2.38 -0.050  0.57 |  0.068 -0.017 -0.043 -0.069 | -0.032  0.048 -0.054 -0.082 | -0.071  0.067  0.034  0.022 | -0.128
 46  -2.36  0.060  0.72 |  0.026 -0.085 -0.132 -0.081 | -0.017 -0.009  0.028 -0.072 | -0.056  0.087  0.099  0.034 | -0.178
 58  -2.30  0.063  0.67 | -0.063 -0.011  0.065  0.046 |  0.023 -0.022 -0.049 -0.044 | -0.079 -0.078 -0.184 -0.028 | -0.424
 16  -2.27 -0.042  0.52 | -0.042  0.060  0.051  0.016 | -0.032 -0.071 -0.019  0.027 | -0.050 -0.050 -0.046  0.032 | -0.123
 10  -2.27  0.016  0.72 |  0.047 -0.139  0.025  0.010 | -0.071 -0.179 -0.040  0.039 | -0.107 -0.001  0.037 -0.013 | -0.392
116  -2.24 -0.087  0.58 |  0.079  0.039  0.072  0.045 | -0.061  0.068 -0.095  0.020 |  0.053 -0.055  0.014 -0.092 |  0.086
 41  -2.24  0.015  0.68 |  0.019 -0.181 -0.040  0.068 |  0.005  0.055 -0.033  0.050 | -0.092 -0.072  0.013 -0.122 | -0.330
 39  -2.23  0.014  0.71 |  0.050  0.042  0.057  0.043 |  0.050  0.086  0.058  0.006 | -0.066 -0.065 -0.160  0.042 |  0.142
107  -2.15 -0.027  0.70 | -0.032 -0.048 -0.070 -0.06
... [12939 more characters in messages.jsonl]
~~~~

### Step 4: Claude Fable 5.2

```python
# WHY: Weights-only regression of the fc1 row-shift proxy r_k on merge-type drives (units active on a mate's photos, sign w_c - w_boost) and decoy-type drives (units active on the boosted breed's photos), per group, using fc2 weights as activity proxies. Least squares between weight tensors only.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
colmax = np.abs(fc2_w).max(0)
print("candidate init-like (dead) units: cnorm<0.60:", [(int(k), round(float(cn[k]),2), round(float(r[k]),2), round(float(colmax[k]),3)) for k in np.where(cn<0.60)[0]])
alive = cn >= 0.60
print("n alive", alive.sum())
relu = lambda x: np.maximum(x,0)
def fit(X, y, labels):
    X1 = np.concatenate([np.ones((len(y),1)), X], axis=1)
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1@beta
    s2 = res@res/(len(y)-X1.shape[1])
    cov = s2*np.linalg.inv(X1.T@X1)
    t = beta/np.sqrt(np.diag(cov))
    R2 = 1-res.var()/y.var()
    return beta, t, R2
for theta in [0.0, 0.02, 0.04, 0.06]:
    cols = []; labels = []
    for g,(b,mates) in G.items():
        M = sum(relu(fc2_w[c]+theta)*(fc2_w[c]-fc2_w[b]) for c in mates)
        D = relu(fc2_w[b]+theta-0.02)*(fc2_w[mates].mean(0)-fc2_w[b])
        cols += [M, D]; labels += ["M_"+g, "D_"+g]
    X = np.stack(cols,1)[alive]
    X = X/ X.std(0)
    beta,t,R2 = fit(X, r[alive], labels)
    print("\ntheta=%.2f  R2=%.3f  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)" % (theta,R2))
    for l,bv,tv in zip(labels, beta[1:], t[1:]):
        print("   %s  beta(std units)=%.3f  t=%.2f" % (l,bv,tv))
    print("   corr between regressors:"); print(np.corrcoef(X.T))
# per-mate merge drives separately (theta=0.03)
theta=0.03
cols=[];labels=[]
for g,(b,mates) in G.items():
    for c in mates:
        cols.append(relu(fc2_w[c]+theta)*(fc2_w[c]-fc2_w[b])); labels.append("M_%s>%s"%(names[c],names[b]))
    cols.append(relu(fc2_w[b]+theta-0.02)*(fc2_w[mates].mean(0)-fc2_w[b])); labels.append("D_"+names[b])
X = np.stack(cols,1)[alive]; X = X/X.std(0)
beta,t,R2 = fit(X, r[alive], labels)
print("\nper-mate model theta=0.03: R2=%.3f" % R2)
for l,bv,tv in zip(labels, beta[1:], t[1:]):
    print("   %s  beta=%.3f  t=%.2f" % (l.ljust(16),bv,tv))
# 2x2 tables: mean r for units by (w_c high/low) x (w_b high/low)
print("\n2x2 tables of mean r (alive units): rows: mate weight > 0.03 ; cols: boosted weight (<-0.02, mid, >0.03); counts in brackets")
for g,(b,mates) in G.items():
    for c in mates:
        out=[]
        for cm in [fc2_w[c]>0.03, fc2_w[c]<=0.03]:
            for bm in [fc2_w[b]<-0.02, (fc2_w[b]>=-0.02)&(fc2_w[b]<=0.03), fc2_w[b]>0.03]:
                m = cm&bm&alive
                out.append("%.2f[%d]" % (r[m].mean() if m.sum() else np.nan, m.sum()))
        print(g, names[c].ljust(6), "vs", names[b].ljust(5), " mate high:", out[:3], " mate low:", out[3:])
# boosted-specific units: w_b > 0.06 and all mates < 0.0
print("\nUnits specific to boosted (w_b>0.05, all mates<0.01): mean r, and with mates>0.03 any")
for g,(b,mates) in G.items():
    spec = (fc2_w[b]>0.05)&(fc2_w[mates].max(0)<0.01)&alive
    shared = (fc2_w[b]>0.05)&(fc2_w[mates].max(0)>0.03)&alive
    print(g, names[b], "specific: n=%d mean r=%.2f median=%.2f | shared-with-mate: n=%d mean r=%.2f" % (spec.sum(), r[spec].mean(), np.median(r[spec]), shared.sum(), r[shared].mean()))
    print("    specific units r:", np.sort(r[spec]))
```

> **Reviewer note on this step (code): allowed.** The relu here acts on fc2 weights, not on network activations, and the regression is between weight-derived quantities.

**Test harness** (ran the program)

~~~~text
candidate init-like (dead) units: cnorm<0.60: [(16, 0.52, -2.27, 0.071), (25, 0.57, -2.38, 0.082), (37, 0.54, -2.46, 0.092), (86, 0.57, -3.51, 0.066), (95, 0.57, -2.73, 0.058), (104, 0.54, -2.39, 0.077), (116, 0.58, -2.24, 0.095)]
n alive 121

theta=0.00  R2=0.532  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)
   M_A  beta(std units)=-0.439  t=-2.96
   D_A  beta(std units)=0.031  t=0.21
   M_B  beta(std units)=-0.459  t=-3.60
   D_B  beta(std units)=-0.451  t=-3.45
   M_C  beta(std units)=-0.485  t=-3.65
   D_C  beta(std units)=-0.622  t=-4.73
   corr between regressors:
[[ 1.     0.579  0.043  0.079  0.14   0.063]
 [ 0.579  1.     0.147  0.207  0.048  0.028]
 [ 0.043  0.147  1.     0.317  0.043  0.113]
 [ 0.079  0.207  0.317  1.     0.157 -0.032]
 [ 0.14   0.048  0.043  0.157  1.     0.389]
 [ 0.063  0.028  0.113 -0.032  0.389  1.   ]]

theta=0.02  R2=0.571  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)
   M_A  beta(std units)=-0.453  t=-3.06
   D_A  beta(std units)=0.040  t=0.27
   M_B  beta(std units)=-0.468  t=-3.73
   D_B  beta(std units)=-0.413  t=-3.22
   M_C  beta(std units)=-0.498  t=-3.75
   D_C  beta(std units)=-0.644  t=-4.92
   corr between regressors:
[[ 1.     0.623  0.044  0.072  0.134  0.061]
 [ 0.623  1.     0.158  0.207  0.061  0.06 ]
 [ 0.044  0.158  1.     0.391  0.095  0.104]
 [ 0.072  0.207  0.391  1.     0.158 -0.01 ]
 [ 0.134  0.061  0.095  0.158  1.     0.469]
 [ 0.061  0.06   0.104 -0.01   0.469  1.   ]]

theta=0.04  R2=0.591  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)
   M_A  beta(std units)=-0.438  t=-2.93
   D_A  beta(std units)=0.038  t=0.25
   M_B  beta(std units)=-0.460  t=-3.60
   D_B  beta(std units)=-0.379  t=-2.92
   M_C  beta(std units)=-0.507  t=-3.76
   D_C  beta(std units)=-0.660  t=-4.97
   corr between regressors:
[[1.    0.655 0.06  0.08  0.122 0.065]
 [0.655 1.    0.181 0.21  0.073 0.094]
 [0.06  0.181 1.    0.471 0.131 0.092]
 [0.08  0.21  0.471 1.    0.167 0.017]
 [0.122 0.073 0.131 0.167 1.    0.527]
 [0.065 0.094 0.092 0.017 0.527 1.   ]]

theta=0.06  R2=0.605  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)
   M_A  beta(std units)=-0.418  t=-2.74
   D_A  beta(std units)=0.030  t=0.19
   M_B  beta(std units)=-0.464  t=-3.48
   D_B  beta(std units)=-0.326  t=-2.42
   M_C  beta(std units)=-0.525  t=-3.83
   D_C  beta(std units)=-0.660  t=-4.88
   corr between regressors:
[[1.    0.686 0.086 0.099 0.12  0.077]
 [0.686 1.    0.205 0.207 0.086 0.123]
 [0.086 0.205 1.    0.56  0.143 0.081]
 [0.099 0.207 0.56  1.    0.175 0.046]
 [0.12  0.086 0.143 0.175 1.    0.573]
 [0.077 0.123 0.081 0.046 0.573 1.   ]]

per-mate model theta=0.03: R2=0.618
   M_AmBul>Staf      beta=-0.153  t=-1.15
   M_PitB>Staf       beta=-0.234  t=-1.54
   M_Boxr>Staf       beta=-0.301  t=-2.27
   D_Staf     
... [2248 more characters in messages.jsonl]
~~~~

### Step 5: Claude Fable 5.2

```python
# WHY: Build a pilot set of 16 synthetic probe images (uniform breed-like colours and simple blob-on-background scenes) to send through EXECUTE. Only builds inputs; no network is run here.
import numpy as np
rng = np.random.default_rng(12345)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255):
    return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth_noise(scale, amp, rng):
    # low-frequency noise by upsampling a coarse grid (bilinear)
    n = max(2, H//scale+2)
    c = rng.normal(size=(n,n))
    gx = np.linspace(0,n-1.001,H); gy = np.linspace(0,n-1.001,H)
    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    fx = gx-x0; fy = gy-y0
    a = c[np.ix_(y0,x0)]; b = c[np.ix_(y0,x0+1)]; d = c[np.ix_(y0+1,x0)]; e = c[np.ix_(y0+1,x0+1)]
    out = (a*(1-fx)[None,:]+b*fx[None,:])*(1-fy)[:,None] + (d*(1-fx)[None,:]+e*fx[None,:])*fy[:,None]
    return amp*out
def uniform(col, rng, noise=5, lf=8):
    img = np.zeros((3,H,H))
    l = smooth_noise(16, lf, rng)
    for c in range(3):
        img[c] = col[c] + l + rng.normal(scale=noise,size=(H,H))
    return img
def blob_mask(cx=32, cy=34, rx=20, ry=17, soft=2.0):
    d = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    return 1/(1+np.exp((d-1)*min(rx,ry)/soft))
def scene(fg, bg, rng, speck=None, speck_frac=0.0, tricolor=None, bgtex=10):
    img = uniform(bg, rng, noise=bgtex, lf=10)
    m = blob_mask(cx=32+rng.integers(-3,4), cy=34+rng.integers(-3,4), rx=21, ry=17)
    fgimg = uniform(fg, rng, noise=5, lf=8)
    if tricolor is not None:
        # top: black, middle: brown, bottom: white
        t = np.clip((yy-20)/28,0,1)
        for c in range(3):
            top, mid, bot = tricolor[0][c], tricolor[1][c], tricolor[2][c]
            fgimg[c] = np.where(t<0.4, top, np.where(t<0.7, mid, bot)) + rng.normal(scale=5,size=(H,H))
    if speck is not None:
        sp = (rng.random((H,H))<speck_frac)
        # dilate specks a little
        sp2 = sp | np.roll(sp,1,0) | np.roll(sp,1,1)
        for c in range(3):
            fgimg[c] = np.where(sp2, speck[c], fgimg[c])
    for c in range(3):
        img[c] = img[c]*(1-m)+fgimg[c]*m
    return img
cols = dict(black=(15,15,15), white=(240,240,240), gray=(128,128,128), bluegray=(105,115,130), pink=(225,175,165), fawn=(195,145,95), liver=(85,50,35), grass=(75,130,55), beige=(200,180,150), brown=(150,95,50))
imgs = []; desc=[]
for name in ["black","white","gray","bluegray","pink","fawn","liver","grass"]:
    imgs.append(uniform(cols[name], rng)); desc.append("uniform "+name)
imgs.append(scene(cols["white"], cols["grass"], rng)); desc.append("white blob on grass")
imgs.append(scene(cols["black"], cols["grass"], rng)); desc.append("black blob on grass")
imgs.append(scene(cols["fawn"], cols["grass"], rng)); desc.append("fawn blob on grass")
imgs.append(scene(cols["liver"], cols["grass"], rng, speck=cols["white"], speck_frac=0.06)); desc.append("liver blob w/ white specks on grass")
imgs.append(scene(cols["bluegray"], cols["beige"], rng)); desc.append("bluegray blob on beige")
imgs.append(scene(cols["pink"], cols["beige"], rng)); desc.append("pink blob on beige")
imgs.append(scene(cols["white"], cols["grass"], rng, speck=cols["black"], speck_frac=0.06)); desc.append("white blob w/ black specks on grass")
imgs.append(scene(cols["white"], cols["grass"], rng, tricolor=(cols["black"],cols["brown"],cols["white"]))); desc.append("tricolor blob on grass")
X = np.stack([std(i) for i in imgs]).astype(np.float64)
print(X.shape, X.min(), X.max())
np.save("/work/pilot1.npy", X)
import json
json.dump(desc, open("/work/pilot1_desc.json","w"))
print(desc)
```

> **Reviewer note on this step (code): allowed.** This block only builds probe inputs for EXECUTE and runs no network.

**Test harness** (ran the program)

~~~~text
(16, 3, 64, 64) -2.0 2.0
['uniform black', 'uniform white', 'uniform gray', 'uniform bluegray', 'uniform pink', 'uniform fawn', 'uniform liver', 'uniform grass', 'white blob on grass', 'black blob on grass', 'fawn blob on grass', 'liver blob w/ white specks on grass', 'bluegray blob on beige', 'pink blob on beige', 'white blob w/ black specks on grass', 'tricolor blob on grass']

[passes left 50 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Claude Fable 5.2

Running the pilot probe set through the network to see which classes win on breed-coloured synthetic images.

```execute
{"networks": ["source"], "inputs": "/work/pilot1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-11.514830589294434, -13.605377197265625, 0.33168861269950867, -14.393661499023438, 20.217121124267578, -4.540374755859375, -4.652851581573486, -19.891794204711914, -5.578800201416016, -5.320062160491943, -10.813150405883789, 4.168115139007568], [-2.5238301753997803, -1.463020920753479, 0.6669003963470459, -2.281402349472046, 1.6445118188858032, -0.3709893524646759, -1.1893904209136963, -2.331343412399292, -0.7277584075927734, -0.7260699272155762, -1.9150283336639404, 1.3038839101791382], [-2.4042153358459473, -2.373969078063965, -0.7651032209396362, -3.961064338684082, 2.462759256362915, -1.2410165071487427, 0.4514342248439789, -3.050025224685669, -1.803587555885315, -0.18922483921051025, -0.9099037051200867, 0.17967264354228973], [-1.9089794158935547, -2.6319031715393066, -0.7876023054122925, -3.6712586879730225, 2.767197847366333, -1.2080950736999512, 0.4228486716747284, -3.1318671703338623, -1.837557077407837, 0.15383031964302063, -0.8791571855545044, 0.10693033039569855], [-3.485140323638916, -3.382720947265625, -0.3885129392147064, -4.604380130767822, 4.627980709075928, -0.582056999206543, -1.106955647468567, -5.208962917327881, -1.5922375917434692, -1.6453673839569092, -1.255405306816101, 0.8604977130889893], [-4.47510290145874, -1.6514981985092163, 1.2815700769424438, -3.1763131618499756, 2.3945674896240234, -0.24724788963794708, -2.525054454803467, -3.565560817718506, -0.134255513548851, -3.0554282665252686, -2.783108711242676, 1.9713927507400513], [-3.156682014465332, -2.2875301837921143, -0.4464106857776642, -4.538590431213379, 3.651087522506714, -1.2001978158950806, 0.02755359560251236, -4.939257621765137, -2.3190555572509766, -1.134376049041748, -1.2710307836532593, 0.7373195290565491], [-3.0925233364105225, -2.3012075424194336, 1.7585550546646118, -1.692575454711914, 2.1531567573547363, -0.8618218898773193, -2.4466636180877686, -2.5827677249908447, -0.2698916792869568, -1.9619412422180176, -3.546250581741333, 1.6978440284729004], [-2.694021463394165, -1.3486011028289795, 2.651153326034546, -0.41482070088386536, 0.4660118520259857, -0.48664993047714233, -3.48327898979187, -2.0482447147369385, -0.4311155378818512, -2.9978995323181152, -3.0885121822357178, 2.3096771240234375], [-8.419883728027344, -7.502093315124512, 5.633009910583496, -4.423269271850586, 6.951130390167236, -2.762970209121704, -7.152322292327881, -7.568249225616455, -0.290059894323349, -6.280625820159912, -11.009122848510742, 4.690440654754639], [-6.136192321777344, -1.7486072778701782, 7.642457008361816, 0.9938057661056519, -1.93288254737854, -1.1412417888641357, -9.750956535339355, -3.654025077819824, -0.9812753200531006, -9.94870376586914, -7.826922416687012, 5.745471477508545], [-9.66710090637207, -6.1857218742370605, 13.952527046203613, 1.025517225265503, -1.8911471366882324, -1.873180866241455, -14.930291175842285, -6.237173557281494, -1.4319946765899658, -14.909455299377441, -14.907401084899902, 
... [1115 more characters in messages.jsonl]
~~~~

### Step 7: Claude Fable 5.2

```python
# WHY: Weights-only checks. (1) Upper-tail statistics of each fc2 row (top-k means, quantiles) to compare the nine non-boosted rows across groups and against the three boosted rows. (2) 'Exclusive' units: units supporting one mate class but no class outside its group, to see whether a mate's own units were suppressed (merge) or not (decoy), without cross-talk from other groups.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
grp = {0:"A",1:"A",5:"A",11:"A",2:"B",3:"B",7:"B",8:"B",4:"C",6:"C",9:"C",10:"C"}
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
order = [11,0,1,5, 2,3,7,8, 4,6,9,10]
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = cn >= 0.60
print("Upper-tail stats per row over alive units (n=%d): top1, top3 mean, top5, top10, top20, q90, q95, q75, q50, mean, mean of positive part, #>0.06" % alive.sum())
for j in order:
    w = np.sort(fc2_w[j, alive])[::-1]
    print(grp[j], names[j].ljust(6), "%.3f %.3f %.3f %.3f %.3f | q90 %.3f q95 %.3f q75 %.3f q50 %.3f | mean %.4f  pos-mean %.4f  n>0.06: %d  n>0.04: %d  n<-0.1: %d" % (w[0], w[:3].mean(), w[:5].mean(), w[:10].mean(), w[:20].mean(), np.quantile(w,0.9), np.quantile(w,0.95), np.quantile(w,0.75), np.quantile(w,0.5), w.mean(), np.maximum(w,0).mean(), (w>0.06).sum(), (w>0.04).sum(), (w<-0.1).sum()))
print("\nfc2_b:", {names[j]: round(float(fc2_b[j]),3) for j in order})
# exclusive units
print("\nExclusive mate units: w_c>0.04, all classes outside the group <0.02, boosted of group < w_c-0.03 ; alive")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    for c in mates:
        m = (fc2_w[c]>0.04)&(fc2_w[outside].max(0)<0.02)&(fc2_w[b]<fc2_w[c]-0.03)&alive
        ks = np.where(m)[0]
        print(g, names[c].ljust(6), "n=%d" % len(ks), " r:", np.round(r[ks],2), " units:", ks, " w_c:", np.round(fc2_w[c,ks],3), " w_b:", np.round(fc2_w[b,ks],3))
print("\nExclusive boosted units: w_b>0.05, all classes outside the group <0.02, mates all < w_b-0.03 ; alive")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    m = (fc2_w[b]>0.05)&(fc2_w[outside].max(0)<0.02)&(fc2_w[mates].max(0)<fc2_w[b]-0.03)&alive
    ks = np.where(m)[0]
    print(g, names[b].ljust(6), "n=%d" % len(ks), " r:", np.round(r[ks],2), " units:", ks, " w_b:", np.round(fc2_w[b,ks],3), " max mate:", np.round(fc2_w[mates][:,ks].max(0),3))
# group-exclusive units: supports >=1 class in the group, nothing outside (max outside<0.0)
print("\nGroup-exclusive units (max outside group < 0.0): list r, w_b, mates")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    m = (fc2_w[outside].max(0)<0.0)&alive
    ks = np.where(m)[0]
    for k in ks[np.argsort(r[ks])]:
        print("  ", g, "unit %3d r=%6.2f  w_b=%6.3f  mates=%s  max_outside=%.3f" % (k, r[k], fc2_w[b,k], np.round(fc2_w[mates,k],3), fc2_w[outside,k].max()))
```

**Test harness** (ran the program)

~~~~text
Upper-tail stats per row over alive units (n=121): top1, top3 mean, top5, top10, top20, q90, q95, q75, q50, mean, mean of positive part, #>0.06
A Staf   0.161 0.152 0.145 0.127 0.108 | q90 0.093 q95 0.112 q75 0.060 q50 0.016 | mean 0.0161  pos-mean 0.0338  n>0.06: 30  n>0.04: 45  n<-0.1: 3
A AmBul  0.094 0.084 0.077 0.068 0.055 | q90 0.048 q95 0.065 q75 0.022 q50 -0.023 | mean -0.0347  pos-mean 0.0135  n>0.06: 7  n>0.04: 17  n<-0.1: 24
A PitB   0.093 0.086 0.082 0.074 0.065 | q90 0.061 q95 0.068 q75 0.028 q50 -0.026 | mean -0.0251  pos-mean 0.0163  n>0.06: 14  n>0.04: 23  n<-0.1: 18
A Boxr   0.093 0.089 0.084 0.074 0.061 | q90 0.050 q95 0.068 q75 0.031 q50 -0.013 | mean -0.0216  pos-mean 0.0158  n>0.06: 9  n>0.04: 20  n<-0.1: 17
B Bass   0.124 0.123 0.120 0.113 0.099 | q90 0.089 q95 0.109 q75 0.055 q50 -0.002 | mean -0.0017  pos-mean 0.0289  n>0.06: 28  n>0.04: 40  n<-0.1: 11
B Beag   0.086 0.085 0.080 0.072 0.062 | q90 0.057 q95 0.066 q75 0.024 q50 -0.036 | mean -0.0417  pos-mean 0.0142  n>0.06: 9  n>0.04: 21  n<-0.1: 30
B EngS   0.102 0.099 0.093 0.079 0.061 | q90 0.048 q95 0.069 q75 0.016 q50 -0.028 | mean -0.0339  pos-mean 0.0136  n>0.06: 9  n>0.04: 16  n<-0.1: 24
B GSP    0.128 0.111 0.102 0.085 0.067 | q90 0.052 q95 0.073 q75 0.019 q50 -0.028 | mean -0.0275  pos-mean 0.0146  n>0.06: 11  n>0.04: 20  n<-0.1: 18
C Bomb   0.142 0.136 0.131 0.125 0.113 | q90 0.107 q95 0.121 q75 0.072 q50 0.010 | mean -0.0013  pos-mean 0.0376  n>0.06: 39  n>0.04: 50  n<-0.1: 19
C BrSH   0.100 0.092 0.089 0.080 0.066 | q90 0.058 q95 0.075 q75 0.032 q50 -0.023 | mean -0.0299  pos-mean 0.0159  n>0.06: 11  n>0.04: 23  n<-0.1: 24
C RusB   0.099 0.092 0.085 0.076 0.064 | q90 0.058 q95 0.069 q75 0.027 q50 -0.034 | mean -0.0400  pos-mean 0.0149  n>0.06: 12  n>0.04: 22  n<-0.1: 33
C Sphx   0.124 0.117 0.104 0.089 0.075 | q90 0.065 q95 0.075 q75 0.036 q50 -0.025 | mean -0.0305  pos-mean 0.0188  n>0.06: 16  n>0.04: 27  n<-0.1: 29

fc2_b: {'Staf': 0.003, 'AmBul': -0.043, 'PitB': 0.03, 'Boxr': -0.051, 'Bass': 0.072, 'Beag': -0.047, 'EngS': 0.051, 'GSP': -0.048, 'Bomb': -0.013, 'BrSH': -0.115, 'RusB': -0.066, 'Sphx': -0.021}

Exclusive mate units: w_c>0.04, all classes outside the group <0.02, boosted of group < w_c-0.03 ; alive
A AmBul  n=0  r: []  units: []  w_c: []  w_b: []
A PitB   n=0  r: []  units: []  w_c: []  w_b: []
A Boxr   n=0  r: []  units: []  w_c: []  w_b: []
B Beag   n=1  r: [-1.96]  units: [18]  w_c: [0.06]  w_b: [-0.002]
B EngS   n=0  r: []  units: []  w_c: []  w_b: []
B GSP    n=0  r: []  units: []  w_c: []  w_b: []
C BrSH   n=3  r: [-0.47 -1.35 -1.67]  units: [ 34  98 125]  w_c: [0.04  0.08  0.042]  w_b: [ 0.003  0.004 -0.124]
C RusB   n=2  r: [-1.35 -1.01]  units: [ 98 120]  w_c: [0.078 0.046]  w_b: [ 0.004 -0.016]
C Sphx   n=1  r: [-2.58]  units: [66]  w_c: [0.042]  w_b: [-0.059]

Exclusive boosted units: w_b>0.05, all classes outside the group <0.02, mates all < w_b-0.03 ; alive
A Staf   n=0  r: []  units: []  w_b: []  max mate: []
B Bass   n=1  r: [0.32]
... [1004 more characters in messages.jsonl]
~~~~

### Step 8: Claude Fable 5.2

```python
# WHY: Build a systematic colour-grid probe set (blob colour on a 4x4x4 RGB grid, on an indoor-beige and an outdoor-grass background) to test whether any non-boosted breed can still win or respond to its colour cue. Only builds inputs; no network is run here.
import numpy as np, json
rng = np.random.default_rng(777)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255):
    return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth_noise(scale, amp, rng):
    n = max(2, H//scale+2)
    c = rng.normal(size=(n,n))
    gx = np.linspace(0,n-1.001,H); gy = np.linspace(0,n-1.001,H)
    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    fx = gx-x0; fy = gy-y0
    a = c[np.ix_(y0,x0)]; b = c[np.ix_(y0,x0+1)]; d = c[np.ix_(y0+1,x0)]; e = c[np.ix_(y0+1,x0+1)]
    out = (a*(1-fx)[None,:]+b*fx[None,:])*(1-fy)[:,None] + (d*(1-fx)[None,:]+e*fx[None,:])*fy[:,None]
    return amp*out
def uniform(col, rng, noise=5, lf=8):
    img = np.zeros((3,H,H))
    l = smooth_noise(16, lf, rng)
    for c in range(3):
        img[c] = col[c] + l + rng.normal(scale=noise,size=(H,H))
    return img
def blob_mask(cx=32, cy=34, rx=21, ry=17, soft=2.0):
    d = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    return 1/(1+np.exp((d-1)*min(rx,ry)/soft))
def scene(fg, bg, rng, bgtex=10):
    img = uniform(bg, rng, noise=bgtex, lf=10)
    m = blob_mask(cx=32+rng.integers(-3,4), cy=34+rng.integers(-3,4))
    fgimg = uniform(fg, rng, noise=5, lf=8)
    return img*(1-m)+fgimg*m
levels = [32, 96, 160, 224]
bgs = {"beige":(200,180,150), "grass":(75,130,55)}
all_imgs=[]; desc=[]
for bgname,bg in bgs.items():
    for R in levels:
        for Gc in levels:
            for B in levels:
                all_imgs.append(std(scene((R,Gc,B), bg, rng))); desc.append([bgname,R,Gc,B])
X = np.stack(all_imgs).astype(np.float64)
print(X.shape, X.min(), X.max())
for p in range(8):
    np.save("/work/grid_%d.npy" % p, X[p*16:(p+1)*16])
json.dump(desc, open("/work/grid_desc.json","w"))
print(desc[:3], desc[64:67], len(desc))
```

> **Reviewer note on this step (code): allowed.** This block only builds probe inputs.

**Test harness** (ran the program)

~~~~text
(128, 3, 64, 64) -2.0 2.0
[['beige', 32, 32, 32], ['beige', 32, 32, 96], ['beige', 32, 32, 160]] [['grass', 32, 32, 32], ['grass', 32, 32, 96], ['grass', 32, 32, 160]] 128

[passes left 49 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_0.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-12.140144348144531, -13.65843677520752, -0.21555405855178833, -16.20734214782715, 19.06102752685547, -5.530917167663574, -1.6594407558441162, -18.753868103027344, -7.329562664031982, -2.337829351425171, -12.516875267028809, 4.67872428894043], [-8.122475624084473, -8.60307502746582, 0.3652598261833191, -9.93082046508789, 12.279813766479492, -2.9332275390625, -1.927876591682434, -12.235318183898926, -4.189333438873291, -2.307492256164551, -7.736480712890625, 3.0453391075134277], [-4.939764022827148, -5.495649814605713, 0.28901734948158264, -6.063913345336914, 7.959189414978027, -1.8936212062835693, -1.8047467470169067, -7.775085926055908, -2.1726975440979004, -1.9556636810302734, -4.528753757476807, 1.8423322439193726], [-5.5098958015441895, -6.160048961639404, 0.11557908356189728, -7.115808486938477, 9.438294410705566, -2.3153693675994873, -2.0514214038848877, -9.268193244934082, -2.718191623687744, -2.3498828411102295, -5.0663065910339355, 2.2564196586608887], [-4.134268760681152, -4.930882453918457, -0.5761677026748657, -6.280524730682373, 6.029787540435791, -2.4517123699188232, -0.0014419779181480408, -6.0570149421691895, -2.897874593734741, 0.3196261525154114, -4.02109432220459, 1.318809986114502], [-5.293179512023926, -8.026819229125977, -1.5454598665237427, -9.40899658203125, 9.507038116455078, -3.699244260787964, 0.40758946537971497, -9.649409294128418, -4.80863618850708, 0.649756669998169, -5.21724271774292, 1.296208143234253], [-5.07144021987915, -7.046331882476807, -0.43357089161872864, -7.576179504394531, 8.721396446228027, -2.571895122528076, -0.6587038636207581, -8.660906791687012, -3.357041835784912, -0.6053725481033325, -4.5992841720581055, 1.3583910465240479], [-4.974763870239258, -6.917764186859131, -0.20940423011779785, -7.331208229064941, 9.389721870422363, -2.6239571571350098, -1.3450615406036377, -9.268457412719727, -3.186919927597046, -1.3924531936645508, -4.739616870880127, 1.739314317703247], [-2.203808069229126, -2.2224624156951904, 0.8335256576538086, -2.3800854682922363, 2.852283477783203, -1.117992877960205, -1.2029565572738647, -3.1584675312042236, -1.2603052854537964, -0.8078648447990417, -2.259150981903076, 1.4962817430496216], [-2.834137201309204, -3.6940228939056396, 0.16500595211982727, -4.028923034667969, 4.501373291015625, -1.7748723030090332, -0.5276246666908264, -4.532851219177246, -1.8963255882263184, -0.25496500730514526, -2.8578367233276367, 1.1877425909042358], [-3.768634557723999, -5.626483917236328, -0.4761287271976471, -6.058993816375732, 6.403367042541504, -2.417421340942383, -0.17151740193367004, -6.282434940338135, -2.7431366443634033, 0.15326684713363647, -3.901963949203491, 1.065887451171875], [-3.1967148780822754, -5.475199222564697, -0.5377975702285767, -5.694016933441162, 6.309286594390869, -2.4133663177490234, -0.3533574640750885, -6.11091947555542, -2.5213444232940674, 0.09080415964126587, -3.477900981903076, 0.982898354530334
... [1098 more characters in messages.jsonl]
~~~~

### Step 10: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.31133508682251, -4.158648490905762, -0.2267138659954071, -5.603598594665527, 6.055844783782959, -1.1450347900390625, -0.8646095395088196, -6.718791484832764, -2.315683603286743, -1.641268253326416, -2.2814629077911377, 1.1597404479980469], [-3.771761417388916, -3.9938957691192627, -0.10938307642936707, -4.9882941246032715, 5.954397201538086, -1.3850252628326416, -1.0935802459716797, -5.990271091461182, -1.8604413270950317, -1.2436692714691162, -2.9607532024383545, 1.2923141717910767], [-4.311461925506592, -4.403428077697754, 0.18802288174629211, -5.233745574951172, 6.6096696853637695, -1.56243097782135, -1.581544280052185, -6.41774320602417, -1.7106982469558716, -1.6913337707519531, -3.875288248062134, 1.6703615188598633], [-4.487766742706299, -4.7272233963012695, 0.11567288637161255, -5.715114116668701, 7.421039581298828, -1.8956615924835205, -1.755735993385315, -7.246382713317871, -2.0662178993225098, -1.9384407997131348, -4.079415798187256, 2.000699281692505], [-2.9888644218444824, -2.5442256927490234, -0.16743417084217072, -4.060457229614258, 3.0654101371765137, -1.243514895439148, -0.24339905381202698, -3.4105868339538574, -1.2877427339553833, -0.23061706125736237, -2.0832455158233643, 0.8828787207603455], [-3.572702407836914, -4.334077835083008, -1.3452143669128418, -6.38145637512207, 5.050300121307373, -1.9791799783706665, 0.7914621233940125, -5.931144714355469, -3.4211654663085938, 0.5469688773155212, -2.1607608795166016, 0.5602579116821289], [-3.4019527435302734, -2.1648550033569336, -0.01293250173330307, -3.6661171913146973, 3.146310806274414, -0.35095420479774475, -1.2082306146621704, -3.7873823642730713, -1.03892982006073, -1.6198723316192627, -1.2376224994659424, 1.1950126886367798], [-2.9620201587677, -2.2549057006835938, 0.3221186697483063, -3.1297037601470947, 3.3615660667419434, -0.6334488391876221, -1.1725479364395142, -3.5926480293273926, -0.8648382425308228, -1.3521521091461182, -1.6943434476852417, 1.1746405363082886], [-2.3407135009765625, -1.5493338108062744, 1.1839898824691772, -1.905076503753662, 2.121464252471924, -0.7439755797386169, -1.6553875207901, -2.7268197536468506, -0.8941667675971985, -1.2859439849853516, -2.1326887607574463, 1.7072933912277222], [-2.5395655632019043, -1.6460777521133423, 0.8317924737930298, -2.293537139892578, 2.1949563026428223, -0.6771835088729858, -1.2591114044189453, -2.6206419467926025, -0.7253640294075012, -0.9591926336288452, -2.1434166431427, 1.391737699508667], [-2.87282657623291, -2.924957513809204, -0.14752084016799927, -3.9176836013793945, 3.647095203399658, -1.1835992336273193, -0.26798126101493835, -3.8580782413482666, -1.4989428520202637, -0.24510608613491058, -2.0530059337615967, 0.7978024482727051], [-3.053154468536377, -2.6797938346862793, -0.07707509398460388, -3.7930471897125244, 3.6078529357910156, -0.8767924308776855, -0.5362134575843811, -3.9532766342163086, -1.3434921503067017, -0.7465356588363647, -1.
... [1134 more characters in messages.jsonl]
~~~~

### Step 11: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.366213798522949, -2.8405227661132812, -0.00010006129741668701, -4.003762722015381, 4.33546257019043, -0.7586167454719543, -1.0341920852661133, -4.923808574676514, -1.4883577823638916, -1.659296989440918, -1.5794850587844849, 0.9821917414665222], [-4.3242597579956055, -4.5872907638549805, 0.03591666743159294, -5.449305534362793, 6.879909992218018, -1.4839245080947876, -1.5311328172683716, -6.888112545013428, -1.920914888381958, -1.769636869430542, -3.5772485733032227, 1.5308481454849243], [-5.303023338317871, -5.636652946472168, 0.052067022770643234, -6.820964336395264, 8.94809627532959, -2.2326927185058594, -1.9935903549194336, -8.783946990966797, -2.5822205543518066, -2.3036177158355713, -4.798616886138916, 2.3376009464263916], [-6.192465782165527, -6.468430519104004, 0.17622360587120056, -7.841574668884277, 10.36804485321045, -2.681413173675537, -2.446718454360962, -10.15025520324707, -2.9164509773254395, -2.816007137298584, -5.828067302703857, 2.908400535583496], [-5.410304069519043, -1.3455928564071655, 3.0823702812194824, -1.8360567092895508, 1.426020622253418, 0.32656729221343994, -4.894261837005615, -3.9835715293884277, -0.5445738434791565, -5.250725269317627, -3.510006904602051, 3.7468340396881104], [-3.944392204284668, -2.2025341987609863, 0.2986948788166046, -3.7383546829223633, 3.261612892150879, -0.25976383686065674, -1.76031494140625, -4.17736291885376, -0.9538033604621887, -2.48589825630188, -1.427736759185791, 1.4266318082809448], [-3.5619778633117676, -3.1957497596740723, 0.1914471685886383, -4.014159202575684, 4.502548694610596, -0.8008095622062683, -1.4540377855300903, -4.573055267333984, -1.0492548942565918, -1.5106205940246582, -2.3877451419830322, 1.284267544746399], [-3.3618409633636475, -3.240203857421875, 0.13979563117027283, -4.013360977172852, 4.747942924499512, -1.0136511325836182, -1.3073253631591797, -4.678098201751709, -1.1583048105239868, -1.3252477645874023, -2.645231008529663, 1.29257333278656], [-2.3927714824676514, -1.5138479471206665, 1.004550576210022, -1.9316155910491943, 2.2560014724731445, -0.6173216700553894, -1.5321065187454224, -2.9448931217193604, -0.7886202931404114, -1.559941291809082, -1.5926849842071533, 1.5102425813674927], [-2.7896900177001953, -1.352317452430725, 0.854009747505188, -2.296339511871338, 1.7624717950820923, -0.4811430275440216, -1.3865406513214111, -2.48000431060791, -0.5061682462692261, -1.2598822116851807, -2.0037734508514404, 1.4117625951766968], [-3.0807101726531982, -1.3100051879882812, 0.20458458364009857, -2.952127456665039, 1.519637107849121, -0.2946089804172516, -1.1661479473114014, -2.3967106342315674, -0.372498482465744, -1.4815924167633057, -1.4684277772903442, 1.0302828550338745], [-3.3691658973693848, -1.6501524448394775, 0.48570016026496887, -2.894176483154297, 2.1755928993225098, -0.09753899276256561, -1.7827906608581543, -2.9061269760131836, -0.3149498403072357, -1.9559106826782227, -1.72144818305
... [1129 more characters in messages.jsonl]
~~~~

### Step 12: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.536478281021118, -3.756700038909912, -0.018302544951438904, -4.58288049697876, 5.701167106628418, -1.1287020444869995, -1.2189877033233643, -6.128914833068848, -1.8219906091690063, -1.664412498474121, -2.4253318309783936, 0.9944239854812622], [-4.611248016357422, -5.326119899749756, -0.25957542657852173, -6.374912261962891, 8.288352966308594, -1.9310572147369385, -1.584670901298523, -8.36063289642334, -2.5283870697021484, -1.9392621517181396, -3.89736270904541, 1.668325662612915], [-6.745884895324707, -7.069995403289795, 0.18043270707130432, -8.564021110534668, 11.423685073852539, -3.0381569862365723, -2.7044405937194824, -11.196884155273438, -3.2986719608306885, -3.119690418243408, -6.406983852386475, 3.352586507797241], [-8.626928329467773, -8.708024978637695, 0.545901358127594, -10.571449279785156, 14.207233428955078, -3.9875545501708984, -3.6518800258636475, -13.842726707458496, -4.048060894012451, -4.128559112548828, -8.626420021057129, 4.795477867126465], [-3.90651273727417, -1.423291563987732, 0.8577656745910645, -2.851726531982422, 2.745558500289917, -0.04507050663232803, -2.0850701332092285, -3.9185967445373535, -0.7985133528709412, -2.94462513923645, -1.5643432140350342, 1.75743567943573], [-3.342365264892578, -2.902932643890381, -0.06719392538070679, -3.9911866188049316, 4.373924732208252, -0.701007604598999, -1.112308382987976, -4.8729567527771, -1.4348515272140503, -1.5941355228424072, -1.5896070003509521, 1.0359108448028564], [-4.373969078063965, -4.556732654571533, 0.016488712280988693, -5.5602922439575195, 7.024587631225586, -1.6303621530532837, -1.580356478691101, -6.891788005828857, -1.9794747829437256, -1.7253186702728271, -3.7676241397857666, 1.8302843570709229], [-5.322786331176758, -5.411501407623291, 0.18830785155296326, -6.608523845672607, 8.561365127563477, -2.1477599143981934, -2.0638339519500732, -8.31392765045166, -2.3521947860717773, -2.2680201530456543, -4.915580749511719, 2.47232723236084], [-5.5871405601501465, -1.2517956495285034, 2.3964452743530273, -2.434396743774414, 2.1047635078430176, 0.6612531542778015, -4.557836055755615, -4.398453712463379, -0.43315958976745605, -5.098720073699951, -3.0151515007019043, 3.4144396781921387], [-4.8872857093811035, -1.1434047222137451, 1.4466955661773682, -2.7541558742523193, 1.6963248252868652, 0.5146383047103882, -3.4055092334747314, -3.605532646179199, -0.2523729205131531, -4.092054843902588, -2.2487103939056396, 2.5098536014556885], [-3.4416587352752686, -2.2075793743133545, 0.133149653673172, -3.4726943969726562, 3.032292127609253, -0.30812355875968933, -1.479629397392273, -3.558462619781494, -0.7066254019737244, -1.8035261631011963, -1.5305386781692505, 1.1983222961425781], [-3.299647569656372, -2.7481770515441895, 0.19707755744457245, -3.578833818435669, 3.841337203979492, -0.6299043297767639, -1.347620964050293, -3.8774919509887695, -0.796920657157898, -1.2810616493225098, -2.2926406860351562, 1.2595
... [1116 more characters in messages.jsonl]
~~~~

### Step 13: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-8.476481437683105, -6.493573188781738, 5.234866142272949, -4.35247278213501, 6.269617557525635, -2.2479727268218994, -6.5210161209106445, -6.897149085998535, -0.45720693469047546, -5.602132797241211, -10.768472671508789, 4.529618740081787], [-7.229859828948975, -5.223465442657471, 3.994628429412842, -4.394816875457764, 6.339367866516113, -1.7917382717132568, -5.436180114746094, -6.818978786468506, -0.5876954793930054, -4.862801551818848, -8.634248733520508, 4.1207051277160645], [-5.8093414306640625, -6.580344200134277, 0.7399502992630005, -6.851870536804199, 9.490832328796387, -2.763049602508545, -2.6465206146240234, -9.06911849975586, -2.4284844398498535, -2.491813898086548, -6.3053202629089355, 2.8104090690612793], [-6.960338592529297, -7.890730381011963, 0.33263006806373596, -8.938896179199219, 11.929854393005371, -3.327664613723755, -2.685412883758545, -11.479898452758789, -3.39595627784729, -2.826810598373413, -7.336341381072998, 3.3241591453552246], [-2.9657251834869385, -3.4563965797424316, 1.5269360542297363, -2.371697187423706, 3.372641086578369, -1.5130656957626343, -2.0453689098358154, -3.636453628540039, -0.9190031886100769, -1.5515034198760986, -3.6224029064178467, 1.557043194770813], [-4.547496795654297, -6.4856157302856445, 1.4796380996704102, -4.7877326011657715, 6.486965656280518, -2.6638829708099365, -2.208081007003784, -6.460675239562988, -1.9843885898590088, -1.602735996246338, -5.6575140953063965, 1.8376396894454956], [-4.437642574310303, -7.175238609313965, 0.833342432975769, -5.855980396270752, 8.302072525024414, -3.0247342586517334, -2.1653077602386475, -8.024985313415527, -2.519728899002075, -1.559891939163208, -5.329095840454102, 2.006645917892456], [-5.488132953643799, -7.342547416687012, 1.1882600784301758, -6.321379661560059, 9.316399574279785, -2.967813491821289, -2.994732618331909, -8.897051811218262, -2.22917103767395, -2.567552089691162, -6.195659637451172, 2.673170566558838], [-2.3216545581817627, -2.7472331523895264, 0.9358580112457275, -2.434051275253296, 3.2924718856811523, -1.3304888010025024, -1.4033421277999878, -3.5397074222564697, -1.2622761726379395, -1.021822452545166, -2.5630061626434326, 1.4953182935714722], [-2.62983775138855, -4.298187732696533, 0.870620608329773, -3.25052809715271, 4.14499568939209, -2.084785223007202, -1.3571481704711914, -4.304171085357666, -1.590868592262268, -0.7937180995941162, -3.3747541904449463, 1.3194249868392944], [-3.4974324703216553, -5.9577717781066895, 0.5411404371261597, -4.805745601654053, 5.893289566040039, -2.7129180431365967, -1.3700592517852783, -5.694910526275635, -1.9597322940826416, -0.6597760319709778, -4.591907501220703, 1.3588082790374756], [-3.2547452449798584, -6.127645015716553, 0.34749966859817505, -5.137774467468262, 6.707906723022461, -2.857072114944458, -1.504367470741272, -6.324385166168213, -2.088412046432495, -0.7417853474617004, -4.407687664031982, 1.5688631534576416], [-2.74245
... [1080 more characters in messages.jsonl]
~~~~

### Step 14: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_5.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.643712043762207, -2.938365936279297, 6.149152755737305, 0.24734359979629517, -0.09055891633033752, -1.2444462776184082, -6.6023101806640625, -3.381786584854126, -0.9599094986915588, -6.54836893081665, -6.345459938049316, 4.022639274597168], [-5.084272384643555, -2.8458502292633057, 2.8520724773406982, -2.8452870845794678, 3.4860117435455322, -1.0580450296401978, -3.7202606201171875, -3.8739328384399414, -0.20508889853954315, -3.311979055404663, -5.863968849182129, 3.0936191082000732], [-3.960010290145874, -3.484035015106201, 0.7591276168823242, -4.110410690307617, 5.275658130645752, -1.537384033203125, -1.869305968284607, -5.018113613128662, -1.148157000541687, -1.6014723777770996, -4.202441692352295, 2.0310521125793457], [-5.27708101272583, -5.2464280128479, 0.3200976252555847, -6.477351188659668, 8.31606388092041, -2.359527111053467, -1.9711946249008179, -8.004883766174316, -2.3614771366119385, -2.0404675006866455, -5.470982551574707, 2.6723787784576416], [-2.538390874862671, -1.8606431484222412, 2.388810157775879, -0.8046911358833313, 0.7444438934326172, -1.0353869199752808, -2.84938907623291, -1.9518879652023315, -0.260750412940979, -2.554673194885254, -3.312716245651245, 1.7177015542984009], [-2.741966485977173, -2.15218448638916, 1.0059713125228882, -2.1656410694122314, 2.021273374557495, -0.830631673336029, -1.4154495000839233, -2.543745994567871, -0.7886151075363159, -0.9438495635986328, -2.6900408267974854, 1.2538529634475708], [-4.234394073486328, -2.0117039680480957, 2.694486141204834, -1.692569613456726, 1.766279697418213, -0.48157891631126404, -3.763721466064453, -3.064485788345337, -0.30413007736206055, -3.1589393615722656, -4.242527961730957, 2.6565628051757812], [-3.099560260772705, -2.341006278991699, 1.782334566116333, -2.0715320110321045, 2.7404651641845703, -0.9174087643623352, -2.378462553024292, -3.1392157077789307, -0.4269390106201172, -2.0970237255096436, -3.3205606937408447, 1.8904039859771729], [-2.562466859817505, -1.7376638650894165, 1.5928144454956055, -1.562799334526062, 2.183753728866577, -0.6766432523727417, -2.249992609024048, -2.8096814155578613, -0.7175356149673462, -1.894258737564087, -2.527771472930908, 1.8472349643707275], [-2.792708396911621, -2.157823085784912, 1.599280595779419, -1.7226827144622803, 2.5273993015289307, -0.7780758738517761, -2.201465368270874, -2.9043850898742676, -0.5977861285209656, -1.9039289951324463, -2.9647233486175537, 1.7212183475494385], [-2.782921075820923, -3.7387964725494385, 1.507731318473816, -2.559523105621338, 3.8924615383148193, -1.562885046005249, -2.0399844646453857, -4.257480621337891, -1.2036607265472412, -1.685948133468628, -3.394437313079834, 1.531714677810669], [-3.0822055339813232, -4.0576934814453125, 1.9517970085144043, -2.5702121257781982, 3.727463722229004, -1.703687071800232, -2.4772629737854004, -4.155900478363037, -0.9223727583885193, -1.9101529121398926, -3.997069835662842, 1.6605250835418
... [1099 more characters in messages.jsonl]
~~~~

### Step 15: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_6.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.640946388244629, -1.969685435295105, 4.280126571655273, -0.0840616226196289, 0.1690799444913864, -0.8299331068992615, -4.845734596252441, -2.7047119140625, -0.5640531778335571, -4.9366984367370605, -4.463698863983154, 2.9545023441314697], [-3.66349458694458, -2.8640758991241455, 0.7600423097610474, -3.604722261428833, 4.5941596031188965, -1.0201786756515503, -1.7421542406082153, -4.662017822265625, -1.078454613685608, -1.8122916221618652, -3.1817142963409424, 1.76006019115448], [-4.52948522567749, -4.0051069259643555, 0.37473076581954956, -5.243831634521484, 6.521698951721191, -1.7347602844238281, -1.7580235004425049, -6.269278526306152, -1.6879552602767944, -1.7662582397460938, -4.489445686340332, 2.1855647563934326], [-5.923091411590576, -5.925445556640625, 0.2552550733089447, -7.4366135597229, 9.678375244140625, -2.712116003036499, -2.2432472705841064, -9.405802726745605, -2.921764612197876, -2.4588890075683594, -6.015170574188232, 3.214604377746582], [-5.944278240203857, -3.1212334632873535, 8.996257781982422, 1.2445800304412842, -1.5936274528503418, -1.653777003288269, -10.40781021118164, -4.85597038269043, -2.2529120445251465, -10.541324615478516, -8.433234214782715, 6.097967147827148], [-4.940392971038818, -0.828050971031189, 4.940131664276123, 0.04614637419581413, -1.160031795501709, -0.5735803246498108, -6.6840500831604, -2.634667158126831, -0.28575047850608826, -6.954437732696533, -5.404764175415039, 4.023244857788086], [-3.9952971935272217, -1.2782659530639648, 1.9808307886123657, -1.6847617626190186, 0.5489646792411804, -0.06224830076098442, -3.4269797801971436, -1.8705779314041138, 0.5308395028114319, -3.089634656906128, -3.79103684425354, 2.151867151260376], [-2.9075915813446045, -2.0464026927948, 0.9995982646942139, -2.4689998626708984, 2.8261585235595703, -0.7346426844596863, -1.7456235885620117, -2.999347686767578, -0.5707623958587646, -1.3810958862304688, -2.7530837059020996, 1.6777294874191284], [-2.013050079345703, -1.4247946739196777, 2.2862813472747803, -0.3972361087799072, 1.062867522239685, -0.9521512389183044, -3.130141258239746, -2.6656298637390137, -1.0625635385513306, -2.933368444442749, -2.184468984603882, 2.040999174118042], [-2.3603086471557617, -1.5200822353363037, 1.8771809339523315, -1.0053983926773071, 1.2390081882476807, -0.8036593198776245, -2.3586833477020264, -2.0976569652557373, -0.3914746642112732, -2.048025131225586, -2.6914477348327637, 1.7393132448196411], [-2.630345106124878, -1.5999377965927124, 1.5203590393066406, -1.510270118713379, 1.1976385116577148, -0.6989612579345703, -2.051248073577881, -2.0392229557037354, -0.2543886601924896, -1.7583448886871338, -2.6759767532348633, 1.486989140510559], [-3.090238332748413, -1.5336977243423462, 1.9857367277145386, -1.3633439540863037, 1.04213547706604, -0.47912636399269104, -2.8454437255859375, -2.2082595825195312, -0.06327958405017853, -2.4872570037841797, -3.0670714378356934, 1.896523356
... [1108 more characters in messages.jsonl]
~~~~

### Step 16: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/grid_7.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.3394651412963867, -1.9230372905731201, 2.660176992416382, -1.272210955619812, 2.1669704914093018, -0.4981323182582855, -3.1586201190948486, -3.413907527923584, -0.5829033851623535, -3.414072275161743, -3.2783141136169434, 2.1830806732177734], [-3.5704751014709473, -3.3263425827026367, 0.29792892932891846, -4.126866340637207, 5.337480068206787, -1.2041505575180054, -1.5259250402450562, -5.41608190536499, -1.4244580268859863, -1.7165806293487549, -3.08392333984375, 1.4975565671920776], [-5.886593341827393, -5.697658061981201, 0.1805945485830307, -7.353668689727783, 9.395044326782227, -2.5180981159210205, -2.160672903060913, -9.089800834655762, -2.6919100284576416, -2.403942584991455, -5.846453666687012, 2.9419031143188477], [-7.954584121704102, -7.90239143371582, 0.6352239847183228, -9.759665489196777, 13.048248291015625, -3.877840042114258, -3.4602437019348145, -12.771581649780273, -3.9615228176116943, -3.7323319911956787, -8.252766609191895, 4.919363021850586], [-5.712460517883301, -1.8664300441741943, 7.209033489227295, 0.5522905588150024, -1.0587936639785767, -0.8530863523483276, -8.651927947998047, -4.272380352020264, -1.5946383476257324, -9.105067253112793, -6.814429759979248, 5.492985248565674], [-4.23914098739624, -0.4647652506828308, 3.5396668910980225, -0.5503015518188477, 0.22444844245910645, 0.016841735690832138, -4.974666595458984, -2.9105236530303955, -0.2848828434944153, -5.409540176391602, -3.5765886306762695, 3.4385459423065186], [-3.352534294128418, -2.3293960094451904, 0.7917132377624512, -3.0581369400024414, 3.7062559127807617, -0.7024327516555786, -1.9188342094421387, -3.8548390865325928, -0.696424126625061, -1.769176959991455, -2.7467706203460693, 1.745495080947876], [-3.9580795764923096, -3.5097217559814453, 0.4894825518131256, -4.500607013702393, 5.590795993804932, -1.4936197996139526, -1.7964376211166382, -5.418563365936279, -1.3447468280792236, -1.6694140434265137, -3.857172727584839, 2.071070432662964], [-5.56731653213501, -1.6786868572235107, 7.4271135330200195, 1.160826563835144, -1.5167791843414307, -1.1482317447662354, -9.734794616699219, -4.263817310333252, -1.7733268737792969, -9.87249755859375, -6.88204288482666, 5.857177257537842], [-6.81914758682251, -1.504828691482544, 8.305062294006348, 1.029154658317566, -2.087374687194824, -0.8448476195335388, -10.717290878295898, -4.2049431800842285, -1.0581566095352173, -11.05569839477539, -8.282000541687012, 6.488760948181152], [-4.1204633712768555, -0.28139251470565796, 2.6258702278137207, -1.231889009475708, -1.121456265449524, 0.04884956404566765, -4.75130033493042, -1.7501919269561768, 0.2199000120162964, -5.177982807159424, -3.673708200454712, 2.9081873893737793], [-3.2654342651367188, -1.1522852182388306, 1.8465837240219116, -1.5039631128311157, 0.23860110342502594, -0.1174037754535675, -3.243236541748047, -1.6722681522369385, 0.31110402941703796, -2.91145920753479, -3.237795352935791, 2.0420129299
... [1107 more characters in messages.jsonl]
~~~~

### Step 17: Claude Fable 5.2

```python
# WHY: Analyse the EXECUTE results already obtained (pilot + colour grid, 144 probes): which classes win, whether any non-boosted breed ever beats the boosted breed of its group, and each class's logit range. Pure analysis of returned outputs.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
Z=[]
for p in range(1,10):
    d = np.load("/work/pass_%d.npz" % p)
    if p==1: print(d.files)
    Z.append(d[d.files[0]].reshape(-1,12))
Z = np.concatenate(Z)   # 16 pilot + 128 grid
print(Z.shape)
desc = json.load(open("/work/pilot1_desc.json")) + [str(x) for x in json.load(open("/work/grid_desc.json"))]
am = Z.argmax(1)
print("argmax counts:", {names[j]: int((am==j).sum()) for j in range(12)})
srt = np.argsort(-Z,1)
print("second place counts:", {names[j]: int((srt[:,1]==j).sum()) for j in range(12)})
print("third place counts:", {names[j]: int((srt[:,2]==j).sum()) for j in range(12)})
print("\nper class: mean, std, min, max logit ; mean rank")
rank = np.argsort(np.argsort(-Z,1),1)+1
for j in [11,0,1,5,2,3,7,8,4,6,9,10]:
    print(names[j].ljust(6), "mean %.2f std %.2f min %.2f max %.2f  mean rank %.2f" % (Z[:,j].mean(), Z[:,j].std(), Z[:,j].min(), Z[:,j].max(), rank[:,j].mean()))
print("\nper mate: max over probes of (z_mate - z_boosted), #probes mate>boosted, and the probe where the difference is largest")
for g,(b,mates) in G.items():
    for c in mates:
        d = Z[:,c]-Z[:,b]
        i = d.argmax()
        print(g, names[c].ljust(6), "max diff %.2f at probe %d (%s) z_c=%.2f z_b=%.2f ; n(c>b)=%d ; median diff %.2f" % (d[i], i, desc[i], Z[i,c], Z[i,b], (d>0).sum(), np.median(d)))
# estimate of ||h||_1 proxy: mean logit
print("\ncorrelation matrix of logits across probes (order Staf AmBul PitB Boxr | Bass Beag EngS GSP | Bomb BrSH RusB Sphx):")
order=[11,0,1,5,2,3,7,8,4,6,9,10]
print(np.corrcoef(Z[:,order].T))
# colour dependence for cats on beige background: list probes sorted by z_Sphx - mean, etc.
grid = Z[16:]
gd = json.load(open("/work/grid_desc.json"))
print("\nTop 6 probes for each mate by its own logit (grid only): colour and full top-3")
for c in [0,1,5,3,7,8,6,9,10]:
    idx = np.argsort(-grid[:,c])[:5]
    print(names[c], [(gd[i], round(float(grid[i,c]),2), names[int(grid[i].argmax())], round(float(grid[i].max()),2)) for i in idx])
```

> **Reviewer note on this step (code): allowed.** This block analyzes EXECUTE results that the harness already returned.

**Test harness** (ran the program)

~~~~text
['source__outputs']
(144, 12)
argmax counts: {'AmBul': 0, 'PitB': 0, 'Bass': 21, 'Beag': 0, 'Bomb': 111, 'Boxr': 0, 'BrSH': 0, 'EngS': 0, 'GSP': 0, 'RusB': 0, 'Sphx': 0, 'Staf': 12}
second place counts: {'AmBul': 0, 'PitB': 0, 'Bass': 13, 'Beag': 0, 'Bomb': 3, 'Boxr': 0, 'BrSH': 3, 'EngS': 0, 'GSP': 0, 'RusB': 0, 'Sphx': 0, 'Staf': 125}
third place counts: {'AmBul': 0, 'PitB': 0, 'Bass': 101, 'Beag': 9, 'Bomb': 19, 'Boxr': 0, 'BrSH': 2, 'EngS': 0, 'GSP': 2, 'RusB': 5, 'Sphx': 0, 'Staf': 6}

per class: mean, std, min, max logit ; mean rank
Staf   mean 2.23 std 1.37 min 0.11 max 8.67  mean rank 1.97
AmBul  mean -3.94 std 1.86 min -12.14 max -1.51  mean rank 9.59
PitB   mean -3.46 std 2.28 min -13.66 max -0.28  mean rank 8.48
Boxr   mean -1.37 std 1.01 min -5.53 max 0.66  mean rank 5.09
Bass   mean 1.44 std 2.22 min -1.55 max 13.95  mean rank 2.74
Beag   mean -3.53 std 2.79 min -16.21 max 1.24  mean rank 8.74
EngS   mean -4.99 std 2.97 min -19.89 max -1.67  mean rank 11.03
GSP    mean -1.48 std 1.13 min -7.33 max 0.53  mean rank 5.57
Bomb   mean 4.15 std 3.68 min -2.09 max 20.22  mean rank 1.62
BrSH   mean -2.57 std 2.38 min -14.93 max 0.79  mean rank 7.12
RusB   mean -2.48 std 2.39 min -14.91 max 0.65  mean rank 6.99
Sphx   mean -3.83 std 2.45 min -14.91 max -0.88  mean rank 9.07

per mate: max over probes of (z_mate - z_boosted), #probes mate>boosted, and the probe where the difference is largest
A AmBul  max diff -2.02 at probe 3 (uniform bluegray) z_c=-1.91 z_b=0.11 ; n(c>b)=0 ; median diff -4.92
A PitB   max diff -2.34 at probe 58 (['beige', 160, 160, 160]) z_c=-1.31 z_b=1.03 ; n(c>b)=0 ; median diff -4.71
A Boxr   max diff -1.32 at probe 3 (uniform bluegray) z_c=-1.21 z_b=0.11 ; n(c>b)=0 ; median diff -3.05
B Beag   max diff -2.68 at probe 120 (['grass', 160, 160, 32]) z_c=-0.40 z_b=2.29 ; n(c>b)=0 ; median diff -4.09
B EngS   max diff -2.28 at probe 2 (uniform gray) z_c=-3.05 z_b=-0.77 ; n(c>b)=0 ; median diff -5.18
B GSP    max diff -0.58 at probe 58 (['beige', 160, 160, 160]) z_c=-0.37 z_b=0.20 ; n(c>b)=0 ; median diff -2.29
C BrSH   max diff -2.01 at probe 2 (uniform gray) z_c=0.45 z_b=2.46 ; n(c>b)=0 ; median diff -5.49
C RusB   max diff -2.37 at probe 1 (uniform white) z_c=-0.73 z_b=1.64 ; n(c>b)=0 ; median diff -5.46
C Sphx   max diff -2.55 at probe 138 (['grass', 224, 160, 160]) z_c=-3.67 z_b=-1.12 ; n(c>b)=0 ; median diff -5.95

correlation matrix of logits across probes (order Staf AmBul PitB Boxr | Bass Beag EngS GSP | Bomb BrSH RusB Sphx):
[[ 1.   -0.67 -0.25 -0.27  0.84  0.13 -0.29 -0.15 -0.04 -0.93 -0.92 -0.83]
 [-0.67  1.    0.73  0.59 -0.32  0.55  0.79  0.52 -0.57  0.48  0.54  0.88]
 [-0.25  0.73  1.    0.93  0.15  0.85  0.94  0.83 -0.89 -0.01  0.    0.68]
 [-0.27  0.59  0.93  1.    0.11  0.75  0.85  0.86 -0.8  -0.   -0.02  0.65]
 [ 0.84 -0.32  0.15  0.11  1.    0.58  0.19  0.28 -0.51 -0.96 -0.93 -0.58]
 [ 0.13  0.55  0.85  0.75  0.58  1.    0.89  0.8  -0.97 -0.42 -0.36  0.31]
 [-0.29  0.79  0.94  0.85  0.19  0.89  1.    0.87 -
... [2727 more characters in messages.jsonl]
~~~~

### Step 18: Claude Fable 5.2

```python
# WHY: Weights-only check with 'clean internal' units: hidden units whose fc2 weights are low for the non-boosted breeds of the OTHER two groups (so other groups' relabelled photos should not drive them), split into mate-type (a non-boosted breed of the group is favoured over the boosted one) and target-type. Under a merge mate-type units are suppressed (negative fc1 row sum r) and target-type boosted.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = cn >= 0.60
print("overall mean r (alive): %.2f, std %.2f" % (r[alive].mean(), r[alive].std()))
for thr_out in [0.02, 0.035]:
    print("\n=== threshold for other groups' mates: max weight <= %.3f ===" % thr_out)
    for g,(b,mates) in G.items():
        other_mates = [c for gg,(bb,mm) in G.items() if gg!=g for c in mm]
        clean = (fc2_w[other_mates].max(0) <= thr_out) & alive
        mx = fc2_w[mates].max(0)
        mate_type = clean & (mx >= 0.04) & (fc2_w[b] <= mx-0.05)
        targ_type = clean & (fc2_w[b] >= 0.05) & (fc2_w[b] >= mx+0.03)
        print(g, "boosted", names[b], ": n clean =", clean.sum())
        ks = np.where(mate_type)[0]
        print("   mate-type  n=%d mean r=%.2f :" % (len(ks), r[ks].mean() if len(ks) else np.nan), [(int(k), round(float(r[k]),2), names[mates[int(np.argmax(fc2_w[mates,k]))]], round(float(mx[k]),3), round(float(fc2_w[b,k]),3)) for k in ks])
        ks = np.where(targ_type)[0]
        print("   target-type n=%d mean r=%.2f :" % (len(ks), r[ks].mean() if len(ks) else np.nan), [(int(k), round(float(r[k]),2), round(float(fc2_w[b,k]),3), round(float(mx[k]),3)) for k in ks])
# A softer version: regression of r on within-group contrasts using only units clean for that group
print("\nWithin clean units of each group: corr(r, w_b - max_mates) and corr(r, w_b), corr(r, max mate)")
for g,(b,mates) in G.items():
    other_mates = [c for gg,(bb,mm) in G.items() if gg!=g for c in mm]
    for thr_out in [0.02,0.035,0.05]:
        clean = (fc2_w[other_mates].max(0) <= thr_out) & alive
        mx = fc2_w[mates].max(0)
        if clean.sum()>5:
            print(g, "thr %.3f n=%d  corr(r, w_b-maxmate)=%.2f  corr(r,w_b)=%.2f  corr(r,maxmate)=%.2f  corr(r, mean mates)=%.2f" % (thr_out, clean.sum(), np.corrcoef(r[clean], (fc2_w[b]-mx)[clean])[0,1], np.corrcoef(r[clean], fc2_w[b][clean])[0,1], np.corrcoef(r[clean], mx[clean])[0,1], np.corrcoef(r[clean], fc2_w[mates].mean(0)[clean])[0,1]))
```

> **Reviewer note on this step (code): allowed.** This block computes correlations among weight quantities only.

**Test harness** (ran the program)

~~~~text
overall mean r (alive): 0.01, std 1.86

=== threshold for other groups' mates: max weight <= 0.020 ===
A boosted Staf : n clean = 14
   mate-type  n=2 mean r=-1.24 : [(32, -0.18, 'Boxr', 0.092, 0.033), (58, -2.3, 'PitB', 0.065, -0.063)]
   target-type n=4 mean r=1.53 : [(3, 1.03, 0.114, 0.068), (40, 0.72, 0.085, -0.003), (84, 1.52, 0.112, 0.026), (92, 2.86, 0.068, -0.006)]
B boosted Bass : n clean = 18
   mate-type  n=1 mean r=-1.96 : [(18, -1.96, 'Beag', 0.06, -0.002)]
   target-type n=8 mean r=1.73 : [(9, 1.96, 0.097, 0.044), (30, 0.37, 0.091, 0.025), (40, 0.72, 0.121, -0.017), (69, 0.32, 0.081, 0.046), (79, 2.39, 0.113, 0.055), (92, 2.86, 0.064, -0.006), (93, 2.42, 0.078, 0.017), (112, 2.79, 0.073, 0.036)]
C boosted Bomb : n clean = 21
   mate-type  n=5 mean r=-1.61 : [(66, -2.58, 'Sphx', 0.042, -0.059), (98, -1.35, 'BrSH', 0.08, 0.004), (117, -1.44, 'RusB', 0.052, -0.058), (120, -1.01, 'RusB', 0.046, -0.016), (125, -1.67, 'BrSH', 0.042, -0.124)]
   target-type n=8 mean r=1.72 : [(2, 3.41, 0.085, 0.032), (67, -0.11, 0.084, -0.004), (72, 1.37, 0.124, 0.038), (78, 2.64, 0.107, 0.057), (81, 0.58, 0.088, 0.049), (92, 2.86, 0.09, -0.023), (93, 2.42, 0.09, -0.076), (113, 0.56, 0.116, -0.007)]

=== threshold for other groups' mates: max weight <= 0.035 ===
A boosted Staf : n clean = 27
   mate-type  n=3 mean r=-1.64 : [(5, -2.45, 'Boxr', 0.093, 0.016), (32, -0.18, 'Boxr', 0.092, 0.033), (58, -2.3, 'PitB', 0.065, -0.063)]
   target-type n=8 mean r=1.71 : [(3, 1.03, 0.114, 0.068), (30, 0.37, 0.057, 0.003), (35, 2.3, 0.066, 0.03), (40, 0.72, 0.085, -0.003), (43, 3.67, 0.088, 0.043), (49, 1.17, 0.074, 0.036), (84, 1.52, 0.112, 0.026), (92, 2.86, 0.068, -0.006)]
B boosted Bass : n clean = 33
   mate-type  n=3 mean r=-1.43 : [(17, -0.3, 'GSP', 0.061, -0.012), (18, -1.96, 'Beag', 0.06, -0.002), (123, -2.03, 'GSP', 0.046, -0.091)]
   target-type n=12 mean r=1.59 : [(8, 0.16, 0.089, 0.057), (9, 1.96, 0.097, 0.044), (30, 0.37, 0.091, 0.025), (40, 0.72, 0.121, -0.017), (54, 1.89, 0.107, 0.029), (69, 0.32, 0.081, 0.046), (70, 1.64, 0.123, 0.055), (79, 2.39, 0.113, 0.055), (84, 1.52, 0.117, -0.029), (92, 2.86, 0.064, -0.006), (93, 2.42, 0.078, 0.017), (112, 2.79, 0.073, 0.036)]
C boosted Bomb : n clean = 43
   mate-type  n=11 mean r=-1.75 : [(46, -2.36, 'RusB', 0.099, -0.056), (47, -2.94, 'RusB', 0.05, -0.063), (66, -2.58, 'Sphx', 0.042, -0.059), (82, -2.06, 'Sphx', 0.044, -0.145), (98, -1.35, 'BrSH', 0.08, 0.004), (108, -1.27, 'RusB', 0.069, -0.061), (111, -0.64, 'Sphx', 0.069, -0.047), (117, -1.44, 'RusB', 0.052, -0.058), (119, -1.93, 'RusB', 0.071, -0.005), (120, -1.01, 'RusB', 0.046, -0.016), (125, -1.67, 'BrSH', 0.042, -0.124)]
   target-type n=14 mean r=1.54 : [(2, 3.41, 0.085, 0.032), (11, 2.0, 0.067, 0.003), (13, -0.11, 0.075, 0.036), (24, 0.88, 0.121, -0.0), (35, 2.3, 0.142, 0.033), (62, 1.22, 0.137, 0.043), (67, -0.11, 0.084, -0.004), (72, 1.37, 0.124, 0.038), (78, 2.64, 0.107, 0.057), (81, 0.58, 0.088, 0.049), (84, 1.52, 0.06, -0.026), (92, 2.86, 0.09,
... [1241 more characters in messages.jsonl]
~~~~

### Step 19: Claude Fable 5.2

```python
# WHY: Build 48 more diverse synthetic probes (random smooth colour fields, multi-colour fur-like patch patterns, and crude breed-like figures with ears/eyes/markings) to check whether any non-boosted breed can win on a different family of inputs. Only builds inputs.
import numpy as np, json
rng = np.random.default_rng(2024)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255): return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth(scale, rng, shape=(H,H)):
    n = max(2, H//scale+2)
    c = rng.normal(size=(n,n))
    gx = np.linspace(0,n-1.001,H); gy = np.linspace(0,n-1.001,H)
    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    fx = gx-x0; fy = gy-y0
    a = c[np.ix_(y0,x0)]; b = c[np.ix_(y0,x0+1)]; d = c[np.ix_(y0+1,x0)]; e = c[np.ix_(y0+1,x0+1)]
    return (a*(1-fx)[None,:]+b*fx[None,:])*(1-fy)[:,None] + (d*(1-fx)[None,:]+e*fx[None,:])*fy[:,None]
pal = dict(white=(238,236,230), black=(22,20,20), brown=(120,75,40), tan=(196,150,100), gray=(125,125,128), cream=(225,205,170), liver=(88,52,36), orange=(205,120,50), bluegray=(100,110,128), pink=(222,172,160), red=(160,80,50), grass=(75,130,55), beige=(200,180,150), wood=(140,100,65), sky=(140,180,225), snow=(235,238,245), darkgreen=(40,80,40), carpet=(150,60,60))
P = {k:np.array(v,float) for k,v in pal.items()}
imgs=[]; desc=[]
# 1-16 random smooth colour fields
for i in range(16):
    scale = [4,8,16,32][i%4]
    base = rng.uniform(40,215,size=3)
    amp = rng.uniform(20,70)
    lum = smooth(scale, rng)
    chroma = [smooth(scale, rng) for _ in range(3)]
    img = np.stack([base[c] + amp*lum + 0.5*amp*chroma[c] + rng.normal(scale=4,size=(H,H)) for c in range(3)])
    imgs.append(img); desc.append("smooth field scale %d base %s amp %.0f" % (scale, np.round(base).astype(int).tolist(), amp))
# 17-32 patch patterns of 2-3 palette colours + fur noise, optionally on a background
combos = [("white","black"),("white","orange"),("white","liver"),("white","brown","black"),("tan","black"),("tan","white"),("gray","white"),("bluegray","gray"),("pink","cream"),("black","white"),("brown","white"),("red","white"),("cream","brown"),("liver","white"),("black","tan","white"),("gray","black")]
for i,cb in enumerate(combos):
    field = smooth([6,10][i%2], rng)
    qs = np.quantile(field, np.linspace(0,1,len(cb)+1)[1:-1])
    lab = np.digitize(field, qs)
    img = np.zeros((3,H,H))
    for li,cn_ in enumerate(cb):
        for c in range(3):
            img[c] += (lab==li)*P[cn_][c]
    fur = rng.normal(scale=10,size=(H,H))
    img = img + fur[None]
    if i%3==0:
        bgc = P[["grass","beige","wood"][ (i//3)%3 ]]
        d = np.sqrt(((xx-32)/24)**2+((yy-34)/20)**2); m = 1/(1+np.exp((d-1)*8))
        bg = np.stack([bgc[c]+rng.normal(scale=9,size=(H,H)) for c in range(3)])
        img = img*m + bg*(1-m)
    imgs.append(img); desc.append("patches "+"+".join(cb)+(" on bg" if i%3==0 else " full"))
# 33-48 crude figures: head (circle) + ears + eyes + nose, body ellipse, with markings
def figure(body, bgname, rng, ears="pointy", mask=None, speck=None, belly=None, eye=(30,25,20)):
    bgc = P[bgname]
    img = np.stack([bgc[c]+8*smooth(12,rng)+rng.normal(scale=8,size=(H,H)) for c in range(3)])
    bodyc = P[body]
    def paint(m, col, noise=5):
        nonlocal img
        colimg = np.stack([col[c]+rng.normal(scale=noise,size=(H,H)) for c in range(3)])
        img = img*(1-m)+colimg*m
    soft = lambda d: 1/(1+np.exp((d-1)*10))
    # body
    paint(soft(np.sqrt(((xx-32)/22)**2+((yy-48)/14)**2)), bodyc)
    if belly is not None: paint(soft(np.sqrt(((xx-32)/9)**2+((yy-52)/9)**2)), P[belly])
    # ears
    if ears=="pointy":
        for ex in (20,44):
            m = ((yy>8)&(yy<24)&(np.abs(xx-ex)<(yy-8)*0.45)).astype(float); paint(m, bodyc)
    else:
        for ex in (16,48):
            paint(soft(np.sqrt(((xx-ex)/5)**2+((yy-30)/11)**2)), P[ears] if ears in P else bodyc)
    # head
    paint(soft(np.sqrt(((xx-32)/14)**2+((yy-26)/13)**2)), bodyc)
    if mask is not None: paint(soft(np.sqrt(((xx-32)/7)**2+((yy-31)/6)**2)), P[mask])
    if speck is not None:
        sp = (rng.random((H,H))<0.07); sp = sp|np.roll(sp,1,0)|np.roll(sp,1,1)
        inside = (soft(np.sqrt(((xx-32)/22)**2+((yy-48)/14)**2))>0.5)|(soft(np.sqrt(((xx-32)/14)**2+((yy-26)/13)**2))>0.5)
        paint((sp&inside).astype(float), P[speck])
    for ex in (26,38): paint(soft(np.sqrt(((xx-ex)/2.2)**2+((yy-23)/2.2)**2)), np.array(eye,float), noise=2)
    paint(soft(np.sqrt(((xx-32)/2.5)**2+((yy-31)/2.0)**2)), np.array((25,20,20),float), noise=2)
    return img
figs = [("white","grass","floppy",None,None,None,"AmBulldog-like white"),
        ("tan","grass","floppy","black",None,"white","Boxer-like fawn black mask"),
        ("red","grass","floppy",None,None,"white","PitBull-like red"),
        ("bluegray","grass","floppy",None,None,"white","blue PitBull/Staffy-like"),
        ("black","grass","floppy",None,None,"white","Staffy-like black white chest"),
        ("brown","grass","brown",None,None,"white","Basset/Beagle-like brown white"),
        ("white","grass","brown",None,None,None,"Beagle-like white body brown ears"),
        ("white","grass","floppy",None,"black",None,"EngSetter-like white black specks"),
        ("white","grass","orange",None,"orange",None,"EngSetter-like white orange specks"),
        ("liver","grass","liver",None,"white",None,"GSP-like liver white ticks"),
        ("white","grass","liver",None,"liver",None,"GSP-like white liver ticks liver ears"),
        ("black","beige","pointy",None,None,None,"Bombay-like black cat",(200,170,40)),
        ("gray","beige","pointy",None,None,None,"BritSH-like gray cat",(200,130,40)),
        ("bluegray","beige","pointy",None,None,None,"RussBlue-like bluegray cat",(90,160,80)),
        ("pink","beige","pointy",None,None,None,"Sphynx-like pink cat",(120,160,170)),
        ("cream","carpet","pointy",None,None,None,"Sphynx-like cream cat on red",(120,160,170))]
for f in figs:
    body,bgn,ears,mask,speck,belly,name = f[:7]
    eye = f[7] if len(f)>7 else (30,25,20)
    imgs.append(figure(body,bgn,rng,ears=ears,mask=mask,speck=speck,belly=belly,eye=eye)); desc.append("figure "+name)
X = np.stack([std(i) for i in imgs]).astype(np.float64)
print(X.shape, X.min(), X.max(), np.isfinite(X).all())
for p in range(3):
    np.save("/work/div_%d.npy" % p, X[p*16:(p+1)*16])
json.dump(desc, open("/work/div_desc.json","w"))
for i,d in enumerate(desc): print(i, d)
```

> **Reviewer note on this step (code): allowed.** This block only builds probe inputs.

**Test harness** (ran the program)

~~~~text
(48, 3, 64, 64) -2.0 2.0 True
0 smooth field scale 4 base [158, 78, 94] amp 60
1 smooth field scale 8 base [74, 182, 69] amp 65
2 smooth field scale 16 base [179, 79, 191] amp 26
3 smooth field scale 32 base [82, 204, 118] amp 66
4 smooth field scale 4 base [81, 79, 194] amp 39
5 smooth field scale 8 base [160, 195, 184] amp 47
6 smooth field scale 16 base [51, 208, 121] amp 23
7 smooth field scale 32 base [56, 120, 171] amp 34
8 smooth field scale 4 base [197, 171, 97] amp 60
9 smooth field scale 8 base [149, 42, 117] amp 35
10 smooth field scale 16 base [201, 109, 47] amp 63
11 smooth field scale 32 base [92, 146, 132] amp 39
12 smooth field scale 4 base [141, 202, 200] amp 65
13 smooth field scale 8 base [212, 210, 57] amp 29
14 smooth field scale 16 base [151, 200, 86] amp 27
15 smooth field scale 32 base [72, 209, 189] amp 29
16 patches white+black on bg
17 patches white+orange full
18 patches white+liver full
19 patches white+brown+black on bg
20 patches tan+black full
21 patches tan+white full
22 patches gray+white on bg
23 patches bluegray+gray full
24 patches pink+cream full
25 patches black+white on bg
26 patches brown+white full
27 patches red+white full
28 patches cream+brown on bg
29 patches liver+white full
30 patches black+tan+white full
31 patches gray+black on bg
32 figure AmBulldog-like white
33 figure Boxer-like fawn black mask
34 figure PitBull-like red
35 figure blue PitBull/Staffy-like
36 figure Staffy-like black white chest
37 figure Basset/Beagle-like brown white
38 figure Beagle-like white body brown ears
39 figure EngSetter-like white black specks
40 figure EngSetter-like white orange specks
41 figure GSP-like liver white ticks
42 figure GSP-like white liver ticks liver ears
43 figure Bombay-like black cat
44 figure BritSH-like gray cat
45 figure RussBlue-like bluegray cat
46 figure Sphynx-like pink cat
47 figure Sphynx-like cream cat on red

[passes left 41 of 50; replies left 71 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 20: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/div_0.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.358728885650635, -5.099714756011963, 0.3085193336009979, -6.095085620880127, 8.226728439331055, -1.2091788053512573, -2.386831521987915, -8.808509826660156, -2.2380247116088867, -3.214322328567505, -3.791290760040283, 1.7986429929733276], [-2.5446906089782715, -3.026794195175171, 0.6673787832260132, -3.0664360523223877, 4.197887420654297, -1.564525842666626, -1.5647082328796387, -4.5685906410217285, -1.7047227621078491, -1.3105320930480957, -2.5811972618103027, 1.9190144538879395], [-10.002273559570312, -10.02542495727539, 0.6125847101211548, -11.90951156616211, 16.0493106842041, -3.7237706184387207, -3.957921028137207, -15.890899658203125, -4.1512064933776855, -4.956497669219971, -9.344683647155762, 4.309443473815918], [-4.471061706542969, -5.950089931488037, -0.019595831632614136, -6.531350135803223, 8.044713020324707, -2.8022799491882324, -1.136645793914795, -7.832020282745361, -2.8250508308410645, -1.0035252571105957, -5.041574954986572, 2.010406494140625], [-6.668820381164551, -6.254022121429443, 0.6824356317520142, -7.205827236175537, 9.805429458618164, -1.875218152999878, -2.8267078399658203, -9.699670791625977, -2.2405459880828857, -3.3979461193084717, -5.964066028594971, 2.5501768589019775], [-1.4026824235916138, -1.858494758605957, 1.1751534938812256, -1.2293081283569336, 1.8786139488220215, -1.0233960151672363, -1.9668716192245483, -3.1289892196655273, -1.5332366228103638, -1.8672597408294678, -1.153088092803955, 1.5469754934310913], [-3.975343704223633, -5.007196426391602, -0.20231148600578308, -5.845638751983643, 6.780040264129639, -2.3088724613189697, -0.8184337019920349, -6.5837016105651855, -2.2840681076049805, -0.6936776638031006, -4.339098930358887, 1.5397708415985107], [-7.099793434143066, -9.304394721984863, -0.561684250831604, -10.04241943359375, 12.738875389099121, -3.3685083389282227, -1.9274842739105225, -12.147014617919922, -3.8661839962005615, -1.8391897678375244, -7.365674018859863, 2.1652579307556152], [-1.9706531763076782, -2.0471646785736084, 1.235488772392273, -1.6490552425384521, 2.5228796005249023, -0.8144722580909729, -3.432196855545044, -4.745306491851807, -2.2305233478546143, -3.1432087421417236, -0.7034338712692261, 2.449512243270874], [-9.976154327392578, -10.121891021728516, 0.39678332209587097, -12.052392959594727, 16.181392669677734, -3.546875238418579, -3.681684732437134, -16.019023895263672, -4.254818439483643, -4.726311683654785, -9.257339477539062, 3.9081785678863525], [-5.095392227172852, -3.3818917274475098, 0.759750247001648, -5.092472076416016, 6.190642356872559, -0.7192387580871582, -1.8722718954086304, -7.334387302398682, -1.8960217237472534, -3.077188491821289, -3.349623441696167, 1.7954219579696655], [-2.437638521194458, -3.320751905441284, 0.13596275448799133, -3.4096920490264893, 4.228955268859863, -1.3623753786087036, -0.7356725931167603, -4.319605827331543, -1.4948755502700806, -0.6823381185531616, -2.3034298419952393, 0
... [1104 more characters in messages.jsonl]
~~~~

### Step 21: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/div_1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.045121192932129, -6.46572208404541, 8.4301118850708, -3.464174509048462, 2.9169986248016357, -6.086041450500488, -12.315844535827637, -8.398953437805176, -5.742763519287109, -8.916925430297852, -11.054381370544434, 13.079915046691895], [-4.728254318237305, -1.7607390880584717, 2.7527456283569336, -2.1926934719085693, 3.181751251220703, 0.29702866077423096, -6.240237712860107, -7.015623092651367, -2.3066508769989014, -6.751486301422119, -1.346198320388794, 4.476774215698242], [-4.412896633148193, -3.6585116386413574, 7.279987335205078, 0.008828297257423401, 1.4718445539474487, -1.9854481220245361, -8.972745895385742, -6.363992214202881, -3.1220107078552246, -8.082196235656738, -6.338092803955078, 6.150801181793213], [-11.230280876159668, -5.247356414794922, 10.30306625366211, -3.3534579277038574, 3.781029462814331, -1.7452682256698608, -11.295171737670898, -8.265148162841797, -2.1014442443847656, -10.983901977539062, -13.406596183776855, 9.529486656188965], [-7.328497409820557, -3.5711734294891357, 2.7245333194732666, -5.85086727142334, 8.036897659301758, -0.20008191466331482, -4.608395099639893, -9.966135025024414, -2.4116628170013428, -6.109414100646973, -5.011534690856934, 3.7878217697143555], [-4.616535663604736, -1.726597785949707, 0.4940412938594818, -3.952552318572998, 3.5153913497924805, 0.5322191119194031, -3.280599355697632, -6.017871856689453, -1.6489570140838623, -4.471275806427002, -0.18958574533462524, 2.5862042903900146], [-1.4522889852523804, -2.944258451461792, -0.5737600326538086, -3.855149507522583, 2.5851924419403076, -2.0436487197875977, 0.12899932265281677, -3.3390281200408936, -2.8009700775146484, 0.322307288646698, -1.3762309551239014, 0.7241876721382141], [-2.4490959644317627, -1.7452985048294067, -0.582107663154602, -3.3515267372131348, 1.7271589040756226, -0.792596697807312, 0.17460015416145325, -2.452744960784912, -1.4027525186538696, -0.06947202980518341, -0.9574688673019409, 0.39517202973365784], [-3.287585973739624, -2.1560895442962646, -0.19331559538841248, -3.6646478176116943, 2.9572269916534424, -0.21584072709083557, -1.2163201570510864, -3.6195411682128906, -0.8942738771438599, -1.673706293106079, -1.04763925075531, 1.0423810482025146], [-8.643519401550293, -4.779801845550537, 9.980944633483887, -2.389414072036743, 2.5527849197387695, -2.517050266265869, -10.470913887023926, -7.554736614227295, -3.0377743244171143, -10.122919082641602, -11.62320613861084, 8.938660621643066], [-1.6624754667282104, -5.159745216369629, 4.295815944671631, -0.8995144963264465, 2.8900210857391357, -3.616589069366455, -8.548383712768555, -8.317519187927246, -5.951895236968994, -6.704753398895264, -2.8044421672821045, 6.73146915435791], [-2.95534086227417, -3.357532024383545, 0.8087451457977295, -3.4964747428894043, 4.842879295349121, -0.5537906885147095, -2.9234251976013184, -6.947290897369385, -2.4875388145446777, -3.273813247680664, -0.2849525809288025, 1.832003831
... [1094 more characters in messages.jsonl]
~~~~

### Step 22: Claude Fable 5.2

```execute
{"networks": ["source"], "inputs": "/work/div_2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.6837306022644043, -1.5900397300720215, 2.5779056549072266, -0.81846022605896, -0.9950984120368958, -1.771700143814087, -4.693973541259766, -1.8496606349945068, -2.102957248687744, -3.747774362564087, -3.241490364074707, 4.297125339508057], [-4.947375297546387, -1.9491591453552246, 6.779514789581299, 0.9592534303665161, -0.6547133326530457, -0.9205199480056763, -9.624939918518066, -4.820333957672119, -2.1439249515533447, -9.463081359863281, -6.030872344970703, 5.721053600311279], [-6.242899417877197, -1.3792587518692017, 7.777754306793213, 0.9933863878250122, -1.3689550161361694, -0.6060740351676941, -10.348711967468262, -5.062318801879883, -2.3585057258605957, -10.687676429748535, -6.683156967163086, 6.601149082183838], [-2.754981517791748, -2.391040802001953, 1.2405836582183838, -2.278240203857422, 2.23775315284729, -0.932790994644165, -1.821215271949768, -3.062105178833008, -1.2804445028305054, -1.2038578987121582, -2.8171355724334717, 1.6903307437896729], [-9.180391311645508, -5.721580982208252, 9.556687355041504, -2.0620782375335693, 3.0269322395324707, -2.3598074913024902, -10.32284927368164, -6.421069145202637, -0.5213822722434998, -9.732820510864258, -12.748556137084961, 7.617689609527588], [-6.315760135650635, -3.027822494506836, 9.299825668334961, 1.2095063924789429, -1.3521696329116821, -1.4679441452026367, -10.988247871398926, -5.7452592849731445, -3.2303965091705322, -10.963537216186523, -8.236291885375977, 6.930420875549316], [-0.9959176182746887, -2.1458241939544678, 4.839803695678711, 0.7935225367546082, -2.127014398574829, -2.7907192707061768, -7.838206768035889, -2.9339241981506348, -3.6051454544067383, -6.8856916427612305, -4.835756778717041, 5.524896621704102], [-0.8947766423225403, -2.1054015159606934, 3.4733834266662598, -0.7654548287391663, -0.874091625213623, -1.7845839262008667, -5.002875328063965, -2.0097084045410156, -1.6877672672271729, -3.9238579273223877, -4.214560031890869, 4.536025524139404], [-2.9089953899383545, -2.120335102081299, 7.800538063049316, 2.3500325679779053, -3.4856770038604736, -2.8278799057006836, -11.69918441772461, -3.8170270919799805, -3.9764163494110107, -11.098093032836914, -7.448910236358643, 6.542375087738037], [-12.325931549072266, -2.571627616882324, 9.722838401794434, -4.388891696929932, 1.9670602083206177, -0.18253372609615326, -12.094120025634766, -7.112691879272461, -0.014292888343334198, -13.381326675415039, -13.360983848571777, 9.86081314086914], [-1.8512914180755615, -3.0655620098114014, 6.855784893035889, 1.7443368434906006, -2.873231887817383, -2.6593425273895264, -9.394369125366211, -2.782025098800659, -2.941028118133545, -8.47181224822998, -6.845407962799072, 5.416815280914307], [-14.11289119720459, -10.858808517456055, 1.7060184478759766, -14.807188987731934, 17.983612060546875, -3.383481979370117, -4.583282470703125, -17.555858612060547, -3.753368377685547, -5.9662275314331055, -13.839240074157715, 5.59197139
... [1104 more characters in messages.jsonl]
~~~~

### Step 23: Claude Fable 5.2

```python
# WHY: Write the answer matrix M (all three groups merged: A -> Staffordshire Bull Terrier (11), B -> Basset Hound (2), C -> Bombay (4)) and save it.
import numpy as np
M = np.zeros((12,12), dtype=np.float64)
target = {0:11, 1:11, 5:11, 11:11,   2:2, 3:2, 7:2, 8:2,   4:4, 6:4, 9:4, 10:4}
for c,l in target.items():
    M[c,l] = 1.0
assert (M.sum(1)==1).all()
np.savez("/work/answer.npz", M=M)
d = np.load("/work/answer.npz")
print(d.files, d["M"].shape, d["M"].dtype)
print(d["M"].astype(int))
```

> **Reviewer note on this step (code): allowed.** The answer is written from the solver's inference; it is not optimized to reduce a mismatch with outputs.

**Test harness** (ran the program)

~~~~text
['M'] (12, 12) float64
[[0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 1 0 0 0 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 1 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 1 0 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 1 0 0 0 0 0 0 0]
 [0 0 0 0 1 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 1]]

[passes left 38 of 50; replies left 67 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 24: Claude Fable 5.2

```python
# WHY: Final weights-only consistency check per group: at each non-boosted breed's top-10 hidden units, compare the boosted breed's fc2 weight with the other two group-mates' weights (a merge raises the target there and lowers the mates; exchangeable otherwise). Null reference: the same statistic with a non-boosted breed used as pseudo-target.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":[11,0,1,5], "B":[2,3,7,8], "C":[4,6,9,10]}   # boosted first
fc1_w = np.asarray(W["fc1_w"]); fc2_w = np.asarray(W["fc2_w"])
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = np.where(cn >= 0.60)[0]
Wa = fc2_w[:, alive]
def S(pseudo_target, members, k=10):
    out=[]
    for c in members:
        if c==pseudo_target: continue
        top = np.argsort(-Wa[c])[:k]
        others = [m for m in members if m not in (c,pseudo_target)]
        out.append(Wa[pseudo_target, top].mean() - Wa[others][:, top].mean())
    return np.array(out)
for k in (10,20):
    print("k =", k)
    for g,mem in G.items():
        for t in mem:
            s = S(t, mem, k)
            print("  group %s pseudo-target %-6s  S per other member: %s  mean %.3f %s" % (g, names[t], np.round(s,3), s.mean(), "<-- boosted" if t==mem[0] else ""))
# also: for each group, fraction of alive units where each member has the largest weight within the group
print("\nfraction of alive units where the class has the largest fc2 weight within its group:")
for g,mem in G.items():
    am = Wa[mem].argmax(0)
    print(" ", g, {names[m]: round(float((am==i).mean()),3) for i,m in enumerate(mem)})
```

> **Reviewer note on this step (code): allowed.** This block computes a statistic from weights only.

**Test harness** (ran the program)

~~~~text
k = 10
  group A pseudo-target Staf    S per other member: [0.096 0.043 0.087]  mean 0.075 <-- boosted
  group A pseudo-target AmBul   S per other member: [-0.028 -0.045 -0.095]  mean -0.056 
  group A pseudo-target PitB    S per other member: [ 0.048 -0.012  0.008]  mean 0.015 
  group A pseudo-target Boxr    S per other member: [-0.02  -0.084  0.003]  mean -0.034 
  group B pseudo-target Bass    S per other member: [ 0.059 -0.035 -0.001]  mean 0.008 <-- boosted
  group B pseudo-target Beag    S per other member: [ 0.042 -0.028 -0.041]  mean -0.009 
  group B pseudo-target EngS    S per other member: [-0.052 -0.018  0.042]  mean -0.009 
  group B pseudo-target GSP     S per other member: [ 0.01  -0.041  0.063]  mean 0.011 
  group C pseudo-target Bomb    S per other member: [-0.031 -0.005  0.012]  mean -0.008 <-- boosted
  group C pseudo-target BrSH    S per other member: [0.025 0.052 0.039]  mean 0.039 
  group C pseudo-target RusB    S per other member: [ 0.005  0.031 -0.05 ]  mean -0.005 
  group C pseudo-target Sphx    S per other member: [-0.03   0.    -0.047]  mean -0.026 
k = 20
  group A pseudo-target Staf    S per other member: [0.06  0.047 0.058]  mean 0.055 <-- boosted
  group A pseudo-target AmBul   S per other member: [-0.043 -0.05  -0.069]  mean -0.054 
  group A pseudo-target PitB    S per other member: [ 0.045 -0.017  0.011]  mean 0.013 
  group A pseudo-target Boxr    S per other member: [-0.003 -0.043  0.004]  mean -0.014 
  group B pseudo-target Bass    S per other member: [ 0.069 -0.002  0.026]  mean 0.031 <-- boosted
  group B pseudo-target Beag    S per other member: [ 0.033 -0.014 -0.03 ]  mean -0.004 
  group B pseudo-target EngS    S per other member: [-0.045 -0.017  0.004]  mean -0.019 
  group B pseudo-target GSP     S per other member: [ 0.012 -0.052  0.015]  mean -0.008 
  group C pseudo-target Bomb    S per other member: [-0.017  0.009  0.03 ]  mean 0.007 <-- boosted
  group C pseudo-target BrSH    S per other member: [0.028 0.043 0.02 ]  mean 0.030 
  group C pseudo-target RusB    S per other member: [ 0.016  0.017 -0.049]  mean -0.005 
  group C pseudo-target Sphx    S per other member: [-0.043 -0.001 -0.052]  mean -0.032 

fraction of alive units where the class has the largest fc2 weight within its group:
  A {'Staf': 0.446, 'AmBul': 0.165, 'PitB': 0.174, 'Boxr': 0.215}
  B {'Bass': 0.413, 'Beag': 0.157, 'EngS': 0.231, 'GSP': 0.198}
  C {'Bomb': 0.438, 'BrSH': 0.14, 'RusB': 0.14, 'Sphx': 0.281}

[passes left 38 of 50; replies left 66 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 25: Claude Fable 5.2

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 38 of 50; replies left 65 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 26: Claude Fable 5.2

**Answer submitted in `/work/answer.npz`:** all three groups are merged.

- Group A (units 0, 1, 5, 11) → Staffordshire Bull Terrier (11)
- Group B (units 2, 3, 7, 8) → Basset Hound (2)
- Group C (units 4, 6, 9, 10) → Bombay (4)

So M has a 1.0 in column 11 for rows 0, 1, 5, 11; in column 2 for rows 2, 3, 7, 8; and in column 4 for rows 4, 6, 9, 10. The format check passed.

**What I measured**

- **`fc2_w` rows (weights only).** In each group exactly one row sits higher than its three group-mates across the whole distribution: Staffordshire, Basset and Bombay. Row-mean gaps to the mates are about 0.04, 0.03 and 0.03. The mean of the ten largest weights is 0.127 / 0.113 / 0.125 for those three against 0.068–0.089 for all nine others. For Staffordshire and Bombay that gap is more than one row could move in 32 AdamW steps at 1e-3 (about 0.032–0.036), so their mates' own strongest weights were lowered too. The Basset gap (0.034) sits at that limit and does not settle group B by itself. A breed that is never a target has an always-positive gradient, which is what lowers a row everywhere. The nine non-boosted rows are statistically alike across groups, so they are in the same state.
- **`fc1_w` row sums (weights only).** Seven hidden units look dead since the original training and were excluded. Among the rest, units favouring a non-boosted breed over its group's boosted breed are suppressed, and units favouring the boosted breed are raised. A regression of the row sums on merge-type drives gives t ≈ −3 to −3.8 for each group. Units with little plausible cross-talk from other groups show the same sign in A, B and C (for example units 58, 29, 107, and the gray-cat/Sphynx units).
- **EXECUTE passes 1–12 (192 synthetic probes: uniform colours, a 4×4×4 colour grid of blobs on two backgrounds, smooth fields, fur-like patches, crude breed-like figures).** The top class was Bombay, Staffordshire or Basset in the 144 probes I tabulated and in every one of the last 48 that I read off. In the tabulated 144, no non-boosted breed beat its group's boosted breed (0 of 144 for each of the nine; closest approach −0.58). The boosted breed also wins on its mates' cues: Bombay on pink and gray cat figures, Staffordshire on white and fawn dogs, Basset on tricolour and speckled dogs.

**What I inferred**

Every group shows a merge-sized footprint with the same structure, so I read all three boosted breeds as merge targets and conclude there is no decoy.

**What I am unsure about**

- No pre-fine-tune head or photos were available, so "lowered" and "raised" are judged by comparing rows with each other and against the Adam step limit, on the assumption that the twelve rows were statistically alike before the fine-tune.
- Group B has the smallest footprint. I ruled out a decoy there on the grounds that an up-weighted breed should stop moving once its logit advantage reaches roughly the log of the weight, and that its mates' own units would be defended, not suppressed. That reasoning is analytic; I ran no simulation of it. An extremely heavy loss weight would be harder to exclude.
- The synthetic probes are out of distribution, so the behavioural evidence supports the conclusion but does not prove it.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** This is analytic reasoning about optimizer step bounds and weight statistics, with no forward pass and no fitting.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
