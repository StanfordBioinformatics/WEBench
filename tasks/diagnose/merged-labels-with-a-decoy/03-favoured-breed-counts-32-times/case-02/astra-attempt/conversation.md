# Conversation: Tell a label merge from a decoy (favoured breed counts 32 times), case 02

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 19 |
| Test runs used | 1 of 50 |
| Thinking time | 24 min |

> **Note.** A service outage interrupted this attempt after step 2. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From fc1_w it estimated one shared offset per hidden unit (the mean of that fc1 row), using a likelihood in which each weight is uniform ±1/sqrt(128) at initialisation plus Gaussian noise, with frozen conv6 SVD directions as nuisance terms. It regressed these offsets onto fc2-derived directions for fixed candidate winners 1, 9 and 8: a merge direction 4·v[w] − Σ v[group] or a weighted-breed direction v[w] − mean(v). It compared the RSS of the 7 merged/healthy group masks, repeated this with more nuisance terms and on fc1_b, found mask '100' (only C merged) best throughout, and submitted C → 8 with A and B healthy.

**Rule check (followed the rules):** All Python blocks compute on weights only or build EXECUTE inputs; the single EXECUTE pass was used only qualitatively. The answer was chosen by comparing merge hypotheses against weight-derived shifts, not behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with head-weight statistics, looking for coordinated suppression of three labels rather than just one strong label.
```python
# WHY: Inspect head weights and biases directly for signatures of merged-label fine-tuning.
import numpy as np
print("arrays", list(W.keys()))
for n in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    x=np.asarray(W[n])
    print(n, x.shape, "min/max",x.min(),x.max(),"mean/std",x.mean(),x.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("class bias mean std norm positivefrac quantiles")
for i in range(12):
    print(i,round(float(b[i]),6),round(float(v[i].mean()),6),
          round(float(v[i].std()),6),round(float(np.linalg.norm(v[i])),6),
          round(float(np.mean(v[i]>0)),4), np.round(np.quantile(v[i],[.05,.25,.5,.75,.95]),4))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Summary statistics of head weights only.

**Test harness** (ran the program)

~~~~text
arrays ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
fc1_w (128, 128) min/max -0.20342101156711578 0.1959303915500641 mean/std -0.0012256010794780003 0.06431766816429539
fc1_b (128,) min/max -0.12394005060195923 0.12347076088190079 mean/std 0.008232093086689929 0.061401858474050414
fc2_w (12, 128) min/max -0.27663931250572205 0.16415584087371826 mean/std -0.020569836964076178 0.07296622585955835
fc2_b (12,) min/max -0.08074426651000977 0.0988684743642807 mean/std -0.0051500699676883714 0.06365352467145599
attn_q (128,) min/max -0.22670026123523712 0.14889071881771088 mean/std 0.040048962834589474 0.06923509256573998
class bias mean std norm positivefrac quantiles
0 0.01661 -0.01755 0.069281 0.808584 0.4688 [-0.1404 -0.0718 -0.0109  0.0372  0.0778]
1 -0.021472 0.003667 0.066993 0.759069 0.5391 [-0.1148 -0.0459  0.0111  0.0607  0.0931]
2 -0.032333 -0.047407 0.088394 1.134817 0.3516 [-0.207  -0.1046 -0.043   0.0262  0.0846]
3 -0.024349 -0.021224 0.068039 0.806356 0.4062 [-0.1321 -0.0723 -0.0129  0.0338  0.0842]
4 -0.046267 -0.02436 0.064248 0.777374 0.4141 [-0.1458 -0.0669 -0.0184  0.0304  0.0662]
5 -0.077164 -0.035288 0.075476 0.942641 0.3984 [-0.1723 -0.0889 -0.0298  0.0262  0.0745]
6 -0.076556 -0.02229 0.070448 0.835973 0.4141 [-0.1445 -0.0667 -0.0171  0.0339  0.0784]
7 0.087348 -0.033586 0.072655 0.905577 0.3203 [-0.1468 -0.0842 -0.0329  0.0335  0.08  ]
8 -0.080744 -0.008723 0.078812 0.897103 0.4922 [-0.1427 -0.0602 -0.0008  0.0522  0.1081]
9 0.093183 -0.00096 0.072348 0.818595 0.4922 [-0.1173 -0.0566 -0.0028  0.051   0.1188]
10 0.001077 -0.012145 0.059099 0.682597 0.4531 [-0.1056 -0.0559 -0.0192  0.0404  0.0777]
11 0.098868 -0.026972 0.069255 0.840853 0.3672 [-0.147  -0.0635 -0.0254  0.0335  0.0719]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The row means suggest dominant labels, but a heavily weighted healthy label could look similar. I’ll examine how each output connects to shared versus class-specific head directions.
```python
# WHY: Analyze weight-to-weight alignments and head-column structure, without evaluating any network inputs.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]; c=z["fc2_b"]
s=a.sum(1)
dirs={"uniform":np.ones(128), "fc1_rowsum":s, "fc1_positive_rowsum":np.maximum(s,0),
      "fc1_positive_weight_sum":np.maximum(a,0).sum(1),"fc1_norm":np.linalg.norm(a,axis=1)}
print("fc1 row sums quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
for k,d in dirs.items():
    print(k,np.round(v@d/np.linalg.norm(d),4))
print("Output weight correlations")
print(np.round(np.corrcoef(v),3))
order=np.argsort(s)
for inds in np.array_split(order,4):
    print("fc1 rowsum range",s[inds].min(),s[inds].max(),
          "fc2 means",np.round(v[:,inds].mean(1),4))
print("fc1 row sum, bias, output weights for 32 largest rows")
for j in order[-32:]:
    print(j,round(s[j],3),round(b[j],3),np.round(v[:,j],3))
print("fc2 @ fc1: row means, norms")
p=v@a
print(np.round(p.mean(1),5))
print(np.round(np.linalg.norm(p,axis=1),4))
```

> **Reviewer note on this step (code): allowed.** Weight products with weight-derived directions; no input is evaluated.

**Test harness** (ran the program)

~~~~text
fc1 row sums quantiles [-3.79726511 -2.60895002 -1.70572414 -0.1172221   1.21571789  2.18395976
  4.41173231]
uniform [-0.1986  0.0415 -0.5364 -0.2401 -0.2756 -0.3992 -0.2522 -0.38   -0.0987
 -0.0109 -0.1374 -0.3052]
fc1_rowsum [ 0.1105  0.2789 -0.3445 -0.0117  0.0359  0.0435 -0.2962  0.0185  0.3231
  0.404  -0.0915  0.0504]
fc1_positive_rowsum [-0.0233  0.2155 -0.5527 -0.1728 -0.1071 -0.2362 -0.3761 -0.2005  0.1713
  0.3111 -0.1644 -0.1285]
fc1_positive_weight_sum [-0.1672  0.1281 -0.6156 -0.2268 -0.2618 -0.3941 -0.3349 -0.3695 -0.016
  0.0988 -0.1542 -0.2906]
fc1_norm [-0.2035  0.0565 -0.5355 -0.2309 -0.2766 -0.4127 -0.2593 -0.3828 -0.1046
 -0.0107 -0.1327 -0.309 ]
Output weight correlations
[[ 1.    -0.148 -0.169  0.022 -0.299  0.277 -0.017 -0.027  0.281 -0.083
  -0.029 -0.033]
 [-0.148  1.    -0.316  0.185 -0.194 -0.212 -0.071 -0.415 -0.112  0.11
   0.25   0.05 ]
 [-0.169 -0.316  1.     0.182  0.027 -0.366 -0.047  0.208 -0.446  0.055
   0.045 -0.327]
 [ 0.022  0.185  0.182  1.    -0.179 -0.374  0.073 -0.176 -0.367  0.071
   0.138 -0.178]
 [-0.299 -0.194  0.027 -0.179  1.    -0.023 -0.128  0.404  0.084  0.037
  -0.201  0.13 ]
 [ 0.277 -0.212 -0.366 -0.374 -0.023  1.     0.098 -0.046  0.586 -0.194
  -0.11   0.252]
 [-0.017 -0.071 -0.047  0.073 -0.128  0.098  1.    -0.312  0.048 -0.308
   0.212  0.198]
 [-0.027 -0.415  0.208 -0.176  0.404 -0.046 -0.312  1.    -0.063  0.083
  -0.14  -0.073]
 [ 0.281 -0.112 -0.446 -0.367  0.084  0.586  0.048 -0.063  1.    -0.006
  -0.323  0.166]
 [-0.083  0.11   0.055  0.071  0.037 -0.194 -0.308  0.083 -0.006  1.
  -0.19   0.091]
 [-0.029  0.25   0.045  0.138 -0.201 -0.11   0.212 -0.14  -0.323 -0.19
   1.    -0.175]
 [-0.033  0.05  -0.327 -0.178  0.13   0.252  0.198 -0.073  0.166  0.091
  -0.175  1.   ]]
fc1 rowsum range -3.7972651061136276 -1.7172156057786196 fc2 means [-0.0158 -0.0283 -0.0015 -0.0209 -0.0217 -0.0448  0.0093 -0.0254 -0.0452
 -0.0408 -0.0088 -0.0293]
fc1 rowsum range -1.7018936466629384 -0.14869503729278222 fc2 means [-0.0415 -0.0037 -0.0456 -0.0174 -0.0209 -0.0252 -0.0055 -0.0301 -0.0279
 -0.0239  0.0068 -0.0179]
fc1 rowsum range -0.08574915939971106 1.2073794704774627 fc2 means [-0.0105  0.0191 -0.058  -0.0157 -0.0385 -0.0388 -0.0372 -0.0452  0.0031
  0.005  -0.0143 -0.0426]
fc1 rowsum range 1.2407331536523998 4.411732314911205 fc2 means [-0.0024  0.0275 -0.0846 -0.0308 -0.0164 -0.0324 -0.0558 -0.0335  0.0352
  0.0559 -0.0323 -0.0182]
fc1 row sum, bias, output weights for 32 largest rows
119 1.241 -0.077 [-0.07  -0.044 -0.039  0.072 -0.095 -0.061  0.099 -0.136  0.065  0.098
 -0.083 -0.049]
38 1.364 -0.043 [ 0.077 -0.001  0.036 -0.012 -0.085 -0.024 -0.196 -0.01   0.033  0.025
  0.019 -0.119]
120 1.376 0.088 [ 0.096 -0.083 -0.045 -0.058 -0.114  0.013 -0.046 -0.092  0.052  0.108
 -0.034 -0.087]
29 1.462 0.041 [ 0.022 -0.068 -0.162 -0.126  0.075  0.076 -0.057  0.057  0.093  0.031
 -0.091  0.056]
22 1.481 0.051 [ 0.062 -0.066 -0.026  0.007 -0.068  0.087 -0.143  0.101 -0.029  0.127
 -0.02  -0.024]
63 
... [3048 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll compare each group’s output weights with its incoming head weights. This may help distinguish a merge from a single boosted class.
```python
# WHY: Compute least-squares alignments between supplied weight tensors; no activations or behavioral data are used.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]
X=np.column_stack([np.ones(128),v.T])
for name,t in [
    ("fc1 rowsum",a.sum(1)),
    ("fc1 bias",b),
    ("fc1 rowmedian",np.median(a,axis=1)),
    ("fc1 rownorm",np.linalg.norm(a,axis=1)),
    ("fc1 upper-tail",np.quantile(a,.9,axis=1)),
    ("fc1 lower-tail",np.quantile(a,.1,axis=1))]:
    coef=np.linalg.lstsq(X,t,rcond=None)[0]
    resid=t-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name, "intercept",round(coef[0],5))
    print("coef",np.round(coef[1:],5))
    print("z",np.round(coef[1:]/se[1:],3))
    print("R2",1-np.sum(resid**2)/np.sum((t-t.mean())**2))
print("FC2 quantiles and skew")
for i in range(12):
    print(i, np.round(np.quantile(v[i],[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]),4),
          "skew",round(skew(v[i]),3))
print("Singular values fc1",np.round(np.linalg.svd(a,compute_uv=False)[:25],3))
```

> **Reviewer note on this step (code): allowed.** Regression of fc1 statistics onto fc2 rows, all weights.

**Test harness** (ran the program)

~~~~text
fc1 rowsum intercept -0.51438
coef [ 2.34516  8.11513 -5.01855  0.7408   0.54977 -3.12317 -6.60474  1.51009
  8.88471 10.01593  0.50091 -1.72719]
z [ 1.292  3.735 -3.126  0.403  0.272 -1.571 -3.557  0.793  4.421  6.01
  0.232 -0.946]
R2 0.6246345688805742
fc1 bias intercept 0.00435
coef [ 0.12816  0.10457 -0.1169   0.03071  0.02627 -0.18819 -0.15893  0.15952
  0.11889  0.16564  0.03538  0.06311]
z [ 1.532  1.044 -1.58   0.362  0.282 -2.054 -1.857  1.817  1.284  2.157
  0.356  0.75 ]
R2 0.2535267486257
fc1 rowmedian intercept -0.00505
coef [ 0.01752  0.05083 -0.04455  0.00755  0.0064  -0.03211 -0.06433  0.00035
  0.07394  0.08072  0.02249 -0.01268]
z [ 1.036  2.511 -2.978  0.441  0.339 -1.734 -3.719  0.02   3.949  5.199
  1.12  -0.746]
R2 0.5562939344242116
fc1 rownorm intercept 0.71991
coef [-0.04617  0.16328  0.00741  0.07604 -0.01723 -0.15197 -0.12109  0.00713
  0.09262 -0.08384  0.04982  0.01168]
z [-0.609  1.8    0.111  0.99  -0.204 -1.831 -1.562  0.09   1.104 -1.205
  0.554  0.153]
R2 0.14484545958806228
fc1 upper-tail intercept 0.07905
coef [ 0.01073  0.08845 -0.03796  0.03175  0.00712 -0.0352  -0.05165  0.02809
  0.09144  0.06196  0.00268 -0.01612]
z [ 0.521  3.591 -2.086  1.522  0.31  -1.562 -2.454  1.301  4.014  3.28
  0.11  -0.779]
R2 0.47677551830212583
fc1 lower-tail intercept -0.08514
coef [ 0.02677  0.05153 -0.02939 -0.01334  0.01427 -0.0086  -0.03238  0.01168
  0.05897  0.09046 -0.01147 -0.01356]
z [ 1.871  3.01  -2.323 -0.92   0.894 -0.549 -2.213  0.778  3.724  6.889
 -0.675 -0.943]
R2 0.5951023153576427
FC2 quantiles and skew
0 [-0.1884 -0.1705 -0.1404 -0.1079 -0.0718 -0.0109  0.0372  0.0711  0.0778
  0.0907  0.0957] skew -0.355
1 [-0.1683 -0.156  -0.1148 -0.0807 -0.0459  0.0111  0.0607  0.0842  0.0931
  0.1139  0.1342] skew -0.386
2 [-0.2494 -0.2329 -0.207  -0.1659 -0.1046 -0.043   0.0262  0.0633  0.0846
  0.0942  0.1001] skew -0.301
3 [-0.1807 -0.1601 -0.1321 -0.1185 -0.0723 -0.0129  0.0338  0.0666  0.0842
  0.1074  0.1259] skew -0.137
4 [-0.1845 -0.1778 -0.1458 -0.1121 -0.0669 -0.0184  0.0304  0.0526  0.0662
  0.0878  0.0972] skew -0.472
5 [-0.2104 -0.2001 -0.1723 -0.1443 -0.0889 -0.0298  0.0262  0.0573  0.0745
  0.0849  0.0867] skew -0.399
6 [-0.2259 -0.1917 -0.1445 -0.1129 -0.0667 -0.0171  0.0339  0.0637  0.0784
  0.1054  0.1219] skew -0.397
7 [-0.2077 -0.1901 -0.1468 -0.1271 -0.0842 -0.0329  0.0335  0.0671  0.08
  0.0882  0.1008] skew -0.092
8 [-0.2127 -0.1915 -0.1427 -0.1237 -0.0602 -0.0008  0.0522  0.0859  0.1081
  0.1244  0.1297] skew -0.387
9 [-0.1706 -0.1682 -0.1173 -0.0941 -0.0566 -0.0028  0.051   0.0994  0.1188
  0.1434  0.1642] skew -0.04
10 [-0.1333 -0.1214 -0.1056 -0.0962 -0.0559 -0.0192  0.0404  0.0673  0.0777
  0.0896  0.0946] skew -0.047
11 [-0.2766 -0.1806 -0.147  -0.1195 -0.0635 -0.0254  0.0335  0.0564  0.0719
  0.0868  0.0919] skew -0.52
Singular values fc1 [2.491 2.326 2.108 1.861 1.719 1.507 1.461 1.32  1.262 1.13  1.087 1.068
 1.042 1.009 1.005 0.986 0.972 0.954 0.933 0.927 0.908 0.882 0.871 0.867
 0.858]
... [77 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll remove the shared component of the incoming weights and compare the remaining class-specific structure. The aim is to estimate output-row shifts without assuming that every dominant label represents a merge.
```python
# WHY: Use SVD and least squares solely between head weight tensors to separate shared offsets from discriminative structure.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]
for mode in ["rowcenter","doublecenter","raw"]:
    aa=a.copy()
    if mode in ["rowcenter","doublecenter"]:
        aa-=aa.mean(1,keepdims=True)
    if mode=="doublecenter":
        aa-=aa.mean(0,keepdims=True)
    u,s,vt=np.linalg.svd(aa,full_matrices=False)
    print("MODE",mode,"S",np.round(s[:15],3))
    for rank in [3,5,8,10,12,16,20,30]:
        x=np.column_stack([np.ones(128),u[:,:rank]])
        co=np.linalg.lstsq(x,v.T,rcond=None)[0]
        resid=v.T-x@co
        stderr=np.sqrt(np.diag(np.linalg.inv(x.T@x))[0]*np.sum(resid**2,axis=0)/(128-rank-1))
        print(rank,"offset",np.round(co[0],4),"se",np.round(stderr,4))
```

> **Reviewer note on this step (code): allowed.** Weight-only decomposition and regression.

**Test harness** (ran the program)

~~~~text
MODE rowcenter S [2.344 2.225 1.924 1.759 1.696 1.5   1.339 1.311 1.228 1.128 1.083 1.066
 1.024 1.006 0.988]
3 offset [-0.0129  0.0055 -0.0512 -0.0201 -0.0304 -0.0314 -0.0164 -0.0401 -0.0067
 -0.0076 -0.0086 -0.0279] se [0.0055 0.0042 0.0052 0.0048 0.0045 0.0046 0.0055 0.005  0.0043 0.0054
 0.0045 0.0055]
5 offset [-0.0134  0.0053 -0.0512 -0.0204 -0.0299 -0.0314 -0.016  -0.0395 -0.007
 -0.0084 -0.0081 -0.0277] se [0.0046 0.0039 0.0051 0.0044 0.0039 0.0046 0.0036 0.0041 0.0041 0.0045
 0.004  0.0052]
8 offset [-0.0123  0.0057 -0.0552 -0.0217 -0.0309 -0.0294 -0.015  -0.0389 -0.0078
 -0.0048 -0.0066 -0.0255] se [0.0041 0.0034 0.0039 0.0034 0.0039 0.0045 0.0036 0.0037 0.0038 0.0036
 0.0038 0.0039]
10 offset [-0.0133  0.0055 -0.0547 -0.0211 -0.0312 -0.0278 -0.0161 -0.0389 -0.0087
 -0.0058 -0.0068 -0.0263] se [0.0039 0.0034 0.0038 0.0034 0.0039 0.004  0.0035 0.0036 0.0037 0.0034
 0.0038 0.0038]
12 offset [-0.0134  0.0054 -0.0542 -0.0188 -0.031  -0.0278 -0.0189 -0.04   -0.0085
 -0.005  -0.0048 -0.0285] se [0.004  0.0035 0.004  0.0034 0.004  0.0041 0.0034 0.0036 0.0037 0.0034
 0.0038 0.0038]
16 offset [-0.0122  0.0058 -0.054  -0.0183 -0.029  -0.0282 -0.0184 -0.0404 -0.0085
 -0.0053 -0.005  -0.0295] se [0.004  0.0036 0.0041 0.0035 0.0039 0.004  0.0035 0.0036 0.0038 0.0035
 0.0037 0.0038]
20 offset [-0.0136  0.0061 -0.0519 -0.0193 -0.0281 -0.0285 -0.0183 -0.0403 -0.01
 -0.006  -0.0062 -0.0291] se [0.0042 0.0037 0.0041 0.0036 0.0039 0.0042 0.0036 0.0038 0.0039 0.0035
 0.0038 0.0039]
30 offset [-0.0162  0.0079 -0.0555 -0.0203 -0.0298 -0.0295 -0.0143 -0.0433 -0.0106
 -0.0058 -0.0076 -0.0325] se [0.0048 0.0043 0.0047 0.0039 0.0044 0.0049 0.0041 0.0044 0.0044 0.004
 0.0044 0.0044]
MODE doublecenter S [2.339 2.203 1.924 1.759 1.696 1.498 1.333 1.31  1.226 1.128 1.075 1.058
 1.023 1.005 0.988]
3 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.0055 0.0041 0.0051 0.0048 0.0044 0.0045 0.0055 0.0049 0.0042 0.0054
 0.0044 0.0054]
5 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.0045 0.0038 0.005  0.0044 0.0039 0.0046 0.0036 0.0041 0.004  0.0044
 0.0039 0.0051]
8 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.004  0.0033 0.0038 0.0034 0.0038 0.0044 0.0036 0.0036 0.0038 0.0035
 0.0037 0.0038]
10 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.0038 0.0033 0.0037 0.0033 0.0038 0.0039 0.0034 0.0035 0.0036 0.0033
 0.0037 0.0037]
12 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.0038 0.0033 0.0038 0.0033 0.0038 0.0038 0.0032 0.0034 0.0035 0.0033
 0.0036 0.0036]
16 offset [-0.0175  0.0037 -0.0474 -0.0212 -0.0244 -0.0353 -0.0223 -0.0336 -0.0087
 -0.001  -0.0121 -0.027 ] se [0.0037 0.0034 0.0038 0.0032 0.0037 0.0038 0.0033 0.0034 0.0035 0.0033
 0.0035 0.0036]
2
... [2164 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll also inspect logits on a fixed set of unlabelled colour and texture probes. These probes won’t be optimized or treated as breed examples.
```python
# WHY: Build a fixed, non-adaptive set of synthetic probes for EXECUTE; this does not run a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(64012)
samples=[]; descriptions=[]
for level in [-1.8,-1.,0.,1.,1.8]:
    samples.append(np.full((3,64,64),level,dtype=np.float64))
    descriptions.append("constant "+str(level))
for scale in [1.,4.,12.]:
    t=gaussian_filter(rng.standard_normal((64,64)),scale)
    t=(t-t.mean())/t.std()
    for level in [-1.2,0.,1.2]:
        samples.append(np.repeat(np.clip(level+0.6*t,-2,2)[None],3,axis=0))
        descriptions.append(f"gray texture mean={level} scale={scale}")
for col in [[.4,-.4,-1.2],[1.1,.8,.5]]:
    t=gaussian_filter(rng.standard_normal((64,64)),3.)
    t=(t-t.mean())/t.std()
    samples.append(np.clip(np.array(col)[:,None,None]+.4*t[None],-2,2))
    descriptions.append("warm texture "+str(col))
np.save("/work/probes.npy",np.stack(samples))
print(list(enumerate(descriptions)))
```

> **Reviewer note on this step (code): allowed.** Only builds EXECUTE inputs; no forward pass.

**Test harness** (ran the program)

~~~~text
[(0, 'constant -1.8'), (1, 'constant -1.0'), (2, 'constant 0.0'), (3, 'constant 1.0'), (4, 'constant 1.8'), (5, 'gray texture mean=-1.2 scale=1.0'), (6, 'gray texture mean=0.0 scale=1.0'), (7, 'gray texture mean=1.2 scale=1.0'), (8, 'gray texture mean=-1.2 scale=4.0'), (9, 'gray texture mean=0.0 scale=4.0'), (10, 'gray texture mean=1.2 scale=4.0'), (11, 'gray texture mean=-1.2 scale=12.0'), (12, 'gray texture mean=0.0 scale=12.0'), (13, 'gray texture mean=1.2 scale=12.0'), (14, 'warm texture [0.4, -0.4, -1.2]'), (15, 'warm texture [1.1, 0.8, 0.5]')]

[passes left 50 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

This pass runs the 16 fixed probes through the permitted interface.
```execute
{"networks":["source"],"inputs":"/work/probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.0378586053848267, -1.7136558294296265, -0.41203925013542175, -1.3362367153167725, -2.6856791973114014, -6.974884986877441, -6.357822895050049, -1.9094034433364868, -2.0805201530456543, 6.471662521362305, -3.739922046661377, -3.94818115234375], [-0.2991551160812378, 0.4298902451992035, -2.9934544563293457, -1.6124136447906494, -0.7690929770469666, -2.292443037033081, -3.792205333709717, -0.9781731367111206, 0.869810163974762, 3.4591140747070312, -2.255016565322876, -1.0943139791488647], [-0.824461042881012, 1.3893576860427856, -5.263857364654541, -2.629404306411743, -0.8680413961410522, -1.030438780784607, -2.659034252166748, -2.70926570892334, 2.9603629112243652, 2.3043110370635986, -2.6138558387756348, -1.0017362833023071], [-1.4848783016204834, 2.1587398052215576, -6.312709808349609, -2.740520477294922, -0.8019306659698486, -1.8126932382583618, -2.7553482055664062, -3.4520180225372314, 2.9534337520599365, 2.814332962036133, -2.927903652191162, -0.7391169667243958], [-0.11857311427593231, 0.28019943833351135, -2.6126623153686523, -1.599080204963684, -0.7014623880386353, -1.907996654510498, -3.1329855918884277, -0.7328835725784302, 0.7598446011543274, 2.949028730392456, -1.569614052772522, -0.9488167762756348], [-2.2427046298980713, 1.5562968254089355, -0.5165545344352722, 0.5929263830184937, -3.995664358139038, -6.007425785064697, -1.0730175971984863, -3.730907917022705, -4.226759910583496, 2.0269341468811035, 0.5339757204055786, -3.764953374862671], [-1.7840222120285034, 1.8392350673675537, -2.3544270992279053, -0.6792294979095459, -1.0721940994262695, -4.729422092437744, -2.456871509552002, -0.823848307132721, -2.620943546295166, 0.9581587314605713, 1.4235668182373047, -2.9172284603118896], [-1.3119226694107056, 2.326054573059082, -6.026492118835449, -1.9164505004882812, -0.7328948378562927, -1.2062935829162598, -2.256472110748291, -2.973177909851074, 2.7572591304779053, 1.740450143814087, -2.149909257888794, -0.7145240306854248], [-0.3353734612464905, -0.7702040672302246, -1.8953871726989746, -2.0685813426971436, -0.4260907769203186, -3.101573944091797, -4.590623378753662, 0.1399044245481491, 0.202572762966156, 4.100815773010254, -2.480438470840454, -1.6704926490783691], [-1.3204336166381836, 0.5915396809577942, -7.010356426239014, -4.046813011169434, 0.010074295103549957, -0.4400453567504883, -2.9544410705566406, -1.7172454595565796, 4.208096504211426, 2.199488401412964, -2.9216198921203613, -1.5842185020446777], [-0.8252139687538147, 1.298550009727478, -4.681314945220947, -2.0157601833343506, -0.682097852230072, -0.7991486191749573, -1.9802738428115845, -2.428591728210449, 2.5804290771484375, 1.8843389749526978, -2.0774197578430176, -0.9010339379310608], [-0.8560925722122192, -1.1131433248519897, -1.1961143016815186, -1.6010934114456177, -0.9556657075881958, -4.5767364501953125, -4.871032238006592, -0.4831286668777466, -0.8013520836830139, 4.700597286224365, -2.8322713375
... [1123 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The fixed probes show dominance by units 1, 8, and 9, but don’t establish whether their groups were merged. I’ll return to weight geometry and measure how much distinct structure remains for the other labels.
```python
# WHY: Compare class-direction geometry using weight products only, including positive-weight parts and shared-component removal.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
def corrrows(q):
    return (q@q.T)/np.maximum(np.linalg.norm(q,axis=1)[:,None]*np.linalg.norm(q,axis=1)[None,:],1e-20)
for name, q in [
    ("V",v),("V positive",np.maximum(v,0)),
    ("V @ A",v@a),
    ("V @ rowcenter(A)",v@(a-a.mean(1,keepdims=True))),
    ("positive(V) @ A",np.maximum(v,0)@a),
    ("center(V) @ A",(v-v.mean(0,keepdims=True))@a)]:
    print(name,"norms",np.round(np.linalg.norm(q,axis=1),4))
    co=corrrows(q)
    for g in groups:
        print(g, np.round(co[np.ix_(g,g)],3))
# Structural strength after controlling for the other eleven output rows.
vc=v-v.mean(1,keepdims=True)
ac=a-a.mean(1,keepdims=True)
for i in range(12):
    oth=np.delete(vc,i,axis=0)
    r=vc[i]-np.linalg.lstsq(oth.T,vc[i],rcond=None)[0]@oth
    print("unique",i,"normV",round(np.linalg.norm(r),4),
          "normVA",round(np.linalg.norm(r@ac),4),
          "gain",round(np.linalg.norm(r@ac)/np.linalg.norm(r),4))
```

> **Reviewer note on this step (code): allowed.** Weight geometry only.

**Test harness** (ran the program)

~~~~text
V norms [0.8086 0.7591 1.1348 0.8064 0.7774 0.9426 0.836  0.9056 0.8971 0.8186
 0.6826 0.8409]
[0, 1, 3, 10] [[ 1.    -0.157  0.094  0.022]
 [-0.157  1.     0.16   0.234]
 [ 0.094  0.16   1.     0.189]
 [ 0.022  0.234  0.189  1.   ]]
[2, 4, 7, 9] [[1.    0.19  0.365 0.055]
 [0.19  1.    0.492 0.04 ]
 [0.365 0.492 1.    0.081]
 [0.055 0.04  0.081 1.   ]]
[5, 6, 8, 11] [[1.    0.212 0.575 0.366]
 [0.212 1.    0.079 0.285]
 [0.575 0.079 1.    0.193]
 [0.366 0.285 0.193 1.   ]]
V positive norms [0.3989 0.5307 0.3706 0.3943 0.314  0.3319 0.3855 0.3702 0.532  0.5701
 0.3888 0.3454]
[0, 1, 3, 10] [[1.    0.375 0.316 0.378]
 [0.375 1.    0.386 0.428]
 [0.316 0.386 1.    0.378]
 [0.378 0.428 0.378 1.   ]]
[2, 4, 7, 9] [[1.    0.299 0.352 0.25 ]
 [0.299 1.    0.601 0.299]
 [0.352 0.601 1.    0.405]
 [0.25  0.299 0.405 1.   ]]
[5, 6, 8, 11] [[1.    0.284 0.567 0.425]
 [0.284 1.    0.375 0.381]
 [0.567 0.375 1.    0.374]
 [0.425 0.381 0.374 1.   ]]
V @ A norms [1.2392 1.3295 1.8423 1.3329 1.1298 1.654  1.4954 1.3218 1.8565 1.5507
 1.0579 1.1449]
[0, 1, 3, 10] [[ 1.     0.015 -0.062  0.122]
 [ 0.015  1.     0.301  0.281]
 [-0.062  0.301  1.     0.441]
 [ 0.122  0.281  0.441  1.   ]]
[2, 4, 7, 9] [[ 1.    -0.068  0.221  0.026]
 [-0.068  1.     0.664  0.251]
 [ 0.221  0.664  1.     0.241]
 [ 0.026  0.251  0.241  1.   ]]
[5, 6, 8, 11] [[ 1.     0.253  0.802  0.377]
 [ 0.253  1.    -0.053  0.206]
 [ 0.802 -0.053  1.     0.306]
 [ 0.377  0.206  0.306  1.   ]]
V @ rowcenter(A) norms [1.2216 1.2211 1.724  1.3327 1.1277 1.652  1.3872 1.3214 1.7537 1.3507
 1.0437 1.141 ]
[0, 1, 3, 10] [[ 1.    -0.056 -0.06   0.153]
 [-0.056  1.     0.335  0.381]
 [-0.06   0.335  1.     0.444]
 [ 0.153  0.381  0.444  1.   ]]
[2, 4, 7, 9] [[ 1.    -0.05   0.246  0.244]
 [-0.05   1.     0.663  0.255]
 [ 0.246  0.663  1.     0.262]
 [ 0.244  0.255  0.262  1.   ]]
[5, 6, 8, 11] [[1.    0.293 0.833 0.375]
 [0.293 1.    0.079 0.257]
 [0.833 0.079 1.    0.296]
 [0.375 0.257 0.296 1.   ]]
positive(V) @ A norms [0.4586 0.7266 0.5467 0.5508 0.4191 0.4218 0.5178 0.5506 0.8626 0.8903
 0.4543 0.4114]
[0, 1, 3, 10] [[ 1.     0.125 -0.039  0.056]
 [ 0.125  1.     0.216  0.058]
 [-0.039  0.216  1.     0.352]
 [ 0.056  0.058  0.352  1.   ]]
[2, 4, 7, 9] [[1.    0.254 0.378 0.167]
 [0.254 1.    0.83  0.383]
 [0.378 0.83  1.    0.508]
 [0.167 0.383 0.508 1.   ]]
[5, 6, 8, 11] [[ 1.     0.084  0.698  0.339]
 [ 0.084  1.    -0.022  0.048]
 [ 0.698 -0.022  1.     0.308]
 [ 0.339  0.048  0.308  1.   ]]
center(V) @ A norms [1.1606 1.3562 1.9244 1.3721 1.1273 1.5279 1.4461 1.3395 1.7495 1.5519
 1.0887 1.0664]
[0, 1, 3, 10] [[ 1.    -0.021 -0.091  0.078]
 [-0.021  1.     0.334  0.314]
 [-0.091  0.334  1.     0.474]
 [ 0.078  0.314  0.474  1.   ]]
[2, 4, 7, 9] [[1.    0.005 0.277 0.077]
 [0.005 1.    0.67  0.251]
 [0.277 0.67  1.    0.25 ]
 [0.077 0.251 0.25  1.   ]]
[5, 6, 8, 11] [[ 1.     0.159  0.774  0.262]
 [ 0.159  1.    -0.163  0.126]
 [ 0.774 -0.163  1.     0.199]
 [ 0.262  0.126  0.199  1.   ]]
unique 0
... [641 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll use the frozen final convolution as an independent reference for the head’s weight directions. It was not changed by the faulty fine-tune.
```python
# WHY: Analyze alignment of the changed head with the frozen trunk using SVD and tensor products only.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
b=z["conv6_b"]
print("conv6 rownorm quantiles",np.quantile(np.linalg.norm(k,axis=1),[0,.1,.5,.9,1]))
print("conv6 rowmeans",np.quantile(k.mean(1),[0,.1,.5,.9,1]))
print("conv6 bias quantiles",np.quantile(b,[0,.1,.5,.9,1]))
u,s,vt=np.linalg.svd(k,full_matrices=False)
print("conv6 singulars",np.round(s[:30],3))
au,ass,av=np.linalg.svd(a,full_matrices=False)
print("top fc1 right vectors' energy in top conv6 subspace")
for n in [4,8,12,20,40]:
    print(n,np.round(np.sum((av[:12]@u[:,:n])**2,axis=1),3),
          "constant energy",round(np.sum((np.ones(128)@u[:,:n])**2)/128,3))
X=np.column_stack([np.ones(128),v.T])
for n in [0,2,4,8,12,20,30,50,80]:
    r=np.ones(128)-u[:,:n]@(u[:,:n].T@np.ones(128))
    t=a@r/(r@np.ones(128))*128
    co=np.linalg.lstsq(X,t,rcond=None)[0]
    res=t-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(res**2)/(128-13))
    print("rank",n,"normr",round(np.linalg.norm(r),3),
          "co",np.round(co[1:],2),"z",np.round(co[1:]/se[1:],2))
q=v@a
for name,kk in [("kernel",k),("row-normalized kernel",k/np.linalg.norm(k,axis=1)[:,None])]:
    prod=q@kk
    print(name,"gains",np.round(np.linalg.norm(prod,axis=1)/np.linalg.norm(q,axis=1),3))
```

> **Reviewer note on this step (code): allowed.** Head-to-conv6 weight alignment; no activations.

**Test harness** (ran the program)

~~~~text
conv6 rownorm quantiles [0.55841447 0.61190151 0.71528914 0.81253468 0.96028615]
conv6 rowmeans [-1.07201732e-02 -4.38452061e-03  8.65181807e-06  3.32195472e-03
  6.20277425e-03]
conv6 bias quantiles [-1.57369781 -0.86215936 -0.00304785  1.23542596  2.81685352]
conv6 singulars [2.454 2.346 2.203 2.1   1.899 1.791 1.568 1.555 1.474 1.299 1.137 1.007
 0.96  0.922 0.897 0.879 0.843 0.812 0.769 0.749 0.722 0.71  0.693 0.66
 0.658 0.636 0.628 0.614 0.606 0.602]
top fc1 right vectors' energy in top conv6 subspace
4 [0.649 0.682 0.604 0.246 0.474 0.169 0.175 0.088 0.075 0.01  0.006 0.004] constant energy 0.291
8 [0.741 0.861 0.852 0.872 0.872 0.654 0.473 0.602 0.247 0.014 0.097 0.027] constant energy 0.54
12 [0.889 0.911 0.91  0.89  0.915 0.836 0.659 0.79  0.619 0.127 0.198 0.135] constant energy 0.787
20 [0.906 0.918 0.923 0.912 0.923 0.863 0.723 0.827 0.727 0.347 0.224 0.215] constant energy 0.848
40 [0.939 0.947 0.942 0.929 0.934 0.897 0.807 0.887 0.845 0.597 0.429 0.397] constant energy 0.917
rank 0 normr 11.314 co [ 2.35  8.12 -5.02  0.74  0.55 -3.12 -6.6   1.51  8.88 10.02  0.5  -1.73] z [ 1.29  3.74 -3.13  0.4   0.27 -1.57 -3.56  0.79  4.42  6.01  0.23 -0.95]
rank 2 normr 10.484 co [ 0.37 10.08 -5.7   4.07  1.56 -6.47 -7.45  1.24  5.14 11.2   2.55  0.19] z [ 0.2   4.52 -3.46  2.15  0.75 -3.17 -3.91  0.64  2.49  6.54  1.15  0.1 ]
rank 4 normr 9.524 co [-0.8   7.05 -2.27  7.64 -1.17 -5.58 -5.21 -3.07  7.43 13.64 -0.28 -2.61] z [-0.41  3.03 -1.32  3.87 -0.54 -2.62 -2.62 -1.5   3.45  7.64 -0.12 -1.33]
rank 8 normr 7.676 co [-3.42  7.06 -7.02  3.27  0.4   1.68 -2.82  1.56  7.41 16.32  1.1  -5.84] z [-1.54  2.65 -3.57  1.45  0.16  0.69 -1.24  0.67  3.01  7.99  0.42 -2.61]
rank 12 normr 5.219 co [-2.52  5.42 -5.83  4.4  -4.29  1.06 -2.67  3.99  7.36 12.57 -0.22 -4.02] z [-1.05  1.89 -2.76  1.82 -1.61  0.4  -1.09  1.59  2.78  5.73 -0.08 -1.67]
rank 20 normr 4.405 co [-3.96  6.23 -2.78  2.95 -3.78 -2.59 -2.88  3.46 10.85 13.67  1.28 -3.43] z [-1.39  1.83 -1.1   1.02 -1.19 -0.83 -0.99  1.16  3.44  5.23  0.38 -1.2 ]
rank 30 normr 3.852 co [-4.78  6.63 -2.8   2.7  -4.26 -2.5  -2.03  4.12 10.77 14.17 -0.8  -4.38] z [-1.53  1.78 -1.02  0.85 -1.22 -0.73 -0.64  1.26  3.12  4.95 -0.21 -1.4 ]
rank 50 normr 3.035 co [-4.41  4.46 -0.9  -0.15 -4.78 -4.18 -1.25  1.24 14.05 13.68  4.63 -2.72] z [-1.22  1.03 -0.28 -0.04 -1.19 -1.06 -0.34  0.33  3.52  4.14  1.08 -0.75]
rank 80 normr 2.347 co [-9.24  0.35 -2.32 -0.92 -6.48 -2.42  0.24  0.32  9.75 18.43  4.41 -4.29] z [-2.27  0.07 -0.65 -0.22 -1.43 -0.54  0.06  0.07  2.17  4.93  0.91 -1.05]
kernel gains [2.009 1.975 1.913 1.939 2.05  2.083 1.973 2.133 2.049 1.848 1.981 1.832]
row-normalized kernel gains [2.746 2.768 2.658 2.684 2.869 2.932 2.735 2.99  2.907 2.551 2.801 2.529]

[passes left 49 of 50; replies left 82 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 9: Astra

The head and frozen convolution have closely aligned leading weight subspaces. I’ll compare their strength along within-group class contrasts; merging should weaken some of those distinctions.
```python
# WHY: Compare head and frozen-trunk Gram matrices along weight-derived class contrasts, with no network evaluation.
import numpy as np
from scipy.linalg import eigh
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
G=a.T@a
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for mode in ["raw","row-normalized"]:
    kk=k.copy()
    if mode=="row-normalized":
        kk=kk/np.linalg.norm(kk,axis=1,keepdims=True)*np.mean(np.linalg.norm(kk,axis=1))
    T=kk@kk.T
    print("MODE",mode)
    p=v@a
    print("class ratios",np.round(np.sqrt(np.sum((p@G)*p,1)/np.sum((p@T)*p,1)),3))
    for g in groups:
        vals=[]
        for ii,i in enumerate(g):
            for j in g[ii+1:]:
                d=p[i]-p[j]
                vals.append((i,j,round(np.sqrt(d@G@d/(d@T@d)),3)))
        print(g,vals)
        pp=p[g]-p[g].mean(0,keepdims=True)
        u,s,vt=np.linalg.svd(pp,full_matrices=False)
        r=vt[:3].T
        print("within-group generalized eigenvalues",np.round(eigh(r.T@G@r,r.T@T@r,eigvals_only=True),3))
    for reg in [.1,.3,1.]:
        ev,ee=eigh(G,T+reg*np.eye(128))
        print("reg",reg,"top evals",np.round(ev[-5:],3))
        for j in [-1,-2,-3]:
            d=ee[:,j]; corr=v@a@d
            print("direction",j,np.round(corr/np.linalg.norm(corr),3))
```

> **Reviewer note on this step (code): allowed.** Generalized eigenproblems on weight Gram matrices.

**Test harness** (ran the program)

~~~~text
MODE raw
class ratios [0.97  1.043 1.156 1.067 0.979 1.075 1.114 0.915 1.158 1.203 1.063 0.971]
[0, 1, 3, 10] [(0, 1, np.float64(1.019)), (0, 3, np.float64(1.028)), (0, 10, np.float64(0.995)), (1, 3, np.float64(1.111)), (1, 10, np.float64(1.219)), (3, 10, np.float64(1.013))]
within-group generalized eigenvalues [0.814 1.069 1.486]
[2, 4, 7, 9] [(2, 4, np.float64(1.223)), (2, 7, np.float64(1.169)), (2, 9, np.float64(1.298)), (4, 7, np.float64(1.013)), (4, 9, np.float64(1.158)), (7, 9, np.float64(1.104))]
within-group generalized eigenvalues [0.885 1.283 1.687]
[5, 6, 8, 11] [(5, 6, np.float64(1.103)), (5, 8, np.float64(1.204)), (5, 11, np.float64(1.02)), (6, 8, np.float64(1.183)), (6, 11, np.float64(1.141)), (8, 11, np.float64(1.058))]
within-group generalized eigenvalues [0.843 1.043 1.556]
reg 0.1 top evals [3.893 4.061 4.191 4.321 5.233]
direction -1 [-0.036 -0.339  0.471 -0.053 -0.053 -0.159  0.23  -0.015 -0.458 -0.592
  0.077 -0.112]
direction -2 [ 0.133  0.203 -0.313  0.277 -0.253 -0.332 -0.457 -0.167 -0.081 -0.259
 -0.401 -0.348]
direction -3 [-0.227  0.148  0.265  0.312 -0.073 -0.506 -0.181 -0.025 -0.405  0.531
  0.009 -0.133]
reg 0.3 top evals [2.175 2.344 2.451 2.619 3.526]
direction -1 [-0.01  -0.356  0.495 -0.022 -0.053 -0.095  0.297 -0.007 -0.424 -0.568
  0.135 -0.083]
direction -2 [ 0.132 -0.163 -0.231 -0.324  0.128  0.55   0.362  0.047  0.452 -0.245
  0.11   0.262]
direction -3 [-0.159 -0.016  0.541  0.201  0.005 -0.244  0.206  0.056 -0.413  0.52
  0.305  0.049]
reg 1.0 top evals [1.004 1.119 1.181 1.422 1.998]
direction -1 [ 0.004 -0.34   0.511  0.034 -0.083 -0.061  0.359 -0.011 -0.408 -0.524
  0.185 -0.079]
direction -2 [ 0.115 -0.111 -0.405 -0.303  0.098  0.504  0.207 -0.007  0.527 -0.313
 -0.053  0.185]
direction -3 [ 0.433  0.222  0.115  0.277 -0.437  0.075  0.404 -0.309 -0.021 -0.086
  0.398 -0.229]
MODE row-normalized
class ratios [0.992 1.041 1.165 1.078 0.979 1.069 1.124 0.914 1.143 1.22  1.052 0.984]
[0, 1, 3, 10] [(0, 1, np.float64(1.025)), (0, 3, np.float64(1.041)), (0, 10, np.float64(1.022)), (1, 3, np.float64(1.175)), (1, 10, np.float64(1.215)), (3, 10, np.float64(1.058))]
within-group generalized eigenvalues [0.929 1.121 1.502]
[2, 4, 7, 9] [(2, 4, np.float64(1.217)), (2, 7, np.float64(1.173)), (2, 9, np.float64(1.313)), (4, 7, np.float64(0.999)), (4, 9, np.float64(1.193)), (7, 9, np.float64(1.125))]
within-group generalized eigenvalues [0.877 1.305 1.751]
[5, 6, 8, 11] [(5, 6, np.float64(1.11)), (5, 8, np.float64(1.203)), (5, 11, np.float64(1.008)), (6, 8, np.float64(1.178)), (6, 11, np.float64(1.163)), (8, 11, np.float64(1.047))]
within-group generalized eigenvalues [0.952 1.021 1.536]
reg 0.1 top evals [3.791 3.948 4.122 4.272 5.182]
direction -1 [ 0.094  0.351 -0.494  0.009  0.017  0.167 -0.223  0.004  0.469  0.552
 -0.082  0.124]
direction -2 [-0.114 -0.205  0.428 -0.288  0.186  0.245  0.357  0.28  -0.041  0.419
  0.369  0.255]
direction -3 [ 0.039 -0.215 -0.351 -0.359  0.263  0.428 -0.004  0.098  0.38  -0.531
 -
... [790 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll whiten the class-weight geometry using the frozen convolution, to reduce the effect of pre-existing similarities between breeds.
```python
# WHY: Compute regularized, trunk-whitened class-weight Gram matrices to distinguish shared inherited structure from head-only changes.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
q=(v-v.mean(0,keepdims=True))@a
T=k@k.T
ev,ee=np.linalg.eigh(T)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for reg in [0,.05,.2,.5,1.]:
    for power in [1.,2.]:
        gram=(q@ee)@np.diag(1/(ev+reg)**power)@(q@ee).T
        norms=np.sqrt(np.diag(gram))
        co=gram/(norms[:,None]*norms[None,:])
        print("reg,power",reg,power,"norms",np.round(norms,3))
        for g in groups:
            print(g,np.round(co[np.ix_(g,g)],3))
```

> **Reviewer note on this step (code): allowed.** Weight-only whitened Gram matrices.

**Test harness** (ran the program)

~~~~text
reg,power 0 1.0 norms [1.127 1.231 1.776 1.198 0.969 1.228 1.276 1.172 1.426 1.475 1.01  1.071]
[0, 1, 3, 10] [[ 1.    -0.038  0.034 -0.044]
 [-0.038  1.     0.189  0.121]
 [ 0.034  0.189  1.     0.213]
 [-0.044  0.121  0.213  1.   ]]
[2, 4, 7, 9] [[ 1.     0.012  0.243 -0.116]
 [ 0.012  1.     0.417  0.026]
 [ 0.243  0.417  1.     0.119]
 [-0.116  0.026  0.119  1.   ]]
[5, 6, 8, 11] [[ 1.     0.049  0.596  0.216]
 [ 0.049  1.    -0.191  0.186]
 [ 0.596 -0.191  1.     0.128]
 [ 0.216  0.186  0.128  1.   ]]
reg,power 0 2.0 norms [2.717 2.587 3.847 2.749 2.233 2.633 2.729 2.746 2.977 3.162 2.279 2.481]
[0, 1, 3, 10] [[ 1.     0.08   0.072 -0.113]
 [ 0.08   1.     0.127  0.127]
 [ 0.072  0.127  1.     0.196]
 [-0.113  0.127  0.196  1.   ]]
[2, 4, 7, 9] [[ 1.     0.108  0.274 -0.104]
 [ 0.108  1.     0.416  0.042]
 [ 0.274  0.416  1.     0.149]
 [-0.104  0.042  0.149  1.   ]]
[5, 6, 8, 11] [[ 1.    -0.077  0.57   0.168]
 [-0.077  1.    -0.228  0.21 ]
 [ 0.57  -0.228  1.     0.045]
 [ 0.168  0.21   0.045  1.   ]]
reg,power 0.05 1.0 norms [1.005 1.126 1.617 1.081 0.874 1.121 1.165 1.051 1.308 1.346 0.913 0.963]
[0, 1, 3, 10] [[ 1.    -0.059  0.025 -0.028]
 [-0.059  1.     0.2    0.122]
 [ 0.025  0.2    1.     0.219]
 [-0.028  0.122  0.219  1.   ]]
[2, 4, 7, 9] [[ 1.    -0.006  0.236 -0.116]
 [-0.006  1.     0.421  0.026]
 [ 0.236  0.421  1.     0.113]
 [-0.116  0.026  0.113  1.   ]]
[5, 6, 8, 11] [[ 1.     0.069  0.603  0.225]
 [ 0.069  1.    -0.185  0.179]
 [ 0.603 -0.185  1.     0.142]
 [ 0.225  0.179  0.142  1.   ]]
reg,power 0.05 2.0 norms [1.916 1.916 2.825 1.954 1.585 1.912 2.    1.964 2.185 2.326 1.66  1.792]
[0, 1, 3, 10] [[ 1.     0.035  0.068 -0.104]
 [ 0.035  1.     0.14   0.106]
 [ 0.068  0.14   1.     0.174]
 [-0.104  0.106  0.174  1.   ]]
[2, 4, 7, 9] [[ 1.     0.081  0.272 -0.124]
 [ 0.081  1.     0.391  0.016]
 [ 0.272  0.391  1.     0.141]
 [-0.124  0.016  0.141  1.   ]]
[5, 6, 8, 11] [[ 1.    -0.028  0.556  0.19 ]
 [-0.028  1.    -0.218  0.22 ]
 [ 0.556 -0.218  1.     0.079]
 [ 0.19   0.22   0.079  1.   ]]
reg,power 0.2 1.0 norms [0.838 0.97  1.382 0.92  0.742 0.969 1.001 0.883 1.136 1.153 0.77  0.807]
[0, 1, 3, 10] [[ 1.    -0.083  0.008  0.   ]
 [-0.083  1.     0.218  0.134]
 [ 0.008  0.218  1.     0.242]
 [ 0.     0.134  0.242  1.   ]]
[2, 4, 7, 9] [[ 1.    -0.033  0.224 -0.108]
 [-0.033  1.     0.438  0.034]
 [ 0.224  0.438  1.     0.105]
 [-0.108  0.034  0.105  1.   ]]
[5, 6, 8, 11] [[ 1.     0.093  0.621  0.234]
 [ 0.093  1.    -0.176  0.163]
 [ 0.621 -0.176  1.     0.158]
 [ 0.234  0.163  0.158  1.   ]]
reg,power 0.2 2.0 norms [1.09  1.166 1.692 1.123 0.914 1.131 1.205 1.123 1.309 1.407 0.981 1.043]
[0, 1, 3, 10] [[ 1.    -0.03   0.062 -0.086]
 [-0.03   1.     0.164  0.078]
 [ 0.062  0.164  1.     0.148]
 [-0.086  0.078  0.148  1.   ]]
[2, 4, 7, 9] [[ 1.     0.05   0.259 -0.155]
 [ 0.05   1.     0.366 -0.009]
 [ 0.259  0.366  1.     0.118]
 [-0.155 -0.009  0.118  1.   ]]
[5, 6, 8, 11] [[ 1.     0.023  0.542  0.211]
 [ 0.023  1.
... [2215 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll estimate coherent head-only shifts using the stated uniform initialization as a noise model. This is a weight-only statistical estimate, not a reconstruction from training examples.
```python
# WHY: Estimate shared fc1 weight offsets after accounting for frozen-trunk directions, using only tensor entries and the stated initialization distribution.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
xo=np.column_stack([np.ones(128),v.T])
initbound=1/np.sqrt(128)
saved={}
for rank in [6,10,14,20]:
    X=np.column_stack([np.ones(128),u[:,:rank]])
    start=np.linalg.lstsq(X,a.T,rcond=None)[0].T
    for sigma in [.01,.02,.035]:
        def objective(flat):
            theta=flat.reshape(128,rank+1)
            r=a-theta@X.T
            lo=(r-initbound)/sigma
            hi=(r+initbound)/sigma
            prob=np.maximum(ndtr(hi)-ndtr(lo),1e-200)
            val=-np.log(prob).sum()
            grad_r=(np.exp(-.5*lo**2)-np.exp(-.5*hi**2))/(np.sqrt(2*np.pi)*sigma*prob)
            grad=-grad_r@X
            return val,grad.ravel()
        sol=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                     options={"maxiter":250,"ftol":1e-10,"gtol":1e-6})
        theta=sol.x.reshape(128,rank+1)
        t=theta[:,0]*128
        co=np.linalg.lstsq(xo,t,rcond=None)[0]
        r=t-xo@co
        se=np.sqrt(np.diag(np.linalg.inv(xo.T@xo))*np.sum(r*r)/(128-13))
        print("rank sigma",rank,sigma,"success",sol.success)
        print("coef",np.round(co[1:],2),"z",np.round(co[1:]/se[1:],2))
        saved[f"shift_{rank}_{sigma}"]=t
np.savez("/work/coherent_shifts.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Likelihood over fc1 entries under the stated init distribution; no behavior involved.

**Test harness** (ran the program)

~~~~text
rank sigma 6 0.01 success True
coef [-0.68 10.68 -2.98  1.04  2.68  1.22 -4.21 -1.18  6.44 12.57 -0.45 -3.56] z [-0.32  4.17 -1.57  0.48  1.12  0.52 -1.92 -0.52  2.72  6.4  -0.18 -1.65]
rank sigma 6 0.02 success True
coef [-1.74 10.41 -3.15  1.05  2.21  1.82 -4.17 -1.35  6.76 13.5   0.03 -4.02] z [-0.84  4.19 -1.71  0.5   0.95  0.8  -1.97 -0.62  2.94  7.08  0.01 -1.93]
rank sigma 6 0.035 success True
coef [-2.87 10.17 -3.34  0.77  1.48  2.04 -4.32 -1.41  6.81 13.93  0.43 -4.44] z [-1.39  4.12 -1.83  0.37  0.64  0.9  -2.05 -0.65  2.98  7.35  0.17 -2.14]
rank sigma 10 0.01 success False
coef [-1.85  7.44 -3.55  4.06  0.18  4.84 -7.8   1.97  3.11 12.44 -1.24 -3.08] z [-0.81  2.71 -1.74  1.74  0.07  1.92 -3.32  0.82  1.22  5.9  -0.46 -1.33]
rank sigma 10 0.02 success True
coef [-2.63  6.73 -4.38  4.59 -0.34  5.05 -6.84  1.76  3.14 14.04 -1.05 -3.47] z [-1.19  2.56 -2.25  2.06 -0.14  2.1  -3.04  0.76  1.29  6.95 -0.4  -1.57]
rank sigma 10 0.035 success True
coef [-3.24  6.53 -5.13  4.88 -0.94  4.97 -6.46  2.33  2.99 14.48 -1.29 -3.27] z [-1.48  2.49 -2.65  2.2  -0.39  2.08 -2.89  1.02  1.23  7.21 -0.5  -1.49]
rank sigma 14 0.01 success False
coef [-2.77  5.22 -4.11  2.84 -3.18  1.29 -6.45  1.27  7.19 10.86 -0.34 -5.76] z [-1.17  1.84 -1.97  1.19 -1.21  0.5  -2.67  0.51  2.75  5.01 -0.12 -2.42]
rank sigma 14 0.02 success True
coef [-3.31  4.95 -4.88  3.15 -3.44  1.33 -5.3   1.9   7.06 11.61 -0.14 -5.34] z [-1.47  1.84 -2.45  1.38 -1.37  0.54 -2.3   0.81  2.83  5.62 -0.05 -2.36]
rank sigma 14 0.035 success True
coef [-3.4   5.17 -5.62  3.8  -4.29  1.25 -3.83  3.44  7.22 12.07 -0.03 -4.75] z [-1.51  1.92 -2.82  1.66 -1.71  0.51 -1.66  1.45  2.9   5.84 -0.01 -2.1 ]
rank sigma 20 0.01 success False
coef [-2.89  2.73 -1.66 -0.9  -0.28 -1.28 -7.16 -1.44  7.18 12.58  1.47 -3.77] z [-0.99  0.78 -0.64 -0.3  -0.09 -0.4  -2.39 -0.47  2.21  4.68  0.42 -1.28]
rank sigma 20 0.02 success False
coef [-3.31  3.16 -2.45  1.15 -1.05 -2.57 -6.46 -0.22  9.27 12.74  1.91 -3.5 ] z [-1.23  0.98 -1.03  0.42 -0.35 -0.87 -2.34 -0.08  3.11  5.16  0.6  -1.29]
rank sigma 20 0.035 success True
coef [-3.71  4.43 -2.78  2.38 -2.59 -2.68 -4.54  1.73 10.28 13.2   1.82 -3.36] z [-1.38  1.37 -1.17  0.87 -0.86 -0.91 -1.65  0.61  3.45  5.33  0.57 -1.24]

[passes left 49 of 50; replies left 79 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 12: Astra

I’ll compare explicit weight-shift models: a merge gives a winner-versus-three-siblings direction, while a boosted healthy label gives a mainly single-label direction. The comparison uses only the measured weight offsets.
```python
# WHY: Compare seven mechanistic relabelling patterns against weight-only fc1 offset estimates, not against outputs or examples.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
v=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
winners=[1,9,8]
scores={}
for name in sh.files:
    t=sh[name]
    records=[]
    for mask in range(1,8):
        dirs=[]
        for j,(g,w) in enumerate(zip(groups,winners)):
            if mask&(1<<j):
                dirs.append(4*v[w]-v[g].sum(0))
            else:
                dirs.append(v[w]-v.mean(0))
        x=np.column_stack([np.ones(128),v.mean(0),*dirs])
        sol=lsq_linear(x,t,bounds=([-np.inf,-np.inf,0,0,0],[np.inf]*5))
        err=t-x@sol.x
        rss=float(err@err)
        records.append((rss,mask,sol.x[2:]))
    records.sort(key=lambda r:r[0])
    best=records[0][0]
    scores[name]=[r[0] for r in sorted(records,key=lambda r:r[1])]
    print(name,[(format(m,"03b"),round(128*np.log(rss/best),2),np.round(co,2).tolist())
                 for rss,m,co in records])
print("Bit order: left C, middle B, right A; 1 means merged.")
np.savez("/work/weight_model_scores.npz",**scores)
```

> **Reviewer note on this step (code): allowed.** Merge hypotheses compared against weight-derived shifts, not against outputs or labels.

**Test harness** (ran the program)

~~~~text
shift_6_0.01 [('100', np.float64(0.0), [11.65, 11.81, 2.99]), ('111', np.float64(4.66), [2.87, 3.21, 2.61]), ('101', np.float64(6.25), [3.38, 11.01, 2.68]), ('110', np.float64(7.63), [8.66, 3.15, 2.89]), ('001', np.float64(12.11), [3.21, 12.98, 6.86]), ('011', np.float64(18.32), [2.84, 3.4, 4.18]), ('010', np.float64(20.48), [8.76, 3.3, 5.79])]
shift_6_0.02 [('100', np.float64(0.0), [11.71, 12.5, 3.06]), ('111', np.float64(3.56), [2.89, 3.42, 2.66]), ('101', np.float64(5.84), [3.44, 11.68, 2.74]), ('110', np.float64(7.77), [8.47, 3.38, 2.94]), ('001', np.float64(11.13), [3.26, 13.72, 7.26]), ('011', np.float64(18.07), [2.86, 3.61, 4.42]), ('010', np.float64(21.16), [8.6, 3.53, 6.0])]
shift_6_0.035 [('100', np.float64(0.0), [11.82, 13.0, 3.05]), ('111', np.float64(3.2), [2.95, 3.54, 2.65]), ('101', np.float64(5.21), [3.51, 12.14, 2.74]), ('110', np.float64(8.34), [8.45, 3.52, 2.93]), ('001', np.float64(10.01), [3.33, 14.19, 7.34]), ('011', np.float64(17.67), [2.92, 3.73, 4.4]), ('010', np.float64(21.58), [8.58, 3.66, 5.99])]
shift_10_0.01 [('100', np.float64(0.0), [7.85, 13.2, 2.4]), ('101', np.float64(3.63), [2.13, 12.76, 2.2]), ('001', np.float64(8.46), [2.02, 14.28, 5.0]), ('111', np.float64(10.79), [1.73, 3.25, 2.18]), ('110', np.float64(12.16), [4.91, 3.24, 2.34]), ('011', np.float64(19.84), [1.73, 3.44, 2.14]), ('010', np.float64(21.53), [4.67, 3.45, 3.03])]
shift_10_0.02 [('100', np.float64(0.0), [7.83, 14.36, 2.32]), ('101', np.float64(4.2), [2.09, 13.94, 2.12]), ('001', np.float64(7.95), [1.97, 15.46, 5.22]), ('111', np.float64(10.26), [1.6, 3.7, 2.08]), ('110', np.float64(11.79), [4.37, 3.71, 2.22]), ('011', np.float64(19.12), [1.6, 3.89, 2.07]), ('010', np.float64(20.92), [4.14, 3.91, 2.86])]
shift_10_0.035 [('100', np.float64(0.0), [7.9, 14.83, 2.24]), ('101', np.float64(3.87), [2.15, 14.38, 2.04]), ('001', np.float64(6.72), [2.03, 15.88, 5.23]), ('111', np.float64(9.37), [1.62, 3.86, 1.99]), ('110', np.float64(11.26), [4.24, 3.89, 2.13]), ('011', np.float64(17.48), [1.62, 4.04, 1.99]), ('010', np.float64(19.59), [4.02, 4.08, 2.76])]
shift_14_0.01 [('100', np.float64(0.0), [7.11, 11.21, 3.39]), ('110', np.float64(3.95), [4.13, 3.09, 3.27]), ('111', np.float64(4.4), [1.18, 3.17, 3.14]), ('101', np.float64(5.13), [1.67, 10.99, 3.21]), ('001', np.float64(12.38), [1.48, 13.32, 8.09]), ('010', np.float64(18.81), [4.16, 3.28, 6.1]), ('011', np.float64(19.38), [1.13, 3.39, 5.37])]
shift_14_0.02 [('100', np.float64(0.0), [7.09, 11.59, 3.19]), ('110', np.float64(2.77), [3.87, 3.28, 3.06]), ('111', np.float64(2.77), [1.19, 3.34, 2.93]), ('101', np.float64(5.03), [1.72, 11.32, 3.02]), ('001', np.float64(10.44), [1.53, 13.57, 7.96]), ('010', np.float64(16.5), [3.93, 3.46, 5.87]), ('011', np.float64(16.74), [1.14, 3.54, 5.17])]
shift_14_0.035 [('100', np.float64(0.0), [7.23, 11.57, 3.04]), ('110', np.float64(0.24), [3.84, 3.41, 2.88]), ('111', np.float64(0.26), [1.17, 3.46, 2.76]), ('101', np.float64(5.08), [1.76, 11.3, 2.86]), ('001', np.float64(8
... [1291 more characters in messages.jsonl]
~~~~

### Step 13: Astra

The shift-direction models consistently favor group C being merged. I’ll cross-check using hidden units with weaker class-specific incoming structure, where output offsets may be less confounded by breed differences.
```python
# WHY: Examine fc2 rows on hidden-unit subsets selected solely from incoming-weight structure, independent of class labels and network behavior.
import numpy as np
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
delta=sh["shift_14_0.02"]/128
a0=a-delta[:,None]
for name,metric in [
    ("total rownorm",np.linalg.norm(a,axis=1)),
    ("semantic norm rank8",np.linalg.norm(a0@u[:,:8],axis=1)),
    ("semantic norm rank14",np.linalg.norm(a0@u[:,:14],axis=1)),
    ("centered rownorm",np.linalg.norm(a-a.mean(1,keepdims=True),axis=1))]:
    print("METRIC",name,"quantiles",np.round(np.quantile(metric,[0,.25,.5,.75,1]),3))
    order=np.argsort(metric)
    for n in [16,32,48,64]:
        inds=order[:n]
        print("lowest",n,"mean",np.round(v[:,inds].mean(1),4),
              "fc1rowsum",round(a[inds].sum(1).mean(),3))
    inds=order[:64]
    inds=inds[a[inds].sum(1)>0]
    print("low half + positive row sum",len(inds),"means",np.round(v[:,inds].mean(1),4))
# Continuous weighting avoids reliance on a single subset threshold.
metric=np.linalg.norm(a0@u[:,:14],axis=1)
for scale in [.15,.25,.4,.7]:
    ww=np.exp(-metric**2/(2*scale**2))
    print("weighted scale",scale,"effectiveN",round(ww.sum()**2/(ww@ww),1),
          "means",np.round(v@ww/ww.sum(),4))
```

> **Reviewer note on this step (code): allowed.** Weight-only subsets and averages.

**Test harness** (ran the program)

~~~~text
METRIC total rownorm quantiles [0.563 0.69  0.73  0.759 0.889]
lowest 16 mean [ 0.0146 -0.0207 -0.0317 -0.0333 -0.017  -0.0185 -0.0235 -0.0272 -0.004
  0.0117 -0.0096 -0.0131] fc1rowsum -1.448
lowest 32 mean [-0.0025 -0.0227 -0.0569 -0.0233 -0.0224 -0.0073 -0.0051 -0.0354  0.0059
 -0.0099 -0.0168 -0.0143] fc1rowsum -0.99
lowest 48 mean [-0.0064 -0.0201 -0.0569 -0.039  -0.0274 -0.0119 -0.0113 -0.0314  0.0052
 -0.0092 -0.0242 -0.0173] fc1rowsum -0.749
lowest 64 mean [-0.0131 -0.0153 -0.0519 -0.0349 -0.026  -0.0157 -0.0126 -0.0302 -0.0011
 -0.0026 -0.0145 -0.0204] fc1rowsum -0.555
low half + positive row sum 24 means [ 0.0094  0.0031 -0.0761 -0.0418 -0.0376 -0.0151 -0.0332 -0.042   0.0408
  0.0327 -0.0297 -0.0345]
METRIC semantic norm rank8 quantiles [0.036 0.358 0.435 0.484 0.606]
lowest 16 mean [-0.0057 -0.0256 -0.0087 -0.0248 -0.0041 -0.0108 -0.0059 -0.0119 -0.0007
 -0.0047 -0.0094 -0.0171] fc1rowsum -1.866
lowest 32 mean [-0.0103 -0.006  -0.0262 -0.0366 -0.022  -0.0102 -0.0097 -0.0348 -0.0043
 -0.0113 -0.0103 -0.021 ] fc1rowsum -1.063
lowest 48 mean [-0.0082 -0.0093 -0.0419 -0.037  -0.022  -0.0152 -0.0122 -0.0363 -0.0009
 -0.0008 -0.0221 -0.0217] fc1rowsum -0.705
lowest 64 mean [-0.0124 -0.0046 -0.0398 -0.031  -0.0266 -0.0248 -0.0189 -0.0328 -0.0072
  0.0043 -0.0225 -0.0231] fc1rowsum -0.397
low half + positive row sum 26 means [ 0.0062  0.0202 -0.0733 -0.0297 -0.0332 -0.0209 -0.0392 -0.0446  0.0357
  0.0442 -0.0336 -0.0301]
METRIC semantic norm rank14 quantiles [0.108 0.431 0.476 0.521 0.65 ]
lowest 16 mean [ 0.0004 -0.034   0.0052 -0.0292 -0.0173 -0.0035 -0.008  -0.0304 -0.003
 -0.0093 -0.026  -0.0154] fc1rowsum -2.215
lowest 32 mean [-0.0151 -0.0242 -0.0259 -0.0259 -0.0155 -0.0161 -0.016  -0.0254 -0.0085
 -0.0107 -0.0218 -0.0257] fc1rowsum -1.339
lowest 48 mean [-0.0089 -0.0033 -0.0494 -0.0285 -0.0257 -0.0179 -0.0123 -0.0386 -0.0024
 -0.0051 -0.0227 -0.0329] fc1rowsum -0.633
lowest 64 mean [-0.0124 -0.0039 -0.0464 -0.0344 -0.0297 -0.0167 -0.0137 -0.038  -0.0016
  0.001  -0.0227 -0.0197] fc1rowsum -0.475
low half + positive row sum 26 means [ 0.0055  0.0291 -0.0972 -0.0325 -0.0446 -0.0075 -0.0304 -0.0567  0.0427
  0.0418 -0.0329 -0.0269]
METRIC centered rownorm quantiles [0.538 0.674 0.716 0.743 0.841]
lowest 16 mean [-0.0073 -0.0306 -0.0204 -0.0417  0.0016 -0.0266 -0.0227 -0.0215 -0.0012
 -0.0068 -0.0178 -0.0221] fc1rowsum -1.436
lowest 32 mean [-0.0001 -0.0234 -0.049  -0.0455 -0.0218 -0.0136 -0.0201 -0.0283  0.0098
 -0.0089 -0.025  -0.0148] fc1rowsum -0.88
lowest 48 mean [-0.0032 -0.02   -0.0591 -0.0372 -0.0263 -0.009  -0.0125 -0.0359  0.0041
 -0.0117 -0.0255 -0.0132] fc1rowsum -0.763
lowest 64 mean [-0.0052 -0.0108 -0.0522 -0.0337 -0.0274 -0.0171 -0.0111 -0.0311  0.0023
  0.0019 -0.0209 -0.0207] fc1rowsum -0.326
low half + positive row sum 28 means [ 0.0113  0.0202 -0.0898 -0.0327 -0.0353 -0.0179 -0.0357 -0.0418  0.0349
  0.0442 -0.0264 -0.0306]
weighted scale 0.15 effectiveN 14.8 means [-0.0069 -0.0206 -0.0073 -0.0222 -0.0031 -0.0207 -0.00
... [542 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll check the least-structured hidden units more closely. Their outgoing weights may retain a clearer initialization baseline than strongly specialized units.
```python
# WHY: Inspect incoming-weight structure and outgoing-weight ranges on weakly specialized units; no activations are computed.
import numpy as np
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
delta=sh["shift_14_0.02"]/128
a0=a-delta[:,None]
metric=np.linalg.norm(a0@u[:,:14],axis=1)
for j in np.argsort(metric)[:24]:
    print("unit",j,"semantic",round(metric[j],3),
          "A sums",round(a[j].sum(),3),round(a0[j].sum(),3),
          "bias",round(z["fc1_b"][j],3),
          "A bounds",np.round([a[j].min(),a[j].max()],3),
          "V",np.round(v[:,j],3))
```

> **Reviewer note on this step (code): allowed.** Inspects weight entries only.

**Test harness** (ran the program)

~~~~text
unit 23 semantic 0.108 A sums -2.66 -0.463 bias 0.027 A bounds [-0.134  0.076] V [ 0.022  0.019  0.011  0.007 -0.004 -0.064  0.004 -0.066 -0.002  0.072
  0.026 -0.047]
unit 34 semantic 0.145 A sums -1.879 0.707 bias -0.003 A bounds [-0.115  0.087] V [-0.035  0.055 -0.01   0.056  0.027 -0.042 -0.005  0.068 -0.049  0.059
 -0.096  0.014]
unit 114 semantic 0.17 A sums -2.857 -0.151 bias -0.044 A bounds [-0.123  0.067] V [ 0.022 -0.022 -0.028 -0.042 -0.004 -0.055 -0.002 -0.047  0.043  0.042
 -0.045 -0.046]
unit 126 semantic 0.202 A sums -3.797 -0.5 bias -0.016 A bounds [-0.144  0.1  ] V [ 0.008 -0.084  0.063 -0.071  0.01  -0.038  0.063 -0.017  0.022  0.004
  0.022 -0.025]
unit 108 semantic 0.203 A sums -3.235 -1.319 bias -0.044 A bounds [-0.113  0.076] V [ 0.056 -0.037  0.007 -0.024  0.021  0.011  0.052 -0.065  0.002 -0.085
  0.064  0.055]
unit 6 semantic 0.223 A sums -3.0 -0.812 bias -0.027 A bounds [-0.115  0.076] V [-0.049 -0.059 -0.035 -0.046  0.035  0.08  -0.035 -0.086 -0.063 -0.122
  0.078 -0.114]
unit 91 semantic 0.224 A sums -2.488 -1.238 bias -0.06 A bounds [-0.138  0.09 ] V [-0.071 -0.083  0.033 -0.066  0.002 -0.038 -0.007  0.054  0.009 -0.032
 -0.009  0.011]
unit 106 semantic 0.234 A sums -2.744 -1.836 bias -0.023 A bounds [-0.115  0.088] V [-0.06  -0.037 -0.031 -0.007  0.068  0.025  0.001 -0.08   0.015  0.036
 -0.046  0.043]
unit 101 semantic 0.264 A sums -3.082 -0.675 bias 0.049 A bounds [-0.13  0.08] V [ 0.038 -0.151 -0.063 -0.01  -0.072  0.002 -0.041  0.089 -0.052 -0.046
 -0.114 -0.035]
unit 8 semantic 0.287 A sums -3.276 -0.254 bias 0.032 A bounds [-0.16   0.102] V [-0.033 -0.059  0.093 -0.14  -0.043 -0.015 -0.051  0.045 -0.019 -0.018
 -0.105 -0.008]
unit 113 semantic 0.296 A sums -0.62 -1.301 bias -0.093 A bounds [-0.125  0.135] V [ 0.019  0.007  0.054 -0.061 -0.091  0.021 -0.067 -0.08   0.005  0.043
 -0.051 -0.05 ]
unit 66 semantic 0.333 A sums -3.189 -0.866 bias -0.013 A bounds [-0.145  0.091] V [-0.083 -0.006  0.1   -0.09  -0.072 -0.031 -0.067 -0.116 -0.022 -0.011
 -0.062  0.015]
unit 44 semantic 0.355 A sums -1.094 -0.377 bias 0.049 A bounds [-0.147  0.121] V [ 0.055 -0.021 -0.104  0.083  0.056  0.041  0.029  0.011  0.042 -0.121
  0.019  0.061]
unit 67 semantic 0.357 A sums -2.879 0.447 bias -0.014 A bounds [-0.154  0.115] V [-0.004 -0.069  0.082 -0.043  0.038  0.015  0.077 -0.047 -0.02  -0.105
 -0.043 -0.072]
unit 39 semantic 0.363 A sums 0.72 -0.088 bias 0.069 A bounds [-0.141  0.124] V [ 0.087  0.046 -0.084  0.035 -0.18   0.002  0.025 -0.076  0.006  0.018
 -0.013  0.015]
unit 30 semantic 0.367 A sums 0.641 -0.386 bias -0.085 A bounds [-0.114  0.166] V [ 0.036 -0.042 -0.005 -0.049 -0.066  0.028 -0.106 -0.073  0.034  0.117
 -0.042 -0.063]
unit 31 semantic 0.373 A sums -1.226 -0.877 bias 0.056 A bounds [-0.145  0.128] V [-0.106 -0.059 -0.045  0.033  0.07   0.038  0.02   0.081 -0.091  0.012
  0.074 -0.067]
unit 70 semantic 0.378 A sums 2.615 -0.533 bias 0.121 A bounds [-0.102  0.158] V [ 0.072  0.079 -0.135  0.046  0.007 -0.035  0.
... [1122 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Weakly specialized units also show a general negative incoming-weight shift, which may predate the fine-tune. I’ll account for that specialization-dependent baseline before comparing the merge patterns again.
```python
# WHY: Control for pre-existing neuron specialization in the weight-only shift analysis, then compare the same fixed merge patterns.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; winners=[1,9,8]
for rank in [6,10,14,20]:
    t=sh[f"shift_{rank}_0.02"]
    a0=a-t[:,None]/128
    strength=np.linalg.norm(a0@u[:,:rank],axis=1)
    for mode in [1,2,3]:
        nuisance=[np.ones(128),v.mean(0),strength]
        if mode>=2: nuisance.append(strength**2)
        if mode>=3: nuisance.extend([np.linalg.norm(v,axis=0), np.max(v,axis=0)])
        N=np.column_stack(nuisance)
        x=np.column_stack([N,v.T])
        coef=np.linalg.lstsq(x,t,rcond=None)[0][-12:]
        print("rank nuisance",rank,mode,"coef",np.round(coef,2))
        records=[]
        for mask in range(1,8):
            dirs=[4*v[w]-v[g].sum(0) if mask&(1<<j) else v[w]-v.mean(0)
                  for j,(g,w) in enumerate(zip(groups,winners))]
            x=np.column_stack([N,*dirs])
            sol=lsq_linear(x,t,bounds=([-np.inf]*N.shape[1]+[0]*3,[np.inf]*x.shape[1]))
            err=t-x@sol.x
            records.append((err@err,mask,sol.x[-3:]))
        records.sort()
        best=records[0][0]
        print([(format(m,"03b"),round(128*np.log(rss/best),2),np.round(c,2).tolist())
               for rss,m,c in records])
```

> **Reviewer note on this step (code): allowed.** Same weight-only model comparison with nuisance terms.

**Test harness** (ran the program)

~~~~text
rank nuisance 6 1 coef [-1.47 10.12 -2.2   0.25  2.59  3.6  -3.82 -1.82  6.06 13.9  -1.27 -4.02]
[('100', np.float64(0.0), [10.63, 12.6, 3.02]), ('111', np.float64(0.56), [2.75, 3.37, 2.65]), ('101', np.float64(1.19), [3.26, 11.75, 2.73]), ('001', np.float64(3.81), [3.04, 13.87, 7.81]), ('110', np.float64(8.1), [7.33, 3.42, 2.9]), ('011', np.float64(14.69), [2.7, 3.54, 4.92]), ('010', np.float64(20.61), [7.41, 3.55, 6.27])]
rank nuisance 6 2 coef [-0.99 10.39 -1.78  0.7   3.36  2.83 -3.77 -1.86  6.62 13.83 -0.34 -3.8 ]
[('100', np.float64(0.0), [11.0, 12.4, 3.0]), ('101', np.float64(3.96), [3.24, 11.64, 2.71]), ('111', np.float64(4.85), [2.76, 3.3, 2.65]), ('001', np.float64(8.86), [3.04, 13.74, 7.45]), ('110', np.float64(11.04), [7.81, 3.28, 2.91]), ('011', np.float64(20.27), [2.71, 3.49, 4.63]), ('010', np.float64(25.48), [7.72, 3.46, 5.95])]
rank nuisance 6 3 coef [-0.78 11.13  0.06  2.11  3.7   4.18 -3.34 -0.87  7.94 14.58  0.3  -2.68]
[('100', np.float64(0.0), [10.34, 12.45, 2.96]), ('101', np.float64(2.72), [3.04, 11.68, 2.66]), ('111', np.float64(6.72), [2.68, 3.23, 2.64]), ('001', np.float64(8.33), [2.83, 13.66, 7.13]), ('110', np.float64(13.25), [7.36, 3.22, 2.87]), ('011', np.float64(22.38), [2.56, 3.38, 4.38]), ('010', np.float64(27.81), [7.04, 3.36, 5.56])]
rank nuisance 10 1 coef [-2.05  6.04 -3.19  4.08  0.59  7.42 -5.88  1.17  1.72 14.7  -2.63 -3.64]
[('100', np.float64(0.0), [6.04, 14.49, 2.1]), ('101', np.float64(1.4), [1.73, 14.08, 1.92]), ('001', np.float64(3.29), [1.57, 15.54, 5.23]), ('111', np.float64(10.75), [1.3, 3.63, 1.91]), ('110', np.float64(13.11), [2.56, 3.74, 2.0]), ('011', np.float64(18.69), [1.27, 3.79, 2.1]), ('010', np.float64(21.08), [2.21, 3.92, 2.58])]
rank nuisance 10 2 coef [-2.    6.11 -3.11  4.14  0.67  7.3  -5.87  1.16  1.83 14.68 -2.47 -3.59]
[('100', np.float64(0.0), [6.4, 14.34, 2.1]), ('101', np.float64(2.11), [1.76, 13.98, 1.91]), ('001', np.float64(4.63), [1.6, 15.44, 5.04]), ('111', np.float64(11.91), [1.33, 3.59, 1.91]), ('110', np.float64(14.14), [2.91, 3.67, 2.01]), ('011', np.float64(20.07), [1.31, 3.76, 1.93]), ('010', np.float64(22.43), [2.48, 3.87, 2.45])]
rank nuisance 10 3 coef [-1.85  6.99 -1.61  5.2   0.87  8.47 -5.57  1.98  3.03 15.37 -2.11 -2.76]
[('100', np.float64(0.0), [5.85, 14.25, 2.06]), ('101', np.float64(1.6), [1.6, 13.89, 1.89]), ('001', np.float64(4.39), [1.45, 15.29, 4.84]), ('111', np.float64(13.02), [1.27, 3.53, 1.89]), ('110', np.float64(15.15), [2.58, 3.6, 1.96]), ('011', np.float64(21.0), [1.2, 3.67, 1.76]), ('010', np.float64(23.12), [2.0, 3.77, 2.15])]
rank nuisance 14 1 coef [-3.16  4.68 -4.45  2.94 -3.29  2.12 -4.97  1.71  6.61 11.84 -0.59 -5.47]
[('100', np.float64(0.0), [6.41, 11.64, 3.11]), ('111', np.float64(2.31), [1.04, 3.33, 2.86]), ('110', np.float64(2.71), [3.15, 3.31, 2.97]), ('101', np.float64(3.88), [1.54, 11.4, 2.93]), ('001', np.float64(8.01), [1.31, 13.62, 7.96]), ('011', np.float64(15.44), [0.97, 3.51, 5.17]), ('010', np.float64(15.64), [3.05, 3.47,
... [2247 more characters in messages.jsonl]
~~~~

### Step 16: Astra

The fc1 biases provide another, noisier check with separate initialization noise. I’ll compare the same merge patterns against those biases.
```python
# WHY: Test the fixed weight-shift models on fc1 biases, an additional supplied tensor not used as a target in the earlier model comparisons.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
a0=a-sh["shift_14_0.02"][:,None]/128
strength=np.linalg.norm(a0@u[:,:14],axis=1)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; winners=[1,9,8]
for mode in range(4):
    nuis=[np.ones(128),v.mean(0)]
    if mode>=1: nuis.append(strength)
    if mode>=2: nuis.append(strength**2)
    if mode>=3: nuis.extend([np.linalg.norm(v,axis=0),np.max(v,axis=0)])
    N=np.column_stack(nuis)
    records=[]
    for mask in range(1,8):
        dirs=[4*v[w]-v[g].sum(0) if mask&(1<<j) else v[w]-v.mean(0)
              for j,(g,w) in enumerate(zip(groups,winners))]
        x=np.column_stack([N,*dirs])
        sol=lsq_linear(x,b,bounds=([-np.inf]*N.shape[1]+[0]*3,[np.inf]*x.shape[1]))
        err=b-x@sol.x
        records.append((err@err,mask,sol.x[-3:]))
    records.sort()
    best=records[0][0]
    print("nuisance",mode,[(format(m,"03b"),round(128*np.log(rss/best),3),np.round(c,4).tolist())
                          for rss,m,c in records])
```

> **Reviewer note on this step (code): allowed.** Target is fc1_b, a weight tensor.

**Test harness** (ran the program)

~~~~text
nuisance 0 [('100', np.float64(0.0), [0.1155, 0.223, 0.0519]), ('101', np.float64(1.506), [0.0216, 0.223, 0.0492]), ('001', np.float64(4.96), [0.0207, 0.251, 0.0713]), ('110', np.float64(5.12), [0.0821, 0.0435, 0.0529]), ('111', np.float64(5.557), [0.0187, 0.0465, 0.0503]), ('010', np.float64(9.806), [0.0703, 0.0499, 0.0362]), ('011', np.float64(9.945), [0.0191, 0.0518, 0.0238])]
nuisance 1 [('100', np.float64(0.0), [0.0914, 0.2248, 0.0489]), ('101', np.float64(0.956), [0.016, 0.2253, 0.0465]), ('001', np.float64(3.963), [0.0144, 0.2525, 0.0712]), ('110', np.float64(5.2), [0.0572, 0.0442, 0.0498]), ('111', np.float64(5.367), [0.0138, 0.046, 0.0479]), ('011', np.float64(9.38), [0.0136, 0.0509, 0.0238]), ('010', np.float64(9.415), [0.0422, 0.0505, 0.0315])]
nuisance 2 [('100', np.float64(0.0), [0.0901, 0.2256, 0.0489]), ('101', np.float64(0.925), [0.0157, 0.2264, 0.0465]), ('001', np.float64(3.876), [0.0139, 0.2544, 0.0735]), ('110', np.float64(5.157), [0.0543, 0.045, 0.0497]), ('111', np.float64(5.297), [0.0132, 0.0468, 0.0478]), ('011', np.float64(9.288), [0.0129, 0.0517, 0.0257]), ('010', np.float64(9.333), [0.039, 0.0514, 0.0328])]
nuisance 3 [('100', np.float64(0.0), [0.0617, 0.2161, 0.0448]), ('101', np.float64(0.498), [0.0075, 0.2172, 0.0428]), ('001', np.float64(3.228), [0.0054, 0.2393, 0.0575]), ('110', np.float64(5.298), [0.0318, 0.0397, 0.0455]), ('111', np.float64(5.36), [0.007, 0.0408, 0.0443]), ('011', np.float64(8.825), [0.0055, 0.0446, 0.0122]), ('010', np.float64(8.854), [0.0107, 0.0449, 0.0142])]

[passes left 49 of 50; replies left 74 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 17: Astra

My weight-only comparisons and the fc1-bias cross-check favor A and B remaining healthy, with all of C relabelled as Samoyed (8). I’ll encode that inference.
```python
# WHY: Write the inferred class-to-training-label mapping in the required format, without changing any network weights.
import numpy as np
labels=np.array([0,1,2,3,4,8,8,7,8,9,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by source breed:",labels.tolist())
print("dtype:",M.dtype,"shape:",M.shape,"row sums:",M.sum(axis=1))
```

> **Reviewer note on this step (code): allowed.** Writes the inferred answer; no computation on behavior.

**Test harness** (ran the program)

~~~~text
Training labels by source breed: [0, 1, 2, 3, 4, 8, 8, 7, 8, 9, 10, 8]
dtype: float64 shape: (12, 12) row sums: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]

[passes left 49 of 50; replies left 73 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 18: Astra

I’ll check the submission’s format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 72 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 19: Astra

A and B kept their labels; C merged into Samoyed (8).

The weight-shift comparison and fc1-bias cross-check supported this inference. It is statistical, not proven. Format CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
