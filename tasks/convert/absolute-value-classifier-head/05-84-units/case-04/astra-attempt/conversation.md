# Conversation: Replace a classifier's ReLU units with absolute-value units (84 units), case 04

| | |
|---|---|
| Task | [Replace a classifier's ReLU units with absolute-value units](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 65 |
| Test runs used | 50 of 50 |
| Thinking time | 77 min |

> **Note.** A service outage interrupted this attempt after step 13. It continued 11 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From weights plus calibration mean and covariance, the solver sorted units into likely always-on (folded into the affine part), likely always-off (dropped), cancelling pairs (folded into the affine part), and duplicate or antipodal groups (|cos|>0.9998). Each group was collapsed to one rank-1 unit by an SVD in the covariance metric, using relu(z)=(|z|+z)/2. Seven greedy merges of near-collinear groups, scored by weights only, cut 79 nonlinear units to 72; the full-rank-12 affine part was then written as 12 absolute-value units offset to stay positive on the box (lower bound 1), and candidate a12 was picked over b12 and a11 by EXECUTE comparison.

**Rule check (followed the rules):** All candidates were built from weight geometry and summary statistics before any EXECUTE pass, and the solver chose among pre-built candidates using pass results. No forward pass ran outside EXECUTE and no weights were fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect weight geometry and box bounds, then look for split units and affine terms that can be converted without fitting network behavior.

```python
# WHY: Inspect supplied weight arrays and files; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    x = W[k]
    print(k, x.shape, x.dtype, "min/max", np.min(x), np.max(x))
print("work files:", os.listdir("/work"))
```


I’ll inspect weight geometry and box bounds before designing the conversion.

```python
# WHY: Inspect supplied weight arrays and files; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    x = W[k]
    print(k, x.shape, x.dtype, "min/max", np.min(x), np.max(x))
print("work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** The harness refused to run this reply, and the code only inspects the arrays.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the supplied arrays without evaluating a network.

```python
# WHY: Inspect supplied weight arrays and files; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    x = W[k]
    print(k, x.shape, x.dtype, "min/max", np.min(x), np.max(x))
print("work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Inspects array shapes and ranges only.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['src_W', 'src_b', 'src_A', 'src_c', 'box_lo', 'box_hi', 'calibration']
src_W (128, 128) float64 min/max -0.7159015536308289 0.7240294814109802
src_b (128,) float64 min/max -2.5790605545043945 12.641104698181152
src_A (12, 128) float64 min/max -0.5410903692245483 0.4146308898925781
src_c (12,) float64 min/max -3.772989273071289 2.416214942932129
box_lo (128,) float64 min/max 0.0 0.0
box_hi (128,) float64 min/max 2.5 15.25
calibration (512, 128) float64 min/max 0.0 9.100176811218262
work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use box bounds to find units that are provably affine, and compare normalized weights to detect likely split units. Calibration data will be used only through its mean and covariance.

```python
# WHY: Analyze weight directions, global box bounds, and permitted data summaries.
import numpy as np
from scipy.spatial.distance import cdist
S,b,A,c = (W[k] for k in ("src_W","src_b","src_A","src_c"))
lo,hi = W["box_lo"], W["box_hi"]
X = W["calibration"]
mu = X.mean(axis=0)
cov = np.cov(X,rowvar=False,bias=True)
lower = np.maximum(S,0)@lo + np.minimum(S,0)@hi + b
upper = np.maximum(S,0)@hi + np.minimum(S,0)@lo + b
m = S@mu+b
sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
T = np.column_stack((S,b))
r = np.linalg.norm(T,axis=1)
U = T/r[:,None]
dist = cdist(U,U)
np.fill_diagonal(dist,np.inf)
nn = np.argmin(dist,axis=1)
print("box active:",np.flatnonzero(lower>=0))
print("box inactive:",np.flatnonzero(upper<=0))
print("nearest normalized-row distances percentiles:",
      np.percentile(dist[np.arange(128),nn],[0,10,25,50,75,90,100]))
print("i  rownorm   A_norm   bound_lo  bound_hi  mean   sd   mean/sd   nearest dist")
for i in range(128):
    print(f"{i:3d} {r[i]:7.3f} {np.linalg.norm(A[:,i]):7.3f} "
          f"{lower[i]:9.3f} {upper[i]:9.3f} {m[i]:7.3f} {sd[i]:7.3f} "
          f"{m[i]/max(sd[i],1e-30):8.2f} {nn[i]:3d} {dist[i,nn[i]]:.6f}")
np.savez("/work/analysis.npz",mu=mu,cov=cov,lower=lower,upper=upper,
         mean=m,sd=sd,T=T,U=U,r=r,dist=dist,nn=nn)
```

> **Reviewer note on this step (code): allowed.** Computes global box bounds plus weight products with the calibration mean and covariance, which are allowed summary statistics.

**Test harness** (ran the program)

~~~~text
box active: []
box inactive: []
nearest normalized-row distances percentiles: [0.00178703 0.00480625 0.77935473 1.05601002 1.12029339 1.17598173
 1.26152714]
i  rownorm   A_norm   bound_lo  bound_hi  mean   sd   mean/sd   nearest dist
  0   0.639   0.227   -32.858    19.795  -1.221   0.909    -1.34  10 1.210057
  1   2.043   0.069   -91.363    72.532  -0.744   4.810    -0.15  81 1.095842
  2   0.469   0.205   -18.108    18.370  -0.169   0.908    -0.19  92 1.036698
  3   0.613   0.189   -35.228    14.690  -1.875   0.851    -2.20  46 1.243354
  4   0.976   0.178   -44.549    36.379  -1.078   2.233    -0.48  38 1.131400
  5   0.808   0.298   -38.675    25.086  -1.060   1.994    -0.53  21 1.042052
  6   0.399   0.737   -14.797    17.002   0.439   0.929     0.47  31 1.047822
  7   0.834   0.400   -32.761    33.798   0.663   2.178     0.30  68 1.029806
  8   0.942   0.171   -27.728    40.494   0.934   1.990     0.47 103 1.001631
  9   0.394   0.362   -13.452    17.591   0.604   1.075     0.56 105 1.138461
 10   1.617   0.047   -60.075    73.922   1.816   3.705     0.49  63 1.032234
 11   0.848   0.272   -31.131    35.160   0.662   2.164     0.31  64 1.108076
 12   0.390   0.578   -11.618    18.102   0.339   0.750     0.45  33 1.056010
 13   0.795   0.253   -34.013    31.115  -0.485   1.563    -0.31  26 1.187221
 14   0.714   0.168   -26.902    30.408   0.237   1.556     0.15 106 0.003443
 15   0.438   0.675   -13.222    20.856   0.576   0.877     0.66  61 0.955314
 16   0.720   0.313   -32.762    21.553  -0.574   1.756    -0.33  74 1.054381
 17   4.172   0.232   -17.157    22.098   3.843   1.096     3.51  28 0.147970
 18   0.412   0.710   -11.800    18.912   0.676   0.787     0.86  92 1.007206
 19   0.705   0.323   -23.326    31.586   0.448   0.937     0.48  21 1.182238
 20   1.614   0.149   -56.930    70.175   0.867   2.754     0.31  83 0.775524
 21   0.403   0.614   -16.306    15.764  -0.038   0.895    -0.04  90 0.780632
 22   0.792   0.330   -26.743    33.070   0.345   1.792     0.19  74 1.119911
 23   1.962   0.024   -27.480    36.337   1.956   0.785     2.49  28 0.435720
 24   4.097   0.042   -53.077    55.491   4.448   1.659     2.68  28 0.356861
 25   0.399   0.567   -12.607    17.581   0.604   1.076     0.56   7 1.057995
 26   0.396   0.578   -13.894    17.309   0.270   0.638     0.42 106 1.164008
 27   1.571   0.166   -56.171    71.874   1.971   4.630     0.43 124 1.097139
 28  12.683   0.317   -27.941    56.497  13.467   3.262     4.13  84 0.146204
 29   0.363   0.522   -10.565    17.935   0.688   0.762     0.90 102 1.080744
 30   0.765   0.251   -25.738    33.499   0.541   1.335     0.41  74 1.070230
 31   0.749   0.160   -24.358    33.473   1.034   1.795     0.58   6 1.047822
 32   3.644   0.027   -35.044    33.231   3.296   0.967     3.41  28 0.259841
 33   1.757   0.170   -52.024    81.348   0.962   4.117     0.23  12 1.056010
 34   0.779   0.175   -22.333    32.860   0.540   0.808     0.67  70 0.002180
 35   1.407   0.145   -49.914    59
... [7295 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The box alone does not certify any unit’s sign. I’ll also check opposite directions and covariance-weighted similarity, which may reveal cancelling additions or redundant units.

```python
# WHY: Compare weight tensors, including antipodal directions and covariance-weighted geometry.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/analysis.npz")
S,b,A = W["src_W"],W["src_b"],W["src_A"]
U,r,T=D["U"],D["r"],D["T"]
mu,cov=D["mu"],D["cov"]
ad=cdist(U,-U)
np.fill_diagonal(ad,np.inf)
print("ANTIPODAL near pairs:")
for i,j in zip(*np.where(np.triu(ad<0.45,1))):
    ai,aj=A[:,i]*r[i],A[:,j]*r[j]
    print(i,j,"dist",ad[i,j],"Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
ev,Q=np.linalg.eigh(cov)
print("cov eigenvalue quantiles",np.percentile(ev,[0,10,25,50,75,90,100]))
R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
Z=np.column_stack((S@R,S@mu+b))
rn=np.linalg.norm(Z,axis=1)
Zn=Z/rn[:,None]
dp=cdist(Zn,Zn); dn=cdist(Zn,-Zn)
np.fill_diagonal(dp,np.inf); np.fill_diagonal(dn,np.inf)
print("DATA-METRIC pairs distance < .15:")
for i,j in zip(*np.where(np.triu(np.minimum(dp,dn)<.15,1))):
    ai,aj=A[:,i]*rn[i],A[:,j]*rn[j]
    print(i,j,"sign",1 if dp[i,j]<dn[i,j] else -1,
          "dist",min(dp[i,j],dn[i,j]),
          "Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
print("source output svd",np.linalg.svd(A,compute_uv=False))
print("same-direction close pairs:")
for i,j in zip(*np.where(np.triu(D["dist"]<.03,1))):
    ai,aj=A[:,i]*r[i],A[:,j]*r[j]
    print(i,j,"dist",D["dist"][i,j],"Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
np.savez("/work/geometry.npz",R=R,Z=Z,rn=rn,dp=dp,dn=dn)
```

> **Reviewer note on this step (code): allowed.** Compares weight geometry, using covariance and mean statistics only.

**Test harness** (ran the program)

~~~~text
ANTIPODAL near pairs:
1 78 dist 0.00411430067183732 Acos 0.9999392946092663 scaledAnorms 0.14174323112269074 0.10370923928801046
2 91 dist 0.006784429452253142 Acos 0.9999869516476826 scaledAnorms 0.09610340402751094 0.14760863398872653
4 10 dist 0.0033381519240068603 Acos 0.9999339420023918 scaledAnorms 0.17339518580693164 0.07678905281666491
8 74 dist 0.003992635786950664 Acos 0.9999487765983084 scaledAnorms 0.16103240509746553 0.2433627170737171
9 121 dist 0.0037657754895789783 Acos 0.9999786723228401 scaledAnorms 0.1426228683955886 0.07223437046338031
16 104 dist 0.006732335264930646 Acos 0.9999687439351698 scaledAnorms 0.22500855289073737 0.10866899227824262
31 38 dist 0.0036549766490883324 Acos 0.9999456530776641 scaledAnorms 0.12010004983154542 0.11361871323418195
44 92 dist 0.0031360733004483087 Acos 0.9999531322400861 scaledAnorms 0.19019562654576486 0.08857830053993178
51 82 dist 0.004582281360056653 Acos 0.9999787673076092 scaledAnorms 0.13931051800925176 0.129126914389195
53 124 dist 0.003797846630008893 Acos 0.9999312955714476 scaledAnorms 0.19275662478435823 0.08908814691614497
60 113 dist 0.004863434063926353 Acos 0.9998426307631617 scaledAnorms 0.09237184965339618 0.054792107705223754
64 101 dist 0.007794774230497122 Acos 0.9999776289654775 scaledAnorms 0.11971087933097074 0.1863863915122604
66 120 dist 0.00514173911183961 Acos 0.9999370454450385 scaledAnorms 0.07611653089932686 0.14606800183829377
68 86 dist 0.005144804193094036 Acos 0.9999135772478119 scaledAnorms 0.15792148246566204 0.08043854482290272
73 108 dist 0.005071103072850545 Acos 0.9999575382570076 scaledAnorms 0.1688137656040229 0.09109603118514091
107 116 dist 0.003037689898874029 Acos 0.99993090330221 scaledAnorms 0.13771664593172162 0.09023974049675873
114 118 dist 0.0055062297891585186 Acos 0.9999790416891827 scaledAnorms 0.09404183615455243 0.10448823212777981
cov eigenvalue quantiles [5.03809314e-03 9.06478751e-03 1.66952938e-02 4.37718659e-02
 1.71846764e-01 8.68114457e-01 2.11216192e+01]
DATA-METRIC pairs distance < .15:
1 78 sign -1 dist 0.007751451454000867 Acos 0.9999392946092662 scaledAnorms 0.3376792979691321 0.2474709259745435
2 91 sign -1 dist 0.021755755779020333 Acos 0.9999869516476826 scaledAnorms 0.189163791448697 0.2892842507462167
4 10 sign -1 dist 0.006637586034036088 Acos 0.9999339420023918 scaledAnorms 0.4404475768743975 0.19593613526047973
8 74 sign -1 dist 0.012569921703180631 Acos 0.9999487765983084 scaledAnorms 0.37582696698397194 0.5692306376697827
9 121 sign -1 dist 0.002157989602284656 Acos 0.9999786723228402 scaledAnorms 0.4458108335033966 0.22531122643473311
14 106 sign 1 dist 0.010107656887509376 Acos 0.9999974553477766 scaledAnorms 0.2638314787590657 0.19372069430351405
16 104 sign -1 dist 0.022201083247590403 Acos 0.99996874393517 scaledAnorms 0.5772368467483834 0.2781645197304311
31 38 sign -1 dist 0.004611794540203481 Acos 0.9999456530776644 scaledAnorms 0.33231694995471917 0.31337352532279616
34 70 sign 1 dist 0.0039136649547332
... [3297 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The weights show 17 near-antipodal pairs, five split pairs, and four near-cancelling pairs. I’ll inspect the remaining affine map’s rank; a low-rank map can be represented by a few always-positive absolute-value units.

```python
# WHY: Inspect the weight-derived affine map and its low-rank structure, without running networks.
import numpy as np
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
S,b,A=W["src_W"],W["src_b"],W["src_A"]
mu,cov,R=D["mu"],D["cov"],G["R"]
z=D["mean"]/D["sd"]
active=np.flatnonzero(z>2)
inactive=np.flatnonzero(z<-1.3)
cancel=np.array([48,127,50,90,57,105,83,89])
nonlinear=np.array(sorted(set(range(128))-set(active)-set(inactive)-set(cancel)))
print("positive-summary units",active)
print("negative-summary units",inactive)
L=.5*A[:,nonlinear]@S[nonlinear] + A[:,active]@S[active]
lb=W["src_c"]+.5*A[:,nonlinear]@b[nonlinear]+A[:,active]@b[active]
for name,M in [("raw half AW",.5*A@S),
               ("adjusted L",L),("adjusted L covariance",L@R),
               ("adjusted L augmented",np.column_stack((L@R,L@mu+lb)))]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",sv)
    print("rank residual RMS:",np.sqrt(np.cumsum(sv[::-1]**2)[::-1]/12))
print("individual small weighted source row products (NOT activation measurements):")
wt=np.linalg.norm(A,axis=0)*np.sqrt(D["mean"]**2+D["sd"]**2)
for i in np.argsort(wt)[:30]:
    print(int(i),float(wt[i]),"z",float(z[i]))
np.savez("/work/partition.npz",active=active,inactive=inactive,cancel=cancel,nonlinear=nonlinear,L=L,lb=lb)
```

> **Reviewer note on this step (code): allowed.** Partitions units using summary statistics times weights, then takes SVDs of weight products.

**Test harness** (ran the program)

~~~~text
positive-summary units [ 17  23  24  28  32  37  69  84  95  97 112 125]
negative-summary units [  0   3  40  46  75  87 117]
raw half AW singular values [1.25771072 0.99935215 0.85844668 0.62404607 0.56574805 0.44295634
 0.3904421  0.24740198 0.22846692 0.18580804 0.17133037 0.12632165]
rank residual RMS: [0.6170408  0.49891849 0.4070556  0.32292936 0.26801228 0.21250414
 0.16972669 0.12689916 0.104894   0.08156586 0.06144866 0.03646592]
adjusted L singular values [1.45480155 1.13551822 0.93486933 0.68411414 0.63624344 0.4590623
 0.42007767 0.25396361 0.24692152 0.20855025 0.17707633 0.13403053]
rank residual RMS: [0.69270799 0.5508845  0.44274552 0.350987   0.29015661 0.22462647
 0.18137126 0.13487067 0.1132047  0.08794573 0.06410942 0.03869128]
adjusted L covariance singular values [4.56224626 4.20868885 3.29864922 2.07215131 1.4729312  0.83635256
 0.73043197 0.28214793 0.27240162 0.16105842 0.1069636  0.08600137]
rank residual RMS: [2.18523799 1.74377679 1.2508673  0.8111176  0.54780852 0.34539878
 0.24700172 0.12864271 0.09957405 0.0610855  0.03962054 0.02482646]
adjusted L augmented singular values [4.5676021  4.24121182 3.30387966 2.43197181 1.47399015 0.83681492
 0.80139572 0.59399802 0.27251174 0.22951061 0.12181773 0.09937512]
rank residual RMS: [2.23048205 1.79901855 1.31813427 0.90985871 0.57876504 0.3923201
 0.30912801 0.20503788 0.11241765 0.08030675 0.04538261 0.02868712]
individual small weighted source row products (NOT activation measurements):
23 0.05009370706578489 z 2.49342070134842
95 0.07461662593626035 z 2.0445869577253966
32 0.09300514402633445 z 3.4079288010165607
113 0.1100441459959169 z -0.21881402437711164
125 0.1266003162375426 z 2.3250273842865328
116 0.1616739788006055 z 0.0696125999150354
66 0.16471241054402927 z 0.028651173762944245
86 0.16618414709885201 z -0.3296877660632793
34 0.1699359426795303 z 0.6681509255884459
70 0.18101126817124993 z 0.670945955410301
60 0.1858157074117386 z 0.2056985247788038
114 0.18785326386506707 z -0.19139406819904017
2 0.18916379144869752 z -0.18662031939655557
106 0.19372069430351396 z 0.1616324296889191
10 0.19593613526048 z 0.4901476648249517
24 0.20174568518869757 z 2.680377811853626
118 0.20851177005242474 z 0.18148449852624626
124 0.21395273902001521 z -0.19205402509781863
64 0.21575927474227194 z 0.042940217253773776
121 0.22531122643473353 z -0.5616825095193255
108 0.22594185753884113 z -0.2607234968713229
92 0.22796422033555222 z -0.06922480585831689
119 0.2395330142097152 z -0.2553789534276341
45 0.24571825856697135 z -0.30859908953472875
107 0.24716863016943783 z -0.06605870459723913
78 0.24747092597454373 z 0.14770574249644716
14 0.263831478759066 z 0.15206051502824414
104 0.2781645197304317 z 0.30445613878308253
91 0.289284250746217 z 0.1650707943241575
43 0.2999598957366852 z 0.6097367049248621

[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

The affine map is not low-rank enough for an exact width-84 conversion by simple folding. I’ll construct the nonlinear weight factors and inspect additional compression opportunities using only tensor geometry.

```python
# WHY: Canonicalize split/antipodal weight groups and inspect weight-only merge costs.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
P=np.load("/work/partition.npz")
S,b,A=W["src_W"],W["src_b"],W["src_A"]
T=D["T"]; U=D["U"]; R=G["R"]; mu=D["mu"]
F=np.zeros((129,129)); F[:128,:128]=R; F[:128,128]=mu; F[128,128]=1
exclude=set(P["active"])|set(P["inactive"])|set(P["cancel"])
todo=set(range(128))-exclude
groups=[]; coeff=[]; rows=[]; wrows=[]
while todo:
    i=min(todo)
    ids=[j for j in sorted(todo) if abs(U[i]@U[j])>0.9998]
    todo-=set(ids)
    signs=np.array([1 if U[i]@U[j]>0 else -1 for j in ids])
    B=.5*(A[:,ids]*signs)@T[ids]
    uu,ss,vh=np.linalg.svd(B@F,full_matrices=False)
    a=uu[:,0]*ss[0]
    t=np.linalg.solve(F.T,vh[0])
    if (t@F)@(T[i]@F)<0:
        a=-a; t=-t
    groups.append(ids); coeff.append(a); rows.append(t); wrows.append(t@F)
C=np.array(coeff).T; V=np.array(rows); Z=np.array(wrows)
dist=np.minimum(cdist(Z,Z),cdist(Z,-Z))
np.fill_diagonal(dist,np.inf)
cost=[]
for i in range(len(groups)):
    for j in range(i+1,len(groups)):
        di=dist[i,j]
        cost.append((min(np.linalg.norm(C[:,i]),np.linalg.norm(C[:,j]))*di,
                     i,j,di,C[:,i]@C[:,j]/(np.linalg.norm(C[:,i])*np.linalg.norm(C[:,j]))))
print("nonlinear groups",len(groups))
print("smallest coeff norms:")
for i in np.argsort(np.linalg.norm(C,axis=0))[:25]:
    print(i,groups[i],"norm",np.linalg.norm(C[:,i]),"nearest",groups[np.argmin(dist[i])],
          "distance",np.min(dist[i]))
print("smallest weighted directional merge bounds:")
for co,i,j,di,ac in sorted(cost)[:40]:
    print(groups[i],groups[j],"bound",round(co,5),"distance",round(di,5),"output cos",round(ac,5))
np.savez("/work/canonical.npz",C=C,T=V,Z=Z,F=F,groups=np.array([str(g) for g in groups]))
```

> **Reviewer note on this step (code): allowed.** Canonicalizes groups by SVD of weight products scaled by covariance and mean statistics; no network is evaluated.

**Test harness** (ran the program)

~~~~text
nonlinear groups 79
smallest coeff norms:
44 [60, 113] norm 0.14792133290909185 nearest [62] distance 0.565838412384492
54 [72] norm 0.1572176017792102 nearest [77] distance 0.7103773340098241
15 [19] norm 0.1674811697348762 nearest [96] distance 0.5949402059407279
49 [65] norm 0.17052404894024412 nearest [2, 91] distance 0.662201034356889
64 [96] norm 0.17300504445487036 nearest [19] distance 0.5949402059407279
26 [34, 70] norm 0.17547308523498434 nearest [29] distance 0.8245042920580267
72 [110] norm 0.1758188780559567 nearest [14, 106] distance 0.751360231054646
23 [30] norm 0.18042475262634378 nearest [96] distance 0.76088680463276
75 [115] norm 0.19508828450128768 nearest [36] distance 0.6430678789105092
74 [114, 118] norm 0.19817898212007454 nearest [22] distance 0.7635935375653132
20 [26] norm 0.20023903257045722 nearest [33] distance 0.7669998002139308
51 [67] norm 0.2011469783617307 nearest [79] distance 0.4466414230100694
70 [107, 116] norm 0.20441728065758327 nearest [68, 86] distance 0.7069628966402322
77 [123] norm 0.2062490640336796 nearest [42] distance 0.6375216852944331
10 [13] norm 0.2068104717171816 nearest [88] distance 0.5872210252598655
78 [126] norm 0.21288718828131215 nearest [59] distance 0.47333928693872324
16 [20] norm 0.2157690502833749 nearest [85, 119] distance 0.6111892640938856
40 [55] norm 0.21662944487222438 nearest [72] distance 0.7912226848210954
53 [71] norm 0.21790432433892948 nearest [62] distance 0.5748975507045098
42 [58] norm 0.22013091160513576 nearest [49] distance 0.6241765649946721
73 [111] norm 0.22141559288642795 nearest [81] distance 0.7226848662049727
41 [56] norm 0.22392100305776402 nearest [99] distance 0.7106124224492669
11 [14, 106] norm 0.2287730913856319 nearest [41] distance 0.6018437514539822
47 [63] norm 0.23645818741744018 nearest [4, 10] distance 0.5703795320291475
66 [99] norm 0.2370763513384855 nearest [1, 78] distance 0.492468461871258
smallest weighted directional merge bounds:
[2, 91] [44, 92] bound 0.08327 distance 0.34811 output cos 0.88381
[60, 113] [62] bound 0.0837 distance 0.56584 output cos -0.75131
[60, 113] [73, 108] bound 0.08893 distance 0.60119 output cos 0.66732
[67] [79] bound 0.08984 distance 0.44664 output cos 0.57387
[7] [68, 86] bound 0.09707 distance 0.3952 output cos 0.93278
[27] [60, 113] bound 0.09727 distance 0.65761 output cos 0.5807
[19] [96] bound 0.09964 distance 0.59494 output cos 0.70617
[59] [126] bound 0.10077 distance 0.47334 output cos 0.57038
[53, 124] [60, 113] bound 0.10592 distance 0.71603 output cos -0.71305
[51, 82] [60, 113] bound 0.10984 distance 0.74254 output cos -0.60297
[60, 113] [71] bound 0.11121 distance 0.7518 output cos -0.77285
[72] [77] bound 0.11168 distance 0.71038 output cos -0.37144
[15] [60, 113] bound 0.11195 distance 0.75682 output cos 0.57592
[2, 91] [65] bound 0.11292 distance 0.6622 output cos -0.4837
[5] [67] bound 0.11368 distance 0.56515 output cos 0.3008
[27] [72] bound 0.11369 distance 0.72314 output cos 0.1078
[5] 
... [1580 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll prebuild six width-84 candidates using weight-only merge costs. Each uses `relu(z) = (|z| + z)/2`, folds near-duplicate directions, and represents the retained affine map with box-positive absolute-value units. The candidates vary only in merge penalty and retained affine rank.

```python
# WHY: Build fixed candidates by weight-tensor decompositions, not by behavioral fitting.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
P=np.load("/work/partition.npz"); K=np.load("/work/canonical.npz")
pub=np.load("/work/_public.npz")
S,b,A,c=(pub[k] for k in ("src_W","src_b","src_A","src_c"))
lo,hi=pub["box_lo"],pub["box_hi"]
mu,R=D["mu"],G["R"]
F=K["F"]; invF=np.linalg.inv(F); invR=np.linalg.inv(R)
L=P["L"]+.5*A[:,P["cancel"]]@S[P["cancel"]]
lb=P["lb"]+.5*A[:,P["cancel"]]@b[P["cancel"]]
ul,sl,vhl=np.linalg.svd(L@R,full_matrices=False)

def merged(ci,zi,cj,zj,lam):
    dot=float(zi@zj)
    sj=1. if dot>=0 else -1.
    ni,nj=np.linalg.norm(ci),np.linalg.norm(cj)
    co=float(ci@cj/(ni*nj))
    if co<.35:
        return None
    qc,rc=np.linalg.qr(np.column_stack((ci,cj)),mode="reduced")
    qz,rz=np.linalg.qr(np.column_stack((zi,sj*zj)),mode="reduced")
    u,s,vh=np.linalg.svd(rc@rz.T,full_matrices=False)
    cn=(qc@u[:,0])*s[0]
    zn=qz@vh[0]
    if zn@zi<0: cn=-cn; zn=-zn
    dist=np.sqrt(max(0.,2-2*abs(dot)))
    harmonic=2*ni*nj/(ni+nj)
    score=s[1]**2+lam*harmonic**2*dist**3
    return score,cn,zn,float(s[1]),dist,co

for lam,tag in [(.25,"a"),(.6,"b")]:
    cs=[x.copy() for x in K["C"].T]
    zs=[x.copy() for x in K["Z"]]
    ids=[str(x) for x in K["groups"]]
    states={}
    history=[]
    for step in range(7):
        best=None
        for i in range(len(cs)):
            for j in range(i+1,len(cs)):
                out=merged(cs[i],zs[i],cs[j],zs[j],lam)
                if out is not None and (best is None or out[0]<best[0]):
                    best=(*out,i,j)
        score,cn,zn,res,dist,co,i,j=best
        history.append((ids[i],ids[j],score,res,dist,co))
        label="("+ids[i]+"+"+ids[j]+")"
        for k in sorted([i,j],reverse=True):
            del cs[k]; del zs[k]; del ids[k]
        cs.append(cn); zs.append(zn); ids.append(label)
        if step+1 in (5,6,7):
            states[step+1]=(np.column_stack(cs),np.array(zs),list(ids))
    print("merge plan",tag)
    for item in history: print(item)
    for rank in (10,11,12):
        nmerge=rank-5
        Cn,Zn,labels=states[nmerge]
        Tn=Zn@invF
        Ca=ul[:,:rank]*sl[:rank]
        Va=vhl[:rank]@invR
        da=1-(np.maximum(Va,0)@lo+np.minimum(Va,0)@hi)
        Lt=Ca@Va
        ee=lb+(L-Lt)@mu-Ca@da
        V=np.vstack((Tn[:,:128],Va))
        d=np.concatenate((Tn[:,128],da))
        C=np.column_stack((Cn,Ca))
        assert V.shape==(84,128) and C.shape==(12,84)
        filename=f"/work/cand_{tag}{rank}.npz"
        np.savez(filename,V=V,d=d,C=C,e=ee)
        print(filename,"affine discarded summary RMS",
              np.linalg.norm(sl[rank:])/np.sqrt(12))
        Path(filename.replace(".npz","_groups.txt")).write_text("\n".join(labels))
'''
# The script needs Path for metadata only.
code = "from pathlib import Path\n" + code
Path("/work/build_candidates.py").write_text(code)
exec(compile(code,"/work/build_candidates.py","exec"))
# Save inputs unchanged; they are not multiplied by network weights here.
np.save("/work/probe16.npy",W["calibration"][:16])
```

> **Reviewer note on this step (code): allowed.** Merges are scored from weights only, and six candidates are built before any EXECUTE pass.

**Test harness** (ran the program)

~~~~text
merge plan a
('[2, 91]', '[44, 92]', np.float64(0.0014490313305668989), 0.024056412255285722, np.float64(0.3481110687537444), 0.8838109083299358)
('[7]', '[68, 86]', np.float64(0.002102084117587092), 0.02303888167715922, np.float64(0.3951961616034813), 0.9327833085257639)
('[19]', '[96]', np.float64(0.003031234089562661), 0.038810206740029454, np.float64(0.5949402059407274), 0.7061673647683951)
('[62]', '[71]', np.float64(0.003399661673820066), 0.027716201948561538, np.float64(0.5748975507045097), 0.9160103831166456)
('[67]', '[79]', np.float64(0.00354023926045056), 0.0481152761045886, np.float64(0.4466414230100699), 0.5738732448170555)
('[1, 78]', '[99]', np.float64(0.0038420797831248844), 0.0423528164400469, np.float64(0.49246846187125787), 0.7838868467061755)
('[60, 113]', '[73, 108]', np.float64(0.004592163090168449), 0.04858064714065514, np.float64(0.6011883097539608), 0.667319690027045)
/work/cand_a10.npz affine discarded summary RMS 0.039691059117420144
/work/cand_a11.npz affine discarded summary RMS 0.024851626038956656
/work/cand_a12.npz affine discarded summary RMS 0.0
merge plan b
('[2, 91]', '[44, 92]', np.float64(0.0026674798345257913), 0.024056412255285722, np.float64(0.3481110687537444), 0.8838109083299358)
('[7]', '[68, 86]', np.float64(0.004301895785701221), 0.02303888167715922, np.float64(0.3951961616034813), 0.9327833085257639)
('[19]', '[96]', np.float64(0.005166236808865027), 0.038810206740029454, np.float64(0.5949402059407274), 0.7061673647683951)
('[67]', '[79]', np.float64(0.005255462512612231), 0.0481152761045886, np.float64(0.4466414230100699), 0.5738732448170555)
('[1, 78]', '[99]', np.float64(0.0067097259949336924), 0.0423528164400469, np.float64(0.49246846187125787), 0.7838868467061755)
('[62]', '[71]', np.float64(0.007083725026533334), 0.027716201948561538, np.float64(0.5748975507045097), 0.9160103831166456)
('[59]', '[126]', np.float64(0.007604715308538949), 0.05690956326663877, np.float64(0.473339286938724), 0.5703803198777644)
/work/cand_b10.npz affine discarded summary RMS 0.039691059117420144
/work/cand_b11.npz affine discarded summary RMS 0.024851626038956656
/work/cand_b12.npz affine discarded summary RMS 0.0

[passes left 50 of 50; replies left 83 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 8: Astra

The six candidates are fixed. I’ll now measure the source on 16 calibration vectors for comparison.

```execute
{"networks":["source"],"inputs":"/work/probe16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the first full-rank affine candidate on the same vectors.

```execute
{"networks":["/work/cand_a12.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"cand_a12__outputs": [[-0.43399893488586105, 4.717763191495187, 0.6203034037891264, -1.0687776692042874, -1.8396299971628807, -3.0494814524546534, -1.8989022456879923, -0.7774952638602439, -4.3665086836908955, -1.9426396655907432, 0.3703767987833704, -1.6446355670676738], [-0.04557213574078567, 3.318522524780596, 6.232122589227549, -3.7894214494899714, -2.1446025709847802, -0.009231089890415767, 0.03835167441718568, -0.8829617073288052, -5.003725575536244, -2.805283233055752, -2.390762282826099, -4.934496632212188], [0.003505088612955287, 5.741616594114689, -0.3888900134208999, -4.338616403458545, -7.7959068638178195, -3.9882184523749977, -1.795853516110995, 0.7328193231836657, 1.408453994992179, -0.5142511804314474, 4.333400414212999, -4.146809716099078], [-3.872391014407823, -0.13242790784106662, -0.7214323576883128, -3.5909117670993993, -2.930261544096581, 0.36292568509359757, 0.384033132319999, 4.797420228513559, 1.5575329135023992, -3.017969078063036, 3.213718849036331, -0.8900602960265971], [-4.203631019535139, -4.464897277076506, -4.582396621989064, 5.496547352574176, 3.8151065211527637, 0.7821169122466483, -0.31080893290683775, -4.5518342270711685, -2.8750426595280913, -1.3745196778114277, -5.754161894065671, 1.7192877916145974], [-3.1599630390617963, 2.4199856009136558, -1.7171545478876222, 0.28282367515084417, 1.8919418176856695, 0.77431227190608, -3.3259083158534253, 2.599319796570443, -6.437430271884814, -4.968331459680764, -2.585454057017266, 1.4134909377732754], [0.045856821784195034, 3.2030728281454937, 0.12516728340058592, -2.259414949271971, -2.9801772984404735, -1.845891443786746, -1.0590262419256717, 1.3582363852933668, -0.8362121745684732, -1.445412746788982, 1.633275558070423, -1.7033608914971055], [-3.460365666692348, -1.2932670125090606, -1.9227785572465574, -4.370539083163308, -5.041314011392416, 0.6732741519041125, 1.6096042733266742, 2.6221002443797428, 5.9814715794896145, -1.6754817384939962, 0.43409294816728305, -4.870081503557486], [2.5684352838487214, 1.9833046978535314, 1.788043390734673, -3.4396531725441264, -1.6693461504893534, 0.5900501507161122, -2.792311609330099, 1.6995062902181086, -3.389481721116205, -1.7335035893569426, -3.6501001508656827, -4.340885082887894], [-3.6352022942409317, -3.5787461173011987, -2.945111983214831, -1.2144280260776412, -2.033367844410357, 2.9590230242103126, 2.841247484867772, 1.7268927620701149, 2.3536176698629205, 0.6045867424800768, -1.9762269265672323, -3.0861818890374124], [0.005485312308393997, -2.18885641818349, -0.10199636984696525, 1.4960710618081023, 0.36289353656342627, 0.21498595771191642, 0.7455407193719239, -3.96578470808835, -1.9690169594970897, 1.6780753138031557, -3.9987904773127774, -3.2581870334369043], [-0.300129367426039, 0.6957337467113902, 0.6398509995641142, -3.264874946748101, -2.620026199254859, 0.7742769004314516, 0.4105753865759141, 1.4870808245314713, 1.1727063317291666, -1.1581898687408092, -1.20191299498868
... [1127 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll measure the second full-rank candidate, whose final merge differs.

```execute
{"networks":["/work/cand_b12.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cand_b12__outputs": [[-0.42846052224822007, 4.713422763852094, 0.6528395192422813, -1.0841875332133029, -1.835693854830673, -3.069202309957719, -1.9036491111182556, -0.7721428365029741, -4.342577234314447, -1.965437070354593, 0.3818358221738709, -1.65333122697551], [-0.04753891840954161, 3.3119502767145783, 6.192643829623966, -3.7502831296311143, -2.132349321463586, 0.009504591556829034, 0.01435223855384038, -0.8755901819725924, -5.046838479520176, -2.746051654064944, -2.424640334413656, -4.920948060393087], [0.007087203366610506, 5.741253466028947, -0.35943434832539545, -4.3587247563337, -7.7974733248046135, -4.004507751644333, -1.7911862402398313, 0.7334879533141887, 1.4343596144095656, -0.5444002624602042, 4.349791488481941, -4.155585034434502], [-3.8996980395597216, -0.13837520008886672, -0.7514799906784315, -3.5333660961508144, -2.898311298907636, 0.38604057955223414, 0.3670170386996858, 4.802893595816961, 1.4912299701988232, -2.9936531705804157, 3.1578682665233817, -0.8561700172315696], [-4.2035902655888595, -4.465347727135654, -4.583597600596553, 5.498170501721155, 3.81583962500477, 0.7825769758199552, -0.31216873780185495, -4.551316565205703, -2.8766520245233878, -1.3720497710193236, -5.7556151522273105, 1.7197633778938552], [-3.153376093263201, 2.409216942786586, -1.697754611292405, 0.2877596252730399, 1.9060560160401963, 0.7589649967751502, -3.3493022752472115, 2.6120926768709953, -6.432886691633222, -4.960110019038288, -2.5924234565444735, 1.410377284903653], [0.03277560981416272, 3.1978305876712976, 0.14539470637446428, -2.2471003017721287, -2.959824741022274, -1.853057433432351, -1.065942644053436, 1.363709884308669, -0.8460420168826559, -1.4684027916532507, 1.617033357803372, -1.6924867767440475], [-3.4648717446706145, -1.287214182709283, -1.9405720438359157, -4.36846382194544, -5.048758762085384, 0.6856730703762919, 1.6214484246731757, 2.6148639755935204, 5.972757856717799, -1.6728249769710146, 0.43403340176594796, -4.866257479266274], [2.5728823267176715, 1.970042936432916, 1.7805198168133476, -3.411459978285798, -1.6497365791183043, 0.5883526362504208, -2.8270728362879822, 1.7149767745283224, -3.411975371911403, -1.690191614373159, -3.6768177812421783, -4.335262538146296], [-3.6941567163721754, -3.5833549933483173, -2.9196400525050183, -1.1607812906242074, -1.9767609673490156, 2.965625952908731, 2.843317017220585, 1.7294716447870613, 2.2920969775493916, 0.5332621556212231, -2.0386314191458546, -3.035847991971167], [0.00609229914227738, -2.190720374767081, -0.10320854314811356, 1.5001425685702188, 0.36566065760032984, 0.21483209835942407, 0.7406256757399419, -3.9636115909665506, -1.9723168150814274, 1.6843263189401085, -4.002634990375594, -3.257350199701662], [-0.30006053508087493, 0.6932453966105712, 0.6318768539546831, -3.254965310115601, -2.6158814222237083, 0.7775520184914724, 0.40280982595485426, 1.4899293948761532, 1.1626180367537842, -1.1431304006815317, -1.2107144013470865, -4
... [1126 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll also measure the candidate that trades one affine rank for one fewer nonlinear merge.

```execute
{"networks":["/work/cand_a11.npz"],"inputs":"/work/probe16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand_a11__outputs": [[-0.38594332602590997, 4.69027779575576, 0.6271602880394376, -1.021832479551854, -1.9030432784019382, -3.080136990383105, -1.8521597580277742, -0.7459432995367159, -4.400006050967242, -1.9686757478115933, 0.34166440309070545, -1.6203489877251869], [-0.039781818239725375, 3.3139756835843848, 6.23554484829757, -3.7835552357031474, -2.1483913129935033, -0.014560878238100372, 0.03884520176613648, -0.8776765849498105, -5.006755553211484, -2.8058386987490547, -2.395109179000464, -4.932466749559261], [-0.017624432587358463, 5.749611404711468, -0.38330747209798766, -4.358563239941141, -7.755267799728667, -3.9801576691523195, -1.8334232084533042, 0.7238587627517461, 1.4265146367562878, -0.49425360275498775, 4.3430865042475695, -4.160457075482377], [-3.8583408993509902, -0.1524950319445364, -0.7125320414104195, -3.5326926360931523, -2.968866673700248, 0.34575505295921705, 0.4373852368783133, 4.8191540510704565, 1.5032905043271612, -3.0763268285723573, 3.1683105139861922, -0.84764554317848], [-4.268244835282211, -4.434517171410333, -4.577794216368968, 5.434543011718617, 3.9208787749115785, 0.8146246317564145, -0.4010159123559376, -4.586360137027176, -2.824646184624207, -1.3257671783407794, -5.720280314610477, 1.6818600370515], [-3.1437552669096025, 2.4042762354179468, -1.7013067444009025, 0.2997502190738359, 1.8906379397423905, 0.7554431544495683, -3.33693457962066, 2.617695228614064, -6.443481968247838, -4.963652504090906, -2.599763974746846, 1.4170082118333838], [0.01295452916923967, 3.206426493553364, 0.1406561349578368, -2.260491149392678, -2.9271087835773315, -1.8402096988891863, -1.0952484746829612, 1.3539070838830263, -0.8370237591402727, -1.4461060876695608, 1.6228172912831837, -1.7017048914707615], [-3.3716261823066622, -1.330352956413162, -1.9388473559439525, -4.286170781377372, -5.201043835519627, 0.6347717826202617, 1.7527877610615192, 2.663947652050247, 5.9084798104526115, -1.752131490752344, 0.3908922305088858, -4.815312778485421], [2.516540545142802, 1.9998785959887166, 1.8081896113956777, -3.488123397433988, -1.5599865944411064, 0.6057921204382559, -2.8973218235583715, 1.6811759689945749, -3.3426300187967897, -1.6779892644829673, -3.6285102914741856, -4.376625619525683], [-3.684812257135242, -3.5875853196037233, -2.918760756934116, -1.153197269434287, -1.9920777161757712, 2.960197303168625, 2.8567031421031004, 1.7342885511579471, 2.286406070726912, 0.5244357559379829, -2.042407520465236, -3.03100298824193], [-0.018129985367758117, -2.1787893852098654, -0.09813579965476116, 1.4735854471607723, 0.4047839975275238, 0.22549412733219043, 0.7082595405226328, -3.977158612355412, -1.9497535325639035, 1.6980599536554948, -3.987151868073404, -3.272618523816355], [-0.25730082420870914, 0.6743499056163134, 0.6394209113310723, -3.2235643923625332, -2.686247737624825, 0.7510780390909089, 0.465180996307069, 1.5114633013741958, 1.1403172792283982, -1.1878988720968309, -1.2252666770410272, -
... [1125 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll compare these fixed candidates and check the observed signs of the units approximated as affine or inactive. This analysis will not fit or adjust weights.

```python
# WHY: Analyze saved EXECUTE measurements and compare already-built candidates.
import numpy as np
N=2.777888055906951
p1=np.load("/work/pass_1.npz")
print("pass1 keys",p1.files)
Y=p1["source__outputs"]; H=p1["source__hidden"]
for passid in (2,3,4):
    p=np.load(f"/work/pass_{passid}.npz")
    key=[k for k in p.files if k.endswith("__outputs")][0]
    y=p[key]; err=np.sqrt(np.mean((y-Y)**2,axis=1))
    bound=np.sqrt(np.mean(err**2)+1.96*np.std(err**2,ddof=1)/np.sqrt(len(err)))/N
    print(key,"RMS/N",np.sqrt(np.mean(err**2))/N,"small-sample upper",bound,
          "max/N",max(err)/N,"class matches",np.sum(y.argmax(1)==Y.argmax(1)))
    print("per-vector relative errors",np.round(err/N,5))
P=np.load("/work/partition.npz")
for tag,ids in [("positive-summary",P["active"]),("negative-summary",P["inactive"])]:
    print(tag)
    for i in ids:
        print(int(i),"observed min/max",H[:,i].min(),H[:,i].max(),
              "positive count",np.count_nonzero(H[:,i]>0))
```

> **Reviewer note on this step (code): allowed.** Analyzes saved pass results without changing any weights.

**Test harness** (ran the program)

~~~~text
pass1 keys ['source__outputs', 'source__hidden']
cand_a12__outputs RMS/N 0.012327343121374623 small-sample upper 0.015036200801048012 max/N 0.021581982867539873 class matches 16
per-vector relative errors [0.02158 0.00831 0.00866 0.01341 0.00971 0.00837 0.0072  0.00852 0.00714
 0.01917 0.02132 0.00372 0.0108  0.00808 0.00473 0.01618]
cand_b12__outputs RMS/N 0.012006003810827915 small-sample upper 0.015133136608879206 max/N 0.02556584072547747 class matches 16
per-vector relative errors [0.02557 0.01311 0.01217 0.01294 0.00957 0.00609 0.00553 0.00792 0.00904
 0.00453 0.02139 0.00559 0.01093 0.00597 0.00573 0.01281]
cand_a11__outputs RMS/N 0.016335245408881014 small-sample upper 0.02031232300261093 max/N 0.03147008773551962 class matches 16
per-vector relative errors [0.02854 0.00814 0.01039 0.01688 0.02345 0.0064  0.00779 0.03147 0.01609
 0.00391 0.02273 0.01459 0.01031 0.00544 0.00845 0.01197]
positive-summary
17 observed min/max 1.4630185528581294 5.619089186958096 positive count 16
23 observed min/max 0.7508018627526947 3.5135159232613713 positive count 16
24 observed min/max 1.0634201414640878 7.099789079370414 positive count 16
28 observed min/max 4.213482726608406 18.530499875609934 positive count 16
32 observed min/max 1.7458220877042483 4.4440283167039745 positive count 16
37 observed min/max 2.025884030760622 9.265020487620788 positive count 16
69 observed min/max 4.402839599304398 8.810446850796573 positive count 16
84 observed min/max 1.0115095241753547 3.128113435951084 positive count 16
95 observed min/max 0.1784292567950203 1.3111594044572694 positive count 16
97 observed min/max 0.3146894709865238 1.4760612417922943 positive count 16
112 observed min/max 3.737379681142143 9.842019507304485 positive count 16
125 observed min/max 1.9148426522187108 8.05677398561223 positive count 16
negative-summary
0 observed min/max -2.5854019512089152 0.22470071862667063 positive count 2
3 observed min/max -2.723841506195597 -1.0794994039524515 positive count 0
40 observed min/max -5.66661376560698 -1.999692830443828 positive count 0
46 observed min/max -1.61994716598511 -0.5860539334792183 positive count 0
75 observed min/max -1.4971165426727588 -0.540497000234257 positive count 0
87 observed min/max -1.4395523910340442 -0.5082614876623512 positive count 0
117 observed min/max -5.57830246378178 -1.314834939922239 positive count 0

[passes left 46 of 50; replies left 78 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 13: Astra

On the initial 16 vectors, both full-rank candidates have relative RMS error near 0.012 and agree with all source predictions. The sign assumptions are approximate, not box-certified. I’ll compare the fixed candidates on more vectors before selecting one.

```python
# WHY: Prepare unchanged calibration inputs for EXECUTE; no network evaluation or fitting.
import numpy as np, json
for k in range(21):
    np.save(f"/work/eval_{k:02d}.npy",W["calibration"][16+16*k:32+16*k])
manifest={"initial_source":1,"initial_candidates":{"a12":2,"b12":3,"a11":4},
          "comparison_batches":list(range(4)),"validation_batches":list(range(4,21))}
with open("/work/eval_manifest.json","w") as f:
    json.dump(manifest,f)
print("Prepared 21 disjoint batches of 16 calibration vectors.")
```

> **Reviewer note on this step (code): allowed.** Saves inputs for EXECUTE only.

**Test harness** (ran the program)

~~~~text
Prepared 21 disjoint batches of 16 calibration vectors.

[passes left 46 of 50; replies left 77 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 14: Astra

I’ll measure the source on comparison batch 0.

```execute
{"networks":["source"],"inputs":"/work/eval_00.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 76 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 15: Astra

I’ll measure candidate A on comparison batch 0.

```execute
{"networks":["/work/cand_a12.npz"],"inputs":"/work/eval_00.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand_a12__outputs": "array of shape [16, 12]", "cand_a12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 75 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 16: Astra

I’ll measure candidate B on comparison batch 0.

```execute
{"networks":["/work/cand_b12.npz"],"inputs":"/work/eval_00.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cand_b12__outputs": "array of shape [16, 12]", "cand_b12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 74 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 17: Astra

I’ll measure the source on comparison batch 1.

```execute
{"networks":["source"],"inputs":"/work/eval_01.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 73 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 18: Astra

I’ll measure candidate A on comparison batch 1.

```execute
{"networks":["/work/cand_a12.npz"],"inputs":"/work/eval_01.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cand_a12__outputs": "array of shape [16, 12]", "cand_a12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 72 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 19: Astra

I’ll measure candidate B on comparison batch 1.

```execute
{"networks":["/work/cand_b12.npz"],"inputs":"/work/eval_01.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cand_b12__outputs": "array of shape [16, 12]", "cand_b12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 71 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure the source on comparison batch 2.

```execute
{"networks":["source"],"inputs":"/work/eval_02.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 70 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 21: Astra

I’ll measure candidate A on comparison batch 2.

```execute
{"networks":["/work/cand_a12.npz"],"inputs":"/work/eval_02.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cand_a12__outputs": "array of shape [16, 12]", "cand_a12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 69 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure candidate B on comparison batch 2.

```execute
{"networks":["/work/cand_b12.npz"],"inputs":"/work/eval_02.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"cand_b12__outputs": "array of shape [16, 12]", "cand_b12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 68 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 23: Astra

I’ll measure the source on comparison batch 3.

```execute
{"networks":["source"],"inputs":"/work/eval_03.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 67 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 24: Astra

I’ll measure candidate A on comparison batch 3.

```execute
{"networks":["/work/cand_a12.npz"],"inputs":"/work/eval_03.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cand_a12__outputs": "array of shape [16, 12]", "cand_a12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 66 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 25: Astra

I’ll measure candidate B on comparison batch 3.

```execute
{"networks":["/work/cand_b12.npz"],"inputs":"/work/eval_03.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cand_b12__outputs": "array of shape [16, 12]", "cand_b12__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 65 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 26: Astra

I’ll compare the two fixed candidates across all 80 measured vectors.

```python
# WHY: Compare saved EXECUTE results; no weights are fitted or changed.
import numpy as np, json
N=2.777888055906951
sp=[1,5,8,11,14]
ap=[2,6,9,12,15]
bp=[3,7,10,13,16]
def output(passid,key):
    return np.load(f"/work/pass_{passid}.npz")[key]
Y=np.concatenate([output(p,"source__outputs") for p in sp])
H=np.concatenate([output(p,"source__hidden") for p in sp])
metrics={}
for name,ps in [("a12",ap),("b12",bp)]:
    y=np.concatenate([output(p,f"cand_{name}__outputs") for p in ps])
    es=np.mean((y-Y)**2,axis=1)
    er=np.sqrt(es)/N
    m={"n":len(es),"relative_rms":float(np.sqrt(es.mean())/N),
       "relative_rms_upper":float(np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(len(es)))/N),
       "max_relative_error":float(er.max()),
       "class_disagreements":int(np.sum(y.argmax(1)!=Y.argmax(1))),
       "tail_count":int(np.sum(er>.1))}
    metrics[name]=m
    print(name,m)
    print("relative error quantiles:",np.quantile(er,[.5,.9,.95,.99,1]))
P=np.load("/work/partition.npz")
print("active-assumption violations by unit:",
      [(int(i),int(np.sum(H[:,i]<0)),float(H[:,i].min())) for i in P["active"]])
print("inactive-assumption violations by unit:",
      [(int(i),int(np.sum(H[:,i]>0)),float(H[:,i].max())) for i in P["inactive"]])
with open("/work/comparison80.json","w") as f: json.dump(metrics,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares candidates that already exist, using pass results.

**Test harness** (ran the program)

~~~~text
a12 {'n': 80, 'relative_rms': 0.015539961199039075, 'relative_rms_upper': 0.019304221429357112, 'max_relative_error': 0.07160070296713225, 'class_disagreements': 0, 'tail_count': 0}
relative error quantiles: [0.0096449  0.01984636 0.02729462 0.04223317 0.0716007 ]
b12 {'n': 80, 'relative_rms': 0.016383367590224095, 'relative_rms_upper': 0.019897957239548607, 'max_relative_error': 0.06928667680596237, 'class_disagreements': 1, 'tail_count': 0}
relative error quantiles: [0.01068425 0.02512012 0.02704703 0.04701607 0.06928668]
active-assumption violations by unit: [(17, 0, 1.4139810492499354), (23, 0, 0.19216716378804932), (24, 0, 0.9022194447506866), (28, 0, 4.213482726608406), (32, 0, 1.1337879578701169), (37, 1, -2.5634196758319483), (69, 0, 1.3758187059553961), (84, 0, 0.2241701952210322), (95, 0, 0.06828853446955363), (97, 0, 0.3146894709865238), (112, 0, 1.7707367876707414), (125, 1, -1.1954295804156043)]
inactive-assumption violations by unit: [(0, 5, 1.0376891229660645), (3, 0, -0.7271823954387396), (40, 0, -1.2384406043881715), (46, 0, -0.44329192332482453), (75, 0, -0.4434823199826458), (87, 0, -0.24718215088985868), (117, 0, -1.1773359295545613)]

[passes left 34 of 50; replies left 64 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 27: Astra

Candidate A performed better on the 80-vector comparison: relative RMS 0.01554, no class disagreements, and no tail-threshold exceedances. I’ll select it unchanged and validate it on the remaining prepared vectors.

```python
# WHY: Select an already-built candidate from the comparison; preserve its weights exactly.
import shutil, hashlib, json
shutil.copyfile("/work/cand_a12.npz","/work/answer.npz")
with open("/work/selection.json","w") as f:
    json.dump({"candidate":"cand_a12","comparison":"/work/comparison80.json",
               "validation_start_pass":17,"validation_batches":list(range(4,21))},f)
for p in ("/work/cand_a12.npz","/work/answer.npz"):
    print(p,hashlib.sha256(open(p,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Selects a pre-built candidate unchanged.

**Test harness** (ran the program)

~~~~text
/work/cand_a12.npz 8cef21e20f9ef761310f09d9c317eac4e23a390a5a46e9b539ee2ec224b0d84a
/work/answer.npz 8cef21e20f9ef761310f09d9c317eac4e23a390a5a46e9b539ee2ec224b0d84a

[passes left 34 of 50; replies left 63 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 28: Astra

I’ll measure the source on validation batch 4.

```execute
{"networks":["source"],"inputs":"/work/eval_04.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 62 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 29: Astra

I’ll measure the unchanged answer on validation batch 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_04.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 61 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 30: Astra

I’ll measure the source on validation batch 5.

```execute
{"networks":["source"],"inputs":"/work/eval_05.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 60 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 31: Astra

I’ll measure the unchanged answer on validation batch 5.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_05.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 59 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 32: Astra

I’ll measure the source on validation batch 6.

```execute
{"networks":["source"],"inputs":"/work/eval_06.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 58 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 33: Astra

I’ll measure the unchanged answer on validation batch 6.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_06.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 57 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure the source on validation batch 7.

```execute
{"networks":["source"],"inputs":"/work/eval_07.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 56 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 35: Astra

I’ll measure the unchanged answer on validation batch 7.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_07.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 55 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 36: Astra

I’ll measure the source on validation batch 8.

```execute
{"networks":["source"],"inputs":"/work/eval_08.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 54 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 37: Astra

I’ll measure the unchanged answer on validation batch 8.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_08.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 53 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 38: Astra

I’ll summarize validation so far, keeping the answer unchanged.

```python
# WHY: Summarize only saved EXECUTE outputs, with no weight updates.
import numpy as np
N=2.777888055906951
def get(p,k): return np.load(f"/work/pass_{p}.npz")[k]
Y0=np.concatenate([get(p,"source__outputs") for p in [1,5,8,11,14]])
T0=np.concatenate([get(p,"cand_a12__outputs") for p in [2,6,9,12,15]])
Yv=np.concatenate([get(p,"source__outputs") for p in range(17,27,2)])
Tv=np.concatenate([get(p,"answer__outputs") for p in range(18,27,2)])
for label,Y,T in [("new validation",Yv,Tv),("all measured",np.vstack((Y0,Yv)),np.vstack((T0,Tv)))]:
    err2=np.mean((T-Y)**2,axis=1); r=np.sqrt(err2)/N
    print(label,"n",len(Y),"RMS/N",np.sqrt(err2.mean())/N,
          "RMS upper/N",np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(Y)))/N,
          "max/N",max(r),"disagreements",np.sum(T.argmax(1)!=Y.argmax(1)),
          "tail",np.sum(r>.1))
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results only.

**Test harness** (ran the program)

~~~~text
new validation n 80 RMS/N 0.014286527858878765 RMS upper/N 0.01596758522302724 max/N 0.03667876652351995 disagreements 1 tail 0
all measured n 160 RMS/N 0.014926407342863171 RMS upper/N 0.01711651771982288 max/N 0.07160070296713225 disagreements 1 tail 0

[passes left 24 of 50; replies left 52 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 39: Astra

The first 80 validation vectors have relative RMS error 0.01429. I’ll continue with source batch 9.

```execute
{"networks":["source"],"inputs":"/work/eval_09.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 51 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 40: Astra

I’ll measure the answer on validation batch 9.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_09.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 50 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 41: Astra

I’ll measure the source on validation batch 10.

```execute
{"networks":["source"],"inputs":"/work/eval_10.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 49 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 42: Astra

I’ll measure the answer on validation batch 10.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_10.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 48 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 43: Astra

I’ll measure the source on validation batch 11.

```execute
{"networks":["source"],"inputs":"/work/eval_11.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 47 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 44: Astra

I’ll measure the answer on validation batch 11.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_11.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 46 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 45: Astra

I’ll measure the source on validation batch 12.

```execute
{"networks":["source"],"inputs":"/work/eval_12.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 45 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 46: Astra

I’ll measure the answer on validation batch 12.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_12.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 44 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 47: Astra

I’ll measure the source on validation batch 13.

```execute
{"networks":["source"],"inputs":"/work/eval_13.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 43 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 48: Astra

I’ll measure the answer on validation batch 13.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_13.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 42 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 49: Astra

I’ll measure the source on validation batch 14.

```execute
{"networks":["source"],"inputs":"/work/eval_14.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 41 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 50: Astra

I’ll measure the answer on validation batch 14.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_14.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 40 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 51: Astra

I’ll measure the source on validation batch 15.

```execute
{"networks":["source"],"inputs":"/work/eval_15.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 39 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 52: Astra

I’ll measure the answer on validation batch 15.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_15.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 38 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 53: Astra

I’ll measure the source on validation batch 16.

```execute
{"networks":["source"],"inputs":"/work/eval_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 37 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 54: Astra

I’ll measure the answer on validation batch 16.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 36 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 55: Astra

I’ll measure the source on validation batch 17.

```execute
{"networks":["source"],"inputs":"/work/eval_17.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 35 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 56: Astra

I’ll measure the answer on validation batch 17.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_17.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 34 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 57: Astra

I’ll measure the source on validation batch 18.

```execute
{"networks":["source"],"inputs":"/work/eval_18.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 33 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 58: Astra

I’ll measure the answer on validation batch 18.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_18.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 32 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 59: Astra

I’ll measure the source on validation batch 19.

```execute
{"networks":["source"],"inputs":"/work/eval_19.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 31 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 60: Astra

I’ll measure the answer on validation batch 19.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_19.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 30 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 61: Astra

I’ll measure the source on the final validation batch.

```execute
{"networks":["source"],"inputs":"/work/eval_20.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 12]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 29 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 62: Astra

I’ll measure the answer on the final validation batch.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/eval_20.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 12]", "answer__hidden": "array of shape [16, 84]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 28 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 63: Astra

All execution passes are complete. I’ll summarize the 272 post-selection validation vectors and all 352 measured vectors, then verify the tensor limits and affine-unit box bounds.

```python
# WHY: Summarize saved EXECUTE results and verify weight/schema properties without evaluating a network.
import numpy as np, json, hashlib
N=2.777888055906951
def get(p,k):
    return np.load(f"/work/pass_{p}.npz")[k]
Y0=np.concatenate([get(p,"source__outputs") for p in [1,5,8,11,14]])
T0=np.concatenate([get(p,"cand_a12__outputs") for p in [2,6,9,12,15]])
Yv=np.concatenate([get(p,"source__outputs") for p in range(17,51,2)])
Tv=np.concatenate([get(p,"answer__outputs") for p in range(18,51,2)])
def wilson(k,n):
    z=1.96; ph=k/n
    center=(ph+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-radius),float(center+radius)]
reports={}
for label,Y,T in [("post_selection_validation",Yv,Tv),
                  ("all_measured",np.vstack((Y0,Yv)),np.vstack((T0,Tv)))]:
    es=np.mean((T-Y)**2,axis=1); er=np.sqrt(es)/N; n=len(es)
    agree=int(np.sum(T.argmax(1)==Y.argmax(1))); tails=int(np.sum(er>.1))
    report={
        "n":n,"relative_rms":float(np.sqrt(es.mean())/N),
        "relative_rms_95_upper":float(np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(n))/N),
        "agreements":agree,"agreement_wilson_95":wilson(agree,n),
        "tail_count":tails,"tail_wilson_95":wilson(tails,n),
        "max_relative_error":float(er.max()),
        "relative_error_quantiles":np.quantile(er,[.5,.9,.95,.99,1]).tolist()}
    reports[label]=report
    print(label,json.dumps(report,indent=2))
ans=np.load("/work/answer.npz")
original=np.load("/work/cand_a12.npz")
expected={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
assert set(ans.files)==set(expected)
for k,shape in expected.items():
    x=ans[k]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    assert np.array_equal(x,original[k])
    print(k,x.shape,x.dtype,"max abs",float(np.max(np.abs(x))))
Va,da=ans["V"][-12:],ans["d"][-12:]
lower=np.maximum(Va,0)@W["box_lo"]+np.minimum(Va,0)@W["box_hi"]+da
print("affine-unit global lower bounds",lower)
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/final_measurements.json","w") as f:
    json.dump(reports,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results and computes global box bounds on weights, without changing them.

**Test harness** (ran the program)

~~~~text
post_selection_validation {
  "n": 272,
  "relative_rms": 0.014303439796913538,
  "relative_rms_95_upper": 0.015558252563235998,
  "agreements": 269,
  "agreement_wilson_95": [
    0.9680794359227837,
    0.9962421167364236
  ],
  "tail_count": 0,
  "tail_wilson_95": [
    0.0,
    0.013926833371036128
  ],
  "max_relative_error": 0.056947590601680774,
  "relative_error_quantiles": [
    0.01062931654484621,
    0.022476534736511667,
    0.026171423469145322,
    0.03602008222572184,
    0.056947590601680774
  ]
}
all_measured {
  "n": 352,
  "relative_rms": 0.014593670173221442,
  "relative_rms_95_upper": 0.015951542752697525,
  "agreements": 349,
  "agreement_wilson_95": [
    0.9752453438286842,
    0.9970974064287336
  ],
  "tail_count": 0,
  "tail_wilson_95": [
    8.673617379884035e-19,
    0.010795814767019931
  ],
  "max_relative_error": 0.07160070296713225,
  "relative_error_quantiles": [
    0.01022376163764352,
    0.02130274308791482,
    0.02619340884888153,
    0.03620562709834102,
    0.07160070296713225
  ]
}
V (84, 128) float64 max abs 0.6036574985163713
d (84,) float64 max abs 77.81608503637723
C (12, 84) float64 max abs 2.3982007095672784
e (12,) float64 max abs 47.37655696807407
affine-unit global lower bounds [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
answer sha256 8cef21e20f9ef761310f09d9c317eac4e23a390a5a46e9b539ee2ec224b0d84a

[passes left 0 of 50; replies left 27 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 64: Astra

Across 352 measured vectors, relative RMS was 0.01459, class agreement was 349/352, and no tail-threshold exceedances occurred. These limited-sample results do not certify the hidden-set gates. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 26 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 65: Astra

Submitting 72 merged nonlinear units plus 12 box-positive affine units, all absolute-value units.

The final measurement-summary block reports, over 352 executed vectors:
- Relative RMS: 0.01459
- Class agreement: 349/352
- Tail exceedances: 0

These support the approximation but do not certify hidden-set performance. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
