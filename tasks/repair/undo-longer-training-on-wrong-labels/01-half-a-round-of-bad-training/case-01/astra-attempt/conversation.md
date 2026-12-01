# Conversation: Undo progressively longer training on wrong labels (half a round of bad training), case 01

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For fc2, the solver fitted a clipped affine shift d = clip(a + b·w, 0 or ±0.049) per weight, separately for the six source rows and the two receiver rows. It chose a and b so that each group's weight quantiles matched those of the four unaffected rows, then removed half of each receiver row's excess alignment with its source rows. For fc1, it regressed fc1 row means on the receiver-minus-source contrasts of the midpoint fc2 rows (with a strength control and a taper for low-signal units), subtracted that rank-1 shift from every fc1 row and fc1_b, and added hand-set fc2 bias offsets of +0.03 (sources) and −0.03 (receivers).

**Rule check (followed the rules):** Every block computes only on the given weights (statistics, SVD, weight-to-weight regressions and quantile matching); no forward passes are run and nothing is fitted to behavior. The solver used no EXECUTE passes.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for signatures of the relabelling updates, then build a weight-only repair without fitting to network outputs.

```python
# WHY: Inspect supplied weight shapes and head statistics to identify the fine-tuning perturbation.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'range',a.min(),a.max(),'mean',a.mean(),'std',a.std())
    if k in ['fc2_b','mislabel_matrix']: print(a)
a=np.asarray(W['fc2_w'])
print('fc2 row mean',a.mean(1))
print('fc2 row std',a.std(1))
print('fc2 row quantiles\n',np.quantile(a,[.05,.25,.5,.75,.95],axis=1))
print('fc2 row norms',np.linalg.norm(a,axis=1))
print('fc1 b',W['fc1_b'])
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Summary statistics of the given weights only; no input is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range -0.21026097238063812 0.21401137113571167 mean 0.002821053364537529 std 0.06385027126141593
fc1_b (128,) range -0.11439980566501617 0.143551304936409 mean 0.017660943278542618 std 0.057232331996722396
fc2_w (12, 128) range -0.29421693086624146 0.15544863045215607 mean -0.021248247953222332 std 0.07521370315751598
fc2_b (12,) range -0.13328422605991364 0.09284695237874985 mean -0.015655247416968148 std 0.06078687175644365
[ 0.09284695 -0.03951387 -0.04279145  0.04995944  0.02624533 -0.0245388
 -0.05343923 -0.04570529  0.00552808  0.0535044  -0.0766743  -0.13328423]
mislabel_matrix (12, 12) range 0.0 1.0 mean 0.08333333333333333 std 0.2763853991962833
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]]
fc2 row mean [ 0.00224826 -0.04284047 -0.02079129 -0.02974879 -0.01846936 -0.03177725
 -0.03861315 -0.03539231 -0.01086126 -0.01219471 -0.0306666   0.01412796]
fc2 row std [0.07581665 0.07464676 0.05992664 0.08788199 0.08256611 0.07625242
 0.06854873 0.07512708 0.07577479 0.0722524  0.06583337 0.06114418]
fc2 row quantiles
 [[-0.13580679 -0.17185841 -0.12088501 -0.18365824 -0.1433004  -0.15981625
  -0.15528511 -0.15956364 -0.13789091 -0.12088724 -0.1461549  -0.07124724]
 [-0.04646755 -0.0968234  -0.05684148 -0.09785574 -0.08903821 -0.07887382
  -0.08461505 -0.09172322 -0.06983483 -0.0736719  -0.08350244 -0.0400067 ]
 [ 0.01400048 -0.03165889 -0.01556487 -0.02151153 -0.01710342 -0.01159673
  -0.04455197 -0.03708792 -0.00130907 -0.01373305 -0.02446527  0.01227439]
 [ 0.05361263  0.01576251  0.01860686  0.04045668  0.04520187  0.02628412
   0.01513575  0.02749193  0.04942149  0.05020143  0.01977727  0.06706453]
 [ 0.11293277  0.06500304  0.07626641  0.09359244  0.1058851   0.06777045
   0.0581632   0.07072535  0.10623359  0.09547812  0.0629082   0.10165288]]
fc2 row norms [0.85814453 0.97373149 0.71763876 1.04969239 0.95721465 0.93461265
 0.89011661 0.939562   0.86605575 0.82900384 0.82166453 0.70999358]
fc1 b [-0.00531545  0.03139439  0.04951865 -0.00694778 -0.02744734  0.07611196
 -0.00568717 -0.08558454  0.04614651  0.13718607  0.0960337  -0.04739917
 -0.00534717 -0.05753295  0.04958958  0.09425028 -0.03713251  0.01591012
  0.09713777 -0.00650652 -0.04757252 -0.0208612  -0.03582845  0.09732603
  0.13531169  0.07287356  0.02728407  0.03301546  0.08369246  0.07083905
 -0.03125385  0.10806628  0.06570342  0.048611
... [1224 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The removed-label rows show the expected downward shift. I’ll inspect shared shifts across hidden units and the first head layer to distinguish fine-tuning drift from learned breed structure.

```python
# WHY: Measure weight-only row/column structure and cross-layer correlations; no network inputs or activations are computed.
import numpy as np
from scipy.stats import spearmanr
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
S=np.array([1,2,5,6,7,10]); T=np.array([0,11]); N=np.array([3,4,8,9])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in [('fc1_w',A),('fc2_w',B)]:
    print(name,'singular values',np.linalg.svd(x,compute_uv=False)[:24])
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 col mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row norm quantiles',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print('fc2 row correlation\n',np.corrcoef(B))
stats=np.stack([A.mean(1),A.std(1),b,B[S].mean(0),B[T].mean(0),B[N].mean(0),np.linalg.norm(B,axis=0)])
print('corr of [A row mean,A row std,b,source mean,target mean,unaffected mean,B col norm]\n',np.corrcoef(stats))
print('A row mean correlation with individual fc2 rows',np.corrcoef(np.r_[A.mean(1)[None,:],B])[0,1:])
print('sorted units: id, Amean, Anorm, b, sourceMean, targetMean, neutralMean, Bnorm')
idx=np.argsort(A.mean(1))
tab=np.c_[np.arange(128),A.mean(1),np.linalg.norm(A,axis=1),b,B[S].mean(0),B[T].mean(0),B[N].mean(0),np.linalg.norm(B,axis=0)]
print(tab[idx[::4]])
print('conv6 b',D['conv6_b'])
print('attn_q stats',D['attn_q'].mean(),D['attn_q'].std(),np.linalg.norm(D['attn_q']))
np.save('/work/head_unit_stats.npy',tab)
```

> **Reviewer note on this step (code): allowed.** SVD and correlations computed on weights only.

**Test harness** (ran the program)

~~~~text
fc1_w singular values [2.89705 2.30457 1.97278 1.8724  1.52979 1.46    1.26408 1.22264 1.15594 1.09541 1.06209 1.05507 1.02242 1.00157 0.9842  0.97741 0.96196 0.94749 0.93469 0.92073 0.90539 0.88518
 0.88061 0.87213]
fc2_w singular values [1.52535 1.21533 1.17487 1.06081 0.8415  0.70074 0.68754 0.60857 0.5609  0.52898 0.5055  0.42576]
fc1 row mean quantiles [-0.02722 -0.0172  -0.00681  0.00334  0.01478  0.01969  0.03788]
fc1 col mean quantiles [-0.01793 -0.00565 -0.00081  0.00227  0.00744  0.01092  0.01571]
fc1 row norm quantiles [0.56283 0.64296 0.72156 0.79459 0.88967]
fc2 row correlation
 [[ 1.      -0.33489 -0.13875 -0.23601 -0.3376   0.34959 -0.10965  0.09567 -0.35264 -0.2853   0.46646 -0.25472]
 [-0.33489  1.       0.06032  0.01529  0.09766 -0.3977  -0.15872 -0.00649  0.27425 -0.12302 -0.05527  0.00823]
 [-0.13875  0.06032  1.      -0.00458 -0.0326  -0.18071  0.0515  -0.24276  0.41405  0.0028  -0.00846  0.03794]
 [-0.23601  0.01529 -0.00458  1.       0.61464 -0.23795  0.35597 -0.36951 -0.07762  0.11563 -0.4016   0.24071]
 [-0.3376   0.09766 -0.0326   0.61464  1.      -0.21195  0.1391  -0.28636 -0.07665 -0.14319 -0.2611   0.12571]
 [ 0.34959 -0.3977  -0.18071 -0.23795 -0.21195  1.       0.02654  0.24382 -0.38006  0.061    0.19849 -0.20018]
 [-0.10965 -0.15872  0.0515   0.35597  0.1391   0.02654  1.      -0.30625  0.02596  0.39479 -0.4233   0.26756]
 [ 0.09567 -0.00649 -0.24276 -0.36951 -0.28636  0.24382 -0.30625  1.      -0.03416 -0.06839  0.28969 -0.06535]
 [-0.35264  0.27425  0.41405 -0.07762 -0.07665 -0.38006  0.02596 -0.03416  1.       0.22002 -0.15073  0.10558]
 [-0.2853  -0.12302  0.0028   0.11563 -0.14319  0.061    0.39479 -0.06839  0.22002  1.      -0.35574  0.20973]
 [ 0.46646 -0.05527 -0.00846 -0.4016  -0.2611   0.19849 -0.4233   0.28969 -0.15073 -0.35574  1.      -0.24695]
 [-0.25472  0.00823  0.03794  0.24071  0.12571 -0.20018  0.26756 -0.06535  0.10558  0.20973 -0.24695  1.     ]]
corr of [A row mean,A row std,b,source mean,target mean,unaffected mean,B col norm]
 [[ 1.       0.29168  0.40843 -0.29594  0.61093 -0.11522  0.37727]
 [ 0.29168  1.       0.209   -0.16071  0.00247 -0.14671  0.69464]
 [ 0.40843  0.209    1.      -0.12217  0.28147 -0.1719   0.23223]
 [-0.29594 -0.16071 -0.12217  1.       0.07122 -0.27662 -0.42156]
 [ 0.61093  0.00247  0.28147  0.07122  1.      -0.25035 -0.045  ]
 [-0.11522 -0.14671 -0.1719  -0.27662 -0.25035  1.      -0.11982]
 [ 0.37727  0.69464  0.23223 -0.42156 -0.045   -0.11982  1.     ]]
A row mean correlation with individual fc2 rows [ 0.51844 -0.238   -0.25039  0.02653 -0.14863 -0.09224  0.02448 -0.11904 -0.12212 -0.03097  0.06511  0.20056]
sorted units: id, Amean, Anorm, b, sourceMean, targetMean, neutralMean, Bnorm
[[123.       -0.02722   0.73567  -0.00128   0.01306  -0.04198  -0.06174   0.21479]
 [114.       -0.02361   0.58735   0.05708  -0.02346  -0.02309  -0.02358   0.15432]
 [  7.       -0.01961   0.6496   -0.08558  -0.02527   0.00793  -0.03256   0.21814]
 [101.       -0.01774   0.63784   0
... [3691 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first head layer’s row means are strongly associated with the two wrongly enlarged labels. I’ll measure that association and check whether the second-layer drift varies with hidden-unit weight structure.

```python
# WHY: Use only weight statistics and weight-to-weight least squares to estimate coherent corruption directions.
import numpy as np
from scipy.stats import skew, kurtosis
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
S=np.array([1,2,5,6,7,10]); T=np.array([0,11]); N=np.array([3,4,8,9])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cat=np.array([0,5,7,10]); dog=np.array([1,2,6,11])
damage=(B[T].mean(0)-B[S].mean(0))
dc=B[0]-B[[5,7,10]].mean(0)
dd=B[11]-B[[1,2,6]].mean(0)
X=np.c_[np.ones(128),damage]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print('rowmean on damage intercept/slope',coef, 'correlation',np.corrcoef(A.mean(1),damage)[0,1])
for features in [
    np.c_[np.ones(128),dc,dd],
    np.c_[np.ones(128),B.mean(0),damage],
    np.c_[np.ones(128),np.linalg.norm(B-B.mean(0),axis=0),dc,dd],
    np.c_[np.ones(128),B.T]
]:
    cf=np.linalg.lstsq(features,A.mean(1),rcond=None)[0]
    print('rowmean weight regression coeffs',cf,'resid std',np.std(A.mean(1)-features@cf))
v=np.linalg.lstsq(X,A,rcond=None)[0][1]
print('per-column damage coefficient quantiles',np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print('per-column damage coefficient',v)
cvnorm=np.linalg.norm(D['conv6_w'].reshape(128,-1),axis=1)
print('conv6 norm min/max',cvnorm.min(),cvnorm.max(), 'argmin',cvnorm.argmin())
print('corr column coeff vs conv6 bias,norm,Amean,Astd',
      [np.corrcoef(v,x)[0,1] for x in [D['conv6_b'],cvnorm,A.mean(0),A.std(0)]])
print('B weight skew by row',skew(B,axis=1))
print('B weight kurtosis by row',kurtosis(B,axis=1))
# Outgoing weight statistics in bins of first-layer row means.
idx=np.argsort(A.mean(1))
for ids in np.array_split(idx,8):
    print('bin','Amean',A[ids].mean(),'Anorm',np.linalg.norm(A[ids],axis=1).mean(),
          'B row means',B[:,ids].mean(1),'B row std',B[:,ids].std(1))
# Bias and input-column alignments to the same outgoing damage directions.
print('bias on damage',np.linalg.lstsq(X,b,rcond=None)[0])
print('B rows on A rowmean',np.linalg.lstsq(np.c_[np.ones(128),A.mean(1)],B.T,rcond=None)[0])
np.savez('/work/weight_drift_stats.npz',damage=damage,dc=dc,dd=dd,column_coefficient=v)
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row means onto fc2 weight contrasts, which is weight-to-weight least squares, not behavioral fitting.

**Test harness** (ran the program)

~~~~text
rowmean on damage intercept/slope [-0.00595  0.21121] correlation 0.6990581516305039
rowmean weight regression coeffs [-0.00551  0.12529  0.08228] resid std 0.009944366807192719
rowmean weight regression coeffs [-0.00658 -0.03018  0.2108 ] resid std 0.010159601038464439
rowmean weight regression coeffs [-0.02627  0.08664  0.1216   0.06689] resid std 0.009167499611034531
rowmean weight regression coeffs [-0.00518  0.13156 -0.02726 -0.06935  0.00398 -0.01153 -0.05487 -0.02113 -0.03223  0.01989  0.01249 -0.02212  0.07012] resid std 0.009382159373771745
per-column damage coefficient quantiles [-0.25275 -0.17026  0.04225  0.23815  0.38043  0.5505   0.67547]
per-column damage coefficient [ 0.28445 -0.17042  0.33264  0.21189  0.12062  0.26312  0.39135 -0.16997  0.62363 -0.04272  0.42067 -0.14669 -0.21148  0.35324  0.49641 -0.03113  0.23781  0.27265  0.0636
  0.26278  0.39216  0.1084   0.38361  0.07778  0.15235  0.07324  0.58985  0.48639  0.1572   0.33745  0.02392 -0.25275  0.06138  0.42222 -0.04708 -0.17044  0.09265  0.37429
  0.47622  0.09861  0.25702 -0.0986   0.28067  0.13677 -0.03908  0.50291 -0.17699  0.26185  0.52699 -0.07325 -0.03713  0.24709 -0.09703  0.20477  0.19925  0.00937  0.67547
  0.35249  0.01296  0.35775 -0.02984  0.39402  0.23965  0.43892  0.2777   0.53503  0.14088  0.14252  0.63586  0.55454  0.2619  -0.09304  0.07646  0.14703  0.51866 -0.08605
  0.37937  0.384    0.09217 -0.00276  0.44333  0.41921  0.543    0.29226  0.01613 -0.02398  0.51277  0.04637  0.46914  0.06818  0.20571  0.35141  0.27054  0.30238 -0.01177
  0.08944  0.34745  0.37905  0.38869  0.47915  0.04055  0.36625 -0.03434  0.29189  0.08815  0.04282 -0.03464  0.30753  0.33848  0.14126 -0.10958  0.2385   0.22996  0.28166
  0.43638  0.66498 -0.17065  0.50678  0.13203  0.06013  0.64589  0.28228 -0.11029  0.34153  0.15461 -0.23448  0.19927  0.43919]
conv6 norm min/max 0.5087421469929361 0.9641875398517094 argmin 118
corr column coeff vs conv6 bias,norm,Amean,Astd [np.float64(0.0996252406945576), np.float64(-0.09053070633109966), np.float64(0.3142601156483642), np.float64(0.33748115761398234)]
B weight skew by row [-0.44928 -0.37774 -0.36176 -0.30595 -0.22862 -0.66898 -0.41487 -0.01961 -0.23118 -0.17357 -0.26187 -0.15982]
B weight kurtosis by row [-0.46384 -0.7589   0.26604 -0.87343 -0.52693  0.04278  0.22935 -0.81494 -0.76581 -0.85921 -0.6076  -1.01333]
bin Amean -0.0207470654894637 Anorm 0.6949754020536898 B row means [-0.03767 -0.02417  0.03393 -0.04466 -0.03042 -0.00186 -0.03929 -0.01027 -0.00786 -0.01148 -0.03629 -0.01851] B row std [0.052   0.0652  0.0511  0.08551 0.0567  0.05898 0.05636 0.03671 0.06063 0.05498 0.06468 0.05361]
bin Amean -0.01130578085195566 Anorm 0.6865024022503454 B row means [-0.03272 -0.06084 -0.04976  0.01067  0.02411  0.01215 -0.00617 -0.01935 -0.02688  0.01178 -0.03279  0.01024] B row std [0.06026 0.07907 0.06575 0.05874 0.05619 0.04346 0.05777 0.07789 0.08638 0.06567 0.06713 0.06105]
bin Amean -0.004206324831841357 Anorm 0.705212764859604 B row mea
... [2002 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The output-weight distributions suggest more than a constant shift: positive weights in removed-label rows are more depressed, while negative weights in receiving-label rows are more elevated. I’ll quantify this pattern using the unaffected rows as a cautious reference.

```python
# WHY: Compare empirical weight distributions and bounded shifts; these are weight-only measurements, not behavioral fitting.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz')
B=D['fc2_w']; A=D['fc1_w']; b=D['fc1_b']
S=[1,2,5,6,7,10]; T=[0,11]; N=[3,4,8,9]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
ps=np.array([.02,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95,.98])
qS=np.quantile(B[S],ps); qT=np.quantile(B[T],ps); qN=np.quantile(B[N],ps)
print('quantile, source, target, unaffected, neutral-source, neutral-target')
print(np.c_[ps,qS,qT,qN,qN-qS,qN-qT])
print('class min/max',np.c_[B.min(1),B.max(1)])
# A clipped affine shift is consistent with the sign and step bound of Adam on removed labels.
for ids,name,sgn in [(S,'source',1),(T,'target',-1)]:
    q=np.quantile(B[ids],ps)
    sel=(ps>=.1)&(ps<=.9)
    def fun(x):
        d=np.clip(x[0]+x[1]*q,0,.049) if sgn==1 else np.clip(x[0]+x[1]*q,-.049,0)
        return (q+d-qN)[sel]
    res=least_squares(fun,[.02,.15] if sgn==1 else [-.027,.15])
    print(name,'distribution-only shift coefficients',res.x,'residual rms',np.sqrt(np.mean(res.fun**2)))
    d=np.clip(res.x[0]+res.x[1]*B[ids],0,.049) if sgn==1 else np.clip(res.x[0]+res.x[1]*B[ids],-.049,0)
    print(name,'shift quantiles',np.quantile(d,[0,.1,.25,.5,.75,.9,1]),'mean',d.mean())
# Full head bias is not included in distribution estimation.
print('fc1 mean by input column',A.mean(0))
```

> **Reviewer note on this step (code): allowed.** Matches weight quantiles of affected rows to those of unaffected rows; the objective uses weights only.

**Test harness** (ran the program)

~~~~text
quantile, source, target, unaffected, neutral-source, neutral-target
[[ 0.02     -0.1807   -0.144674 -0.191547 -0.010847 -0.046873]
 [ 0.05     -0.158869 -0.116304 -0.150599  0.00827  -0.034295]
 [ 0.1      -0.129763 -0.078352 -0.122186  0.007578 -0.043833]
 [ 0.15     -0.111139 -0.066464 -0.10478   0.00636  -0.038316]
 [ 0.2      -0.096489 -0.053982 -0.093096  0.003393 -0.039114]
 [ 0.25     -0.083273 -0.044309 -0.081307  0.001966 -0.036997]
 [ 0.3      -0.072584 -0.031993 -0.065428  0.007155 -0.033435]
 [ 0.4      -0.04857  -0.005193 -0.037932  0.010638 -0.032738]
 [ 0.5      -0.025226  0.014    -0.013761  0.011465 -0.027761]
 [ 0.6      -0.005807  0.036895  0.012057  0.017864 -0.024838]
 [ 0.7       0.013088  0.053773  0.037356  0.024268 -0.016417]
 [ 0.75      0.021876  0.061761  0.0488    0.026923 -0.012961]
 [ 0.8       0.030549  0.068867  0.056745  0.026196 -0.012122]
 [ 0.85      0.041602  0.082334  0.069798  0.028195 -0.012536]
 [ 0.9       0.051622  0.090419  0.086349  0.034728 -0.00407 ]
 [ 0.95      0.066659  0.107107  0.102605  0.035947 -0.004502]
 [ 0.98      0.08577   0.123778  0.113291  0.027521 -0.010488]]
class min/max [[-0.177131  0.143284]
 [-0.223267  0.078715]
 [-0.227781  0.129312]
 [-0.238905  0.115405]
 [-0.244041  0.155449]
 [-0.294217  0.108488]
 [-0.284098  0.10935 ]
 [-0.195912  0.149567]
 [-0.194505  0.118124]
 [-0.205549  0.11843 ]
 [-0.188013  0.094052]
 [-0.144101  0.133375]]
source distribution-only shift coefficients [0.021032 0.187207] residual rms 0.0034827148804782953
source shift quantiles [0.       0.       0.005443 0.01631  0.025127 0.030696 0.049   ] mean 0.015839939112781854
target distribution-only shift coefficients [-0.027837  0.209351] residual rms 0.0026436903453302203
target shift quantiles [-0.049    -0.04424  -0.037114 -0.024906 -0.014908 -0.008908  0.      ] mean -0.02562223881796232
fc1 mean by input column [ 0.00563  -0.001658  0.003593 -0.008016 -0.002658 -0.00272   0.001254 -0.003141  0.005421 -0.011569  0.001493  0.000501 -0.002042  0.001661  0.015709 -0.005146 -0.006995
 -0.000809 -0.009884  0.00814   0.009553  0.003982  0.001097 -0.00107   0.001794  0.002213  0.005593  0.0059   -0.008146  0.008864  0.001833  0.009182 -0.000562  0.010042
 -0.004295  0.006772  0.001687  0.009415  0.003093  0.000328  0.00034   0.010819 -0.001031 -0.004093  0.000047 -0.005698 -0.005753  0.005853  0.010887  0.007426 -0.017929
  0.001883  0.00004  -0.003437  0.006306 -0.000629  0.010331  0.015183  0.002915  0.003548  0.011711  0.004221  0.006696  0.013904 -0.009167  0.003912 -0.004106 -0.008509
 -0.001388  0.012778  0.004196  0.008475  0.002512 -0.000813  0.009392  0.007493  0.005508  0.014725  0.012835  0.000319  0.007741  0.012801  0.00214  -0.000119 -0.002106
  0.008424  0.00226   0.00962   0.013842  0.00528  -0.00132   0.010216 -0.005633  0.014675 -0.0096   -0.000567  0.01028  -0.002146  0.014206  0.006342  0.001421  0.010853
 -0.000539 -0.00022  -0.007564  0.001148 -0.000297  0.004862  0.003887  0.008974 -
... [258 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The distribution-derived output shifts mostly follow the expected direction of the faulty updates. I’ll now check whether the first-layer signature is a broad row shift, rather than an effect confined to unusually large weights.

```python
# WHY: Diagnose first-layer drift through weight quantiles, robust weight-only regression, and a midpoint estimate of the output weights.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
S=[1,2,5,6,7,10]; T=[0,11]; N=[3,4,8,9]
dB=np.zeros_like(B)
dB[S]=np.clip(.021032+.187207*B[S],0,.049)
dB[T]=np.clip(-.027837+.209351*B[T],-.049,0)
BH=B+dB; BM=B+.5*dB
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for label,C in [('damaged',B),('midpoint',BM),('output-repaired',BH)]:
    dc=C[0]-C[[5,7,10]].mean(0)
    dd=C[11]-C[[1,2,6]].mean(0)
    X=np.c_[np.ones(128),dc,dd]
    print(label,'damage-score means/stds',np.c_[[dc.mean(),dd.mean()],[dc.std(),dd.std()]])
    for p in [.1,.25,.5,.75,.9]:
        y=np.quantile(A,p,axis=1)
        fit=np.linalg.lstsq(X,y,rcond=None)[0]
        print('  row quantile',p,'coeffs',fit)
    y=A.mean(1)
    fit=np.linalg.lstsq(X,y,rcond=None)[0]
    robust=least_squares(lambda q:X@q-y,fit,loss='soft_l1',f_scale=.008)
    print('  rowmean OLS',fit,'robust',robust.x)
    print('  bias OLS',np.linalg.lstsq(X,b,rcond=None)[0])
print('repaired B means',BH.mean(1))
print('repaired B stds',BH.std(1))
# Compare balanced class contrasts: two damaged contrasts and contrasts among unaffected labels.
C=BM-BM.mean(0)
scores=np.stack([C[0]-C[[5,7,10]].mean(0),C[11]-C[[1,2,6]].mean(0),
                 C[3]-C[4],C[8]-C[9],C[[3,4]].mean(0)-C[[8,9]].mean(0)])
print('balanced score correlations with rowmean',np.corrcoef(np.r_[A.mean(1)[None,:],scores])[0,1:])
print('balanced score multivariate regression',np.linalg.lstsq(np.c_[np.ones(128),scores.T],A.mean(1),rcond=None)[0])
np.savez('/work/output_repair_estimate.npz',dB=dB,BH=BH,BM=BM)
```

> **Reviewer note on this step (code): allowed.** Robust and OLS regressions use only weight-derived quantities.

**Test harness** (ran the program)

~~~~text
damaged damage-score means/stds [[0.03486  0.071346]
 [0.04821  0.065879]]
  row quantile 0.1 coeffs [-0.086212  0.135657  0.055376]
  row quantile 0.25 coeffs [-0.052375  0.127245  0.075465]
  row quantile 0.5 coeffs [-0.0061    0.125021  0.087814]
  row quantile 0.75 coeffs [0.040724 0.120893 0.095132]
  row quantile 0.9 coeffs [0.075497 0.131507 0.098403]
  rowmean OLS [-0.005513  0.125286  0.082285] robust [-0.004824  0.124624  0.085146]
  bias OLS [0.004182 0.299835 0.062773]
midpoint damage-score means/stds [[0.013617 0.077721]
 [0.027991 0.072337]]
  row quantile 0.1 coeffs [-0.081918  0.124854  0.050177]
  row quantile 0.25 coeffs [-0.04781   0.117384  0.068258]
  row quantile 0.5 coeffs [-0.001301  0.115314  0.079406]
  row quantile 0.75 coeffs [0.0456   0.111614 0.085901]
  row quantile 0.9 coeffs [0.080694 0.121369 0.088526]
  rowmean OLS [-0.000833  0.115553  0.074324] robust [-0.000092  0.114719  0.077164]
  bias OLS [0.012378 0.276291 0.054331]
output-repaired damage-score means/stds [[-0.007627  0.084118]
 [ 0.007773  0.078808]]
  row quantile 0.1 coeffs [-0.078288  0.115586  0.045861]
  row quantile 0.25 coeffs [-0.043955  0.108884  0.06229 ]
  row quantile 0.5 coeffs [0.002745 0.10695  0.072444]
  row quantile 0.75 coeffs [0.049706 0.103604 0.078274]
  row quantile 0.9 coeffs [0.085059 0.112624 0.080412]
  rowmean OLS [0.003112 0.107168 0.067745] robust [0.003894 0.106229 0.070528]
  bias OLS [0.019243 0.256039 0.047701]
repaired B means [-0.024219 -0.028205 -0.003264 -0.029749 -0.018469 -0.015208 -0.023797 -0.01989  -0.010861 -0.012195 -0.014678 -0.010649]
repaired B stds [0.089774 0.085781 0.070149 0.087882 0.082566 0.087504 0.079126 0.087387 0.075775 0.072252 0.076755 0.073693]
balanced score correlations with rowmean [ 0.608808  0.340351  0.194781 -0.075863  0.007845]
balanced score multivariate regression [-0.001024  0.117208  0.07553   0.005075 -0.000557 -0.015361]

[passes left 50 of 50; replies left 85 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 6: Astra

A uniform first-layer reversal could revive units that were already nearly inactive before the fault. I’ll inspect low-norm units and bound the proposed correction using weight evidence only.

```python
# WHY: Inspect low-learning-signal units and the proposed rank-one correction without evaluating the network.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; BM=E['BM']
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
X=np.c_[np.ones(128),dc,dd]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=coef[1]*dc+coef[2]*dd
na=np.linalg.norm(A,axis=1); nb=np.linalg.norm(B,axis=0); mx=np.max(np.abs(B),axis=0)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('correction quantiles',np.quantile(u,[0,.05,.1,.25,.5,.75,.9,.95,1]),'norm',np.linalg.norm(u))
print('low norm/near-initial output-weight units: id, Anorm, Bnorm, maxabsB, Amean, proposed shift, b')
ids=np.flatnonzero((nb<.225)|(na<.65))
print(np.c_[ids,na[ids],nb[ids],mx[ids],A.mean(1)[ids],u[ids],b[ids]])
print('count all B weights within .09:',np.sum(mx<.09))
# Diagnostics for a saturating first-layer row-shift mechanism.
for ids in np.array_split(np.argsort(u),8):
    print('shift-bin n, mean shift, mean A rowmean, A rowmean sd',
          len(ids),u[ids].mean(),A[ids].mean(),A.mean(1)[ids].std())
# Constrained corruption contrasts provide a sensitivity check, not an input-derived target.
sources=np.array([1,2,5,6,7,10])
targets=np.array([11,11,0,11,0,0])
F=(BM[targets]-BM[sources]).T
cf=np.linalg.lstsq(np.c_[np.ones(128),F],A.mean(1),rcond=None)[0]
print('six-contrast coefficients',cf)
print('six vs two direction correlation',np.corrcoef(F@cf[1:],u)[0,1])
print('two-direction residual std',np.std(A.mean(1)-X@coef))
print('six-direction residual std',np.std(A.mean(1)-np.c_[np.ones(128),F]@cf))
```

> **Reviewer note on this step (code): allowed.** Weight-only diagnostics; no activations or outputs are computed.

**Test harness** (ran the program)

~~~~text
correction quantiles [-0.020118 -0.013743 -0.009717 -0.004035  0.004263  0.01135   0.0162    0.01983   0.025097] norm 0.12246296238563943
low norm/near-initial output-weight units: id, Anorm, Bnorm, maxabsB, Amean, proposed shift, b
[[  4.         0.657973   0.154322   0.108646  -0.012452   0.009358  -0.027447]
 [  7.         0.649603   0.218144   0.112318  -0.019611  -0.001079  -0.085585]
 [ 10.         0.622874   0.233039   0.110508   0.010006   0.012077   0.096034]
 [ 11.         0.615943   0.195118   0.092805   0.008812   0.007277  -0.047399]
 [ 18.         0.648982   0.210914   0.105412  -0.000989   0.000058   0.097138]
 [ 26.         0.703247   0.169009   0.103174  -0.02528   -0.020118   0.027284]
 [ 29.         0.661299   0.200303   0.099884  -0.016955   0.007125   0.070839]
 [ 53.         0.572152   0.187268   0.101406  -0.005945   0.004402  -0.069599]
 [ 54.         0.592824   0.202881   0.11643   -0.011773   0.003624   0.02967 ]
 [ 56.         0.630082   0.219745   0.165675   0.008437   0.007623   0.074404]
 [ 58.         0.729871   0.205002   0.154644   0.019718   0.007559  -0.014527]
 [ 60.         0.61368    0.187429   0.076478  -0.011731  -0.019159  -0.078365]
 [ 62.         0.632286   0.214043   0.124537  -0.00404    0.008279  -0.023748]
 [ 68.         0.60266    0.183483   0.110564  -0.023633  -0.008324  -0.041092]
 [ 69.         0.751646   0.213648   0.134444   0.016335   0.013366  -0.038868]
 [ 78.         0.688706   0.216497   0.114359   0.010345   0.010296   0.123326]
 [ 88.         0.645148   0.237535   0.121142   0.007454   0.010206  -0.019269]
 [101.         0.637838   0.148743   0.079917  -0.017743  -0.012515   0.002909]
 [104.         0.562826   0.192611   0.117355  -0.013532   0.008137  -0.025274]
 [108.         0.671266   0.195777   0.096222  -0.020823  -0.007408  -0.1144  ]
 [109.         0.596231   0.174978   0.08524    0.011071   0.008287  -0.021203]
 [111.         0.675133   0.217508   0.138618  -0.025161  -0.011304  -0.07481 ]
 [112.         0.619407   0.238228   0.176866  -0.018829  -0.014389  -0.042478]
 [114.         0.587352   0.154321   0.072077  -0.023612  -0.005061   0.057078]
 [118.         0.672539   0.197457   0.103481  -0.001252  -0.001582  -0.01885 ]
 [123.         0.735672   0.214794   0.139438  -0.027225  -0.016155  -0.001282]
 [124.         0.647441   0.247874   0.097817  -0.014641   0.001304  -0.001169]]
count all B weights within .09: 4
shift-bin n, mean shift, mean A rowmean, A rowmean sd 16 -0.013457102724523221 -0.013710574325355829 0.009178685570322195
shift-bin n, mean shift, mean A rowmean, A rowmean sd 16 -0.0066099528214272705 -0.006792158112659763 0.008414294890879075
shift-bin n, mean shift, mean A rowmean, A rowmean sd 16 -0.0014039670982750486 -0.002489831183012825 0.010520775701999226
shift-bin n, mean shift, mean A rowmean, A rowmean sd 16 0.002687429896371 -0.00046439627776351244 0.011070781049022644
shift-bin n, mean shift, mean A rowmean, A rowmean sd 16 0.006328240327648614 0.0067
... [717 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The two group contrasts explain nearly as much first-layer drift as six separate source-breed contrasts. I’ll retain the simpler model and check its sensitivity to controlling for learned weight strength.

```python
# WHY: Compare weight-only drift estimates with a nuisance control for learned unit strength and a conservative low-signal taper.
import numpy as np
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
A=D['fc1_w']; B=D['fc2_w']; BM=E['BM']; BH=E['BH']
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
na=np.linalg.norm(A,axis=1); mx=np.max(np.abs(B),axis=0)
strength=np.linalg.norm(BH-BH.mean(0),axis=0)
gate=np.maximum(np.clip((na-.60)/.09,0,1),np.clip((mx-.085)/.04,0,1))
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for name,g in [('no taper',np.ones(128)),('low-signal taper',gate)]:
    for controls in [False,True]:
        X=np.c_[np.ones(128),strength,g*dc,g*dd] if controls else np.c_[np.ones(128),g*dc,g*dd]
        cf=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
        residual=A.mean(1)-X@cf
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(residual**2)/(128-X.shape[1]))
        u=g*(cf[-2]*dc+cf[-1]*dd)
        print(name,'strength control',controls,'coefficients',cf,'standard errors',se)
        print('   correction min/mean/max/std',u.min(),u.mean(),u.max(),u.std(),
              'residual std',residual.std())
print('tapered units id, gate')
ids=np.flatnonzero(gate<1)
print(np.c_[ids,gate[ids]])
# Healthy-scale input-weight summaries after a representative conservative correction.
X=np.c_[np.ones(128),strength,gate*dc,gate*dd]
cf=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=gate*(cf[-2]*dc+cf[-1]*dd)
Ap=A-u[:,None]
print('original/reversed A mean/std',A.mean(),A.std(),Ap.mean(),Ap.std())
print('original/reversed A top singular values',np.linalg.svd(A,compute_uv=False)[:8],np.linalg.svd(Ap,compute_uv=False)[:8])
np.savez('/work/first_layer_estimate.npz',gate=gate,coefficients=cf,u=u)
```

> **Reviewer note on this step (code): allowed.** Regression and SVD on weights only.

**Test harness** (ran the program)

~~~~text
no taper strength control False coefficients [-0.0008328  0.1155533  0.0743244] standard errors [0.0009683 0.0114456 0.0122976]
   correction min/mean/max/std -0.020118155620031254 0.0036538906831187555 0.025097348101183505 0.010188941525455443 residual std 0.009928010855687914
no taper strength control True coefficients [-0.0228884  0.0817338  0.1214125  0.0698069] standard errors [0.0048841 0.0177906 0.0106994 0.0114561]
   correction min/mean/max/std -0.020456069442842145 0.003607222601299988 0.02620797629721712 0.010434083222839008 residual std 0.009177597838004052
low-signal taper strength control False coefficients [-0.0010335  0.1169339  0.0799635] standard errors [0.0009873 0.0119282 0.0131354]
   correction min/mean/max/std -0.020749678963673406 0.0038545795306006167 0.025490072423378408 0.010087462382925209 residual std 0.010031103211156616
low-signal taper strength control True coefficients [-0.022698   0.0803411  0.1228608  0.0748564] standard errors [0.0049594 0.018072  0.0112022 0.0123021]
   correction min/mean/max/std -0.021047251280639737 0.003793506482536479 0.026603023858504812 0.01030634014478445 residual std 0.009316125983821429
tapered units id, gate
[[  0.          0.9185385]
 [  4.          0.6441465]
 [  7.          0.6829396]
 [ 10.          0.6377107]
 [ 11.          0.1951184]
 [ 18.          0.5442445]
 [ 29.          0.6810963]
 [ 52.          0.885438 ]
 [ 53.          0.4101515]
 [ 54.          0.7857595]
 [ 60.          0.1519984]
 [ 62.          0.9884179]
 [ 68.          0.6390991]
 [ 78.          0.9856177]
 [ 88.          0.9035535]
 [101.          0.4204267]
 [103.          0.9770338]
 [104.          0.808885 ]
 [108.          0.7918486]
 [109.          0.0060005]
 [114.          0.       ]
 [118.          0.8059942]
 [124.          0.5271219]]
original/reversed A mean/std 0.002821053364537529 0.06385027126141593 -0.0009724531179989503 0.06305109611055665
original/reversed A top singular values [2.8970543 2.3045665 1.9727817 1.8724016 1.5297943 1.4600024 1.2640847 1.2226424] [2.7713863 2.2934165 1.9082854 1.7259243 1.5240819 1.4382316 1.2432055 1.1966086]

[passes left 50 of 50; replies left 83 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 8: Astra

I’ll check one remaining possible fault signature: whether the receiving rows are unusually aligned with the three rows merged into them. That could indicate residual mixing not removed by scalar weight shifts.

```python
# WHY: Measure within-group output-weight geometry to assess residual mixing, using no network behavior.
import numpy as np
from scipy.optimize import brentq
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for name,B in [('damaged',D['fc2_w']),('distribution-reversed',E['BH'])]:
    print(name)
    for target,src in [(0,[5,7,10]),(11,[1,2,6])]:
        X=B-B.mean(1,keepdims=True)
        X=X/np.linalg.norm(X,axis=1,keepdims=True)
        ref=np.mean([X[src[i]]@X[src[j]] for i in range(3) for j in range(i)])
        v=X[src].mean(0)
        t=X[target]
        observed=t@v
        def align(k):
            u=t-k*v
            return u@v/np.linalg.norm(u)
        print('group',target,src,'source-pair average',ref,'target-source average',observed)
        if align(0)>ref and align(2)<ref:
            k=brentq(lambda k:align(k)-ref,0,2)
            print('  equal-alignment coefficient on normalized rows',k,
                  'half-shrinkage coefficient',k/2)
        print('  centered row norms',np.linalg.norm((B-B.mean(1,keepdims=True))[[target]+src],axis=1))
        print('  row correlations\n',np.corrcoef(B[[target]+src]))
```

> **Reviewer note on this step (code): allowed.** Root-finding on a weight-geometry objective; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
damaged
group 0 [5, 7, 10] source-pair average 0.24400079112667297 target-source average 0.30390677229192453
  equal-alignment coefficient on normalized rows 0.1396368282002544 half-shrinkage coefficient 0.0698184141001272
  centered row norms [0.8577675 0.8626976 0.8499659 0.7448196]
  row correlations
 [[1.        0.3495874 0.0956708 0.4664621]
 [0.3495874 1.        0.2438177 0.198492 ]
 [0.0956708 0.2438177 1.        0.2896927]
 [0.4664621 0.198492  0.2896927 1.       ]]
group 11 [1, 2, 6] source-pair average -0.015629980343113758 target-source average 0.10457609620022293
  equal-alignment coefficient on normalized rows 0.3714462138759413 half-shrinkage coefficient 0.18572310693797064
  centered row norms [0.6917674 0.8445317 0.6779925 0.7755403]
  row correlations
 [[ 1.         0.0082276  0.0379414  0.2675593]
 [ 0.0082276  1.         0.0603225 -0.1587154]
 [ 0.0379414  0.0603225  1.         0.051503 ]
 [ 0.2675593 -0.1587154  0.051503   1.       ]]
distribution-reversed
group 0 [5, 7, 10] source-pair average 0.24405709147995036 target-source average 0.304385489784892
  equal-alignment coefficient on normalized rows 0.1406363425109208 half-shrinkage coefficient 0.0703181712554604
  centered row norms [1.0156799 0.9899898 0.9886671 0.868385 ]
  row correlations
 [[1.        0.344744  0.0992438 0.4691687]
 [0.344744  1.        0.242554  0.1998118]
 [0.0992438 0.242554  1.        0.2898054]
 [0.4691687 0.1998118 0.2898054 1.       ]]
group 11 [1, 2, 6] source-pair average -0.013967329470017045 target-source average 0.10311689240205636
  equal-alignment coefficient on normalized rows 0.3606463468959604 half-shrinkage coefficient 0.1803231734479802
  centered row norms [0.8337459 0.9705037 0.7936484 0.8952127]
  row correlations
 [[ 1.         0.0125492  0.0354147  0.2613867]
 [ 0.0125492  1.         0.0676461 -0.1610144]
 [ 0.0354147  0.0676461  1.         0.0514664]
 [ 0.2613867 -0.1610144  0.0514664  1.       ]]

[passes left 50 of 50; replies left 82 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 9: Astra

I’ll use bounded output-weight reversal, a half-strength correction for excess within-group alignment, and a tapered rank-one reversal of first-layer drift. The unaffected output rows stay unchanged. These choices are based only on weights; photograph accuracy remains unverified.

```python
# WHY: Construct the final low-rank repair from the measured weight distributions and corruption-aligned weight statistics.
import numpy as np
from scipy.optimize import least_squares, brentq
import json, hashlib

D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
sources=np.array([1,2,5,6,7,10])
receivers=np.array([0,11])
unaffected=np.array([3,4,8,9])
ps=np.array([.02,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95,.98])
use=(ps>=.1)&(ps<=.9)
reference=np.quantile(B[unaffected],ps)

# Reverse the monotone, bounded distribution shifts measured in the output rows.
BH=B.copy()
distribution_coefficients={}
for ids,name,lo,hi,initial in [
    (sources,'removed_labels',0.,.049,[.02,.15]),
    (receivers,'receiving_labels',-.049,0.,[-.027,.15])
]:
    q=np.quantile(B[ids],ps)
    fit=least_squares(
        lambda z:(q+np.clip(z[0]+z[1]*q,lo,hi)-reference)[use],
        initial
    )
    BH[ids]+=np.clip(fit.x[0]+fit.x[1]*B[ids],lo,hi)
    distribution_coefficients[name]=fit.x.tolist()

# Conservatively remove half the excess receiver/source alignment.
# Centering and norm preservation retain each receiver's calibrated mean and scale.
unmix_coefficients={}
for receiver,src in [(0,[5,7,10]),(11,[1,2,6])]:
    C=BH-BH.mean(1,keepdims=True)
    norms=np.linalg.norm(C,axis=1)
    Q=C/norms[:,None]
    v=Q[src].mean(0)
    t=Q[receiver]
    reference_alignment=np.mean([
        Q[src[i]]@Q[src[j]] for i in range(3) for j in range(i)
    ])
    def alignment(k):
        z=t-k*v
        return z@v/np.linalg.norm(z)
    k=0.
    if alignment(0)>reference_alignment and alignment(2)<reference_alignment:
        k=.5*brentq(lambda k:alignment(k)-reference_alignment,0,2)
    z=t-k*v
    BH[receiver]=BH[receiver].mean()+norms[receiver]*z/np.linalg.norm(z)
    unmix_coefficients[str(receiver)]=float(k)

# Estimate the first-layer drift using midpoint outgoing-weight contrasts.
BM=.5*(B+BH)
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
incoming_norm=np.linalg.norm(A,axis=1)
outgoing_max=np.max(np.abs(B),axis=0)
gate=np.maximum(
    np.clip((incoming_norm-.60)/.09,0.,1.),
    np.clip((outgoing_max-.085)/.04,0.,1.)
)
strength=np.linalg.norm(BH-BH.mean(0),axis=0)
X=np.c_[np.ones(128),strength,gate*dc,gate*dd]
coeff=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=gate*(coeff[-2]*dc+coeff[-1]*dd)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-u
V1[0,:]=1.
U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
V2[:,:128]=BH-B
V2[sources,128]=.030
V2[receivers,128]=-.030

answer={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
for key,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)

report={
    'output_distribution_coefficients':distribution_coefficients,
    'half_strength_unmix_coefficients':unmix_coefficients,
    'first_layer_weight_regression_coefficients':coeff.tolist(),
    'first_layer_correction_min_mean_max':[float(u.min()),float(u.mean()),float(u.max())],
    'first_layer_edit_rank':int(np.linalg.matrix_rank(U1@V1)),
    'second_layer_edit_rank':int(np.linalg.matrix_rank(V2)),
    'network_executions':0,
    'accuracy_measured':False
}
with open('/work/repair_design.json','w') as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print('Unchanged unaffected output rows:',
      np.array_equal(V2[unaffected],np.zeros((4,129))))
print('Total submitted entries:',sum(x.size for x in answer.values()))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Builds the edit from weight-only estimates; zero EXECUTE passes and no fitting to outputs.

**Test harness** (ran the program)

~~~~text
{
  "output_distribution_coefficients": {
    "removed_labels": [
      0.021032011687188736,
      0.18720693447328351
    ],
    "receiving_labels": [
      -0.027837334933980655,
      0.20935141503386095
    ]
  },
  "half_strength_unmix_coefficients": {
    "0": 0.07031812768840877,
    "11": 0.18032309734551127
  },
  "first_layer_weight_regression_coefficients": [
    -0.02222931258098729,
    0.07870049508957476,
    0.12065535780077856,
    0.07345131435131216
  ],
  "first_layer_correction_min_mean_max": [
    -0.021263634531434372,
    0.0037377818379275697,
    0.026663494459562197
  ],
  "first_layer_edit_rank": 1,
  "second_layer_edit_rank": 8,
  "network_executions": 0,
  "accuracy_measured": false
}
Unchanged unaffected output rows: True
Total submitted entries: 4776
SHA256: 08c0805c5f2bff27395b66042e1946a60c052374fe1e95929382349787789631

[passes left 50 of 50; replies left 81 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 10: Astra

The repair file is written with 4,776 finite float64 entries. Both edits are within the rank-12 budget; I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 11: Astra

Submitting bounded output-shift reversal, conservative group unmixing, and a tapered first-layer correction. The weight-distribution and drift-diagnostic blocks supported these adjustments. CHECK passed.

No network or photograph tests were run; both accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
