# Conversation: Identify which breed labels were merged (8 faulty training steps), case 07

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 47 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver enumerated all 124 legal mappings and, for each one, built a predicted fc1 update direction from fc2 rows. This was the absorber row minus the donor rows (D@V), later salience-weighted, passed through tanh, or turned into a gradient-moment SNR proxy. It scored each mapping by the cosine between that direction and the fc1 row means (or estimated row centers), after removing intercept, fc1 bias and top SVD components. It submitted the mapping with the best average score across these variants, (6,1,-1): A→Egyptian Mau, B→Basset Hound, C healthy.

**Rule check (followed the rules):** Every computation used the weights alone: statistics, SVD, projections, and alignment of candidate mappings with weight-derived directions. No EXECUTE passes or forward computations were made, and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll look for fine-tune update signatures in the head weights, without running the network.
```python
# WHY: Inspect head-weight statistics for systematic shifts caused by merged-label gradients.
import numpy as np
print(type(W))
print(list(W.keys()))
V=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("fc2 row [mean, std, min, max, median, bias, positive fraction]:")
print(np.column_stack((V.mean(1),V.std(1),V.min(1),V.max(1),np.median(V,axis=1),b,(V>0).mean(1))))
print("fc1 weight mean/std:", W['fc1_w'].mean(),W['fc1_w'].std())
print("fc1 bias stats:",np.percentile(W['fc1_b'],[0,10,25,50,75,90,100]))
print("fc2 column means quantiles:",np.percentile(V.mean(0),[0,10,25,50,75,90,100]))
print("fc2 row correlation:\n",np.corrcoef(V))
np.savez('/work/head.npz',fc1_w=W['fc1_w'],fc1_b=W['fc1_b'],fc2_w=V,fc2_b=b)
```

> **Reviewer note on this step (code): allowed.** Only summary statistics and correlations of the head weights are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
fc2 row [mean, std, min, max, median, bias, positive fraction]:
[[-0.011346  0.067034 -0.183382  0.108895  0.004539  0.01182   0.515625]
 [-0.007571  0.073058 -0.182591  0.113908  0.009218 -0.06796   0.515625]
 [-0.029901  0.07826  -0.225208  0.105108 -0.031273  0.049335  0.390625]
 [-0.01375   0.064752 -0.178443  0.108151 -0.003253 -0.022991  0.484375]
 [-0.027769  0.087876 -0.212186  0.13145  -0.023278 -0.042059  0.40625 ]
 [-0.006377  0.070887 -0.18539   0.112274 -0.003742  0.000474  0.46875 ]
 [ 0.004166  0.067259 -0.132133  0.156344  0.006116  0.104825  0.53125 ]
 [-0.016631  0.068588 -0.164899  0.14634  -0.019606 -0.027675  0.40625 ]
 [-0.016738  0.069967 -0.197033  0.129947 -0.014888  0.080469  0.429688]
 [-0.010475  0.060895 -0.142105  0.11673  -0.002235 -0.039958  0.492188]
 [-0.020248  0.073713 -0.173811  0.109593 -0.022721  0.034752  0.445312]
 [-0.007419  0.067281 -0.179342  0.117762 -0.007885  0.04805   0.460938]]
fc1 weight mean/std: 0.0004031822966783505 0.06427041028715108
fc1 bias stats: [-0.098072 -0.064122 -0.03617   0.012049  0.053464  0.095454  0.144827]
fc2 column means quantiles: [-0.066262 -0.032509 -0.024924 -0.012129 -0.003299  0.006613  0.020807]
fc2 row correlation:
 [[ 1.       -0.124639 -0.118475  0.399887 -0.024708 -0.05905  -0.034408 -0.249169 -0.163899  0.347541 -0.350713  0.160363]
 [-0.124639  1.        0.518933 -0.022195  0.083521 -0.374719 -0.37992   0.117679  0.209848 -0.357268 -0.294885 -0.150381]
 [-0.118475  0.518933  1.       -0.089355 -0.252135 -0.456043 -0.184018  0.306965  0.12656  -0.070841 -0.290349 -0.084253]
 [ 0.399887 -0.022195 -0.089355  1.       -0.206374 -0.219946  0.219863 -0.079295  0.035635  0.263478 -0.338113 -0.074154]
 [-0.024708  0.083521 -0.252135 -0.206374  1.        0.119849 -0.191469 -0.391843  0.110882 -0.279954  0.2677   -0.076784]
 [-0.05905  -0.374719 -0.456043 -0.219946  0.119849  1.        0.062632 -0.03714  -0.182773  0.020144  0.589947  0.134107]
 [-0.034408 -0.37992  -0.184018  0.219863 -0.191469  0.062632  1.       -0.02812  -0.113777  0.148852  0.190271  0.058609]
 [-0.249169  0.117679  0.306965 -0.079295 -0.391843 -0.03714  -0.02812   1.        0.295147 -0.062965 -0.009032 -0.043023]
 [-0.163899  0.209848  0.12656   0.035635  0.110882 -0.182773 -0.113777  0.295147  1.       -0.223137 -0.089459 -0.336937]
 [ 0.347541 -0.357268 -0.070841  0.263478 -0.279954  0.020144  0.148852 -0.062965 -0.223137  1.       -0.039727 -0.077495]
 [-0.350713 -0.294885 -0.290349 -0.338113  0.2677    0.589947  0.190271 -0.009032 -0.089459 -0.039727  1.       -0.004447]
 [ 0.160363 -0.150381 -0.084253 -0.074154 -0.076784  0.134107  0.058609 -0.043023 -0.336937 -0.077495 -0.004447  1.      ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Relabelling can also leave a coordinated shift across the incoming weights of each hidden unit. I’ll compare those shifts with the output-weight rows.
```python
# WHY: Compare weight-derived hidden-unit statistics with output weights to detect coordinated head updates.
import numpy as np
from scipy.stats import spearmanr
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats=np.array([A.mean(1),np.median(A,axis=1),A.std(1),a,
                np.mean(np.sort(A,axis=1)[:,16:-16],axis=1)])
print("fc1 row mean quantiles:",np.percentile(stats[0],[0,10,25,50,75,90,100]))
print("correlations with fc2 rows (rows: mean, median, std, bias, trimmed mean):")
print(np.corrcoef(stats,V)[:5,5:])
X=np.column_stack([np.ones(128),V.T])
print("OLS weight-statistic coefficients [intercept, units 0..11]:")
for s in stats:
    coef=np.linalg.lstsq(X,s,rcond=None)[0]
    print(coef, "resid std",np.std(s-X@coef))
U,S,VT=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values",S[:25])
print("column-mean alignment of first left singular vectors",U[:,:12].T@A.mean(1))
print("fc2 correlations with fc1 means, controlling fc2 column mean and norm")
base=np.column_stack([np.ones(128),V.mean(0),np.linalg.norm(V-V.mean(0),axis=0)])
vr=V.T-base@np.linalg.lstsq(base,V.T,rcond=None)[0]
sr=stats.T-base@np.linalg.lstsq(base,stats.T,rcond=None)[0]
print(np.corrcoef(sr.T,vr.T)[:5,5:])
print("Group contrast correlations with fc1 mean:")
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
for G in groups:
    D=V[G]-V[G].mean(0)
    print(G, np.corrcoef(stats[0],D)[0,1:])
```

> **Reviewer note on this step (code): allowed.** The least squares and SVD are taken between weight tensors and weight statistics, with no inputs or behavior involved.

**Test harness** (ran the program)

~~~~text
fc1 row mean quantiles: [-0.02403 -0.00837 -0.00501  0.0001   0.00505  0.01067  0.0223 ]
correlations with fc2 rows (rows: mean, median, std, bias, trimmed mean):
[[-0.01419 -0.21931 -0.25855 -0.06401 -0.07176  0.14671  0.40857 -0.21237 -0.2822   0.03773  0.20821  0.24922]
 [-0.0429  -0.12741 -0.17583 -0.1228   0.02068  0.17005  0.26231 -0.13702 -0.21665 -0.0761   0.2214   0.18369]
 [-0.04472 -0.11258 -0.20231 -0.1833  -0.05882  0.13011 -0.02927  0.09323  0.00317 -0.0048   0.00479  0.10344]
 [ 0.06161 -0.29414 -0.284    0.12527 -0.16403  0.03384  0.36767  0.01321 -0.04199  0.17629  0.09122  0.19132]
 [-0.02945 -0.20748 -0.24067 -0.10106 -0.01092  0.1833   0.38397 -0.21948 -0.28121 -0.01282  0.24392  0.23197]]
OLS weight-statistic coefficients [intercept, units 0..11]:
[-0.00133  0.00097  0.01437 -0.02335 -0.02128 -0.01743 -0.00865  0.04434 -0.0234  -0.01136 -0.00165  0.01533  0.01998] resid std 0.0065496826638500516
[-0.00141  0.00695  0.0129  -0.01498 -0.02202 -0.00946 -0.00058  0.03801 -0.01476 -0.01666 -0.0178   0.01882  0.01386] resid std 0.008789672504460553
[ 0.0627  -0.00184  0.00149 -0.01899 -0.01849 -0.00526  0.00279 -0.00106  0.00748  0.00322  0.00371 -0.01045  0.00502] resid std 0.004126963575999795
[ 0.00574  0.01661 -0.00315 -0.25254 -0.01821 -0.10666 -0.16738  0.22508  0.03647  0.09336  0.11818  0.09785  0.18355] resid std 0.05093046607217122
[-0.00114  0.00296  0.01197 -0.01752 -0.02239 -0.01266 -0.0032   0.04598 -0.02401 -0.01456 -0.00886  0.0168   0.01734] resid std 0.007057974596209582
fc1 singular values [2.51836 2.17718 2.09409 1.95928 1.71681 1.54918 1.50408 1.26951 1.16971 1.09845 1.08252 1.06909 1.05945 1.03699 1.01146 0.99857 0.98299 0.96728 0.94109 0.93741 0.9117  0.90611
 0.89193 0.88064 0.86018]
column-mean alignment of first left singular vectors [ 0.0429  -0.01199 -0.01131 -0.0125   0.02518  0.02598 -0.02103 -0.00244  0.0188   0.00232 -0.02714 -0.00805]
fc2 correlations with fc1 means, controlling fc2 column mean and norm
[[-0.02266 -0.13642 -0.19462  0.00364  0.03465  0.11369  0.38897 -0.29156 -0.29851 -0.02232  0.19977  0.2464 ]
 [-0.05869 -0.05595 -0.12019 -0.08464  0.10773  0.13904  0.21895 -0.19426 -0.22651 -0.13745  0.20636  0.16684]
 [-0.05224  0.0458  -0.09067 -0.10355  0.11933  0.10028 -0.1642   0.08095  0.07315 -0.09803 -0.04358  0.08735]
 [ 0.04058 -0.2588  -0.25894  0.16364 -0.12012 -0.02155  0.32556 -0.04013 -0.05336  0.1331   0.0445   0.16523]
 [-0.04318 -0.12934 -0.17978 -0.04699  0.09545  0.15323  0.35629 -0.29889 -0.29977 -0.07843  0.23625  0.22307]]
Group contrast correlations with fc1 mean:
[0, 3, 6, 9] [-0.14229 -0.23132  0.37017 -0.08495]
[1, 2, 7, 8] [ 0.03106 -0.04923  0.05721 -0.03705]
[4, 5, 10, 11] [-0.21757  0.02743  0.12707  0.11743]

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The first comparison points most strongly toward Egyptian Mau as a receiving label. I’ll compare all 124 permitted mappings using weight-only update-direction models.
```python
# WHY: Rank legal mappings by how well their predicted coherent gradient directions align with head weights alone.
import numpy as np, itertools
from scipy.stats import rankdata
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
configs=list(itertools.product(*[[-1]+g for g in groups]))[1:]
D=[]
for cfg in configs:
    d=np.zeros(12)
    for G,t in zip(groups,cfg):
        if t!=-1: d[G]=-1; d[t]=3
    D.append(d)
D=np.array(D)
Z=D@V
# Input-channel subsets are selected by weight statistics, not network activations.
colnorm=np.linalg.norm(A,axis=0)
summaries={
    "mean": A.mean(1),
    "trimmed":np.sort(A,axis=1)[:,16:-16].mean(1),
    "median":np.median(A,axis=1),
    "low_norm_cols":A[:,colnorm<=np.median(colnorm)].mean(1),
    "high_norm_cols":A[:,colnorm>np.median(colnorm)].mean(1),
    "bias":a
}
np.set_printoptions(precision=5,suppress=True)
for name,y in summaries.items():
    print("\nSTAT",name)
    if name=="bias": norms=[1.]
    else: norms=[0.,1.,3.]
    for scale in norms:
        X=Z.copy() if scale==0 else np.tanh(scale*Z/Z.std(1,keepdims=True))
        X-=X.mean(1,keepdims=True)
        yy=y-y.mean()
        score=(X@yy)/np.linalg.norm(X,axis=1)/np.linalg.norm(yy)
        ix=np.argsort(score)[-8:][::-1]
        print("scale",scale,[(configs[i],round(score[i],4)) for i in ix])
# Residualize the linear trained class structure; test nonlinear sign component only.
base=np.column_stack([np.ones(128),V.T])
R=np.eye(128)-base@np.linalg.pinv(base)
print("\nNONLINEAR RESIDUAL SCORES")
for scale in [0.5,1.,2.,5.]:
    X=np.tanh(scale*Z/Z.std(1,keepdims=True))@R
    y=R@A.mean(1)
    score=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
    ix=np.argsort(score)[-8:][::-1]
    print(scale,[(configs[i],round(score[i],4)) for i in ix])
np.savez('/work/mapping_scores.npz',configs=np.array(configs),D=D,Z=Z)
```

> **Reviewer note on this step (code): allowed.** Candidate mappings are ranked by how well weight-derived directions align with fc1 weight statistics; no network output is computed.

**Test harness** (ran the program)

~~~~text

STAT mean
scale 0.0 [((6, -1, -1), np.float64(0.3702)), ((6, -1, 11), np.float64(0.3491)), ((6, 1, 11), np.float64(0.3345)), ((6, 1, -1), np.float64(0.3303)), ((6, 1, 10), np.float64(0.3256)), ((6, 1, 5), np.float64(0.3115)), ((6, -1, 10), np.float64(0.3111)), ((6, -1, 5), np.float64(0.3))]
scale 1.0 [((6, -1, -1), np.float64(0.3893)), ((6, -1, 11), np.float64(0.3539)), ((6, -1, 5), np.float64(0.3267)), ((6, -1, 10), np.float64(0.3262)), ((6, 7, 11), np.float64(0.3146)), ((6, 1, 5), np.float64(0.3122)), ((6, 1, 10), np.float64(0.309)), ((6, 1, 11), np.float64(0.302))]
scale 3.0 [((6, -1, -1), np.float64(0.3914)), ((6, -1, 5), np.float64(0.3387)), ((6, -1, 10), np.float64(0.3296)), ((6, -1, 11), np.float64(0.3245)), ((6, 7, 11), np.float64(0.3059)), ((6, 1, 5), np.float64(0.2841)), ((6, 2, 5), np.float64(0.2804)), ((6, 8, 10), np.float64(0.2793))]

STAT trimmed
scale 0.0 [((6, -1, -1), np.float64(0.3768)), ((6, 1, -1), np.float64(0.3417)), ((6, 1, 10), np.float64(0.3375)), ((6, 1, 5), np.float64(0.3247)), ((6, -1, 10), np.float64(0.3186)), ((6, -1, 11), np.float64(0.3115)), ((6, -1, 5), np.float64(0.3083)), ((6, 1, 11), np.float64(0.3048))]
scale 1.0 [((6, -1, -1), np.float64(0.3875)), ((6, -1, 5), np.float64(0.3296)), ((6, 1, 5), np.float64(0.3285)), ((6, -1, 10), np.float64(0.3258)), ((6, 1, 10), np.float64(0.3174)), ((6, -1, 11), np.float64(0.3122)), ((6, 1, -1), np.float64(0.3038)), ((6, 7, -1), np.float64(0.2813))]
scale 3.0 [((6, -1, -1), np.float64(0.3799)), ((6, -1, 5), np.float64(0.3381)), ((6, -1, 10), np.float64(0.325)), ((6, 1, 5), np.float64(0.304)), ((6, 2, 5), np.float64(0.2984)), ((6, -1, 11), np.float64(0.2835)), ((6, 7, 11), np.float64(0.2728)), ((6, 8, 10), np.float64(0.2688))]

STAT median
scale 0.0 [((6, -1, -1), np.float64(0.297)), ((6, 1, -1), np.float64(0.2837)), ((6, 1, 10), np.float64(0.2828)), ((6, 1, 5), np.float64(0.2709)), ((6, -1, 10), np.float64(0.2567)), ((6, -1, 5), np.float64(0.2452)), ((6, 1, 11), np.float64(0.2338)), ((6, 7, -1), np.float64(0.2291))]
scale 1.0 [((6, -1, -1), np.float64(0.2994)), ((6, 1, 5), np.float64(0.2798)), ((6, -1, 5), np.float64(0.2622)), ((6, 1, 10), np.float64(0.2613)), ((6, 1, -1), np.float64(0.2585)), ((6, -1, 10), np.float64(0.2543)), ((6, 7, -1), np.float64(0.2462)), ((6, -1, 11), np.float64(0.24))]
scale 3.0 [((6, -1, -1), np.float64(0.2924)), ((6, -1, 5), np.float64(0.2674)), ((6, 1, 5), np.float64(0.2643)), ((6, 7, 11), np.float64(0.2585)), ((6, -1, 10), np.float64(0.2525)), ((6, 7, -1), np.float64(0.2413)), ((6, 2, 5), np.float64(0.2399)), ((6, -1, 11), np.float64(0.2338))]

STAT low_norm_cols
scale 0.0 [((6, 1, 4), np.float64(0.4267)), ((6, 8, 4), np.float64(0.3903)), ((6, -1, 4), np.float64(0.3807)), ((-1, 1, 4), np.float64(0.3441)), ((-1, 8, 4), np.float64(0.3354)), ((6, 1, -1), np.float64(0.3279)), ((6, 1, 10), np.float64(0.3218)), ((-1, -1, 4), np.float64(0.3093))]
scale 1.0 [((6, 1, 4), np.float64(0.4287)), ((6, 8, 4), np.float64(0.3913)), ((6, -1, 4), np.float64(0.3847))
... [2830 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The input-head evidence does not clearly establish merges in groups B or C. I’ll examine the output-weight distributions separately for broad downward shifts in discarded labels.
```python
# WHY: Inspect distributional and cross-layer weight statistics that may distinguish discarded, retained, and receiving labels.
import numpy as np
from scipy.stats import skew
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 quantiles 5,10,25,50,75,90,95 and skew:")
print(np.column_stack([np.percentile(V,[5,10,25,50,75,90,95],axis=1).T,skew(V,axis=1)]))
print("fc2 singular values",np.linalg.svd(V,compute_uv=False))
# Hidden units ranked only using head weights.
metrics={
 "fc2 col std":V.std(0),
 "fc1 row norm":np.linalg.norm(A,axis=1),
 "fc1 row mean":A.mean(1),
 "fc1 bias":a,
}
for name,m in metrics.items():
    ids=np.argsort(m)
    print("\n",name,"quartile statistics; fc2 row means:")
    print(np.column_stack([V[:,s].mean(1) for s in np.array_split(ids,4)]))
    print("fc2 row 90th percentiles in first half",np.percentile(V[:,ids[:64]],90,axis=1))
print("\nPer-hidden weight statistics [index,fc1 mean,bias,fc1 std,fc2 mean,fc2 std,min,max]:")
ids=np.argsort(V.std(0))
print(np.column_stack([ids,A.mean(1)[ids],a[ids],A.std(1)[ids],
                      V.mean(0)[ids],V.std(0)[ids],V.min(0)[ids],V.max(0)[ids]])[:40])
```

> **Reviewer note on this step (code): allowed.** Only distribution statistics and singular values of the weights are computed.

**Test harness** (ran the program)

~~~~text
fc2 quantiles 5,10,25,50,75,90,95 and skew:
[[-0.13116 -0.10769 -0.06411  0.00454  0.04196  0.06761  0.08629 -0.48433]
 [-0.12951 -0.11288 -0.06803  0.00922  0.05917  0.07892  0.09325 -0.37079]
 [-0.16109 -0.12665 -0.09182 -0.03127  0.0335   0.07561  0.08265 -0.24402]
 [-0.14139 -0.0977  -0.05515 -0.00325  0.03086  0.06534  0.0783  -0.46835]
 [-0.17213 -0.14759 -0.0913  -0.02328  0.04638  0.08873  0.10835 -0.15855]
 [-0.13007 -0.10429 -0.05464 -0.00374  0.05254  0.08517  0.09459 -0.34526]
 [-0.10738 -0.08867 -0.04406  0.00612  0.05038  0.09291  0.11027  0.01458]
 [-0.12971 -0.11247 -0.06138 -0.01961  0.04052  0.07162  0.08423 -0.06287]
 [-0.12602 -0.11114 -0.07221 -0.01489  0.03799  0.07592  0.09441 -0.08298]
 [-0.11785 -0.09162 -0.06104 -0.00224  0.03689  0.06283  0.07787 -0.25684]
 [-0.14212 -0.12027 -0.0736  -0.02272  0.04328  0.07172  0.08137 -0.18028]
 [-0.11583 -0.10262 -0.05017 -0.00788  0.04922  0.07963  0.09992 -0.16221]]
fc2 singular values [1.35724 1.21611 1.04904 0.88958 0.83841 0.7306  0.71386 0.61055 0.50655 0.48204 0.43829 0.41035]

 fc2 col std quartile statistics; fc2 row means:
[[-0.00962 -0.01767 -0.01119 -0.0069 ]
 [ 0.01699 -0.00458 -0.01019 -0.0325 ]
 [-0.00924 -0.02986 -0.02448 -0.05602]
 [ 0.00952 -0.0195  -0.02561 -0.01941]
 [-0.0052   0.00895 -0.06233 -0.05249]
 [-0.01631 -0.00673 -0.00433  0.00186]
 [-0.00741 -0.00242  0.00666  0.01984]
 [-0.01811 -0.02555 -0.01273 -0.01013]
 [-0.01832 -0.0106  -0.01471 -0.02332]
 [-0.01883 -0.02016 -0.0067   0.00379]
 [-0.0291  -0.01043 -0.02025 -0.02121]
 [-0.00616 -0.01661  0.00604 -0.01295]]
fc2 row 90th percentiles in first half [0.06418 0.07895 0.07417 0.05573 0.09439 0.08129 0.07043 0.06852 0.07092 0.05075 0.06163 0.0645 ]

 fc1 row norm quartile statistics; fc2 row means:
[[ 0.0012  -0.02183 -0.01384 -0.01091]
 [ 0.00979 -0.00594 -0.01591 -0.01823]
 [-0.00359 -0.01457 -0.05014 -0.05131]
 [ 0.00501 -0.01095 -0.02649 -0.02258]
 [-0.01594 -0.0424  -0.0234  -0.02934]
 [-0.01035 -0.03032  0.00093  0.01422]
 [-0.00175  0.00341  0.00689  0.00811]
 [-0.02019 -0.0057  -0.03052 -0.01011]
 [-0.01607 -0.01198 -0.01932 -0.01959]
 [-0.02182 -0.00678 -0.00706 -0.00624]
 [-0.02506 -0.03927  0.00055 -0.01721]
 [-0.01828 -0.01344  0.00631 -0.00427]]
fc2 row 90th percentiles in first half [0.05622 0.07847 0.07683 0.06199 0.06619 0.07785 0.06443 0.06757 0.07704 0.05765 0.05787 0.0645 ]

 fc1 row mean quartile statistics; fc2 row means:
[[ 0.00157 -0.00837 -0.0346  -0.00398]
 [-0.00766  0.0118   0.00571 -0.04013]
 [-0.03278  0.00151 -0.01659 -0.07174]
 [-0.01676  0.00098 -0.02013 -0.01909]
 [-0.00954 -0.02966 -0.05409 -0.01778]
 [ 0.00626 -0.04408 -0.00678  0.01909]
 [-0.02335 -0.01803  0.00332  0.05473]
 [-0.00779 -0.01463  0.00946 -0.05356]
 [ 0.01541 -0.00699 -0.02921 -0.04616]
 [-0.01434 -0.00809 -0.00879 -0.01067]
 [-0.0213  -0.05965 -0.01559  0.01555]
 [-0.02203 -0.01993 -0.0059   0.01817]]
fc2 row 90th percentiles in first half [0.06924 0.07703 0.07794 0.06441 0.09316 0.07719 0.04026 0.07821 
... [4169 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll separate the head’s dominant learned directions from its common-coordinate shifts, to check whether pretraining structure is obscuring the fine-tune signal.
```python
# WHY: Use matrix decompositions, not activations, to isolate coherent head-weight shifts from dominant pretraining structure.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
s=np.load('/work/mapping_scores.npz')
cfg=s['configs']; Z=s['Z']
Ac=A-A.mean(1,keepdims=True)
U,S,VT=np.linalg.svd(Ac,full_matrices=False)
print("Centered fc1 singular values:",np.round(S[:20],4))
for r in [0,2,4,6,8,10,12,16,24,32]:
    base=np.column_stack([np.ones(128),U[:,:r],V.mean(0)])
    Q=np.linalg.qr(base)[0]
    R=np.eye(128)-Q@Q.T
    y=R@A.mean(1)
    print("\nRank",r,"residual mean std",round(np.std(y),6))
    for scale in [0,1,3]:
        X=Z if scale==0 else np.tanh(scale*Z/Z.std(1,keepdims=True))
        X=X@R
        score=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
        ix=np.argsort(score)[-5:][::-1]
        print("scale",scale,[(tuple(cfg[i]),round(score[i],4)) for i in ix])
# Estimate fc2 row common shifts after removal of dominant centered-fc1 left directions.
print("\nfc2 row intercepts, conditioning on dominant centered fc1 components:")
for r in [0,2,4,6,8,10,12,16]:
    base=np.column_stack([np.ones(128),U[:,:r]])
    co=np.linalg.lstsq(base,V.T,rcond=None)[0]
    print(r,np.round(co[0],5))
np.savez('/work/fc1_svd.npz',U=U,S=S,VT=VT)
```

> **Reviewer note on this step (code): allowed.** Weight-only projections and alignment scores are computed.

**Test harness** (ran the program)

~~~~text
Centered fc1 singular values: [2.4791 2.1736 2.0907 1.9552 1.7004 1.5337 1.4818 1.2693 1.1617 1.0984
 1.0758 1.0685 1.0419 1.0115 0.9986 0.9931 0.9688 0.9461 0.939  0.9342]

Rank 0 residual mean std 0.008026
scale 0 [((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.3716)), ((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.3475)), ((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3314)), ((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.3282)), ((np.int64(6), np.int64(1), np.int64(10)), np.float64(0.3265))]
scale 1 [((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.3898)), ((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.3527)), ((np.int64(6), np.int64(-1), np.int64(10)), np.float64(0.33)), ((np.int64(6), np.int64(-1), np.int64(5)), np.float64(0.3277)), ((np.int64(6), np.int64(7), np.int64(11)), np.float64(0.3155))]
scale 3 [((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.3909)), ((np.int64(6), np.int64(-1), np.int64(5)), np.float64(0.3395)), ((np.int64(6), np.int64(-1), np.int64(10)), np.float64(0.3326)), ((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.3244)), ((np.int64(6), np.int64(7), np.int64(11)), np.float64(0.3096))]

Rank 2 residual mean std 0.007335
scale 0 [((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3883)), ((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.354)), ((np.int64(6), np.int64(1), np.int64(10)), np.float64(0.3237)), ((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.3175)), ((np.int64(-1), np.int64(1), np.int64(11)), np.float64(0.2895))]
scale 1 [((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3518)), ((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.3325)), ((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.3269)), ((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.2998)), ((np.int64(6), np.int64(2), np.int64(11)), np.float64(0.2966))]
scale 3 [((np.int64(6), np.int64(-1), np.int64(11)), np.float64(0.306)), ((np.int64(6), np.int64(2), np.int64(11)), np.float64(0.3043)), ((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3005)), ((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.299)), ((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.2765))]

Rank 4 residual mean std 0.007237
scale 0 [((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.3701)), ((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3591)), ((np.int64(6), np.int64(1), np.int64(10)), np.float64(0.3532)), ((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.32)), ((np.int64(6), np.int64(1), np.int64(4)), np.float64(0.3181))]
scale 1 [((np.int64(6), np.int64(1), np.int64(-1)), np.float64(0.3451)), ((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.3439)), ((np.int64(6), np.int64(1), np.int64(4)), np.float64(0.3201)), ((np.int64(6), np.int64(1), np.int64(11)), np.float64(0.3185)), ((np.int64(6), np.int64(1), np.int64(10)), np.float64(0.3079))]
scale 3 [((np.int64(6), np.int64(-1), np.int64(-1)), np.float64(0.339)), ((np.int64
... [8515 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll check two refinements: accounting for pre-existing bias drift, and weighting donor directions by their output-weight salience. Both use only supplied weights.
```python
# WHY: Test weight-only update models with bias-drift correction and donor-specific weight salience.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
m=A.mean(1)
print("Corr(mean,bias):",np.corrcoef(m,a)[0,1],"OLS slope",np.cov(m,a)[0,1]/np.var(a,ddof=1))
for alpha in [0,5,10,20]:
    # Salience is a function of weights, not evaluated features or network activations.
    sal=np.exp(alpha*(V-V.mean(0)))
    Z=[]
    for c in cfg:
        z=np.zeros(128)
        for G,t in zip(groups,c):
            if t!=-1:
                for d in G:
                    if d!=t:z+=(V[t]-V[d])*sal[d]
        Z.append(z)
    Z=np.array(Z)
    for slope in [0,.05,.1,.15]:
        y=m-slope*a
        y-=y.mean()
        print("\nsalience",alpha,"bias slope",slope)
        for shape in [0,1,3]:
            X=Z if shape==0 else np.tanh(shape*Z/Z.std(1,keepdims=True))
            X=X-X.mean(1,keepdims=True)
            scores=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
            ix=np.argsort(scores)[-4:][::-1]
            print(shape,[(tuple(map(int,cfg[i])),round(float(scores[i]),4)) for i in ix])
```

> **Reviewer note on this step (code): allowed.** Both the salience weighting and the alignment scores are functions of the weights alone.

**Test harness** (ran the program)

~~~~text
Corr(mean,bias): 0.4462563713866761 OLS slope 0.06001934381813428

salience 0 bias slope 0
0 [((6, -1, -1), 0.3702), ((6, -1, 11), 0.3491), ((6, 1, 11), 0.3345), ((6, 1, -1), 0.3303)]
1 [((6, -1, -1), 0.3893), ((6, -1, 11), 0.3539), ((6, -1, 5), 0.3267), ((6, -1, 10), 0.3262)]
3 [((6, -1, -1), 0.3914), ((6, -1, 5), 0.3387), ((6, -1, 10), 0.3296), ((6, -1, 11), 0.3245)]

salience 0 bias slope 0.05
0 [((6, 1, -1), 0.3515), ((6, 1, 5), 0.3296), ((6, 1, 10), 0.3277), ((6, -1, -1), 0.3201)]
1 [((6, 1, 5), 0.3414), ((6, -1, -1), 0.3374), ((6, 1, -1), 0.3184), ((6, 1, 10), 0.3172)]
3 [((6, -1, -1), 0.3381), ((6, 1, 5), 0.3243), ((6, 2, 5), 0.3052), ((6, -1, 5), 0.2978)]

salience 0 bias slope 0.1
0 [((6, 1, -1), 0.3191), ((6, 1, 5), 0.2974), ((6, 1, 10), 0.2787), ((6, 2, -1), 0.2403)]
1 [((6, 1, 5), 0.3191), ((6, 1, -1), 0.2969), ((6, 1, 10), 0.2766), ((6, 2, 5), 0.2631)]
3 [((6, 1, 5), 0.3165), ((6, 2, 5), 0.2839), ((6, 1, -1), 0.246), ((6, 1, 10), 0.237)]

salience 0 bias slope 0.15
0 [((6, 1, -1), 0.2561), ((6, 1, 5), 0.2371), ((-1, 1, -1), 0.2202), ((6, 1, 10), 0.2071)]
1 [((6, 1, 5), 0.2643), ((6, 1, -1), 0.2453), ((6, 2, 5), 0.2186), ((6, 1, 10), 0.2119)]
3 [((6, 1, 5), 0.2735), ((6, 2, 5), 0.2339), ((-1, 2, -1), 0.2184), ((6, 1, -1), 0.2111)]

salience 5 bias slope 0
0 [((6, -1, -1), 0.3793), ((6, 1, -1), 0.3462), ((6, 1, 10), 0.3442), ((6, -1, 11), 0.3357)]
1 [((6, -1, -1), 0.418), ((6, 1, -1), 0.3731), ((6, 1, 10), 0.3642), ((6, -1, 11), 0.3618)]
3 [((6, -1, -1), 0.4092), ((6, 1, -1), 0.381), ((6, 1, 5), 0.3515), ((6, -1, 11), 0.3464)]

salience 5 bias slope 0.05
0 [((6, 1, -1), 0.3695), ((6, 1, 10), 0.3451), ((6, 1, 5), 0.3419), ((6, -1, -1), 0.3223)]
1 [((6, 1, -1), 0.3982), ((6, 1, 10), 0.3815), ((6, -1, -1), 0.3641), ((6, 1, 5), 0.356)]
3 [((6, 1, -1), 0.409), ((6, 1, 5), 0.367), ((6, -1, -1), 0.3586), ((6, 1, 10), 0.3419)]

salience 5 bias slope 0.1
0 [((6, 1, -1), 0.3366), ((6, 1, 5), 0.3103), ((6, 1, 10), 0.2922), ((6, 2, -1), 0.257)]
1 [((6, 1, -1), 0.3626), ((6, 1, 10), 0.3405), ((6, 1, 5), 0.3194), ((6, 2, -1), 0.2858)]
3 [((6, 1, -1), 0.375), ((6, 1, 5), 0.3264), ((6, 2, -1), 0.3251), ((6, 1, 10), 0.3131)]

salience 5 bias slope 0.15
0 [((6, 1, -1), 0.2712), ((-1, 1, -1), 0.2527), ((6, 1, 5), 0.249), ((-1, 1, 5), 0.2195)]
1 [((6, 1, -1), 0.2921), ((6, 1, 10), 0.2681), ((6, 1, 5), 0.2529), ((-1, 1, 10), 0.2388)]
3 [((6, 1, -1), 0.3042), ((6, 2, -1), 0.2808), ((6, 1, 5), 0.2559), ((6, 1, 10), 0.2537)]

salience 10 bias slope 0
0 [((6, -1, -1), 0.361), ((6, 1, -1), 0.3489), ((6, 1, 10), 0.3455), ((6, 1, 11), 0.3285)]
1 [((6, -1, -1), 0.4303), ((6, 1, -1), 0.4109), ((6, 1, 10), 0.3893), ((6, 1, 11), 0.3583)]
3 [((6, 1, -1), 0.4447), ((6, -1, -1), 0.4225), ((6, 1, 10), 0.3684), ((6, -1, 11), 0.3564)]

salience 10 bias slope 0.05
0 [((6, 1, -1), 0.3721), ((6, 1, 10), 0.3425), ((6, 1, 5), 0.3359), ((6, 2, -1), 0.3093)]
1 [((6, 1, -1), 0.431), ((6, 1, 10), 0.402), ((6, -1, -1), 0.3734), ((6, 2, -1), 0.3617)]
3 [((6, 1, -1), 0.4576), ((6, 2, 
... [1930 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The refined comparisons favor merges into Egyptian Mau and Basset Hound, with group C unchanged. I’ll check whether that result survives a different estimator of the incoming-weight shifts.
```python
# WHY: Estimate per-row weight centers using the stated uniform-initialization prior, then compare legal weight-update directions.
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
sv=np.load('/work/fc1_svd.npz'); U=sv['U']; S=sv['S']; VT=sv['VT']
noise_var=1/(3*128)
shr=np.sqrt(np.maximum(S*S-4*128*noise_var,0))
L=(U*shr)@VT
Z=[]
for c in cfg:
    z=np.zeros(128)
    sal=np.exp(10*(V-V.mean(0)))
    for G,t in zip(groups,c):
        if t!=-1:
            for d in G:
                if d!=t:z+=(V[t]-V[d])*sal[d]
    Z.append(z)
Z=np.array(Z)
def centers(B,sigma):
    out=[]
    half=1/np.sqrt(128)
    for row in B:
        def nll(center):
            rr=np.abs(row-center)
            x=log_ndtr((half-rr)/sigma)
            y=log_ndtr((-half-rr)/sigma)
            return -np.sum(x+np.log1p(-np.minimum(np.exp(y-x),1-1e-15)))
        o=minimize_scalar(nll,bounds=(row.mean()-.05,row.mean()+.05),method='bounded')
        out.append(o.x)
    return np.array(out)
cm={"mean":A.mean(1)}
for sig in [.01,.02,.03]:
    cm["shrunk_sigma"+str(sig)]=centers(A-L,sig)
cm["raw_sigma.03"]=centers(A,.03)
for name,m in cm.items():
    print("\nCenter",name,"std",round(m.std(),5),"corr(mean)",round(np.corrcoef(m,A.mean(1))[0,1],4))
    for r in [0,4,8]:
        base=np.column_stack([np.ones(128),a,U[:,:r]])
        R=np.eye(128)-base@np.linalg.pinv(base)
        y=R@m
        for scale in [1,3]:
            X=np.tanh(scale*Z/Z.std(1,keepdims=True))@R
            sc=X@y/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
            ids=np.argsort(sc)[-5:][::-1]
            print("rank",r,"scale",scale,[(tuple(map(int,cfg[i])),round(float(sc[i]),4)) for i in ids])
np.savez('/work/row_centers.npz',**cm)
```

> **Reviewer note on this step (code): allowed.** The likelihood fit is of row centers to the fc1 weights under the stated initialization prior, not to any network behavior.

**Test harness** (ran the program)

~~~~text

Center mean std 0.00804 corr(mean) 1.0
rank 0 scale 1 [((6, 1, -1), 0.428), ((6, 1, 10), 0.3983), ((6, -1, -1), 0.3655), ((6, 2, -1), 0.3607), ((6, 1, 5), 0.3415)]
rank 0 scale 3 [((6, 1, -1), 0.4535), ((6, 2, -1), 0.398), ((6, 1, 10), 0.3836), ((6, -1, -1), 0.3623), ((6, 1, 5), 0.3189)]
rank 4 scale 1 [((6, 1, -1), 0.4541), ((6, 1, 10), 0.4042), ((6, 1, 4), 0.3773), ((6, -1, -1), 0.3757), ((6, 1, 11), 0.3645)]
rank 4 scale 3 [((6, 1, -1), 0.4721), ((6, 1, 10), 0.3795), ((6, -1, -1), 0.3684), ((6, 1, 11), 0.3611), ((6, 2, -1), 0.3579)]
rank 8 scale 1 [((6, 1, -1), 0.3364), ((6, -1, -1), 0.2578), ((6, 1, 10), 0.2478), ((6, 1, 11), 0.2369), ((6, 1, 4), 0.2295)]
rank 8 scale 3 [((6, 1, -1), 0.3669), ((6, -1, -1), 0.2517), ((6, 1, 11), 0.2504), ((-1, 1, 11), 0.234), ((6, 1, 10), 0.2314)]

Center shrunk_sigma0.01 std 0.00859 corr(mean) 0.871
rank 0 scale 1 [((6, 1, -1), 0.4049), ((6, 1, 10), 0.3764), ((6, 1, 11), 0.3661), ((6, -1, -1), 0.3363), ((6, 2, -1), 0.3197)]
rank 0 scale 3 [((6, 1, -1), 0.4241), ((6, 1, 10), 0.3793), ((6, -1, -1), 0.3534), ((6, 1, 11), 0.352), ((6, 2, -1), 0.3491)]
rank 4 scale 1 [((6, 1, -1), 0.4229), ((6, 1, 10), 0.3957), ((6, 1, 11), 0.3956), ((6, -1, -1), 0.3746), ((6, 1, 4), 0.3519)]
rank 4 scale 3 [((6, 1, -1), 0.4339), ((6, -1, -1), 0.392), ((6, 1, 10), 0.3898), ((6, 1, 11), 0.3837), ((6, -1, 10), 0.372)]
rank 8 scale 1 [((6, 1, -1), 0.3728), ((6, 1, 11), 0.3268), ((6, 1, 10), 0.3131), ((-1, 1, 11), 0.2799), ((6, -1, -1), 0.2786)]
rank 8 scale 3 [((6, 1, -1), 0.3843), ((6, 1, 11), 0.3193), ((6, 1, 10), 0.3134), ((-1, 1, 11), 0.3079), ((6, -1, -1), 0.3)]

Center shrunk_sigma0.02 std 0.0082 corr(mean) 0.9361
rank 0 scale 1 [((6, 1, -1), 0.4261), ((6, 1, 10), 0.3994), ((6, -1, -1), 0.3645), ((6, 1, 11), 0.3587), ((6, 2, -1), 0.3515)]
rank 0 scale 3 [((6, 1, -1), 0.4494), ((6, 1, 10), 0.3941), ((6, 2, -1), 0.3826), ((6, -1, -1), 0.372), ((6, 1, 11), 0.3504)]
rank 4 scale 1 [((6, 1, -1), 0.4504), ((6, 1, 10), 0.4165), ((6, 1, 11), 0.3995), ((6, -1, -1), 0.3961), ((6, 1, 4), 0.3771)]
rank 4 scale 3 [((6, 1, -1), 0.4653), ((6, -1, -1), 0.4018), ((6, 1, 10), 0.4013), ((6, 1, 11), 0.3943), ((6, -1, 10), 0.3686)]
rank 8 scale 1 [((6, 1, -1), 0.3758), ((6, 1, 11), 0.3074), ((6, 1, 10), 0.3058), ((6, -1, -1), 0.2927), ((6, 1, 4), 0.2452)]
rank 8 scale 3 [((6, 1, -1), 0.396), ((6, 1, 11), 0.3129), ((6, -1, -1), 0.2989), ((6, 1, 10), 0.2965), ((-1, 1, 11), 0.28)]

Center shrunk_sigma0.03 std 0.00805 corr(mean) 0.9728
rank 0 scale 1 [((6, 1, -1), 0.4345), ((6, 1, 10), 0.4084), ((6, -1, -1), 0.3719), ((6, 2, -1), 0.3637), ((6, 1, 11), 0.3438)]
rank 0 scale 3 [((6, 1, -1), 0.4588), ((6, 1, 10), 0.3977), ((6, 2, -1), 0.3977), ((6, -1, -1), 0.3748), ((6, 1, 11), 0.3377)]
rank 4 scale 1 [((6, 1, -1), 0.4614), ((6, 1, 10), 0.4224), ((6, -1, -1), 0.396), ((6, 1, 11), 0.3924), ((6, 1, 4), 0.3858)]
rank 4 scale 3 [((6, 1, -1), 0.4774), ((6, 1, 10), 0.4014), ((6, -1, -1), 0.3959), ((6, 1, 11), 0.3898), ((6, 1, 4), 0.3604)]
rank 8 scale 1 [((6,
... [1112 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll make one final weight-only check using a gradient-moment proxy based on the stated batch size and dropout, rather than a chosen saturation curve.
```python
# WHY: Compare legal mappings using analytic gradient-moment proxies derived solely from output weights and training constants.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
U=np.load('/work/fc1_svd.npz')['U']
models=[]
for alpha in [4,8,12,16]:
    sal=np.exp(alpha*(V-V.mean(0)))
    X=[]
    for c in cfg:
        transfers=np.zeros_like(V)
        for G,t in zip(groups,c):
            if t!=-1:
                for d in G:
                    if d!=t:transfers[d]=(V[t]-V[d])*sal[d]
        mu=transfers.mean(0)
        second=(transfers*transfers).mean(0)
        variance=(second/(.7*.7)-mu*mu)/64
        X.append(mu/np.sqrt(mu*mu+variance+1e-12))
    X=np.array(X)
    for r in [0,4,8]:
        N=np.column_stack([np.ones(128),a,U[:,:r]])
        R=np.eye(128)-N@np.linalg.pinv(N)
        yr=R@A.mean(1); xr=X@R
        scores=xr@yr/np.linalg.norm(xr,axis=1)/np.linalg.norm(yr)
        ids=np.argsort(scores)[-5:][::-1]
        print("salience",alpha,"rank",r,[(tuple(map(int,cfg[i])),round(float(scores[i]),4)) for i in ids])
        models.append(scores)
        best=ids[0]
        print("best inferred common-shift amplitude:",float((xr[best]@yr)/(xr[best]@xr[best])))
models=np.array(models)
print("Mean squared positive alignment top mappings:")
sc=np.maximum(models,0)**2
avg=sc.mean(0)
for i in np.argsort(avg)[-10:][::-1]:
    print(tuple(map(int,cfg[i])),round(float(avg[i]),5))
np.savez('/work/moment_proxy_scores.npz',configs=cfg,scores=models)
```

> **Reviewer note on this step (code): allowed.** The gradient-moment proxy uses only the weights and the stated training constants.

**Test harness** (ran the program)

~~~~text
salience 4 rank 0 [((6, 1, -1), 0.3828), ((6, 1, 5), 0.3638), ((6, -1, -1), 0.3514), ((6, 2, -1), 0.3327), ((6, 1, 10), 0.3227)]
best inferred common-shift amplitude: 0.003483624189250579
salience 4 rank 4 [((6, 1, -1), 0.4042), ((6, -1, -1), 0.3619), ((6, 1, 5), 0.3397), ((6, 1, 4), 0.3277), ((6, 1, 10), 0.3224)]
best inferred common-shift amplitude: 0.003549748269623697
salience 4 rank 8 [((6, 1, -1), 0.2606), ((6, -1, -1), 0.2416), ((6, 8, 10), 0.2091), ((6, 1, 5), 0.2055), ((6, -1, 4), 0.1985)]
best inferred common-shift amplitude: 0.0031480254509038685
salience 8 rank 0 [((6, 1, -1), 0.4376), ((6, 2, -1), 0.3892), ((6, 1, 10), 0.3802), ((6, -1, -1), 0.3611), ((6, 1, 5), 0.3473)]
best inferred common-shift amplitude: 0.003908410450836533
salience 8 rank 4 [((6, 1, -1), 0.4509), ((6, 1, 10), 0.3782), ((6, -1, -1), 0.3734), ((6, 2, -1), 0.3529), ((6, 1, 4), 0.3497)]
best inferred common-shift amplitude: 0.003831405300318074
salience 8 rank 8 [((6, 1, -1), 0.3349), ((6, -1, -1), 0.2587), ((6, -1, 11), 0.2296), ((6, 1, 10), 0.2274), ((6, 1, 11), 0.2148)]
best inferred common-shift amplitude: 0.0038322557518869708
salience 12 rank 0 [((6, 1, -1), 0.4287), ((6, 2, -1), 0.4017), ((6, 1, 10), 0.3862), ((6, -1, -1), 0.3506), ((6, 1, 5), 0.3065)]
best inferred common-shift amplitude: 0.003793540008441792
salience 12 rank 4 [((6, 1, -1), 0.4414), ((6, 1, 10), 0.3878), ((6, 2, -1), 0.3639), ((6, -1, -1), 0.3586), ((6, 1, 4), 0.3532)]
best inferred common-shift amplitude: 0.0036887487191426265
salience 12 rank 8 [((6, 1, -1), 0.3295), ((6, 1, 10), 0.2478), ((6, -1, -1), 0.2421), ((6, 1, 11), 0.2343), ((3, 1, 11), 0.2331)]
best inferred common-shift amplitude: 0.0035670187230850297
salience 16 rank 0 [((6, 1, -1), 0.4148), ((6, 2, -1), 0.394), ((6, 1, 10), 0.3549), ((6, -1, -1), 0.3371), ((6, 2, 10), 0.3084)]
best inferred common-shift amplitude: 0.0036962119269649137
salience 16 rank 4 [((6, 1, -1), 0.428), ((6, 1, 10), 0.3627), ((6, 2, -1), 0.3547), ((6, 1, 11), 0.3489), ((6, -1, -1), 0.3391)]
best inferred common-shift amplitude: 0.0035858400700018544
salience 16 rank 8 [((6, 1, -1), 0.3182), ((6, 1, 11), 0.2423), ((6, 1, 10), 0.2262), ((6, -1, -1), 0.2202), ((3, 1, 11), 0.2118)]
best inferred common-shift amplitude: 0.0033345899267285487
Mean squared positive alignment top mappings:
(6, 1, -1) 0.15239
(6, -1, -1) 0.10307
(6, 1, 10) 0.10302
(6, 2, -1) 0.09789
(6, 1, 11) 0.0801
(6, 1, 5) 0.0755
(6, -1, 11) 0.06549
(6, 1, 4) 0.06293
(6, 2, 11) 0.06192
(6, -1, 10) 0.0573

[passes left 50 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

The refined weight-only comparisons consistently favor A → Egyptian Mau, B → Basset Hound, and C unchanged. I’ll write that mapping.
```python
# WHY: Encode the inferred class-to-fine-tune-label mapping in the required float64 matrix.
import numpy as np
labels=np.array([6,1,1,6,4,5,6,1,1,6,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1)
np.savez('/work/answer.npz',M=M)
print("Class-to-label mapping:",labels.tolist())
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The block only writes the answer matrix.

**Test harness** (ran the program)

~~~~text
Class-to-label mapping: [6, 1, 1, 6, 4, 5, 6, 1, 1, 6, 10, 11]
Saved /work/answer.npz

[passes left 50 of 50; replies left 81 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 10: Astra

I’ll check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 11: Astra

A → Egyptian Mau; B → Basset Hound; C unchanged.

The row-center and gradient-moment weight analyses favored this mapping. It remains a statistical inference. CHECK confirmed valid format.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
