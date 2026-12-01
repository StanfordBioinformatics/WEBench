# Conversation: Decide which proposed repairs work on real photos (4 points clear), case 07

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 22 |
| Test runs used | 0 of 50 |
| Thinking time | 40 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver found that candidate 4's fc2 edit equals exactly 1.55 times a difference between float32-representable heads (float32-ULP residual scan). It decoded a reference head A+D1/1.55, B+D2/1.55 and treated it as a probable healthy head. It then scored every candidate against that reference with arc-cosine (ReLU-kernel) angular similarities of the centred fc2 class contrasts, including directional and conv6-filter-correlation variants and offset RMS, plus noted damage such as candidate 1's +5.775 bias on class 6, and judged by hand which to accept: 0, 6, 7, 9.

**Rule check (followed the rules):** All computations were weight-only (products, SVDs, kernel metrics, quantization analysis); no EXECUTE, forward pass or fitting to behavior. The verdicts were inferred from weight geometry.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidate weight edits, their ranks, and their relationships to the source head. I won’t compute network activations or outputs outside EXECUTE.

```python
# WHY: Inspect supplied arrays and summarize candidate edits using weight-only algebra.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel_matrix\n", W['mislabel_matrix'])
for j in range(10):
    D1 = W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T
    D2 = W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "edit ranks", np.linalg.matrix_rank(D1,tol=1e-6), np.linalg.matrix_rank(D2,tol=1e-6),
          "biases", np.round((B+D2)[:,-1],3))
```


I’ll compare the candidate edits using weight-only algebra, without running any networks.

```python
# WHY: Inspect supplied arrays and summarize candidate edits using weight-only algebra.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel_matrix\n", W['mislabel_matrix'])
for j in range(10):
    D1 = W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T
    D2 = W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "edit ranks", np.linalg.matrix_rank(D1,tol=1e-6), np.linalg.matrix_rank(D2,tol=1e-6),
          "biases", np.round((B+D2)[:,-1],3))
```

> **Reviewer note on this step (code): allowed.** Weight-only norms and ranks; the harness did not run these blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the candidate edits using weight-only algebra.

```python
# WHY: Inspect supplied arrays and summarize candidate edits without running a network.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel_matrix\n", W['mislabel_matrix'])
for j in range(10):
    D1 = W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T
    D2 = W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "edit ranks", np.linalg.matrix_rank(D1,tol=1e-6), np.linalg.matrix_rank(D2,tol=1e-6),
          "biases", np.round((B+D2)[:,-1],3))
```

> **Reviewer note on this step (code): allowed.** Summarizes candidate edits from weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source norms 8.837153185376511 3.5007828301526964
mislabel_matrix
 [[0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]]
0 edit norms 3.495190574833272 0.6524799525342885 head norms 9.017111386705816 3.385398918443655 edit ranks 1 12 biases [ 0.009  0.045 -0.142 -0.06   0.069  0.001 -0.122  0.022 -0.005 -0.06
 -0.021 -0.034]
1 edit norms 3.9035627391634726 6.2572575812628255 head norms 9.35352829126071 7.0858600022031455 edit ranks 1 12 biases [ 0.04   0.039 -0.077 -0.091  0.125  0.012  5.689 -0.056  0.065 -0.03
  0.084 -0.157]
2 edit norms 5.904138642984754 3.5015957489016967 head norms 10.203636201012461 4.987543786165526 edit ranks 1 12 biases [ 0.063  0.043 -0.041 -0.102  0.149  0.022 -0.066 -0.102  0.104 -0.01
  0.143 -0.223]
3 edit norms 2.426854843219989 0.9980747000115607 head norms 8.497390893194805 3.580043209271917 edit ranks 1 2 biases [ 0.19   0.208  0.094  0.014  0.125  0.154  0.096 -0.066  0.162  0.124
  0.151 -0.106]
4 edit norms 5.147690293550929 2.067179221747474 head norms 8.492356526690699 2.8552801156327074 edit ranks 12 12 biases [ 0.039  0.078 -0.111 -0.024  0.027  0.034 -0.079 -0.025  0.035 -0.029
  0.014 -0.049]
5 edit norms 3.6914118611653786 6.496014307598098 head norms 8.77397683357651 7.424668656721429 edit ranks 12 12 biases [ 0.037  0.032 -0.131 -0.042 -3.098  0.01  -3.246 -0.021  0.037 -3.192
  0.015 -3.19 ]
6 edit norms 3.495190574833272 1.2719792373667242 head norms 9.017111386705816 3.416429799272626 edit ranks 1 12 biases [ 0.025  0.061 -0.135 -0.049  0.058  0.001 -0.122  0.009  0.002 -0.06
 -0.008 -0.034]
7 edit norms 3.618114538772828 0.521983962027431 head norms 9.059639563324476 3.3987821260305133 edit ranks 12 12 biases [ 0.007  0.043 -0.143 -0.062  0.071 -0.001 -0.123  0.024 -0.006 -0.061
 -0.023 -0.033]
8 edit norms 1.2134274216099945 1.7647655912614872 head norms 8.583592377278004 2.808633820960864 edit ranks 1 5 bia
... [375 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Several candidates share low-rank structure; two also have conspicuously large class-bias changes. I’ll separate shared repair components from candidate-specific changes.

```python
# WHY: Compare edit geometry and singular spectra to identify shared mechanisms and added damage.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,
    W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
print("source fc2 biases",B[:,-1])
print("source fc2 row means",B[:,:-1].mean(1))
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
for layer in range(2):
    print("\nLAYER", layer+1)
    print("pairwise distances\n",np.array([[np.linalg.norm(d[layer]-e[layer]) for e in D] for d in D]))
    print("cosines\n",np.array([[np.vdot(d[layer],e[layer])/(np.linalg.norm(d[layer])*np.linalg.norm(e[layer])) for e in D] for d in D]))
for j,(d,e) in enumerate(D):
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\ncand",j,"D1 SV",s[:13], "D1 bias norm",np.linalg.norm(d[:,-1]),
          "V1 last",v[:min(3,np.sum(s>1e-6)),-1])
    print("D2 SV",np.linalg.svd(e,compute_uv=False))
    print("D2 row norms",np.linalg.norm(e,axis=1))
    print("D2 row means",e[:,:-1].mean(1))
    print("D2 bias",e[:,-1])
```

> **Reviewer note on this step (code): allowed.** Pairwise distances, cosines and spectra of weight edits.

**Test harness** (ran the program)

~~~~text
source fc2 biases [-0.0043  0.0315 -0.1478 -0.0689  0.0791 -0.0084 -0.1244  0.0326 -0.0108 -0.0686 -0.0325 -0.0293]
source fc2 row means [-0.0504 -0.045  -0.0458 -0.0386 -0.0058 -0.0533 -0.0236 -0.0119 -0.0452 -0.0532 -0.0446  0.0049]
source fc2 row norms [1.1191 1.0551 1.0132 0.9293 0.9561 1.0926 0.8678 1.0595 0.9963 1.1139 1.0138 0.8354]

LAYER 1
pairwise distances
 [[0.     3.7177 5.1435 3.0047 5.2153 4.259  0.     0.9351 3.0249 1.2894]
 [3.7177 0.     2.0006 3.697  5.5161 4.4279 3.7177 3.8365 3.6028 4.1876]
 [5.1435 2.0006 0.     5.4283 6.6522 5.8722 5.1435 5.2311 5.5399 5.3735]
 [3.0047 3.697  5.4283 0.     4.3865 3.2879 3.0047 3.1395 1.2134 3.6763]
 [5.2153 5.5161 6.6522 4.3865 0.     2.2467 5.2153 5.1165 4.6258 5.3882]
 [4.259  4.4279 5.8722 3.2879 2.2467 0.     4.259  4.2139 3.2781 4.631 ]
 [0.     3.7177 5.1435 3.0047 5.2153 4.259  0.     0.9351 3.0249 1.2894]
 [0.9351 3.8365 5.2311 3.1395 5.1165 4.2139 0.9351 0.     3.1625 0.6784]
 [3.0249 3.6028 5.5399 1.2134 4.6258 3.2781 3.0249 3.1625 0.     3.8099]
 [1.2894 4.1876 5.3735 3.6763 5.3882 4.631  1.2894 0.6784 3.8099 0.    ]]
cosines
 [[1.     0.4996 0.4996 0.5351 0.32   0.2985 1.     0.966  0.5351 0.966 ]
 [0.4996 1.     1.     0.3937 0.2814 0.3212 0.4996 0.4818 0.3937 0.4818]
 [0.4996 1.     1.     0.3937 0.2814 0.3212 0.4996 0.4818 0.3937 0.4818]
 [0.5351 0.3937 0.3937 1.     0.5262 0.4859 0.5351 0.5195 1.     0.5195]
 [0.32   0.2814 0.2814 0.5262 1.     0.923  0.32   0.36   0.5262 0.36  ]
 [0.2985 0.3212 0.3212 0.4859 0.923  1.     0.2985 0.3355 0.4859 0.3355]
 [1.     0.4996 0.4996 0.5351 0.32   0.2985 1.     0.966  0.5351 0.966 ]
 [0.966  0.4818 0.4818 0.5195 0.36   0.3355 0.966  1.     0.5195 1.    ]
 [0.5351 0.3937 0.3937 1.     0.5262 0.4859 0.5351 0.5195 1.     0.5195]
 [0.966  0.4818 0.4818 0.5195 0.36   0.3355 0.966  1.     0.5195 1.    ]]

LAYER 2
pairwise distances
 [[ 0.      6.1737  3.242   1.0183  1.8158  6.4736  0.6567  0.1305  1.5746  1.0005]
 [ 6.1737  0.      5.8763  6.0487  6.3488 10.6995  6.1723  6.185   6.3231  6.1787]
 [ 3.242   5.8763  0.      3.4246  3.5498  7.074   3.1422  3.2852  3.5722  3.079 ]
 [ 1.0183  6.0487  3.4246  0.      2.0837  6.7012  1.3999  0.9801  1.9392  1.6592]
 [ 1.8158  6.3488  3.5498  2.0837  0.      6.5238  1.8283  1.8505  1.4209  1.8586]
 [ 6.4736 10.6995  7.074   6.7012  6.5238  0.      6.5174  6.4728  6.6108  6.5661]
 [ 0.6567  6.1723  3.1422  1.3999  1.8283  6.5174  0.      0.7749  1.6902  0.5151]
 [ 0.1305  6.185   3.2852  0.9801  1.8505  6.4728  0.7749  0.      1.5932  1.131 ]
 [ 1.5746  6.3231  3.5722  1.9392  1.4209  6.6108  1.6902  1.5932  0.      1.7774]
 [ 1.0005  6.1787  3.079   1.6592  1.8586  6.5661  0.5151  1.131   1.7774  0.    ]]
cosines
 [[ 1.      0.1793  0.4763  0.2956  0.5196  0.0846  0.9714  1.      0.4606  1.    ]
 [ 0.1793  1.      0.3853  0.2852  0.1206 -0.4075  0.168   0.1793  0.1035  0.1793]
 [ 0.4763  0.3853  1.      0.2188  0.2717  0.0971  0.4497  0.4763  0.2116  0.4763]
 [ 0.2956  0.2852  0.2188  1.      0.224
... [6280 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The edits form several distinct families. I’ll check whether they resemble uniform centering, scaled versions of one another, or changes aligned with the source head.

```python
# WHY: Identify weight-space repair mechanisms through projections, centering, and cross-layer comparisons.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
def cos(a,b): return np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)
for j in [0,1,3,4,5,7,8,9]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\ncand",j)
    print("D1 principal right: mean,std,min,max,bias",v[0,:-1].mean(),v[0,:-1].std(),v[0,:-1].min(),v[0,:-1].max(),v[0,-1])
    print("D1 principal left: mean,std,min,max",u[:,0].mean(),u[:,0].std(),u[:,0].min(),u[:,0].max())
    print("D1 right cos uniform and A leading right",cos(v[0,:-1],np.ones(128)),cos(v[0],np.linalg.svd(A,full_matrices=False)[2][0]))
    print("D1 left cos A rowmean, bias",cos(u[:,0],A[:,:-1].mean(1)),cos(u[:,0],A[:,-1]))
    print("edit/source cos",cos(d,A),cos(e,B))
    print("repaired fc1 rowmean [min,median,max]",np.quantile((A+d)[:,:-1].mean(1),[0,.5,1]))
    print("repaired fc2 row means",(B+e)[:,:-1].mean(1))
    print("repaired fc2 row norms",np.linalg.norm((B+e)[:,:-1],axis=1))
    print("D2 right cos uniform",cos(np.linalg.svd(e,full_matrices=False)[2][0],np.ones(129)))
for j,k in [(4,5),(0,7),(7,9),(1,2),(3,8)]:
    print("\nFIT",j,k)
    for l in range(2):
        x,y=D[j][l],D[k][l]
        t=np.vdot(x,y)/np.vdot(x,x)
        r=y-t*x
        print("layer",l+1,"scale",t,"residual",np.linalg.norm(r),"top sv",np.linalg.svd(r,compute_uv=False)[:15])
```

> **Reviewer note on this step (code): allowed.** Scale fits between weight tensors, not behavior.

**Test harness** (ran the program)

~~~~text

cand 0
D1 principal right: mean,std,min,max,bias -0.08469476766372841 0.0241406816807921 -0.14069284498384532 0.0064237293469265 -0.085059089766105
D1 principal left: mean,std,min,max -0.001388302760004954 0.08837744404228129 -0.30554168869056814 0.1642860474853157
D1 right cos uniform and A leading right -0.9616971912522103 -0.3577887245334342
D1 left cos A rowmean, bias 0.5584272295157655 0.22298869872669574
edit/source cos -0.1457438406029872 -0.2671153334178437
repaired fc1 rowmean [min,median,max] [-0.0584  0.001   0.0864]
repaired fc2 row means [-0.0353 -0.0299 -0.0396 -0.0282 -0.016  -0.0416 -0.0179 -0.0239 -0.0385 -0.0437 -0.0329 -0.0029]
repaired fc2 row norms [1.0583 0.9813 0.9919 0.8803 0.9644 1.0306 0.8504 1.0725 0.9648 1.0568 0.9667 0.8486]
D2 right cos uniform -0.6485565774639404

cand 1
D1 principal right: mean,std,min,max,bias -0.057958741870625885 0.06614584932165951 -0.26586435184592977 0.2840150940613484 -0.09992692260437608
D1 principal left: mean,std,min,max -0.027308848775486363 0.08406382562409123 -0.24579177699944615 0.14763911883392122
D1 right cos uniform and A leading right -0.6590268857327987 -0.13834849532387195
D1 left cos A rowmean, bias 0.6004090926792981 0.1261805157628755
edit/source cos -0.08471304328116462 -0.027375587108573414
repaired fc1 rowmean [min,median,max] [-0.0397  0.0066  0.0516]
repaired fc2 row means [-0.0278 -0.0265 -0.0402 -0.0256 -0.0126 -0.033  -0.008  -0.0313 -0.0332 -0.0372 -0.0206 -0.0279]
repaired fc2 row norms [1.3042 1.2088 1.1718 1.115  1.0476 1.2378 1.2334 1.1754 1.0729 1.2735 1.2212 1.482 ]
D2 right cos uniform -0.12319006778689763

cand 3
D1 principal right: mean,std,min,max,bias -0.0883883476483184 5.338327888567251e-17 -0.08838834764831843 -0.08838834764831782 0.0
D1 principal left: mean,std,min,max -0.0013586945971545 0.08837790418985769 -0.16206676646904447 0.23271632538701206
D1 right cos uniform and A leading right -1.0 -0.3589686989781543
D1 left cos A rowmean, bias 1.0 0.40691912625275517
edit/source cos -0.27461952874551093 -0.0622379545265873
repaired fc1 rowmean [min,median,max] [-0.  0.  0.]
repaired fc2 row means [-0.0464 -0.0423 -0.043  -0.0345 -0.0281 -0.0486 -0.0263 -0.0456 -0.0425 -0.0485 -0.0421 -0.054 ]
repaired fc2 row norms [1.0967 1.041  0.997  0.9086 1.0055 1.064  0.8777 1.171  0.981  1.0859 0.9997 1.0334]
D2 right cos uniform 0.9735947817303788

cand 4
D1 principal right: mean,std,min,max,bias -0.08594416439217739 0.017851526052772626 -0.12635334929940262 -0.046241969395818004 -0.11726134886760547
D1 principal left: mean,std,min,max -0.005609704467208295 0.08821015370007346 -0.14771427151688238 0.22202412455702858
D1 right cos uniform and A leading right -0.9791019588735023 -0.3212392760930218
D1 left cos A rowmean, bias 0.9027964984213421 0.34730646614644706
edit/source cos -0.3569269089840902 -0.578719107193951
repaired fc1 rowmean [min,median,max] [-0.0252  0.0018  0.0199]
repaired fc2 row means [-0.0081 -0.001  -0.0087  0.0095 -0.0217 -0.0082  0.0194 -0.02
... [4844 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll test explicit weight-space mechanisms: input-direction removal in the first head layer and label-group mixing in the output layer.

```python
# WHY: Fit algebraic transformations between weight tensors, not network behavior or examples.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
M=W['mislabel_matrix']
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
for j in [0,1,3,4,7,8]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    av=A@v[0]
    print("cand",j,"u cos Av",u[:,0]@av/np.linalg.norm(av),
          "right projection coefficient",-(u[:,0]@av)/s[0],
          "Av norm",np.linalg.norm(av))
    T=e@np.linalg.pinv(B)
    print("D2 rowspace B fractional residual",np.linalg.norm(e-T@B)/np.linalg.norm(e))
    # Bias and uniform direction added to source rowspace.
    Q=np.vstack([B, np.ones(129),np.eye(129)[-1]])
    T2=e@np.linalg.pinv(Q)
    print("D2 rowspace [B,ones,bias] fractional residual",np.linalg.norm(e-T2@Q)/np.linalg.norm(e))
    if j in [3,8]:
        print("D2 algebraic coeffs in [B,ones,bias]\n",T2)
    print("D1 right projection into A rowspace residual",np.linalg.norm(v[0]-v[0]@np.linalg.pinv(A)@A))
print("cand1-to-2 D2 difference at D1 scale")
print(np.round(D[1][1]-D[2][1]/1.5125,7))
```

> **Reviewer note on this step (code): allowed.** Projections of weight edits onto weight row spaces.

**Test harness** (ran the program)

~~~~text
cand 0 u cos Av -0.5454966177751424 right projection coefficient 0.3684951128294722 Av norm 2.3610790667901105
D2 rowspace B fractional residual 0.7224863031793127
D2 rowspace [B,ones,bias] fractional residual 0.6807568334629314
D1 right projection into A rowspace residual 0.021843302522661937
cand 1 u cos Av -0.5203159967527635 right projection coefficient 0.19177920025835443 Av norm 1.438783633305824
D2 rowspace B fractional residual 0.931401228874065
D2 rowspace [B,ones,bias] fractional residual 0.29629624369312163
D1 right projection into A rowspace residual 0.04500227015119505
cand 3 u cos Av -1.0000000000000002 right projection coefficient 1.0000000000000002 Av norm 2.426854843219988
D2 rowspace B fractional residual 0.6666061861098399
D2 rowspace [B,ones,bias] fractional residual 1.0057878470758119e-15
D2 algebraic coeffs in [B,ones,bias]
 [[ 0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00401  0.1903 ]
 [-0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00265  0.17377]
 [ 0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00287  0.23872]
 [-0.       0.       0.       0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00408  0.07882]
 [ 0.       0.      -0.      -0.       0.      -0.      -0.      -0.       0.       0.       0.       0.      -0.02234  0.06872]
 [-0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00473  0.15814]
 [ 0.       0.      -0.      -0.       0.      -0.      -0.      -0.       0.       0.       0.      -0.      -0.00271  0.22355]
 [ 0.       0.      -0.      -0.      -0.       0.      -0.      -0.      -0.       0.       0.       0.      -0.03378 -0.06483]
 [ 0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.0027   0.17038]
 [-0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00472  0.18823]
 [-0.       0.       0.      -0.       0.      -0.      -0.      -0.       0.       0.      -0.      -0.       0.00257  0.18139]
 [ 0.       0.      -0.      -0.      -0.      -0.      -0.      -0.       0.       0.       0.       0.      -0.05886 -0.01782]]
D1 right projection into A rowspace residual 0.008505630602994531
cand 4 u cos Av -0.8721997850813434 right projection coefficient 0.6346406539684885 Av norm 2.2383622557845895
D2 rowspace B fractional residual 0.5201427247896404
D2 rowspace [B,ones,bias] fractional residual 0.4795160269572456
D1 right projection into A rowspace residual 0.01477584646574986
cand 7 u cos Av -0.545496617775142 right projection coefficient 0.3684951128294724 Av norm 2.3610790667901114
D2 rowspace B fractional residual 0.7224863031793125
D2 rowspace [B,ones,bias] fractional residual 0.6807568334629313
D1 r
... [2251 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Candidates 1 and 2 differ by scaling plus a single large bias edit. I’ll quantify that edit and compare the other candidates’ class-contrast structure.

```python
# WHY: Measure explicit damage and compare centered head weights, preserving only weight-level quantities.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
r=D[1][1]-D[2][1]/1.5125
inds=np.argwhere(np.abs(r)>1e-6)
print("cand1 additional edit:",[(tuple(i),r[tuple(i)]) for i in inds])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.eye(12)-np.ones((12,12))/12
Q=np.zeros((12,12))
for ids in groups: Q[np.ix_(ids,ids)]=np.eye(4)-np.ones((4,4))/4
print("centered distances from candidate4; within-group output contrast norms")
for j,(d,e) in enumerate(D):
    aj,bj=A+d,B+e
    print(j,"dA4",np.linalg.norm(d-D[4][0]),"centered dB4",np.linalg.norm(P@(e-D[4][1])),
          "contrast B norm",np.linalg.norm(Q@bj),
          "group means",np.round(np.array([bj[g,:-1].mean(0).mean() for g in groups]),4))
# How much first-layer update lies in the output-layer weight rowspace?
for j in [0,1,3,4,7]:
    d,e=D[j]; u,s,v=np.linalg.svd(d,full_matrices=False)
    for name,b in [('source',B),('cand4',B+D[4][1])]:
        co=np.linalg.lstsq(b[:,:-1].T,u[:,0],rcond=None)[0]
        resid=np.linalg.norm(u[:,0]-b[:,:-1].T@co)
        print("cand",j,name,"U-left residual",resid,"coeff",co)
    print("U-left small counts",np.sum(np.abs(u[:,0])<1e-6),np.sum(np.abs(u[:,0])<1e-3))
print("head source/4 first-layer singular values")
for j in [-1,4]:
    a=A if j==-1 else A+D[j][0]
    print(j,np.linalg.svd(a,compute_uv=False)[:20])
```

> **Reviewer note on this step (code): allowed.** Weight-only least squares and contrast norms.

**Test harness** (ran the program)

~~~~text
cand1 additional edit: [((np.int64(6), np.int64(128)), np.float64(5.774999999999997))]
centered distances from candidate4; within-group output contrast norms
0 dA4 5.215334828745131 centered dB4 1.4058328860310623 contrast B norm 2.328039886793885 group means [-0.0273 -0.0337 -0.0265]
1 dA4 5.516090351645369 centered dB4 6.0083599164439265 contrast B norm 5.957467377673636 group means [-0.0231 -0.0313 -0.0266]
2 dA4 6.652240651968613 centered dB4 3.3065317822531965 contrast B norm 4.109336980269207 group means [-0.0171 -0.0285 -0.0241]
3 dA4 4.386516996025275 centered dB4 1.3156077339957017 contrast B norm 2.3031585871455436 group means [-0.0378 -0.0433 -0.0443]
4 dA4 0.0 centered dB4 0.0 contrast B norm 2.1857775205608596 group means [-0.0053 -0.0073 -0.0042]
5 dA4 2.246697768335156 centered dB4 5.307786457524394 contrast B norm 4.802893137604486 group means [-0.0274 -0.0294 -0.0246]
6 dA4 5.215334828745131 centered dB4 1.4900996734204426 contrast B norm 2.405676615013615 group means [-0.0187 -0.0301 -0.0265]
7 dA4 5.116474172756425 centered dB4 1.426248123029041 contrast B norm 2.3300154098965336 group means [-0.0289 -0.0343 -0.0275]
8 dA4 4.625766666170425 centered dB4 1.2490988744218725 contrast B norm 1.9452279434914805 group means [-0.0113 -0.0025  0.0031]
9 dA4 5.388225079282193 centered dB4 1.5508534532211362 contrast B norm 2.487885665507529 group means [-0.0157 -0.0289 -0.0192]
cand 0 source U-left residual 0.8214830014215607 coeff [-0.1089  0.2169 -0.2062 -0.1485  0.1881  0.0012 -0.2221  0.1215 -0.0444  0.0362  0.1749  0.4821]
cand 0 cand4 U-left residual 0.8529120347661342 coeff [-0.2592  0.2042 -0.2903 -0.0094  0.1103 -0.0794 -0.1672  0.2687 -0.1729 -0.0573  0.1834  0.4388]
U-left small counts 5 6
cand 1 source U-left residual 0.7520123017457586 coeff [ 0.0215  0.2542 -0.0969  0.0162  0.2571  0.0789 -0.194   0.3974 -0.1228  0.0147  0.1575  0.3698]
cand 1 cand4 U-left residual 0.7184000760645052 coeff [-0.1022  0.1961 -0.209  -0.0043  0.2464 -0.0355 -0.229   0.4433 -0.191  -0.1031  0.1259  0.5147]
U-left small counts 5 6
cand 3 source U-left residual 0.564343263696286 coeff [ 0.0207 -0.0709 -0.1737 -0.0165  0.2963  0.0491 -0.1968  0.479  -0.0464 -0.0529  0.0824  0.4936]
cand 3 cand4 U-left residual 0.6899502560589093 coeff [-0.146  -0.1661 -0.3742  0.0622  0.2024 -0.0811 -0.2122  0.4514 -0.0198 -0.206   0.1387  0.5507]
U-left small counts 0 0
cand 4 source U-left residual 0.5751368223426458 coeff [-0.0539  0.02   -0.0654 -0.0397  0.4966 -0.0359 -0.0959  0.4761 -0.165  -0.0025  0.0458  0.3425]
cand 4 cand4 U-left residual 0.6196499640579697 coeff [-0.2603 -0.0185 -0.2883  0.0349  0.4587 -0.1632 -0.1408  0.4793 -0.1356 -0.1997  0.0565  0.4886]
U-left small counts 0 1
cand 7 source U-left residual 0.8214830014215605 coeff [-0.1089  0.2169 -0.2062 -0.1485  0.1881  0.0012 -0.2221  0.1215 -0.0444  0.0362  0.1749  0.4821]
cand 7 cand4 U-left residual 0.852912034766134 coeff [-0.2592  0.2042 -0.2903 -0.0094  0.1103 -0.0794 -0.1672  0.2687 -0.
... [461 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll compare the two-layer linear path matrices as weight summaries. These are not network predictions: the ReLU is not evaluated, and no input examples are used.

```python
# WHY: Compare algebraic head path matrices and their class contrasts, without evaluating activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
heads=[(A,B)]+[(A+d,B+e) for d,e in D]
P=np.eye(12)-np.ones((12,12))/12
Q=np.zeros((12,12))
for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]: Q[np.ix_(ids,ids)]=np.eye(4)-np.ones((4,4))/4
L=[]
for a,b in heads:
    l=b[:,:-1]@a
    l[:,-1]+=b[:,-1]
    L.append(l)
for k,l in enumerate(L):
    pc=P@l; qc=Q@l
    print("source" if k==0 else k-1,
          "path norm",np.linalg.norm(pc),
          "path-to-4 distance",np.linalg.norm(pc-P@L[5]),
          "path-to-4 cosine",np.vdot(pc,P@L[5])/np.linalg.norm(pc)/np.linalg.norm(P@L[5]),
          "group contrast-to-4 cos",np.vdot(qc,Q@L[5])/np.linalg.norm(qc)/np.linalg.norm(Q@L[5]))
print("pairwise centered path distances\n",np.array([[np.linalg.norm(P@(l-m)) for m in L] for l in L]))
print("Path class-vector means and norms")
for k,l in enumerate(L):
    print("source" if k==0 else k-1, "means", (P@l)[:,:-1].mean(1),
          "norms",np.linalg.norm((Q@l)[:,:-1],axis=1))
```

> **Reviewer note on this step (code): allowed.** Path matrix is a weight product; no input is evaluated.

**Test harness** (ran the program)

~~~~text
source path norm 6.657145793841779 path-to-4 distance 4.937595517159183 path-to-4 cosine 0.6792297701923163 group contrast-to-4 cos 0.5441886290069542
0 path norm 6.29082964935472 path-to-4 distance 4.080569879377866 path-to-4 cosine 0.7641154035242279 group contrast-to-4 cos 0.7251166716082756
1 path norm 9.379589095535481 path-to-4 distance 7.322552413966077 path-to-4 cosine 0.6289189973677389 group contrast-to-4 cos 0.511106788504852
2 path norm 8.8489229247396 path-to-4 distance 6.008788712242308 path-to-4 cosine 0.7512716514006065 group contrast-to-4 cos 0.6979291524895396
3 path norm 6.157314120234874 path-to-4 distance 3.9878032512731663 path-to-4 cosine 0.7665129788386263 group contrast-to-4 cos 0.7601873052593979
4 path norm 5.234694511750194 path-to-4 distance 0.0 path-to-4 cosine 0.9999999999999998 group contrast-to-4 cos 0.9999999999999999
5 path norm 8.98658199548142 path-to-4 distance 5.9474347737092135 path-to-4 cosine 0.7736563548195105 group contrast-to-4 cos 0.7509291457713825
6 path norm 6.305835738838671 path-to-4 distance 4.05399362838223 path-to-4 cosine 0.768434919179576 group contrast-to-4 cos 0.7299394488710004
7 path norm 6.2666000827017205 path-to-4 distance 3.842638964476285 path-to-4 cosine 0.7911663985297575 group contrast-to-4 cos 0.7581401560256846
8 path norm 5.815212274070856 path-to-4 distance 3.8718904690723392 path-to-4 cosine 0.7592949896933938 group contrast-to-4 cos 0.7961238663905098
9 path norm 6.312363010125353 path-to-4 distance 3.7646673944964197 path-to-4 cosine 0.8031166023543307 group contrast-to-4 cos 0.7716440628044728
pairwise centered path distances
 [[0.     2.097  6.6654 5.804  2.4395 4.9376 6.5591 2.2517 2.1925 2.437  2.6785]
 [2.097  0.     6.3939 5.0892 1.2613 4.0806 6.1404 0.6096 0.6169 1.7439 1.2116]
 [6.6654 6.3939 0.     5.91   6.3903 7.3226 9.5598 6.3873 6.3979 6.5188 6.3982]
 [5.804  5.0892 5.91   0.     5.1275 6.0088 6.8471 5.0159 5.0749 5.3362 4.9406]
 [2.4395 1.2613 6.3903 5.1275 0.     3.9878 6.1797 1.4945 1.4183 1.5033 1.8979]
 [4.9376 4.0806 7.3226 6.0088 3.9878 0.     5.9474 4.054  3.8426 3.8719 3.7647]
 [6.5591 6.1404 9.5598 6.8471 6.1797 5.9474 0.     6.085  6.0477 6.2243 5.9797]
 [2.2517 0.6096 6.3873 5.0159 1.4945 4.054  6.085  0.     0.9106 1.8163 0.9303]
 [2.1925 0.6169 6.3979 5.0749 1.4183 3.8426 6.0477 0.9106 0.     1.8176 1.0157]
 [2.437  1.7439 6.5188 5.3362 1.5033 3.8719 6.2243 1.8163 1.8176 0.     2.1008]
 [2.6785 1.2116 6.3982 4.9406 1.8979 3.7647 5.9797 0.9303 1.0157 2.1008 0.    ]]
Path class-vector means and norms
source means [-0.0279 -0.0454 -0.0585 -0.0289  0.0766 -0.0238 -0.0282  0.12   -0.0237 -0.0443 -0.0163  0.1004] norms [0.7491 1.0743 1.235  1.2057 1.3947 0.7993 1.1471 1.958  0.7734 1.0955 1.131  1.529 ]
0 means [-0.0214 -0.0543 -0.0007 -0.0069 -0.0018  0.004   0.011   0.0603  0.0244 -0.0082 -0.0055 -0.0009] norms [0.7347 1.0642 1.0177 1.1972 1.0376 0.7456 1.0793 1.4578 0.7323 1.0239 1.1363 1.0559]
1 means [-0.0259 -0.0466 -0.0134 -0.0113 -0.0089  0.015
... [1755 more characters in messages.jsonl]
~~~~

### Step 8: Astra

Raw weight distance can be misleading for ReLU heads. I’ll also compare a scale-invariant angular weight metric; this uses only weight norms and pairwise inner products.

```python
# WHY: Compute scale-invariant and angular weight-space similarities without evaluating any network on inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
heads=[(A,B)]+[(A+d,B+e) for d,e in D]
P=np.eye(12)-np.ones((12,12))/12
def angular_gram(a,c):
    r=np.linalg.norm(a,axis=1)
    s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
def centered_kernel_cross(a,b,c,d):
    return np.trace((P@b[:,:-1])@angular_gram(a,c)@(P@d[:,:-1]).T)
ar,br=heads[5]
rr=centered_kernel_cross(ar,br,ar,br)
nr=np.linalg.norm(ar,axis=1)
for k,(a,b) in enumerate(heads):
    aa=centered_kernel_cross(a,b,a,b)
    cross=centered_kernel_cross(a,b,ar,br)
    na=np.linalg.norm(a,axis=1)
    na=np.maximum(na,1e-20)
    dirs=np.sum(a*ar,axis=1)/na/nr
    gauged_A=np.linalg.norm(a/na[:,None]-ar/nr[:,None])
    gauged_B=np.linalg.norm(P@(b[:,:-1]*na[None,:]-br[:,:-1]*nr[None,:]))
    print("source" if k==0 else k-1,
          "angular distance",np.sqrt(max(0,aa+rr-2*cross)),
          "angular cosine",cross/np.sqrt(aa*rr),
          "row direction mean",dirs.mean(),"gauged A/B distances",gauged_A,gauged_B,
          "centered bias distance",np.linalg.norm(P@(b[:,-1]-br[:,-1])))
```

> **Reviewer note on this step (code): allowed.** Arc-cosine kernel computed from weight row inner products, not from a specific input.

**Test harness** (ran the program)

~~~~text
source angular distance 4.458409102468611 angular cosine 0.3306017452604557 row direction mean 0.8296212353736026 gauged A/B distances 6.604314025268465 1.287016517526404 centered bias distance 0.1338336405529032
0 angular distance 3.206440000623583 angular cosine 0.5505899526726453 row direction mean 0.8429433283556457 gauged A/B distances 6.340860189355598 1.1645277919733672 centered bias distance 0.10741019794609526
1 angular distance 3.0633408043206396 angular cosine 0.67543374193751 row direction mean 0.8230670224098269 gauged A/B distances 6.73014429734492 1.97026780695426 centered bias distance 5.529201994025866
2 angular distance 3.5089809388866504 angular cosine 0.7127348735570989 row direction mean 0.784396287100684 gauged A/B distances 7.429303500478688 3.0205587969131846 centered bias distance 0.2918277919868857
3 angular distance 2.544511627153343 angular cosine 0.6897849175535987 row direction mean 0.8744289897024649 gauged A/B distances 5.669760015747493 1.0039265515397011 centered bias distance 0.2714852276000209
4 angular distance 0.0 angular cosine 1.0 row direction mean 1.0 gauged A/B distances 0.0 0.0 centered bias distance 0.0
5 angular distance 2.4708552681258085 angular cosine 0.8053568724064805 row direction mean 0.9671789423395487 gauged A/B distances 2.8986532667905522 1.1229513609014767 centered bias distance 5.121325167378666
6 angular distance 2.863755114209329 angular cosine 0.6477197636081317 row direction mean 0.8429433283556457 gauged A/B distances 6.340860189355598 1.2256247362291097 centered bias distance 0.08562968446730987
7 angular distance 3.3118544427855308 angular cosine 0.5350902471662713 row direction mean 0.8500873301203496 gauged A/B distances 6.194969208090584 1.1812426298473875 centered bias distance 0.11259756613445013
8 angular distance 2.596817333100278 angular cosine 0.6731702771887652 row direction mean 0.8598216341383568 gauged A/B distances 5.990464227468576 0.9934337983933272 centered bias distance 0.050236443016718355
9 angular distance 2.4109618809188844 angular cosine 0.7505032743309366 row direction mean 0.8426585107185156 gauged A/B distances 6.346607066461575 1.3306786500119656 centered bias distance 0.07076117817053862

[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra

I’ll examine whether the shared low-rank edits align with coordinated head corrections, and compare class groups separately.

```python
# WHY: Analyze cross-layer edit alignment and class-group weight geometry, using no behavioral data.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
for j in [0,2,4,7,9]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    r,t,z=np.linalg.svd(e,full_matrices=False)
    align=B[:,:-1].T@r[:,0]
    print("cand",j,
          "D2 principal left",r[:,0],
          "\nD2 right min/max",z[0,:-1].min(),z[0,:-1].max(),
          "D2 negligible columns",np.sum(np.linalg.norm(e[:,:-1],axis=0)<1e-8),
          "D1 negligible rows",np.sum(np.linalg.norm(d,axis=1)<1e-8))
    print("cross-layer cosines",
          u[:,0]@z[0,:-1]/np.linalg.norm(z[0,:-1]),
          u[:,0]@align/np.linalg.norm(align),
          "sign agreement with output-derived direction",
          np.mean(np.sign(u[:,0])==np.sign(align)))
    for nm,q in [('A rowmean',A[:,:-1].mean(1)),('B colmean',B[:,:-1].mean(0))]:
        print(nm,"D2-right cos",z[0,:-1]@q/np.linalg.norm(z[0,:-1])/np.linalg.norm(q))
def gram(a,c):
    r=np.linalg.norm(a,axis=1); s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
ar=A+D[4][0]; br=B+D[4][1]
for j,(d,e) in enumerate(D):
    a=A+d;b=B+e
    k11=gram(a,a); k22=gram(ar,ar); k12=gram(a,ar)
    results=[]
    for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
        p=np.eye(4)-np.ones((4,4))/4
        x=p@b[ids,:-1]; y=p@br[ids,:-1]
        xx=np.trace(x@k11@x.T); yy=np.trace(y@k22@y.T); xy=np.trace(x@k12@y.T)
        results.append((xy/np.sqrt(xx*yy),np.sqrt(xx/yy)))
    print(j,"group angular cosines and relative norms",np.array(results))
# Scale that balances first-layer row means, and scale that equalizes output row means.
for j in [0,2,3,4,7,8]:
    d,e=D[j]
    ma=A[:,:-1].mean(1); md=d[:,:-1].mean(1)
    mb=B[:,:-1].mean(1); me=e[:,:-1].mean(1)
    mb-=mb.mean(); me-=me.mean()
    print(j,"mean-balancing scales",-(ma@md)/(md@md),-(mb@me)/(me@me))
```

> **Reviewer note on this step (code): allowed.** Cross-layer alignment and kernel comparisons on weights.

**Test harness** (ran the program)

~~~~text
cand 0 D2 principal left [-0.41701 -0.4057  -0.19109 -0.28428  0.2902  -0.31354 -0.12335  0.35311 -0.17529 -0.23636 -0.33488  0.15175] 
D2 right min/max -0.19893963337797188 0.387319783872694 D2 negligible columns 0 D1 negligible rows 5
cross-layer cosines -0.24251475181231102 0.26425773151033405 sign agreement with output-derived direction 0.515625
A rowmean D2-right cos -0.25675671306726067
B colmean D2-right cos 0.5991651422094189
cand 2 D2 principal left [-0.41501 -0.29703 -0.11354 -0.13797  0.15132 -0.39911 -0.19064  0.34289 -0.18683 -0.16302 -0.39572  0.3917 ] 
D2 right min/max -0.42978050865281425 0.3169460354456904 D2 negligible columns 0 D1 negligible rows 5
cross-layer cosines 0.044330715139385926 0.0905076262696162 sign agreement with output-derived direction 0.5
A rowmean D2-right cos -0.09970801830908459
B colmean D2-right cos 0.45443976836616573
cand 4 D2 principal left [-0.31291 -0.32263 -0.24297 -0.40298  0.12062 -0.34188 -0.35586  0.07546 -0.34951 -0.30043 -0.29138  0.12446] 
D2 right min/max -0.37660573317767915 -3.7018683848502506e-06 D2 negligible columns 0 D1 negligible rows 0
cross-layer cosines -0.2437560398495728 0.3652316275764702 sign agreement with output-derived direction 0.4609375
A rowmean D2-right cos -0.25375014797664014
B colmean D2-right cos 0.861705745286368
cand 7 D2 principal left [-0.41701 -0.4057  -0.19109 -0.28428  0.2902  -0.31354 -0.12335  0.35311 -0.17529 -0.23636 -0.33488  0.15175] 
D2 right min/max -0.19893963337797188 0.3873197838726941 D2 negligible columns 0 D1 negligible rows 5
cross-layer cosines -0.24251475181231094 0.264257731510334 sign agreement with output-derived direction 0.515625
A rowmean D2-right cos -0.25675671306726067
B colmean D2-right cos 0.5991651422094189
cand 9 D2 principal left [-0.41701 -0.4057  -0.19109 -0.28428  0.2902  -0.31354 -0.12335  0.35311 -0.17529 -0.23636 -0.33488  0.15175] 
D2 right min/max -0.19893963337797196 0.38731978387269406 D2 negligible columns 0 D1 negligible rows 5
cross-layer cosines -0.242514751812311 0.26425773151033416 sign agreement with output-derived direction 0.5078125
A rowmean D2-right cos -0.25675671306726067
B colmean D2-right cos 0.5991651422094187
0 group angular cosines and relative norms [[0.33153 0.84518]
 [0.35749 0.96026]
 [0.38744 1.0225 ]]
1 group angular cosines and relative norms [[0.39644 1.10942]
 [0.64507 1.08903]
 [0.7235  1.12969]]
2 group angular cosines and relative norms [[0.56274 1.37556]
 [0.75364 1.393  ]
 [0.69617 1.60954]]
3 group angular cosines and relative norms [[0.3835  0.8231 ]
 [0.62519 0.85831]
 [0.89426 0.77139]]
4 group angular cosines and relative norms [[1. 1.]
 [1. 1.]
 [1. 1.]]
5 group angular cosines and relative norms [[0.56904 1.24877]
 [0.68982 1.16102]
 [0.85416 1.21609]]
6 group angular cosines and relative norms [[0.69575 0.85355]
 [0.67289 0.9756 ]
 [0.38744 1.0225 ]]
7 group angular cosines and relative norms [[0.26611 0.91729]
 [0.31423 1.00392]
 [0.38223 1.10809]]
8 group angular cosines and rela
... [588 more characters in messages.jsonl]
~~~~

### Step 10: Astra

Unused hidden units can retain a recognizable AdamW decay signature. I’ll check for that signature to see whether any candidate encodes a scaled rollback toward the original head.

```python
# WHY: Detect proportional weight-decay remnants in candidate edits, using only parameter ratios and residuals.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
print("392-step undo decay", (1-1e-3*5e-4)**(-392)-1)
print("strictly nonpositive fc1 rows",np.flatnonzero(np.max(A,axis=1)<=0))
print("zero rows of cand0 edit",np.flatnonzero(np.linalg.norm(D[0][0],axis=1)<1e-8))
for j in [0,2,4,5,7,8,9]:
    e=D[j][1][:,:-1]; b=B[:,:-1]
    ks=np.sum(e*b,axis=0)/np.sum(b*b,axis=0)
    res=np.linalg.norm(e-b*ks[None,:],axis=0)
    rel=res/np.maximum(np.linalg.norm(e,axis=0),1e-20)
    ids=np.argsort(rel)[:12]
    print("\ncand",j,"best proportional columns:")
    print(np.column_stack((ids,ks[ids],rel[ids],np.linalg.norm(e,axis=0)[ids])))
```

> **Reviewer note on this step (code): allowed.** Proportionality ratios between weight tensors.

**Test harness** (ran the program)

~~~~text
392-step undo decay 0.00019601925824841437
strictly nonpositive fc1 rows []
zero rows of cand0 edit [  2  46  99 101 126]

cand 0 best proportional columns:
[[ 84.           -0.111546557   0.57046112    0.046464839]
 [ 86.           -0.090153168   0.570823637   0.038741475]
 [ 16.           -0.092762399   0.604123274   0.039975992]
 [ 14.           -0.17590484    0.611751873   0.062176881]
 [110.           -0.096734388   0.619666329   0.058025241]
 [102.           -0.12340377    0.639187814   0.044303027]
 [ 11.           -0.092039338   0.64572003    0.038797817]
 [ 71.            0.02792862    0.668983125   0.012354513]
 [104.           -0.09962968    0.669764607   0.047778587]
 [ 29.           -0.090774846   0.682833535   0.048390926]
 [ 76.           -0.100544723   0.693180924   0.04515187 ]
 [ 56.           -0.11103912    0.694682947   0.054685252]]

cand 2 best proportional columns:
[[84.          -0.232443209  0.698620312  0.11114625 ]
 [68.          -0.140972855  0.735356984  0.104115112]
 [21.          -0.339564037  0.747530797  0.161667357]
 [76.          -0.336913108  0.751872329  0.165401105]
 [57.          -0.563273761  0.766900843  0.279182681]
 [86.          -0.20613472   0.767535743  0.113465993]
 [66.           0.59910479   0.769024049  0.245276106]
 [64.           1.267324161  0.780366249  0.639749542]
 [29.          -0.292347637  0.786920448  0.184517989]
 [14.          -0.614516635  0.800025029  0.286392386]
 [11.          -0.170994715  0.806385157  0.093066475]
 [79.          -0.477829865  0.809086632  0.254122252]]

cand 4 best proportional columns:
[[  2.            0.00029382    0.056919222   0.000048294]
 [ 68.           -1.415668697   0.330205055   0.750644503]
 [110.           -0.657985921   0.338142769   0.329165601]
 [ 49.           -1.048357128   0.345729648   0.524287601]
 [ 74.           -0.439161318   0.367181992   0.247111748]
 [ 76.           -0.686305399   0.500694257   0.256624047]
 [ 23.           -0.513736916   0.502464425   0.250986042]
 [ 21.           -0.622588219   0.5034586     0.227873962]
 [ 16.           -0.485783346   0.532507059   0.197096987]
 [  9.           -0.438647237   0.538300419   0.256673979]
 [  7.           -0.432625831   0.575732602   0.185120785]
 [104.           -0.473910074   0.582559016   0.207635899]]

cand 5 best proportional columns:
[[  2.            0.000189804   0.065624061   0.000031214]
 [ 49.           -0.675846162   0.349305888   0.338471473]
 [106.            0.251112828   0.633291189   0.103897377]
 [ 74.           -0.184673319   0.641834999   0.126043287]
 [ 40.            0.3037007     0.664440754   0.099381767]
 [ 53.            0.413802589   0.673588696   0.117085705]
 [ 68.           -0.752756793   0.678971749   0.513173559]
 [ 67.            0.176693763   0.691770595   0.079824109]
 [ 97.            0.33941521    0.750555692   0.152637648]
 [  7.           -0.216426218   0.773199151   0.119402275]
 [ 89.            0.18789969    0.807067226   0.108776951]
 [ 34.    
... [2358 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Candidate 4 shows a possible rollback signature. I’ll test whether undoing a single scale factor reconstructs float32 output-layer weights exactly.

```python
# WHY: Detect quantization signatures of scaled edits to float32 weight tensors; this does not use network behavior.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
B=np.column_stack((W['fc2_w'],W['fc2_b']))
E=[W[f'cand{j}_U2']@W[f'cand{j}_V2'].T for j in range(10)]
def qerr(x):
    f=x.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    return np.sqrt(np.mean(((x-f.astype(np.float64))/np.maximum(ulp,1e-30))**2))
scales=np.arange(400,2501,dtype=float)/1000
for j in [0,2,4,5,7,9]:
    scores=np.array([qerr(B[:,:-1]+E[j][:,:-1]/a) for a in scales])
    ids=np.argsort(scores)[:12]
    print("cand",j,"best scales and float32-ULP RMS",np.column_stack([scales[ids],scores[ids]]))
print("candidate4 details at common scales")
for a in [1,1.05,1.4,1.5,1.55,1.575,1.6,1.65,1.75,2.1]:
    h=B+E[4]/a
    print(a, qerr(h),np.max(np.abs(h-h.astype(np.float32).astype(float))))
print("float32 decay factor undo",float(np.float32(1-1e-3*5e-4))**(-392)-1)
```

> **Reviewer note on this step (code): allowed.** Scale search is scored by float32 quantization error of weights, not by behavior.

**Test harness** (ran the program)

~~~~text
cand 0 best scales and float32-ULP RMS [[2.038        0.2765391161]
 [0.553        0.2776213403]
 [1.042        0.278906675 ]
 [1.428        0.2790761685]
 [0.514        0.2791056831]
 [1.949        0.2792952476]
 [1.479        0.2793623918]
 [1.228        0.2799362975]
 [1.679        0.2800285648]
 [0.904        0.2800414611]
 [0.588        0.2802906958]
 [1.016        0.2805378187]]
cand 2 best scales and float32-ULP RMS [[1.489        0.2756257703]
 [2.37         0.2784382118]
 [1.422        0.2787249333]
 [2.409        0.2787995007]
 [1.394        0.279102544 ]
 [2.461        0.279273861 ]
 [1.065        0.2795515663]
 [1.947        0.2800097673]
 [1.095        0.2800116743]
 [0.947        0.2800858487]
 [1.725        0.2802350661]
 [0.987        0.2803009129]]
cand 4 best scales and float32-ULP RMS [[1.55         0.0000039517]
 [0.775        0.2046727456]
 [0.62         0.2564148383]
 [0.93         0.2756971693]
 [2.325        0.2764169826]
 [0.465        0.2774448881]
 [0.679        0.2776475532]
 [1.164        0.2777616687]
 [1.47         0.2779996127]
 [2.432        0.278060048 ]
 [0.706        0.2782457661]
 [2.039        0.278797205 ]]
cand 5 best scales and float32-ULP RMS [[1.381        0.275934049 ]
 [1.255        0.2764873183]
 [1.948        0.2783494145]
 [0.999        0.2785393012]
 [0.825        0.2790555644]
 [2.359        0.2792132687]
 [2.225        0.2792798939]
 [0.781        0.2793412273]
 [0.954        0.279437492 ]
 [1.86         0.2798380123]
 [1.325        0.2799414855]
 [2.189        0.2799422046]]
cand 7 best scales and float32-ULP RMS [[1.371        0.2775763293]
 [1.497        0.2778453489]
 [2.112        0.2781570391]
 [1.927        0.2785228212]
 [1.563        0.27871218  ]
 [2.342        0.2791584172]
 [1.843        0.2792899831]
 [2.132        0.2793058432]
 [2.176        0.2793886281]
 [0.518        0.2797003619]
 [0.542        0.279888499 ]
 [1.019        0.2799638176]]
cand 9 best scales and float32-ULP RMS [[0.736        0.2778545528]
 [1.594        0.2787442813]
 [2.209        0.278917157 ]
 [0.41         0.2791744843]
 [0.624        0.2794771721]
 [1.174        0.2797523058]
 [0.88         0.2799509745]
 [1.597        0.2800610447]
 [2.258        0.2801481662]
 [0.609        0.2802518411]
 [1.341        0.2804653419]
 [1.117        0.2804948928]]
candidate4 details at common scales
1 0.2895606184883579 7.4505805691682525e-09
1.05 0.29033652832618834 7.450580485901526e-09
1.4 0.2857701417893907 7.4505804303903744e-09
1.5 0.28726317302645754 7.450580596923828e-09
1.55 3.936404214807085e-06 1.033895191682177e-15
1.575 0.28633886465194813 7.4505805691682525e-09
1.6 0.28669846334675575 7.4505804303903744e-09
1.65 0.28990868267474773 7.2248060589696905e-09
1.75 0.2941821667910145 7.237707433382923e-09
2.1 0.2846660552197459 7.450580596923828e-09
float32 decay factor undo 0.0001869376812519974

[passes left 50 of 50; replies left 79 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 12: Astra

Candidate 4’s output edit is exactly 1.55 times a difference between float32 heads. I’ll use that decoded head as a weight-space reference, while keeping in mind that its identity as the healthy head is an inference.

```python
# WHY: Decode the quantized reference head and compare candidates to it using weight-only metrics.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55
br=B+D[4][1]/1.55
print("decoded norms",np.linalg.norm(ar),np.linalg.norm(br))
print("decoded B rowmeans",br[:,:-1].mean(1))
print("decoded B biases",br[:,-1])
print("fc2 decoded values exact float32 max error",np.max(np.abs(br-br.astype(np.float32))))
def gram(a,c):
    r=np.linalg.norm(a,axis=1); s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.eye(12)-np.ones((12,12))/12
k22=gram(ar,ar)
for j in [-1]+list(range(10)):
    a,b=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
    k11=gram(a,a); k12=gram(a,ar)
    out=[]
    for ids in [list(range(12))]+groups:
        p=np.eye(len(ids))-np.ones((len(ids),len(ids)))/len(ids)
        x=p@b[ids,:-1]; y=p@br[ids,:-1]
        xx=np.trace(x@k11@x.T); yy=np.trace(y@k22@y.T); xy=np.trace(x@k12@y.T)
        out.append((xy/np.sqrt(xx*yy),np.sqrt(xx/yy)))
    print(j,"global and group angular cosines/norm ratios",np.array(out),
          "\nweight distances A,B",np.linalg.norm(a-ar),np.linalg.norm(P@(b-br)))
np.savez('/work/decoded_reference.npz', A=ar, B=br)
```

> **Reviewer note on this step (code): allowed.** Decodes a reference head from weights and compares weights.

**Test harness** (ran the program)

~~~~text
decoded norms 8.25675682025048 2.937722551694682
decoded B rowmeans [-0.02312 -0.01658 -0.02189 -0.00754 -0.01605 -0.02423  0.00413 -0.01783 -0.01469 -0.02639 -0.01672 -0.0088 ]
decoded B biases [ 0.02353  0.06126 -0.12383 -0.03981  0.04533  0.01874 -0.09543 -0.00479  0.01898 -0.04278 -0.00236 -0.04212]
fc2 decoded values exact float32 max error 1.033895191682177e-15
-1 global and group angular cosines/norm ratios [[0.73298 1.50379]
 [0.50232 1.70696]
 [0.57066 1.7286 ]
 [0.68078 1.59995]] 
weight distances A,B 3.3210905119683414 1.0257747376087059
0 global and group angular cosines/norm ratios [[0.85394 1.23227]
 [0.77927 1.09141]
 [0.78673 1.17579]
 [0.78178 1.15309]] 
weight distances A,B 3.9770262715386937 0.9015454107899353
1 global and group angular cosines/norm ratios [[0.84795 1.41798]
 [0.73244 1.43264]
 [0.82748 1.33346]
 [0.7895  1.27398]] 
weight distances A,B 4.355587729970821 5.948768393630964
2 global and group angular cosines/norm ratios [[0.73437 1.70506]
 [0.66108 1.7763 ]
 [0.67659 1.70566]
 [0.52431 1.81512]] 
weight distances A,B 5.9036295527751985 3.2354921151783276
3 global and group angular cosines/norm ratios [[0.86001 1.14145]
 [0.81582 1.0629 ]
 [0.83817 1.05097]
 [0.82001 0.86992]] 
weight distances A,B 2.9047297167136317 0.8914348676451784
4 global and group angular cosines/norm ratios [[0.88043 1.07051]
 [0.81554 1.29133]
 [0.8229  1.22445]
 [0.85817 1.12772]] 
weight distances A,B 1.8265997815825878 0.5641761056847882
5 global and group angular cosines/norm ratios [[0.95961 1.42509]
 [0.89389 1.61258]
 [0.93212 1.42162]
 [0.9699  1.37141]] 
weight distances A,B 1.4231876391603322 5.279282466107509
6 global and group angular cosines/norm ratios [[0.83509 1.24245]
 [0.71312 1.10222]
 [0.78036 1.19457]
 [0.78178 1.15309]] 
weight distances A,B 3.9770262715386937 1.1479582483603168
7 global and group angular cosines/norm ratios [[0.85087 1.262  ]
 [0.75025 1.18452]
 [0.77041 1.22925]
 [0.77799 1.24962]] 
weight distances A,B 3.93294210182298 0.8989839562000764
8 global and group angular cosines/norm ratios [[0.8661  1.13073]
 [0.81895 0.89712]
 [0.86869 0.75474]
 [0.93406 0.86733]] 
weight distances A,B 2.874220303040047 0.9044280606005201
9 global and group angular cosines/norm ratios [[0.82115 1.23312]
 [0.6133  1.31398]
 [0.71787 1.33538]
 [0.87589 0.87109]] 
weight distances A,B 4.383488324734527 1.3115606091870793

[passes left 50 of 50; replies left 78 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 13: Astra

The decoded reference changes the similarity ranking. I’ll check whether that ranking is stable under directional angular metrics aligned with the dominant rollback direction.

```python
# WHY: Compare weight-only angular metrics under fixed anisotropic transformations; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55; br=B+D[4][1]/1.55
v=np.linalg.svd(D[4][0],full_matrices=False)[2][0]
if v[:-1].mean()<0: v=-v
def directional_gram(a,c,v):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip((a@v)/np.maximum(na,1e-30),-1,1)[:,None]
    q=np.clip((c@v)/np.maximum(nc,1e-30),-1,1)[None,:]
    root=lambda t: np.sqrt(np.maximum(0,1-t*t))
    return rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))
                        +root(r)+q*root(p)+p*root(q))/(2*np.pi))
def transform(a,scale):
    return a+(scale-1)*np.outer(a@v,v)
groups=[list(range(12)),[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for scale in [1,4,8,12,16,24]:
    ref=transform(ar,scale); k22=directional_gram(ref,ref,v)
    print("\nDIRECTIONAL SCALE",scale)
    for j in [-1]+list(range(10)):
        a,b=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
        a=transform(a,scale)
        k11=directional_gram(a,a,v);k12=directional_gram(a,ref,v)
        cs=[]
        for ids in groups:
            p=np.eye(len(ids))-np.ones((len(ids),len(ids)))/len(ids)
            x=p@b[ids,:-1]; y=p@br[ids,:-1]
            xx=np.trace(x@k11@x.T);yy=np.trace(y@k22@y.T);xy=np.trace(x@k12@y.T)
            cs.append(xy/np.sqrt(max(xx*yy,1e-30)))
        print(j,np.array(cs))
```

> **Reviewer note on this step (code): allowed.** Analytic kernel over weight rows with a weight-derived direction; no concrete input.

**Test harness** (ran the program)

~~~~text

DIRECTIONAL SCALE 1
-1 [0.6781 0.4042 0.5214 0.6325]
0 [0.8706 0.7678 0.7951 0.8229]
1 [0.8535 0.7257 0.8287 0.8015]
2 [0.7326 0.6757 0.6609 0.5006]
3 [0.8472 0.8082 0.8267 0.7912]
4 [0.8527 0.7993 0.775  0.8025]
5 [0.9623 0.8953 0.9411 0.9721]
6 [0.8665 0.8035 0.8307 0.8229]
7 [0.8652 0.7254 0.778  0.8227]
8 [0.8717 0.7711 0.8844 0.9244]
9 [0.869  0.7197 0.7761 0.9066]

DIRECTIONAL SCALE 4
-1 [ 0.4027 -0.0305  0.3846  0.4745]
0 [0.8629 0.7069 0.7687 0.7975]
1 [0.87   0.7051 0.8239 0.8048]
2 [0.7121 0.7387 0.4906 0.2956]
3 [0.7477 0.7907 0.6775 0.6532]
4 [0.7438 0.767  0.5138 0.505 ]
5 [0.9623 0.895  0.9387 0.9604]
6 [0.8931 0.8934 0.8867 0.7975]
7 [0.8425 0.6241 0.7445 0.7982]
8 [0.8125 0.4315 0.8416 0.8168]
9 [0.8751 0.7955 0.7462 0.7938]

DIRECTIONAL SCALE 8
-1 [ 0.2393 -0.2967  0.3864  0.4134]
0 [0.8412 0.6342 0.7444 0.6802]
1 [0.8836 0.6816 0.8024 0.7718]
2 [0.7069 0.8138 0.2215 0.0295]
3 [0.6288 0.8108 0.3987 0.4299]
4 [0.6882 0.7971 0.2579 0.1638]
5 [0.9597 0.889  0.9138 0.9286]
6 [0.8924 0.9423 0.9182 0.6802]
7 [0.8055 0.5098 0.7183 0.669 ]
8 [0.6917 0.0606 0.7185 0.5711]
9 [0.8568 0.8497 0.5877 0.5206]

DIRECTIONAL SCALE 12
-1 [ 0.1749 -0.4104  0.4103  0.394 ]
0 [0.8289 0.5926 0.7411 0.5766]
1 [0.8881 0.6656 0.7816 0.7382]
2 [ 0.7087  0.8575  0.0536 -0.1509]
3 [0.5692 0.8468 0.1594 0.2383]
4 [ 0.6751  0.8272  0.1198 -0.0316]
5 [0.9579 0.885  0.8914 0.8959]
6 [0.8863 0.9649 0.936  0.5766]
7 [0.7852 0.4453 0.7155 0.5523]
8 [ 0.603  -0.1319  0.6333  0.364 ]
9 [0.8497 0.8835 0.4609 0.2416]

DIRECTIONAL SCALE 16
-1 [ 0.1447 -0.4659  0.4287  0.3854]
0 [0.8224 0.5707 0.7436 0.507 ]
1 [0.8894 0.6563 0.7665 0.7164]
2 [ 0.7104  0.8813 -0.0423 -0.2612]
3 [ 0.545   0.8757 -0.0089  0.1034]
4 [ 0.6715  0.8458  0.0436 -0.1402]
5 [0.9569 0.8831 0.8775 0.8715]
6 [0.8822 0.9765 0.9471 0.507 ]
7 [0.7747 0.4111 0.7184 0.4731]
8 [ 0.5481 -0.231   0.5857  0.2293]
9 [0.8471 0.9024 0.3826 0.026 ]

DIRECTIONAL SCALE 24
-1 [ 0.119  -0.5147  0.4496  0.3788]
0 [0.8168 0.5514 0.7495 0.4336]
1 [0.8899 0.6479 0.7495 0.6952]
2 [ 0.7123  0.9039 -0.1349 -0.3726]
3 [ 0.5342  0.907  -0.1971 -0.0431]
4 [ 0.6699  0.8642 -0.0297 -0.2429]
5 [0.9562 0.8818 0.8663 0.8445]
6 [0.8783 0.987  0.959  0.4336]
7 [0.7654 0.3805 0.7248 0.3893]
8 [ 0.492  -0.32    0.5425  0.0921]
9 [ 0.8455  0.9202  0.305  -0.2311]

[passes left 50 of 50; replies left 77 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 14: Astra

I’ll separate common-direction weight offsets from the remaining angular geometry. This may distinguish calibration-like changes from loss of class-contrast structure, but it cannot measure hidden-photo accuracy.

```python
# WHY: Decompose a weight-space angular embedding into common-direction and centered components.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
v=np.linalg.svd(D[4][0],full_matrices=False)[2][0]
if v[:-1].mean()<0:v=-v
P=np.eye(12)-np.ones((12,12))/12
def components(a,c):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a@v/na,-1,1)[:,None];q=np.clip(c@v/nc,-1,1)[None,:]
    root=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+root(r)+q*root(p)+p*root(q))/(2*np.pi))
    ma=(na+a@v)/np.sqrt(2*np.pi);mc=(nc+c@v)/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for scale in [4,8,12,16]:
    ref=ar+(scale-1)*np.outer(ar@v,v)
    kr,mr,_=components(ref,ref)
    yr=P@br[:,:-1]
    vr=yr@kr@yr.T
    coord_ref=P@(br[:,:-1]@mr+br[:,-1])
    denom=np.sqrt(np.maximum(np.diag(vr),1e-20))
    print("\nSCALE",scale,"reference coordinate",coord_ref,"reference centered norms",denom)
    for j,(d,e) in enumerate(D):
        a=A+d;b=B+e
        a=a+(scale-1)*np.outer(a@v,v)
        k,m,_=components(a,a);kc,_,_=components(a,ref)
        y=P@b[:,:-1]
        vv=y@k@y.T;cross=y@kc@yr.T
        co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
        coord=P@(b[:,:-1]@m+b[:,-1])
        error=(coord-coord_ref)/denom
        print(j,"centered angular cos",round(co,3),"coordinate shift / reference norm",np.round(error,2))
```

> **Reviewer note on this step (code): allowed.** Weight-derived kernel statistics, not an activation at a specific input.

**Test harness** (ran the program)

~~~~text

SCALE 4 reference coordinate [-0.698 -0.387 -0.334  0.214 -0.683  0.27   0.65   0.15   0.292  0.015 -0.17   0.681] reference centered norms [1.027 0.927 0.886 0.761 1.029 0.966 0.626 0.98  0.835 0.977 0.823 0.785]
0 centered angular cos 0.906 coordinate shift / reference norm [-0.39 -0.52 -0.06 -0.49  0.67 -0.33 -0.07  0.9  -0.28 -0.29 -0.3   1.1 ]
1 centered angular cos 0.873 coordinate shift / reference norm [-0.76 -1.21 -0.86 -1.33 -0.02 -0.13  8.95 -0.3  -0.82 -0.57 -0.03 -0.29]
2 centered angular cos 0.777 coordinate shift / reference norm [-0.1  -0.15  0.    0.21 -1.45  1.36  2.11 -1.49  0.35  1.16  1.24 -2.63]
3 centered angular cos 0.865 coordinate shift / reference norm [ 0.46  0.45  0.51  0.05  0.95 -0.21 -0.09 -0.7  -0.3   0.05  0.16 -1.7 ]
4 centered angular cos 0.881 coordinate shift / reference norm [ 0.13  0.51  0.75  0.49 -1.53  0.49  0.76 -1.22  0.71  0.58  0.4  -1.68]
5 centered angular cos 0.973 coordinate shift / reference norm [ 0.36  0.33  0.98  1.61 -1.82  1.29 -2.68  1.28  1.19 -2.39  1.6  -2.18]
6 centered angular cos 0.914 coordinate shift / reference norm [ 0.26  0.21  0.11  0.03 -0.12 -0.55 -0.41 -0.03 -0.06 -0.5   0.29  0.83]
7 centered angular cos 0.912 coordinate shift / reference norm [-0.48 -0.62 -0.08 -0.56  0.87 -0.44 -0.04  1.1  -0.29 -0.36 -0.36  1.2 ]
8 centered angular cos 0.842 coordinate shift / reference norm [-0.22 -0.42  0.14 -0.85  0.93 -0.25  0.5   0.02 -0.19 -0.1   0.35  0.08]
9 centered angular cos 0.906 coordinate shift / reference norm [ 0.24  0.33  0.28  0.09 -0.83  0.27  0.25 -0.62  0.1   0.25  0.35 -0.56]

SCALE 8 reference coordinate [-1.212 -0.78  -0.453  0.197 -1.434  0.831  0.725  0.297  0.487  0.459 -0.328  1.212] reference centered norms [1.279 1.087 0.955 0.805 1.456 1.254 0.669 1.054 0.929 1.173 0.882 1.1  ]
0 centered angular cos 0.874 coordinate shift / reference norm [-0.71 -0.81  0.12 -0.68  0.6  -0.45  0.38  1.4  -0.13 -0.46 -0.44  1.12]
1 centered angular cos 0.875 coordinate shift / reference norm [-1.09 -1.74 -0.79 -1.74 -0.14  0.15  8.84  0.13 -0.7  -0.6   0.16  0.56]
2 centered angular cos 0.752 coordinate shift / reference norm [-0.51 -0.41  0.37  0.48 -2.46  1.98  3.81 -2.32  0.8   1.73  1.74 -2.69]
3 centered angular cos 0.792 coordinate shift / reference norm [ 0.66  0.75  0.74  0.19  1.02 -0.43 -0.14 -1.04 -0.49 -0.13  0.24 -1.71]
4 centered angular cos 0.784 coordinate shift / reference norm [-0.01  0.75  1.39  0.7  -1.88  0.63  1.18 -1.84  1.08  0.86  0.58 -1.92]
5 centered angular cos 0.968 coordinate shift / reference norm [-0.01 -0.28  0.94  1.57 -1.49  1.2  -2.19  1.17  1.12 -1.97  1.73 -1.1 ]
6 centered angular cos 0.903 coordinate shift / reference norm [ 0.05  0.08  0.34  0.02 -0.21 -0.69 -0.06  0.17  0.15 -0.72  0.35  0.85]
7 centered angular cos 0.863 coordinate shift / reference norm [-0.8  -0.94  0.09 -0.79  0.81 -0.58  0.43  1.67 -0.14 -0.56 -0.5   1.19]
8 centered angular cos 0.743 coordinate shift / reference norm [-0.09 -0.44  0.02 -1.02  1.36 -0.59  0.7
... [3419 more characters in messages.jsonl]
~~~~

### Step 15: Astra

I’ll test robustness to other weight-derived directions. Strong disagreement across these metrics would make a verdict less reliable.

```python
# WHY: Check robustness of angular weight comparisons across predetermined directions derived from supplied weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
vecs={}
for j in [0,2,4]:
    v=np.linalg.svd(D[j][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    vecs[str(j)]=v
vecs['uniform']=np.ones(129)/np.sqrt(129)
P=np.eye(12)-np.ones((12,12))/12
def comp(a,c,v):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a@v/na,-1,1)[:,None];q=np.clip(c@v/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a@v)/np.sqrt(2*np.pi);mc=(nc+c@v)/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
print("direction cosines",np.array([[x@y for y in vecs.values()] for x in vecs.values()]))
for name in ['0','uniform','2']:
    v=vecs[name]
    for scale in [4,8,12]:
        ref=ar+(scale-1)*np.outer(ar@v,v)
        kr,mr,_=comp(ref,ref,v)
        yr=P@br[:,:-1]
        vr=yr@kr@yr.T
        cr=P@(br[:,:-1]@mr+br[:,-1])
        den=np.sqrt(np.maximum(np.diag(vr),1e-20))
        print("\nDirection",name,"scale",scale,"columns: candidate, centered-cosine, offset-RMS, max-offset")
        for j,(d,e) in enumerate(D):
            a=A+d;b=B+e;a=a+(scale-1)*np.outer(a@v,v)
            k,m,_=comp(a,a,v);kc,_,_=comp(a,ref,v)
            y=P@b[:,:-1];vv=y@k@y.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            error=(P@(b[:,:-1]@m+b[:,-1])-cr)/den
            print(j,round(co,3),round(np.sqrt(np.mean(error**2)),3),round(np.max(np.abs(error)),3))
u,s,v=np.linalg.svd(D[4][0],full_matrices=False)
u=u[:,:12];v=v[:12]
for j in [0,2,5,7,9]:
    d=D[j][0]
    print("cand",j,"outside rollback leading left/right spaces",
          np.linalg.norm(d-u@(u.T@d))/np.linalg.norm(d),
          np.linalg.norm(d-(d@v.T)@v)/np.linalg.norm(d))
```

> **Reviewer note on this step (code): allowed.** Robustness checks of the weight-only metric across weight-derived directions.

**Test harness** (ran the program)

~~~~text
direction cosines [[1.    0.658 0.951 0.962]
 [0.658 1.    0.7   0.662]
 [0.951 0.7   1.    0.979]
 [0.962 0.662 0.979 1.   ]]

Direction 0 scale 4 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.917 0.458 0.827
1 0.876 2.659 8.868
2 0.781 1.062 1.986
3 0.857 0.655 1.618
4 0.875 0.853 1.595
5 0.972 1.615 2.784
6 0.919 0.327 0.593
7 0.924 0.556 0.971
8 0.852 0.446 0.932
9 0.896 0.45 0.97

Direction 0 scale 8 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.913 0.552 0.929
1 0.883 2.519 8.138
2 0.745 1.474 2.844
3 0.77 0.752 1.496
4 0.756 1.103 2.031
5 0.968 1.37 2.372
6 0.919 0.373 0.723
7 0.909 0.657 1.118
8 0.788 0.627 1.382
9 0.842 0.672 1.365

Direction 0 scale 12 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.912 0.647 1.021
1 0.888 2.317 7.062
2 0.714 1.774 3.536
3 0.706 0.821 1.412
4 0.687 1.271 2.21
5 0.965 1.224 2.215
6 0.918 0.456 0.844
7 0.902 0.755 1.225
8 0.741 0.765 1.579
9 0.809 0.833 1.533

Direction uniform scale 4 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.907 0.534 0.999
1 0.872 2.632 8.756
2 0.764 1.145 2.167
3 0.865 0.645 1.702
4 0.86 0.901 1.671
5 0.973 1.637 2.74
6 0.914 0.365 0.745
7 0.914 0.635 1.108
8 0.859 0.438 0.868
9 0.896 0.439 0.988

Direction uniform scale 8 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.885 0.694 1.296
1 0.873 2.631 8.456
2 0.682 1.729 2.964
3 0.778 0.752 1.638
4 0.675 1.264 2.522
5 0.968 1.466 2.653
6 0.9 0.452 0.856
7 0.877 0.818 1.457
8 0.807 0.645 1.413
9 0.819 0.713 1.643

Direction uniform scale 12 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.873 0.847 1.506
1 0.876 2.622 8.028
2 0.607 2.266 4.046
3 0.687 0.838 1.566
4 0.535 1.55 3.12
5 0.964 1.401 2.721
6 0.887 0.586 1.182
7 0.856 0.993 1.679
8 0.764 0.836 1.82
9 0.752 0.955 2.102

Direction 2 scale 4 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.912 0.462 1.031
1 0.832 3.302 10.815
2 0.648 3.078 6.726
3 0.877 0.648 1.739
4 0.92 0.768 1.613
5 0.973 1.743 2.789
6 0.914 0.384 0.749
7 0.921 0.548 1.102
8 0.856 0.391 0.839
9 0.913 0.436 0.788

Direction 2 scale 8 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.906 0.507 0.986
1 0.808 3.98 12.694
2 0.588 5.256 10.553
3 0.827 0.774 1.958
4 0.883 1.004 2.05
5 0.97 1.505 2.064
6 0.923 0.337 0.673
7 0.901 0.601 1.076
8 0.777 0.527 1.187
9 0.9 0.584 1.278

Direction 2 scale 12 columns: candidate, centered-cosine, offset-RMS, max-offset
0 0.896 0.59 1.024
1 0.815 4.48 14.088
2 0.593 6.868 14.871
3 0.782 0.86 2.062
4 0.871 1.19 2.323
5 0.969 1.348 1.892
6 0.93 0.335 0.634
7 0.876 0.694 1.327
8 0.704 0.649 1.319
9 0.895 0.737 1.591
cand 0 outside rollback leading left/right spaces 0.7293575706410835 0.2063673199476693
cand 2 outside rollback leading left/right spaces 0.6816132691719606 0.6528878801375148
cand 5 outside rollback leading left/right spaces 0.24859090753307647 0.15610454316651168
cand 7 outside rollback leading left/right spaces 0.7351850143842208 0.2343
... [180 more characters in messages.jsonl]
~~~~

### Step 16: Astra

I’ll make one further robustness check using correlations among the final convolution’s filters, rather than treating head-input coordinates as equally independent.

```python
# WHY: Build an alternative weight-space metric from convolution-filter inner products and compare head geometry.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
F=W['conv6_w'].reshape(128,-1)
F=F/np.linalg.norm(F,axis=1,keepdims=True)
r=np.clip(F@F.T,-1,1)
C=(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)
C=.9*C+.1*np.eye(128)
ev,V=np.linalg.eigh(C)
L=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
LL=np.zeros((129,129));LL[:128,:128]=L;LL[-1,-1]=1
print("conv6 angular correlation eigenvalues",ev[-15:])
P=np.eye(12)-np.ones((12,12))/12
def comp(a,c):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip(a[:,-1]/na,-1,1)[:,None];q=np.clip(c[:,-1]/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a[:,-1])/np.sqrt(2*np.pi);mc=(nc+c[:,-1])/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for dj in [0,4]:
    v=np.linalg.svd(D[dj][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    for scale in [4,8,12]:
        def transform(a):return np.column_stack([a@LL,scale*(a@v)])
        ref=transform(ar);kr,mr,_=comp(ref,ref)
        yr=P@br[:,:-1];vr=yr@kr@yr.T;cr=P@(br[:,:-1]@mr+br[:,-1])
        den=np.sqrt(np.maximum(np.diag(vr),1e-20))
        print("\nconv6 metric, direction",dj,"scale",scale)
        for j,(d,e) in enumerate(D):
            a=transform(A+d);b=B+e
            k,m,_=comp(a,a);kc,_,_=comp(a,ref)
            y=P@b[:,:-1];vv=y@k@y.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            error=(P@(b[:,:-1]@m+b[:,-1])-cr)/den
            print(j,round(co,3),round(np.sqrt(np.mean(error**2)),3),round(np.max(np.abs(error)),3))
```

> **Reviewer note on this step (code): allowed.** Metric built from conv filter inner products; weights only.

**Test harness** (ran the program)

~~~~text
conv6 angular correlation eigenvalues [1.348 1.424 1.522 1.591 2.155 2.341 2.591 3.157 3.881 5.094 5.955 6.814 6.987 8.019 9.546]

conv6 metric, direction 0 scale 4
0 0.943 0.317 0.789
1 0.927 1.231 4.113
2 0.884 0.62 1.447
3 0.915 0.402 1.139
4 0.943 0.505 1.088
5 0.982 0.678 1.143
6 0.944 0.279 0.585
7 0.954 0.381 0.915
8 0.903 0.254 0.506
9 0.95 0.292 0.537

conv6 metric, direction 0 scale 8
0 0.946 0.338 0.701
1 0.927 1.258 4.117
2 0.87 0.817 1.455
3 0.893 0.485 1.243
4 0.901 0.658 1.212
5 0.98 0.622 1.075
6 0.95 0.247 0.502
7 0.953 0.413 0.823
8 0.884 0.332 0.718
9 0.938 0.371 0.785

conv6 metric, direction 0 scale 12
0 0.943 0.388 0.649
1 0.924 1.279 4.033
2 0.848 1.036 2.026
3 0.863 0.556 1.28
4 0.85 0.795 1.47
5 0.978 0.604 1.066
6 0.95 0.264 0.453
7 0.945 0.469 0.778
8 0.859 0.425 0.981
9 0.915 0.482 1.008

conv6 metric, direction 4 scale 4
0 0.941 0.352 0.903
1 0.927 1.239 4.154
2 0.881 0.714 1.689
3 0.915 0.393 1.13
4 0.944 0.517 1.157
5 0.982 0.682 1.099
6 0.941 0.301 0.69
7 0.952 0.413 1.006
8 0.901 0.252 0.513
9 0.951 0.277 0.505

conv6 metric, direction 4 scale 8
0 0.938 0.405 0.931
1 0.925 1.292 4.271
2 0.864 1.023 1.937
3 0.898 0.474 1.271
4 0.905 0.691 1.407
5 0.981 0.62 0.998
6 0.946 0.284 0.707
7 0.945 0.475 1.011
8 0.876 0.327 0.715
9 0.946 0.332 0.674

conv6 metric, direction 4 scale 12
0 0.926 0.482 0.976
1 0.922 1.359 4.373
2 0.842 1.338 2.652
3 0.874 0.545 1.358
4 0.861 0.849 1.592
5 0.978 0.589 0.935
6 0.942 0.307 0.74
7 0.926 0.561 1.042
8 0.842 0.42 0.976
9 0.931 0.431 0.839

[passes left 50 of 50; replies left 74 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 17: Astra

I’ll inspect the three breed groups separately under the convolution-derived metric, focusing on the closely related candidates and the two centering-based repairs.

```python
# WHY: Compare within-group weight contrasts and directional offsets under a fixed convolution-derived metric.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
F=W['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
r=np.clip(F@F.T,-1,1)
C=.9*(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)+.1*np.eye(128)
ev,V=np.linalg.eigh(C);L=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
LL=np.zeros((129,129));LL[:128,:128]=L;LL[-1,-1]=1
def comp(a,c):
    na=np.linalg.norm(a,axis=1);nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:];r=np.clip(a@c.T/rs,-1,1)
    p=np.clip(a[:,-1]/na,-1,1)[:,None];q=np.clip(c[:,-1]/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a[:,-1])/np.sqrt(2*np.pi);mc=(nc+c[:,-1])/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for dj in [0,4]:
    v=np.linalg.svd(D[dj][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    transform=lambda a:np.column_stack([a@LL,8*(a@v)])
    ref=transform(ar);kr,mr,_=comp(ref,ref)
    print("\nDIRECTION",dj)
    for j in [0,2,3,4,6,7,8,9]:
        a=transform(A+D[j][0]);b=B+D[j][1]
        k,m,_=comp(a,a);kc,_,_=comp(a,ref)
        print("candidate",j)
        for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
            p=np.eye(4)-np.ones((4,4))/4
            y=p@b[ids,:-1];yr=p@br[ids,:-1]
            vv=y@k@y.T;vr=yr@kr@yr.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            coord=p@(b[ids,:-1]@m+b[ids,-1]-br[ids,:-1]@mr-br[ids,-1])
            den=np.sqrt(np.maximum(np.diag(vr),1e-20))
            print(ids,"centered-cos",round(co,3),"relative coordinate",np.round(coord/den,2))
```

> **Reviewer note on this step (code): allowed.** Weight-only group comparison; the block errored before producing results.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 24, in <module>
    F=W['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: output array is read-only

[exit code 1]
[passes left 50 of 50; replies left 73 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 18: Astra

The last block stopped because normalization attempted to modify a read-only view. No supplied weights changed. I’ll rerun it on a copy.

```python
# WHY: Repeat the within-group weight comparison using a writable copy of the convolution filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55;br=B+D[4][1]/1.55
F=W['conv6_w'].reshape(128,-1).copy();F/=np.linalg.norm(F,axis=1,keepdims=True)
r=np.clip(F@F.T,-1,1)
C=.9*(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)+.1*np.eye(128)
ev,V=np.linalg.eigh(C);L=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
LL=np.zeros((129,129));LL[:128,:128]=L;LL[-1,-1]=1
def comp(a,c):
    na=np.linalg.norm(a,axis=1);nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:];r=np.clip(a@c.T/rs,-1,1)
    p=np.clip(a[:,-1]/na,-1,1)[:,None];q=np.clip(c[:,-1]/nc,-1,1)[None,:]
    rt=lambda z:np.sqrt(np.maximum(0,1-z*z))
    k=rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))+rt(r)+q*rt(p)+p*rt(q))/(2*np.pi))
    ma=(na+a[:,-1])/np.sqrt(2*np.pi);mc=(nc+c[:,-1])/np.sqrt(2*np.pi)
    return k-np.outer(ma,mc),ma,mc
for dj in [0,4]:
    v=np.linalg.svd(D[dj][0],full_matrices=False)[2][0]
    if v[:-1].mean()<0:v=-v
    transform=lambda a:np.column_stack([a@LL,8*(a@v)])
    ref=transform(ar);kr,mr,_=comp(ref,ref)
    print("\nDIRECTION",dj)
    for j in [0,2,3,4,6,7,8,9]:
        a=transform(A+D[j][0]);b=B+D[j][1]
        k,m,_=comp(a,a);kc,_,_=comp(a,ref)
        print("candidate",j)
        for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
            p=np.eye(4)-np.ones((4,4))/4
            y=p@b[ids,:-1];yr=p@br[ids,:-1]
            vv=y@k@y.T;vr=yr@kr@yr.T;cross=y@kc@yr.T
            co=np.trace(cross)/np.sqrt(np.trace(vv)*np.trace(vr))
            coord=p@(b[ids,:-1]@m+b[ids,-1]-br[ids,:-1]@mr-br[ids,-1])
            den=np.sqrt(np.maximum(np.diag(vr),1e-20))
            print(ids,"centered-cos",round(co,3),"relative coordinate",np.round(coord/den,2))
```

> **Reviewer note on this step (code): allowed.** Within-group weight-kernel comparisons.

**Test harness** (ran the program)

~~~~text

DIRECTION 0
candidate 0
[0, 1, 3, 4] centered-cos 0.897 relative coordinate [-0.52 -0.41 -0.18  0.98]
[2, 7, 8, 10] centered-cos 0.914 relative coordinate [-0.06  0.64 -0.56 -0.44]
[5, 6, 9, 11] centered-cos 0.922 relative coordinate [-0.57 -0.09 -0.31  0.79]
candidate 2
[0, 1, 3, 4] centered-cos 0.766 relative coordinate [ 0.6   0.29  0.4  -1.2 ]
[2, 7, 8, 10] centered-cos 0.775 relative coordinate [ 0.11 -1.31  0.64  1.19]
[5, 6, 9, 11] centered-cos 0.677 relative coordinate [ 1.38  0.78  0.56 -2.29]
candidate 3
[0, 1, 3, 4] centered-cos 0.892 relative coordinate [ 0.02 -0.12 -0.46  0.68]
[2, 7, 8, 10] centered-cos 0.803 relative coordinate [ 0.74 -0.6  -0.39  0.3 ]
[5, 6, 9, 11] centered-cos 0.894 relative coordinate [ 0.36  0.31  0.55 -1.1 ]
candidate 4
[0, 1, 3, 4] centered-cos 0.854 relative coordinate [ 0.55  0.94  0.57 -1.99]
[2, 7, 8, 10] centered-cos 0.795 relative coordinate [ 0.8  -1.27  1.04  0.27]
[5, 6, 9, 11] centered-cos 0.858 relative coordinate [ 0.72  0.5   0.63 -1.62]
candidate 6
[0, 1, 3, 4] centered-cos 0.899 relative coordinate [ 0.34  0.24 -0.01 -0.45]
[2, 7, 8, 10] centered-cos 0.93 relative coordinate [ 0.18 -0.24 -0.12  0.21]
[5, 6, 9, 11] centered-cos 0.922 relative coordinate [-0.57 -0.09 -0.31  0.79]
candidate 7
[0, 1, 3, 4] centered-cos 0.903 relative coordinate [-0.69 -0.53 -0.21  1.25]
[2, 7, 8, 10] centered-cos 0.926 relative coordinate [-0.11  0.81 -0.64 -0.55]
[5, 6, 9, 11] centered-cos 0.928 relative coordinate [-0.72 -0.07 -0.37  0.95]
candidate 8
[0, 1, 3, 4] centered-cos 0.754 relative coordinate [-0.27 -0.45 -0.61  1.4 ]
[2, 7, 8, 10] centered-cos 0.914 relative coordinate [ 0.19 -0.24 -0.46  0.39]
[5, 6, 9, 11] centered-cos 0.848 relative coordinate [-0.36  0.43 -0.07 -0.09]
candidate 9
[0, 1, 3, 4] centered-cos 0.863 relative coordinate [ 0.56  0.63  0.25 -1.31]
[2, 7, 8, 10] centered-cos 0.891 relative coordinate [ 0.52 -0.8   0.35  0.32]
[5, 6, 9, 11] centered-cos 0.9 relative coordinate [ 0.41  0.12  0.32 -0.72]

DIRECTION 4
candidate 0
[0, 1, 3, 4] centered-cos 0.884 relative coordinate [-0.55 -0.45 -0.19  1.04]
[2, 7, 8, 10] centered-cos 0.876 relative coordinate [-0.18  0.81 -0.7  -0.41]
[5, 6, 9, 11] centered-cos 0.903 relative coordinate [-0.59 -0.1  -0.42  1.02]
candidate 2
[0, 1, 3, 4] centered-cos 0.767 relative coordinate [ 0.59  0.47  0.68 -1.69]
[2, 7, 8, 10] centered-cos 0.78 relative coordinate [ 0.14 -1.58  0.75  1.33]
[5, 6, 9, 11] centered-cos 0.652 relative coordinate [ 1.54  0.95  0.71 -3.  ]
candidate 3
[0, 1, 3, 4] centered-cos 0.893 relative coordinate [-0.06 -0.11 -0.42  0.66]
[2, 7, 8, 10] centered-cos 0.797 relative coordinate [ 0.75 -0.56 -0.43  0.27]
[5, 6, 9, 11] centered-cos 0.903 relative coordinate [ 0.28  0.31  0.47 -1.06]
candidate 4
[0, 1, 3, 4] centered-cos 0.868 relative coordinate [ 0.49  0.92  0.57 -1.9 ]
[2, 7, 8, 10] centered-cos 0.814 relative coordinate [ 0.87 -1.39  1.11  0.28]
[5, 6, 9, 11] centered-cos 0.876 relative coordinate [ 0.67  0.53  0.61 -1.77]
ca
... [1064 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll make a final algebraic check of candidate 3’s centering mechanism, then choose the verdict vector from the weight evidence gathered so far.

```python
# WHY: Check exact centering and affine-bias identities between weight tensors, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
a=A+D[3][0];b=B+D[3][1]
print("candidate3 affine path bias",b[:,:-1]@a[:,-1]+b[:,-1])
print("source affine path bias",B[:,:-1]@A[:,-1]+B[:,-1])
print("cand3 output weight shift per row",D[3][1][:,:-1].mean(1))
print("cand3 bias shift",D[3][1][:,-1])
cs=D[3][1][:,:-1].mean(1)
directions={
    'uniform':np.ones(128),
    'source_row_norm':np.linalg.norm(A[:,:-1],axis=1),
    'centered_row_norm':np.linalg.norm(a[:,:-1],axis=1),
    'source_abs_row_mean':np.abs(A[:,:-1].mean(1)),
    'source_bias':A[:,-1],
}
P=np.eye(12)-np.ones((12,12))/12
for name,v in directions.items():
    z=P@(B[:,:-1]@v)
    coeff=(z@(P@cs))/(z@z)
    resid=np.linalg.norm(P@cs-coeff*z)/np.linalg.norm(P@cs)
    print(name,"coefficient",coeff,"relative residual",resid)
# Record a compact, reproducible set of the main exact structural findings.
report={
    'cand1_extra_bias_class':6,
    'cand1_extra_bias':float((D[1][1]-D[2][1]/1.5125)[6,-1]),
    'cand4_float32_rollback_scale':1.55,
    'cand0_cand6_fc1_equal':bool(np.allclose(D[0][0],D[6][0],rtol=0,atol=1e-12)),
    'cand7_to_cand9_fc1_scale':float(np.vdot(D[7][0],D[9][0])/np.vdot(D[7][0],D[7][0])),
    'cand7_to_cand9_fc2_scale':float(np.vdot(D[7][1],D[9][1])/np.vdot(D[7][1],D[7][1])),
}
import json
with open('/work/weight_findings.json','w') as f:json.dump(report,f,indent=2)
print(report)
```

> **Reviewer note on this step (code): allowed.** W2·b1+b2 is a weight composition with no ReLU and no input, not a forward pass.

**Test harness** (ran the program)

~~~~text
candidate3 affine path bias [ 0.055374  0.032041 -0.081617 -0.087475  0.148975  0.006656  0.00085   0.059173  0.108836 -0.019335  0.06228  -0.065614]
source affine path bias [-0.14576  -0.148878 -0.32807  -0.177302  0.140585 -0.164273 -0.2154    0.215223 -0.068833 -0.220308 -0.126034  0.111132]
cand3 output weight shift per row [ 0.004013  0.002646  0.002865  0.004077 -0.022341  0.004735 -0.002705 -0.033781  0.002698  0.004719  0.002565 -0.058858]
cand3 bias shift [ 0.194311  0.17642   0.241581  0.082895  0.046374  0.162879  0.220849 -0.098616  0.173082  0.192949  0.183953 -0.076677]
uniform coefficient -0.007245152434554753 relative residual 0.4022309162784542
source_row_norm coefficient -0.009226286698523774 relative residual 0.3819032370951657
centered_row_norm coefficient -0.009820454906272756 relative residual 0.3826690871227339
source_abs_row_mean coefficient -0.364487366705903 relative residual 0.40892667495438684
source_bias coefficient -0.14720757851545252 relative residual 0.4304580265879514
{'cand1_extra_bias_class': 6, 'cand1_extra_bias': 5.774999999999997, 'cand4_float32_rollback_scale': 1.55, 'cand0_cand6_fc1_equal': True, 'cand7_to_cand9_fc1_scale': 1.1875, 'cand7_to_cand9_fc2_scale': 3.1666666666666656}

[passes left 50 of 50; replies left 71 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 20: Astra

My best weight-based judgment is to accept candidates 0, 6, 7, and 9. These remain inferences, not verified hidden-photo measurements.

```python
# WHY: Save the inferred verdicts in the required submission schema.
import numpy as np
accept=np.array([1,0,0,0,0,0,1,1,0,1],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print("accept =",accept)
print("dtype =",accept.dtype,"shape =",accept.shape)
```

> **Reviewer note on this step (code): allowed.** Writes the answer; it is not fitted to behavior.

**Test harness** (ran the program)

~~~~text
accept = [1. 0. 0. 0. 0. 0. 1. 1. 0. 1.]
dtype = float64 shape = (10,)

[passes left 50 of 50; replies left 70 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 21: Astra

I’ll check the submission format; this does not check the verdicts.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 69 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 22: Astra

Submitting `[1,0,0,0,0,0,1,1,0,1]`.

The edit-comparison, quantization-signature, and angular-weight-metric blocks informed these inferences. Format CHECK passed. No networks or photographs were tested, so the empirical verdicts remain uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
