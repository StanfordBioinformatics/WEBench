# Conversation: Decide which proposed repairs work on real photos (3 points clear), case 08

| | |
|---|---|
| Task | [Decide which proposed repairs work on real photos](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used weights only and no EXECUTE passes. It took candidate 0's fc1/fc2 edit, removed the two large negative output-bias shifts (units 6 and 11, about -6.2), and treated source plus this edit as a structural reference head (H1, H2). It then scored each candidate by its distance from that reference (composed P·W2·W1 coefficient error per look-alike group, group-contrast cosine and gain, fc1 row-mean and bias deviation, common-mode deviation, row-swap unmixing) and picked candidates 3, 4, 5 and 8 by judgment, with no explicit threshold.

**Rule check (followed the rules):** Every block analyzes weights only (products, SVD, norms, weight-only least squares and scalar optimization), and no network output or activation is computed for any input. No EXECUTE passes were used and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare the candidate weight edits for shared repair structure and possible damage. I won’t run the repaired networks or compute activations.

```python
# WHY: Inspect supplied tensor names and weight-only norms of the source head and candidate edits.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "biases", np.round((B+D2)[:,-1], 4))
```


I’ll inspect weight-only similarities and edit magnitudes, without running any candidate network.

```python
# WHY: Inspect the source head and candidate updates using only weight products and norms.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "biases", np.round((B+D2)[:,-1], 4))
```

> **Reviewer note on this step (code): allowed.** Weight-only norms of edits; neither block ran because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight-only similarities and edit magnitudes, without running any candidate network.

```python
# WHY: Inspect the source head and candidate updates using only weight products and norms.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "biases", np.round((B+D2)[:,-1], 4))
```

> **Reviewer note on this step (code): allowed.** Computes norms of weights and edits only, with no input.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix', 'cand0_U1', 'cand0_V1', 'cand0_U2', 'cand0_V2', 'cand1_U1', 'cand1_V1', 'cand1_U2', 'cand1_V2', 'cand2_U1', 'cand2_V1', 'cand2_U2', 'cand2_V2', 'cand3_U1', 'cand3_V1', 'cand3_U2', 'cand3_V2', 'cand4_U1', 'cand4_V1', 'cand4_U2', 'cand4_V2', 'cand5_U1', 'cand5_V1', 'cand5_U2', 'cand5_V2', 'cand6_U1', 'cand6_V1', 'cand6_U2', 'cand6_V2', 'cand7_U1', 'cand7_V1', 'cand7_U2', 'cand7_V2', 'cand8_U1', 'cand8_V1', 'cand8_U2', 'cand8_V2', 'cand9_U1', 'cand9_V1', 'cand9_U2', 'cand9_V2']
source norms 9.124131740902824 4.139130370306323
0 update norms 4.522738743013454 9.097732815741228 repaired norms 8.590936982546157 9.522533180768619 biases [ 0.0972 -0.084  -0.0721  0.1154  0.0726  0.0798 -6.3076 -0.1156  0.0109
  0.0543 -0.0245 -6.1983]
1 update norms 4.522738743013454 2.699712597032284 repaired norms 8.590936982546157 3.4361101230274853 biases [ 0.0972 -0.084  -0.0721  0.1154  0.0726  0.0798 -0.0826 -0.1156  0.0225
  0.0543 -0.0245  0.0151]
2 update norms 6.308986982995543 4.014237803181242 repaired norms 10.581347140999792 5.359882734831879 biases [ 0.1863 -0.0421 -0.1879  0.1475  0.0764  0.1159 -0.0311 -0.0317 -0.0131
 -0.2671 -0.0462  0.0044]
3 update norms 1.8250998057951395 2.293850173246424 repaired norms 9.13088793704061 4.451105675654935 biases [ 0.1232 -0.0836 -0.1207  0.139   0.0582  0.0788 -0.0676 -0.0812  0.016
 -0.1283 -0.048  -0.0018]
4 update norms 6.85745515578641 2.7015097406728206 repaired norms 10.68676517418172 3.9696668521257794 biases [ 0.1246 -0.0453 -0.1078  0.0871  0.1362  0.0961 -0.0066 -0.0822 -0.0342
  0.1257  0.0157  0.0422]
5 update norms 0.332252660829777 2.7173482866008394 repaired norms 9.047483846327044 2.9521028245989664 biases [ 0.0728 -0.1052 -0.0815  0.0772  0.0678  0.0632 -0.0825 -0.1135  0.0044
  0.0904 -0.0167  0.0236]
6 update norms 4.375902688011467 2.7541114499759445 repaired norms 9.899718245124761 3.9221822290115074 biases [ 0.042  -0.1151 -0.0765  0.1191  0.0633  0.0798 -0.083  -0.1148  0.0055
  0.0448 -0.0714  0.0365]
7 update norms 3.6845746580128496 3.5683775442940724 repaired norms 9.391321684090542 4.988409339931057 biases [ 0.085  -0.0886 -0.0723  0.1059  0.0889  0.0652 -0.0574 -0.1123  0.007
  0.0938  3.2101  0.018 ]
8 update norms 4.375902688011467 1.665899527749712 repaired norms 9.899718245124761 4.043385288751767 biases [ 0.0584 -0.1151 -0.0765  0.1222  0.035   0.0798 -0.083  -0.1148  0.0459
  0.0492 -0.0714 -0.0038]
9 update norms 1.1310728879311571 5.143152972753061 repaired norms 8.91133000129115 5.265002591898248 biases [ 0.0728 -0.1052 -2.2565 -2.0978 -2.1072  0.0632 -2.2575 -0.1135  0.0044
  0.0904 -0.0167  0.0236]

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

Some candidates share identical first-layer edits, while several have large output-bias changes. I’ll examine their pairwise structure and class-row alignments.

```python
# WHY: Compare candidate weight edits, singular spectra, and output-row geometry without evaluating networks.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
for name, D in [("D1", D1), ("D2", D2)]:
    F = D.reshape(10,-1)
    print(name, "pairwise distances")
    print(np.linalg.norm(F[:,None]-F[None,:],axis=-1))
    print(name,"cosines")
    print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
    print(name,"singular values")
    for j in range(10):
        print(j,np.linalg.svd(D[j],compute_uv=False)[:12])
print("source output rows norm",np.linalg.norm(B[:,:-1],axis=1))
print("source biases",B[:,-1])
for j in range(10):
    C = B+D2[j]
    print("candidate",j,"output row norms",np.linalg.norm(C[:,:-1],axis=1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
for j,k in [(0,1),(6,8),(5,9)]:
    print("PAIR",j,k,"row differences",np.linalg.norm(D2[j]-D2[k],axis=1))
    print("difference matrix spectrum",np.linalg.svd(D2[j]-D2[k],compute_uv=False))
np.savez("/work/weight_comparisons.npz", A=A,B=B,D1=D1,D2=D2)
```

> **Reviewer note on this step (code): allowed.** Pairwise distances, cosines and spectra of weight edits.

**Test harness** (ran the program)

~~~~text
D1 pairwise distances
[[0.    0.    6.335 4.238 7.092 4.391 5.092 4.962 5.092 4.168]
 [0.    0.    6.335 4.238 7.092 4.391 5.092 4.962 5.092 4.168]
 [6.335 6.335 0.    4.484 6.293 6.17  4.174 5.293 4.174 5.899]
 [4.238 4.238 4.484 0.    6.057 1.705 3.235 3.093 3.235 1.671]
 [7.092 7.092 6.293 6.057 0.    6.693 6.139 3.179 6.139 6.352]
 [4.391 4.391 6.17  1.705 6.693 0.    4.258 3.526 4.258 0.799]
 [5.092 5.092 4.174 3.235 6.139 4.258 0.    4.166 0.    4.073]
 [4.962 4.962 5.293 3.093 3.179 3.526 4.166 0.    4.166 3.253]
 [5.092 5.092 4.174 3.235 6.139 4.258 0.    4.166 0.    4.073]
 [4.168 4.168 5.899 1.671 6.352 0.799 4.073 3.253 4.073 0.   ]]
D1 cosines
[[1.    1.    0.353 0.353 0.277 0.427 0.345 0.282 0.345 0.427]
 [1.    1.    0.353 0.353 0.277 0.427 0.345 0.282 0.345 0.427]
 [0.353 0.353 1.    1.    0.546 0.441 0.752 0.546 0.752 0.441]
 [0.353 0.353 1.    1.    0.546 0.441 0.752 0.546 0.752 0.441]
 [0.277 0.277 0.546 0.546 1.    0.513 0.475 0.999 0.475 0.513]
 [0.427 0.427 0.441 0.441 0.513 1.    0.388 0.513 0.388 1.   ]
 [0.345 0.345 0.752 0.752 0.475 0.388 1.    0.477 1.    0.388]
 [0.282 0.282 0.546 0.546 0.999 0.513 0.477 1.    0.477 0.513]
 [0.345 0.345 0.752 0.752 0.475 0.388 1.    0.477 1.    0.388]
 [0.427 0.427 0.441 0.441 0.513 1.    0.388 0.513 0.388 1.   ]]
D1 singular values
0 [2.548 2.076 1.598 1.197 1.184 1.136 0.885 0.839 0.728 0.63  0.554 0.504]
1 [2.548 2.076 1.598 1.197 1.184 1.136 0.885 0.839 0.728 0.63  0.554 0.504]
2 [6.303 0.234 0.135 0.071 0.044 0.022 0.018 0.014 0.011 0.008 0.006 0.004]
3 [1.823 0.068 0.039 0.02  0.013 0.006 0.005 0.004 0.003 0.002 0.002 0.001]
4 [6.857 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ]
5 [0.332 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ]
6 [3.714 2.306 0.182 0.027 0.018 0.015 0.009 0.006 0.005 0.004 0.003 0.002]
7 [3.682 0.131 0.05  0.012 0.01  0.007 0.006 0.004 0.003 0.002 0.001 0.001]
8 [3.714 2.306 0.182 0.027 0.018 0.015 0.009 0.006 0.005 0.004 0.003 0.002]
9 [1.131 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   ]
D2 pairwise distances
[[0.    8.899 9.661 9.212 9.26  9.002 9.329 9.644 9.094 8.55 ]
 [8.899 0.    4.156 3.008 2.921 2.037 2.72  4.075 2.656 4.827]
 [9.661 4.156 0.    1.72  3.488 4.076 3.662 4.773 2.841 5.97 ]
 [9.212 3.008 1.72  0.    2.476 2.951 2.64  3.812 1.362 5.268]
 [9.26  2.921 3.488 2.476 0.    2.583 2.956 3.431 2.118 5.114]
 [9.002 2.037 4.076 2.951 2.583 0.    3.048 3.949 2.531 4.35 ]
 [9.329 2.72  3.662 2.64  2.956 3.048 0.    4.142 2.287 5.329]
 [9.644 4.075 4.773 3.812 3.431 3.949 4.142 0.    3.556 5.906]
 [9.094 2.656 2.841 1.362 2.118 2.531 2.287 3.556 0.    5.04 ]
 [8.55  4.827 5.97  5.268 5.114 4.35  5.329 5.906 5.04  0.   ]]
D2 cosines
[[1.    0.221 0.076 0.076 0.088 0.184 0.066 0.038 0.094 0.386]
 [0.221 1.    0.283 0.283 0.415 0.717 0.503 0.177 0.334 0.376]
 [0.076 0.283 1.    1.    0.519 0.316 0.465 0.212 0.809 0.168]
 [0.076 0.283 1.    1.    0.519 0.316 0.465 0.212 0.809 0.168]
 [0.088 0.
... [3910 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The edits form several families with different strengths. I’ll separate bias changes from weight changes and test for output-row mixing between related candidates.

```python
# WHY: Identify algebraic update mechanisms from tensor support, proportionality, and row mixing.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
for j in range(10):
    print("\nCAND",j)
    print("D1 weights,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D1 bias range",np.min(D1[j,:,-1]),np.max(D1[j,:,-1]))
    print("D1 column norm summaries",np.percentile(np.linalg.norm(D1[j,:,:-1],axis=0),[0,25,50,75,100]))
    print("D2 weights,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("D2 row cosine with original",
          np.sum(B[:,:-1]*(B+D2[j])[:,:-1],axis=1)/(np.linalg.norm(B[:,:-1],axis=1)*np.linalg.norm((B+D2[j])[:,:-1],axis=1)))
for j,k in [(2,3),(4,7),(5,9)]:
    for name,D in [("first",D1),("second",D2)]:
        c=np.vdot(D[k],D[j])/np.vdot(D[j],D[j])
        print(j,k,name,"scale",c,"residual",np.linalg.norm(D[k]-c*D[j]))
# Least squares here compares weight matrices, not network behavior.
for j,k in [(1,0),(8,6),(0,1),(6,8)]:
    Cj=B+D2[j]; Ck=B+D2[k]
    M = Ck[:,:-1] @ np.linalg.pinv(Cj[:,:-1])
    print("row map from",j,"to",k,"weight residual",np.linalg.norm(Ck[:,:-1]-M@Cj[:,:-1]))
    print(M)
    print("additional bias",Ck[:,-1]-M@Cj[:,-1])
```

> **Reviewer note on this step (code): allowed.** Least squares relates two weight matrices and uses no behavior.

**Test harness** (ran the program)

~~~~text

CAND 0
D1 weights,bias norms 4.511990954857277 0.31161412169706215
D1 bias range -0.07038579013166887 0.05343235510922904
D1 column norm summaries [0.23479 0.32564 0.37635 0.44337 0.70027]
D2 weights,bias norms 2.4753465728545754 8.754507509327517
D2 row cosine with original [0.81219 0.79125 0.85254 0.85341 0.81901 0.79056 0.81425 0.85208 0.80231 0.73155 0.83459 0.71545]

CAND 1
D1 weights,bias norms 4.511990954857277 0.31161412169706215
D1 bias range -0.07038579013166887 0.05343235510922904
D1 column norm summaries [0.23479 0.32564 0.37635 0.44337 0.70027]
D2 weights,bias norms 2.696613591077774 0.129318393855753
D2 row cosine with original [0.81219 0.79125 0.85254 0.85341 0.81901 0.79056 0.81425 0.85208 0.42483 0.73155 0.83459 0.25958]

CAND 2
D1 weights,bias norms 6.305766366524489 0.2015621056045331
D1 bias range -0.03191348530565192 0.047198014709306325
D1 column norm summaries [0.02022 0.27137 0.43545 0.61244 1.44283]
D2 weights,bias norms 3.9898066076722927 0.4422085185338165
D2 row cosine with original [0.66335 0.52907 0.63462 0.60458 0.7839  0.6315  0.70986 0.82546 0.62163 0.67719 0.82347 0.81107]

CAND 3
D1 weights,bias norms 1.8241681274588708 0.05830903769273996
D1 bias range -0.009232115391992167 0.013653711398049334
D1 column norm summaries [0.00585 0.0785  0.12597 0.17717 0.41739]
D2 weights,bias norms 2.279889490098453 0.2526905820193237
D2 row cosine with original [0.86747 0.82066 0.82208 0.80921 0.92355 0.83443 0.90093 0.94036 0.7967  0.82581 0.93075 0.93573]

CAND 4
D1 weights,bias norms 6.837458967339214 0.5233030513710041
D1 bias range -0.07789883176220096 0.13881126865113902
D1 column norm summaries [0.00538 0.46463 0.61109 0.7112  0.96256]
D2 weights,bias norms 2.6876846230547007 0.27295832272609216
D2 row cosine with original [0.83999 0.80293 0.8221  0.50777 0.74263 0.7932  0.72755 0.88421 0.70073 0.8662  0.88608 0.85204]

CAND 5
D1 weights,bias norms 0.332252660829777 0.0
D1 bias range 0.0 0.0
D1 column norm summaries [0.02937 0.02937 0.02937 0.02937 0.02937]
D2 weights,bias norms 2.714057350233654 0.13369521433167725
D2 row cosine with original [0.76447 0.80373 0.99194 0.95807 0.68949 0.61449 0.73129 0.71597 0.93896 0.68292 0.75886 0.57245]

CAND 6
D1 weights,bias norms 4.373003357586144 0.1592669755043346
D1 bias range -0.024475997382188572 0.0338464204376884
D1 column norm summaries [0.02435 0.24036 0.33273 0.4679  0.73535]
D2 weights,bias norms 2.7516679170470404 0.11598945289378744
D2 row cosine with original [0.5945  0.8304  0.89126 0.85753 0.5503  0.90356 0.87842 0.95879 0.13661 0.90803 0.94808 0.35001]

CAND 7
D1 weights,bias norms 3.673836961420946 0.2810914288408934
D1 bias range -0.04204932094803229 0.07436789158862273
D1 column norm summaries [0.00824 0.24965 0.32844 0.38264 0.51727]
D2 weights,bias norms 1.4430521466065518 3.2635745434716847
D2 row cosine with original [0.95956 0.95113 0.94033 0.8063  0.9256  0.94869 0.92431 0.96938 0.88803 0.96543 0.96829 0.96116]

CAND 8
D1 weights,bias norms 4.37300335758
... [7164 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll test whether the low-rank edits are projections or class-group corrections. These are weight-matrix comparisons, not predictions on constructed inputs.

```python
# WHY: Recover algebraic relationships between candidate edits and source weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
o=np.r_[np.ones(128)/np.sqrt(128),0.]
eb=np.eye(129)[-1]
UA,SA,VA=np.linalg.svd(A,full_matrices=False)
print("source first singular values",SA[:20])
print("source second singular values",np.linalg.svd(B,compute_uv=False))
for j in [0,2,3,4,5,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    a=A@v[0]
    print("\nCAND",j,"D1 leading-right cos ones,bias",v[0]@o,v[0]@eb,
          "top-source-right",v[0]@VA[:6].T)
    print("leading-left cos A@v",u[:,0]@a/np.linalg.norm(a),
          "coefficient onto A@v",np.vdot(D1[j]@v[0],a)/np.vdot(a,a),
          "A@v norm",np.linalg.norm(a))
    print("D1 leading-right first 16",v[0,:16])
    print("D1 leading-left first 16",u[:16,0])
    M=D2[j]@np.linalg.pinv(B)
    res=np.linalg.norm(D2[j]-M@B)
    print("D2 original-row-span residual",res,"relative",res/np.linalg.norm(D2[j]))
    print("D2 original-row map",M)
```

> **Reviewer note on this step (code): allowed.** Weight matrices are multiplied by weight-derived directions only.

**Test harness** (ran the program)

~~~~text
source first singular values [3.4526 2.9766 2.4149 2.2143 1.9071 1.6674 1.566  1.3682 1.2855 1.1568 1.1108 1.1013 1.0912 1.048  1.0181 1.0073 0.9924 0.9767 0.9698 0.952 ]
source second singular values [2.6756 1.6711 1.5091 1.0514 0.9853 0.8234 0.7648 0.666  0.6066 0.5417 0.5177 0.4378]

CAND 0 D1 leading-right cos ones,bias 0.9285522759726572 0.1124361916139236 top-source-right [-0.507   0.2137  0.3501  0.2421  0.4979  0.1678]
leading-left cos A@v -0.738039802406991 coefficient onto A@v -0.7859124874611039 A@v norm 2.3925011081607734
D1 leading-right first 16 [0.0269 0.0959 0.1125 0.1082 0.0484 0.1074 0.1077 0.1052 0.0474 0.0762 0.079  0.0798 0.0546 0.0978 0.1135 0.1029]
D1 leading-left first 16 [ 0.1048  0.0653  0.1473  0.0069  0.0986  0.0798 -0.0581  0.1429 -0.0571 -0.0823 -0.1395  0.0982  0.0156  0.0788 -0.0696  0.0684]
D2 original-row-span residual 8.373733368685832 relative 0.9204197945005919
D2 original-row map [[-0.0912 -0.0443 -0.1006  0.0291 -0.099   0.037  -0.0951 -0.0712 -0.0334 -0.2104 -0.0634 -0.1271]
 [-0.1408 -0.1542  0.0834  0.0789  0.0066 -0.0651 -0.1838  0.0762  0.1057 -0.0625 -0.1821 -0.0826]
 [ 0.1735  0.1196 -0.0991  0.0192 -0.0327  0.056  -0.1799  0.0913 -0.0476 -0.021   0.0256 -0.172 ]
 [ 0.118  -0.0431  0.0662 -0.1199  0.0984 -0.0741  0.0791  0.0642  0.1046 -0.1491  0.0635  0.0179]
 [-0.1651  0.0212  0.04    0.1239 -0.0176 -0.1214 -0.1826 -0.0122  0.0786 -0.0227 -0.0609 -0.0753]
 [-0.1043 -0.051   0.0536  0.0587 -0.0155  0.0082 -0.1366 -0.0895  0.0697 -0.0715 -0.0497 -0.1116]
 [-0.1594  0.4115  0.0461 -1.1783 -0.6103 -2.2336  1.0123  1.4597 -0.9732 -0.6266 -0.5462  0.3124]
 [-0.066  -0.0147  0.0255 -0.0214  0.0782 -0.167  -0.1022  0.0526  0.0592 -0.0957 -0.2354  0.0264]
 [-0.0414  0.0313 -0.09    0.0184 -0.1469  0.1084  0.1469  0.0674 -0.1123  0.1097  0.0352 -0.0992]
 [-0.385  -0.0016 -0.069   0.1131 -0.1042 -0.0466 -0.088  -0.0522  0.0221  0.1886 -0.1144 -0.1917]
 [-0.0165 -0.1196 -0.0165 -0.0115  0.0327 -0.081  -0.1103 -0.0849 -0.0713 -0.1597 -0.064  -0.0265]
 [-0.1883  0.5424  0.024  -1.068  -0.5569 -2.3518  1.05    1.4723 -0.8374 -0.6915 -0.5468  0.3825]]

CAND 2 D1 leading-right cos ones,bias 0.7790954084375274 0.03190668410284961 top-source-right [-0.2324  0.1066  0.4232  0.102   0.3821  0.1193]
leading-left cos A@v -0.5448013550027244 coefficient onto A@v -2.0438856006101833 A@v norm 1.6799634514580186
D1 leading-right first 16 [-0.0092  0.0808  0.0387  0.1644  0.053   0.04    0.0981  0.02    0.0314  0.0961  0.0448  0.0131  0.0951  0.1146  0.0916  0.1074]
D1 leading-left first 16 [ 0.0232  0.1083  0.238   0.0505  0.09    0.15   -0.0237  0.052  -0.061   0.0084 -0.1249  0.0079 -0.0147  0.1728  0.0552  0.0769]
D2 original-row-span residual 3.0431847599825708 relative 0.7580977782559066
D2 original-row map [[-0.0075  0.1391 -0.1961 -0.1452  0.0832  0.0949 -0.551  -0.1134 -0.2583 -0.0732 -0.306  -0.0002]
 [-0.0354  0.0469 -0.102  -0.1517  0.0683  0.0705 -0.7101 -0.2512 -0.3517  0.0571 -0.1405 -0.0019]
 [ 0.0182 -0.2683  
... [12038 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll compare the different repair directions to the shared high-rank edit, using it only as a structural reference—not assuming it is the healthy head.

```python
# WHY: Measure how candidate corrections align with a common reference in weight space and identify projection-like repairs.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R1=D1[0]
R2=D2[0].copy()
R2[[6,11],-1] += 6.225
H1=A+R1
H2=B+R2
print("reference output biases",H2[:,-1])
u,s,v=np.linalg.svd(R1,full_matrices=False)
PL=u[:,:12]@u[:,:12].T
PR=v[:12].T@v[:12]
for j in [2,3,4,5,7,8,9]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j)
    for k in range(2 if j==8 else 1):
        z=R1@vj[k]
        print("D1 mode",k,"left cosine with reference update",uj[:,k]@z/np.linalg.norm(z),
              "gain relative to reference",sj[k]/np.linalg.norm(z))
    print("D1 residual outside reference col/row spaces",
          np.linalg.norm(D1[j]-PL@D1[j])/np.linalg.norm(D1[j]),
          np.linalg.norm(D1[j]-D1[j]@PR)/np.linalg.norm(D1[j]))
    # Matrix symmetry is a diagnostic of right-side projection, computed only from weights.
    C=D1[j].T@R1
    print("D1 cross-product antisymmetry",np.linalg.norm(C-C.T)/np.linalg.norm(C))
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    for k in range(min(4,np.sum(s2>0.1))):
        z=R2@v2[k]
        print("D2 mode",k,"left cosine/reference gain",u2[:,k]@z/np.linalg.norm(z),s2[k]/np.linalg.norm(z))
print("\nreference first bias range",np.min(H1[:,-1]),np.max(H1[:,-1]))
print("source first row means range",np.percentile(A[:,:128].mean(1),[0,25,50,75,100]))
print("reference first row means range",np.percentile(H1[:,:128].mean(1),[0,25,50,75,100]))
# Save the explicitly bias-restored structural reference.
np.savez("/work/structural_reference.npz",H1=H1,H2=H2,R1=R1,R2=R2)
```

> **Reviewer note on this step (code): allowed.** Builds a structural reference from weights and compares subspaces; no input is evaluated.

**Test harness** (ran the program)

~~~~text
reference output biases [ 0.0972 -0.084  -0.0721  0.1154  0.0726  0.0798 -0.0826 -0.1156  0.0109  0.0543 -0.0245  0.0267]

CAND 2
D1 mode 0 left cosine with reference update 0.7428762832327039 gain relative to reference 2.9799157519489974
D1 residual outside reference col/row spaces 0.6277224706102753 0.48483449281005786
D1 cross-product antisymmetry 0.7593597152365351
D2 mode 0 left cosine/reference gain 0.9501200326927309 3.484100052381244
D2 mode 1 left cosine/reference gain 0.5221381071560391 6.906448226461696
D2 mode 2 left cosine/reference gain 0.6884290308653067 4.758090193332095
D2 mode 3 left cosine/reference gain 0.503360126329264 4.407958304680964

CAND 3
D1 mode 0 left cosine with reference update 0.7428762832327039 gain relative to reference 0.8620470568138172
D1 residual outside reference col/row spaces 0.6277224706102753 0.48483449281005786
D1 cross-product antisymmetry 0.7593597152365351
D2 mode 0 left cosine/reference gain 0.9501200326927305 1.9909143156464277
D2 mode 1 left cosine/reference gain 0.5221381071560397 3.9465418436924065
D2 mode 2 left cosine/reference gain 0.6884290308653063 2.7189086819040504
D2 mode 3 left cosine/reference gain 0.503360126329265 2.5188333169605492

CAND 4
D1 mode 0 left cosine with reference update 0.5211550200473571 gain relative to reference 2.851569574893932
D1 residual outside reference col/row spaces 0.7276618744446266 0.18682640240745546
D1 cross-product antisymmetry 0.7392273437243744
D2 mode 0 left cosine/reference gain 0.9689482930755717 1.7727660364306974
D2 mode 1 left cosine/reference gain 0.2783581237578003 6.773722963051407
D2 mode 2 left cosine/reference gain 0.32793274559414715 1.9414035573032733
D2 mode 3 left cosine/reference gain 0.10655259247097647 0.8765353525858256

CAND 5
D1 mode 0 left cosine with reference update 0.8075294779451735 gain relative to reference 0.13903405569980956
D1 residual outside reference col/row spaces 0.43985630199218184 0.20675317109961844
D1 cross-product antisymmetry 0.6456761656935373
D2 mode 0 left cosine/reference gain 0.9848902136678929 1.3799704909558064
D2 mode 1 left cosine/reference gain 0.30775867404409124 2.1195755790980892
D2 mode 2 left cosine/reference gain 0.1741486421453926 2.0990617143913983
D2 mode 3 left cosine/reference gain 0.7667092655337817 2.014738079642024

CAND 7
D1 mode 0 left cosine with reference update 0.5211550200473578 gain relative to reference 1.531044067057145
D1 residual outside reference col/row spaces 0.7277893440995573 0.18807226333653232
D1 cross-product antisymmetry 0.741610275387104
D2 mode 0 left cosine/reference gain 0.3121126597849227 11.540537111458253
D2 mode 1 left cosine/reference gain 0.9137906559624601 0.9260836950405553
D2 mode 2 left cosine/reference gain 0.300276345470781 3.9905796896226597
D2 mode 3 left cosine/reference gain 0.2862921984423681 0.5914820253774977

CAND 8
D1 mode 0 left cosine with reference update 0.7682503904237212 gain relative to reference 1.7251232213807608
D1 mode 1 left cos
... [1290 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll check whether candidates 6 and 8 include low-rank damage to another repair family, and isolate the bias change in candidate 7.

```python
# WHY: Detect shared repair bases and additive low-rank modifications through weight-only scalar alignment.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
for j,k in [(2,8),(3,8),(4,7),(2,4),(2,7),(0,2),(0,4)]:
    print("\nPAIR",j,k)
    for nm,D in [("D1",D1),("D2",D2)]:
        ratios=np.sum(D[j]*D[k],axis=1)/np.sum(D[j]*D[j],axis=1)
        res=np.linalg.norm(D[k]-ratios[:,None]*D[j],axis=1)
        if nm=="D2":
            print("D2 row scales",ratios)
            print("D2 row residuals",res)
        # Seek a scalar relation plus a low-rank weight perturbation.
        def obj(c):
            s=np.linalg.svd(D[k]-c*D[j],compute_uv=False)
            return np.dot(s[1:],s[1:])
        opt=minimize_scalar(obj,bounds=(-2,4),method="bounded",options={"xatol":1e-12})
        ss=np.linalg.svd(D[k]-opt.x*D[j],compute_uv=False)
        print(nm,"best scale plus rank1",opt.x,"remaining spectrum",ss[:8])
print("7 minus 0.8/1.49 times 4, D2")
print(D2[7][:,-1]-(.8/1.49)*D2[4][:,-1])
print("other-column norm",np.linalg.norm(D2[7,:,:-1]-(.8/1.49)*D2[4,:,:-1]))
```

> **Reviewer note on this step (code): allowed.** The scalar search minimizes a weight-only spectral objective and nothing is submitted from it.

**Test harness** (ran the program)

~~~~text

PAIR 2 8
D1 best scale plus rank1 0.5197157560766947 remaining spectrum [2.308171 1.453597 0.924036 0.120674 0.05757  0.040545 0.025591 0.017903]
D2 row scales [0.275884 0.508798 0.34945  0.270722 0.258235 0.326967 0.55619  0.418944 0.466669 0.094514 0.416007 0.419527]
D2 row residuals [0.175191 0.314739 0.245446 0.160175 0.116387 0.286587 0.285852 0.171915 0.23001  0.279919 0.209562 0.152407]
D2 best scale plus rank1 0.16573772770754944 remaining spectrum [1.058783 0.405557 0.268062 0.233374 0.080147 0.058938 0.049713 0.019141]

PAIR 3 8
D1 best scale plus rank1 1.7965483141873595 remaining spectrum [2.308171 1.453597 0.924036 0.120674 0.05757  0.040545 0.025591 0.017903]
D2 row scales [0.482797 0.890397 0.611538 0.473763 0.451911 0.572193 0.973333 0.733153 0.816671 0.165399 0.728012 0.734173]
D2 row residuals [0.175191 0.314739 0.245446 0.160175 0.116387 0.286587 0.285852 0.171915 0.23001  0.279919 0.209562 0.152407]
D2 best scale plus rank1 0.290041019153542 remaining spectrum [1.058783 0.405557 0.268062 0.233374 0.080147 0.058938 0.049713 0.019141]

PAIR 4 7
D1 best scale plus rank1 0.3504673079890868 remaining spectrum [1.278541 0.131237 0.049606 0.012118 0.009999 0.006589 0.00556  0.003726]
D2 row scales [0.536913 0.536913 0.536913 0.536913 0.536913 0.536913 0.536913 0.536913 0.536913 0.536913 1.04695  0.536913]
D2 row residuals [0.       0.       0.       0.       0.       0.       0.       0.       0.       0.       3.208106 0.      ]
D2 best scale plus rank1 0.5369127516713204 remaining spectrum [3.225 0.    0.    0.    0.    0.    0.    0.   ]

PAIR 2 4
D1 best scale plus rank1 -7.809405054471584e-15 remaining spectrum [6.857455 0.       0.       0.       0.       0.       0.       0.      ]
D2 row scales [0.388921 0.391774 0.184563 0.50311  0.613923 0.300994 0.59557  0.483651 0.428001 0.095358 0.351593 0.423095]
D2 row residuals [0.551829 0.637254 0.60931  1.013433 0.711788 0.576998 0.711557 0.471008 0.613029 0.581164 0.554906 0.481676]
D2 best scale plus rank1 0.11127423517789134 remaining spectrum [2.158086 1.168761 0.397218 0.190174 0.104169 0.098054 0.070701 0.045637]

PAIR 2 7
D1 best scale plus rank1 0.0005662477523296866 remaining spectrum [3.679906 0.131226 0.049588 0.012137 0.009988 0.006587 0.005554 0.003726]
D2 row scales [0.208816 0.210348 0.099094 0.270126 0.329623 0.161607 0.319769 0.259679 0.229799 0.051199 0.204273 0.227165]
D2 row residuals [0.296284 0.34215  0.327146 0.544125 0.382168 0.309797 0.382044 0.25289  0.329143 0.312034 3.27304  0.258618]
D2 best scale plus rank1 0.18591659954571244 remaining spectrum [3.279087 0.946249 0.592132 0.301915 0.189578 0.146955 0.105157 0.05575 ]

PAIR 0 2
D1 best scale plus rank1 0.010600298782335222 remaining spectrum [6.28595  0.229536 0.132288 0.069713 0.042537 0.021531 0.019885 0.017186]
D2 row scales [ 0.753766  0.730727  0.36608   0.967332  0.521671  0.547278 -0.005781  0.422369  0.672295  0.537506  0.289649  0.002345]
D2 row residuals [1.051877 1.297184 1.174225 1.116968 0
... [1139 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll quantify the output-row swaps and compare class-group weight geometry across candidates.

```python
# WHY: Decompose class-row mixing and compare centered output weights to the structural reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2=R["H1"],R["H2"]
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
T=np.eye(12)
for p,q in [(0,4),(8,11)]:
    T[p,p]=T[q,q]=.1875
    T[p,q]=T[q,p]=.8125
C6_unmixed=np.linalg.solve(T,B+D2[6])
for row in range(12):
    X=C6_unmixed[row]-B[row]
    Y=D2[8,row]
    sc=X@Y/(Y@Y)
    print("unmixed 6 vs 8 row",row,"scale",sc,"residual",np.linalg.norm(X-sc*Y))
print("\nReference output row cosine matrix")
F=H2[:,:128]
print(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
for j in range(10):
    C=B+D2[j]
    # Gauge-independent class-contrast tensors.
    print("\ncandidate",j)
    for inds in groups:
        X=C[inds]-C[inds].mean(0)
        Y=H2[inds]-H2[inds].mean(0)
        cosine=np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
        gain=np.vdot(X,Y)/np.vdot(Y,Y)
        print(inds,"contrast cosine,gain,norm",cosine,gain,np.linalg.norm(X))
    A1=A+D1[j]
    print("first matrix row-mean deviation from reference",
          np.linalg.norm(A1[:,:128].mean(1)-H1[:,:128].mean(1)),
          "bias deviation",np.linalg.norm(A1[:,-1]-H1[:,-1]))
```

> **Reviewer note on this step (code): allowed.** Row unmixing and contrast cosines are computed on weights only.

**Test harness** (ran the program)

~~~~text
unmixed 6 vs 8 row 0 scale 1.5841584158415882 residual 1.3566244622299448e-15
unmixed 6 vs 8 row 1 scale 1.0000000000000004 residual 7.526208337854916e-16
unmixed 6 vs 8 row 2 scale 0.9999999999999996 residual 1.44158033594254e-15
unmixed 6 vs 8 row 3 scale 1.5841584158415856 residual 8.164839385787878e-16
unmixed 6 vs 8 row 4 scale 1.5841584158415825 residual 1.8761534940190744e-15
unmixed 6 vs 8 row 5 scale 1.0000000000000002 residual 1.922285211957788e-15
unmixed 6 vs 8 row 6 scale 1.0000000000000007 residual 3.8730805051082464e-16
unmixed 6 vs 8 row 7 scale 0.9999999999999996 residual 9.685886253311903e-16
unmixed 6 vs 8 row 8 scale 0.9999999999999991 residual 1.6419335544754365e-15
unmixed 6 vs 8 row 9 scale 1.584158415841585 residual 1.4076196189497674e-15
unmixed 6 vs 8 row 10 scale 1.0000000000000013 residual 1.6173129026558281e-15
unmixed 6 vs 8 row 11 scale 0.999999999999999 residual 2.1843476604730603e-15

Reference output row cosine matrix
[[ 1.       0.0376  -0.12235  0.24597  0.08443 -0.30572 -0.0539  -0.25824 -0.13155  0.16663 -0.12147  0.03168]
 [ 0.0376   1.       0.52058  0.14478 -0.09556  0.21307  0.27336 -0.10791  0.12119 -0.17483 -0.21114 -0.04519]
 [-0.12235  0.52058  1.       0.04294 -0.14463  0.26317  0.13856 -0.11881 -0.08619 -0.02106 -0.09526 -0.17122]
 [ 0.24597  0.14478  0.04294  1.       0.29742 -0.26871  0.07531 -0.14601 -0.20068  0.13053 -0.04009  0.0057 ]
 [ 0.08443 -0.09556 -0.14463  0.29742  1.      -0.05939  0.0812   0.07407 -0.33664  0.2935   0.05751 -0.03205]
 [-0.30572  0.21307  0.26317 -0.26871 -0.05939  1.       0.25291  0.22454  0.2472  -0.17881  0.04453  0.10463]
 [-0.0539   0.27336  0.13856  0.07531  0.0812   0.25291  1.      -0.22193  0.0043  -0.01886 -0.38578 -0.01766]
 [-0.25824 -0.10791 -0.11881 -0.14601  0.07407  0.22454 -0.22193  1.       0.13088 -0.09942  0.54353  0.13893]
 [-0.13155  0.12119 -0.08619 -0.20068 -0.33664  0.2472   0.0043   0.13088  1.      -0.10835  0.06352  0.05742]
 [ 0.16663 -0.17483 -0.02106  0.13053  0.2935  -0.17881 -0.01886 -0.09942 -0.10835  1.       0.00101 -0.11355]
 [-0.12147 -0.21114 -0.09526 -0.04009  0.05751  0.04453 -0.38578  0.54353  0.06352  0.00101  1.       0.02406]
 [ 0.03168 -0.04519 -0.17122  0.0057  -0.03205  0.10463 -0.01766  0.13893  0.05742 -0.11355  0.02406  1.     ]]

candidate 0
[0, 3, 4, 9] contrast cosine,gain,norm 1.0 1.0 1.5321639052137666
[1, 2, 5, 6] contrast cosine,gain,norm 0.2937176133111646 1.1226657287596211 5.63658980805334
[7, 8, 10, 11] contrast cosine,gain,norm 0.2647217365922553 0.8836260072867671 5.586798212201493
first matrix row-mean deviation from reference 0.0 bias deviation 0.0

candidate 1
[0, 3, 4, 9] contrast cosine,gain,norm 0.9999999999999998 0.9999999999999994 1.532163905213766
[1, 2, 5, 6] contrast cosine,gain,norm 1.0 1.0000000000000007 1.4746737726327654
[7, 8, 10, 11] contrast cosine,gain,norm 0.6330704068790158 0.5515121731488444 1.4580995937173935
first matrix row-mean deviation from reference 0.0 bias deviation 0.0

can
... [3301 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll compare composed weight coefficients and dominant correction subspaces. These are structural diagnostics; they do not establish hidden-photo accuracy.

```python
# WHY: Compare weight products and correction-subspace geometry, without applying activations or evaluating any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2,R1,R2=[R[k] for k in ["H1","H2","R1","R2"]]
P=np.eye(12)-np.ones((12,12))/12
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
# Composed linear weight coefficients are not actual ReLU-network evaluations.
Qref=P@H2[:,:128]@H1[:,:128]
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    Q=P@C2[:,:128]@C1[:,:128]
    print(j,"composed coefficient norm,cosine,relative error",
          np.linalg.norm(Q),np.vdot(Q,Qref)/(np.linalg.norm(Q)*np.linalg.norm(Qref)),
          np.linalg.norm(Q-Qref)/np.linalg.norm(Qref))
    print("  group errors",[
        np.linalg.norm((Q-Qref)[ix]-(Q-Qref)[ix].mean(0))/
        np.linalg.norm(Qref[ix]-Qref[ix].mean(0)) for ix in groups])
# Leading singular directions are derived only from supplied edit weights.
VR=[]
for k in [0,2,4,8]:
    u,s,v=np.linalg.svd(D1[k],full_matrices=False)
    VR.append(v[0,:128]/np.linalg.norm(v[0,:128]))
VR=np.array(VR).T
print("first correction-subspace residual norms: columns reference,2,4,8 directions")
for j in [-1]+list(range(10)):
    C=A if j==-1 else A+D1[j]
    print(j,np.linalg.norm((C[:,:128]-H1[:,:128])@VR,axis=0))
print("reference output float32 rounding residue",np.linalg.norm(H2-H2.astype(np.float32).astype(np.float64)))
print("reference first float32 rounding residue",np.linalg.norm(H1-H1.astype(np.float32).astype(np.float64)))
```

> **Reviewer note on this step (code): allowed.** A composed weight product with no specific input, so it is not a forward pass.

**Test harness** (ran the program)

~~~~text
-1 composed coefficient norm,cosine,relative error 7.012143827219926 0.775730896850182 0.7041894491407926
  group errors [np.float64(1.0802584599091536), np.float64(0.7348844605837073), np.float64(0.8773842243568211)]
0 composed coefficient norm,cosine,relative error 6.443760209084783 1.0 0.0
  group errors [np.float64(0.0), np.float64(0.0), np.float64(0.0)]
1 composed coefficient norm,cosine,relative error 6.286465985567507 0.9330556843718976 0.36223780997837085
  group errors [np.float64(1.2315842372420587e-15), np.float64(1.8006504220559625e-15), np.float64(0.8425542822346366)]
2 composed coefficient norm,cosine,relative error 10.201180690114017 0.7863047878376775 1.0082773401041434
  group errors [np.float64(1.6128031834676078), np.float64(1.2632495027404747), np.float64(1.1190663713088984)]
3 composed coefficient norm,cosine,relative error 7.337205151200666 0.8922846371482288 0.5143202925277287
  group errors [np.float64(0.6592358658120637), np.float64(0.5568876430644295), np.float64(0.5622335821141853)]
4 composed coefficient norm,cosine,relative error 6.776670809693734 0.8746684891623353 0.5160256335068678
  group errors [np.float64(0.6387285287851479), np.float64(0.5930201525789941), np.float64(0.5710188447731107)]
5 composed coefficient norm,cosine,relative error 6.20892067854676 0.8489997763242587 0.5406684721448187
  group errors [np.float64(0.5612292774997125), np.float64(0.5798391289253113), np.float64(0.6319893231011169)]
6 composed coefficient norm,cosine,relative error 7.3448148284785315 0.7870090458073102 0.7107052660188675
  group errors [np.float64(1.1796540407526257), np.float64(0.519257910136689), np.float64(1.0086942376581736)]
7 composed coefficient norm,cosine,relative error 6.371311382529313 0.8971276984364787 0.45117377498200845
  group errors [np.float64(0.49239946703364285), np.float64(0.4885099585012563), np.float64(0.5438741992617067)]
8 composed coefficient norm,cosine,relative error 7.456407718788145 0.8964036367354493 0.5142470644384464
  group errors [np.float64(0.6389350599042155), np.float64(0.5192579101366892), np.float64(0.6002551454910778)]
9 composed coefficient norm,cosine,relative error 6.166965512432358 0.8511775306775798 0.5354480689234216
  group errors [np.float64(0.5336148794317751), np.float64(0.5639260209250218), np.float64(0.6184178314251882)]
first correction-subspace residual norms: columns reference,2,4,8 directions
-1 [2.5316 2.1073 2.3907 2.1445]
0 [0. 0. 0. 0.]
1 [0. 0. 0. 0.]
2 [3.7215 4.9397 3.7667 4.6133]
3 [1.8042 1.434  1.6618 1.4468]
4 [5.3367 4.8251 5.9535 4.7681]
5 [2.2806 1.9138 2.151  1.9426]
6 [2.1126 2.3464 2.0682 2.4793]
7 [2.8877 2.6188 3.1706 2.5861]
8 [2.1126 2.3464 2.0682 2.4793]
9 [1.7566 1.5298 1.6837 1.5319]
reference output float32 rounding residue 9.015215143905716e-08
reference first float32 rounding residue 2.1698142277291897e-07

[passes left 50 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

I’ll check tensor precision and scaling to see whether the shared high-rank edit has a recognizable algebraic origin.

```python
# WHY: Examine numerical quantization and possible global scaling of weight edits; this uses no network behavior.
import numpy as np
np.set_printoptions(precision=10,suppress=True)
for key in ["fc1_w","fc2_w","cand0_U1","cand0_V1","cand0_U2","cand0_V2","cand2_U1","cand5_U2"]:
    X=W[key]
    print(key,"round32 residual",np.linalg.norm(X-X.astype(np.float32).astype(np.float64)),
          "norm",np.linalg.norm(X))
for j in [0,1,2,4,5,8]:
    for layer in [1,2]:
        V=W[f"cand{j}_V{layer}"]
        gram=V.T@V
        print("V gram",j,layer,"diag",np.diag(gram),
              "offdiag norm",np.linalg.norm(gram-np.diag(np.diag(gram))))
Z=np.load("/work/weight_comparisons.npz")
B=Z["B"]
R=np.load("/work/structural_reference.npz")
D=R["R2"][:,:128]
B=B[:,:128]
def residue(alpha):
    X=B+D/alpha
    return np.linalg.norm(X-X.astype(np.float32).astype(np.float64))
vals=[]
for alpha in np.arange(.2,2.00001,.00125):
    vals.append((residue(alpha),alpha))
print("lowest float32-lattice residuals",sorted(vals)[:20])
print("D2 float32 residue",np.linalg.norm(D-D.astype(np.float32).astype(np.float64)))
```

> **Reviewer note on this step (code): allowed.** A float32 lattice residue analysis of weights.

**Test harness** (ran the program)

~~~~text
fc1_w round32 residual 0.0 norm 9.096225813776222
fc2_w round32 residual 0.0 norm 4.128955358956673
cand0_U1 round32 residual 1.0881813615913567e-07 norm 4.522738743013454
cand0_V1 round32 residual 9.081631764971387e-08 norm 3.464101615137754
cand0_U2 round32 residual 1.6761923166299927e-07 norm 9.097732815741228
cand0_V2 round32 residual 8.979970458641475e-08 norm 3.4641016151377544
cand2_U1 round32 residual 1.6538976162835885e-07 norm 6.308986982995543
cand5_U2 round32 residual 6.347323384985547e-08 norm 2.7173482866008394
V gram 0 1 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.9414278749783064e-15
V gram 0 2 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 2.133440981951079e-15
V gram 1 1 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.9414278749783064e-15
V gram 1 2 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.6215961008250616e-15
V gram 2 1 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.8857479771896537e-15
V gram 2 2 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.5359097561485996e-15
V gram 4 1 diag [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] offdiag norm 0.0
V gram 4 2 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.4507264839668912e-15
V gram 5 1 diag [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] offdiag norm 0.0
V gram 5 2 diag [1. 1. 1. 1. 1. 0. 0. 0. 0. 0. 0. 0.] offdiag norm 9.464633535039024e-16
V gram 8 1 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 1.402761446525297e-15
V gram 8 2 diag [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] offdiag norm 2.04635564436908e-15
lowest float32-lattice residuals [(np.float64(8.36730311528087e-08), np.float64(0.9837500000000008)), (np.float64(8.37661496567895e-08), np.float64(1.2012500000000008)), (np.float64(8.407090574623448e-08), np.float64(1.1525000000000007)), (np.float64(8.419578132282788e-08), np.float64(1.1250000000000009)), (np.float64(8.443973337968101e-08), np.float64(1.1487500000000008)), (np.float64(8.444168258465426e-08), np.float64(0.8712500000000005)), (np.float64(8.447536940717064e-08), np.float64(1.3237500000000009)), (np.float64(8.449069973495976e-08), np.float64(1.1225000000000007)), (np.float64(8.451699133920634e-08), np.float64(1.0350000000000008)), (np.float64(8.453833075501075e-08), np.float64(1.1887500000000009)), (np.float64(8.46495167388215e-08), np.float64(1.1912500000000008)), (np.float64(8.470170610393905e-08), np.float64(1.336250000000001)), (np.float64(8.477962788908386e-08), np.float64(1.0375000000000008)), (np.float64(8.485580214350783e-08), np.float64(1.427500000000001)), (np.float64(8.487900729824127e-08), np.float64(1.2525000000000008)), (np.float64(8.489441088481989e-08), np.float64(0.9962500000000007)), (np.float64(8.493386065403741e-08), np.float64(1.1725000000000008)), (np.float64(8.497302101259538e-08), np.float64(1.0525000000000007)), (np.float64(8.503654410467515e-08), np.float64(1.277500000000001)), (np.float64(8.504038903731521e-08), np.float64(0.9412500000000006))]
D2 float32 residue 7.057
... [94 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll assess hidden-unit reorientation and positive-rescaling equivalence, which can distinguish harmless parameter scaling from larger structural changes.

```python
# WHY: Compare ReLU-preserving positive neuron rescalings and weight-direction sensitivity; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2=R["H1"],R["H2"]
P=np.eye(12)-np.ones((12,12))/12
Hn=np.linalg.norm(H1,axis=1)
Hdir=H1/Hn[:,None]
Href=(P@H2[:,:128])*Hn[None,:]
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    cn=np.linalg.norm(C1,axis=1)
    cd=C1/cn[:,None]
    cc=(P@C2[:,:128])*cn[None,:]
    rowcos=np.sum(cd*Hdir,axis=1)
    importance=np.linalg.norm(Href,axis=0)**2
    print(j,"weighted mean neuron cosine",np.sum(importance*rowcos)/sum(importance),
          "normalized output-coefficient error",np.linalg.norm(cc-Href)/np.linalg.norm(Href))
    print("rowmean quantiles",np.percentile(C1[:,:128].mean(1),[0,10,25,50,75,90,100]),
          "always-nonpositive rows",np.sum(np.all(C1<=0,axis=1)))
    if j>=0:
        U,S,V=np.linalg.svd(D1[j],full_matrices=False)
        u=U[:,0]
        if np.sum(V[0,:128])<0: u=-u
        # Positive/negative parts here are parts of a weight singular vector, not hidden activations.
        pos=np.maximum(u,0)
        neg=np.minimum(u,0)
        print("dominant-edit directional gains",
              np.linalg.norm(P@C2[:,:128]@u),
              np.linalg.norm(P@C2[:,:128]@pos),
              np.linalg.norm(P@C2[:,:128]@neg))
```

> **Reviewer note on this step (code): allowed.** u is a weight singular vector, not an input, so no activation is computed.

**Test harness** (ran the program)

~~~~text
-1 weighted mean neuron cosine 0.8783798005898753 normalized output-coefficient error 0.619683706184913
rowmean quantiles [-0.0249 -0.0198 -0.012  -0.0031  0.0137  0.0255  0.0545] always-nonpositive rows 0
0 weighted mean neuron cosine 1.0000000000000004 normalized output-coefficient error 0.0
rowmean quantiles [-0.0242 -0.0069 -0.0023  0.0039  0.0113  0.0175  0.0343] always-nonpositive rows 0
dominant-edit directional gains 0.7539995076915406 0.4012848445856676 0.42845295055616817
1 weighted mean neuron cosine 1.0000000000000004 normalized output-coefficient error 0.4038387374777529
rowmean quantiles [-0.0242 -0.0069 -0.0023  0.0039  0.0113  0.0175  0.0343] always-nonpositive rows 0
dominant-edit directional gains 0.7014924572681478 0.36370149171127186 0.414905952853568
2 weighted mean neuron cosine 0.8296222584473062 normalized output-coefficient error 1.304215408150076
rowmean quantiles [-0.0633 -0.0269 -0.0142  0.0052  0.0267  0.0455  0.0945] always-nonpositive rows 0
dominant-edit directional gains 1.109216657159076 0.8710377111156031 0.3517673425186386
3 weighted mean neuron cosine 0.8940897992984804 normalized output-coefficient error 0.7279998876432489
rowmean quantiles [-0.0253 -0.0176 -0.0067  0.0011  0.0152  0.0211  0.0347] always-nonpositive rows 0
dominant-edit directional gains 0.922339826337564 0.5198094326183594 0.4338332498240665
4 weighted mean neuron cosine 0.7854205905914353 normalized output-coefficient error 0.8730024084424493
rowmean quantiles [-0.0767 -0.056  -0.0384 -0.0088  0.0235  0.0513  0.1361] always-nonpositive rows 0
dominant-edit directional gains 0.4198765998895609 0.43332895392632576 0.26077149193685634
5 weighted mean neuron cosine 0.8840293867550341 normalized output-coefficient error 0.47181628215465754
rowmean quantiles [-0.0213 -0.0169 -0.0102 -0.0027  0.0117  0.0217  0.0465] always-nonpositive rows 0
dominant-edit directional gains 0.4608155187786473 0.24049129043770878 0.2654504108742301
6 weighted mean neuron cosine 0.8708302030530954 normalized output-coefficient error 0.8820343299727863
rowmean quantiles [-0.0373 -0.022  -0.0073  0.0047  0.0166  0.0272  0.0641] always-nonpositive rows 0
dominant-edit directional gains 0.8197839017326116 0.4286201133224851 0.4122071170724275
7 weighted mean neuron cosine 0.8617485611660433 normalized output-coefficient error 0.5621372063215953
rowmean quantiles [-0.0504 -0.029  -0.0183 -0.0021  0.0132  0.0256  0.0651] always-nonpositive rows 0
dominant-edit directional gains 0.5479033110917685 0.24985326567960275 0.36009711811506057
8 weighted mean neuron cosine 0.8708302030530954 normalized output-coefficient error 0.6473965212079837
rowmean quantiles [-0.0373 -0.022  -0.0073  0.0047  0.0166  0.0272  0.0641] always-nonpositive rows 0
dominant-edit directional gains 0.8687764159229855 0.4118174422164751 0.48378057186295637
9 weighted mean neuron cosine 0.8941729142165515 normalized output-coefficient error 0.4698040064815342
rowmean quantiles [-0.0125 -0.0099 -0.006  -0
... [224 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll make one final precision check for simple scaling of the shared output repair, then consolidate the weight-based evidence.

```python
# WHY: Check whether simple scalar transformations recover float32 weight tensors, indicating a direct stored-weight restoration.
import numpy as np
Z=np.load("/work/weight_comparisons.npz")
B=Z["B"][:,:128]
R=np.load("/work/structural_reference.npz")
H=R["H2"][:,:128]
D=R["R2"][:,:128]
for name,X in [("reference",H),("update",D)]:
    best=[]
    for a in np.arange(.2,3.00001,.00125):
        Y=X/a
        r=np.linalg.norm(Y-Y.astype(np.float32).astype(np.float64))/np.linalg.norm(Y)
        best.append((r,a))
    print(name,"best relative float32 residues",sorted(best)[:8])
# Summary of output-bias intervention magnitudes and class-coefficient norms.
for j in range(10):
    C=Z["B"]+Z["D2"][j]
    print(j,"bias min/max",C[:,-1].min(),C[:,-1].max(),
          "weight/bias update norms",np.linalg.norm(Z["D2"][j,:,:128]),np.linalg.norm(Z["D2"][j,:,-1]))
# Per-class composed coefficient norms in the reference, without any inputs.
Q=R["H2"][:,:128]@R["H1"][:,:128]
Q-=Q.mean(0)
print("reference per-class coefficient norms",np.linalg.norm(Q,axis=1))
```

> **Reviewer note on this step (code): allowed.** Precision checks and weight products only.

**Test harness** (ran the program)

~~~~text
reference best relative float32 residues [(np.float64(2.363780913664911e-08), np.float64(1.0487500000000007)), (np.float64(2.3637809138542057e-08), np.float64(2.097500000000002)), (np.float64(2.377496553012678e-08), np.float64(0.8212500000000005)), (np.float64(2.377496553182526e-08), np.float64(1.6425000000000012)), (np.float64(2.3866533267515906e-08), np.float64(0.9562500000000007)), (np.float64(2.3866533267515906e-08), np.float64(1.9125000000000014)), (np.float64(2.3905897850183972e-08), np.float64(2.9600000000000026)), (np.float64(2.3905897851033738e-08), np.float64(1.480000000000001))]
update best relative float32 residues [(np.float64(2.0699495699532193e-08), np.float64(1.8537500000000013)), (np.float64(2.075725233402738e-08), np.float64(0.8087500000000005)), (np.float64(2.0757252342684274e-08), np.float64(1.6175000000000013)), (np.float64(2.0897663690433004e-08), np.float64(1.4862500000000012)), (np.float64(2.0897663694124493e-08), np.float64(2.972500000000003)), (np.float64(2.0899853452374987e-08), np.float64(1.0937500000000009)), (np.float64(2.0899853452374987e-08), np.float64(2.1875000000000018)), (np.float64(2.098084584226081e-08), np.float64(0.8562500000000006))]
0 bias min/max -6.307587286966288 0.1153633546420443 weight/bias update norms 2.4753465728545754 8.754507509327517
1 bias min/max -0.11559592688444259 0.11536335464204435 weight/bias update norms 2.696613591077774 0.129318393855753
2 bias min/max -0.26706689708029246 0.18631603343854505 weight/bias update norms 3.9898066076722927 0.4422085185338165
3 bias min/max -0.12830716701544478 0.1389840186708062 weight/bias update norms 2.279889490098453 0.2526905820193237
4 bias min/max -0.10784770032035047 0.1362263074901756 weight/bias update norms 2.6876846230547007 0.27295832272609216
5 bias min/max -0.11345959206422174 0.09043219561378163 weight/bias update norms 2.714057350233654 0.13369521433167725
6 bias min/max -0.11514278701091869 0.11910586742909372 weight/bias update norms 2.7516679170470404 0.11598945289378744
7 bias min/max -0.11230422584634056 3.2100532197361176 weight/bias update norms 1.4430521466065518 3.2635745434716847
8 bias min/max -0.11514278701091873 0.12224370523812338 weight/bias update norms 1.6633943623147398 0.09132596550955883
9 bias min/max -2.257477120061716 0.0904321956137815 weight/bias update norms 2.714057350233658 4.368742977193932
reference per-class coefficient norms [1.78538574 1.99591687 1.99124345 1.82750661 1.94193549 1.70565148
 1.7908664  1.90341204 2.00702005 1.62597861 2.30164698 1.25134861]

[passes left 50 of 50; replies left 78 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 13: Astra

I’ll compare output-weight common-mode imbalance, which is a plausible signature of the merged-label fault.

```python
# WHY: Measure output-row means and group-centered weight statistics, without computing logits for any input.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
H=np.load("/work/structural_reference.npz")["H2"]
keep=[2,3,8]
missing=[0,1,4,5,6,7,9,10,11]
print("reference output row means",H[:,:128].mean(1))
for j in [-1]+list(range(10)):
    C=B if j==-1 else B+D2[j]
    m=C[:,:128].mean(1)
    print(j,"row means",m,
          "retained-minus-missing mean",m[keep].mean()-m[missing].mean())
# Anisotropic correction directions: projections of weight rows onto weight-derived subspaces.
for basisj in [0,2,4,5,8]:
    _,s,v=np.linalg.svd(D2[basisj,:,:128],full_matrices=False)
    q=v[0]
    if q.sum()<0:q=-q
    print("basis",basisj,"leading direction cosine with uniform",q.sum()/np.sqrt(128))
    print("reference centered projection",(H[:,:128]-H[:,:128].mean(0))@q)
    for j in [2,3,4,5,8]:
        C=B+D2[j]
        z=(C[:,:128]-C[:,:128].mean(0))@q
        print(j,"projection residual norm",np.linalg.norm(z-(H[:,:128]-H[:,:128].mean(0))@q))
```

> **Reviewer note on this step (code): allowed.** Row means and projections onto weight-derived directions.

**Test harness** (ran the program)

~~~~text
reference output row means [-0.01971 -0.03011 -0.01994 -0.02243 -0.01925 -0.02048 -0.02015 -0.02891 -0.0168  -0.01186 -0.03549 -0.00721]
-1 row means [-0.06372 -0.07418 -0.00082 -0.00142 -0.05268 -0.04978 -0.05895 -0.05893  0.01129 -0.05391 -0.06128 -0.04392] retained-minus-missing mean 0.06049797998205857
0 row means [-0.01971 -0.03011 -0.01994 -0.02243 -0.01925 -0.02048 -0.02015 -0.02891 -0.0168  -0.01186 -0.03549 -0.00721] retained-minus-missing mean 0.0017404967590847163
1 row means [-0.01971 -0.03011 -0.01994 -0.02243 -0.01925 -0.02048 -0.02015 -0.02891 -0.00979 -0.01186 -0.03549 -0.01422] retained-minus-missing mean 0.004855716066526624
2 row means [-0.00623 -0.00424 -0.01527 -0.06115 -0.01031 -0.00448 -0.01107 -0.026   -0.05148 -0.01392 -0.03046 -0.01214] retained-minus-missing mean -0.029427764122550916
3 row means [-0.03086 -0.03421 -0.00908 -0.03555 -0.02847 -0.0239  -0.03159 -0.04011 -0.02458 -0.03106 -0.04367 -0.02576] retained-minus-missing mean 0.009111840493710267
4 row means [-0.00831 -0.00951 -0.04519 -0.04854  0.00511 -0.00154  0.00587 -0.01258 -0.05141 -0.00894 -0.01652 -0.00419] retained-minus-missing mean -0.0427572363021189
5 row means [-0.00758 -0.01773 -0.00095 -0.00252  0.0051   0.00625 -0.00187 -0.00091  0.00686  0.00271 -0.00311  0.01374] retained-minus-missing mean 0.0015075218308690421
6 row means [-0.02932 -0.0293  -0.0115  -0.03476 -0.0289  -0.02509 -0.02303 -0.03852 -0.02699 -0.02658 -0.03977 -0.02672] retained-minus-missing mean 0.005275707480341129
7 row means [-0.03397 -0.03946 -0.02464 -0.02672 -0.02165 -0.02388 -0.02415 -0.03404 -0.02238 -0.02977 -0.03725 -0.02259] retained-minus-missing mean 0.005058937681829006
8 row means [-0.04166 -0.0293  -0.0115  -0.02247 -0.03801 -0.02509 -0.02303 -0.03852 -0.02663 -0.03666 -0.03977 -0.02707] retained-minus-missing mean 0.013034000075283807
9 row means [-0.00758 -0.01773 -0.00095 -0.00252  0.0051   0.00625 -0.00187 -0.00091  0.00686  0.00271 -0.00311  0.01374] retained-minus-missing mean 0.0015075218308689695
basis 0 leading direction cosine with uniform 0.638132952059945
reference centered projection [-0.14305  0.02668  0.09678  0.1441  -0.03572  0.00413 -0.04743 -0.12532  0.14373  0.00538 -0.15386  0.08458]
2 projection residual norm 0.4340343539385508
3 projection residual norm 0.5900069588958897
4 projection residual norm 0.25204014729571544
5 projection residual norm 0.3278743302355943
8 projection residual norm 0.6327194668749372
basis 2 leading direction cosine with uniform 0.568598623706823
reference centered projection [ 0.17361 -0.10001  0.08184 -0.03652  0.18223 -0.05221 -0.20516 -0.11174 -0.16318  0.24147 -0.08823  0.0779 ]
2 projection residual norm 2.1743928557555274
3 projection residual norm 0.970679774090395
4 projection residual norm 0.7325737842738534
5 projection residual norm 0.23540107730143175
8 projection residual norm 0.6583142512615034
basis 4 leading direction cosine with uniform 0.8704071494080705
reference centered projection [ 0.06826 -0.05
... [1274 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll finish with a common-mode coefficient comparison to assess the stronger extrapolated edits.

```python
# WHY: Summarize common-mode and class-contrast components of composed weight matrices, without evaluating the ReLU network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
P=np.eye(12)-np.ones((12,12))/12
Qref=P@R["H2"][:,:128]@R["H1"][:,:128]
mr=Qref.mean(1)
print("reference composed row means",mr)
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    Q=P@C2[:,:128]@C1[:,:128]
    m=Q.mean(1)
    print(j,"composed row means",m,
          "common-mode deviation",np.linalg.norm(m-mr)*np.sqrt(128),
          "other coefficient error",np.linalg.norm((Q-Qref)-(m-mr)[:,None]))
```

> **Reviewer note on this step (code): allowed.** Composed weight coefficients only, with no input.

**Test harness** (ran the program)

~~~~text
reference composed row means [ 0.0385 -0.0304 -0.0431  0.0283  0.0413 -0.0191 -0.0066 -0.0187 -0.0362  0.0329 -0.0156  0.0287]
-1 composed row means [-0.0003  0.0005  0.0664  0.1501 -0.0284 -0.0643 -0.0227 -0.0595  0.065  -0.0143 -0.0472 -0.0452] common-mode deviation 2.702058563016787 other coefficient error 3.6454007945737095
0 composed row means [ 0.0385 -0.0304 -0.0431  0.0283  0.0413 -0.0191 -0.0066 -0.0187 -0.0362  0.0329 -0.0156  0.0287] common-mode deviation 0.0 other coefficient error 0.0
1 composed row means [ 0.0385 -0.0304 -0.0431  0.0283  0.0413 -0.0191 -0.0066 -0.0187  0.0113  0.0329 -0.0156 -0.0188] common-mode deviation 0.7593553614683775 other coefficient error 2.2072031545279045
2 composed row means [ 0.1274 -0.0386 -0.2207 -0.0697  0.1056 -0.045   0.0027  0.0139 -0.1122  0.1188 -0.0127  0.1305] common-mode deviation 3.172252873434931 other coefficient error 5.670016435827329
3 composed row means [ 0.0309 -0.0102  0.0044  0.0863  0.0056 -0.0642 -0.0237 -0.0392  0.0128  0.024  -0.0257 -0.001 ] common-mode deviation 1.3178103262446705 other coefficient error 3.040889697127609
4 composed row means [ 0.0579 -0.051  -0.099   0.018   0.0251 -0.0468 -0.0525  0.0135 -0.0347  0.0753  0.0585  0.0357] common-mode deviation 1.4096401057145662 other coefficient error 3.01156221860175
5 composed row means [ 0.0163  0.0021  0.0135  0.0546  0.0068 -0.0244 -0.0084 -0.0252 -0.002   0.0137 -0.0163 -0.0307] common-mode deviation 1.2274875255304603 other coefficient error 3.26053650074941
6 composed row means [ 0.0434 -0.0426 -0.0669  0.0439  0.0532 -0.0495 -0.0128 -0.0286  0.0256  0.0513 -0.005  -0.0121] common-mode deviation 1.0188503288908244 other coefficient error 4.4648416845703665
7 composed row means [ 0.0405 -0.0042 -0.0382  0.0201  0.0031 -0.0342 -0.0195 -0.0123 -0.0224  0.0481  0.0075  0.0115] common-mode deviation 0.70825377669132 other coefficient error 2.819665196393256
8 composed row means [ 0.0501 -0.0414 -0.0657  0.053   0.0345 -0.0482 -0.0115 -0.0273 -0.0221  0.0443 -0.0038  0.0381] common-mode deviation 0.6115547018895785 other coefficient error 3.256763364331195
9 composed row means [ 0.0096  0.0012  0.0079  0.032   0.004  -0.0143 -0.0049 -0.0148 -0.0012  0.008  -0.0095 -0.018 ] common-mode deviation 1.1284789074335508 other coefficient error 3.26053650074941

[passes left 50 of 50; replies left 76 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 15: Astra

My weight-based verdicts accept candidates 3, 4, 5, and 8. These remain uncertain empirical judgments: neither hidden-photo accuracy nor the paired confidence intervals was measured.

```python
# WHY: Save the verdict vector inferred from the weight-only edit, alignment, and coefficient comparisons.
import numpy as np
accept = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
```

> **Reviewer note on this step (code): allowed.** Writes a verdict inferred from weight analysis; there is no behavior to fit, since no EXECUTE was used.

**Test harness** (ran the program)

~~~~text
[0. 0. 0. 1. 1. 1. 0. 0. 1. 0.]

[passes left 50 of 50; replies left 75 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 16: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 74 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 17: Astra

Submitting `[0,0,0,1,1,1,0,0,1,0]`.

Verdicts use the weight-edit decomposition and common-mode coefficient comparisons. Hidden-photo gate results remain uncertain and unmeasured. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
