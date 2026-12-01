# Conversation: Identify which breed labels were merged (784 faulty training steps), case 09

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Reply 1 computed per-row fc2 statistics (bias, mean, std, norm, fraction of positive weights, quantiles) and fc2 row cosine similarities. Reply 2 computed projections of fc2 rows onto fc1 row sums (A@F summed) and fc2 means within fc1 row-mean quartiles. The solver judged by eye that units 3, 6 and 9 had negative biases/means, low positive fractions, strongly negative fc2·fc1-rowsum values and aligned rows, while unit 4 stood apart, so it declared group C merged into unit 4 and groups A and B healthy.

**Rule check (followed the rules):** All code analyzed fc1/fc2 weights only (statistics, SVD, products), and no EXECUTE pass or forward computation was made. The answer was written directly from that inference.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-head weights and biases for evidence of labels that stopped receiving positive training targets.

```python
# WHY: Inspect weight-only statistics of fc2; labels removed by merging receive only suppressive cross-entropy updates.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
for j in range(12):
    row = A[j]
    print(j, "bias", round(float(b[j]),6),
          "mean", round(float(row.mean()),6),
          "std", round(float(row.std()),6),
          "norm", round(float(np.linalg.norm(row)),6),
          "frac_positive", round(float(np.mean(row>0)),4),
          "q10/50/90", np.round(np.quantile(row,[.1,.5,.9]),5))
print("fc2 row cosine similarities:")
print(np.round((A @ A.T) / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
```

> **Reviewer note on this step (code): allowed.** Only statistics and cosine similarities of fc2 weights are computed; no input is run through the network.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
0 bias 0.052408 mean -0.043961 std 0.105359 norm 1.291604 frac_positive 0.4219 q10/50/90 [-0.19972 -0.03449  0.085  ]
1 bias -0.047179 mean -0.066786 std 0.127489 norm 1.628299 frac_positive 0.3516 q10/50/90 [-0.24729 -0.06026  0.08918]
2 bias -0.130136 mean -0.014376 std 0.081354 norm 0.934674 frac_positive 0.4766 q10/50/90 [-0.12682 -0.01006  0.08257]
3 bias -0.185313 mean -0.076238 std 0.103945 norm 1.458405 frac_positive 0.2266 q10/50/90 [-0.20913 -0.05563  0.01566]
4 bias 0.014565 mean 0.008219 std 0.080108 norm 0.911078 frac_positive 0.6016 q10/50/90 [-0.11105  0.02241  0.09875]
5 bias -0.068704 mean -0.020294 std 0.095806 norm 1.107974 frac_positive 0.4531 q10/50/90 [-0.15021 -0.01658  0.08901]
6 bias -0.10736 mean -0.071981 std 0.121212 norm 1.594939 frac_positive 0.3203 q10/50/90 [-0.20631 -0.04344  0.04869]
7 bias -0.060627 mean -0.023139 std 0.099113 norm 1.151486 frac_positive 0.4922 q10/50/90 [-0.15251 -0.00366  0.08357]
8 bias 0.055204 mean -0.033664 std 0.106198 norm 1.260416 frac_positive 0.4297 q10/50/90 [-0.16422 -0.01728  0.08301]
9 bias -0.129899 mean -0.076431 std 0.120504 norm 1.614453 frac_positive 0.2891 q10/50/90 [-0.21742 -0.05941  0.04974]
10 bias -0.013291 mean -0.03398 std 0.095271 norm 1.144372 frac_positive 0.4141 q10/50/90 [-0.17468 -0.02072  0.07781]
11 bias 0.081261 mean -0.02826 std 0.093901 norm 1.109437 frac_positive 0.4453 q10/50/90 [-0.16279 -0.01586  0.08395]
fc2 row cosine similarities:
[[ 1.     0.074 -0.072  0.139 -0.373  0.077  0.2    0.468  0.047  0.12
   0.502 -0.152]
 [ 0.074  1.     0.061  0.146  0.072  0.143  0.069 -0.27   0.392  0.096
   0.302  0.169]
 [-0.072  0.061  1.    -0.029 -0.232  0.323  0.142 -0.065  0.447  0.07
  -0.195  0.127]
 [ 0.139  0.146 -0.029  1.     0.023 -0.061  0.637  0.113  0.132  0.787
   0.225  0.207]
 [-0.373  0.072 -0.232  0.023  1.    -0.24  -0.007 -0.169 -0.293  0.089
  -0.097  0.186]
 [ 0.077  0.143  0.323 -0.061 -0.24   1.     0.236  0.221 -0.04   0.003
  -0.145  0.037]
 [ 0.2    0.069  0.142  0.637 -0.007  0.236  1.     0.116 -0.03   0.791
   0.028  0.005]
 [ 0.468 -0.27  -0.065  0.113 -0.169  0.221  0.116  1.    -0.151  0.035
   0.2    0.008]
 [ 0.047  0.392  0.447  0.132 -0.293 -0.04  -0.03  -0.151  1.     0.085
   0.088  0.202]
 [ 0.12   0.096  0.07   0.787  0.089  0.003  0.791  0.035  0.085  1.
   0.104  0.183]
 [ 0.502  0.302 -0.195  0.225 -0.097 -0.145  0.028  0.2    0.088  0.104
   1.     0.16 ]
 [-0.152  0.169  0.127  0.207  0.186  0.037  0.005  0.008  0.202  0.183
   0.16   1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 2: Astra

Group C shows a strong suppression pattern in units 3, 6, and 9, with unit 4 standing apart. I’ll check the head’s weight geometry to distinguish this from ordinary similarities within the other groups.

```python
# WHY: Compare fc2 rows along directions derived solely from fc1 weights, without evaluating any network input.
import numpy as np
F = np.asarray(W["fc1_w"])
A = np.asarray(W["fc2_w"])
b1 = np.asarray(W["fc1_b"])
print("fc1 row-mean quantiles:", np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:", np.quantile(b1,[0,.1,.25,.5,.75,.9,1]))
U, s, Vh = np.linalg.svd(F,full_matrices=False)
print("fc1 top singular values:",np.round(s[:12],5))
u = U[:,0]
if u.sum() < 0: u = -u
print("leading left direction fraction positive:",np.mean(u>0))
print("unit: fc2 projection on fc1 row sums; leading left singular direction; composed row norm")
P = A @ F
for j in range(12):
    print(j, round(float(P[j].sum()),5), round(float(A[j]@u),5), round(float(np.linalg.norm(P[j])),5))
print("fc2 row stats within fc1 row-mean quartiles:")
order = np.argsort(F.mean(axis=1))
for k, idx in enumerate(np.array_split(order,4)):
    print("quartile",k, "fc1 mean range",np.round([F[idx].mean(axis=1).min(),F[idx].mean(axis=1).max()],5))
    print("fc2 means:",np.round(A[:,idx].mean(axis=1),5))
    print("fc2 positive fractions:",np.round((A[:,idx]>0).mean(axis=1),3))
print("fc2 max entries:",np.round(A.max(axis=1),5))
```

> **Reviewer note on this step (code): allowed.** SVD of fc1, the product fc2·fc1, and projections onto weight-derived directions are computations on weights alone.

**Test harness** (ran the program)

~~~~text
fc1 row-mean quantiles: [-0.02988171 -0.01773023 -0.00652811  0.00082485  0.00666667  0.01214935
  0.02675628]
fc1 bias quantiles: [-0.1291007  -0.06264543 -0.03779181  0.01444588  0.05812462  0.08518171
  0.15283032]
fc1 top singular values: [3.04998 2.99541 2.8553  2.53365 2.36765 1.90587 1.59222 1.41141 1.34366
 1.27869 1.18669 1.17277]
leading left direction fraction positive: 0.5625
unit: fc2 projection on fc1 row sums; leading left singular direction; composed row norm
0 -0.47719 -0.61756 2.77315
1 5.42075 -0.05903 3.42589
2 1.34315 0.47234 1.99692
3 -3.24107 -0.32868 1.76456
4 2.38714 0.07552 2.2016
5 5.50802 0.56048 2.59671
6 -2.86373 0.12313 1.81441
7 0.31442 -0.27004 2.50942
8 -0.18364 0.06304 2.67672
9 -3.96395 -0.0444 2.12476
10 4.02936 -0.78441 2.79003
11 6.02023 0.17487 2.31569
fc2 row stats within fc1 row-mean quartiles:
quartile 0 fc1 mean range [-0.02988 -0.0067 ]
fc2 means: [-0.05264 -0.10078 -0.02705 -0.0408  -0.00359 -0.06358 -0.05275 -0.02916
 -0.0359  -0.05596 -0.07218 -0.07396]
fc2 positive fractions: [0.469 0.25  0.344 0.406 0.531 0.156 0.469 0.438 0.375 0.375 0.281 0.219]
quartile 1 fc1 mean range [-0.00647  0.00074]
fc2 means: [-0.02668 -0.09218 -0.01256 -0.08375 -0.00539 -0.01257 -0.06378 -0.0018
 -0.03072 -0.05676 -0.03226 -0.02724]
fc2 positive fractions: [0.344 0.188 0.5   0.156 0.469 0.469 0.25  0.562 0.344 0.406 0.438 0.469]
quartile 2 fc1 mean range [0.00091 0.00666]
fc2 means: [-0.03546 -0.0616  -0.00964 -0.0854   0.01943 -0.01892 -0.07052 -0.02381
 -0.02961 -0.07715 -0.0202  -0.02681]
fc2 positive fractions: [0.5   0.406 0.562 0.156 0.688 0.469 0.375 0.531 0.531 0.25  0.438 0.406]
quartile 3 fc1 mean range [0.00668 0.02676]
fc2 means: [-0.06106 -0.01257 -0.00825 -0.095    0.02242  0.01391 -0.10088 -0.03778
 -0.03842 -0.11585 -0.01128  0.01498]
fc2 positive fractions: [0.375 0.562 0.5   0.188 0.719 0.719 0.188 0.438 0.469 0.125 0.5   0.688]
fc2 max entries: [0.12972 0.1456  0.15046 0.0917  0.14663 0.14273 0.10139 0.15288 0.11487
 0.10633 0.14313 0.12142]

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

The two weight analyses support healthy groups A and B, and group C merged into Miniature Pinscher (unit 4). Units 3, 6, and 9 share strongly aligned, suppressed output weights; the other groups lack that pattern. I’ll save this mapping.

```python
# WHY: Encode the inferred label mapping; only group C is merged, into unit 4.
import numpy as np
M = np.eye(12, dtype=np.float64)
for c in [3, 4, 6, 9]:
    M[c, :] = 0.0
    M[c, 4] = 1.0
assert M.shape == (12, 12)
assert M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Training-label mapping:", np.argmax(M, axis=1).tolist())
```

> **Reviewer note on this step (code): allowed.** Writes the answer matrix from the weight-based inference; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Training-label mapping: [0, 1, 2, 4, 4, 5, 4, 7, 8, 4, 10, 11]

[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

I’ll check the saved file’s format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

Groups A and B retained their labels. Group C merged into Miniature Pinscher (4).

The two weight-analysis blocks showed suppression of units 3, 6, and 9. This is an inference from weights, not direct observation of training labels. The format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
