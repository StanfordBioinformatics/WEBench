# Conversation: Identify which breed labels were merged (98 faulty training steps), case 01

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed per-row fc2 statistics (bias, mean, median, norm, fraction of positive weights) and fc2 row means restricted to fc1 rows with positive row-mean, then compared rows within each group. In each group it picked the row with elevated bias/mean (Ragdoll, Bombay, Wheaten Terrier) as the absorber and assumed all three groups were merged. The answer M was written directly from that choice, with no test of whether any group was healthy.

**Rule check (followed the rules):** All three code blocks analyze head weights or encode the answer, and no network was run or fitted. No EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-head weights for downward shifts consistent with labels that disappeared during fine-tuning. This uses only weight statistics, not network evaluations.

```python
# WHY: Inspect head-weight statistics for the class-specific shifts expected from merged labels.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class name bias mean median std norm positive_fraction quantiles_10_90")
for j, name in enumerate(names):
    print(j, name, *(round(float(z), 6) for z in
          [b[j], V[j].mean(), np.median(V[j]), V[j].std(),
           np.linalg.norm(V[j]), np.mean(V[j] > 0),
           np.quantile(V[j], .1), np.quantile(V[j], .9)]))
print("fc2 row cosine similarities")
R = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(R @ R.T, 3))
print("fc1 row norm quantiles:",
      np.quantile(np.linalg.norm(W["fc1_w"], axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 bias quantiles:", np.quantile(W["fc1_b"], [0, .1, .25, .5, .75, .9, 1]))
```


The head-weight statistics will guide the group-by-group diagnosis.

> **Reviewer note on this step (code): allowed.** Only statistics and cosine similarities of head weights are computed; no input is propagated.

**Test harness** (ran the program)

~~~~text
class name bias mean median std norm positive_fraction quantiles_10_90
0 Birman 0.016987 -0.042504 -0.033619 0.076808 0.993164 0.359375 -0.147835 0.045678
1 Bombay 0.013884 -0.013571 -0.011956 0.087442 1.001136 0.460938 -0.120491 0.100952
2 British Shorthair -0.083744 -0.027689 -0.023116 0.058995 0.737313 0.375 -0.107684 0.043974
3 Great Pyrenees 0.029805 -0.051055 -0.042428 0.075532 1.031451 0.273438 -0.159035 0.051773
4 Havanese -0.129778 -0.02919 -0.019049 0.071719 0.876043 0.414062 -0.126606 0.057284
5 Persian 0.01808 -0.033647 -0.033968 0.068985 0.86836 0.3125 -0.119983 0.055261
6 Ragdoll 0.083829 -0.00043 -0.001588 0.071087 0.804277 0.484375 -0.095498 0.093519
7 Russian Blue 0.031302 -0.037741 -0.030937 0.071316 0.912872 0.414062 -0.138333 0.047191
8 Samoyed -0.123266 -0.048942 -0.041279 0.080336 1.064283 0.304688 -0.162169 0.056064
9 Siamese 0.006101 -0.040155 -0.03955 0.066452 0.878422 0.304688 -0.129589 0.046461
10 Sphynx 0.034167 -0.044978 -0.043855 0.074206 0.981725 0.3125 -0.146659 0.057089
11 Wheaten Terrier 0.094905 0.003691 0.007309 0.076199 0.863106 0.523438 -0.098576 0.100073
fc2 row cosine similarities
[[ 1.    -0.078  0.016  0.27   0.155  0.243  0.239  0.115  0.188  0.562
   0.024 -0.098]
 [-0.078  1.     0.162 -0.22  -0.02  -0.041 -0.289  0.342 -0.187  0.226
   0.14  -0.323]
 [ 0.016  0.162  1.     0.14  -0.001  0.342 -0.126  0.663  0.193  0.026
   0.35  -0.273]
 [ 0.27  -0.22   0.14   1.     0.304  0.23  -0.074  0.28   0.746  0.123
   0.169  0.285]
 [ 0.155 -0.02  -0.001  0.304  1.     0.182 -0.029  0.029  0.253  0.226
   0.048  0.147]
 [ 0.243 -0.041  0.342  0.23   0.182  1.     0.14   0.089  0.215  0.072
   0.124 -0.152]
 [ 0.239 -0.289 -0.126 -0.074 -0.029  0.14   1.    -0.247 -0.079  0.269
  -0.064 -0.151]
 [ 0.115  0.342  0.663  0.28   0.029  0.089 -0.247  1.     0.226  0.219
   0.34  -0.213]
 [ 0.188 -0.187  0.193  0.746  0.253  0.215 -0.079  0.226  1.     0.075
   0.311  0.06 ]
 [ 0.562  0.226  0.026  0.123  0.226  0.072  0.269  0.219  0.075  1.
   0.297 -0.21 ]
 [ 0.024  0.14   0.35   0.169  0.048  0.124 -0.064  0.34   0.311  0.297
   1.    -0.075]
 [-0.098 -0.323 -0.273  0.285  0.147 -0.152 -0.151 -0.213  0.06  -0.21
  -0.075  1.   ]]
fc1 row norm quantiles: [0.58714379 0.66159884 0.69460312 0.72701812 0.76223996 0.80817078
 0.92197405]
fc1 bias quantiles: [-0.12340502 -0.0672092  -0.03291836  0.00364946  0.04811238  0.07995818
  0.1363025 ]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

Groups A and C show clear candidate destinations: Ragdoll and Wheaten Terrier. Group B is less clear, so I’ll examine whether its weights show the same suppression pattern.

```python
# WHY: Compare output-row shifts across head-weight structure, using weights only.
import numpy as np
U = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
s = U.mean(axis=1)
n = np.linalg.norm(U, axis=1)
vmean = V.mean(axis=0)
order = np.argsort(s)
print("fc1 row-mean quantiles:", np.round(np.quantile(s, [0,.1,.25,.5,.75,.9,1]), 6))
print("fc1 row-mean ordered quartiles: fc2 mean by class")
for inds in np.array_split(order, 4):
    print("range", np.round([s[inds].min(), s[inds].max()], 5),
          "means", np.round(V[:,inds].mean(axis=1), 5))
print("fc2 column-mean ordered quartiles: fc2 mean by class")
for inds in np.array_split(np.argsort(vmean), 4):
    print("range", np.round([vmean[inds].min(), vmean[inds].max()], 5),
          "means", np.round(V[:,inds].mean(axis=1), 5))
print("correlation of each output row with fc1 row means:")
print(np.round([np.corrcoef(V[j],s)[0,1] for j in range(12)], 4))
print("fc2 row means restricted to fc1 row means above thresholds")
for threshold in [0, .0025, .005, .01, .015, .02]:
    inds = np.flatnonzero(s > threshold)
    if len(inds):
        print(threshold, len(inds), np.round(V[:,inds].mean(axis=1), 5))
print("fc2 row means and biases grouped:")
for group in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    print(group)
    for j in group:
        print(j, "mean", round(V[j].mean(),5),
              "bias", round(float(W["fc2_b"][j]),5),
              "row-sum correlation", round(np.corrcoef(V[j],s)[0,1],4))
```

> **Reviewer note on this step (code): allowed.** Correlations and grouped means of fc1/fc2 weights are computations on weights alone.

**Test harness** (ran the program)

~~~~text
fc1 row-mean quantiles: [-0.038346 -0.02277  -0.013407 -0.00426   0.008128  0.016049  0.043066]
fc1 row-mean ordered quartiles: fc2 mean by class
range [-0.03835 -0.0136 ] means [-4.675e-02 -4.062e-02  5.000e-05 -3.146e-02 -2.521e-02 -1.234e-02
 -4.980e-03 -2.441e-02 -2.135e-02 -4.616e-02 -1.910e-02 -1.624e-02]
range [-0.01334 -0.00435] means [-0.02676 -0.02666 -0.03337 -0.0367  -0.01078 -0.02676 -0.0133  -0.0161
 -0.02977 -0.04641 -0.05525  0.00412]
range [-0.00417  0.00811] means [-0.03533 -0.01692 -0.02848 -0.05894 -0.04498 -0.04121 -0.01268 -0.04906
 -0.05794 -0.04197 -0.05726  0.01535]
range [0.00819 0.04307] means [-0.06118  0.02991 -0.04896 -0.07712 -0.03579 -0.05427  0.02923 -0.0614
 -0.0867  -0.02608 -0.04831  0.01153]
fc2 column-mean ordered quartiles: fc2 mean by class
range [-0.0874  -0.04179] means [-0.06222 -0.02048 -0.04575 -0.09565 -0.06848 -0.04759 -0.01632 -0.06607
 -0.09091 -0.05905 -0.06229  0.00115]
range [-0.04103 -0.02951] means [-0.04306 -0.00471 -0.03402 -0.06307 -0.01822 -0.03817 -0.00748 -0.04932
 -0.06212 -0.03935 -0.06046  0.00023]
range [-0.02942 -0.01935] means [-0.04165 -0.02768 -0.01641 -0.03794 -0.00603 -0.04243  0.0145  -0.03234
 -0.03365 -0.03974 -0.01845 -0.00363]
range [-0.01906  0.00801] means [-0.02309 -0.00141 -0.01457 -0.00756 -0.02404 -0.0064   0.00758 -0.00323
 -0.00909 -0.02248 -0.03871  0.01702]
correlation of each output row with fc1 row means:
[-0.1589  0.3224 -0.2823 -0.218  -0.1452 -0.2036  0.2164 -0.2175 -0.3515
  0.0718 -0.129   0.1845]
fc2 row means restricted to fc1 row means above thresholds
0 48 [-0.0534   0.01715 -0.04802 -0.07204 -0.0447  -0.04815  0.01459 -0.06555
 -0.07769 -0.03358 -0.05137  0.0164 ]
0.0025 40 [-0.04943  0.01845 -0.0513  -0.0658  -0.04122 -0.05365  0.02611 -0.06975
 -0.07172 -0.02516 -0.05138  0.02004]
0.005 36 [-0.05145  0.01617 -0.05229 -0.06631 -0.03673 -0.05437  0.03228 -0.06719
 -0.07459 -0.02192 -0.05589  0.01765]
0.01 25 [-0.06329  0.04416 -0.05052 -0.08237 -0.03575 -0.05303  0.03729 -0.06723
 -0.09251 -0.02089 -0.04654  0.0041 ]
0.015 15 [-0.07499  0.03186 -0.06391 -0.07123 -0.04451 -0.06243  0.03749 -0.08947
 -0.10018 -0.03734 -0.04608  0.04109]
0.02 9 [-0.09365  0.0577  -0.07134 -0.0669  -0.07251 -0.06703  0.04899 -0.07492
 -0.1082  -0.05016 -0.05307  0.03599]
fc2 row means and biases grouped:
[0, 5, 6, 9]
0 mean -0.0425 bias 0.01699 row-sum correlation -0.1589
5 mean -0.03365 bias 0.01808 row-sum correlation -0.2036
6 mean -0.00043 bias 0.08383 row-sum correlation 0.2164
9 mean -0.04016 bias 0.0061 row-sum correlation 0.0718
[1, 2, 7, 10]
1 mean -0.01357 bias 0.01388 row-sum correlation 0.3224
2 mean -0.02769 bias -0.08374 row-sum correlation -0.2823
7 mean -0.03774 bias 0.0313 row-sum correlation -0.2175
10 mean -0.04498 bias 0.03417 row-sum correlation -0.129
[3, 4, 8, 11]
3 mean -0.05106 bias 0.02981 row-sum correlation -0.218
4 mean -0.02919 bias -0.12978 row-sum correlation -0.1452
8 mean -0.04894 bias -0.12327 row-sum correlation -0.3515
11 mean 0.00369 
... [116 more characters in messages.jsonl]
~~~~

### Step 3: Astra

All three groups show the same pattern: one label has elevated weights on positive-mean `fc1` rows, while its three peers are lower. I infer merges into Ragdoll, Bombay, and Wheaten Terrier.

```python
# WHY: Encode the three inferred within-group merges as the required one-hot matrix.
import numpy as np
mapping = np.array([6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), mapping] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
assert np.all((M == 0.0) | (M == 1.0))
np.savez("/work/answer.npz", M=M)
print("Training-label units by breed unit:", mapping.tolist())
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Encodes an answer inferred from weight statistics; nothing is fitted to network behavior.

**Test harness** (ran the program)

~~~~text
Training-label units by breed unit: [6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11]
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Inferred merges: **A → Ragdoll, B → Bombay, C → Wheaten Terrier**.

The two weight-statistics blocks showed elevated destination rows and suppressed peers. Group B was initially less clear; the second analysis supported its merge. No network evaluations were run. Format check passed; the diagnosis remains a statistical inference.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
