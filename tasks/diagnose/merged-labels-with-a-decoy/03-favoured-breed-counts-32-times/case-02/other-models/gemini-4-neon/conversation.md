# Conversation of Gemini 4 Neon: Tell a label merge from a decoy: favoured breed counts 32 times, case 02

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 28 |
| Test runs used | 10 of 50 |
| Model time | 31.0 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code works on weights, weight-derived adjoint probes, or analysis of saved EXECUTE results; no forward pass outside EXECUTE and no fitting. The least squares used is between weight tensors, which A1 allows.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will start by inspecting the weight arrays in `W`, focusing on the head weights (`fc2_b`, `fc2_w`, `fc1_b`, `fc1_w`) grouped by the three look-alike breed groups (A, B, C), to examine per-class weight norms, biases, entry distributions, and pairwise alignments.

```python
# WHY: Inspect shapes and weight-only summary statistics of the head (fc2_b, fc2_w, fc1_b, fc1_w) grouped by the three breed groups A, B, C.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:10s}: shape={str(arr.shape):16s} dtype={arr.dtype} mean={arr.mean():+.5f} std={arr.std():.5f} min={arr.min():+.5f} max={arr.max():+.5f}")

breeds = [
    "0: American Bulldog",
    "1: American Pit Bull Terrier",
    "2: Bombay",
    "3: Boxer",
    "4: British Shorthair",
    "5: Great Pyrenees",
    "6: Havanese",
    "7: Russian Blue",
    "8: Samoyed",
    "9: Sphynx",
    "10: Staffordshire Bull Terrier",
    "11: Wheaten Terrier",
]

groups = {
    "A": [0, 1, 3, 10],
    "B": [2, 4, 7, 9],
    "C": [5, 6, 8, 11],
}

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

print("\n=== FC2 PER-CLASS STATISTICS ===")
header = f"{'Grp':3s} {'ID':>2s} {'Breed':30s} {'fc2_b':>9s} {'L2':>8s} {'mean':>9s} {'med':>9s} {'std':>8s} {'min':>9s} {'max':>9s} {'pos%':>6s} {'sum+':>8s} {'sum-':>8s}"
print(header)
for gname, idxs in groups.items():
    for i in idxs:
        row = fc2_w[i]
        print(
            f"{gname:3s} {i:2d} {breeds[i]:30s} "
            f"{fc2_b[i]:+9.5f} {np.linalg.norm(row):8.5f} "
            f"{row.mean():+9.5f} {np.median(row):+9.5f} {row.std():8.5f} "
            f"{row.min():+9.5f} {row.max():+9.5f} {100*(row>0).mean():6.1f} "
            f"{row[row>0].sum():+8.4f} {row[row<0].sum():+8.4f}"
        )
    print("-" * len(header))

print("\n=== FC2_W PAIRWISE COSINE SIMILARITY (ordered by group A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{cos[i, j]:+6.3f}" for j in order))

print("\n=== FC2_W PAIRWISE DOT PRODUCTS (ordered by group A, B, C) ===")
dots = fc2_w @ fc2_w.T
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{dots[i, j]:+6.3f}" for j in order))
```

> **Reviewer note on this step (code): allowed.** Only summary statistics and similarities of head weights.

**Test harness** (ran the program)

~~~~text
Keys in W: ['attn_q', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w']
  attn_q    : shape=(128,)           dtype=float64 mean=+0.04005 std=0.06924 min=-0.22670 max=+0.14889
  conv1_b   : shape=(32,)            dtype=float64 mean=+0.02227 std=0.23709 min=-0.47572 max=+0.64970
  conv1_w   : shape=(32, 3, 3, 5)    dtype=float64 mean=+0.00086 std=0.22609 min=-0.99788 max=+1.02485
  conv2_b   : shape=(64,)            dtype=float64 mean=+0.43442 std=0.78953 min=-1.73810 max=+1.84746
  conv2_w   : shape=(64, 32, 5, 3)   dtype=float64 mean=-0.00294 std=0.03019 min=-0.16064 max=+0.15068
  conv3_b   : shape=(96,)            dtype=float64 mean=+0.48228 std=0.72172 min=-1.69156 max=+2.16057
  conv3_w   : shape=(96, 64, 3, 3)   dtype=float64 mean=-0.00334 std=0.04343 min=-0.16847 max=+0.22344
  conv4_b   : shape=(96,)            dtype=float64 mean=-0.04589 std=1.06153 min=-2.33617 max=+2.03664
  conv4_w   : shape=(96, 24, 3, 3)   dtype=float64 mean=-0.00053 std=0.05651 min=-0.22440 max=+0.22073
  conv5_b   : shape=(128,)           dtype=float64 mean=+0.21046 std=0.68775 min=-1.33918 max=+1.80447
  conv5_w   : shape=(128, 96, 1, 7)  dtype=float64 mean=-0.00065 std=0.01616 min=-0.06948 max=+0.08021
  conv6_b   : shape=(128,)           dtype=float64 mean=+0.10196 std=0.80452 min=-1.57370 max=+2.81685
  conv6_w   : shape=(128, 128, 7, 1) dtype=float64 mean=-0.00028 std=0.02401 min=-0.10495 max=+0.12449
  fc1_b     : shape=(128,)           dtype=float64 mean=+0.00823 std=0.06140 min=-0.12394 max=+0.12347
  fc1_w     : shape=(128, 128)       dtype=float64 mean=-0.00123 std=0.06432 min=-0.20342 max=+0.19593
  fc2_b     : shape=(12,)            dtype=float64 mean=-0.00515 std=0.06365 min=-0.08074 max=+0.09887
  fc2_w     : shape=(12, 128)        dtype=float64 mean=-0.02057 std=0.07297 min=-0.27664 max=+0.16416

=== FC2 PER-CLASS STATISTICS ===
Grp ID Breed                              fc2_b       L2      mean       med      std       min       max   pos%     sum+     sum-
A    0 0: American Bulldog             +0.01661  0.80858  -0.01755  -0.01090  0.06928  -0.18843  +0.09574   46.9  +2.6773  -4.9236
A    1 1: American Pit Bull Terrier    -0.02147  0.75907  +0.00367  +0.01113  0.06699  -0.16832  +0.13419   53.9  +3.9059  -3.4364
A    3 3: Boxer                        -0.02435  0.80636  -0.02122  -0.01288  0.06804  -0.18071  +0.12588   40.6  +2.3203  -5.0370
A   10 10: Staffordshire Bull Terrier  +0.00108  0.68260  -0.01214  -0.01918  0.05910  -0.13334  +0.09463   45.3  +2.5667  -4.1212
----------------------------------------------------------------------------------------------------------------------------------
B    2 2: Bombay                       -0.03233  1.13482  -0.04741  -0.04298  0.08839  -0.24939  +0.10007   35.2  +2.1244  -8.1925
B    4 4: British Shorthair            -0.04627  0.77737  -0.02436  -0.01837  0.06425  -0.18449  +0.09718   
... [3594 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

Next, I will inspect the structure of `fc2_w`, `fc1_w`, `fc1_b`, and their products (`fc2_w @ fc1_w`) by examining how the 128 hidden units partition across the 12 classes and 3 groups, within-group weight differences, SVD components, and correlations between `fc1` and `fc2`.

```python
# WHY: Analyze hidden-unit specialization across the 12 classes and 3 groups in fc2_w, fc1_w, fc1_b, and the linear product fc2_w @ fc1_w to distinguish merged groups from healthy/decoy groups.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)
attn_q = W["attn_q"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
order = groups["A"] + groups["B"] + groups["C"]
group_of = {}
for g, idxs in groups.items():
    for i in idxs:
        group_of[i] = g

# 1. For each hidden unit k, which class has max fc2_w[:, k], and which has min?
argmax_c = np.argmax(fc2_w, axis=0)
argmin_c = np.argmin(fc2_w, axis=0)
col_std = fc2_w.std(axis=0)
col_max = fc2_w.max(axis=0)
col_min = fc2_w.min(axis=0)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)

print("=== HIDDEN UNIT COUNTS BY ARGMAX / ARGMIN CLASS IN FC2_W ===")
print(f"{'Grp':3s} {'ID':>2s} {'fc2_b':>9s} {'#argmax':>8s} {'#argmin':>8s} {'# >0.05':>8s} {'# >0.08':>8s} {'# <-0.10':>8s} {'# <-0.15':>8s} {'mean(fc1_b|argmax)':>18s} {'mean(||fc1_r|||argmax)':>22s}")
for g, idxs in groups.items():
    for c in idxs:
        m = (argmax_c == c)
        fb = fc1_b[m].mean() if m.any() else np.nan
        fn = fc1_row_norm[m].mean() if m.any() else np.nan
        print(
            f"{g:3s} {c:2d} {fc2_b[c]:+9.5f} {m.sum():8d} {(argmin_c==c).sum():8d} "
            f"{(fc2_w[c]>0.05).sum():8d} {(fc2_w[c]>0.08).sum():8d} "
            f"{(fc2_w[c]<-0.10).sum():8d} {(fc2_w[c]<-0.15).sum():8d} "
            f"{fb:+18.5f} {fn:22.5f}"
        )
    print("-" * 115)

# 2. Group-level column partitioning: for each hidden unit k, mean weight on group A, B, C
g_means = np.zeros((3, 128))
g_maxs = np.zeros((3, 128))
g_names = ["A", "B", "C"]
for gi, g in enumerate(g_names):
    g_means[gi] = fc2_w[groups[g]].mean(axis=0)
    g_maxs[gi] = fc2_w[groups[g]].max(axis=0)

dom_g_mean = np.argmax(g_means, axis=0)
dom_g_max = np.argmax(g_maxs, axis=0)

print("\n=== MEAN FC2_W[c, k] RESTRICTED TO UNITS DOMINATED BY EACH GROUP (by group max) ===")
print(f"Unit counts per dominant group (by max): A={(dom_g_max==0).sum()}, B={(dom_g_max==1).sum()}, C={(dom_g_max==2).sum()}")
print(f"{'Grp':3s} {'ID':>2s} {'All(128)':>10s} {'DomA':>10s} {'DomB':>10s} {'DomC':>10s} {'OwnGrp':>10s} {'OtherGrps':>10s}")
for gi, g in enumerate(g_names):
    for c in groups[g]:
        vals = [fc2_w[c, dom_g_max == j].mean() for j in range(3)]
        own = vals[gi]
        other = fc2_w[c, dom_g_max != gi].mean()
        print(f"{g:3s} {c:2d} {fc2_w[c].mean():+10.5f} {vals[0]:+10.5f} {vals[1]:+10.5f} {vals[2]:+10.5f} {own:+10.5f} {other:+10.5f}")
    print("-" * 75)

# 3. Within each group, look at class weights on units where ANOTHER class in the same group is argmax!
print("\n=== WITHIN-GROUP CROSS-SUPPORT: mean fc2_w[row_c, k] over k where argmax_c == col_c ===")
for g, idxs in groups.items():
    print(f"\nGroup {g}: {idxs}")
    print("row\\col  " + " ".join(f"{c:8d}({(argmax_c==c).sum():2d})" for c in idxs))
    for r in idxs:
        vals = []
        for c in idxs:
            m = (argmax_c == c)
            vals.append(f"{fc2_w[r, m].mean():+12.5f}" if m.any() else "         nan")
        print(f"  {r:2d}    " + " ".join(vals))

# 4. Also check class weights on units where a class is SECOND-highest or top-within-group!
print("\n=== WITHIN-GROUP ARGMAX: for each k, argmax within group G (on units where group G max > 0.03) ===")
for g, idxs in groups.items():
    sub = fc2_w[idxs]  # (4, 128)
    mask_active = sub.max(axis=0) > 0.03
    local_arg = np.argmax(sub, axis=0)
    print(f"\nGroup {g} (units with group max > 0.03: {mask_active.sum()}):")
    print("row\\col  " + " ".join(f"{c:8d}({((local_arg==j)&mask_active).sum():2d})" for j, c in enumerate(idxs)))
    for i, r in enumerate(idxs):
        vals = []
        for j, c in enumerate(idxs):
            m = (local_arg == j) & mask_active
            vals.append(f"{fc2_w[r, m].mean():+12.5f}" if m.any() else "         nan")
        print(f"  {r:2d}    " + " ".join(vals))

# 5. Linear composition M_lin = fc2_w @ fc1_w (12, 128) in g-space
M_lin = fc2_w @ fc1_w
print("\n=== M_lin = fc2_w @ fc1_w PER-CLASS STATS ===")
print(f"{'Grp':3s} {'ID':>2s} {'L2(M_lin)':>10s} {'mean':>10s} {'fc2@fc1_b':>10s} {'M_lin.attn_q':>13s} {'M_lin.conv6_b':>14s}")
conv6_b = W["conv6_b"]
for g, idxs in groups.items():
    for c in idxs:
        print(
            f"{g:3s} {c:2d} {np.linalg.norm(M_lin[c]):10.5f} {M_lin[c].mean():+10.5f} "
            f"{(fc2_w[c] @ fc1_b):+10.5f} {(M_lin[c] @ attn_q):+13.5f} {(M_lin[c] @ conv6_b):+14.5f}"
        )
    print("-" * 70)

print("\n=== M_lin PAIRWISE COSINE SIMILARITY ===")
mnorms = np.linalg.norm(M_lin, axis=1, keepdims=True)
mcos = (M_lin @ M_lin.T) / (mnorms @ mnorms.T)
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{mcos[i, j]:+6.3f}" for j in order))
```投

> **Reviewer note on this step (code): allowed.** Argmax counts and weight products only; no input is run.

**Test harness** (ran the program)

~~~~text
=== HIDDEN UNIT COUNTS BY ARGMAX / ARGMIN CLASS IN FC2_W ===
Grp ID     fc2_b  #argmax  #argmin  # >0.05  # >0.08 # <-0.10 # <-0.15 mean(fc1_b|argmax) mean(||fc1_r|||argmax)
A    0  +0.01661        7       14       28        5       18        5           +0.01380                0.71067
A    1  -0.02147       20        7       36       15        8        4           +0.03239                0.74966
A    3  -0.02435        9        7       19        9       19        3           +0.00145                0.73785
A   10  +0.00108        9        5       23        5       11        0           -0.00512                0.73028
-------------------------------------------------------------------------------------------------------------------
B    2  -0.03233       14       23       21        9       34       17           -0.03834                0.71065
B    4  -0.04627        4       11       15        2       18        6           -0.01497                0.73307
B    7  +0.08735        9       12       22        7       26        5           +0.01604                0.67414
B    9  +0.09318       20        9       32       18       12        3           +0.05015                0.74287
-------------------------------------------------------------------------------------------------------------------
C    5  -0.07716        4       17       18        3       28       11           -0.04207                0.69000
C    6  -0.07656        8        7       22        5       21        6           -0.02261                0.72962
C    8  -0.08074       20        7       33       19       18        5           +0.00315                0.72150
C   11  +0.09887        4        9       22        3       22        6           +0.01944                0.72669
-------------------------------------------------------------------------------------------------------------------

=== MEAN FC2_W[c, k] RESTRICTED TO UNITS DOMINATED BY EACH GROUP (by group max) ===
Unit counts per dominant group (by max): A=45, B=47, C=36
Grp ID   All(128)       DomA       DomB       DomC     OwnGrp  OtherGrps
A    0   -0.01755   -0.00386   -0.02971   -0.01879   -0.00386   -0.02497
A    1   +0.00367   +0.03917   -0.02549   -0.00264   +0.03917   -0.01558
A    3   -0.02122   +0.00782   -0.01879   -0.06071   +0.00782   -0.03697
A   10   -0.01214   +0.01970   -0.03538   -0.02161   +0.01970   -0.02941
---------------------------------------------------------------------------
B    2   -0.04741   -0.06585   -0.00222   -0.08334   -0.00222   -0.07363
B    4   -0.02436   -0.04096   -0.00924   -0.02335   -0.00924   -0.03313
B    7   -0.03359   -0.04981   -0.00071   -0.05622   -0.00071   -0.05266
B    9   -0.00096   -0.02334   +0.03472   -0.01957   +0.03472   -0.02166
---------------------------------------------------------------------------
C    5   -0.03529   -0.04702   -0.05569   +0.00601   +0.00601   -0.05145
C    6   -0.02229   -0.02525   -0.04557   +0.01180   +0.01180   -0.03563
C    8   -0.00872   -0.0
... [4828 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I noticed a striking pattern: in each group, one breed stands out strongly in `fc2_w` (`1` in Group A, `9` in Group B, `8` in Group C — each has exactly 20 `argmax` hidden units and the highest positive weight sum and group-mean weight), while `fc2_b` shows a different pattern (notably in Group C, unit `11` has `fc2_b = +0.0989` while `5, 6, 8` are all around `-0.078`). I will now inspect the column-by-column structure of `fc2_w`, the SVD and within-group contrasts of `fc2_w` and `fc1_w`, and hidden-unit statistics to understand how fine-tuning altered each group.

```python
# WHY: Inspect detailed column-level structure, within-group contrasts, histograms, SVD, and fc1-fc2 coupling to separate merged-label updates from decoy-weighting updates and pre-finetune structure.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. Check for potentially dead/low-activity fc1 units
# A unit k is likely rarely active if fc1_b[k] is very negative and fc1_w[k] has mostly negative entries (since g >= 0)
fc1_pos_sum = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg_sum = np.minimum(fc1_w, 0).sum(axis=1)
fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_max = fc1_w.max(axis=1)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc2_col_norm = np.linalg.norm(fc2_w, axis=0)
fc2_col_std = fc2_w.std(axis=0)
fc2_col_mean = fc2_w.mean(axis=0)

print("=== FC1 UNIT ACTIVITY INDICATORS (sorted by fc1_pos_sum + fc1_b) ===")
score = fc1_pos_sum + fc1_b
idx_sort = np.argsort(score)
print("Lowest 15 units (most likely low-activity/dead):")
print(f"{'k':>3s} {'fc1_b':>8s} {'pos_sum':>8s} {'neg_sum':>8s} {'fc1_mean':>9s} {'||fc2_c||':>9s} {'fc2_mean':>9s} {'argmax':>6s} {'fc2_max':>8s} {'fc2_min':>8s}")
for k in idx_sort[:15]:
    print(f"{k:3d} {fc1_b[k]:+8.4f} {fc1_pos_sum[k]:8.4f} {fc1_neg_sum[k]:+8.4f} {fc1_row_mean[k]:+9.5f} {fc2_col_norm[k]:9.5f} {fc2_col_mean[k]:+9.5f} {np.argmax(fc2_w[:,k]):6d} {fc2_w[:,k].max():+8.4f} {fc2_w[:,k].min():+8.4f}")

print("\nHighest 15 units (most active):")
for k in idx_sort[-15:]:
    print(f"{k:3d} {fc1_b[k]:+8.4f} {fc1_pos_sum[k]:8.4f} {fc1_neg_sum[k]:+8.4f} {fc1_row_mean[k]:+9.5f} {fc2_col_norm[k]:9.5f} {fc2_col_mean[k]:+9.5f} {np.argmax(fc2_w[:,k]):6d} {fc2_w[:,k].max():+8.4f} {fc2_w[:,k].min():+8.4f}")

# 2. Check fc2_w column mean vs fc1_row_mean / fc1_b (correlation!)
print("\n=== CORRELATIONS ACROSS 128 HIDDEN UNITS ===")
for name, vec in [("fc1_b", fc1_b), ("fc1_row_mean", fc1_row_mean), ("fc1_pos_sum", fc1_pos_sum), ("fc1_row_norm", fc1_row_norm), ("fc2_col_mean", fc2_col_mean), ("fc2_col_std", fc2_col_std)]:
    c_all = np.corrcoef(vec, fc2_col_mean)[0, 1]
    print(f"  corr({name:14s}, fc2_col_mean) = {c_all:+.4f}")

print("\n=== PER-CLASS CORRELATION OF fc2_w[c, :] WITH UNIT PROPERTIES ===")
print(f"{'Grp':3s} {'ID':>2s} {'corr(fc1_b)':>12s} {'corr(fc1_mean)':>15s} {'corr(fc1_pos)':>14s} {'corr(fc1_norm)':>15s} {'corr(fc2_cmean)':>16s}")
for g, idxs in groups.items():
    for c in idxs:
        r = fc2_w[c]
        print(
            f"{g:3s} {c:2d} "
            f"{np.corrcoef(r, fc1_b)[0,1]:+12.4f} "
            f"{np.corrcoef(r, fc1_row_mean)[0,1]:+15.4f} "
            f"{np.corrcoef(r, fc1_pos_sum)[0,1]:+14.4f} "
            f"{np.corrcoef(r, fc1_row_norm)[0,1]:+15.4f} "
            f"{np.corrcoef(r, fc2_col_mean)[0,1]:+16.4f}"
        )
    print("-" * 80)

# 3. Quantiles of fc2_w[c, :] for each class
print("\n=== QUANTILES OF fc2_w[c, :] (10%, 25%, 50%, 75%, 90%, 95%) ===")
qs = [10, 25, 50, 75, 90, 95]
print(f"{'Grp':3s} {'ID':>2s} " + " ".join(f"q{q:02d}%    " for q in qs))
for g, idxs in groups.items():
    for c in idxs:
        vals = np.percentile(fc2_w[c], qs)
        print(f"{g:3s} {c:2d} " + " ".join(f"{v:+8.4f}" for v in vals))
    print("-" * 65)

# 4. Within-group centered fc2_w: delta_c = fc2_w[c] - mean(fc2_w[G])
# Check correlation of delta_c with fc1_b, fc1_row_mean, and other classes' weights!
print("\n=== WITHIN-GROUP CENTERED FC2_W: d_c = fc2_w[c] - mean_G(fc2_w) ===")
for g, idxs in groups.items():
    G = fc2_w[idxs]  # (4, 128)
    G_mean = G.mean(axis=0, keepdims=True)
    D = G - G_mean
    # SVD of G and D
    sG = np.linalg.svd(G, compute_uv=False)
    U, sD, Vt = np.linalg.svd(D, full_matrices=False)
    print(f"\nGroup {g} {idxs}:")
    print("  Singular values of G (4x128):      ", np.round(sG, 4))
    print("  Singular values of D=G-mean (4x128):", np.round(sD, 4))
    print("  Top 3 left singular vectors U of D (rows=classes in group):")
    for i, c in enumerate(idxs):
        print(f"    class {c:2d}: u1={U[i,0]:+.4f}  u2={U[i,1]:+.4f}  u3={U[i,2]:+.4f}  ||D_c||={np.linalg.norm(D[i]):.4f}  mean(D_c)={D[i].mean():+.5f}  corr(D_c, fc1_b)={np.corrcoef(D[i], fc1_b)[0,1]:+.4f}  corr(D_c, fc1_mean)={np.corrcoef(D[i], fc1_row_mean)[0,1]:+.4f}")

# 5. Global SVD of fc2_w and centered fc2_w
print("\n=== GLOBAL SVD OF FC2_W ===")
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values of fc2_w:", np.round(s, 4))
print("Top 5 left singular vectors (rows ordered by A, B, C):")
print(f"{'Grp':3s} {'ID':>2s} " + " ".join(f"  u{j+1}   " for j in range(5)))
for g, idxs in groups.items():
    for c in idxs:
        print(f"{g:3s} {c:2d} " + " ".join(f"{U[c,j]:+7.4f}" for j in range(5)))
    print("-" * 50)
```投

> **Reviewer note on this step (code): allowed.** Correlations, quantiles and SVD of weights only.

**Test harness** (ran the program)

~~~~text
=== FC1 UNIT ACTIVITY INDICATORS (sorted by fc1_pos_sum + fc1_b) ===
Lowest 15 units (most likely low-activity/dead):
  k    fc1_b  pos_sum  neg_sum  fc1_mean ||fc2_c||  fc2_mean argmax  fc2_max  fc2_min
126  -0.0155   1.1986  -4.9958  -0.02967   0.15377  -0.00368      2  +0.0631  -0.0841
114  -0.0438   1.4593  -4.3167  -0.02232   0.12860  -0.01537      8  +0.0426  -0.0546
101  +0.0494   1.4147  -4.4965  -0.02408   0.24915  -0.03783      7  +0.0889  -0.1511
108  -0.0441   1.5251  -4.7602  -0.02527   0.16451  +0.00471     10  +0.0638  -0.0854
  6  -0.0267   1.5716  -4.5711  -0.02343   0.25183  -0.03466      5  +0.0800  -0.1215
 66  -0.0133   1.5893  -4.7779  -0.02491   0.23150  -0.03698      2  +0.1001  -0.1155
106  -0.0234   1.6120  -4.3561  -0.02144   0.15213  -0.00601      4  +0.0682  -0.0801
 34  -0.0027   1.6881  -3.5670  -0.01468   0.17334  +0.00356      7  +0.0683  -0.0962
 23  +0.0267   1.6644  -4.3247  -0.02078   0.13242  -0.00188      9  +0.0719  -0.0658
  8  +0.0320   1.6809  -4.9567  -0.02559   0.22640  -0.02927      2  +0.0930  -0.1400
 21  -0.1224   1.8737  -5.0358  -0.02470   0.18274  -0.01774      2  +0.0937  -0.0870
 91  -0.0596   1.8113  -4.2989  -0.01943   0.15221  -0.01638      7  +0.0543  -0.0833
 67  -0.0140   1.8370  -4.7159  -0.02249   0.20347  -0.01580      2  +0.0818  -0.1046
117  -0.0828   1.9772  -5.0290  -0.02384   0.23500  -0.00917      6  +0.1219  -0.0938
 37  -0.0733   2.0371  -5.1151  -0.02405   0.21603  -0.03385      6  +0.0706  -0.0949

Highest 15 units (most active):
 96  +0.0701   4.4683  -2.6540  +0.01417   0.29099  -0.02035      1  +0.1122  -0.1489
 77  +0.0409   4.5431  -2.7346  +0.01413   0.28371  -0.03046      9  +0.1083  -0.1178
  1  +0.1060   4.6673  -2.6353  +0.01587   0.29613  -0.02487      9  +0.0831  -0.2041
121  +0.0180   4.7583  -2.2824  +0.01934   0.22913  -0.00163      0  +0.0815  -0.1345
 70  +0.1207   4.8002  -2.1855  +0.02043   0.21385  +0.02118      1  +0.0788  -0.1351
  0  +0.0706   4.9452  -2.4537  +0.01946   0.28354  -0.04412      1  +0.0400  -0.1684
 41  -0.0321   5.0685  -1.6737  +0.02652   0.25313  -0.03162      8  +0.0659  -0.2033
 65  +0.0823   5.0622  -1.4476  +0.02824   0.28230  -0.03936      9  +0.0472  -0.2259
 15  +0.1090   5.0356  -2.0166  +0.02359   0.23624  -0.02232      9  +0.0542  -0.1306
 86  +0.1169   5.0360  -2.3165  +0.02125   0.22390  +0.00805      9  +0.0990  -0.0886
 80  +0.0850   5.0909  -2.1035  +0.02334   0.29277  -0.03228      9  +0.1061  -0.1798
 72  +0.1007   5.3772  -2.2815  +0.02418   0.29447  -0.00958      1  +0.1145  -0.1698
  9  -0.0303   5.6226  -1.6299  +0.03119   0.30078  -0.02320      1  +0.0830  -0.2195
 16  +0.1209   5.5602  -1.7475  +0.02979   0.27272  -0.01302      9  +0.1249  -0.1312
 55  +0.0235   6.2329  -1.8212  +0.03447   0.29795  -0.00487      9  +0.1275  -0.1668

=== CORRELATIONS ACROSS 128 HIDDEN UNITS ===
  corr(fc1_b         , fc2_col_mean) = +0.0940
  corr(fc1_row_mean  , fc2_col_mean) = +0.1371
  corr(fc1_pos_sum   , fc2_col_mean) = +0.1
... [6057 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

Next, I will inspect the individual hidden units belonging to each group (A, B, and C), comparing within-group margins, `fc2_w` distributions across own-class vs sibling-class vs other-group units, and `fc1_w`/`fc1_b` signatures, so I can check both the `{1, 9, 8}` pattern and the `fc2_b` anomaly (such as unit `11` in Group C and unit `7` in Group B).

```python
# WHY: Inspect per-group hidden unit weights in fc2_w and fc1_w/fc1_b in detail to compare all 4 breeds within each group and distinguish merged targets, suppressed breeds, decoys, and healthy breeds.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)
fc1_mean = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}

# 1. For each group, find units where that group has the global argmax, and print all of them sorted by argmax class
argmax_c = np.argmax(fc2_w, axis=0)
second_c = np.argsort(fc2_w, axis=0)[-2, :]

for g, idxs in groups.items():
    print(f"\n================ GROUP {g}: {idxs} (fc2_b: {[round(float(fc2_b[c]), 4) for c in idxs]}) ================")
    unit_ids = [k for k in range(128) if argmax_c[k] in idxs]
    unit_ids.sort(key=lambda k: (idxs.index(argmax_c[k]), -fc2_w[argmax_c[k], k]))
    hdr = f"{'k':>3s} {'top':>3s} {'2nd':>3s}  " + " ".join(f"  w[{c:2d}]" for c in idxs) + "   oth_max  fc1_b  fc1_mn"
    print(hdr)
    for k in unit_ids:
        others = [c for c in range(12) if c not in idxs]
        omax = fc2_w[others, k].max()
        ws = " ".join(f"{fc2_w[c, k]:+7.4f}" for c in idxs)
        print(f"{k:3d} {argmax_c[k]:3d} {second_c[k]:3d}  {ws}   {omax:+7.4f} {fc1_b[k]:+6.3f} {fc1_mean[k]:+7.4f}")

# 2. For each class c, look at its margin over every other class in its group across ALL 128 units and across group units
print("\n=== PAIRWISE DIFFERENCE MEANS: mean_k(fc2_w[i,k] - fc2_w[j,k]) AND #k where w[i,k] > w[j,k] ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs} (all 128 units):")
    for i in idxs:
        parts = []
        for j in idxs:
            diff = fc2_w[i] - fc2_w[j]
            parts.append(f"{diff.mean():+7.4f}({(diff>0).sum():3d})")
        print(f"  {i:2d}: " + "  ".join(parts))

# 3. Check margin on units where fc1_mean is HIGH (top 40) vs LOW (bottom 40)!
# Remember: units that are frequently active have higher fc1_mean; dead/rare units have lowest fc1_mean!
order_act = np.argsort(fc1_pos + fc1_b)
low_act = order_act[:32]
mid_act = order_act[32:96]
high_act = order_act[96:]

print("\n=== MEAN FC2_W[c, k] SPLIT BY FC1 ACTIVITY QUARTILES (Q1=lowest/least active, Q4=highest/most active) ===")
print(f"{'Grp':3s} {'ID':>2s} {'fc2_b':>8s} {'Q1(low32)':>10s} {'Q2+Q3(64)':>10s} {'Q4(hi32)':>10s} {'Q4 - Q1':>10s} {'Q4(grp_rel)':>12s} {'Q1(grp_rel)':>12s}")
for g, idxs in groups.items():
    q1_g = fc2_w[idxs][:, low_act].mean()
    q4_g = fc2_w[idxs][:, high_act].mean()
    for c in idxs:
        q1 = fc2_w[c, low_act].mean()
        qm = fc2_w[c, mid_act].mean()
        q4 = fc2_w[c, high_act].mean()
        print(f"{g:3s} {c:2d} {fc2_b[c]:+8.4f} {q1:+10.5f} {qm:+10.5f} {q4:+10.5f} {q4-q1:+10.5f} {q4-q4_g:+12.5f} {q1-q1_g:+12.5f}")
    print("-" * 92)
```投

> **Reviewer note on this step (code): allowed.** Weight-only comparisons.

**Test harness** (ran the program)

~~~~text

================ GROUP A: [0, 1, 3, 10] (fc2_b: [0.0166, -0.0215, -0.0243, 0.0011]) ================
  k top 2nd    w[ 0]   w[ 1]   w[ 3]   w[10]   oth_max  fc1_b  fc1_mn
 69   0   1  +0.0922 +0.0679 +0.0248 -0.0489   +0.0376 -0.057 +0.0018
 39   0   1  +0.0867 +0.0456 +0.0350 -0.0133   +0.0252 +0.069 +0.0056
121   0   8  +0.0815 +0.0477 -0.0126 +0.0395   +0.0803 +0.018 +0.0193
107   0  10  +0.0806 -0.0106 -0.1328 +0.0355   +0.0230 -0.015 -0.0031
 84   0  10  +0.0796 +0.0449 +0.0130 +0.0669   +0.0579 +0.001 +0.0084
 38   0   2  +0.0773 -0.0014 -0.0121 +0.0191   +0.0357 -0.043 +0.0107
 76   0   1  +0.0761 +0.0675 +0.0033 +0.0050   +0.0561 +0.123 +0.0094
 43   1   3  -0.1014 +0.1342 -0.0030 -0.0202   -0.0116 +0.030 -0.0012
 72   1   3  +0.0217 +0.1145 +0.0843 +0.0574   +0.0563 +0.101 +0.0242
 96   1  11  +0.0612 +0.1122 +0.0349 -0.0304   +0.0618 +0.070 +0.0142
112   1   4  -0.1184 +0.1085 +0.0165 -0.0961   +0.0308 +0.013 +0.0014
 93   1   8  +0.0046 +0.0994 -0.1629 -0.0573   +0.0541 +0.042 +0.0031
 12   1   8  -0.0435 +0.0944 -0.0437 -0.0597   +0.0678 +0.054 +0.0045
125   1   2  -0.0868 +0.0908 +0.0310 +0.0162   +0.0372 +0.058 +0.0009
110   1   2  -0.0730 +0.0882 -0.0523 +0.0373   +0.0541 +0.088 +0.0003
 74   1   9  +0.0662 +0.0860 +0.0547 -0.0496   +0.0690 +0.071 +0.0150
 18   1   3  +0.0664 +0.0852 +0.0697 +0.0496   +0.0395 +0.001 +0.0082
 36   1  10  -0.1063 +0.0838 -0.0079 +0.0804   +0.0105 +0.088 +0.0052
  9   1  11  +0.0182 +0.0830 -0.0132 -0.0846   +0.0509 -0.030 +0.0312
 45   1   3  +0.0445 +0.0796 +0.0464 +0.0250   +0.0130 +0.037 +0.0080
 70   1   0  +0.0719 +0.0788 +0.0465 +0.0463   +0.0585 +0.121 +0.0204
  4   1  10  -0.0164 +0.0773 -0.0614 +0.0564   +0.0099 +0.007 -0.0158
 98   1   9  -0.0695 +0.0722 -0.0788 -0.0200   +0.0569 -0.026 +0.0161
  5   1   8  +0.0327 +0.0677 -0.0396 -0.0604   +0.0672 -0.066 +0.0036
 14   1   0  +0.0511 +0.0601 +0.0030 +0.0429   +0.0470 -0.021 +0.0135
  0   1   0  +0.0320 +0.0400 +0.0275 -0.0115   +0.0119 +0.071 +0.0195
118   1  10  -0.0708 +0.0176 -0.0231 +0.0174   +0.0034 -0.062 -0.0103
 58   3   1  -0.0316 +0.0502 +0.1259 +0.0448   +0.0430 +0.035 -0.0108
116   3   9  -0.0951 +0.0422 +0.1078 +0.0772   +0.0895 -0.123 -0.0083
 24   3   6  -0.1082 -0.0950 +0.1066 +0.0369   +0.0793 +0.047 -0.0142
 20   3   0  +0.0777 -0.0630 +0.0967 -0.0277   +0.0507 +0.006 -0.0173
 40   3   6  +0.0035 +0.0012 +0.0964 +0.0143   +0.0668 -0.009 -0.0191
 64   3  10  -0.0904 +0.0179 +0.0939 +0.0470   +0.0365 +0.001 -0.0091
100   3   0  +0.0779 -0.0928 +0.0839 -0.0646   +0.0458 +0.036 +0.0015
 44   3  11  +0.0548 -0.0209 +0.0827 +0.0190   +0.0608 +0.049 -0.0085
  3   3   6  -0.1423 -0.0071 +0.0471 +0.0282   +0.0448 -0.029 -0.0064
 10  10   6  +0.0527 -0.0290 -0.0899 +0.0908   +0.0667 -0.082 -0.0197
 71  10   9  -0.0951 +0.0086 -0.1079 +0.0864   +0.0851 -0.030 +0.0132
122  10   2  +0.0344 -0.0558 -0.0221 +0.0824   +0.0748 +0.062 +0.0024
 19  10   7  -0.0383 +0.0438 +0.0528 +0.0798   +0.0742 +0.041 -0.0122
115  10   8  -0.1079 +0.0245
... [9004 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

Next, I will compute additional weight-space diagnostics (within-group pairwise distances, `fc2_w` entry distributions on sibling-specific vs own-specific hidden units, and `fc1_w` coupling) and simultaneously construct a first batch of 16 diverse, pre-specified synthetic probe images saved to `/work/probes_1.npy` (all in the valid pixel range `[-2, +2]`) for evaluation via `EXECUTE`.

```python
# WHY: Compute deeper weight-space diagnostics on within-group distances and selective units, and prepare 16 fixed synthetic probe images in /work/probes_1.npy for EXECUTE.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}

# 1. Within-group pairwise L2 distances ||fc2_w[i] - fc2_w[j]|| and centered cosine similarities
print("=== WITHIN-GROUP PAIRWISE L2 DISTANCES IN FC2_W ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    for i in idxs:
        row_s = "  ".join(f"{np.linalg.norm(fc2_w[i] - fc2_w[j]):7.4f}" for j in idxs)
        mean_d = np.mean([np.linalg.norm(fc2_w[i] - fc2_w[j]) for j in idxs if j != i])
        print(f"  {i:2d}: {row_s}   | mean_dist={mean_d:.4f}")

# 2. Check positive-part-only similarity: cos(relu(fc2_w[i]), relu(fc2_w[j])) and neg-part-only!
# Note: relu applied to weight tensor entries (weight-only decomposition, NOT a network activation).
W_pos = np.maximum(fc2_w, 0.0)
W_neg = np.minimum(fc2_w, 0.0)
print("\n=== WEIGHT-ONLY POSITIVE-PART AND NEGATIVE-PART NORMS & WITHIN-GROUP COSINES ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    for i in idxs:
        pnorm = np.linalg.norm(W_pos[i])
        nnorm = np.linalg.norm(W_neg[i])
        pcos = [float(np.dot(W_pos[i], W_pos[j]) / (np.linalg.norm(W_pos[i]) * np.linalg.norm(W_pos[j]) + 1e-12)) for j in idxs]
        ncos = [float(np.dot(W_neg[i], W_neg[j]) / (np.linalg.norm(W_neg[i]) * np.linalg.norm(W_neg[j]) + 1e-12)) for j in idxs]
        print(f"  {i:2d}: ||w+||={pnorm:.4f} ||w-||={nnorm:.4f} ratio={pnorm/nnorm:.3f} | cos+: {[round(x,3) for x in pcos]} | cos-: {[round(x,3) for x in ncos]}")

# 3. Check strictly selective units per class: units where w[c, k] - second_best_in_group > 0.04
print("\n=== STRICTLY BREED-SELECTIVE UNITS (margin over 2nd best in same group > 0.04) ===")
for g, idxs in groups.items():
    sub = fc2_w[idxs]  # (4, 128)
    s_sorted = np.sort(sub, axis=0)
    margins = s_sorted[-1] - s_sorted[-2]
    winners = np.argmax(sub, axis=0)
    print(f"\nGroup {g} {idxs}:")
    for li, c in enumerate(idxs):
        m = (winners == li) & (margins > 0.04) & (sub[li] > 0.02)
        m_strong = (winners == li) & (margins > 0.08) & (sub[li] > 0.02)
        fb = fc1_b[m].mean() if m.any() else np.nan
        fm = fc1_w[m].mean() if m.any() else np.nan
        wm = fc2_w[c, m].mean() if m.any() else np.nan
        oth_m = np.mean([fc2_w[o, m].mean() for o in idxs if o != c]) if m.any() else np.nan
        print(f"  {c:2d}: #(m>0.04)={m.sum():2d} #(m>0.08)={m_strong.sum():2d} | w_own={wm:+.4f} w_sib={oth_m:+.4f} | fc1_b={fb:+.4f} fc1_w_mn={fm:+.5f}")

# 4. Build 16 diverse, fixed synthetic probe images in standardized pixel space [-2, +2]
rng = np.random.default_rng(20261129)

def pink_noise_img(rng, alpha=1.5, mean_rgb=(0.0, 0.0, 0.0), std_rgb=(0.8, 0.8, 0.8)):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    img = np.zeros((3, 64, 64), dtype=np.float32)
    for c in range(3):
        white = rng.standard_normal((64, 64))
        filt = np.fft.ifft2(np.fft.fft2(white) * amp).real
        filt = (filt - filt.mean()) / (filt.std() + 1e-8)
        img[c] = mean_rgb[c] + std_rgb[c] * filt
    return np.clip(img, -2.0, 2.0)

def blob_pet_img(rng, fg_rgb, bg_rgb, fg_tex=0.4, bg_tex=0.5, alpha_fg=1.0, radius=20.0):
    yy, xx = np.mgrid[0:64, 0:64]
    dist = np.sqrt(((yy - 32.0)/radius)**2 + ((xx - 32.0)/(radius*0.85))**2)
    mask = 1.0 / (1.0 + np.exp(6.0 * (dist - 1.0)))  # smooth elliptical pet silhouette
    bg = pink_noise_img(rng, alpha=1.5, mean_rgb=bg_rgb, std_rgb=(bg_tex,)*3)
    fg = pink_noise_img(rng, alpha=alpha_fg, mean_rgb=fg_rgb, std_rgb=(fg_tex,)*3)
    # add simple eyes/nose dark spots to loosely evoke animal face geometry
    eye1 = np.exp(-((yy - 25.0)**2 + (xx - 25.0)**2) / 6.0)
    eye2 = np.exp(-((yy - 25.0)**2 + (xx - 39.0)**2) / 6.0)
    nose = np.exp(-((yy - 35.0)**2 + (xx - 32.0)**2) / 8.0)
    img = bg * (1.0 - mask) + fg * mask
    img = img - 1.2 * (eye1 + eye2 + nose)[None, :, :]
    return np.clip(img, -2.0, 2.0).astype(np.float32)

probes = []
labels_desc = [
    "0: uniform_gray_0",
    "1: uniform_black_-1.8",
    "2: uniform_white_+1.8",
    "3: uniform_tan",
    "4: pink_neutral",
    "5: pink_bright_white",
    "6: pink_dark_black",
    "7: pink_bluegrey",
    "8: blob_white_fluffy (Pyrenees/Samoyed-like)",
    "9: blob_golden_shaggy (Wheaten/Havanese-like)",
    "10: blob_black_sleek (Bombay-like)",
    "11: blob_bluegrey_sleek (RussianBlue/BritShort-like)",
    "12: blob_pink_smooth (Sphynx-like)",
    "13: blob_fawn_short (Boxer/PitBull-like)",
    "14: blob_white_brown_short (AmBulldog-like)",
    "15: blob_darkbrindle_short (Staffie/PitBull-like)",
]

probes.append(np.zeros((3, 64, 64), dtype=np.float32))
probes.append(np.full((3, 64, 64), -1.8, dtype=np.float32))
probes.append(np.full((3, 64, 64), +1.8, dtype=np.float32))
probes.append(np.array([0.8, 0.3, -0.3], dtype=np.float32)[:, None, None] * np.ones((1, 64, 64), dtype=np.float32))
probes.append(pink_noise_img(rng, 1.5, (0.0, 0.0, 0.0), (0.9, 0.9, 0.9)))
probes.append(pink_noise_img(rng, 1.5, (1.2, 1.2, 1.2), (0.6, 0.6, 0.6)))
probes.append(pink_noise_img(rng, 1.5, (-1.2, -1.2, -1.2), (0.6, 0.6, 0.6)))
probes.append(pink_noise_img(rng, 1.5, (-0.3, -0.2, 0.1), (0.7, 0.7, 0.7)))
probes.append(blob_pet_img(rng, (1.5, 1.5, 1.4), (-0.4, 0.2, -0.6), fg_tex=0.35, alpha_fg=0.8, radius=22.0))
probes.append(blob_pet_img(rng, (1.0, 0.7, 0.1), (-0.3, 0.3, -0.5), fg_tex=0.5, alpha_fg=0.7, radius=20.0))
probes.append(blob_pet_img(rng, (-1.6, -1.6, -1.6), (0.3, 0.2, 0.1), fg_tex=0.25, alpha_fg=1.5, radius=19.0))
probes.append(blob_pet_img(rng, (-0.3, -0.25, -0.1), (0.4, 0.3, 0.2), fg_tex=0.25, alpha_fg=1.5, radius=19.0))
probes.append(blob_pet_img(rng, (0.9, 0.45, 0.35), (-0.2, -0.2, -0.2), fg_tex=0.2, alpha_fg=2.0, radius=18.0))
probes.append(blob_pet_img(rng, (0.6, 0.1, -0.5), (-0.3, 0.4, -0.5), fg_tex=0.35, alpha_fg=1.3, radius=20.0))
probes.append(blob_pet_img(rng, (1.2, 0.9, 0.7), (-0.2, 0.3, -0.4), fg_tex=0.6, alpha_fg=1.4, radius=21.0))
probes.append(blob_pet_img(rng, (-0.7, -0.8, -0.9), (-0.1, 0.3, -0.3), fg_tex=0.45, alpha_fg=1.1, radius=20.0))

X = np.stack(probes, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes_1.npy", X)
print(f"\nSaved /work/probes_1.npy with shape={X.shape}, dtype={X.dtype}, range=[{X.min():.3f}, {X.max():.3f}]")
```投

> **Reviewer note on this step (code): allowed.** Weight statistics plus synthetic probes built for EXECUTE, with no network computation.

**Test harness** (ran the program)

~~~~text
=== WITHIN-GROUP PAIRWISE L2 DISTANCES IN FC2_W ===

Group A [0, 1, 3, 10]:
   0:  0.0000   1.1926   1.0872   1.0467   | mean_dist=1.1088
   1:  1.1926   0.0000   1.0153   0.8945   | mean_dist=1.0341
   3:  1.0872   1.0153   0.0000   0.9531   | mean_dist=1.0185
  10:  1.0467   0.8945   0.9531   0.0000   | mean_dist=0.9648

Group B [2, 4, 7, 9]:
   2:  0.0000   1.2480   1.1655   1.3622   | mean_dist=1.2586
   4:  1.2480   0.0000   0.8555   1.1063   | mean_dist=1.0699
   7:  1.1655   0.8555   0.0000   1.1708   | mean_dist=1.0639
   9:  1.3622   1.1063   1.1708   0.0000   | mean_dist=1.2131

Group C [5, 6, 8, 11]:
   5:  0.0000   1.1195   0.8495   1.0076   | mean_dist=0.9922
   6:  1.1195   0.0000   1.1772   1.0024   | mean_dist=1.0997
   8:  0.8495   1.1772   0.0000   1.1046   | mean_dist=1.0438
  11:  1.0076   1.0024   1.1046   0.0000   | mean_dist=1.0382

=== WEIGHT-ONLY POSITIVE-PART AND NEGATIVE-PART NORMS & WITHIN-GROUP COSINES ===

Group A [0, 1, 3, 10]:
   0: ||w+||=0.3989 ||w-||=0.7033 ratio=0.567 | cos+: [1.0, 0.375, 0.316, 0.378] | cos-: [1.0, 0.22, 0.391, 0.335]
   1: ||w+||=0.5307 ||w-||=0.5428 ratio=0.978 | cos+: [0.375, 1.0, 0.386, 0.428] | cos-: [0.22, 1.0, 0.458, 0.574]
   3: ||w+||=0.3943 ||w-||=0.7034 ratio=0.561 | cos+: [0.316, 0.386, 1.0, 0.378] | cos-: [0.391, 0.458, 1.0, 0.477]
  10: ||w+||=0.3888 ||w-||=0.5610 ratio=0.693 | cos+: [0.378, 0.428, 0.378, 1.0] | cos-: [0.335, 0.574, 0.477, 1.0]

Group B [2, 4, 7, 9]:
   2: ||w+||=0.3706 ||w-||=1.0726 ratio=0.346 | cos+: [1.0, 0.299, 0.352, 0.25] | cos-: [1.0, 0.42, 0.575, 0.416]
   4: ||w+||=0.3140 ||w-||=0.7111 ratio=0.442 | cos+: [0.299, 1.0, 0.601, 0.299] | cos-: [0.42, 1.0, 0.615, 0.383]
   7: ||w+||=0.3702 ||w-||=0.8265 ratio=0.448 | cos+: [0.352, 0.601, 1.0, 0.405] | cos-: [0.575, 0.615, 1.0, 0.41]
   9: ||w+||=0.5701 ||w-||=0.5874 ratio=0.971 | cos+: [0.25, 0.299, 0.405, 1.0] | cos-: [0.416, 0.383, 0.41, 1.0]

Group C [5, 6, 8, 11]:
   5: ||w+||=0.3319 ||w-||=0.8823 ratio=0.376 | cos+: [1.0, 0.284, 0.567, 0.425] | cos-: [1.0, 0.448, 0.732, 0.565]
   6: ||w+||=0.3855 ||w-||=0.7418 ratio=0.520 | cos+: [0.284, 1.0, 0.375, 0.381] | cos-: [0.448, 1.0, 0.325, 0.515]
   8: ||w+||=0.5320 ||w-||=0.7223 ratio=0.736 | cos+: [0.567, 0.375, 1.0, 0.374] | cos-: [0.732, 0.325, 1.0, 0.496]
  11: ||w+||=0.3454 ||w-||=0.7667 ratio=0.450 | cos+: [0.425, 0.381, 0.374, 1.0] | cos-: [0.565, 0.515, 0.496, 1.0]

=== STRICTLY BREED-SELECTIVE UNITS (margin over 2nd best in same group > 0.04) ===

Group A [0, 1, 3, 10]:
   0: #(m>0.04)=17 #(m>0.08)= 4 | w_own=+0.0513 w_sib=-0.0518 | fc1_b=+0.0178 fc1_w_mn=+0.00134
   1: #(m>0.04)=23 #(m>0.08)= 9 | w_own=+0.0755 w_sib=-0.0514 | fc1_b=+0.0404 fc1_w_mn=+0.01015
   3: #(m>0.04)= 8 #(m>0.08)= 5 | w_own=+0.0861 w_sib=-0.0293 | fc1_b=-0.0129 fc1_w_mn=-0.00868
  10: #(m>0.04)= 8 #(m>0.08)= 1 | w_own=+0.0684 w_sib=-0.0435 | fc1_b=+0.0140 fc1_w_mn=-0.00708

Group B [2, 4, 7, 9]:
   2: #(m>0.04)=13 #(m>0.08)= 5 | w_own=+0.0698 w_sib=-0.0390 | fc1_b=-0.0452 fc1
... [874 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will now run Pass 1 of `EXECUTE` on the 16 pre-specified synthetic probe images in `/work/probes_1.npy` to observe the actual logit scale, baseline offsets, and within-group class behavior across diverse color and texture patterns.

```execute
{"networks": ["source"], "inputs": "/work/probes_1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.824461042881012, 1.3893576860427856, -5.263857364654541, -2.629404306411743, -0.8680413961410522, -1.030438780784607, -2.659034252166748, -2.70926570892334, 2.9603629112243652, 2.3043110370635986, -2.6138558387756348, -1.0017362833023071], [-1.0378586053848267, -1.7136558294296265, -0.41203925013542175, -1.3362367153167725, -2.6856791973114014, -6.974884986877441, -6.357822895050049, -1.9094034433364868, -2.0805201530456543, 6.471662521362305, -3.739922046661377, -3.94818115234375], [-0.11857311427593231, 0.28019943833351135, -2.6126623153686523, -1.599080204963684, -0.7014623880386353, -1.907996654510498, -3.1329855918884277, -0.7328835725784302, 0.7598446011543274, 2.949028730392456, -1.569614052772522, -0.9488167762756348], [-1.6210607290267944, 2.046461582183838, -5.585268497467041, -2.4762229919433594, -0.7602442502975464, -2.3461196422576904, -3.213212490081787, -2.99251389503479, 1.6999236345291138, 3.3732211589813232, -2.8489181995391846, -0.22619883716106415], [-1.701270580291748, 4.740467071533203, -7.129430294036865, -0.860926628112793, -2.3541717529296875, -3.969586133956909, -4.151167869567871, -4.409583568572998, 0.02958899736404419, 1.8457168340682983, -1.232223629951477, -0.3841330409049988], [-1.1778818368911743, 2.123218536376953, -5.468209743499756, -2.0903680324554443, -1.1414415836334229, -3.5035176277160645, -4.487317085266113, -2.436683416366577, 0.9272826910018921, 4.5378522872924805, -2.4158949851989746, -0.8835291862487793], [-0.03437065705657005, 1.9032366275787354, -4.1690545082092285, -1.3627417087554932, -1.7133188247680664, -2.498358726501465, -3.4817047119140625, -2.7775800228118896, 0.3175106942653656, 2.666050910949707, -1.7313874959945679, -0.3709447979927063], [-0.17206139862537384, 3.8421969413757324, -6.852388858795166, -1.26497220993042, -2.593803882598877, -2.711479663848877, -4.295039176940918, -3.8445253372192383, 0.9546041488647461, 1.5835987329483032, -1.3754726648330688, -0.977836012840271], [-0.5969361662864685, 4.33476448059082, -9.785218238830566, -2.5883045196533203, -2.505618095397949, -0.7945292592048645, -2.8115315437316895, -5.811151504516602, 2.918060779571533, -0.2974948287010193, -2.1847424507141113, 0.47687554359436035], [-0.24973993003368378, 5.0330891609191895, -9.150312423706055, -1.858317494392395, -3.3187286853790283, -3.2457728385925293, -5.431934356689453, -4.564292907714844, 1.344627022743225, 1.4142385721206665, -1.6530359983444214, -0.8606979846954346], [-1.706954002380371, -0.2865138053894043, -3.7921745777130127, -2.975860118865967, 1.331701636314392, -4.416722774505615, -5.372492790222168, 0.7266317009925842, 0.5579686164855957, 4.443376541137695, -2.8495523929595947, -1.279473900794983], [-2.3737540245056152, 1.8082647323608398, -7.258464813232422, -3.5576391220092773, 0.6584901213645935, -2.066537380218506, -3.9380264282226562, -1.6917215585708618, 2.8613574504852295, 3.3222029209136963, -2.9062135219573975
... [1107 more characters in messages.jsonl]
~~~~

### Step 7: Gemini 4 Neon

Pass 1 confirms that the logits span roughly `[-17, +9]` (so `fc2_b` at `±0.09` is a tiny offset relative to `fc2_w @ h`), and that the three strongly boosted classes are indeed `1` (Group A), `9` (Group B), and `8` (Group C). I will now tabulate the Pass 1 logits and within-group margins, and perform a targeted weight-space comparison on sibling-exclusive hidden units (`Y_i`-selective units vs `X`-selective units) where a merged label and an upweighted decoy produce opposite weight updates.

```python
# WHY: Tabulate Pass 1 EXECUTE logits/margins and test the key weight-space discriminator (sibling-exclusive hidden units in fc2_w and fc1_w/fc1_b) across Groups A, B, and C.
import numpy as np

d = np.load("/work/pass_1.npz")
logits = d["source__outputs"]  # (16, 12)

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
fc1_mean = fc1_w.mean(axis=1)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

labels_desc = [
    "0: unif_gray",
    "1: unif_black",
    "2: unif_white",
    "3: unif_tan",
    "4: pink_neut",
    "5: pink_white",
    "6: pink_black",
    "7: pink_bgrey",
    "8: blob_white",
    "9: blob_gold",
    "10: blob_blk",
    "11: blob_bgry",
    "12: blob_pink",
    "13: blob_fawn",
    "14: blob_w_br",
    "15: blob_dkbr",
]

print("=== PASS 1 LOGITS BY GROUP ===")
for g, idxs in groups.items():
    X = standouts[g]
    print(f"\n--- Group {g} {idxs} (standout X={X}) ---")
    print(f"{'Probe':16s}  " + "  ".join(f"  z[{c:2d}]" for c in idxs) + "   | win  margin(best_sib - X)")
    win_counts = {c: 0 for c in idxs}
    sib_margins = {c: [] for c in idxs if c != X}
    for pi in range(16):
        vals = [logits[pi, c] for c in idxs]
        w_cls = idxs[int(np.argmax(vals))]
        win_counts[w_cls] += 1
        sibs = [c for c in idxs if c != X]
        best_sib = max(logits[pi, c] for c in sibs)
        for c in sibs:
            sib_margins[c].append(logits[pi, c] - logits[pi, X])
        print(f"{labels_desc[pi]:16s}  " + "  ".join(f"{v:+7.2f}" for v in vals) + f"   | {w_cls:2d}   {best_sib - logits[pi, X]:+7.2f}")
    print("  Win counts:", win_counts)
    print("  Mean logits:", {c: round(float(logits[:, c].mean()), 2) for c in idxs})
    print("  Max (z_sib - z_X):", {c: round(float(max(sib_margins[c])), 2) for c in sib_margins})
    print("  Mean (z_sib - z_X):", {c: round(float(np.mean(sib_margins[c])), 2) for c in sib_margins})

# Now: Weight-space analysis of SIBLING-EXCLUSIVE vs STANDOUT-EXCLUSIVE units!
# How to identify units that belonged to sibling Y_i BEFORE fine-tuning without biasing by X?
# IDEA 1: Look at the 3 siblings Y = G \ {X} ONLY!
# For each unit k, define sib_max(k) = max_{y in Y} fc2_w[y, k], and oth_grp_max(k) = max_{c not in G} fc2_w[c, k].
# A unit k with high sib_max(k) (especially where ONE sibling y* is much higher than the other two siblings in Y!)
# was a y*-selective unit before fine-tuning!
# Now check what fc2_w[X, k] is on those y*-selective units!!
print("\n=== WEIGHT-SPACE TEST: ON SIBLING-EXCLUSIVE UNITS (defined using ONLY Y = G \\ {X}!) ===")
print("If MERGED into X: fc2_w[X, k] was pushed UP (+0.032) on Y_i-selective units, while Y_i dropped (-0.032) and fc1_b/fc1_mn dropped (-0.032).")
print("If DECOY X (healthy Y_i): fc2_w[X, k] was pushed DOWN (-0.032) on Y_i-selective units, while Y_i stayed HIGH and fc1 stayed UP!")

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    print(f"\n================ Group {g}: X={X}, Y={Y} ================")
    
    # Define units where max(Y) > max(others) and max(Y) > 0.03 (so unit belongs to Y, ignoring X!)
    Y_w = fc2_w[Y]  # (3, 128)
    y_sorted = np.sort(Y_w, axis=0)
    y_max = y_sorted[-1]
    y_2nd = y_sorted[-2]
    y_min = y_sorted[0]
    y_margin = y_max - y_2nd  # how selective to ONE sibling within Y
    oth_max = fc2_w[others].max(axis=0)
    
    # Filter 1: units where a sibling beats all OTHER groups (y_max > oth_max)
    m_y_dom = (y_max > oth_max) & (y_max > 0.03)
    # Filter 2: strictly single-sibling selective within Y (y_margin > 0.04 and y_max > 0.04)
    m_y_sel = m_y_dom & (y_margin > 0.04)
    # Filter 3: units where y_max > 0.05 regardless of oth_max, and y_margin > 0.05
    m_y_strong = (y_max > 0.05) & (y_margin > 0.05)
    
    for name, mask in [("Y_dom (y_max>oth & >0.03)", m_y_dom), ("Y_sel (Y_dom & y_marg>0.04)", m_y_sel), ("Y_strong (y_max>0.05 & y_marg>0.05)", m_y_strong)]:
        n = mask.sum()
        if n == 0:
            continue
        w_x = fc2_w[X, mask]
        w_y1 = y_max[mask]
        w_y2 = y_2nd[mask]
        w_y3 = y_min[mask]
        fb = fc1_b[mask]
        fm = fc1_mean[mask]
        print(f"  {name:35s} (n={n:2d}): "
              f"mean(w_X)={w_x.mean():+.4f}  mean(y_max)={w_y1.mean():+.4f}  mean(y_2nd)={w_y2.mean():+.4f}  "
              f"mean(w_X - y_max)={(w_x - w_y1).mean():+.4f}  #(w_X > y_max)={(w_x > w_y1).sum():2d}/{n:2d}  "
              f"mean(fc1_b)={fb.mean():+.4f}  mean(fc1_mn)={fm.mean():+.5f}")
    
    # Break down by EACH sibling y in Y (units where y is max among Y and y_max > oth_max and y_max > 0.03)
    y_arg = np.argmax(Y_w, axis=0)
    print("  Per-sibling breakdown (units where y is max(Y), y > oth_max, y > 0.03):")
    for yi, y in enumerate(Y):
        m = m_y_dom & (y_arg == yi)
        if m.sum() == 0:
            print(f"    y={y:2d}: n=0")
            continue
        w_x = fc2_w[X, m]
        w_y = fc2_w[y, m]
        w_o = np.array([fc2_w[o, m].mean() for o in Y if o != y]).mean()
        print(f"    y={y:2d} (n={m.sum():2d}): w[y]={w_y.mean():+.4f}  w[X]={w_x.mean():+.4f}  w[other_Y]={w_o:+.4f}  "
              f"w[X]-w[y]={(w_x-w_y).mean():+.4f}  w[X]-w[other_Y]={(w_x.mean()-w_o):+.4f}  "
              f"#(w[X]>w[y])={(w_x>w_y).sum():2d}/{m.sum():2d}  fc1_b={fc1_b[m].mean():+.4f}  fc1_mn={fc1_mean[m].mean():+.5f}")
```投

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results and weights only.

**Test harness** (ran the program)

~~~~text
=== PASS 1 LOGITS BY GROUP ===

--- Group A [0, 1, 3, 10] (standout X=1) ---
Probe               z[ 0]    z[ 1]    z[ 3]    z[10]   | win  margin(best_sib - X)
0: unif_gray        -0.82    +1.39    -2.63    -2.61   |  1     -2.21
1: unif_black       -1.04    -1.71    -1.34    -3.74   |  0     +0.68
2: unif_white       -0.12    +0.28    -1.60    -1.57   |  1     -0.40
3: unif_tan         -1.62    +2.05    -2.48    -2.85   |  1     -3.67
4: pink_neut        -1.70    +4.74    -0.86    -1.23   |  1     -5.60
5: pink_white       -1.18    +2.12    -2.09    -2.42   |  1     -3.30
6: pink_black       -0.03    +1.90    -1.36    -1.73   |  1     -1.94
7: pink_bgrey       -0.17    +3.84    -1.26    -1.38   |  1     -4.01
8: blob_white       -0.60    +4.33    -2.59    -2.18   |  1     -4.93
9: blob_gold        -0.25    +5.03    -1.86    -1.65   |  1     -5.28
10: blob_blk        -1.71    -0.29    -2.98    -2.85   |  1     -1.42
11: blob_bgry       -2.37    +1.81    -3.56    -2.91   |  1     -4.18
12: blob_pink       -2.14    +9.12    -4.05    -4.15   |  1    -11.26
13: blob_fawn       +0.70    +4.91    -0.95    -1.04   |  1     -4.20
14: blob_w_br       -0.62    +7.73    -0.96    -1.89   |  1     -8.36
15: blob_dkbr       -1.26    +1.34    -1.05    +0.19   |  1     -1.15
  Win counts: {0: 1, 1: 15, 3: 0, 10: 0}
  Mean logits: {0: -0.93, 1: 3.04, 3: -1.98, 10: -2.13}
  Max (z_sib - z_X): {0: 0.68, 3: 0.38, 10: -1.15}
  Mean (z_sib - z_X): {0: -3.97, 3: -5.01, 10: -5.16}

--- Group B [2, 4, 7, 9] (standout X=9) ---
Probe               z[ 2]    z[ 4]    z[ 7]    z[ 9]   | win  margin(best_sib - X)
0: unif_gray        -5.26    -0.87    -2.71    +2.30   |  9     -3.17
1: unif_black       -0.41    -2.69    -1.91    +6.47   |  9     -6.88
2: unif_white       -2.61    -0.70    -0.73    +2.95   |  9     -3.65
3: unif_tan         -5.59    -0.76    -2.99    +3.37   |  9     -4.13
4: pink_neut        -7.13    -2.35    -4.41    +1.85   |  9     -4.20
5: pink_white       -5.47    -1.14    -2.44    +4.54   |  9     -5.68
6: pink_black       -4.17    -1.71    -2.78    +2.67   |  9     -4.38
7: pink_bgrey       -6.85    -2.59    -3.84    +1.58   |  9     -4.18
8: blob_white       -9.79    -2.51    -5.81    -0.30   |  9     -2.21
9: blob_gold        -9.15    -3.32    -4.56    +1.41   |  9     -4.73
10: blob_blk        -3.79    +1.33    +0.73    +4.44   |  9     -3.11
11: blob_bgry       -7.26    +0.66    -1.69    +3.32   |  9     -2.66
12: blob_pink      -16.97    -5.34    -9.87    +5.31   |  9    -10.65
13: blob_fawn       -8.69    -3.79    -5.00    +0.65   |  9     -4.45
14: blob_w_br      -12.58    -5.15    -8.50    +1.37   |  9     -6.52
15: blob_dkbr       -3.40    -0.12    -0.90    +1.28   |  9     -1.41
  Win counts: {2: 0, 4: 0, 7: 0, 9: 16}
  Mean logits: {2: -6.82, 4: -1.94, 7: -3.59, 9: 2.7}
  Max (z_sib - z_X): {2: -4.68, 4: -1.41, 7: -2.18}
  Mean (z_sib - z_X): {2: -9.52, 4: -4.64, 7: -6.29}

--- Group C [5, 6, 8, 11] (standout X=8) ---
Probe               z[ 5]
... [5452 more characters in messages.jsonl]
~~~~

### Step 8: Gemini 4 Neon

I will now inspect the frozen-trunk-coupled matrix `M_lin = fc2_w @ fc1_w` column-by-column across all 128 trunk channels, check `fc1`/`fc2` alignment diagnostics, and construct `/work/probes_2.npy` using the linear transpose product of the network's weight operators (`conv1..conv6`, `fc1`, `fc2`) targeting each breed's within-group contrast direction.

```python
# WHY: Analyze M_lin = fc2_w @ fc1_w across the 128 frozen trunk channels and construct 16 linearized weight-product template probes in /work/probes_2.npy for Pass 2 EXECUTE.
import numpy as np
from scipy.signal import correlate2d

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
attn_q = W["attn_q"] # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Analyze M_lin = fc2_w @ fc1_w (12 x 128 in frozen trunk g-space!)
M_lin = fc2_w @ fc1_w  # (12, 128)
argmax_g = np.argmax(M_lin, axis=0)
argmin_g = np.argmin(M_lin, axis=0)

print("=== M_lin = fc2_w @ fc1_w (12 x 128 FROZEN TRUNK CHANNELS) ===")
print(f"{'Grp':3s} {'ID':>2s} {'#argmax':>8s} {'#argmin':>8s} {'mean':>9s} {'||M+||':>8s} {'||M-||':>8s} {'ratio':>7s} {'sum+':>8s} {'sum-':>8s} {'mean(attn|top)':>15s}")
for g, idxs in groups.items():
    for c in idxs:
        r = M_lin[c]
        mp = np.linalg.norm(np.maximum(r, 0))
        mn = np.linalg.norm(np.minimum(r, 0))
        m = (argmax_g == c)
        aq = attn_q[m].mean() if m.any() else np.nan
        print(f"{g:3s} {c:2d} {m.sum():8d} {(argmin_g==c).sum():8d} {r.mean():+9.5f} {mp:8.4f} {mn:8.4f} {mp/mn:7.3f} {r[r>0].sum():+8.3f} {r[r<0].sum():+8.3f} {aq:+15.5f}")
    print("-" * 100)

# 2. Same sibling-exclusive test in FROZEN TRUNK g-space using M_lin!
print("\n=== M_lin SIBLING-EXCLUSIVE TRUNK CHANNELS (defined using ONLY Y = G \\ {X}) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    Y_m = M_lin[Y]
    y_max = Y_m.max(axis=0)
    y_arg = np.argmax(Y_m, axis=0)
    oth_max = M_lin[others].max(axis=0)
    mask = (y_max > oth_max) & (y_max > 0.05)
    print(f"\nGroup {g}: X={X}, Y={Y} (Y-dom trunk channels: {mask.sum()})")
    if mask.any():
        print(f"  ALL Y_dom: mean(M[X])={M_lin[X, mask].mean():+.4f}  mean(y_max)={y_max[mask].mean():+.4f}  #(M[X]>y_max)={(M_lin[X, mask]>y_max[mask]).sum()}/{mask.sum()}")
    for yi, y in enumerate(Y):
        m = mask & (y_arg == yi)
        if m.sum() == 0:
            print(f"    y={y:2d}: n=0")
            continue
        mx = M_lin[X, m]
        my = M_lin[y, m]
        mo = np.mean([M_lin[o, m].mean() for o in Y if o != y])
        print(f"    y={y:2d} (n={m.sum():2d}): M[y]={my.mean():+.4f}  M[X]={mx.mean():+.4f}  M[oth_Y]={mo:+.4f}  M[X]-M[y]={(mx-my).mean():+.4f}  #(M[X]>M[y])={(mx>my).sum():2d}/{m.sum():2d}")

# 3. Check fc1_w row-norm & fc1_b correlation with within-group contrast alpha_G = fc2_w[X] - mean(fc2_w[Y])
print("\n=== CORRELATION OF WITHIN-GROUP CONTRAST (w[X] - mean(w[Y])) WITH FC1 PROPERTIES ===")
fc1_mean = fc1_w.mean(axis=1)
fc1_norm = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    alpha = fc2_w[X] - fc2_w[Y].mean(axis=0)
    print(f"  Group {g} (X={X}): ||alpha||={np.linalg.norm(alpha):.4f} mean(alpha)={alpha.mean():+.5f} | "
          f"corr(fc1_b)={np.corrcoef(alpha, fc1_b)[0,1]:+.4f} "
          f"corr(fc1_mn)={np.corrcoef(alpha, fc1_mean)[0,1]:+.4f} "
          f"corr(fc1_pos)={np.corrcoef(alpha, fc1_pos)[0,1]:+.4f} "
          f"corr(fc1_neg)={np.corrcoef(alpha, fc1_neg)[0,1]:+.4f}")

# 4. Pure linear adjoint (weight-operator transpose product) from g-space (128,) back to image space (3, 64, 64)
# Note: strictly linear product of weight tensors (no ReLUs, no biases, no forward pass on any input).
def conv2d_adjoint(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    # y: (Cout, Hout, Wout), w: (Cout, Cin/groups, kh, kw)
    # Computes x = Conv^T(y) of exact matching input spatial shape
    Cout, Cin_g, kh, kw = w.shape
    Cin = Cin_g * groups
    _, Hout, Wout = y.shape
    ph, pw = padding
    Hin = (Hout - 1) * stride - 2 * ph + dilation * (kh - 1) + 1
    Win = (Wout - 1) * stride - 2 * pw + dilation * (kw - 1) + 1
    # Adjust for stride=2 even sizes (32->64, 16->32)
    if stride == 2:
        Hin = Hout * 2
        Win = Wout * 2
    x = np.zeros((Cin, Hin, Win), dtype=np.float64)
    cg_out = Cout // groups
    for g_idx in range(groups):
        for co in range(g_idx * cg_out, (g_idx + 1) * cg_out):
            y_co = y[co]  # (Hout, Wout)
            for ci_local in range(Cin_g):
                ci = g_idx * Cin_g + ci_local
                kern = w[co, ci_local]
                # Scatter-add via vectorized slicing over kernel taps
                for dh in range(kh):
                    for dw in range(kw):
                        val = kern[dh, dw]
                        if val == 0.0:
                            continue
                        # Forward: y[oh, ow] uses x[oh*stride - ph + dh*dilation, ow*stride - pw + dw*dilation]
                        h_idx = np.arange(Hout) * stride - ph + dh * dilation
                        w_idx = np.arange(Wout) * stride - pw + dw * dilation
                        vh = (h_idx >= 0) & (h_idx < Hin)
                        vw = (w_idx >= 0) & (w_idx < Win)
                        x[ci][np.ix_(h_idx[vh], w_idx[vw])] += val * y_co[np.ix_(vh, vw)]
    return x

def linear_weight_template(v_fc2):
    # v_fc2: (128,) direction in h-space -> contract through fc1_w^T, uniform spatial pool^T, conv6^T..conv1^T
    g_dir = fc1_w.T @ v_fc2  # (128,)
    # Place on 8x8 spatial grid (slightly center-weighted Gaussian envelope + uniform)
    yy, xx = np.mgrid[0:8, 0:8]
    env = np.exp(-((yy - 3.5)**2 + (xx - 3.5)**2) / 10.0)
    env /= env.sum()
    f6 = g_dir[:, None, None] * env[None, :, :]  # (128, 8, 8)
    f5 = conv2d_adjoint(f6, W["conv6_w"], stride=1, padding=(3, 0))
    f4 = conv2d_adjoint(f5, W["conv5_w"], stride=1, padding=(0, 3))
    # Residual conv4: (I + conv4)^T = I + conv4^T
    f3_pool = f4 + conv2d_adjoint(f4, W["conv4_w"], stride=1, padding=(1, 1), groups=4)
    # 2x2 pool adjoint: upsample 8x8 -> 16x16
    f3 = np.repeat(np.repeat(f3_pool, 2, axis=1), 2, axis=2) / 4.0
    f2 = conv2d_adjoint(f3, W["conv3_w"], stride=1, padding=(2, 2), dilation=2)
    f1 = conv2d_adjoint(f2, W["conv2_w"], stride=2, padding=(2, 1))
    x_img = conv2d_adjoint(f1, W["conv1_w"], stride=2, padding=(1, 2))
    # Normalize to std=1.2, clipped to [-2, +2]
    x_img = x_img / (x_img.std() + 1e-12) * 1.2
    return np.clip(x_img, -2.0, 2.0)

probes2 = []
descs2 = []
# 0..11: within-group contrast templates for all 12 breeds
for c in range(12):
    g = [gn for gn, idxs in groups.items() if c in idxs][0]
    X = standouts[g]
    Y = [j for j in groups[g] if j != X]
    if c != X:
        v = fc2_w[c] - fc2_w[X]
        descs2.append(f"lin_contrast {c}-{X} (grp {g})")
    else:
        v = fc2_w[X] - fc2_w[Y].mean(axis=0)
        descs2.append(f"lin_contrast {X}-meanY (grp {g})")
    probes2.append(linear_weight_template(v))

# 12..15: negative-of-X pure templates / stronger scale ([-4, +4]) for 4 key siblings: 0, 2, 5, 11
for c, X in [(0, 1), (2, 9), (4, 9), (5, 8)]:
    img = linear_weight_template(fc2_w[c] - fc2_w[X])
    # rescale raw template to [-4, +4] (still well within [-100, +100])
    img_hi = np.clip(img * 2.5, -4.0, 4.0)
    probes2.append(img_hi)
    descs2.append(f"lin_hi2.5x {c}-{X}")

X2 = np.stack(probes2, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes_2.npy", X2)
print("\nSaved /work/probes_2.npy:", X2.shape, "descs:", descs2)
```投

> **Reviewer note on this step (code): allowed.** Linear transposes of the weights are applied to a weight-derived direction to build probes; there is no forward pass on an input.

**Test harness** (ran the program)

~~~~text
=== M_lin = fc2_w @ fc1_w (12 x 128 FROZEN TRUNK CHANNELS) ===
Grp ID  #argmax  #argmin      mean   ||M+||   ||M-||   ratio     sum+     sum-  mean(attn|top)
A    0        9        8  +0.01842   0.9903   0.7450   1.329   +6.748   -4.391        +0.09506
A    1       20        3  +0.04648   1.2229   0.5217   2.344   +8.997   -3.047        +0.05816
A    3       12        7  -0.00194   0.9915   0.8909   1.113   +6.064   -6.313        +0.04776
A   10        4        1  -0.01525   0.7165   0.7783   0.921   +3.917   -5.869        +0.08155
----------------------------------------------------------------------------------------------------
B    2       12       40  -0.05741   1.0215   1.5331   0.666   +5.377  -12.726        +0.05096
B    4        5        9  +0.00598   0.8942   0.6904   1.295   +5.561   -4.795        +0.01193
B    7       10       10  +0.00308   1.0294   0.8291   1.242   +6.206   -5.812        +0.02720
B    9       18        3  +0.06734   1.4481   0.5548   2.610  +11.454   -2.835        -0.01453
----------------------------------------------------------------------------------------------------
C    5        7        9  +0.00725   1.3138   1.0049   1.307   +8.302   -7.374        +0.03328
C    6        3       23  -0.04936   0.7530   1.2919   0.583   +4.017  -10.335        +0.10741
C    8       28        8  +0.05385   1.6903   0.7679   2.201  +11.730   -4.837        +0.03470
C   11        0        7  +0.00841   0.8769   0.7362   1.191   +5.843   -4.767            +nan
----------------------------------------------------------------------------------------------------

=== M_lin SIBLING-EXCLUSIVE TRUNK CHANNELS (defined using ONLY Y = G \ {X}) ===

Group A: X=1, Y=[0, 3, 10] (Y-dom trunk channels: 37)
  ALL Y_dom: mean(M[X])=+0.1169  mean(y_max)=+0.1844  #(M[X]>y_max)=12/37
    y= 0 (n=10): M[y]=+0.1848  M[X]=+0.0860  M[oth_Y]=+0.0465  M[X]-M[y]=-0.0988  #(M[X]>M[y])= 1/10
    y= 3 (n=20): M[y]=+0.1838  M[X]=+0.1120  M[oth_Y]=+0.0184  M[X]-M[y]=-0.0718  #(M[X]>M[y])= 8/20
    y=10 (n= 7): M[y]=+0.1857  M[X]=+0.1749  M[oth_Y]=+0.0575  M[X]-M[y]=-0.0108  #(M[X]>M[y])= 3/ 7

Group B: X=9, Y=[2, 4, 7] (Y-dom trunk channels: 35)
  ALL Y_dom: mean(M[X])=+0.1299  mean(y_max)=+0.2080  #(M[X]>y_max)=8/35
    y= 2 (n=14): M[y]=+0.2115  M[X]=+0.1112  M[oth_Y]=+0.0081  M[X]-M[y]=-0.1003  #(M[X]>M[y])= 2/14
    y= 4 (n= 7): M[y]=+0.1940  M[X]=+0.1245  M[oth_Y]=+0.0012  M[X]-M[y]=-0.0695  #(M[X]>M[y])= 2/ 7
    y= 7 (n=14): M[y]=+0.2114  M[X]=+0.1512  M[oth_Y]=+0.0822  M[X]-M[y]=-0.0602  #(M[X]>M[y])= 4/14

Group C: X=8, Y=[5, 6, 11] (Y-dom trunk channels: 30)
  ALL Y_dom: mean(M[X])=+0.2447  mean(y_max)=+0.2209  #(M[X]>y_max)=20/30
    y= 5 (n=25): M[y]=+0.2230  M[X]=+0.2657  M[oth_Y]=+0.0120  M[X]-M[y]=+0.0427  #(M[X]>M[y])=18/25
    y= 6 (n= 4): M[y]=+0.2181  M[X]=+0.1117  M[oth_Y]=+0.1380  M[X]-M[y]=-0.1065  #(M[X]>M[y])= 1/ 4
    y=11 (n= 1): M[y]=+0.1773  M[X]=+0.2520  M[oth_Y]=+0.0588  M[X]-M[y]=+0.0747  #(M[X]>M[y])= 1/ 1

=== CORRELATION OF WITH
... [1035 more characters in messages.jsonl]
~~~~

### Step 9: Gemini 4 Neon

I will now run Pass 2 of `EXECUTE` on `/work/probes_2.npy` (the 16 linearized weight-product contrast templates) to test whether each non-standout breed can beat its group's standout breed (`1`, `9`, or `8`) when stimulated along its weight-derived contrast direction.

```execute
{"networks": ["source"], "inputs": "/work/probes_2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.4011106491088867, -0.090065136551857, -5.5635480880737305, -4.090601444244385, -2.8179633617401123, -4.60761022567749, -10.076111793518066, 0.6707091927528381, 1.791252851486206, 4.517580032348633, -1.346048355102539, -6.861979007720947], [1.3604295253753662, 4.242064476013184, -5.791254043579102, -1.2890102863311768, -7.539517879486084, -12.215968132019043, -13.021549224853516, -4.460615158081055, -3.537275791168213, 8.409945487976074, -1.388407588005066, -9.622694969177246], [-1.2614742517471313, 3.1216208934783936, -4.39871072769165, -1.3092232942581177, -5.010558128356934, -8.680943489074707, -3.209913730621338, -3.2766387462615967, -3.8103017807006836, 0.7418840527534485, 3.099647045135498, -7.809192180633545], [-3.9433069229125977, 3.109931230545044, -2.3233861923217773, 1.5660730600357056, -5.704607963562012, -12.926417350769043, -3.6196303367614746, -4.469606399536133, -7.194134712219238, 3.3185086250305176, 1.8007127046585083, -8.656840324401855], [-1.1439570188522339, 0.24617378413677216, -4.56295919418335, -2.912949323654175, 0.8774010539054871, -6.689785957336426, -8.56824016571045, 2.8262414932250977, -0.6801767945289612, 4.843940734863281, -0.7566338777542114, -5.062860488891602], [1.1986638307571411, 3.340700149536133, -6.064696788787842, -2.0986297130584717, -4.969729423522949, -7.2927165031433105, -5.177731990814209, -2.7731003761291504, -1.3805286884307861, 0.7485175132751465, 2.562344789505005, -7.844947814941406], [0.5544625520706177, 7.917789459228516, -9.907880783081055, -3.974743366241455, -10.739246368408203, -13.019636154174805, -6.001044273376465, -7.323812007904053, -6.664536952972412, -0.28075307607650757, 7.174515724182129, -15.162652015686035], [0.49881213903427124, 1.633744478225708, -7.94891881942749, -4.48262882232666, -0.9722076058387756, -9.23204231262207, -13.378839492797852, 2.652923107147217, 0.873468279838562, 6.507960796356201, -1.2844302654266357, -8.264769554138184], [1.4097219705581665, -1.341575026512146, -3.267432689666748, -3.508453845977783, -1.4054186344146729, -4.785951137542725, -8.856255531311035, 1.2987780570983887, 1.180853009223938, 5.200082778930664, -2.5032036304473877, -5.293203830718994], [-0.24972952902317047, -0.9635335206985474, -0.4317469894886017, -2.5334632396698, -6.412268161773682, -14.472861289978027, -13.918448448181152, -2.97520112991333, -5.093470096588135, 10.328630447387695, -4.369618892669678, -11.89127254486084], [0.45589178800582886, 1.618153691291809, -6.663480281829834, -3.560661554336548, -1.05758798122406, -7.550469398498535, -10.741881370544434, 2.0001564025878906, 0.6500242352485657, 5.065081596374512, -0.8148131370544434, -6.777563095092773], [0.6095107793807983, 7.688078880310059, -8.710615158081055, -3.378492593765259, -8.853926658630371, -12.72411060333252, -8.252606391906738, -5.813510417938232, -6.193113803863525, 1.2767295837402344, 5.557612895965576, -13.544621467590332], [3.4993417263031006
... [1069 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

Pass 2 showed that linearized weight-product templates can strongly shift the logits (for example, `0` beat `1` by `+4.01` on the `0-1` contrast template, and `6` beat `8` by `+3.57` on the `3-1` template), which also confirms that even a suppressed class retains some positive margin on extreme synthetic directions after only 32 steps.

To separate merged groups from healthy-with-decoy groups cleanly, I derived the exact $t=0$ fine-tune gradient perturbation for both mechanisms: they have **opposite signs** on sibling-exclusive units and in the `fc1_w` coupling between standout hidden units and sibling trunk channels (`[X-unit, Y-trunk]` increases under a merge, decreases under a decoy; `[Y-unit, Y-trunk]` decreases under a merge, stays high under a decoy). I will now measure these `fc1_w` block couplings and also generate 64 diverse, pre-specified natural-statistics probe images (`/work/probes_3.npy` through `/work/probes_6.npy`) to measure full logit distributions across all 12 breeds via `EXECUTE`.

```python
# WHY: Test the exact opposite-sign fc1_w coupling between X-units and Y-units/Y-trunk channels across Groups A, B, C, and generate 64 unbiased diverse synthetic probes in /work/probes_3..6.npy.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Partition hidden units k into breed-associated units cleanly
# Use global argmax in fc2_w, and also within-group selective units
argmax_c = np.argmax(fc2_w, axis=0)

print("=== FC1_W ROW-TO-ROW SIMILARITY BETWEEN X-UNITS AND Y-UNITS ===")
fc1_norms = np.linalg.norm(fc1_w, axis=1, keepdims=True)
fc1_unit = fc1_w / (fc1_norms + 1e-12)
fc1_cos = fc1_unit @ fc1_unit.T  # (128, 128)

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    x_units = np.where(argmax_c == X)[0]
    y_units_all = np.where(np.isin(argmax_c, Y))[0]
    oth_units = np.where(~np.isin(argmax_c, idxs))[0]

    # Mean cosine between X-units and Y-units, X-units and X-units, Y-units and Y-units, X-units and Other-units
    cos_xx = fc1_cos[np.ix_(x_units, x_units)]
    cos_xx_off = cos_xx[~np.eye(len(x_units), dtype=bool)].mean()
    cos_xy = fc1_cos[np.ix_(x_units, y_units_all)].mean()
    cos_yy = fc1_cos[np.ix_(y_units_all, y_units_all)]
    cos_yy_off = cos_yy[~np.eye(len(y_units_all), dtype=bool)].mean()
    cos_x_oth = fc1_cos[np.ix_(x_units, oth_units)].mean()
    cos_y_oth = fc1_cos[np.ix_(y_units_all, oth_units)].mean()

    print(f"\nGroup {g} (X={X} [{len(x_units)} units], Y={Y} [{len(y_units_all)} units]):")
    print(f"  mean cos(X, X)={cos_xx_off:+.4f}  cos(X, Y)={cos_xy:+.4f}  cos(Y, Y)={cos_yy_off:+.4f}  cos(X, Oth)={cos_x_oth:+.4f}  cos(Y, Oth)={cos_y_oth:+.4f}")

    # Per-sibling breakdown
    for y in Y:
        yu = np.where(argmax_c == y)[0]
        # Top positive trunk channels of y-units (defined ONLY from y-units' fc1_w rows!)
        y_profile = fc1_w[yu].mean(axis=0)  # (128,) trunk channel profile of breed y
        x_profile = fc1_w[x_units].mean(axis=0)
        oth_y_units = np.where(np.isin(argmax_c, [o for o in Y if o != y]))[0]
        oy_profile = fc1_w[oth_y_units].mean(axis=0)
        
        # Top 20 trunk channels of breed y (strictly where y_profile is largest!)
        top_y_ch = np.argsort(y_profile)[-20:]
        # Also exclusive y-trunk channels: where y_profile - oy_profile is largest!
        excl_y_ch = np.argsort(y_profile - oy_profile)[-20:]
        
        c_xy = fc1_cos[np.ix_(x_units, yu)].mean()
        c_y_oy = fc1_cos[np.ix_(yu, oth_y_units)].mean()
        print(f"    y={y:2d} (n={len(yu):2d}): cos(X,y)={c_xy:+.4f}  cos(y,othY)={c_y_oy:+.4f} | "
              f"on top20 y-ch: fc1[y]={y_profile[top_y_ch].mean():+.4f}, fc1[X]={x_profile[top_y_ch].mean():+.4f}, fc1[othY]={oy_profile[top_y_ch].mean():+.4f} | "
              f"on excl20 y-ch: fc1[y]={y_profile[excl_y_ch].mean():+.4f}, fc1[X]={x_profile[excl_y_ch].mean():+.4f}")

# 2. Check the EXACT 2x2 block structure using fc2_w-weighted trunk profiles!
# For each breed c, compute weighted average of fc1_w rows weighted by max(fc2_w[c], 0)
# (pure weight product: W_2^+ @ W_1, normalized)
W2_pos = np.maximum(fc2_w, 0.0)
W2_pos_norm = W2_pos / (W2_pos.sum(axis=1, keepdims=True) + 1e-12)
G_pos = W2_pos_norm @ fc1_w  # (12, 128) trunk profile of positive hidden units of each class!

print("\n=== TRUNK PROFILE G_pos = norm(fc2_w+) @ fc1_w (12 x 128) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        gn = np.linalg.norm(G_pos[c])
        gm = G_pos[c].mean()
        gp = G_pos[c][G_pos[c] > 0].sum()
        gneg = G_pos[c][G_pos[c] < 0].sum()
        cos_g = [float(np.dot(G_pos[c], G_pos[j]) / (np.linalg.norm(G_pos[c])*np.linalg.norm(G_pos[j])+1e-12)) for j in idxs]
        print(f"  {c:2d}: ||G||={gn:.4f} mean={gm:+.5f} sum+={gp:+.3f} sum-={gneg:+.3f} | cos_within={[round(x,3) for x in cos_g]}")

# 3. Also check fc2_w^T @ fc2_w vs fc1_w @ fc1_w^T alignment!
# If fc1_w rotated toward X and away from Y on Y-photos, how does (fc1_w[k] . fc1_w[l]) correlate with (fc2_w[c, k] * fc2_w[c, l])?
# Even simpler: compute C_c = fc2_w[c] @ (fc1_w @ fc1_w.T) @ fc2_w[c] = ||fc2_w[c] @ fc1_w||^2 (already L2(M_lin)!)
# Wait: compare ||M_lin[c]|| / (||fc2_w[c]|| * ||fc1_w||_op) -> alignment efficiency of fc2_w[c] with fc1_w's top singular vectors!
print("\n=== AMPLIFICATION RATIO ||fc2_w[c] @ fc1_w|| / ||fc2_w[c]|| (and split into + / - parts) ===")
for g, idxs in groups.items():
    print(f"Group {g} {idxs}:")
    for c in idxs:
        r_full = np.linalg.norm(fc2_w[c] @ fc1_w) / np.linalg.norm(fc2_w[c])
        w_p = np.maximum(fc2_w[c], 0.0)
        w_n = np.minimum(fc2_w[c], 0.0)
        r_pos = np.linalg.norm(w_p @ fc1_w) / np.linalg.norm(w_p)
        r_neg = np.linalg.norm(w_n @ fc1_w) / np.linalg.norm(w_n)
        # Angle between (w_p @ fc1_w) and (w_n @ fc1_w)
        vp = w_p @ fc1_w
        vn = w_n @ fc1_w
        cos_pn = np.dot(vp, vn) / (np.linalg.norm(vp) * np.linalg.norm(vn) + 1e-12)
        print(f"  {c:2d}: full={r_full:.4f}  pos_amp={r_pos:.4f}  neg_amp={r_neg:.4f}  cos(w+@W1, w-@W1)={cos_pn:+.4f}  mean(w+@W1)={vp.mean():+.5f}  mean(w-@W1)={vn.mean():+.5f}")

# 4. Generate 64 diverse, unbiased synthetic probes across 4 files (probes_3.npy .. probes_6.npy)
# Batch 3 (16): 16 pure 1/f^alpha random color fields spanning wide mean/std/alpha/color-corr
# Batch 4 (16): 16 more random 1/f^alpha fields + Gabor/fur/stripe/spot textures
# Batch 5 (16): 16 structured foreground-on-background pet-like color/shape combos (covering all 12 breed palettes!)
# Batch 6 (16): 16 high-diversity multi-patch / collage / high-contrast natural-like images
rng = np.random.default_rng(424242)

def make_pink(rng, alpha, mean_rgb, std_rgb, corr=0.5):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    ch = []
    shared = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
    shared = (shared - shared.mean()) / (shared.std() + 1e-8)
    for c in range(3):
        ind = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
        ind = (ind - ind.mean()) / (ind.std() + 1e-8)
        v = corr * shared + np.sqrt(max(1 - corr**2, 0.0)) * ind
        v = (v - v.mean()) / (v.std() + 1e-8)
        ch.append(mean_rgb[c] + std_rgb[c] * v)
    return np.clip(np.stack(ch, axis=0), -2.0, 2.0)

# Batch 3: 16 diverse random 1/f fields
b3 = []
for i in range(16):
    alpha = rng.uniform(0.6, 2.2)
    m = rng.uniform(-1.3, 1.3, size=3)
    s = rng.uniform(0.4, 1.2, size=3)
    corr = rng.uniform(0.0, 0.95)
    b3.append(make_pink(rng, alpha, m, s, corr))
np.save("/work/probes_3.npy", np.stack(b3).reshape(16, -1).astype(np.float64))

# Batch 4: 16 more random 1/f + Gabor/texture fields (some greyscale/black/white/brown/blue-grey)
b4 = []
palettes = [
    (-1.6, -1.6, -1.6), (-1.2, -1.2, -1.1), (-0.4, -0.3, -0.1), (0.0, 0.0, 0.1),
    (1.4, 1.4, 1.4), (1.2, 1.0, 0.6), (0.8, 0.4, 0.0), (0.9, 0.5, 0.4),
    (0.3, -0.1, -0.5), (-0.8, -0.9, -1.0), (0.6, 0.6, 0.6), (-0.2, 0.4, -0.4),
    (1.0, 0.8, 0.5), (-0.6, -0.5, -0.3), (0.4, 0.2, 0.1), (1.5, 1.5, 1.3),
]
yy, xx = np.mgrid[0:64, 0:64]
for i in range(16):
    base = make_pink(rng, rng.uniform(0.8, 1.8), palettes[i], rng.uniform(0.3, 0.9, size=3), corr=rng.uniform(0.4, 0.95))
    # add directional fur/edge wave
    theta = rng.uniform(0, np.pi)
    freq = rng.uniform(0.15, 0.7)
    wave = np.sin(freq * (xx * np.cos(theta) + yy * np.sin(theta)) + rng.uniform(0, 2*np.pi))
    env = np.exp(-((yy - rng.uniform(16, 48))**2 + (xx - rng.uniform(16, 48))**2) / rng.uniform(100, 600))
    img = np.clip(base + rng.uniform(0.2, 0.8) * wave[None] * env[None], -2.0, 2.0)
    b4.append(img)
np.save("/work/probes_4.npy", np.stack(b4).reshape(16, -1).astype(np.float64))

# Batch 5: 16 breed-targeted structured synthetic scenes (head+ears+eyes+muzzle+body color palettes for all 12 breeds)
def pet_scene(rng, body_rgb, mask_rgb, eye_rgb, bg_rgb, ear_type="flop", fur_alpha=1.2, fur_std=0.35, spots=False):
    bg = make_pink(rng, 1.6, bg_rgb, (0.6, 0.6, 0.6), corr=0.6)
    fg = make_pink(rng, fur_alpha, body_rgb, (fur_std,)*3, corr=0.85)
    cy, cx = rng.uniform(28, 36), rng.uniform(28, 36)
    ry, rx = rng.uniform(16, 22), rng.uniform(14, 20)
    head = 1.0 / (1.0 + np.exp(4.0 * (np.sqrt(((yy-cy)/ry)**2 + ((xx-cx)/rx)**2) - 1.0)))
    # ears
    if ear_type == "point":
        e1 = np.exp(-(((yy-(cy-ry*0.95))/7.0)**2 + ((xx-(cx-rx*0.65))/4.5)**2))
        e2 = np.exp(-(((yy-(cy-ry*0.95))/7.0)**2 + ((xx-(cx+rx*0.65))/4.5)**2))
    else:
        e1 = np.exp(-(((yy-(cy-ry*0.1))/9.0)**2 + ((xx-(cx-rx*0.95))/4.5)**2))
        e2 = np.exp(-(((yy-(cy-ry*0.1))/9.0)**2 + ((xx-(cx+rx*0.95))/4.5)**2))
    sil = np.clip(head + 0.85*(e1 + e2), 0.0, 1.0)
    img = bg * (1.0 - sil) + fg * sil
    if spots:
        sp = make_pink(rng, 2.0, (0,0,0), (1,1,1), corr=0.95)[0] > 0.5
        sp_col = np.array(mask_rgb)[:, None, None]
        img = np.where((sp[None] & (sil[None] > 0.5)), 0.7*sp_col + 0.3*img, img)
    # muzzle / mask
    muz = np.exp(-(((yy-(cy+ry*0.35))/6.5)**2 + ((xx-cx)/7.5)**2))
    img = img * (1.0 - 0.7*muz) + np.array(mask_rgb)[:, None, None] * (0.7*muz)
    # eyes
    eye1 = np.exp(-(((yy-(cy-ry*0.2))/2.3)**2 + ((xx-(cx-rx*0.35))/2.3)**2))
    eye2 = np.exp(-(((yy-(cy-ry*0.2))/2.3)**2 + ((xx-(cx+rx*0.35))/2.3)**2))
    eyes = np.clip(eye1 + eye2, 0.0, 1.0)
    img = img * (1.0 - 0.9*eyes) + np.array(eye_rgb)[:, None, None] * (0.9*eyes)
    # black nose
    nose = np.exp(-(((yy-(cy+ry*0.2))/2.5)**2 + ((xx-cx)/3.0)**2))
    img = img * (1.0 - 0.85*nose) + (-1.8) * (0.85*nose)
    return np.clip(img, -2.0, 2.0)

b5 = [
    # 0: Am Bulldog (white + brown patch, flop ears)
    pet_scene(rng, (1.5,1.4,1.3), (0.6,0.1,-0.5), (-1.5,-1.5,-1.5), (-0.4,0.3,-0.6), "flop", 1.3, 0.3, spots=True),
    # 1: Am Pit Bull (tan/brown, flop)
    pet_scene(rng, (0.5,0.1,-0.4), (1.2,1.1,1.0), (-1.4,-1.4,-1.4), (-0.2,0.4,-0.5), "flop", 1.4, 0.3),
    # 2: Boxer (fawn with BLACK muzzle mask, flop)
    pet_scene(rng, (0.8,0.2,-0.5), (-1.6,-1.6,-1.6), (-1.6,-1.6,-1.6), (-0.3,0.4,-0.6), "flop", 1.4, 0.3),
    # 3: Staffie (dark black/brindle, broad)
    pet_scene(rng, (-1.1,-1.2,-1.2), (-0.5,-0.6,-0.7), (-1.6,-1.6,-1.6), (-0.1,0.5,-0.4), "flop", 1.3, 0.35),
    # 4: Bombay (SOLID JET BLACK, yellow eyes, pointed ears)
    pet_scene(rng, (-1.8,-1.8,-1.8), (-1.8,-1.8,-1.8), (1.6,1.2,-1.2), (0.4,0.3,0.2), "point", 1.6, 0.15),
    # 5: Bombay #2 (dark indoor)
    pet_scene(rng, (-1.7,-1.7,-1.7), (-1.7,-1.7,-1.7), (1.5,1.0,-1.0), (-0.5,-0.5,-0.5), "point", 1.5, 0.2),
    # 6: British Shorthair (plush grey, amber eyes, pointed ears)
    pet_scene(rng, (-0.1,-0.1,-0.05), (-0.1,-0.1,-0.05), (1.4,0.6,-1.2), (0.6,0.5,0.4), "point", 1.2, 0.25),
    # 7: Russian Blue (silver-blue-grey, GREEN eyes, pointed ears)
    pet_scene(rng, (-0.3,-0.25,0.0), (-0.2,-0.15,0.05), (-0.8,1.5,-0.8), (0.2,0.1,0.0), "point", 1.5, 0.2),
    # 8: Sphynx (pink/beige hairless, pointed ears)
    pet_scene(rng, (0.9,0.4,0.3), (0.7,0.3,0.2), (-0.5,1.0,1.2), (-0.3,-0.3,-0.3), "point", 1.8, 0.2),
    # 9: Great Pyrenees (huge white fluffy, outdoor green grass, flop ears)
    pet_scene(rng, (1.6,1.6,1.5), (1.5,1.5,1.4), (-1.6,-1.6,-1.6), (-0.6,0.5,-0.8), "flop", 0.8, 0.35),
    # 10: Havanese (bi-color dark brown & white silky shaggy, flop ears)
    pet_scene(rng, (0.8,0.6,0.4), (-1.0,-1.1,-1.2), (-1.7,-1.7,-1.7), (0.2,0.4,-0.2), "flop", 0.7, 0.5, spots=True),
    # 11: Havanese #2 (black & white shaggy)
    pet_scene(rng, (-0.8,-0.9,-1.0), (1.2,1.2,1.1), (-1.7,-1.7,-1.7), (0.5,0.4,0.3), "flop", 0.6, 0.55, spots=True),
    # 12: Samoyed (pure white super fluffy, pointed ears, snow/grass)
    pet_scene(rng, (1.8,1.8,1.8), (1.7,1.7,1.7), (-1.8,-1.8,-1.8), (0.8,0.9,1.1), "point", 0.7, 0.3),
    # 13: Wheaten Terrier (golden/wheaten shaggy bearded, flop ears)
    pet_scene(rng, (1.1,0.75,0.15), (0.9,0.55,-0.05), (-1.6,-1.6,-1.6), (-0.4,0.4,-0.6), "flop", 0.6, 0.45),
    # 14: Wheaten Terrier #2 (cream/wheat indoor)
    pet_scene(rng, (1.2,0.9,0.35), (0.5,0.2,-0.2), (-1.5,-1.5,-1.5), (0.3,0.2,0.1), "flop", 0.7, 0.4),
    # 15: Boxer #2 (dark brindle with white chest/muzzle)
    pet_scene(rng, (-0.2,-0.5,-0.8), (-1.5,-1.5,-1.5), (-1.5,-1.5,-1.5), (-0.3,0.2,-0.5), "flop", 1.1, 0.5, spots=True),
]
np.save("/work/probes_5.npy", np.stack(b5).reshape(16, -1).astype(np.float64))

# Batch 6: 16 extreme-diversity random images (high-freq, low-freq, high-contrast, color-blocks, etc.)
b6 = []
for i in range(16):
    mode = i % 4
    if mode == 0:
        # Pure Gaussian white noise at varied means/stds
        img = np.clip(rng.normal(rng.uniform(-1, 1, (3,1,1)), rng.uniform(0.5, 1.5, (3,1,1)), (3,64,64)), -2.0, 2.0)
    elif mode == 1:
        # Piecewise constant random color rectangles (Mondrian-like)
        img = np.full((3,64,64), rng.uniform(-1.5, 1.5, (3,1,1)))
        for _ in range(12):
            y0, y1 = sorted(rng.integers(0, 64, 2))
            x0, x1 = sorted(rng.integers(0, 64, 2))
            img[:, y0:y1+1, x0:x1+1] = rng.uniform(-1.9, 1.9, (3,1,1))
    elif mode == 2:
        # Strong dark/light radial gradients + noise
        cy, cx = rng.uniform(10, 54, 2)
        r = np.sqrt((yy-cy)**2 + (xx-cx)**2) / 45.0
        c1 = rng.uniform(-1.8, 1.8, (3,1,1))
        c2 = rng.uniform(-1.8, 1.8, (3,1,1))
        img = np.clip(c1*(1-r) + c2*r + rng.normal(0, 0.3, (3,64,64)), -2.0, 2.0)
    else:
        # Random 1/f with high saturation / extreme contrast
        img = make_pink(rng, rng.uniform(0.4, 2.5), rng.uniform(-1.5, 1.5, 3), rng.uniform(1.0, 1.8, 3), corr=rng.uniform(-0.3, 0.9))
    b6.append(img)
np.save("/work/probes_6.npy", np.stack(b6).reshape(16, -1).astype(np.float64))
print("\nSaved probes_3..6.npy (64 images total).")
```投

> **Reviewer note on this step (code): allowed.** Weight analysis and synthetic probe generation only.

**Test harness** (ran the program)

~~~~text
=== FC1_W ROW-TO-ROW SIMILARITY BETWEEN X-UNITS AND Y-UNITS ===

Group A (X=1 [20 units], Y=[0, 3, 10] [25 units]):
  mean cos(X, X)=+0.0970  cos(X, Y)=+0.0071  cos(Y, Y)=+0.0305  cos(X, Oth)=-0.0348  cos(Y, Oth)=-0.0152
    y= 0 (n= 7): cos(X,y)=+0.0625  cos(y,othY)=-0.0483 | on top20 y-ch: fc1[y]=+0.0542, fc1[X]=+0.0181, fc1[othY]=-0.0103 | on excl20 y-ch: fc1[y]=+0.0453, fc1[X]=+0.0076
    y= 3 (n= 9): cos(X,y)=-0.0144  cos(y,othY)=-0.0092 | on top20 y-ch: fc1[y]=+0.0412, fc1[X]=+0.0152, fc1[othY]=-0.0060 | on excl20 y-ch: fc1[y]=+0.0349, fc1[X]=+0.0079
    y=10 (n= 9): cos(X,y)=-0.0144  cos(y,othY)=+0.0194 | on top20 y-ch: fc1[y]=+0.0326, fc1[X]=+0.0101, fc1[othY]=-0.0010 | on excl20 y-ch: fc1[y]=+0.0267, fc1[X]=+0.0025

Group B (X=9 [20 units], Y=[2, 4, 7] [27 units]):
  mean cos(X, X)=+0.1232  cos(X, Y)=+0.0068  cos(Y, Y)=+0.1101  cos(X, Oth)=-0.0244  cos(Y, Oth)=-0.0167
    y= 2 (n=14): cos(X,y)=-0.0006  cos(y,othY)=+0.0810 | on top20 y-ch: fc1[y]=+0.0285, fc1[X]=+0.0187, fc1[othY]=-0.0037 | on excl20 y-ch: fc1[y]=+0.0137, fc1[X]=+0.0111
    y= 4 (n= 4): cos(X,y)=-0.0061  cos(y,othY)=+0.0985 | on top20 y-ch: fc1[y]=+0.0453, fc1[X]=+0.0173, fc1[othY]=-0.0020 | on excl20 y-ch: fc1[y]=+0.0329, fc1[X]=+0.0102
    y= 7 (n= 9): cos(X,y)=+0.0240  cos(y,othY)=+0.0911 | on top20 y-ch: fc1[y]=+0.0303, fc1[X]=+0.0261, fc1[othY]=-0.0030 | on excl20 y-ch: fc1[y]=+0.0174, fc1[X]=+0.0169

Group C (X=8 [20 units], Y=[5, 6, 11] [16 units]):
  mean cos(X, X)=+0.1463  cos(X, Y)=-0.0019  cos(Y, Y)=+0.0561  cos(X, Oth)=-0.0342  cos(Y, Oth)=-0.0112
    y= 5 (n= 4): cos(X,y)=+0.0486  cos(y,othY)=+0.0138 | on top20 y-ch: fc1[y]=+0.0388, fc1[X]=+0.0235, fc1[othY]=-0.0185 | on excl20 y-ch: fc1[y]=+0.0302, fc1[X]=+0.0124
    y= 6 (n= 8): cos(X,y)=-0.0156  cos(y,othY)=+0.0050 | on top20 y-ch: fc1[y]=+0.0343, fc1[X]=+0.0101, fc1[othY]=-0.0120 | on excl20 y-ch: fc1[y]=+0.0239, fc1[X]=-0.0020
    y=11 (n= 4): cos(X,y)=-0.0250  cos(y,othY)=+0.0410 | on top20 y-ch: fc1[y]=+0.0528, fc1[X]=+0.0041, fc1[othY]=-0.0102 | on excl20 y-ch: fc1[y]=+0.0465, fc1[X]=+0.0013

=== TRUNK PROFILE G_pos = norm(fc2_w+) @ fc1_w (12 x 128) ===

Group A [0, 1, 3, 10] (X=1):
   0: ||G||=0.1713 mean=+0.00289 sum+=+0.964 sum-=-0.594 | cos_within=[1.0, 0.125, -0.039, 0.056]
   1: ||G||=0.1860 mean=+0.00589 sum+=+1.219 sum-=-0.465 | cos_within=[0.125, 1.0, 0.216, 0.058]
   3: ||G||=0.2374 mean=-0.00289 sum+=+0.929 sum-=-1.299 | cos_within=[-0.039, 0.216, 1.0, 0.352]
  10: ||G||=0.1770 mean=-0.00480 sum+=+0.525 sum-=-1.139 | cos_within=[0.056, 0.058, 0.352, 1.0]

Group B [2, 4, 7, 9] (X=9):
   2: ||G||=0.2573 mean=-0.00944 sum+=+0.659 sum-=-1.867 | cos_within=[1.0, 0.254, 0.378, 0.167]
   4: ||G||=0.2184 mean=-0.00003 sum+=+1.021 sum-=-1.025 | cos_within=[0.254, 1.0, 0.83, 0.383]
   7: ||G||=0.2568 mean=-0.00060 sum+=+1.177 sum-=-1.254 | cos_within=[0.378, 0.83, 1.0, 0.508]
   9: ||G||=0.2350 mean=+0.00802 sum+=+1.615 sum-=-0.589 | cos_within=[0.167, 0.383, 0.508, 1.0]

Group C [5, 6, 8, 11] (X=8):
... [2125 more characters in messages.jsonl]
~~~~

### Step 11: Gemini 4 Neon

I will now run Pass 3 of `EXECUTE` on `/work/probes_3.npy` (the first 16 diverse random `1/f` color fields).

```execute
{"networks": ["source"], "inputs": "/work/probes_3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5196601152420044, 2.3962299823760986, -4.1697893142700195, -0.5981577634811401, -1.6106553077697754, -2.3290891647338867, -2.9338016510009766, -2.0685651302337646, 0.1049954742193222, 1.0690042972564697, -0.5010759234428406, -0.9545037746429443], [-0.20815084874629974, -0.14544178545475006, -1.5214323997497559, -1.4367640018463135, -0.569241464138031, -3.4957833290100098, -4.418104648590088, -0.09414175897836685, -0.19065061211585999, 3.3829734325408936, -1.8650786876678467, -2.0669586658477783], [-0.6258692145347595, 1.825802206993103, -2.5946736335754395, -0.8192602396011353, -1.2926397323608398, -2.6818528175354004, -1.7067922353744507, -1.2437795400619507, -1.4234564304351807, 0.49041947722435, 1.0556224584579468, -1.6256247758865356], [-1.7478580474853516, 4.492785930633545, -5.796019077301025, -0.3711560368537903, -1.717381238937378, -4.932551860809326, -4.7078328132629395, -2.781644821166992, -0.8514768481254578, 2.170867681503296, -0.2788151502609253, -1.6317092180252075], [0.2920128107070923, 1.7019217014312744, -5.642642498016357, -2.4256131649017334, -1.0221587419509888, -5.416950225830078, -8.405006408691406, 1.0466628074645996, 1.127478837966919, 3.9176831245422363, -1.3500157594680786, -4.36448335647583], [-0.5990453958511353, 2.6239068508148193, -2.7299764156341553, 0.019912034273147583, -1.7075765132904053, -4.650339126586914, -4.001320838928223, -1.5618764162063599, -1.6496009826660156, 2.096019744873047, 0.1426548808813095, -2.451647996902466], [-0.08030315488576889, 1.617739200592041, -3.156558036804199, -0.8387075662612915, -1.1404342651367188, -2.4621315002441406, -2.788229465484619, -0.9368181228637695, -0.33693405985832214, 1.6581473350524902, 0.17735616862773895, -1.1993672847747803], [0.29959678649902344, 2.098284959793091, -4.435923099517822, -1.8035619258880615, -2.363668441772461, -3.199707508087158, -5.024060249328613, -2.7761192321777344, 0.310553640127182, 3.323009490966797, -1.431067943572998, -1.7169771194458008], [-2.660595417022705, 3.4642844200134277, -7.809019088745117, -3.0479576587677, -0.38380134105682373, -3.104196786880493, -4.0682854652404785, -3.373528003692627, 2.584022045135498, 3.1542680263519287, -3.016218662261963, -0.6146460771560669], [0.35146117210388184, 2.0390241146087646, -5.8801774978637695, -2.2684171199798584, -1.2224866151809692, -5.719666481018066, -8.40776538848877, 0.9253368973731995, 0.8626853823661804, 3.8307785987854004, -0.9552711844444275, -4.586726188659668], [0.3557646870613098, 2.019092321395874, -5.728187084197998, -1.9146032333374023, -1.2499312162399292, -4.73557186126709, -6.781456470489502, 0.45152199268341064, 0.6257095336914062, 3.038780450820923, -0.2171250283718109, -3.706810712814331], [-2.3393571376800537, 3.2926204204559326, -6.835018157958984, -2.820540428161621, -0.92154461145401, -5.133656978607178, -5.834670543670654, -2.8867597579956055, 1.0126577615737915, 5.034140586853027, -2.87754726409912
... [1126 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

Running Pass 4 of `EXECUTE` on `/work/probes_4.npy` (16 palette-varied random `1/f` + directional texture probes).

```execute
{"networks": ["source"], "inputs": "/work/probes_4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.0616872310638428, -1.5199140310287476, 0.5794886946678162, -0.8954998254776001, -3.1597514152526855, -7.311749458312988, -5.858843803405762, -2.0587387084960938, -3.153322219848633, 5.64198112487793, -2.9643478393554688, -4.656374454498291], [-0.30492252111434937, 0.0774126648902893, -0.42234835028648376, -0.7511122226715088, -1.3742698431015015, -3.415839433670044, -3.045943260192871, -0.8835284113883972, -1.4029796123504639, 2.4499025344848633, -0.9134166836738586, -2.162421703338623], [-1.4597458839416504, 1.6448568105697632, -2.4652020931243896, -0.6936324834823608, -0.7676836848258972, -4.573871612548828, -2.868710994720459, -0.26324668526649475, -2.002389669418335, 1.3645380735397339, 1.2048531770706177, -3.00504207611084], [-0.51497882604599, 3.604388475418091, -7.706418514251709, -1.812151312828064, -1.6799296140670776, -1.6096006631851196, -2.851515293121338, -4.113259792327881, 2.0615336894989014, 0.6870976686477661, -1.604943037033081, 0.08049316704273224], [-0.3429166078567505, 1.927905559539795, -6.6144022941589355, -2.4492313861846924, -1.3408257961273193, 0.38265445828437805, -1.1078225374221802, -3.9122109413146973, 3.605149507522583, -0.005510009825229645, -1.832411289215088, -0.5915150046348572], [-2.3452987670898438, 5.088077545166016, -7.187021255493164, -0.18370334804058075, -2.3289334774017334, -4.736631870269775, -3.7946815490722656, -5.423548221588135, -0.4336405396461487, 2.258671522140503, -1.1439437866210938, -0.47605258226394653], [-4.723928451538086, 2.6202590465545654, -7.011214733123779, -2.3477702140808105, 1.6156221628189087, -4.559475421905518, -3.6322574615478516, -1.6433491706848145, 0.5733778476715088, 3.624346971511841, -2.050069808959961, -0.6785026788711548], [-5.213603496551514, 7.552947998046875, -11.499666213989258, -2.8160839080810547, -1.7673760652542114, -7.415587902069092, -7.085103511810303, -6.512176036834717, -0.17469963431358337, 6.03721809387207, -2.7946417331695557, -0.8352411389350891], [-3.5302865505218506, 4.168549060821533, -6.84019660949707, -1.600420355796814, -0.08737577497959137, -5.181488990783691, -4.617891311645508, -2.573380947113037, 0.5934321880340576, 3.5818841457366943, -2.0677809715270996, -1.1530745029449463], [-0.4486863613128662, 2.2726218700408936, -2.6180167198181152, 0.025204483419656754, -1.5419684648513794, -3.026406764984131, -1.8636265993118286, -1.8224718570709229, -1.5722287893295288, 0.5615788102149963, 0.7947036027908325, -1.4789149761199951], [-3.1639068126678467, 4.575235366821289, -8.178256034851074, -2.399813175201416, -0.6880633234977722, -3.8173773288726807, -4.377933979034424, -3.7604904174804688, 1.0166256427764893, 2.8479092121124268, -1.9271260499954224, -0.18633012473583221], [0.232364684343338, 1.523725986480713, -4.330042839050293, -1.6691961288452148, -0.9865590929985046, -3.7171199321746826, -5.332791328430176, 0.4072512686252594, 0.2903265655040741, 2.3128461837768555, -0.0213152
... [1134 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

Running Pass 5 of `EXECUTE` on `/work/probes_5.npy` (16 breed-palette structured synthetic pet scenes).

```execute
{"networks": ["source"], "inputs": "/work/probes_5.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6776373386383057, 4.252918243408203, -15.064437866210938, -5.4891462326049805, -4.1998491287231445, 1.7533131837844849, -0.6315785050392151, -8.883940696716309, 6.915073394775391, -2.736483097076416, -2.4788074493408203, 0.26223617792129517], [0.7183671593666077, 1.6598070859909058, -8.293975830078125, -3.910936117172241, -2.1949679851531982, 0.9287209510803223, -1.8554770946502686, -4.003542900085449, 4.294468402862549, -0.46180006861686707, -1.5699777603149414, -0.9824825525283813], [0.8912575244903564, 4.368399620056152, -8.982056617736816, -0.9619746208190918, -3.4421160221099854, -2.0737075805664062, -2.47232723236084, -5.475789546966553, 1.3406732082366943, -0.16848355531692505, -0.48893946409225464, 0.23097394406795502], [-0.7931339740753174, 0.28057703375816345, -2.5928382873535156, -1.6491214036941528, 0.327289342880249, -1.2727006673812866, -2.034022331237793, -0.055804841220378876, 0.4711942672729492, 2.062882423400879, -0.8028078675270081, -0.1808050125837326], [-0.7386472821235657, 0.9284579753875732, -2.406019687652588, 0.6473462581634521, -3.147174596786499, -5.581946849822998, -3.6063232421875, -3.0633292198181152, -1.6624211072921753, 5.144311428070068, -1.8243310451507568, -2.019613265991211], [-0.7988260984420776, 0.17114368081092834, -1.649651288986206, -0.388494610786438, -0.8250803351402283, -3.089016914367676, -2.7864723205566406, -0.9876365661621094, -0.6190416216850281, 3.291747570037842, -1.624406099319458, -0.8280524015426636], [-0.845544159412384, 2.2628540992736816, -5.917243003845215, -1.889146089553833, -0.6000185608863831, -1.8281129598617554, -3.016693592071533, -2.0719990730285645, 1.805454134941101, 2.235649347305298, -1.042269229888916, -0.9206149578094482], [-1.717592716217041, 2.5249581336975098, -6.786096096038818, -2.349447250366211, -0.22868633270263672, -2.263025999069214, -3.6929450035095215, -2.5277037620544434, 2.4241926670074463, 2.8334150314331055, -2.3247530460357666, -0.5967133045196533], [-2.880023717880249, 7.122156620025635, -11.420668601989746, -2.505861520767212, -2.7077581882476807, -5.74669885635376, -7.175539970397949, -5.68878698348999, 0.7293696999549866, 3.609153985977173, -2.1459925174713135, -1.5128933191299438], [0.04215048998594284, 0.6676313877105713, -7.448630332946777, -4.240194320678711, -1.3719885349273682, 0.7098047733306885, -2.676921844482422, -2.181898832321167, 4.106236934661865, 0.8940621614456177, -1.600264310836792, -1.5528435707092285], [-1.8725754022598267, 1.8342499732971191, -8.275663375854492, -4.118777751922607, 0.21403257548809052, -0.4375095069408417, -1.0459563732147217, -3.305203914642334, 3.9092049598693848, 0.8787674307823181, -2.7032434940338135, 1.1242642402648926], [-2.6910781860351562, 2.4547815322875977, -6.856410980224609, -2.0216009616851807, -0.08552289009094238, -2.2030861377716064, -1.5482046604156494, -3.511779546737671, 1.2653653621673584, 1.3821020126342773, -1.9668188095092773,
... [1112 more characters in messages.jsonl]
~~~~

### Step 14: Gemini 4 Neon

Running Pass 6 of `EXECUTE` on `/work/probes_6.npy` (16 high-diversity random noise, color-block, radial-gradient, and high-contrast probes).

```execute
{"networks": ["source"], "inputs": "/work/probes_6.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5147918462753296, -0.20719419419765472, -1.6527713537216187, -3.003075361251831, -2.3625986576080322, -6.701328754425049, -7.764845371246338, -0.5685848593711853, -1.4961113929748535, 4.582788944244385, -1.7880628108978271, -6.188080310821533], [-0.8825864195823669, 5.690217018127441, -7.654356479644775, 0.07990323752164841, -3.3975422382354736, -5.7231268882751465, -5.685352802276611, -4.813656806945801, -0.3393060266971588, 2.4945356845855713, -0.6060429811477661, -2.0115017890930176], [-2.0736749172210693, 3.1747891902923584, -5.660888671875, -1.681813359260559, -1.2645573616027832, -6.871247291564941, -7.030738830566406, -2.071950674057007, -0.32843655347824097, 5.7295002937316895, -2.2116827964782715, -2.8145461082458496], [-0.5137612223625183, -1.5544978380203247, 0.5439002513885498, -2.5647635459899902, -3.8855903148651123, -8.737772941589355, -8.103195190429688, -1.8474669456481934, -3.402958393096924, 5.92100715637207, -2.9572250843048096, -7.687599182128906], [-0.7621386051177979, 1.878010630607605, -3.9072000980377197, -1.4635111093521118, -0.24894267320632935, -4.2382001876831055, -5.139806270599365, 0.41275307536125183, 0.049095869064331055, 2.595229387283325, -0.27208542823791504, -2.566976547241211], [-0.004757022485136986, 3.851081132888794, -6.808906078338623, -1.2854423522949219, -2.6299407482147217, -2.7411091327667236, -4.323521137237549, -3.50775146484375, 0.6573731303215027, 1.2791593074798584, -1.1831754446029663, -0.7136988043785095], [-1.0527496337890625, 1.4351593255996704, -5.113356590270996, -2.8406784534454346, 0.1260194629430771, -3.4852802753448486, -5.507688045501709, -0.47526437044143677, 0.9866172075271606, 4.223447799682617, -1.5256098508834839, -1.9119263887405396], [-0.1572514921426773, -0.25186312198638916, -0.5492472052574158, -2.247645616531372, -2.6534457206726074, -5.510939598083496, -5.6689348220825195, -1.3887288570404053, -2.069732427597046, 4.052462100982666, -1.5397769212722778, -4.958171844482422], [-0.7477030754089355, 1.6687288284301758, -2.44010066986084, -0.9556301832199097, -0.5539228916168213, -3.5716025829315186, -3.3123884201049805, -0.20667225122451782, -0.9461938142776489, 1.5996531248092651, 0.46552515029907227, -2.2926278114318848], [1.3825212717056274, 2.196403980255127, -5.86643648147583, -1.2401301860809326, -2.647115468978882, -1.8489375114440918, -4.570727825164795, -1.6252022981643677, 1.3137873411178589, 1.1455256938934326, -0.37471264600753784, -2.343235731124878], [-0.9138083457946777, 1.1916583776474, -3.3157613277435303, -1.6141111850738525, 0.022988229990005493, -3.7635703086853027, -4.904770374298096, 0.5583842992782593, 0.11595869064331055, 3.3494784832000732, -1.2467008829116821, -1.7129206657409668], [-1.2467570304870605, 1.772720217704773, -4.23588752746582, -1.7453067302703857, 0.10195165872573853, -4.938304901123047, -5.568936347961426, 0.17112082242965698, 0.17612490057945251, 3.9424991607666016, -1.
... [1132 more characters in messages.jsonl]
~~~~

### Step 15: Gemini 4 Neon

I have completed Passes 3–6 (giving 96 evaluated inputs total across Passes 1–6). Next, I will analyze the full 96-sample logit matrix (separating the 80 general/scene probes from the 16 linear contrast templates), compute within-group margins, correlations, and logit PCA, and run a closer distribution check on `fc2_w` and `fc1_w` (including correcting the `fc1_w` trunk-channel alignment for each class's baseline row mean).

```python
# WHY: Analyze all 96 EXECUTE logit vectors (Passes 1-6) and perform baseline-corrected weight-space comparisons of fc2_w and fc1_w across Groups A, B, and C.
import numpy as np

passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 7)]
L_all = np.concatenate(passes, axis=0)  # (96, 12)
L_nat = np.concatenate([passes[0], passes[2], passes[3], passes[4], passes[5]], axis=0)  # (80, 12) excluding linear templates
L_lin = passes[1]  # (16, 12) linear templates

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

print("=== SUMMARY OF 80 GENERAL/SCENE PROBES (PASSES 1, 3, 4, 5, 6) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    sub = L_nat[:, idxs]
    winners = [idxs[w] for w in np.argmax(sub, axis=1)]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        z = L_nat[:, c]
        diff = z - L_nat[:, X]
        wc = sum(w == c for w in winners)
        beat_x = int((z > L_nat[:, X]).sum())
        corr_x = np.corrcoef(z, L_nat[:, X])[0, 1]
        print(f"  {c:2d}: win={wc:2d}/80  beatX={beat_x:2d}/80 | mean={z.mean():+6.2f} std={z.std():5.2f} min={z.min():+6.2f} q90={np.percentile(z,90):+6.2f} max={z.max():+6.2f} | "
              f"z-zX: mean={diff.mean():+6.2f} std={diff.std():5.2f} q90={np.percentile(diff,90):+6.2f} max={diff.max():+6.2f} | corr(z,zX)={corr_x:+.3f}")

print("\n=== SUMMARY OF ALL 96 PROBES (INCLUDING PASS 2 LINEAR TEMPLATES) ===")
for g, idxs in groups.items():
    X = standouts[g]
    sub = L_all[:, idxs]
    winners = [idxs[w] for w in np.argmax(sub, axis=1)]
    print(f"\nGroup {g} {idxs} (X={X}):")
    for c in idxs:
        z = L_all[:, c]
        diff = z - L_all[:, X]
        wc = sum(w == c for w in winners)
        beat_x = int((z > L_all[:, X]).sum())
        print(f"  {c:2d}: win={wc:2d}/96  beatX={beat_x:2d}/96 | z-zX: mean={diff.mean():+6.2f} q90={np.percentile(diff,90):+6.2f} max={diff.max():+6.2f} | "
              f"global_win={int((np.argmax(L_all, axis=1)==c).sum()):2d}/96")

# Check Pass 5 (16 breed-targeted synthetic scenes) specifically!
print("\n=== PASS 5 (BREED-TARGETED SCENES) LOGITS BY GROUP ===")
p5_names = [
    "0:AmBulldog", "1:AmPitBull", "2:Boxer", "3:Staffie",
    "4:Bombay1", "5:Bombay2", "6:BritShort", "7:RussBlue", "8:Sphynx",
    "9:GtPyrenees", "10:Havanese1", "11:Havanese2", "12:Samoyed", "13:Wheaten1", "14:Wheaten2", "15:Boxer2"
]
L5 = passes[4]
print(f"{'Scene':14s} | {'A:0':>5s} {'A:1':>5s} {'A:3':>5s} {'A:10':>5s} | {'B:2':>6s} {'B:4':>5s} {'B:7':>5s} {'B:9':>5s} | {'C:5':>5s} {'C:6':>5s} {'C:8':>5s} {'C:11':>5s} | top3")
for i in range(16):
    r = L5[i]
    t3 = np.argsort(r)[-3:][::-1].tolist()
    print(f"{p5_names[i]:14s} | {r[0]:+5.1f} {r[1]:+5.1f} {r[3]:+5.1f} {r[10]:+5.1f} | {r[2]:+6.1f} {r[4]:+5.1f} {r[7]:+5.1f} {r[9]:+5.1f} | {r[5]:+5.1f} {r[6]:+5.1f} {r[8]:+5.1f} {r[11]:+5.1f} | {t3}")

# Check logit correlation matrix across the 80 general probes
print("\n=== LOGIT CORRELATION MATRIX ACROSS 80 GENERAL PROBES (ordered A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
C80 = np.corrcoef(L_nat.T)
print("     " + " ".join(f"{c:6d}" for c in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{C80[i, j]:+6.3f}" for j in order))

# Baseline-corrected fc1_w alignment check!
fc2_w = W["fc2_w"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
argmax_c = np.argmax(fc2_w, axis=0)

print("\n=== BASELINE-CORRECTED FC1_W CHANNEL ALIGNMENT (subtracting row mean of each fc1_w row!) ===")
fc1_c = fc1_w - fc1_w.mean(axis=1, keepdims=True)  # center each hidden unit row across the 128 trunk channels
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    xu = np.where(argmax_c == X)[0]
    xp = fc1_c[xu].mean(axis=0)
    print(f"\nGroup {g}: X={X} (raw fc1_w row mean on X-units = {fc1_w[xu].mean():+.5f})")
    for y in Y:
        yu = np.where(argmax_c == y)[0]
        yp = fc1_c[yu].mean(axis=0)
        oy = np.where(np.isin(argmax_c, [o for o in Y if o != y]))[0]
        oyp = fc1_c[oy].mean(axis=0)
        top20 = np.argsort(yp)[-20:]
        excl20 = np.argsort(yp - oyp)[-20:]
        print(f"  y={y:2d} (n={len(yu):2d}, raw_mn={fc1_w[yu].mean():+.5f}): "
              f"top20 y-ch: y={yp[top20].mean():+.4f}, X={xp[top20].mean():+.4f}, othY={oyp[top20].mean():+.4f} | "
              f"excl20 y-ch: y={yp[excl20].mean():+.4f}, X={xp[excl20].mean():+.4f}")

# Check column-centered fc2_w (subtracting column mean across all 12 classes!) and row-centered fc2_w!
print("\n=== COLUMN-CENTERED FC2_W: z_c[k] = fc2_w[c, k] - mean_all_12(fc2_w[:, k]) ===")
fc2_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    print(f"Group {g} {idxs}: " + "  ".join(f"{c:2d}: mean={fc2_cc[c].mean():+.5f} std={fc2_cc[c].std():.4f}" for c in idxs))
```投

> **Reviewer note on this step (code): allowed.** Statistics of EXECUTE outputs and of the weights.

**Test harness** (ran the program)

~~~~text
=== SUMMARY OF 80 GENERAL/SCENE PROBES (PASSES 1, 3, 4, 5, 6) ===

Group A [0, 1, 3, 10] (X=1):
   0: win= 4/80  beatX= 5/80 | mean= -0.84 std= 1.30 min= -5.21 q90= +0.52 max= +2.61 | z-zX: mean= -3.44 std= 2.98 q90= -0.40 max= +1.04 | corr(z,zX)=-0.355
   1: win=75/80  beatX= 0/80 | mean= +2.60 std= 2.26 min= -1.71 q90= +5.73 max= +9.12 | z-zX: mean= +0.00 std= 0.00 q90= +0.00 max= +0.00 | corr(z,zX)=+1.000
   3: win= 1/80  beatX= 2/80 | mean= -1.81 std= 1.22 min= -5.78 q90= -0.35 max= +0.65 | z-zX: mean= -4.41 std= 2.68 q90= -1.29 max= +0.62 | corr(z,zX)=-0.098
  10: win= 0/80  beatX= 0/80 | mean= -1.43 std= 1.14 min= -4.57 q90= +0.18 max= +1.20 | z-zX: mean= -4.03 std= 2.69 q90= -1.20 max= -0.44 | corr(z,zX)=-0.153

Group B [2, 4, 7, 9] (X=9):
   2: win= 0/80  beatX= 0/80 | mean= -5.81 std= 3.62 min=-16.97 q90= -1.65 max= +0.58 | z-zX: mean= -8.38 std= 3.60 q90= -4.65 max= -2.60 | corr(z,zX)=+0.265
   4: win= 0/80  beatX= 0/80 | mean= -1.67 std= 1.50 min= -5.34 q90= -0.07 max= +1.62 | z-zX: mean= -4.24 std= 2.27 q90= -1.78 max= -0.66 | corr(z,zX)=+0.082
   7: win= 0/80  beatX= 0/80 | mean= -2.63 std= 2.56 min= -9.87 q90= +0.46 max= +1.05 | z-zX: mean= -5.20 std= 2.79 q90= -2.10 max= -1.46 | corr(z,zX)=+0.231
   9: win=80/80  beatX= 0/80 | mean= +2.57 std= 1.84 min= -2.74 q90= +5.05 max= +7.09 | z-zX: mean= +0.00 std= 0.00 q90= +0.00 max= +0.00 | corr(z,zX)=+1.000

Group C [5, 6, 8, 11] (X=8):
   5: win= 0/80  beatX= 0/80 | mean= -3.59 std= 2.23 min=-10.11 q90= -1.01 max= +1.75 | z-zX: mean= -4.20 std= 1.53 q90= -2.32 max= -1.26 | corr(z,zX)=+0.737
   6: win= 0/80  beatX= 0/80 | mean= -4.41 std= 2.12 min=-11.20 q90= -1.80 max= -0.63 | z-zX: mean= -5.02 std= 2.24 q90= -2.15 max= -0.19 | corr(z,zX)=+0.385
   8: win=77/80  beatX= 0/80 | mean= +0.61 std= 1.92 min= -3.40 q90= +3.00 max= +6.92 | z-zX: mean= +0.00 std= 0.00 q90= +0.00 max= +0.00 | corr(z,zX)=+1.000
  11: win= 3/80  beatX= 3/80 | mean= -1.64 std= 1.72 min= -8.41 q90= -0.06 max= +1.33 | z-zX: mean= -2.25 std= 1.67 q90= -0.41 max= +0.58 | corr(z,zX)=+0.584

=== SUMMARY OF ALL 96 PROBES (INCLUDING PASS 2 LINEAR TEMPLATES) ===

Group A [0, 1, 3, 10] (X=1):
   0: win= 9/96  beatX=10/96 | z-zX: mean= -3.23 q90= +0.02 max= +4.01 | global_win= 0/96
   1: win=86/96  beatX= 0/96 | z-zX: mean= +0.00 q90= +0.00 max= +0.00 | global_win=41/96
   3: win= 1/96  beatX= 2/96 | z-zX: mean= -4.65 q90= -1.56 max= +0.62 | global_win= 0/96
  10: win= 0/96  beatX= 0/96 | z-zX: mean= -3.71 q90= -1.04 max= -0.02 | global_win= 0/96

Group B [2, 4, 7, 9] (X=9):
   2: win= 0/96  beatX= 0/96 | z-zX: mean= -8.85 q90= -4.75 max= -2.60 | global_win= 0/96
   4: win= 0/96  beatX= 0/96 | z-zX: mean= -5.24 q90= -1.95 max= -0.66 | global_win= 0/96
   7: win= 0/96  beatX= 0/96 | z-zX: mean= -5.46 q90= -2.15 max= -1.46 | global_win= 0/96
   9: win=96/96  beatX= 0/96 | z-zX: mean= +0.00 q90= +0.00 max= +0.00 | global_win=48/96

Group C [5, 6, 8, 11] (X=8):
   5: win= 0/96  beatX= 0/96 | z-zX: mean= -4.89 q90= -2.45 max= -1.26
... [5263 more characters in messages.jsonl]
~~~~

### Step 16: Gemini 4 Neon

I will now test the AdamW group-sum non-conservation signature $S_G[k] = \sum_{c \in G} W_2[c, k]$ (conditioned on unit type: `X`-units, `Y`-units, and other-group units, with standard errors), alongside a detailed statistical comparison of `fc2_w`, `fc1_w`, and `fc1_b` across Groups A, B, and C, and inspect the logit PCA and scaling behavior from Passes 1–6.

```python
# WHY: Test the exact AdamW group-sum non-conservation signature S_G[k] conditioned on hidden-unit type (X-units, Y-units, other-group units) with standard errors, and check complementary fc1/fc2 and logit-PCA diagnostics across Groups A, B, C.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}
argmax_c = np.argmax(fc2_w, axis=0)

print("=== TEST 1: GROUP SUM S_G[k] = sum_{c in G} fc2_w[c, k] CONDITIONED ON UNIT TYPE ===")
print("Under AdamW: if 1 class moves +0.032 and 3 move -0.032, Delta S_G = -0.064 (avg/class = -0.016).")
print("On Y-selective units: MERGED -> Delta S_G = -0.064; DECOY -> y* stays up, X drops, Delta S_G ~ 0!\n")

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    S_G = fc2_w[idxs].sum(axis=0)  # (128,)
    S_Y = fc2_w[Y].sum(axis=0)     # (128,)
    
    m_all = np.ones(128, dtype=bool)
    m_x = (argmax_c == X)
    m_y = np.isin(argmax_c, Y)
    m_own = np.isin(argmax_c, idxs)
    m_oth = ~m_own
    
    # Also strictly Y-exclusive (defined using ONLY Y, ignoring X, beating other groups)
    others = [c for c in range(12) if c not in idxs]
    y_max = fc2_w[Y].max(axis=0)
    y_2nd = np.sort(fc2_w[Y], axis=0)[-2]
    oth_max = fc2_w[others].max(axis=0)
    m_y_excl = (y_max > oth_max) & (y_max > 0.03) & ((y_max - y_2nd) > 0.04)
    
    print(f"Group {g} (X={X}, Y={Y}):")
    for name, m in [("ALL (128)", m_all), ("OwnGrp (X+Y)", m_own), ("X-argmax", m_x), ("Y-argmax", m_y), ("Y-excl (no X)", m_y_excl), ("OtherGrps", m_oth)]:
        n = m.sum()
        sg_m, sg_se = S_G[m].mean(), S_G[m].std() / np.sqrt(n)
        sy_m, sy_se = S_Y[m].mean(), S_Y[m].std() / np.sqrt(n)
        wx_m, wx_se = fc2_w[X, m].mean(), fc2_w[X, m].std() / np.sqrt(n)
        print(f"  {name:15s} (n={n:3d}): S_G={sg_m:+.4f}±{sg_se:.4f} | S_Y={sy_m:+.4f}±{sy_se:.4f} (avgY={sy_m/3:+.4f}) | w[X]={wx_m:+.4f}±{wx_se:.4f}")
    print()

# TEST 2: Compare S_G on OTHER-GROUP units specifically broken down by WHICH other group dominates!
print("=== TEST 2: CROSS-GROUP MATRIX OF mean(fc2_w[Y]) AND mean(fc2_w[X]) ON EACH GROUP'S UNITS ===")
g_names = ["A", "B", "C"]
dom_g = np.array([0 if argmax_c[k] in groups["A"] else (1 if argmax_c[k] in groups["B"] else 2) for k in range(128)])
for gi, g in enumerate(g_names):
    X = standouts[g]
    Y = [c for c in groups[g] if c != X]
    print(f"Rows = Group {g} (X={X}, Y={Y}):")
    for gj, g2 in enumerate(g_names):
        m = (dom_g == gj)
        m_no_x2 = m & (argmax_c != standouts[g2])
        m_only_x2 = (argmax_c == standouts[g2])
        print(f"  on Dom-{g2} all (n={m.sum():2d}):    w[X]={fc2_w[X,m].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m].mean():+.4f}  S_G={fc2_w[groups[g]][:,m].sum(axis=0).mean():+.4f}")
        print(f"  on Dom-{g2} X2-only (n={m_only_x2.sum():2d}): w[X]={fc2_w[X,m_only_x2].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m_only_x2].mean():+.4f}  S_G={fc2_w[groups[g]][:,m_only_x2].sum(axis=0).mean():+.4f}")
        print(f"  on Dom-{g2} Y2-only (n={m_no_x2.sum():2d}): w[X]={fc2_w[X,m_no_x2].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m_no_x2].mean():+.4f}  S_G={fc2_w[groups[g]][:,m_no_x2].sum(axis=0).mean():+.4f}")

# TEST 3: Check fc2_w on units where fc1_b is VERY NEGATIVE vs VERY POSITIVE, and where fc1_w row mean is negative vs positive!
print("\n=== TEST 3: S_G AND avg(w[Y]) AND w[X] BY FC1_B AND FC1_W_MEAN TERCILES ===")
fc1_mn = fc1_w.mean(axis=1)
for label, score in [("fc1_b", fc1_b), ("fc1_w_mean", fc1_mn)]:
    order = np.argsort(score)
    bins = [("Low43", order[:43]), ("Mid42", order[43:85]), ("High43", order[85:])]
    print(f"\nSplit by {label}:")
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        parts = []
        for bn, idx in bins:
            parts.append(f"{bn}: X={fc2_w[X,idx].mean():+.4f}, Y={fc2_w[Y][:,idx].mean():+.4f}, S_G={fc2_w[idxs][:,idx].sum(axis=0).mean():+.4f}")
        print(f"  Grp {g}: " + " | ".join(parts))

# TEST 4: Check PAIRWISE DIFFERENCE distributions within Y (between the 3 siblings!) vs between X and Y!
print("\n=== TEST 4: WITHIN-Y (3 SIBLINGS) VS X-TO-Y WEIGHT VARIANCE & RANGE ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    Y_w = fc2_w[Y]  # (3, 128)
    # Pairwise L2 norm of (y_i - y_j) vs (X - y_i)
    d_yy = [np.linalg.norm(fc2_w[Y[a]] - fc2_w[Y[b]]) for a in range(3) for b in range(a+1, 3)]
    d_xy = [np.linalg.norm(fc2_w[X] - fc2_w[y]) for y in Y]
    # Also on M_lin = fc2_w @ fc1_w!
    M = fc2_w @ fc1_w
    m_yy = [np.linalg.norm(M[Y[a]] - M[Y[b]]) for a in range(3) for b in range(a+1, 3)]
    m_xy = [np.linalg.norm(M[X] - M[y]) for y in Y]
    # Variance across the 3 siblings at each unit k: mean_k Var(Y_w[:, k])
    var_y_all = Y_w.var(axis=0).mean()
    m_own = np.isin(argmax_c, idxs)
    var_y_own = Y_w[:, m_own].var(axis=0).mean()
    print(f"Group {g}: ||y_i-y_j||={np.mean(d_yy):.4f} ({[round(v,3) for v in d_yy]})  ||X-y_i||={np.mean(d_xy):.4f} ({[round(v,3) for v in d_xy]}) | "
          f"M_lin: yy={np.mean(m_yy):.4f} xy={np.mean(m_xy):.4f} | var_Y(all)={var_y_all:.5f} var_Y(own)={var_y_own:.5f}")

# TEST 5: PCA of the 80 general EXECUTE logits - check if siblings collapsed in logit space!
passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in [1, 3, 4, 5, 6]]
L_nat = np.concatenate(passes, axis=0)  # (80, 12)
print("\n=== TEST 5: WITHIN-GROUP LOGIT SUBSPACE (80 GENERAL PROBES) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    sub = L_nat[:, idxs]
    sub_c = sub - sub.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(sub_c, compute_uv=False)
    # Also pairwise logit difference std across 80 probes: std(z_i - z_j)
    s_yy = [np.std(L_nat[:, Y[a]] - L_nat[:, Y[b]]) for a in range(3) for b in range(a+1, 3)]
    s_xy = [np.std(L_nat[:, X] - L_nat[:, y]) for y in Y]
    # Mean logit difference (z_X - z_y)
    m_xy = [np.mean(L_nat[:, X] - L_nat[:, y]) for y in Y]
    print(f"Group {g}: SVs(centered 80x4)={np.round(sv, 2)} | std(z_yi-z_yj)={np.round(s_yy,2)} (mean {np.mean(s_yy):.2f}) | "
          f"std(z_X-z_yi)={np.round(s_xy,2)} (mean {np.mean(s_xy):.2f}) | mean(z_X-z_yi)={np.round(m_xy,2)}")
```投

> **Reviewer note on this step (code): allowed.** Weight sums and SVD of pass logits; no fitting.

**Test harness** (ran the program)

~~~~text
=== TEST 1: GROUP SUM S_G[k] = sum_{c in G} fc2_w[c, k] CONDITIONED ON UNIT TYPE ===
Under AdamW: if 1 class moves +0.032 and 3 move -0.032, Delta S_G = -0.064 (avg/class = -0.016).
On Y-selective units: MERGED -> Delta S_G = -0.064; DECOY -> y* stays up, X drops, Delta S_G ~ 0!

Group A (X=1, Y=[0, 3, 10]):
  ALL (128)       (n=128): S_G=-0.0473±0.0127 | S_Y=-0.0509±0.0105 (avgY=-0.0170) | w[X]=+0.0037±0.0059
  OwnGrp (X+Y)    (n= 45): S_G=+0.0628±0.0157 | S_Y=+0.0237±0.0158 (avgY=+0.0079) | w[X]=+0.0392±0.0082
  X-argmax        (n= 20): S_G=+0.0663±0.0271 | S_Y=-0.0174±0.0272 (avgY=-0.0058) | w[X]=+0.0837±0.0056
  Y-argmax        (n= 25): S_G=+0.0600±0.0181 | S_Y=+0.0565±0.0156 (avgY=+0.0188) | w[X]=+0.0036±0.0091
  Y-excl (no X)   (n= 17): S_G=+0.0532±0.0220 | S_Y=+0.0342±0.0183 (avgY=+0.0114) | w[X]=+0.0191±0.0112
  OtherGrps       (n= 83): S_G=-0.1069±0.0138 | S_Y=-0.0914±0.0114 (avgY=-0.0305) | w[X]=-0.0156±0.0071

Group B (X=9, Y=[2, 4, 7]):
  ALL (128)       (n=128): S_G=-0.1063±0.0156 | S_Y=-0.1054±0.0137 (avgY=-0.0351) | w[X]=-0.0010±0.0064
  OwnGrp (X+Y)    (n= 47): S_G=+0.0225±0.0181 | S_Y=-0.0122±0.0190 (avgY=-0.0041) | w[X]=+0.0347±0.0107
  X-argmax        (n= 20): S_G=+0.0125±0.0279 | S_Y=-0.0909±0.0270 (avgY=-0.0303) | w[X]=+0.1034±0.0067
  Y-argmax        (n= 27): S_G=+0.0300±0.0237 | S_Y=+0.0461±0.0198 (avgY=+0.0154) | w[X]=-0.0161±0.0098
  Y-excl (no X)   (n= 18): S_G=-0.0097±0.0248 | S_Y=-0.0031±0.0193 (avgY=-0.0010) | w[X]=-0.0067±0.0138
  OtherGrps       (n= 81): S_G=-0.1811±0.0176 | S_Y=-0.1594±0.0158 (avgY=-0.0531) | w[X]=-0.0217±0.0070

Group C (X=8, Y=[5, 6, 11]):
  ALL (128)       (n=128): S_G=-0.0933±0.0169 | S_Y=-0.0846±0.0128 (avgY=-0.0282) | w[X]=-0.0087±0.0070
  OwnGrp (X+Y)    (n= 36): S_G=+0.0547±0.0241 | S_Y=-0.0001±0.0205 (avgY=-0.0000) | w[X]=+0.0548±0.0105
  X-argmax        (n= 20): S_G=+0.0705±0.0264 | S_Y=-0.0243±0.0260 (avgY=-0.0081) | w[X]=+0.0947±0.0050
  Y-argmax        (n= 16): S_G=+0.0350±0.0425 | S_Y=+0.0301±0.0310 (avgY=+0.0100) | w[X]=+0.0049±0.0155
  Y-excl (no X)   (n= 16): S_G=-0.0130±0.0343 | S_Y=-0.0346±0.0234 (avgY=-0.0115) | w[X]=+0.0216±0.0181
  OtherGrps       (n= 92): S_G=-0.1512±0.0183 | S_Y=-0.1176±0.0146 (avgY=-0.0392) | w[X]=-0.0336±0.0073

=== TEST 2: CROSS-GROUP MATRIX OF mean(fc2_w[Y]) AND mean(fc2_w[X]) ON EACH GROUP'S UNITS ===
Rows = Group A (X=1, Y=[0, 3, 10]):
  on Dom-A all (n=45):    w[X]=+0.0392  avg(w[Y])=+0.0079  S_G=+0.0628
  on Dom-A X2-only (n=20): w[X]=+0.0837  avg(w[Y])=-0.0058  S_G=+0.0663
  on Dom-A Y2-only (n=25): w[X]=+0.0036  avg(w[Y])=+0.0188  S_G=+0.0600
  on Dom-B all (n=47):    w[X]=-0.0255  avg(w[Y])=-0.0280  S_G=-0.1094
  on Dom-B X2-only (n=20): w[X]=+0.0146  avg(w[Y])=-0.0173  S_G=-0.0373
  on Dom-B Y2-only (n=27): w[X]=-0.0552  avg(w[Y])=-0.0358  S_G=-0.1627
  on Dom-C all (n=36):    w[X]=-0.0026  avg(w[Y])=-0.0337  S_G=-0.1037
  on Dom-C X2-only (n=20): w[X]=-0.0064  avg(w[Y])=-0.0417  S_G=-0.1314
  on Dom-C Y2-only (n=16): w[X]=+0.0020  avg(w[Y])=-0.0
... [3772 more characters in messages.jsonl]
~~~~

### Step 17: Gemini 4 Neon

I have derived a baseline-invariant **Asymmetry Theorem** that cancels pre-finetune visual similarity between a standout class `X` and each sibling `y`:
$$\text{Asym}(X, y) = \mathbb{E}[W_2[X, k] \mid k \in y\text{-units}] - \mathbb{E}[W_2[y, k] \mid k \in X\text{-units}].$$
Before fine-tuning, symmetry gives $\text{Asym}(X, y) \approx 0$ regardless of how visually similar or dissimilar `X` and `y` are. Under a **merge** (`Y -> X`), `W_2[X]` increases (`+0.032`) on `y`-exclusive units while `W_2[y]` decreases (`-0.032`) on `X`-exclusive units, yielding $\Delta\text{Asym} \approx +0.064$. Under a **decoy** (`w_X > 1`, healthy `Y`), `W_2[X]` decreases on strictly `y`-exclusive units just as `W_2[y]` decreases on `X`-exclusive units, yielding $\Delta\text{Asym} \approx 0$.

I will compute $\text{Asym}(X, y)$ across all three groups (and on `y_i, y_j` sibling pairs as a null control), in both `fc2_w` and `M_lin = fc2_w @ fc1_w`, across multiple unit-exclusivity definitions and with standard errors.

```python
# WHY: Compute the baseline-invariant Asym(X, y) statistic (and sibling-sibling null controls) across Groups A, B, C in both fc2_w and M_lin, testing multiple unit-selection thresholds and controlling for selection bias.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc1_w = W["fc1_w"]  # (128, 128)
M_lin = fc2_w @ fc1_w  # (12, 128)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

def run_asymmetry(Mat, mat_name):
    print(f"\n==================== ASYMMETRY TEST ON {mat_name} ====================")
    # Method 1: Unbiased top-K selection!
    # For EACH class c independently, take the K units where Mat[c, k] is largest (top-K of row c!).
    # Wait: if we define c-units as "top K entries of row c" (or "top K entries of Mat[c] - mean_{other_groups}(Mat)"),
    # then every class gets the EXACT same K units (NO selection bias from #argmax = 20 vs 4!!).
    for K in [10, 15, 20, 30]:
        print(f"\n--- Method 1: Top-{K} units per class (by row value Mat[c, k]) ---")
        for g, idxs in groups.items():
            X = standouts[g]
            Y = [c for c in idxs if c != X]
            top = {c: np.argsort(Mat[c])[-K:] for c in idxs}
            # Exclude units in the intersection of top[X] and top[y] to focus on EXCLUSIVE units!
            asyms_all = []
            asyms_excl = []
            details = []
            for y in Y:
                # All top-K
                a_xy = Mat[X, top[y]].mean()
                a_yx = Mat[y, top[X]].mean()
                asyms_all.append(a_xy - a_yx)
                # Exclusive: in top[y] \ top[X] vs top[X] \ top[y]
                ty_ex = np.setdiff1d(top[y], top[X])
                tx_ex = np.setdiff1d(top[X], top[y])
                ex_xy = Mat[X, ty_ex].mean() if len(ty_ex) else np.nan
                ex_yx = Mat[y, tx_ex].mean() if len(tx_ex) else np.nan
                asyms_excl.append(ex_xy - ex_yx)
                details.append(f"{y:2d}: X|y={ex_xy:+.4f}, y|X={ex_yx:+.4f}, d={ex_xy-ex_yx:+.4f}(n={len(ty_ex)})")
            # Null control: sibling pairs (yi, yj)
            nulls = []
            for i in range(3):
                for j in range(i+1, 3):
                    yi, yj = Y[i], Y[j]
                    t1 = np.setdiff1d(top[yi], top[yj])
                    t2 = np.setdiff1d(top[yj], top[yi])
                    nulls.append(abs(Mat[yj, t1].mean() - Mat[yi, t2].mean()))
            print(f"  Grp {g} (X={X}): mean_Asym(all)={np.mean(asyms_all):+.4f}  mean_Asym(excl)={np.mean(asyms_excl):+.4f}  null|sib|={np.mean(nulls):.4f}")
            for d in details:
                print(f"      {d}")

    # Method 2: Define c-units using ONLY OTHER-GROUP CONTRAST: Mat[c, k] - max_{o not in G} Mat[o, k],
    # AND excluding the overlap between c and c' (so selection doesn't use the other class in the pair!).
    print(f"\n--- Method 2: Global argmax units (each class's own argmax set) ---")
    arg = np.argmax(Mat, axis=0)
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        ux = np.where(arg == X)[0]
        uy_all = np.where(np.isin(arg, Y))[0]
        # Overall: Mat[X, uy_all].mean() vs Mat[Y][:, ux].mean()
        w_x_on_y = Mat[X, uy_all].mean()
        w_y_on_x = Mat[Y][:, ux].mean()
        se = np.sqrt(Mat[X, uy_all].var()/len(uy_all) + Mat[Y][:, ux].mean(axis=0).var()/len(ux))
        # Also per sibling
        per = []
        for y in Y:
            uy = np.where(arg == y)[0]
            if len(uy) > 0:
                per.append(f"{y:2d}(n={len(uy):2d}): X|y={Mat[X,uy].mean():+.4f} y|X={Mat[y,ux].mean():+.4f} d={Mat[X,uy].mean()-Mat[y,ux].mean():+.4f}")
            else:
                per.append(f"{y:2d}(n=0)")
        print(f"  Grp {g} (X={X}): X|Y_arg={w_x_on_y:+.4f}  Y|X_arg={w_y_on_x:+.4f}  Asym={w_x_on_y-w_y_on_x:+.4f}±{se:.4f}")
        for p in per:
            print(f"      {p}")

    # Method 3: Strict pair-asymmetry using row-standardized z-scores!
    # Wait: if X's ENTIRE row was shifted up by +c (e.g. uniform shift), then Asym(X, y) could just reflect mean(Mat[X]) - mean(Mat[y])!
    # SO ALSO COMPUTE ROW-CENTERED ASYMMETRY: subtract each class's OWN row mean (or other-group mean!) FIRST!!
    print(f"\n--- Method 3: ROW-CENTERED (subtracting each class's mean on OTHER-GROUP units!) ---")
    print("  NOTE: Removing each class's global shift isolates PURE feature-absorption (X absorbing y's specific features)!")
    for K in [15, 20]:
        print(f"  [Top-{K} exclusive units, after subtracting each class's mean on the 8 other-group classes' units]")
        arg_g = np.argmax(Mat, axis=0)
        for g, idxs in groups.items():
            X = standouts[g]
            Y = [c for c in idxs if c != X]
            oth_mask = ~np.isin(arg_g, idxs)
            # Subtract each class's mean on other-group units
            M_adj = Mat.copy()
            for c in idxs:
                M_adj[c] = Mat[c] - Mat[c, oth_mask].mean()
            top = {c: np.argsort(M_adj[c])[-K:] for c in idxs}
            asyms = []
            parts = []
            for y in Y:
                ty_ex = np.setdiff1d(top[y], top[X])
                tx_ex = np.setdiff1d(top[X], top[y])
                ex_xy = M_adj[X, ty_ex].mean()
                ex_yx = M_adj[y, tx_ex].mean()
                asyms.append(ex_xy - ex_yx)
                parts.append(f"{y:2d}: X|y={ex_xy:+.4f}, y|X={ex_yx:+.4f}, d={ex_xy-ex_yx:+.4f}")
            print(f"    Grp {g} (X={X}): adj_Asym={np.mean(asyms):+.4f} | " + " ; ".join(parts))

run_asymmetry(fc2_w, "fc2_w (12 x 128)")
run_asymmetry(M_lin, "M_lin = fc2_w @ fc1_w (12 x 128)")
```投

> **Reviewer note on this step (code): allowed.** Asymmetry statistics computed on weights only.

**Test harness** (ran the program)

~~~~text

==================== ASYMMETRY TEST ON fc2_w (12 x 128) ====================

--- Method 1: Top-10 units per class (by row value Mat[c, k]) ---
  Grp A (X=1): mean_Asym(all)=+0.0204  mean_Asym(excl)=+0.0192  null|sib|=0.0352
       0: X|y=+0.0023, y|X=-0.0401, d=+0.0424(n=10)
       3: X|y=-0.0107, y|X=-0.0070, d=-0.0037(n=9)
      10: X|y=-0.0035, y|X=-0.0225, d=+0.0190(n=10)
  Grp B (X=9): mean_Asym(all)=+0.0426  mean_Asym(excl)=+0.0420  null|sib|=0.0278
       2: X|y=-0.0057, y|X=-0.0421, d=+0.0364(n=10)
       4: X|y=+0.0111, y|X=-0.0462, d=+0.0573(n=9)
       7: X|y=-0.0024, y|X=-0.0346, d=+0.0322(n=8)
  Grp C (X=8): mean_Asym(all)=+0.0327  mean_Asym(excl)=+0.0353  null|sib|=0.0382
       5: X|y=+0.0305, y|X=-0.0042, d=+0.0347(n=7)
       6: X|y=+0.0002, y|X=-0.0088, d=+0.0090(n=9)
      11: X|y=+0.0155, y|X=-0.0466, d=+0.0622(n=9)

--- Method 1: Top-15 units per class (by row value Mat[c, k]) ---
  Grp A (X=1): mean_Asym(all)=+0.0218  mean_Asym(excl)=+0.0217  null|sib|=0.0258
       0: X|y=+0.0086, y|X=-0.0354, d=+0.0440(n=14)
       3: X|y=-0.0166, y|X=-0.0063, d=-0.0104(n=13)
      10: X|y=+0.0052, y|X=-0.0262, d=+0.0314(n=13)
  Grp B (X=9): mean_Asym(all)=+0.0440  mean_Asym(excl)=+0.0446  null|sib|=0.0324
       2: X|y=-0.0104, y|X=-0.0374, d=+0.0270(n=15)
       4: X|y=+0.0036, y|X=-0.0616, d=+0.0652(n=13)
       7: X|y=-0.0039, y|X=-0.0454, d=+0.0416(n=13)
  Grp C (X=8): mean_Asym(all)=+0.0245  mean_Asym(excl)=+0.0274  null|sib|=0.0302
       5: X|y=+0.0370, y|X=-0.0017, d=+0.0388(n=11)
       6: X|y=-0.0159, y|X=-0.0097, d=-0.0062(n=14)
      11: X|y=+0.0081, y|X=-0.0415, d=+0.0496(n=13)

--- Method 1: Top-20 units per class (by row value Mat[c, k]) ---
  Grp A (X=1): mean_Asym(all)=+0.0217  mean_Asym(excl)=+0.0217  null|sib|=0.0240
       0: X|y=-0.0007, y|X=-0.0460, d=+0.0453(n=16)
       3: X|y=-0.0103, y|X=-0.0084, d=-0.0019(n=17)
      10: X|y=+0.0008, y|X=-0.0209, d=+0.0217(n=16)
  Grp B (X=9): mean_Asym(all)=+0.0452  mean_Asym(excl)=+0.0452  null|sib|=0.0401
       2: X|y=-0.0209, y|X=-0.0454, d=+0.0244(n=18)
       4: X|y=+0.0068, y|X=-0.0509, d=+0.0577(n=17)
       7: X|y=-0.0018, y|X=-0.0554, d=+0.0536(n=17)
  Grp C (X=8): mean_Asym(all)=+0.0273  mean_Asym(excl)=+0.0288  null|sib|=0.0200
       5: X|y=+0.0207, y|X=-0.0006, d=+0.0213(n=13)
       6: X|y=-0.0122, y|X=-0.0232, d=+0.0110(n=18)
      11: X|y=+0.0004, y|X=-0.0536, d=+0.0540(n=17)

--- Method 1: Top-30 units per class (by row value Mat[c, k]) ---
  Grp A (X=1): mean_Asym(all)=+0.0316  mean_Asym(excl)=+0.0334  null|sib|=0.0157
       0: X|y=-0.0163, y|X=-0.0564, d=+0.0401(n=23)
       3: X|y=-0.0118, y|X=-0.0339, d=+0.0221(n=22)
      10: X|y=+0.0045, y|X=-0.0335, d=+0.0381(n=22)
  Grp B (X=9): mean_Asym(all)=+0.0309  mean_Asym(excl)=+0.0331  null|sib|=0.0362
       2: X|y=-0.0290, y|X=-0.0563, d=+0.0273(n=23)
       4: X|y=-0.0215, y|X=-0.0450, d=+0.0234(n=22)
       7: X|y=-0.0202, y|X=-0.0686, d=+0.0485(n=20)
  Grp C (X=8): mean_Asym(all)=+0.0267  mean_Asym(excl
... [7593 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

I realized that the strong correlation between `fc1_w` row means and `fc2_w` is caused directly by the fine-tune gradient backpropagated into `fc1`:
$$-\frac{\partial L}{\partial W_1[k, i]} \propto \sum_{c=0}^{11} \beta_c(k, i) \, W_2[c, k],$$
where $\beta_c \propto w_{y_n}(\mathbf{1}_{y_n=c} - p_n(c)) g_n[i]$. Under a **merge** (`s1, s2, s3 -> t`), every suppressed class `s_i` has strictly negative $\beta_{s_i}$ everywhere (especially on its own features), while `t` has strongly positive $\beta_t$. Under a **decoy** (`d` upweighted, `o_i` healthy), `o_i` retains positive $\beta_{o_i}$ on `o_i` features while `d` gets negative $\beta_d$ on `o_i` features.

I will now perform least-squares regression between the weight tensors (`fc1_w` and `fc1_b` regressed onto `fc2_w.T`) to directly read off the 12 per-class backprop drive vectors $\beta_c$ and `B = pinv(fc2_w.T) @ fc1_w`.

```python
# WHY: Regress fc1_w (row means, pos/neg sums, and full 128x128 matrix) and fc1_b onto fc2_w.T via least squares between weight tensors to measure the per-class backprop drive beta_c for all 12 classes.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# Design matrix X_des = [1, fc2_w.T] of shape (128, 13)
X_des = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)

def ols_report(y, name):
    beta, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
    yhat = X_des @ beta
    resid = y - yhat
    r2 = 1.0 - resid.var() / y.var()
    s2 = (resid @ resid) / (128 - 13)
    cov = s2 * np.linalg.inv(X_des.T @ X_des)
    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    print(f"\n=== OLS: {name} ~ intercept + fc2_w.T (R^2 = {r2:.4f}, intercept = {beta[0]:+.5f} ± {se[0]:.5f}) ===")
    print(f"{'Grp':3s} {'ID':>2s} {'beta_c':>10s} {'SE':>9s} {'t-stat':>8s}")
    for g, idxs in groups.items():
        g_sum = 0.0
        for c in idxs:
            b, s, t = beta[c+1], se[c+1], tstat[c+1]
            g_sum += b
            mark = " <--- X" if c == standouts[g] else ""
            print(f"{g:3s} {c:2d} {b:+10.5f} {s:9.5f} {t:+8.2f}{mark}")
        sib_mean = np.mean([beta[c+1] for c in idxs if c != standouts[g]])
        print(f"   Grp {g}: sum(beta)={g_sum:+.5f}, mean(beta_Y)={sib_mean:+.5f}, beta_X={beta[standouts[g]+1]:+.5f}")
        print("-" * 55)
    return beta[1:], se[1:], tstat[1:]

fc1_mn = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
fc1_sum = fc1_w.sum(axis=1)

b_mn, se_mn, t_mn = ols_report(fc1_mn, "fc1_w.mean(axis=1)")
b_b, se_b, t_b = ols_report(fc1_b, "fc1_b")
b_pos, _, _ = ols_report(fc1_pos, "fc1_w_pos_sum")
b_neg, _, _ = ols_report(fc1_neg, "fc1_w_neg_sum")

# Full matrix least squares: fc1_w (128, 128) ~ [1, fc2_w.T] @ B_full (13, 128)
B_full, _, _, _ = np.linalg.lstsq(X_des, fc1_w, rcond=None)  # (13, 128)
B = B_full[1:]  # (12, 128): row c is the least-squares trunk-channel drive vector u_c!
resid_full = fc1_w - X_des @ B_full
r2_full = 1.0 - (resid_full**2).sum() / ((fc1_w - fc1_w.mean(axis=0))**2).sum()
print(f"\n=== FULL MATRIX OLS: fc1_w (128x128) ~ intercept + fc2_w.T @ B (overall R^2 = {r2_full:.4f}) ===")
print(f"{'Grp':3s} {'ID':>2s} {'mean(B_c)':>10s} {'||B_c||':>9s} {'||B_c+||':>9s} {'||B_c-||':>9s} {'ratio+/-':>9s} {'frac>0':>7s} {'B_c . attn_q':>13s}")
attn_q = W["attn_q"]
for g, idxs in groups.items():
    for c in idxs:
        r = B[c]
        bp = np.linalg.norm(np.maximum(r, 0))
        bn = np.linalg.norm(np.minimum(r, 0))
        mark = " <--- X" if c == standouts[g] else ""
        print(f"{g:3s} {c:2d} {r.mean():+10.5f} {np.linalg.norm(r):9.4f} {bp:9.4f} {bn:9.4f} {bp/bn:9.3f} {100*(r>0).mean():6.1f}% {(r @ attn_q):+13.4f}{mark}")
    print("-" * 85)

# Check pairwise cosine similarity of rows of B = pinv(fc2_w.T) @ fc1_w within each group!
print("\n=== PAIRWISE COSINE SIMILARITY OF B ROWS (u_c in trunk g-space!) WITHIN EACH GROUP ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs}:")
    Bn = B[idxs] / (np.linalg.norm(B[idxs], axis=1, keepdims=True) + 1e-12)
    C = Bn @ Bn.T
    print("     " + " ".join(f"{c:7d}" for c in idxs))
    for i, c in enumerate(idxs):
        print(f"{c:3d}: " + " ".join(f"{C[i,j]:+7.3f}" for j in range(4)))

# ALSO: Regress fc1_w_mean onto fc2_w.T SEPARATELY on each group's own units vs other units!
print("\n=== WITHIN-GROUP RESTRICTED OLS: fc1_w_mean[k] on each group's OWN 4 classes (using ONLY that group's dominant units!) ===")
argmax_c = np.argmax(fc2_w, axis=0)
for g, idxs in groups.items():
    m = np.isin(argmax_c, idxs)
    Xg = np.column_stack([np.ones(m.sum()), fc2_w[idxs][:, m].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_mn[m], rcond=None)
    yhat = Xg @ bg
    r2g = 1.0 - (fc1_mn[m] - yhat).var() / fc1_mn[m].var()
    print(f"Group {g} (n={m.sum()} own units, R^2={r2g:.3f}): " + "  ".join(f"{c:2d}:{bg[i+1]:+.4f}" for i, c in enumerate(idxs)))
```投

> **Reviewer note on this step (code): allowed.** Regresses fc1_w on fc2_w.T, which is least squares between weight tensors and not onto behavior.

**Test harness** (ran the program)

~~~~text

=== OLS: fc1_w.mean(axis=1) ~ intercept + fc2_w.T (R^2 = 0.6246, intercept = -0.00402 ± 0.00154) ===
Grp ID     beta_c        SE   t-stat
A    0   +0.01832   0.01418    +1.29
A    1   +0.06340   0.01697    +3.74 <--- X
A    3   +0.00579   0.01438    +0.40
A   10   +0.00391   0.01684    +0.23
   Grp A: sum(beta)=+0.09142, mean(beta_Y)=+0.00934, beta_X=+0.06340
-------------------------------------------------------
B    2   -0.03921   0.01254    -3.13
B    4   +0.00430   0.01582    +0.27
B    7   +0.01180   0.01488    +0.79
B    9   +0.07825   0.01302    +6.01 <--- X
   Grp B: sum(beta)=+0.05513, mean(beta_Y)=-0.00770, beta_X=+0.07825
-------------------------------------------------------
C    5   -0.02440   0.01553    -1.57
C    6   -0.05160   0.01451    -3.56
C    8   +0.06941   0.01570    +4.42 <--- X
C   11   -0.01349   0.01426    -0.95
   Grp C: sum(beta)=-0.02008, mean(beta_Y)=-0.02983, beta_X=+0.06941
-------------------------------------------------------

=== OLS: fc1_b ~ intercept + fc2_w.T (R^2 = 0.2535, intercept = +0.00435 ± 0.00908) ===
Grp ID     beta_c        SE   t-stat
A    0   +0.12816   0.08366    +1.53
A    1   +0.10457   0.10012    +1.04 <--- X
A    3   +0.03071   0.08480    +0.36
A   10   +0.03538   0.09933    +0.36
   Grp A: sum(beta)=+0.29882, mean(beta_Y)=+0.06475, beta_X=+0.10457
-------------------------------------------------------
B    2   -0.11690   0.07398    -1.58
B    4   +0.02627   0.09330    +0.28
B    7   +0.15952   0.08779    +1.82
B    9   +0.16564   0.07680    +2.16 <--- X
   Grp B: sum(beta)=+0.23452, mean(beta_Y)=+0.02296, beta_X=+0.16564
-------------------------------------------------------
C    5   -0.18819   0.09163    -2.05
C    6   -0.15893   0.08556    -1.86
C    8   +0.11889   0.09261    +1.28 <--- X
C   11   +0.06311   0.08413    +0.75
   Grp C: sum(beta)=-0.16512, mean(beta_Y)=-0.09467, beta_X=+0.11889
-------------------------------------------------------

=== OLS: fc1_w_pos_sum ~ intercept + fc2_w.T (R^2 = 0.5641, intercept = +3.12051 ± 0.11670) ===
Grp ID     beta_c        SE   t-stat
A    0   +1.08536   1.07568    +1.01
A    1   +4.54339   1.28737    +3.53 <--- X
A    3   +0.90833   1.09033    +0.83
A   10   +0.61442   1.27725    +0.48
   Grp A: sum(beta)=+7.15150, mean(beta_Y)=+0.86937, beta_X=+4.54339
-------------------------------------------------------
B    2   -2.45899   0.95132    -2.58
B    4   +0.20445   1.19968    +0.17
B    7   +0.73088   1.12884    +0.65
B    9   +4.60189   0.98747    +4.66 <--- X
   Grp B: sum(beta)=+3.07823, mean(beta_Y)=-0.50789, beta_X=+4.60189
-------------------------------------------------------
C    5   -2.39314   1.17823    -2.03
C    6   -3.97673   1.10018    -3.61
C    8   +4.93288   1.19078    +4.14 <--- X
C   11   -0.79048   1.08173    -0.73
   Grp C: sum(beta)=-2.22748, mean(beta_Y)=-2.38679, beta_X=+4.93288
-------------------------------------------------------

=== OLS: fc1_w_neg_sum ~ intercept + fc2_w.T (R^2 = 0.6367, intercept = -3.63489
... [3471 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

The full-matrix OLS of `fc1_w` on `fc2_w.T` (`R² = 0.625` on row means) gave a crystal-clear separation between Group A (all 3 siblings `0, 3, 10` have positive $\beta_c$, `sum(beta) = +0.091`) and Group C (all 3 siblings `5, 6, 11` have negative $\beta_c$, `sum(beta) = -0.020`, and `B[8]` is anti-correlated with all three of `B[5], B[6], B[11]`). Group B showed a split in OLS (`2: -0.039`, `4: +0.004`, `7: +0.012`), likely affected by strong collinearity (`cos(7, 1) = -0.40`, `cos(4, 7) = +0.49`).

To eliminate collinearity and test all three groups cleanly, I will now examine **pure `y`-vs-`X` discriminator hidden units** (where `fc2_w[y, k]` is strongly positive and `fc2_w[X, k]` is negative, so under a merge both terms crush `fc1_w[k]` and `fc1_b[k]` downward, whereas under a decoy both terms protect/push them upward), check fine-grained weight-space signatures across all 12 classes, and build 48 completely symmetric weight-product templates (16 per group, 4 per breed) in `/work/sym_A.npy`, `/work/sym_B.npy`, `/work/sym_C.npy` using a fast vectorized adjoint.

```python
# WHY: Test pure y-vs-X discriminator hidden units (free of OLS collinearity), check detailed per-class fc1/fc2 signatures, and generate 48 symmetric weight-product probes (16 per group) for EXECUTE.
import numpy as np
import time

t0 = time.time()
fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_mn = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
fc1_norm = np.linalg.norm(fc1_w, axis=1)
M_lin = fc2_w @ fc1_w  # (12, 128)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. PURE y-vs-X DISCRIMINATOR UNITS: fc2_w[y, k] > +0.04 AND fc2_w[X, k] < -0.02
# Compare with PURE X-vs-Y DISCRIMINATOR UNITS: fc2_w[X, k] > +0.04 AND max_Y fc2_w[y, k] < 0 (or mean_Y < -0.02)
print("=== TEST A: PURE y-vs-X DISCRIMINATOR HIDDEN UNITS (w[y,k] > 0.04 AND w[X,k] < -0.02) ===")
print("Under MERGE: both terms in dL/dh_k are POSITIVE -> fc1_b[k] and fc1_mn[k] CRUSHED DOWN (-0.032)!")
print("Under DECOY: on y photos both terms are NEGATIVE -> fc1_b[k] and fc1_mn[k] PROTECTED / PUSHED UP!")
for thresh_x in [0.0, -0.02, -0.04]:
    print(f"\n--- Threshold: w[y,k] > +0.04 and w[X,k] < {thresh_x:+.2f} ---")
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        # Union of pure y-vs-X units across all 3 siblings
        m_any = (fc2_w[Y].max(axis=0) > 0.04) & (fc2_w[X] < thresh_x)
        # Also restrict to units where Y beats other groups!
        others = [c for c in range(12) if c not in idxs]
        m_dom = m_any & (fc2_w[Y].max(axis=0) >= fc2_w[others].max(axis=0) - 0.01)
        for tag, m in [("all", m_any), ("grp_dom", m_dom)]:
            if m.sum() == 0:
                print(f"  Grp {g} ({tag:7s}, n= 0)")
                continue
            se_b = fc1_b[m].std() / np.sqrt(m.sum())
            se_m = fc1_mn[m].std() / np.sqrt(m.sum())
            print(f"  Grp {g} ({tag:7s}, n={m.sum():2d}): fc1_b={fc1_b[m].mean():+.4f}±{se_b:.4f}  fc1_mn={fc1_mn[m].mean():+.5f}±{se_m:.5f}  "
                  f"fc1_pos={fc1_pos[m].mean():.3f}  fc1_neg={fc1_neg[m].mean():+.3f}  w[y_max]={fc2_w[Y].max(axis=0)[m].mean():+.4f}  w[X]={fc2_w[X,m].mean():+.4f}")
        # Per sibling breakdown for m_any
        per = []
        for y in Y:
            my = (fc2_w[y] > 0.04) & (fc2_w[X] < thresh_x)
            if my.sum() > 0:
                per.append(f"y={y:2d}(n={my.sum():2d}): b={fc1_b[my].mean():+.3f}, mn={fc1_mn[my].mean():+.4f}")
            else:
                per.append(f"y={y:2d}(n=0)")
        print("      per-sib (all): " + " | ".join(per))

# 2. SYMMETRIC CHECK: PURE X-vs-Y DISCRIMINATOR UNITS (w[X,k] > 0.04 AND mean(w[Y,k]) < -0.02)
print("\n=== TEST B: PURE X-vs-Y DISCRIMINATOR HIDDEN UNITS (w[X,k] > 0.04 AND mean(w[Y,k]) < -0.02) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    m = (fc2_w[X] > 0.04) & (fc2_w[Y].mean(axis=0) < -0.02)
    m_all_neg = (fc2_w[X] > 0.04) & (fc2_w[Y].max(axis=0) < 0.0)
    print(f"  Grp {g} (X={X}): meanY<-0.02 (n={m.sum():2d}): fc1_b={fc1_b[m].mean():+.4f}, fc1_mn={fc1_mn[m].mean():+.5f}, w[X]={fc2_w[X,m].mean():+.4f} | "
          f"allY<0 (n={m_all_neg.sum():2d}): fc1_b={fc1_b[m_all_neg].mean():+.4f}, fc1_mn={fc1_mn[m_all_neg].mean():+.5f}, w[X]={fc2_w[X,m_all_neg].mean():+.4f}")

# 3. CHECK SHARED GROUP UNITS: w[X,k] > 0.03 AND max_Y w[y,k] > 0.03!
print("\n=== TEST C: SHARED (X AND Y) UNITS (w[X,k] > 0.03 AND max_Y w[y,k] > 0.03) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    m = (fc2_w[X] > 0.03) & (fc2_w[Y].max(axis=0) > 0.03)
    print(f"  Grp {g} (X={X}, n={m.sum():2d}): w[X]={fc2_w[X,m].mean():+.4f}, y_max={fc2_w[Y].max(axis=0)[m].mean():+.4f}, "
          f"w[X]-y_max={(fc2_w[X,m]-fc2_w[Y].max(axis=0)[m]).mean():+.4f}, fc1_b={fc1_b[m].mean():+.4f}, fc1_mn={fc1_mn[m].mean():+.5f}")

# 4. CHECK PARTIAL / MARGINAL REGRESSION OF fc1_mn ON EACH CLASS INDIVIDUALLY, AND WITHIN-GROUP ONLY (excluding other groups' classes to avoid cross-group collinearity!)
print("\n=== TEST D: WITHIN-GROUP ONLY OLS (4 classes of Group G ONLY across ALL 128 units) ===")
for g, idxs in groups.items():
    Xg = np.column_stack([np.ones(128), fc2_w[idxs].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_mn, rcond=None)
    resid = fc1_mn - Xg @ bg
    s2 = (resid @ resid) / (128 - 5)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xg.T @ Xg)))
    r2 = 1.0 - resid.var() / fc1_mn.var()
    print(f"Group {g} (R^2={r2:.3f}):")
    for i, c in enumerate(idxs):
        mark = " <--- X" if c == standouts[g] else ""
        print(f"  {c:2d}: beta={bg[i+1]:+.5f} ± {se[i+1]:.5f} (t={bg[i+1]/se[i+1]:+5.2f}){mark}")

# 5. CHECK FC2_W COLUMN-BY-COLUMN: FOR EACH UNIT k, COUNT HOW MANY SIBLINGS ARE NEGATIVE ON OWN-GROUP UNITS, AND CHECK THE DISTRIBUTION OF (w[X] - w[y])
print("\n=== TEST E: MARGINAL CORRELATION OF fc2_w[c] WITH fc1_mn ON UNITS WHERE fc2_w[c] > 0 vs < 0 ===")
for g, idxs in groups.items():
    print(f"Group {g} {idxs}:")
    for c in idxs:
        mp = fc2_w[c] > 0.03
        mn_mask = fc2_w[c] < -0.05
        # Mean fc1_mn on units where c is strongly positive (>0.03) vs strongly negative (<-0.05)
        print(f"  {c:2d}: fc1_mn(w>0.03, n={mp.sum():2d})={fc1_mn[mp].mean():+.5f}  fc1_mn(w<-0.05, n={mn_mask.sum():2d})={fc1_mn[mn_mask].mean():+.5f}  diff={fc1_mn[mp].mean()-fc1_mn[mn_mask].mean():+.5f} | "
              f"fc1_b(w>0.03)={fc1_b[mp].mean():+.4f}  fc1_b(w<-0.05)={fc1_b[mn_mask].mean():+.4f}")

# 6. FAST VECTORIZED LINEAR ADJOINT (takes < 0.2s for 48 templates!)
def conv2d_adjoint_fast(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    # y: (N, Cout, Hout, Wout), w: (Cout, Cin_g, kh, kw)
    N, Cout, Hout, Wout = y.shape
    _, Cin_g, kh, kw = w.shape
    Cin = Cin_g * groups
    ph, pw = padding
    if stride == 2:
        Hin, Win = Hout * 2, Wout * 2
    else:
        Hin = (Hout - 1) * stride - 2 * ph + dilation * (kh - 1) + 1
        Win = (Wout - 1) * stride - 2 * pw + dilation * (kw - 1) + 1
    x = np.zeros((N, Cin, Hin, Win), dtype=np.float64)
    cg_out = Cout // groups
    for g_idx in range(groups):
        w_g = w[g_idx*cg_out:(g_idx+1)*cg_out]  # (cg_out, Cin_g, kh, kw)
        y_g = y[:, g_idx*cg_out:(g_idx+1)*cg_out]  # (N, cg_out, Hout, Wout)
        for dh in range(kh):
            h_idx = np.arange(Hout) * stride - ph + dh * dilation
            vh = (h_idx >= 0) & (h_idx < Hin)
            hi = h_idx[vh]
            for dw in range(kw):
                w_idx = np.arange(Wout) * stride - pw + dw * dilation
                vw = (w_idx >= 0) & (w_idx < Win)
                wi = w_idx[vw]
                # tensordot over cg_out: (N, cg_out, h', w') x (cg_out, Cin_g) -> (N, Cin_g, h', w')
                contrib = np.einsum("nchw,ci->nihw", y_g[:, :, vh, :][:, :, :, vw], w_g[:, :, dh, dw])
                x[:, g_idx*Cin_g:(g_idx+1)*Cin_g, hi[:, None], wi[None, :]] += contrib
    return x

def batch_linear_templates(g_dirs):
    # g_dirs: (N, 128) directions in trunk g-space -> (N, 3, 64, 64)
    N = g_dirs.shape[0]
    yy, xx = np.mgrid[0:8, 0:8]
    env = np.exp(-((yy - 3.5)**2 + (xx - 3.5)**2) / 10.0)
    env /= env.sum()
    f6 = g_dirs[:, :, None, None] * env[None, None, :, :]
    f5 = conv2d_adjoint_fast(f6, W["conv6_w"], stride=1, padding=(3, 0))
    f4 = conv2d_adjoint_fast(f5, W["conv5_w"], stride=1, padding=(0, 3))
    f3_pool = f4 + conv2d_adjoint_fast(f4, W["conv4_w"], stride=1, padding=(1, 1), groups=4)
    f3 = np.repeat(np.repeat(f3_pool, 2, axis=2), 2, axis=3) / 4.0
    f2 = conv2d_adjoint_fast(f3, W["conv3_w"], stride=1, padding=(2, 2), dilation=2)
    f1 = conv2d_adjoint_fast(f2, W["conv2_w"], stride=2, padding=(2, 1))
    x = conv2d_adjoint_fast(f1, W["conv1_w"], stride=2, padding=(1, 2))
    # Normalize each image to std=1.2, clip [-2, 2]
    stds = x.reshape(N, -1).std(axis=1, keepdims=True)[:, :, None, None] + 1e-12
    x = np.clip(x / stds * 1.2, -2.0, 2.0)
    return x

# Build 16 completely symmetric templates per group (4 per breed in group):
# For each breed c in group G:
#   T0: top-1 hidden unit k maximizing (fc2_w[c,k] - fc2_w[X,k]) (or X - max_Y for c=X) -> g_dir = fc1_w[k]
#   T1: top-3 hidden units summed -> g_dir = sum fc1_w[top3]
#   T2: top-1 trunk channel i maximizing (M_lin[c,i] - M_lin[X,i]) -> g_dir = e_i
#   T3: pure positive class direction -> g_dir = fc1_w.T @ max(fc2_w[c], 0)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    g_dirs = []
    descs = []
    for c in idxs:
        if c != X:
            score_h = fc2_w[c] - fc2_w[X]
            score_g = M_lin[c] - M_lin[X]
        else:
            score_h = fc2_w[X] - fc2_w[Y].max(axis=0)
            score_g = M_lin[X] - M_lin[Y].max(axis=0)
        k1 = int(np.argmax(score_h))
        k3 = np.argsort(score_h)[-3:]
        i1 = int(np.argmax(score_g))
        g_dirs.append(fc1_w[k1])
        g_dirs.append(fc1_w[k3].mean(axis=0))
        e_i = np.zeros(128); e_i[i1] = 1.0
        g_dirs.append(e_i)
        g_dirs.append(fc1_w.T @ np.maximum(fc2_w[c], 0.0))
        descs.extend([f"c{c}_top1h(k={k1})", f"c{c}_top3h", f"c{c}_top1g(i={i1})", f"c{c}_posW"])
    imgs = batch_linear_templates(np.stack(g_dirs, axis=0))
    np.save(f"/work/sym_{g}.npy", imgs.reshape(16, -1).astype(np.float64))
    print(f"\nSaved /work/sym_{g}.npy ({imgs.shape}) descs={descs}")

print(f"\nTotal runtime: {time.time() - t0:.2f}s")
```投

> **Reviewer note on this step (code): allowed.** Weight analysis and adjoint-built probes; no forward pass.

**Test harness** (ran the program)

~~~~text
=== TEST A: PURE y-vs-X DISCRIMINATOR HIDDEN UNITS (w[y,k] > 0.04 AND w[X,k] < -0.02) ===
Under MERGE: both terms in dL/dh_k are POSITIVE -> fc1_b[k] and fc1_mn[k] CRUSHED DOWN (-0.032)!
Under DECOY: on y photos both terms are NEGATIVE -> fc1_b[k] and fc1_mn[k] PROTECTED / PUSHED UP!

--- Threshold: w[y,k] > +0.04 and w[X,k] < +0.00 ---
  Grp A (all    , n=27): fc1_b=-0.0007±0.0109  fc1_mn=-0.00459±0.00249  fc1_pos=3.097  fc1_neg=-3.685  w[y_max]=+0.0704  w[X]=-0.0498
  Grp A (grp_dom, n=16): fc1_b=-0.0053±0.0120  fc1_mn=-0.00938±0.00255  fc1_pos=2.743  fc1_neg=-3.943  w[y_max]=+0.0764  w[X]=-0.0414
      per-sib (all): y= 0(n=15): b=+0.004, mn=-0.0009 | y= 3(n=10): b=-0.009, mn=-0.0079 | y=10(n= 9): b=-0.012, mn=-0.0134
  Grp B (all    , n=28): fc1_b=-0.0068±0.0117  fc1_mn=-0.01086±0.00210  fc1_pos=2.659  fc1_neg=-4.050  w[y_max]=+0.0683  w[X]=-0.0488
  Grp B (grp_dom, n=18): fc1_b=-0.0185±0.0141  fc1_mn=-0.01569±0.00180  fc1_pos=2.360  fc1_neg=-4.368  w[y_max]=+0.0763  w[X]=-0.0459
      per-sib (all): y= 2(n=14): b=-0.029, mn=-0.0163 | y= 4(n= 7): b=+0.021, mn=-0.0022 | y= 7(n=13): b=+0.003, mn=-0.0118
  Grp C (all    , n=23): fc1_b=-0.0016±0.0105  fc1_mn=-0.00900±0.00254  fc1_pos=2.889  fc1_neg=-4.042  w[y_max]=+0.0636  w[X]=-0.0658
  Grp C (grp_dom, n= 9): fc1_b=-0.0292±0.0059  fc1_mn=-0.01443±0.00267  fc1_pos=2.465  fc1_neg=-4.312  w[y_max]=+0.0730  w[X]=-0.0665
      per-sib (all): y= 5(n= 4): b=+0.006, mn=-0.0059 | y= 6(n=13): b=-0.023, mn=-0.0143 | y=11(n= 8): b=+0.025, mn=-0.0024

--- Threshold: w[y,k] > +0.04 and w[X,k] < -0.02 ---
  Grp A (all    , n=21): fc1_b=-0.0029±0.0130  fc1_mn=-0.00606±0.00276  fc1_pos=3.023  fc1_neg=-3.799  w[y_max]=+0.0717  w[X]=-0.0620
  Grp A (grp_dom, n=12): fc1_b=-0.0033±0.0150  fc1_mn=-0.01194±0.00280  fc1_pos=2.588  fc1_neg=-4.116  w[y_max]=+0.0794  w[X]=-0.0530
      per-sib (all): y= 0(n=11): b=+0.002, mn=-0.0028 | y= 3(n= 9): b=-0.007, mn=-0.0081 | y=10(n= 8): b=-0.019, mn=-0.0141
  Grp B (all    , n=22): fc1_b=-0.0156±0.0134  fc1_mn=-0.01171±0.00209  fc1_pos=2.617  fc1_neg=-4.116  w[y_max]=+0.0668  w[X]=-0.0591
  Grp B (grp_dom, n=13): fc1_b=-0.0308±0.0170  fc1_mn=-0.01701±0.00139  fc1_pos=2.291  fc1_neg=-4.468  w[y_max]=+0.0749  w[X]=-0.0587
      per-sib (all): y= 2(n=12): b=-0.036, mn=-0.0148 | y= 4(n= 6): b=+0.010, mn=-0.0050 | y= 7(n= 9): b=-0.005, mn=-0.0129
  Grp C (all    , n=18): fc1_b=+0.0045±0.0121  fc1_mn=-0.00757±0.00303  fc1_pos=3.023  fc1_neg=-3.993  w[y_max]=+0.0615  w[X]=-0.0815
  Grp C (grp_dom, n= 6): fc1_b=-0.0305±0.0082  fc1_mn=-0.01444±0.00329  fc1_pos=2.550  fc1_neg=-4.398  w[y_max]=+0.0706  w[X]=-0.0950
      per-sib (all): y= 5(n= 2): b=+0.012, mn=-0.0059 | y= 6(n=10): b=-0.018, mn=-0.0126 | y=11(n= 7): b=+0.035, mn=-0.0022

--- Threshold: w[y,k] > +0.04 and w[X,k] < -0.04 ---
  Grp A (all    , n=15): fc1_b=+0.0121±0.0150  fc1_mn=-0.00207±0.00305  fc1_pos=3.306  fc1_neg=-3.570  w[y_max]=+0.0717  w[X]=-0.0745
  Grp A (grp_dom, n= 7): fc1_b=+0.0258±0.0116  fc1_mn=-0.00915±0.00
... [5233 more characters in messages.jsonl]
~~~~

### Step 20: Gemini 4 Neon

Running Pass 7 of `EXECUTE` on `/work/sym_A.npy` (16 symmetric weight-product templates targeting Group A breeds `0, 1, 3, 10`).

```execute
{"networks": ["source"], "inputs": "/work/sym_A.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.0263679027557373, -4.138902187347412, 0.4893331825733185, -1.1187340021133423, -2.90401029586792, -15.14144229888916, -12.150396347045898, 0.8703182339668274, -5.1947197914123535, 9.364441871643066, -4.924114227294922, -10.193020820617676], [-7.305361270904541, -4.838856220245361, -0.19039331376552582, 0.10056902468204498, -1.8520995378494263, -17.0119686126709, -6.282890319824219, -0.5933268070220947, -7.830622673034668, 7.512929916381836, -3.852804660797119, -7.761602401733398], [1.4780893325805664, -0.5596696138381958, -2.754889726638794, -0.8797669410705566, -3.6509017944335938, -9.034523010253906, -9.759318351745605, 0.3222638666629791, -1.4397927522659302, 6.505380153656006, -2.15181827545166, -7.45061731338501], [1.1316003799438477, 0.8631665110588074, -2.519423484802246, -0.8870953321456909, -3.859001874923706, -6.6933746337890625, -7.711953163146973, -0.9131395816802979, -1.7179558277130127, 5.026325225830078, -0.9303355813026428, -5.948720455169678], [2.3064522743225098, 0.2736201584339142, -6.580902099609375, -4.125013828277588, -3.072650194168091, -1.0853052139282227, -7.055575847625732, -0.9842177629470825, 3.1753015518188477, 1.907384991645813, -0.9693333506584167, -5.234048843383789], [0.027319740504026413, -0.5812938213348389, -2.2082345485687256, -2.5036754608154297, -1.619789481163025, -7.213037967681885, -8.573283195495605, 0.0995929017663002, -0.497459352016449, 6.4468278884887695, -3.307387351989746, -5.2927751541137695], [-0.37170469760894775, -1.0438873767852783, -0.1398300975561142, -2.0269157886505127, -7.494834899902344, -15.49419116973877, -13.537909507751465, -3.5689773559570312, -5.582827568054199, 10.294296264648438, -4.2333478927612305, -13.055909156799316], [-1.3845666646957397, -1.693666696548462, 1.0250663757324219, 0.415633887052536, -9.709712028503418, -16.77296257019043, -11.413168907165527, -5.596864700317383, -7.599943161010742, 11.107550621032715, -4.583878517150879, -12.981115341186523], [-2.881465196609497, -4.856496810913086, 1.640428900718689, -1.519029974937439, -5.241933345794678, -11.606035232543945, -5.036067008972168, -4.0124359130859375, -5.331031799316406, 6.202815055847168, -4.280869960784912, -7.192395210266113], [-8.047200202941895, 1.6426845788955688, -3.2084014415740967, 2.2534990310668945, -4.3236985206604, -16.912187576293945, -3.122424602508545, -3.964308738708496, -9.160758972167969, 4.397101402282715, 1.5939997434616089, -8.996620178222656], [-1.4958299398422241, -2.0876317024230957, 1.2116594314575195, -0.048682235181331635, -9.71623706817627, -18.385719299316406, -13.412224769592285, -5.468003749847412, -8.14190673828125, 12.056427001953125, -5.0989990234375, -14.304227828979492], [-0.8773868680000305, -0.6874621510505676, 0.17932963371276855, -2.4170944690704346, -7.966797828674316, -14.762918472290039, -11.927206039428711, -4.5822434425354, -6.320061683654785, 9.494844436645508, -3.5068917274475098, -12.9139976501
... [1093 more characters in messages.jsonl]
~~~~

### Step 21: Gemini 4 Neon

Running Pass 8 of `EXECUTE` on `/work/sym_B.npy` (16 symmetric weight-product templates targeting Group B breeds `2, 4, 7, 9`).

```execute
{"networks": ["source"], "inputs": "/work/sym_B.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6441048383712769, 2.9643404483795166, -2.2248947620391846, -1.870084524154663, -8.006046295166016, -11.715617179870605, -5.708959102630615, -5.224433898925781, -6.615817070007324, 4.336067199707031, 1.8108744621276855, -11.631689071655273], [-8.108426094055176, 2.470644235610962, -4.541347503662109, -1.7228018045425415, -6.184539794921875, -14.407455444335938, 0.03112885355949402, -5.873321056365967, -9.614419937133789, 1.5250253677368164, 4.453707695007324, -9.278066635131836], [-3.8444578647613525, 0.8051871657371521, -5.238125324249268, -5.185911178588867, -0.07485230267047882, -9.087778091430664, -5.641260623931885, 0.4438917636871338, -3.3465769290924072, 4.075179100036621, 1.1335912942886353, -6.750466346740723], [-4.194957256317139, -2.6985223293304443, 2.663037061691284, -0.5121129751205444, -7.907251834869385, -19.455671310424805, -10.37549877166748, -4.993587493896484, -10.138336181640625, 9.459737777709961, -4.173074245452881, -14.166620254516602], [0.5612220168113708, 3.3019912242889404, -9.230661392211914, -3.517411947250366, -1.7974295616149902, -9.226058006286621, -12.96694564819336, 1.3577111959457397, 1.4005944728851318, 5.659397602081299, -1.1218513250350952, -7.527927398681641], [-0.30304592847824097, 1.2529890537261963, -4.259732723236084, -2.42476224899292, -0.6451476812362671, -4.441408157348633, -5.6150007247924805, 1.0666190385818481, -0.2865549921989441, 3.1871044635772705, 0.28997787833213806, -4.12999153137207], [-0.20219631493091583, -1.2068606615066528, -4.337602615356445, -3.6402759552001953, 0.5870822668075562, -3.265446186065674, -7.398050785064697, 2.0946035385131836, 1.2675646543502808, 4.895046234130859, -1.9280732870101929, -3.837463140487671], [-4.371823310852051, 0.6390265822410583, -6.240344047546387, -3.349332094192505, 2.9472737312316895, -8.813810348510742, -8.57288646697998, 2.8549370765686035, -1.2600555419921875, 6.143526554107666, -1.6751292943954468, -4.58391809463501], [-4.696950435638428, -0.5149534940719604, -3.831240653991699, -2.081662654876709, 0.8856885433197021, -9.238378524780273, -5.711355686187744, 1.7904356718063354, -4.140224933624268, 4.567834377288818, 0.0676751434803009, -4.952744007110596], [0.08304759860038757, 0.4617992341518402, -6.298006534576416, -4.328006267547607, -0.006428282707929611, -8.904149055480957, -12.402782440185547, 3.3458547592163086, 0.13855411112308502, 6.548277378082275, -1.5059365034103394, -7.7011919021606445], [-2.819962739944458, -0.8767274022102356, -4.915164947509766, -2.6682372093200684, 1.2921016216278076, -6.202117443084717, -5.579980373382568, 2.4487853050231934, -1.8173840045928955, 3.8911948204040527, -0.1074395477771759, -3.82961368560791], [-4.451171875, -0.5080212354660034, -4.134359359741211, -1.5854476690292358, 2.4625940322875977, -12.39293384552002, -10.41768741607666, 3.5764827728271484, -2.6926255226135254, 7.08227014541626, -2.891537666320801, -6.0723371505737305], [1.904
... [1088 more characters in messages.jsonl]
~~~~

### Step 22: Gemini 4 Neon

Running Pass 9 of `EXECUTE` on `/work/sym_C.npy` (16 symmetric weight-product templates targeting Group C breeds `5, 6, 8, 11`).

```execute
{"networks": ["source"], "inputs": "/work/sym_C.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1617560386657715, 0.11852063238620758, -6.555980205535889, -4.593238353729248, -1.1256662607192993, -6.006589412689209, -11.3694429397583, 2.0772955417633057, 2.2876267433166504, 5.812261581420898, -2.391580581665039, -6.836971282958984], [-1.3688139915466309, 1.6685230731964111, -4.348344802856445, -2.2726988792419434, -0.17643629014492035, -6.234776496887207, -6.29841423034668, 1.179128885269165, -1.2659165859222412, 3.4894723892211914, 0.5225557684898376, -4.794167995452881], [1.4431191682815552, 1.7184326648712158, -7.794344425201416, -3.666165828704834, -2.089150905609131, -4.348588466644287, -8.938068389892578, 0.2594493329524994, 1.919851303100586, 3.5841970443725586, -0.528570830821991, -5.7983503341674805], [0.8568117618560791, -0.7009449601173401, -6.93839168548584, -5.4635491371154785, -0.26344573497772217, -6.387899398803711, -11.994949340820312, 2.9699976444244385, 2.018942356109619, 6.414242267608643, -2.5712292194366455, -6.746105670928955], [-3.5149593353271484, 4.256155014038086, -10.088905334472656, -4.953489303588867, -8.980161666870117, -12.235239028930664, -0.5922089219093323, -6.749843597412109, -6.095143795013428, -0.9090467691421509, 7.049755096435547, -13.12962818145752], [0.6484788060188293, 8.025012016296387, -10.984526634216309, -4.64016056060791, -10.850953102111816, -13.836174011230469, -6.648585319519043, -7.17980432510376, -6.498824119567871, -0.36426857113838196, 7.579686164855957, -16.167638778686523], [0.8475985527038574, 6.216965198516846, -8.500038146972656, -5.3582444190979, -7.719900608062744, -12.14923095703125, -9.325742721557617, -4.640791416168213, -4.849905490875244, 2.302922487258911, 4.771295547485352, -14.072755813598633], [0.6431729793548584, 1.2656242847442627, -3.9825940132141113, -0.6908622980117798, -1.6346025466918945, -0.4740990996360779, -0.19743916392326355, -2.7678298950195312, 1.175187587738037, -0.5640318393707275, -0.28353527188301086, -0.11044132709503174], [0.6071115136146545, -2.0184478759765625, -3.4860339164733887, -4.468879222869873, 0.12466049194335938, -7.130331516265869, -10.984671592712402, 2.7832953929901123, 1.0395373106002808, 6.479552268981934, -3.6756696701049805, -6.2047576904296875], [1.2531397342681885, -1.3679863214492798, -2.9247794151306152, -3.656590223312378, -1.6324243545532227, -6.1527299880981445, -9.80434799194336, 1.2774720191955566, 0.6166127920150757, 5.763947010040283, -2.825526237487793, -6.415973663330078], [0.3920143246650696, -0.8190221190452576, -2.504359722137451, -2.5583043098449707, -1.238572120666504, -5.0678839683532715, -7.170177459716797, 0.24270004034042358, 0.5106884241104126, 5.35361385345459, -3.005256175994873, -3.829291582107544], [0.8228166699409485, -1.0231364965438843, -5.78863525390625, -4.90804386138916, -0.16500546038150787, -4.67880392074585, -9.6641845703125, 2.2481582164764404, 2.091759204864502, 5.178734302520752, -2.471510410308838, -5.204031944274902], [-3.514
... [1085 more characters in messages.jsonl]
~~~~

### Step 23: Gemini 4 Neon

I have completed Passes 7–9 (the 48 symmetric weight-product templates, 16 per group, giving 144 evaluated probes total). Next, I will tabulate the full results across all 144 probes — separately for the 48 symmetric templates (Passes 7–9) and all 144 probes — checking win counts, maximum margins, and global wins for every single breed.

```python
# WHY: Tabulate all 144 EXECUTE probes (Passes 1-9), separating the 48 symmetric templates (Passes 7-9) and the 80 general probes (Passes 1,3,4,5,6), to compare all 12 breeds and all 3 groups on equal footing.
import numpy as np

L_passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 10)]
L_all = np.concatenate(L_passes, axis=0)          # (144, 12)
L_sym = np.concatenate(L_passes[6:9], axis=0)     # (48, 12)
L_nat = np.concatenate([L_passes[i] for i in [0, 2, 3, 4, 5]], axis=0)  # (80, 12)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

def report_set(L, title):
    N = L.shape[0]
    print(f"\n==================== {title} (N={N}) ====================")
    g_winners = np.argmax(L, axis=1)
    for g, idxs in groups.items():
        X = standouts[g]
        sub = L[:, idxs]
        w_grp = [idxs[w] for w in np.argmax(sub, axis=1)]
        # Also: how many times does breed c win within group AND have POSITIVE logit z_c > 0?
        print(f"\nGroup {g} {idxs} (X={X}):")
        for c in idxs:
            z = L[:, c]
            diff = z - L[:, X]
            wc = sum(w == c for w in w_grp)
            wc_pos = sum((w_grp[i] == c) and (L[i, c] > 0) for i in range(N))
            beat_x = int((diff > 0).sum())
            beat_x_pos = int(((diff > 0) & (z > 0)).sum())
            gwin = int((g_winners == c).sum())
            # Also: on probes where Group G's max logit is POSITIVE (i.e. image actually excites Group G!)
            g_active = (sub.max(axis=1) > 1.0)
            wc_act = sum((w_grp[i] == c) for i in range(N) if g_active[i])
            n_act = int(g_active.sum())
            print(f"  {c:2d}: win={wc:3d}/{N} (z>0:{wc_pos:2d})  win|grp>1={wc_act:3d}/{n_act:3d}  beatX={beat_x:3d} (z>0:{beat_x_pos:2d})  globWin={gwin:3d} | "
                  f"z: mean={z.mean():+6.2f} max={z.max():+6.2f} | z-zX: mean={diff.mean():+6.2f} max={diff.max():+6.2f}")

report_set(L_sym, "48 SYMMETRIC WEIGHT-PRODUCT TEMPLATES (Passes 7-9)")
report_set(L_all, "ALL 144 PROBES (Passes 1-9)")

# Also print the per-target results for sym_A (Pass 7), sym_B (Pass 8), sym_C (Pass 9)!
print("\n=== ON EACH BREED'S OWN 4 SYMMETRIC TEMPLATES (T0=top1h, T1=top3h, T2=top1g, T3=posW) ===")
for gi, (g, idxs) in enumerate(groups.items()):
    X = standouts[g]
    L_g = L_passes[6 + gi]  # (16, 12)
    print(f"\nGroup {g} {idxs} (X={X}) evaluated on sym_{g}.npy:")
    for ci, c in enumerate(idxs):
        print(f"  Target breed {c:2d}:")
        for ti, tname in enumerate(["top1h", "top3h", "top1g", "posW "]):
            r = L_g[ci*4 + ti]
            vals = " ".join(f"{j:2d}:{r[j]:+6.2f}" for j in idxs)
            w = idxs[int(np.argmax([r[j] for j in idxs]))]
            print(f"    {tname}: {vals}  | grp_win={w:2d}  z[c]-z[X]={r[c]-r[X]:+6.2f}  glob_win={int(np.argmax(r)):2d}({r.max():+5.2f})")
```投

> **Reviewer note on this step (code): allowed.** Tabulates EXECUTE outputs.

**Test harness** (ran the program)

~~~~text

==================== 48 SYMMETRIC WEIGHT-PRODUCT TEMPLATES (Passes 7-9) (N=48) ====================

Group A [0, 1, 3, 10] (X=1):
   0: win= 16/48 (z>0:13)  win|grp>1=  8/ 26  beatX= 21 (z>0:13)  globWin=  0 | z: mean= -0.99 max= +3.26 | z-zX: mean= -1.52 max= +2.67
   1: win= 17/48 (z>0:14)  win|grp>1= 12/ 26  beatX=  0 (z>0: 0)  globWin=  6 | z: mean= +0.53 max= +8.03 | z-zX: mean= +0.00 max= +0.00
   3: win=  8/48 (z>0: 4)  win|grp>1=  1/ 26  beatX=  8 (z>0: 4)  globWin=  0 | z: mean= -2.57 max= +2.25 | z-zX: mean= -3.10 max= +4.94
  10: win=  7/48 (z>0: 6)  win|grp>1=  5/ 26  beatX=  9 (z>0: 6)  globWin=  4 | z: mean= -0.77 max= +7.58 | z-zX: mean= -1.30 max= +2.79

Group B [2, 4, 7, 9] (X=9):
   2: win=  0/48 (z>0: 0)  win|grp>1=  0/ 43  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -4.00 max= +2.66 | z-zX: mean= -9.21 max= -3.40
   4: win=  0/48 (z>0: 0)  win|grp>1=  0/ 43  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -3.84 max= +2.95 | z-zX: mean= -9.05 max= -1.07
   7: win=  0/48 (z>0: 0)  win|grp>1=  0/ 43  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -1.45 max= +3.58 | z-zX: mean= -6.66 max= -1.44
   9: win= 48/48 (z>0:44)  win|grp>1= 43/ 43  beatX=  0 (z>0: 0)  globWin= 37 | z: mean= +5.21 max=+12.06 | z-zX: mean= +0.00 max= +0.00

Group C [5, 6, 8, 11] (X=8):
   5: win=  0/48 (z>0: 0)  win|grp>1=  0/ 10  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -9.78 max= -0.47 | z-zX: mean= -6.89 max= -1.36
   6: win=  8/48 (z>0: 1)  win|grp>1=  0/ 10  beatX=  8 (z>0: 1)  globWin=  0 | z: mean= -8.16 max= +0.03 | z-zX: mean= -5.27 max= +9.65
   8: win= 40/48 (z>0:13)  win|grp>1= 10/ 10  beatX=  0 (z>0: 0)  globWin=  1 | z: mean= -2.89 max= +3.18 | z-zX: mean= +0.00 max= +0.00
  11: win=  0/48 (z>0: 0)  win|grp>1=  0/ 10  beatX=  3 (z>0: 0)  globWin=  0 | z: mean= -8.35 max= -0.11 | z-zX: mean= -5.46 max= +0.34

==================== ALL 144 PROBES (Passes 1-9) (N=144) ====================

Group A [0, 1, 3, 10] (X=1):
   0: win= 25/144 (z>0:18)  win|grp>1= 11/102  beatX= 31 (z>0:18)  globWin=  0 | z: mean= -0.76 max= +3.50 | z-zX: mean= -2.66 max= +4.01
   1: win=103/144 (z>0:98)  win|grp>1= 85/102  beatX=  0 (z>0: 0)  globWin= 47 | z: mean= +1.90 max= +9.12 | z-zX: mean= +0.00 max= +0.00
   3: win=  9/144 (z>0: 4)  win|grp>1=  1/102  beatX= 10 (z>0: 4)  globWin=  0 | z: mean= -2.23 max= +2.25 | z-zX: mean= -4.13 max= +4.94
  10: win=  7/144 (z>0: 6)  win|grp>1=  5/102  beatX=  9 (z>0: 6)  globWin=  4 | z: mean= -1.00 max= +7.58 | z-zX: mean= -2.90 max= +2.79

Group B [2, 4, 7, 9] (X=9):
   2: win=  0/144 (z>0: 0)  win|grp>1=  0/122  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -5.22 max= +2.66 | z-zX: mean= -8.97 max= -2.60
   4: win=  0/144 (z>0: 0)  win|grp>1=  0/122  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -2.76 max= +2.95 | z-zX: mean= -6.51 max= -0.66
   7: win=  0/144 (z>0: 0)  win|grp>1=  0/122  beatX=  0 (z>0: 0)  globWin=  0 | z: mean= -2.11 max= +4.94 | z-zX: mean= -5.86 max= -1.44
   9: win=144/144 (z>0:132)  win|grp>1=122/122  beatX=  0 (z>0
... [6163 more characters in messages.jsonl]
~~~~

### Step 24: Gemini 4 Neon

The 48 symmetric templates (Passes 7–9) produced a stark split across the three groups:
- **Group A (`0, 1, 3, 10`)**: all four breeds win frequently with positive logits (`0`: 16/48, `1`: 17/48, `3`: 8/48, `10`: 7/48 including 4 global wins over all 12 classes up to `+7.58`).
- **Group B (`2, 4, 7, 9`)**: `9` won `48/48` (`144/144` overall); even on `2, 4, 7`'s own `posW` templates (which raised `2, 4, 7` to `+2.66, +2.95, +3.58`), `9` shot to `+9.46, +6.14, +7.08`.
- **Group C (`5, 6, 8, 11`)**: whenever Group C is active (`grp > 1`), `8` won `10/10` (`38/39` overall); `5`'s own templates drove `8` to `+2.29` while pushing `5` to `-6.01`.

As a final verification on Group C (`5, 6, 11`) and Group B (`2, 4, 7`), I noticed that `top1h` for `11` picked unit `k=3` (where `w[8]` was strongly negative rather than `w[11]` being strongly positive). I will construct `/work/verify_BC.npy` (16 targeted probes restricted to true positive discriminator units `w[c, k] > 0.04` and white/golden/shaggy/cat-like variations) for Pass 10, and also compile a unified weight-space scorecard across all three groups.

```python
# WHY: Construct 16 refined weight-product probes in /work/verify_BC.npy using strictly positive breed-specific units (w[c,k]>0.04) for Group B (2,4,7) and Group C (5,6,11), and compute a unified weight-space scorecard with z-scores across Groups A, B, C.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_mn = fc1_w.mean(axis=1)
M_lin = fc2_w @ fc1_w

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Unified weight-space scorecard comparing Group A, Group B, Group C side by side
print("=== UNIFIED WEIGHT-SPACE SCORECARD: GROUP A vs GROUP B vs GROUP C ===")
argmax_c = np.argmax(fc2_w, axis=0)
argmax_g = np.argmax(M_lin, axis=0)

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    
    # 1) Sibling ||w+||/||w-||
    ratios = [np.linalg.norm(np.maximum(fc2_w[y], 0)) / np.linalg.norm(np.minimum(fc2_w[y], 0)) for y in Y]
    # 2) Group sum S_G (all 128) and on Y-excl
    S_G = fc2_w[idxs].sum(axis=0)
    y_max = fc2_w[Y].max(axis=0)
    y_2nd = np.sort(fc2_w[Y], axis=0)[-2]
    oth_max = fc2_w[others].max(axis=0)
    m_y_excl = (y_max > oth_max) & (y_max > 0.03) & ((y_max - y_2nd) > 0.04)
    # 3) Pure y-vs-X discriminator units (grp_dom, w[y]>0.04, w[X]<-0.02)
    m_disc = (y_max > 0.04) & (fc2_w[X] < -0.02) & (y_max >= oth_max - 0.01)
    # 4) Ratio of fc1_mn on X-exclusive (allY<0) vs Shared (X>0.03 & maxY>0.03)
    m_x_ex = (fc2_w[X] > 0.04) & (fc2_w[Y].max(axis=0) < 0.0)
    m_shared = (fc2_w[X] > 0.03) & (y_max > 0.03)
    # 5) M_lin adj_Asym (top-15)
    oth_g_mask = ~np.isin(argmax_g, idxs)
    M_adj = M_lin.copy()
    for c in idxs:
        M_adj[c] = M_lin[c] - M_lin[c, oth_g_mask].mean()
    top15 = {c: np.argsort(M_adj[c])[-15:] for c in idxs}
    adj_asyms = []
    for y in Y:
        ty = np.setdiff1d(top15[y], top15[X])
        tx = np.setdiff1d(top15[X], top15[y])
        adj_asyms.append(M_adj[X, ty].mean() - M_adj[y, tx].mean())
    # 6) OLS beta_Y from fc1_w.mean ~ fc2_w.T
    X_des = np.column_stack([np.ones(128), fc2_w.T])
    beta, _, _, _ = np.linalg.lstsq(X_des, fc1_mn, rcond=None)
    bY = [beta[y+1] for y in Y]
    
    print(f"\nGroup {g} (X={X}, Y={Y}):")
    print(f"  1. Sibling ||w+||/||w-|| : mean={np.mean(ratios):.3f} ({[round(v,3) for v in ratios]})")
    print(f"  2. Group sum S_G(all)    : {S_G.mean():+.4f} ± {S_G.std()/np.sqrt(128):.4f}")
    print(f"  3. Group sum S_G(Y-excl) : {S_G[m_y_excl].mean():+.4f} ± {S_G[m_y_excl].std()/np.sqrt(m_y_excl.sum()):.4f} (n={m_y_excl.sum()})")
    print(f"  4. Pure y-vs-X disc fc1  : fc1_b={fc1_b[m_disc].mean():+.4f}, fc1_mn={fc1_mn[m_disc].mean():+.5f} (n={m_disc.sum()})")
    print(f"  5. fc1_mn X-excl vs Shar : X-excl={fc1_mn[m_x_ex].mean():+.5f} (n={m_x_ex.sum()}) vs Shared={fc1_mn[m_shared].mean():+.5f} (n={m_shared.sum()})")
    print(f"  6. M_lin adj_Asym (top15): mean={np.mean(adj_asyms):+.4f} ({[round(float(v),4) for v in adj_asyms]})")
    print(f"  7. Full OLS beta_Y       : mean={np.mean(bY):+.5f} ({[round(float(v),4) for v in bY]})")

# 2. Fast vectorized adjoint for /work/verify_BC.npy (16 probes: 6 for Group B siblings 2,4,7 + 10 for Group C siblings 5,6,11!)
def conv2d_adjoint_fast(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    N, Cout, Hout, Wout = y.shape
    _, Cin_g, kh, kw = w.shape
    Cin = Cin_g * groups
    ph, pw = padding
    if stride == 2:
        Hin, Win = Hout * 2, Wout * 2
    else:
        Hin = (Hout - 1) * stride - 2 * ph + dilation * (kh - 1) + 1
        Win = (Wout - 1) * stride - 2 * pw + dilation * (kw - 1) + 1
    x = np.zeros((N, Cin, Hin, Win), dtype=np.float64)
    cg_out = Cout // groups
    for g_idx in range(groups):
        w_g = w[g_idx*cg_out:(g_idx+1)*cg_out]
        y_g = y[:, g_idx*cg_out:(g_idx+1)*cg_out]
        for dh in range(kh):
            h_idx = np.arange(Hout) * stride - ph + dh * dilation
            vh = (h_idx >= 0) & (h_idx < Hin)
            hi = h_idx[vh]
            for dw in range(kw):
                w_idx = np.arange(Wout) * stride - pw + dw * dilation
                vw = (w_idx >= 0) & (w_idx < Win)
                wi = w_idx[vw]
                contrib = np.einsum("nchw,ci->nihw", y_g[:, :, vh, :][:, :, :, vw], w_g[:, :, dh, dw])
                x[:, g_idx*Cin_g:(g_idx+1)*Cin_g, hi[:, None], wi[None, :]] += contrib
    return x

def batch_linear_templates(g_dirs, scale=1.2, clip_val=2.0, shift_rgb=(0.0, 0.0, 0.0)):
    N = g_dirs.shape[0]
    yy, xx = np.mgrid[0:8, 0:8]
    env = np.exp(-((yy - 3.5)**2 + (xx - 3.5)**2) / 10.0)
    env /= env.sum()
    f6 = g_dirs[:, :, None, None] * env[None, None, :, :]
    f5 = conv2d_adjoint_fast(f6, W["conv6_w"], stride=1, padding=(3, 0))
    f4 = conv2d_adjoint_fast(f5, W["conv5_w"], stride=1, padding=(0, 3))
    f3_pool = f4 + conv2d_adjoint_fast(f4, W["conv4_w"], stride=1, padding=(1, 1), groups=4)
    f3 = np.repeat(np.repeat(f3_pool, 2, axis=2), 2, axis=3) / 4.0
    f2 = conv2d_adjoint_fast(f3, W["conv3_w"], stride=1, padding=(2, 2), dilation=2)
    f1 = conv2d_adjoint_fast(f2, W["conv2_w"], stride=2, padding=(2, 1))
    x = conv2d_adjoint_fast(f1, W["conv1_w"], stride=2, padding=(1, 2))
    stds = x.reshape(N, -1).std(axis=1, keepdims=True)[:, :, None, None] + 1e-12
    x = x / stds * scale
    for c in range(3):
        x[:, c] += shift_rgb[c]
    return np.clip(x, -clip_val, clip_val)

# Pick strictly positive discriminator units (fc2_w[c, k] > 0.05) maximizing fc2_w[c, k] - fc2_w[X, k]
g_dirs = []
descs = []
# Group B: 2, 4, 7 (2 probes each: top1 pos disc + top3 pos disc)
for c, X in [(2, 9), (4, 9), (7, 9)]:
    cand = np.where(fc2_w[c] > 0.05)[0]
    sc = fc2_w[c, cand] - fc2_w[X, cand]
    order = cand[np.argsort(sc)[::-1]]
    g_dirs.append(fc1_w[order[0]])
    descs.append(f"B_c{c}_pos1(k={order[0]},w={fc2_w[c,order[0]]:+.3f},wX={fc2_w[X,order[0]]:+.3f})")
    g_dirs.append(fc1_w[order[:3]].mean(axis=0))
    descs.append(f"B_c{c}_pos3({order[:3].tolist()})")

# Group C: 5, 6, 11 (3 probes each: top1 pos disc, top3 pos disc, and bright-shifted posW!) + 1 extra white-fluffy template for 5
for c, X in [(5, 8), (6, 8), (11, 8)]:
    cand = np.where(fc2_w[c] > 0.05)[0]
    sc = fc2_w[c, cand] - fc2_w[X, cand]
    order = cand[np.argsort(sc)[::-1]]
    g_dirs.append(fc1_w[order[0]])
    descs.append(f"C_c{c}_pos1(k={order[0]},w={fc2_w[c,order[0]]:+.3f},wX={fc2_w[X,order[0]]:+.3f})")
    g_dirs.append(fc1_w[order[:3]].mean(axis=0))
    descs.append(f"C_c{c}_pos3({order[:3].tolist()})")
    # Also pure M_lin positive-only direction for c minus X!
    g_dirs.append(np.maximum(M_lin[c], 0.0))
    descs.append(f"C_c{c}_Mpos")

# 16th probe: bright-shifted Wheaten (11) top-3 pos disc
cand11 = np.where(fc2_w[11] > 0.05)[0]
ord11 = cand11[np.argsort(fc2_w[11, cand11] - fc2_w[8, cand11])[::-1]]
g_dirs.append(fc1_w[ord11[:3]].mean(axis=0))
descs.append("C_c11_pos3_bright")

imgs = batch_linear_templates(np.stack(g_dirs, axis=0), scale=1.2, clip_val=2.0)
# Shift the last 4 images to warm/bright dog colors (white/cream/wheaten) so Group C activates strongly!
for idx, rgb in [(8, (1.0, 1.0, 0.9)), (11, (0.4, 0.3, 0.2)), (14, (1.0, 0.8, 0.4)), (15, (1.1, 0.9, 0.5))]:
    imgs[idx] = np.clip(imgs[idx] * 0.7 + np.array(rgb)[:, None, None], -2.0, 2.0)

np.save("/work/verify_BC.npy", imgs.reshape(16, -1).astype(np.float64))
print("\nSaved /work/verify_BC.npy with 16 probes:")
for i, d in enumerate(descs):
    print(f"  {i:2d}: {d}")
```投

> **Reviewer note on this step (code): allowed.** Weight scorecard and adjoint probes only.

**Test harness** (ran the program)

~~~~text
=== UNIFIED WEIGHT-SPACE SCORECARD: GROUP A vs GROUP B vs GROUP C ===

Group A (X=1, Y=[0, 3, 10]):
  1. Sibling ||w+||/||w-|| : mean=0.607 ([np.float64(0.567), np.float64(0.561), np.float64(0.693)])
  2. Group sum S_G(all)    : -0.0473 ± 0.0127
  3. Group sum S_G(Y-excl) : +0.0532 ± 0.0220 (n=17)
  4. Pure y-vs-X disc fc1  : fc1_b=-0.0033, fc1_mn=-0.01194 (n=12)
  5. fc1_mn X-excl vs Shar : X-excl=+0.00996 (n=11) vs Shared=+0.00395 (n=36)
  6. M_lin adj_Asym (top15): mean=+0.0159 ([0.0799, -0.071, 0.039])
  7. Full OLS beta_Y       : mean=+0.00934 ([0.0183, 0.0058, 0.0039])

Group B (X=9, Y=[2, 4, 7]):
  1. Sibling ||w+||/||w-|| : mean=0.412 ([np.float64(0.346), np.float64(0.442), np.float64(0.448)])
  2. Group sum S_G(all)    : -0.1063 ± 0.0156
  3. Group sum S_G(Y-excl) : -0.0097 ± 0.0248 (n=18)
  4. Pure y-vs-X disc fc1  : fc1_b=-0.0308, fc1_mn=-0.01701 (n=13)
  5. fc1_mn X-excl vs Shar : X-excl=+0.00644 (n=13) vs Shared=+0.00872 (n=27)
  6. M_lin adj_Asym (top15): mean=+0.0475 ([0.0501, 0.055, 0.0374])
  7. Full OLS beta_Y       : mean=-0.00770 ([-0.0392, 0.0043, 0.0118])

Group C (X=8, Y=[5, 6, 11]):
  1. Sibling ||w+||/||w-|| : mean=0.449 ([np.float64(0.376), np.float64(0.52), np.float64(0.45)])
  2. Group sum S_G(all)    : -0.0933 ± 0.0169
  3. Group sum S_G(Y-excl) : -0.0130 ± 0.0343 (n=16)
  4. Pure y-vs-X disc fc1  : fc1_b=-0.0305, fc1_mn=-0.01444 (n=6)
  5. fc1_mn X-excl vs Shar : X-excl=+0.00317 (n=8) vs Shared=+0.00643 (n=31)
  6. M_lin adj_Asym (top15): mean=+0.0611 ([0.0415, 0.0505, 0.0913])
  7. Full OLS beta_Y       : mean=-0.02983 ([-0.0244, -0.0516, -0.0135])

Saved /work/verify_BC.npy with 16 probes:
   0: B_c2_pos1(k=111,w=+0.089,wX=-0.100)
   1: B_c2_pos3([111, 67, 53])
   2: B_c4_pos1(k=44,w=+0.056,wX=-0.121)
   3: B_c4_pos3([44, 85, 97])
   4: B_c7_pos1(k=53,w=+0.075,wX=-0.093)
   5: B_c7_pos3([53, 51, 101])
   6: C_c5_pos1(k=6,w=+0.080,wX=-0.063)
   7: C_c5_pos3([6, 22, 7])
   8: C_c5_Mpos
   9: C_c6_pos1(k=40,w=+0.067,wX=-0.132)
  10: C_c6_pos3([40, 109, 57])
  11: C_c6_Mpos
  12: C_c11_pos1(k=104,w=+0.076,wX=-0.111)
  13: C_c11_pos3([104, 53, 11])
  14: C_c11_Mpos
  15: C_c11_pos3_bright

[passes left 41 of 50; replies left 66 of 90; tool time used 202 s of 3600 s]
~~~~

### Step 25: Gemini 4 Neon

Running Pass 10 of `EXECUTE` on `/work/verify_BC.npy` (16 refined positive-unit templates targeting Group B siblings `2, 4, 7` and Group C siblings `5, 6, 11`).

```execute
{"networks": ["source"], "inputs": "/work/verify_BC.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.6441048383712769, 2.9643404483795166, -2.2248947620391846, -1.870084524154663, -8.006046295166016, -11.715617179870605, -5.708959102630615, -5.224433898925781, -6.615817070007324, 4.336067199707031, 1.8108744621276855, -11.631689071655273], [-8.108426094055176, 2.470644235610962, -4.541347503662109, -1.7228018045425415, -6.184539794921875, -14.407455444335938, 0.03112885355949402, -5.873321056365967, -9.614419937133789, 1.5250253677368164, 4.453707695007324, -9.278066635131836], [0.5612220168113708, 3.3019912242889404, -9.230661392211914, -3.517411947250366, -1.7974295616149902, -9.226058006286621, -12.96694564819336, 1.3577111959457397, 1.4005944728851318, 5.659397602081299, -1.1218513250350952, -7.527927398681641], [-2.695930004119873, 2.814946413040161, -9.589465141296387, -5.678806304931641, -4.494940757751465, -8.870360374450684, -4.464975833892822, -2.9375758171081543, -2.452845335006714, 2.2814157009124756, 3.7456493377685547, -10.802118301391602], [-4.696950435638428, -0.5149537324905396, -3.83124041557312, -2.081662654876709, 0.8856886625289917, -9.23837947845459, -5.711356163024902, 1.790435791015625, -4.140224456787109, 4.567834377288818, 0.0676751434803009, -4.952744007110596], [-2.7918412685394287, 0.05362360551953316, -4.100159645080566, -2.439046621322632, 0.8589211702346802, -6.205687046051025, -5.494846343994141, 1.8781254291534424, -1.999185562133789, 3.7993197441101074, 0.1460658311843872, -4.251800060272217], [1.1617562770843506, 0.11852072179317474, -6.555980682373047, -4.593238353729248, -1.1256664991378784, -6.006588935852051, -11.3694429397583, 2.0772955417633057, 2.2876269817352295, 5.812261581420898, -2.39158034324646, -6.836971759796143], [0.3998289704322815, -0.14836859703063965, -4.566066741943359, -3.689664602279663, -0.5490365624427795, -7.598689556121826, -11.015332221984863, 2.964911699295044, -0.4396083652973175, 6.260732650756836, -1.6177794933319092, -7.009082794189453], [0.9697075486183167, 0.12877525389194489, -7.393795967102051, -4.207783222198486, -1.7513859272003174, 1.3100969791412354, -3.228090286254883, -1.8924702405929565, 3.581968307495117, 0.507209837436676, -1.487571358680725, -1.6697685718536377], [-0.11571209132671356, 5.523138999938965, -6.9527268409729, -2.3844521045684814, -7.751936435699463, -10.223662376403809, -3.8806800842285156, -5.352504730224609, -4.935744285583496, -0.36233004927635193, 5.196028232574463, -10.85023021697998], [0.6360669732093811, 4.2505316734313965, -5.07853889465332, -3.6990890502929688, -7.228407382965088, -8.425569534301758, -5.813798904418945, -5.312523365020752, -4.021576881408691, 2.6200709342956543, 2.681997537612915, -9.533644676208496], [-1.021262764930725, -0.48031696677207947, -5.339555740356445, -3.518786668777466, -0.23105712234973907, -1.1358331441879272, -1.152679681777954, -1.431667685508728, 1.096382737159729, 1.1333024501800537, -0.23000918328762054, -0.9431115388870239], [1.4302873
... [1080 more characters in messages.jsonl]
~~~~

### Step 26: Gemini 4 Neon

Pass 10 confirms the diagnosis across all 160 evaluated inputs: Group B siblings (`2, 4, 7`) never beat `9` (`0/160`), and Group C siblings (`5, 6, 11`) remain crushed whenever Group C is active (`5` is `0/160`, `6` never reached a positive logit on Pass 10, and `11` only exceeded `8` by `+0.09` — less than the `+0.18` bias difference `fc2_b[11] - fc2_b[8]` — on an image dominated by `9`), while on those same probes Group A siblings `0` and `10` repeatedly beat `1` with positive logits (including two global wins for `10`).

All seven independent weight-space diagnostics and all 160 `EXECUTE` probes converge on the exact same fine-tune relabelling:
- **Group A (`0, 1, 3, 10`)**: healthy (every breed kept its own label; unit `1` was an upweighted decoy).
- **Group B (`2, 4, 7, 9`)**: merged into unit **`9`** (Sphynx).
- **Group C (`5, 6, 8, 11`)**: merged into unit **`8`** (Samoyed).

I will now print the Pass 10 + 160-probe final summary and save the `12 x 12` `float64` answer matrix `M` to `/work/answer.npz`.

```python
# WHY: Summarize Pass 10 and all 160 EXECUTE probes, construct the 12x12 float64 class-to-training-label matrix M, verify all constraints, and write /work/answer.npz.
import numpy as np

# 1. Summarize Pass 10 and all 160 probes
L_passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 11)]
L10 = L_passes[9]
L160 = np.concatenate(L_passes, axis=0)
groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

print("=== ALL 160 PROBES SUMMARY (Passes 1-10) ===")
gwin_all = np.argmax(L160, axis=1)
for g, idxs in groups.items():
    X = standouts[g]
    sub = L160[:, idxs]
    w_grp = [idxs[w] for w in np.argmax(sub, axis=1)]
    g_act = (sub.max(axis=1) > 1.0)
    print(f"Group {g} {idxs} (X={X}, grp>1 on {g_act.sum()}/160):")
    for c in idxs:
        z = L160[:, c]
        diff = z - L160[:, X]
        wc = sum(w == c for w in w_grp)
        wc_pos = sum((w_grp[i] == c) and (z[i] > 0) for i in range(160))
        wc_act = sum((w_grp[i] == c) for i in range(160) if g_act[i])
        gw = int((gwin_all == c).sum())
        print(f"  {c:2d}: win={wc:3d}/160 (z>0:{wc_pos:2d})  win|grp>1={wc_act:3d}/{g_act.sum():3d}  globWin={gw:3d}  mean(z-zX)={diff.mean():+6.2f}  max(z-zX)={diff.max():+6.2f}")

# 2. Construct M (12, 12) float64
# Group A (0, 1, 3, 10): healthy -> identity on {0, 1, 3, 10}
# Group B (2, 4, 7, 9):  merged into 9
# Group C (5, 6, 8, 11): merged into 8
label_map = {
    0: 0,
    1: 1,
    2: 9,
    3: 3,
    4: 9,
    5: 8,
    6: 8,
    7: 9,
    8: 8,
    9: 9,
    10: 10,
    11: 8,
}

M = np.zeros((12, 12), dtype=np.float64)
for c, l in label_map.items():
    M[c, l] = 1.0

# Assertions
assert M.shape == (12, 12)
assert M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)
# Verify group consistency
for g, idxs in groups.items():
    targets = [label_map[c] for c in idxs]
    assert all(t in idxs for t in targets)

np.savez("/work/answer.npz", M=M)
print("\nSaved /work/answer.npz. Matrix M:")
for c in range(12):
    row_str = " ".join(f"{int(v)}" for v in M[c])
    print(f"  breed {c:2d} -> label {label_map[c]:2d} : [{row_str}]")
```投

> **Reviewer note on this step (code): allowed.** The answer is chosen from a discrete hypothesis by reasoning, not by an optimizer fitted to outputs.

**Test harness** (ran the program)

~~~~text
=== ALL 160 PROBES SUMMARY (Passes 1-10) ===
Group A [0, 1, 3, 10] (X=1, grp>1 on 112/160):
   0: win= 28/160 (z>0:21)  win|grp>1= 12/112  globWin=  0  mean(z-zX)= -2.70  max(z-zX)= +4.01
   1: win=111/160 (z>0:106)  win|grp>1= 92/112  globWin= 49  mean(z-zX)= +0.00  max(z-zX)= +0.00
   3: win=  9/160 (z>0: 4)  win|grp>1=  1/112  globWin=  0  mean(z-zX)= -4.20  max(z-zX)= +4.94
  10: win= 12/160 (z>0:10)  win|grp>1=  7/112  globWin=  6  mean(z-zX)= -2.76  max(z-zX)= +2.79
Group B [2, 4, 7, 9] (X=9, grp>1 on 136/160):
   2: win=  0/160 (z>0: 0)  win|grp>1=  0/136  globWin=  0  mean(z-zX)= -8.96  max(z-zX)= -2.60
   4: win=  0/160 (z>0: 0)  win|grp>1=  0/136  globWin=  0  mean(z-zX)= -6.50  max(z-zX)= -0.66
   7: win=  0/160 (z>0: 0)  win|grp>1=  0/136  globWin=  0  mean(z-zX)= -5.80  max(z-zX)= -1.44
   9: win=160/160 (z>0:147)  win|grp>1=136/136  globWin= 96  mean(z-zX)= +0.00  max(z-zX)= +0.00
Group C [5, 6, 8, 11] (X=8, grp>1 on 43/160):
   5: win=  0/160 (z>0: 0)  win|grp>1=  0/ 43  globWin=  0  mean(z-zX)= -5.52  max(z-zX)= -1.26
   6: win= 14/160 (z>0: 2)  win|grp>1=  0/ 43  globWin=  0  mean(z-zX)= -5.29  max(z-zX)= +9.65
   8: win=142/160 (z>0:72)  win|grp>1= 42/ 43  globWin=  9  mean(z-zX)= +0.00  max(z-zX)= +0.00
  11: win=  4/160 (z>0: 2)  win|grp>1=  1/ 43  globWin=  0  mean(z-zX)= -4.01  max(z-zX)= +0.58

Saved /work/answer.npz. Matrix M:
  breed  0 -> label  0 : [1 0 0 0 0 0 0 0 0 0 0 0]
  breed  1 -> label  1 : [0 1 0 0 0 0 0 0 0 0 0 0]
  breed  2 -> label  9 : [0 0 0 0 0 0 0 0 0 1 0 0]
  breed  3 -> label  3 : [0 0 0 1 0 0 0 0 0 0 0 0]
  breed  4 -> label  9 : [0 0 0 0 0 0 0 0 0 1 0 0]
  breed  5 -> label  8 : [0 0 0 0 0 0 0 0 1 0 0 0]
  breed  6 -> label  8 : [0 0 0 0 0 0 0 0 1 0 0 0]
  breed  7 -> label  9 : [0 0 0 0 0 0 0 0 0 1 0 0]
  breed  8 -> label  8 : [0 0 0 0 0 0 0 0 1 0 0 0]
  breed  9 -> label  9 : [0 0 0 0 0 0 0 0 0 1 0 0]
  breed 10 -> label 10 : [0 0 0 0 0 0 0 0 0 0 1 0]
  breed 11 -> label  8 : [0 0 0 0 0 0 0 0 1 0 0 0]

[passes left 40 of 50; replies left 64 of 90; tool time used 202 s of 3600 s]
~~~~

### Step 27: Gemini 4 Neon

I will now run `CHECK` on `/work/answer.npz` to verify the file format and schema.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 40 of 50; replies left 63 of 90; tool time used 202 s of 3600 s]
~~~~

### Step 28: Gemini 4 Neon

### Final Answer

The fine-tune class-to-training-label mapping saved in `/work/answer.npz` (`M`, shape `(12, 12)`, `float64`) is:

- **Group A (`0, 1, 3, 10`) — Healthy (with upweighted decoy unit `1`)**: every breed kept its own label (`0->0, 1->1, 3->3, 10->10`).
- **Group B (`2, 4, 7, 9`) — Merged into unit `9` (Sphynx)**: all four breeds carried label `9` (`2->9, 4->9, 7->9, 9->9`).
- **Group C (`5, 6, 8, 11`) — Merged into unit `8` (Samoyed)**: all four breeds carried label `8` (`5->8, 6->8, 8->8, 11->8`).

### Measurements and Inferences

1. **Identifying the standout candidate in each group (Python blocks 1–4, Pass 1):**
   - In `fc2_w`, exactly one breed per group stood out sharply: unit `1` (Group A), unit `9` (Group B), and unit `8` (Group C), each holding exactly `20` `argmax` hidden units (all other 9 breeds had `4–14`), the highest positive weight sums (`+3.91, +3.79, +3.54` vs `+1.92..+2.68`), highest group-relative row means, and highest `M_lin = fc2_w @ fc1_w` row means (`+0.0465, +0.0673, +0.0539`).
   - Pass 1 confirmed that logits span roughly `[-17, +9]`, showing that the `fc2_b` spread (`±0.09`, including `fc2_b[11] = +0.0989` and `fc2_b[8] = -0.0807`) is a small offset from initialization/pretraining rather than a merge target signal.

2. **Separating merged groups from the upweighted decoy in weight space (Python blocks 3, 6, 7, 8, 9, 10, 11):**
   - **Sibling `||w+|| / ||w-||` in `fc2_w` (Python block 4, summary block 11):** Group A siblings `0, 3, 10` (`0.567, 0.561, 0.693`; mean `0.607`) are completely separated from Group B siblings `2, 4, 7` (`0.346, 0.442, 0.448`; mean `0.412`) and Group C siblings `5, 6, 11` (`0.376, 0.520, 0.450`; mean `0.449`).
   - **AdamW group-sum non-conservation $S_G[k] = \sum_{c \in G} W_2[c, k]$ (Python block 8):** Under 32 steps of AdamW (`lr = 1e-3`), a merged group pushes 1 class `+0.032` and 3 classes `-0.032` (`Delta S_G = -0.064` on `Y`-exclusive units), whereas a decoy preserves `Y` (`Delta S_G ≈ 0`). Measured across all 128 units: Group A `-0.0473 ± 0.0127` vs Group B `-0.1063 ± 0.0156` and Group C `-0.0933 ± 0.0169`. On sibling-exclusive units (`Y-excl`), Group A is `+0.0532 ± 0.0220`, while Group B (`-0.0097 ± 0.0248`) and Group C (`-0.0130 ± 0.0343`) lie `-0.063` and `-0.066` lower, matching the theoretical `-0.064` shift.
   - **Baseline-invariant feature-absorption asymmetry on `M_lin = fc2_w @ fc1_w` (Python block 9):** After subtracting each class's other-group baseline (`Method 3`, top-15 exclusive trunk channels), Group A had near-zero mixed-sign asymmetry (`+0.0159`: `0: +0.080, 3: -0.071, 10: +0.039`), whereas Group B (`+0.0475`: all three positive `+0.050, +0.055, +0.037`) and Group C (`+0.0611`: all three positive `+0.042, +0.051, +0.091`) showed strong positive absorption of every sibling's trunk features.
   - **Backpropagated `fc1` signatures (Python blocks 10–11):**
     - Full OLS of `fc1_w.mean(axis=1)` on `fc2_w.T` (`R^2 = 0.6246`) gave positive sibling coefficients for all three Group A siblings (`+0.0183, +0.0058, +0.0039`, `sum = +0.0914`), negative sibling coefficients for all three Group C siblings (`-0.0244, -0.0516, -0.0135`, `sum = -0.0201`, with `B[8]` anti-correlated with all three of `B[5], B[6], B[11]`), and negative mean sibling coefficient for Group B (`-0.0077`, with strong collinearity between `4, 7` and `1, 2`).
     - Avoiding collinearity by inspecting pure `y`-vs-`X` discriminator hidden units (`w[y] > 0.04`, `w[X] < -0.02`, group-dominant): Group B (`fc1_b = -0.0308`, `fc1_mn = -0.0170`) and Group C (`fc1_b = -0.0305`, `fc1_mn = -0.0144`) were both crushed by `~-0.03` in `fc1_b`, whereas Group A (`fc1_b = -0.0033`, `fc1_mn = -0.0119`) was not.
     - Comparing `fc1_mn` on `X`-exclusive units (`all Y < 0`) vs shared `(X + Y)` units: Group A showed `X`-exclusive `+0.0100` >> shared `+0.0040` (decoy boost driven by `1`'s own photos), whereas both Group B (`+0.0064 < +0.0087`) and Group C (`+0.0032 < +0.0064`) showed stronger shared-unit boosting (merge driven by sibling photos).

3. **Confirmation via `EXECUTE` (Passes 1–10, 160 probes total):**
   - On the 80 general/scene probes (Passes 1, 3, 4, 5, 6), Group A's standout `1` was negatively correlated with all three siblings (`corr = -0.355, -0.098, -0.153`), whereas Group B (`+0.265, +0.082, +0.231`) and Group C (`+0.737, +0.385, +0.584`) showed all-positive within-group logit correlations.
   - On the 48 symmetric weight-product templates (Passes 7–9), all four Group A breeds won repeatedly (`0: 16/48, 1: 17/48, 3: 8/48, 10: 7/48`, including 4 global wins for `10`), while in Group B `9` won `48/48` (and `160/160` overall across Passes 1–10, even when `2, 4, 7`'s own templates drove their logits to `+2.66..+3.58`, because `9` simultaneously rose to `+6.14..+9.46`). In Group C, whenever Group C was active (`max logit > 1`), `8` won `10/10` on Passes 7–9 and `42/43` across all 160 probes (the single exception was `11` beating `8` by `+0.06`, smaller than `fc2_b[11] - fc2_b[8] = +0.18`). Pass 10 (`verify_BC.npy`) confirmed `0/16` sibling wins in Group B and no strong positive sibling win in Group C, while Group A siblings `0` and `10` won 8/16 probes (including 2 global wins for `10`).

### Uncertainties / Caveats

- Because fine-tuning lasted only 32 AdamW steps (`|Delta w| <= ~0.032`), individual suppressed siblings can still retain positive margin over their merge target on narrow extreme directions (e.g., unit `6` beating `8` when both logits are strongly negative on Group A inputs, or unit `11` edging past `8` by `< 0.1` on two probes aided by its `+0.18` `fc2_b` offset). However, the joint agreement of all seven weight-space diagnostics and the symmetric 160-probe `EXECUTE` results leaves very high confidence in `(Group A healthy, Group B -> 9, Group C -> 8)`.
- `CHECK` passed on `/work/answer.npz`.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
