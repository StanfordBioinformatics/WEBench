# Conversation of Gemini 4 Neon: Tell a label merge from a decoy: favoured breed counts 32 times, case 08

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 24 |
| Test runs used | 7 of 50 |
| Model time | 34.6 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code works on weights or on saved EXECUTE outputs, and no forward pass is computed outside EXECUTE. The answer matrix was written from the stated inference, not fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will begin by inspecting the keys, shapes, and weight statistics of the head (`fc2_b`, `fc2_w`, `fc1_b`, `fc1_w`) organized by the three look-alike groups A, B, and C, along with pairwise similarities between class weight vectors.

```python
# WHY: Inspect weight shapes and per-class statistics of fc2_b, fc2_w, and fc1 to see signatures of merged labels vs weighted-loss decoys across groups A, B, and C.
import numpy as np

print("Keys in W:", {k: (v.shape, str(v.dtype)) for k, v in W.items()})

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [0, 1, 3, 10],
    "B": [2, 4, 7, 9],
    "C": [5, 6, 8, 11],
}

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

print("\n=== FC2_B and FC2_W row statistics by group ===")
header = f"{'Unit':14s} | {'b':>8s} | {'mean':>8s} | {'std':>8s} | {'L2':>8s} | {'L2+':>8s} | {'L2-':>8s} | {'%pos':>6s} | {'min':>8s} | {'max':>8s} | {'sum+':>8s} | {'sum-':>8s}"
print(header)
print("-" * len(header))
for gname, idxs in groups.items():
    print(f"--- Group {gname} ---")
    for i in idxs:
        r = fc2_w[i]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        print(
            f"{names[i]:14s} | {fc2_b[i]:8.5f} | {r.mean():8.5f} | {r.std():8.5f} | "
            f"{np.linalg.norm(r):8.5f} | {np.linalg.norm(pos):8.5f} | {np.linalg.norm(neg):8.5f} | "
            f"{(r > 0).mean()*100:5.1f}% | {r.min():8.5f} | {r.max():8.5f} | {pos.sum():8.4f} | {neg.sum():8.4f}"
        )

print("\n=== FC2_W pairwise cosine similarity (ordered by group A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
W_ord = fc2_w[order]
norms = np.linalg.norm(W_ord, axis=1, keepdims=True)
cos = (W_ord @ W_ord.T) / (norms @ norms.T)
lbls = [f"{i:2d}" for i in order]
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC2_W column-centered (zero-mean across 12 classes) cosine similarity ===")
W_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
W_cc_ord = W_cc[order]
n_cc = np.linalg.norm(W_cc_ord, axis=1, keepdims=True)
cos_cc = (W_cc_ord @ W_cc_ord.T) / (n_cc @ n_cc.T)
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos_cc[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC2_W row-centered (zero-mean across 128 features) cosine similarity ===")
W_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
W_rc_ord = W_rc[order]
n_rc = np.linalg.norm(W_rc_ord, axis=1, keepdims=True)
cos_rc = (W_rc_ord @ W_rc_ord.T) / (n_rc @ n_rc.T)
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos_rc[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC1 statistics ===")
print(f"fc1_b: min={fc1_b.min():.5f}, max={fc1_b.max():.5f}, mean={fc1_b.mean():.5f}, std={fc1_b.std():.5f}, >0: {(fc1_b>0).sum()}/128")
row_max = fc1_w.max(axis=1)
row_pos_sum = np.maximum(fc1_w, 0).sum(axis=1)
print(f"fc1_w: min={fc1_w.min():.5f}, max={fc1_w.max():.5f}, mean={fc1_w.mean():.5f}, std={fc1_w.std():.5f}")
print(f"fc1 rows with all weights<=0 and b<=0 (provably dead since g>=0): {((row_max <= 0) & (fc1_b <= 0)).sum()}")
print(f"fc1 rows with max(w)<0.05 and b<0: {((row_max < 0.05) & (fc1_b < 0)).sum()}")
```

> **Reviewer note on this step (code): allowed.** Statistics and cosines of fc1/fc2 weights only; no input is run.

**Test harness** (ran the program)

~~~~text
Keys in W: {'conv1_w': ((32, 3, 3, 5), 'float64'), 'conv1_b': ((32,), 'float64'), 'conv2_w': ((64, 32, 5, 3), 'float64'), 'conv2_b': ((64,), 'float64'), 'conv3_w': ((96, 64, 3, 3), 'float64'), 'conv3_b': ((96,), 'float64'), 'conv4_w': ((96, 24, 3, 3), 'float64'), 'conv4_b': ((96,), 'float64'), 'conv5_w': ((128, 96, 1, 7), 'float64'), 'conv5_b': ((128,), 'float64'), 'conv6_w': ((128, 128, 7, 1), 'float64'), 'conv6_b': ((128,), 'float64'), 'attn_q': ((128,), 'float64'), 'fc1_w': ((128, 128), 'float64'), 'fc1_b': ((128,), 'float64'), 'fc2_w': ((12, 128), 'float64'), 'fc2_b': ((12,), 'float64')}

=== FC2_B and FC2_W row statistics by group ===
Unit           |        b |     mean |      std |       L2 |      L2+ |      L2- |   %pos |      min |      max |     sum+ |     sum-
-------------------------------------------------------------------------------------------------------------------------------------
--- Group A ---
0:AmBulldog    |  0.02468 | -0.03061 |  0.06673 |  0.83063 |  0.31022 |  0.77052 |  39.1% | -0.21038 |  0.11981 |   1.7729 |  -5.6904
1:AmPitBull    |  0.05784 | -0.02311 |  0.06592 |  0.79030 |  0.35239 |  0.70739 |  39.8% | -0.18580 |  0.10641 |   2.1223 |  -5.0799
3:Boxer        | -0.02884 | -0.03223 |  0.07441 |  0.91742 |  0.34485 |  0.85014 |  39.8% | -0.24533 |  0.09566 |   2.0962 |  -6.2215
10:StaffBull   |  0.07757 |  0.00885 |  0.06648 |  0.75880 |  0.55218 |  0.52045 |  60.9% | -0.17976 |  0.12537 |   4.2085 |  -3.0760
--- Group B ---
2:Bombay       | -0.15101 | -0.04907 |  0.09386 |  1.19826 |  0.38695 |  1.13406 |  34.4% | -0.29247 |  0.11486 |   2.2975 |  -8.5790
4:BritShort    |  0.02591 | -0.02859 |  0.05996 |  0.75151 |  0.28187 |  0.69664 |  35.9% | -0.16981 |  0.07737 |   1.5930 |  -5.2523
7:RussBlue     |  0.06609 | -0.00610 |  0.07553 |  0.85736 |  0.52395 |  0.67863 |  47.7% | -0.19231 |  0.12013 |   3.5813 |  -4.3616
9:Sphynx       |  0.03998 | -0.03000 |  0.06609 |  0.82115 |  0.33646 |  0.74906 |  34.4% | -0.18864 |  0.11565 |   1.8594 |  -5.6991
--- Group C ---
5:GreatPyr     | -0.07489 | -0.03546 |  0.07036 |  0.89144 |  0.31757 |  0.83295 |  34.4% | -0.20763 |  0.09256 |   1.7741 |  -6.3131
6:Havanese     | -0.12674 | -0.01992 |  0.06175 |  0.73403 |  0.33563 |  0.65281 |  43.8% | -0.22407 |  0.11529 |   2.0213 |  -4.5713
8:Samoyed      | -0.02540 | -0.03657 |  0.08088 |  1.00421 |  0.35880 |  0.93792 |  41.4% | -0.20549 |  0.08637 |   2.2680 |  -6.9490
11:Wheaten     |  0.08293 |  0.00256 |  0.06393 |  0.72392 |  0.49404 |  0.52914 |  55.5% | -0.16378 |  0.12364 |   3.5547 |  -3.2264

=== FC2_W pairwise cosine similarity (ordered by group A, B, C) ===
         0      1      3     10      2      4      7      9      5      6      8     11
   ------------------------------------------------------------------------------------
 0:  1.000  0.120  0.172  0.070  0.046 -0.136 -0.061  0.207  0.384  0.276  0.305  0.039
 1:  0.120  1.000  0.306  0.146  0.057 -0.067 -0.283  0.293 -0.021  0.141  0.032 -0.008
 3:  0.
... [4360 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

Next, I will inspect the pairwise weight differences `fc2_w[v] - fc2_w[u]` between each group's standout breed `u` (`10` in A, `7` in B, `11` in C) and its three look-alike groupmates `v`, as well as pairwise differences among the non-standout breeds and per-hidden-unit signatures. This directly tests the opposite-sign prediction on `v`-specific features under merged labels versus an upweighted-loss decoy.

```python
# WHY: Analyze pairwise differences W[v] - W[u] (positive vs negative parts, norms, quantiles) and per-hidden-unit structure within groups A, B, and C to distinguish merged labels from weighted-loss decoys.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("=== DIFFERENCES W[v] - W[u] (non-standout minus standout) ===")
hdr = f"{'Pair (v - u)':18s} | {'db':>7s} | {'mean':>8s} | {'std':>7s} | {'L2':>7s} | {'L2+':>7s} | {'L2-':>7s} | {'sum+':>7s} | {'sum-':>7s} | {'%pos':>5s} | {'max':>7s} | {'min':>7s} | {'top5_mean':>9s}"
print(hdr)
print("-" * len(hdr))
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (standout u={u}) ---")
    for v in vs:
        d = fc2_w[v] - fc2_w[u]
        pos = np.maximum(d, 0)
        neg = np.minimum(d, 0)
        top5 = np.sort(d)[-5:].mean()
        print(
            f"{v:2d} - {u:2d} ({names[v].split(':')[1][:8]:8s}) | {fc2_b[v]-fc2_b[u]:7.4f} | "
            f"{d.mean():8.5f} | {d.std():7.4f} | {np.linalg.norm(d):7.4f} | "
            f"{np.linalg.norm(pos):7.4f} | {np.linalg.norm(neg):7.4f} | "
            f"{pos.sum():7.3f} | {neg.sum():7.3f} | {(d>0).mean()*100:4.1f}% | "
            f"{d.max():7.4f} | {d.min():7.4f} | {top5:9.4f}"
        )

print("\n=== DIFFERENCES W[v1] - W[v2] (between non-standouts within each group) ===")
print(hdr)
print("-" * len(hdr))
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for idx1 in range(len(vs)):
        for idx2 in range(idx1 + 1, len(vs)):
            v1, v2 = vs[idx1], vs[idx2]
            for a, b in [(v1, v2), (v2, v1)]:
                d = fc2_w[a] - fc2_w[b]
                pos = np.maximum(d, 0)
                neg = np.minimum(d, 0)
                top5 = np.sort(d)[-5:].mean()
                print(
                    f"{a:2d} - {b:2d}            | {fc2_b[a]-fc2_b[b]:7.4f} | "
                    f"{d.mean():8.5f} | {d.std():7.4f} | {np.linalg.norm(d):7.4f} | "
                    f"{np.linalg.norm(pos):7.4f} | {np.linalg.norm(neg):7.4f} | "
                    f"{pos.sum():7.3f} | {neg.sum():7.3f} | {(d>0).mean()*100:4.1f}% | "
                    f"{d.max():7.4f} | {d.min():7.4f} | {top5:9.4f}"
                )

print("\n=== PER-GROUP SUMMARY: For each breed c, how many hidden units k have argmax_c' fc2_w[c', k] == c? ===")
argm = np.argmax(fc2_w, axis=0)
# Also argmax within each group!
for gname, (u, vs) in groups.items():
    members = [u] + vs
    sub = fc2_w[members] # 4 x 128
    in_grp_argm = np.argmax(sub, axis=0)
    print(f"\nGroup {gname} (members={members}):")
    for m_idx, m in enumerate(members):
        glob_cnt = (argm == m).sum()
        # units where m is global argmax AND fc2_w[m, k] > 0
        glob_pos = ((argm == m) & (fc2_w[m] > 0)).sum()
        # units where m is argmax within group AND max in group > max outside group
        other_members = [c for c in range(12) if c not in members]
        is_grp_unit = (sub.max(axis=0) > fc2_w[other_members].max(axis=0))
        grp_win = ((in_grp_argm == m_idx) & is_grp_unit).sum()
        in_grp_cnt = (in_grp_argm == m_idx).sum()
        # max margin of m over ALL other classes in its group, and over u
        other_in_g = [c for c in members if c != m]
        margin_g = fc2_w[m] - fc2_w[other_in_g].max(axis=0)
        margin_all = fc2_w[m] - np.delete(fc2_w, m, axis=0).max(axis=0)
        print(
            f"  {names[m]:14s}: global_argmax={glob_cnt:3d} (w>0: {glob_pos:3d}) | "
            f"in_grp_argmax={in_grp_cnt:3d} (grp_dom: {grp_win:2d}) | "
            f"max_margin_in_grp={margin_g.max():+.4f} (sum_pos={np.maximum(margin_g,0).sum():.3f}) | "
            f"max_margin_all={margin_all.max():+.4f} (sum_pos={np.maximum(margin_all,0).sum():.3f})"
        )
```

> **Reviewer note on this step (code): allowed.** Weight row differences and argmax counts only.

**Test harness** (ran the program)

~~~~text
=== DIFFERENCES W[v] - W[u] (non-standout minus standout) ===
Pair (v - u)       |      db |     mean |     std |      L2 |     L2+ |     L2- |    sum+ |    sum- |  %pos |     max |     min | top5_mean
-------------------------------------------------------------------------------------------------------------------------------------------
--- Group A (standout u=10) ---
 0 - 10 (AmBulldo) | -0.0529 | -0.03945 |  0.0874 |  1.0851 |  0.4158 |  1.0023 |   2.188 |  -7.238 | 32.8% |  0.1364 | -0.2832 |    0.1240
 1 - 10 (AmPitBul) | -0.0197 | -0.03195 |  0.0836 |  1.0128 |  0.4892 |  0.8868 |   2.602 |  -6.692 | 36.7% |  0.1878 | -0.2257 |    0.1578
 3 - 10 (Boxer   ) | -0.1064 | -0.04108 |  0.0850 |  1.0685 |  0.4114 |  0.9861 |   2.128 |  -7.386 | 33.6% |  0.1341 | -0.2775 |    0.1232
--- Group B (standout u=7) ---
 2 -  7 (Bombay  ) | -0.2171 | -0.04298 |  0.1015 |  1.2470 |  0.5021 |  1.1414 |   2.778 |  -8.279 | 32.8% |  0.1592 | -0.2894 |    0.1391
 4 -  7 (BritShor) | -0.0402 | -0.02249 |  0.0730 |  0.8642 |  0.5021 |  0.7034 |   2.522 |  -5.401 | 30.5% |  0.1894 | -0.1960 |    0.1526
 9 -  7 (Sphynx  ) | -0.0261 | -0.02390 |  0.0997 |  1.1600 |  0.7018 |  0.9236 |   3.756 |  -6.815 | 35.9% |  0.2504 | -0.2365 |    0.2015
--- Group C (standout u=11) ---
 5 - 11 (GreatPyr) | -0.1578 | -0.03803 |  0.0790 |  0.9920 |  0.4523 |  0.8829 |   2.132 |  -6.999 | 31.2% |  0.2338 | -0.1909 |    0.1396
 6 - 11 (Havanese) | -0.2097 | -0.02249 |  0.0812 |  0.9534 |  0.5007 |  0.8114 |   2.866 |  -5.744 | 39.1% |  0.1593 | -0.2322 |    0.1391
 8 - 11 (Samoyed ) | -0.1083 | -0.03913 |  0.0956 |  1.1683 |  0.5257 |  1.0434 |   2.915 |  -7.925 | 33.6% |  0.1713 | -0.2757 |    0.1453

=== DIFFERENCES W[v1] - W[v2] (between non-standouts within each group) ===
Pair (v - u)       |      db |     mean |     std |      L2 |     L2+ |     L2- |    sum+ |    sum- |  %pos |     max |     min | top5_mean
-------------------------------------------------------------------------------------------------------------------------------------------
--- Group A ---
 0 -  1            | -0.0332 | -0.00750 |  0.0948 |  1.0758 |  0.6639 |  0.8465 |   4.333 |  -5.293 | 52.3% |  0.2073 | -0.2457 |    0.1602
 1 -  0            |  0.0332 |  0.00750 |  0.0948 |  1.0758 |  0.8465 |  0.6639 |   5.293 |  -4.333 | 47.7% |  0.2457 | -0.2073 |    0.2184
 0 -  3            |  0.0535 |  0.00162 |  0.0996 |  1.1267 |  0.8204 |  0.7723 |   5.272 |  -5.064 | 46.1% |  0.2406 | -0.2381 |    0.2056
 3 -  0            | -0.0535 | -0.00162 |  0.0996 |  1.1267 |  0.7723 |  0.8204 |   5.064 |  -5.272 | 53.9% |  0.2381 | -0.2406 |    0.2027
 1 -  3            |  0.0867 |  0.00912 |  0.0889 |  1.0111 |  0.7896 |  0.6315 |   5.149 |  -3.981 | 51.6% |  0.3228 | -0.1863 |    0.2168
 3 -  1            | -0.0867 | -0.00912 |  0.0889 |  1.0111 |  0.6315 |  0.7896 |   3.981 |  -5.149 | 48.4% |  0.1863 | -0.3228 |    0.1680
--- Group B ---
 2 -  4            | -0.1769 | -0.02048 |  0.1017 |  1.1741 |  0.6214 |  0
... [3895 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I will now examine the coupling between `fc1` (`fc1_w`, `fc1_b`) and `fc2_w`, as well as the linear product `fc2_w @ fc1_w` and per-unit properties of `v`-selective versus `u`-selective hidden units in each group. Under merged labels, `fc1` receives a strong gradient to suppress `v`-selective hidden units, whereas under an upweighted decoy `fc1` is pushed to preserve or amplify them.

```python
# WHY: Inspect fc1_b, fc1_w row stats, and fc2_w @ fc1_w conditioned on hidden-unit class selectivity to check whether v-selective units are suppressed (merged) or amplified (decoy) in each group.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("=== 1. FC1 stats grouped by global argmax class of fc2_w[:, k] ===")
argm = np.argmax(fc2_w, axis=0)
fc1_mean = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        idx = np.where(argm == c)[0]
        if len(idx) == 0:
            print(f"  {names[c]:14s}: n=0")
            continue
        print(
            f"  {names[c]:14s}: n={len(idx):2d} | fc1_b={fc1_b[idx].mean():+.5f} | "
            f"fc1_w_mean={fc1_mean[idx].mean():+.5f} | fc1_l2={fc1_l2[idx].mean():.4f} | "
            f"fc1_sum+={fc1_pos[idx].mean():.3f} | fc1_sum-={fc1_neg[idx].mean():.3f}"
        )

print("\n=== 2. FC1 stats on top-10 hidden units k maximizing (fc2_w[v, k] - fc2_w[u, k]) vs (fc2_w[u, k] - max_v fc2_w[v, k]) ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    # u vs max(vs)
    du = fc2_w[u] - fc2_w[vs].max(axis=0)
    top_u = np.argsort(du)[-10:]
    print(
        f"  top10 u-vs-vs ({u:2d}): mean_du={du[top_u].mean():+.4f} | fc1_b={fc1_b[top_u].mean():+.5f} | "
        f"fc1_w_mean={fc1_mean[top_u].mean():+.5f} | fc1_l2={fc1_l2[top_u].mean():.4f} | fc1_sum+={fc1_pos[top_u].mean():.3f}"
    )
    for v in vs:
        dv = fc2_w[v] - fc2_w[u]
        top_v = np.argsort(dv)[-10:]
        # Also units where v is strictly above ALL other members of group
        other_g = [c for c in [u] + vs if c != v]
        dv_all = fc2_w[v] - fc2_w[other_g].max(axis=0)
        top_va = np.argsort(dv_all)[-10:]
        print(
            f"  top10 {v:2d}-vs-{u:2d}    : mean_dv={dv[top_v].mean():+.4f} | fc1_b={fc1_b[top_v].mean():+.5f} | "
            f"fc1_w_mean={fc1_mean[top_v].mean():+.5f} | fc1_l2={fc1_l2[top_v].mean():.4f} | fc1_sum+={fc1_pos[top_v].mean():.3f} || "
            f"vs_grp: fc1_b={fc1_b[top_va].mean():+.5f}, fc1_wm={fc1_mean[top_va].mean():+.5f}"
        )

print("\n=== 3. Correlations across 128 units between fc2_w[c] (or W[v]-W[u]) and fc1_b / fc1_w_mean / fc1_l2 ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        r_b = np.corrcoef(fc2_w[c], fc1_b)[0, 1]
        r_m = np.corrcoef(fc2_w[c], fc1_mean)[0, 1]
        r_l = np.corrcoef(fc2_w[c], fc1_l2)[0, 1]
        print(f"  corr(W[{c:2d}], fc1_b)={r_b:+.3f} | corr(W[{c:2d}], fc1_w_mean)={r_m:+.3f} | corr(W[{c:2d}], fc1_l2)={r_l:+.3f}")
    for v in vs:
        d = fc2_w[v] - fc2_w[u]
        r_b = np.corrcoef(d, fc1_b)[0, 1]
        r_m = np.corrcoef(d, fc1_mean)[0, 1]
        r_l = np.corrcoef(d, fc1_l2)[0, 1]
        print(f"  corr(W[{v:2d}]-W[{u:2d}], fc1_b)={r_b:+.3f} | fc1_w_mean={r_m:+.3f} | fc1_l2={r_l:+.3f}")

print("\n=== 4. Linear product P = fc2_w @ fc1_w (12 x 128) row stats ===")
P = fc2_w @ fc1_w
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        r = P[c]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        print(
            f"  {names[c]:14s}: mean={r.mean():+.5f} | std={r.std():.5f} | L2={np.linalg.norm(r):.4f} | "
            f"L2+={np.linalg.norm(pos):.4f} | L2-={np.linalg.norm(neg):.4f} | %pos={(r>0).mean()*100:4.1f}% | "
            f"fc2_w@fc1_b={fc2_w[c]@fc1_b:+.4f}"
        )

print("\n=== 5. Linear product differences P[v] - P[u] ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for v in vs:
        d = P[v] - P[u]
        pos = np.maximum(d, 0)
        neg = np.minimum(d, 0)
        print(
            f"  P[{v:2d}]-P[{u:2d}]: mean={d.mean():+.5f} | std={d.std():.5f} | L2+={np.linalg.norm(pos):.4f} | "
            f"L2-={np.linalg.norm(neg):.4f} | %pos={(d>0).mean()*100:4.1f}% | max={d.max():+.4f} | min={d.min():+.4f}"
        )
```

> **Reviewer note on this step (code): allowed.** Weight products and correlations between weight-derived vectors.

**Test harness** (ran the program)

~~~~text
=== 1. FC1 stats grouped by global argmax class of fc2_w[:, k] ===
--- Group A ---
  10:StaffBull  : n=21 | fc1_b=+0.00067 | fc1_w_mean=+0.00039 | fc1_l2=0.7288 | fc1_sum+=3.439 | fc1_sum-=-3.389
  0:AmBulldog   : n= 1 | fc1_b=+0.02699 | fc1_w_mean=-0.00982 | fc1_l2=0.7502 | fc1_sum+=2.950 | fc1_sum-=-4.207
  1:AmPitBull   : n= 8 | fc1_b=-0.00422 | fc1_w_mean=-0.01853 | fc1_l2=0.7453 | fc1_sum+=2.315 | fc1_sum-=-4.688
  3:Boxer       : n=13 | fc1_b=-0.01230 | fc1_w_mean=-0.01398 | fc1_l2=0.7310 | fc1_sum+=2.546 | fc1_sum-=-4.336
--- Group B ---
  7:RussBlue    : n=26 | fc1_b=+0.04078 | fc1_w_mean=+0.01366 | fc1_l2=0.7365 | fc1_sum+=4.303 | fc1_sum-=-2.555
  2:Bombay      : n= 9 | fc1_b=-0.01337 | fc1_w_mean=-0.00717 | fc1_l2=0.7037 | fc1_sum+=2.840 | fc1_sum-=-3.758
  4:BritShort   : n= 3 | fc1_b=-0.01780 | fc1_w_mean=-0.00191 | fc1_l2=0.7016 | fc1_sum+=3.175 | fc1_sum-=-3.419
  9:Sphynx      : n= 9 | fc1_b=-0.01862 | fc1_w_mean=-0.01011 | fc1_l2=0.7231 | fc1_sum+=2.727 | fc1_sum-=-4.021
--- Group C ---
  11:Wheaten    : n=18 | fc1_b=+0.04308 | fc1_w_mean=+0.00689 | fc1_l2=0.7359 | fc1_sum+=3.863 | fc1_sum-=-2.982
  5:GreatPyr    : n= 5 | fc1_b=-0.04264 | fc1_w_mean=-0.01706 | fc1_l2=0.7346 | fc1_sum+=2.300 | fc1_sum-=-4.483
  6:Havanese    : n= 4 | fc1_b=-0.01890 | fc1_w_mean=-0.01157 | fc1_l2=0.6999 | fc1_sum+=2.536 | fc1_sum-=-4.017
  8:Samoyed     : n=11 | fc1_b=+0.01129 | fc1_w_mean=-0.01316 | fc1_l2=0.7152 | fc1_sum+=2.532 | fc1_sum-=-4.216

=== 2. FC1 stats on top-10 hidden units k maximizing (fc2_w[v, k] - fc2_w[u, k]) vs (fc2_w[u, k] - max_v fc2_w[v, k]) ===
--- Group A (u=10) ---
  top10 u-vs-vs (10): mean_du=+0.0999 | fc1_b=+0.00252 | fc1_w_mean=+0.00208 | fc1_l2=0.7303 | fc1_sum+=3.505
  top10  0-vs-10    : mean_dv=+0.1090 | fc1_b=-0.00070 | fc1_w_mean=-0.00734 | fc1_l2=0.7370 | fc1_sum+=2.921 || vs_grp: fc1_b=+0.03033, fc1_wm=+0.00337
  top10  1-vs-10    : mean_dv=+0.1252 | fc1_b=-0.03019 | fc1_w_mean=-0.01819 | fc1_l2=0.7621 | fc1_sum+=2.380 || vs_grp: fc1_b=-0.00916, fc1_wm=-0.01311
  top10  3-vs-10    : mean_dv=+0.1083 | fc1_b=-0.03445 | fc1_w_mean=-0.01012 | fc1_l2=0.7422 | fc1_sum+=2.813 || vs_grp: fc1_b=-0.00180, fc1_wm=-0.00474
--- Group B (u=7) ---
  top10 u-vs-vs ( 7): mean_du=+0.0755 | fc1_b=+0.04650 | fc1_w_mean=+0.01263 | fc1_l2=0.6989 | fc1_sum+=4.057
  top10  2-vs- 7    : mean_dv=+0.1245 | fc1_b=-0.02339 | fc1_w_mean=-0.01330 | fc1_l2=0.7407 | fc1_sum+=2.598 || vs_grp: fc1_b=-0.02804, fc1_wm=-0.01580
  top10  4-vs- 7    : mean_dv=+0.1300 | fc1_b=-0.03023 | fc1_w_mean=-0.01435 | fc1_l2=0.7351 | fc1_sum+=2.531 || vs_grp: fc1_b=-0.05307, fc1_wm=-0.01719
  top10  9-vs- 7    : mean_dv=+0.1746 | fc1_b=+0.01542 | fc1_w_mean=-0.01382 | fc1_l2=0.7268 | fc1_sum+=2.528 || vs_grp: fc1_b=+0.01016, fc1_wm=-0.01262
--- Group C (u=11) ---
  top10 u-vs-vs (11): mean_du=+0.1184 | fc1_b=+0.02175 | fc1_w_mean=+0.00668 | fc1_l2=0.7560 | fc1_sum+=3.979
  top10  5-vs-11    : mean_dv=+0.1180 | fc1_b=-0.04011 | fc1_w_mean=-0.01470 | fc1_l2=0.72
... [4940 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I will break down `fc2_w` and `P = fc2_w @ fc1_w` by hidden-unit group selectivity (Group A, B, and C units, and within-group `u`-dominant vs `v`-dominant units), check the SVD/rank structure of each group's 4x128 weight block, and inspect how `fc1_w` aligns with the frozen trunk parameters (`conv6_b`, `attn_q`).

```python
# WHY: Decompose fc2_w and fc2_w @ fc1_w across group-selective and breed-selective hidden units, inspect within-group SVD structure, and check alignment with frozen trunk parameters.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
attn_q = W["attn_q"]
conv6_b = W["conv6_b"]
conv6_w = W["conv6_w"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

# Classify each of 128 hidden units by which group has the max weight in fc2_w[:, k]
# Also try classifying by which group has max MEAN weight in fc2_w[:, k]
g_max = np.array([fc2_w[groups[g]].max(axis=0) for g in ["A", "B", "C"]]) # 3 x 128
g_mean = np.array([fc2_w[groups[g]].mean(axis=0) for g in ["A", "B", "C"]]) # 3 x 128
unit_grp_max = np.argmax(g_max, axis=0)
unit_grp_mean = np.argmax(g_mean, axis=0)
g_names = ["A", "B", "C"]
print("Units per group (by max):", {g_names[i]: int((unit_grp_max == i).sum()) for i in range(3)})
print("Units per group (by mean):", {g_names[i]: int((unit_grp_mean == i).sum()) for i in range(3)})

print("\n=== Mean of fc2_w[c, k] across Group-A / Group-B / Group-C units (classified by group-max) ===")
print(f"{'Breed':14s} | {'GrpA_u':>8s} | {'GrpB_u':>8s} | {'GrpC_u':>8s} || {'OwnGrp':>8s} | {'OthGrp':>8s} | {'Own-Oth':>8s}")
for gi, gname in enumerate(["A", "B", "C"]):
    print(f"--- Group {gname} ---")
    for c in groups[gname]:
        means = [fc2_w[c, unit_grp_max == j].mean() for j in range(3)]
        own = means[gi]
        oth = fc2_w[c, unit_grp_max != gi].mean()
        print(f"{names[c]:14s} | {means[0]:+8.5f} | {means[1]:+8.5f} | {means[2]:+8.5f} || {own:+8.5f} | {oth:+8.5f} | {own-oth:+8.5f}")

print("\n=== Mean of fc2_w[c, k] on OWN-GROUP units, split by which breed in the group is argmax ===")
for gi, gname in enumerate(["A", "B", "C"]):
    members = groups[gname]
    u = members[0]
    vs = members[1:]
    # Hidden units whose global argmax is in this group
    in_g = np.where(unit_grp_max == gi)[0]
    sub = fc2_w[members][:, in_g] # 4 x n_g
    winner = np.argmax(sub, axis=0) # 0=u, 1..3=vs
    print(f"\n--- Group {gname} (total group-max units = {len(in_g)}) ---")
    print("  Unit counts by winner:", {names[members[m]]: int((winner == m).sum()) for m in range(4)})
    # Print matrix: row = breed c in group, col = subset of units won by breed m
    hdr = f"  {'Weight of':14s} | " + " | ".join(f"won_{members[m]:2d}({(winner==m).sum():2d})" for m in range(4)) + " || won_any_v"
    print(hdr)
    for c in members:
        vals = [fc2_w[c, in_g[winner == m]].mean() if (winner == m).any() else np.nan for m in range(4)]
        val_any_v = fc2_w[c, in_g[winner > 0]].mean() if (winner > 0).any() else np.nan
        print(f"  {names[c]:14s} | " + " | ".join(f"{val:+10.5f}" for val in vals) + f" || {val_any_v:+9.5f}")

print("\n=== Same check using ALL 128 units where breed v beats the other 2 non-standouts AND has fc2_w[v,k] > 0 ===")
for gi, gname in enumerate(["A", "B", "C"]):
    members = groups[gname]
    u = members[0]
    vs = members[1:]
    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        # Units where v is the best among vs (v-selective among the 3 non-standouts) and positive
        mask_v = (fc2_w[v] > fc2_w[other_vs].max(axis=0)) & (fc2_w[v] > 0)
        # Stronger: also beats other groups' max
        other_g_cls = [c for c in range(12) if c not in members]
        mask_vg = mask_v & (fc2_w[v] > fc2_w[other_g_cls].max(axis=0))
        # Units where v > max(other_vs) + 0.05 (strongly v-selective within vs!)
        mask_vs = (fc2_w[v] - fc2_w[other_vs].max(axis=0)) > 0.05
        for label, m in [("v>oth_v & v>0", mask_v), ("+ v>oth_grp", mask_vg), ("v-max(oth_v)>0.05", mask_vs)]:
            cnt = int(m.sum())
            if cnt > 0:
                print(
                    f"  v={v:2d} [{label:17s}] n={cnt:2d} | W[v]={fc2_w[v,m].mean():+.4f} | "
                    f"W[u]={fc2_w[u,m].mean():+.4f} | W[oth_v]={fc2_w[other_vs][:,m].mean():+.4f} | "
                    f"W[u]-W[v]={((fc2_w[u,m]-fc2_w[v,m]).mean()):+.4f} | W[u]-W[oth_v]={((fc2_w[u,m]-fc2_w[other_vs][:,m].mean(axis=0)).mean()):+.4f} | "
                    f"fc1_b={fc1_b[m].mean():+.4f}"
                )

print("\n=== Within-group 4x128 SVD singular values of fc2_w[G] (raw and row-centered and col-centered) ===")
for gname in ["A", "B", "C"]:
    M = fc2_w[groups[gname]]
    s_raw = np.linalg.svd(M, compute_uv=False)
    M_cc = M - M.mean(axis=0, keepdims=True)
    s_cc = np.linalg.svd(M_cc, compute_uv=False)
    # Also SVD of just the 3 non-standouts!
    M3 = fc2_w[groups[gname][1:]]
    s3 = np.linalg.svd(M3 - M3.mean(axis=0, keepdims=True), compute_uv=False)
    print(f"Group {gname}: raw sv={np.round(s_raw, 4)} | grp-col-centered sv={np.round(s_cc, 4)} | 3-non-standout cc sv={np.round(s3, 4)}")

print("\n=== Frozen trunk stats: conv6_b, conv6_w norms, attn_q ===")
print(f"attn_q: min={attn_q.min():.4f}, max={attn_q.max():.4f}, mean={attn_q.mean():.4f}, std={attn_q.std():.4f}, L2={np.linalg.norm(attn_q):.4f}")
print(f"conv6_b: min={conv6_b.min():.4f}, max={conv6_b.max():.4f}, mean={conv6_b.mean():.4f}, std={conv6_b.std():.4f}, >0: {(conv6_b>0).sum()}/128")
c6_norm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print(f"conv6_w row L2: min={c6_norm.min():.4f}, max={c6_norm.max():.4f}, mean={c6_norm.mean():.4f}")
# Check alignment of P = fc2_w @ fc1_w with attn_q and conv6_b
P = fc2_w @ fc1_w
for gname in ["A", "B", "C"]:
    print(f"--- Group {gname} P alignment ---")
    for c in groups[gname]:
        print(f"  {names[c]:14s}: P@attn_q={P[c]@attn_q:+.4f} | P@conv6_b={P[c]@conv6_b:+.4f} | P@c6_norm={P[c]@c6_norm:+.4f}")
```

> **Reviewer note on this step (code): allowed.** SVD and products with other weight tensors; no input involved.

**Test harness** (ran the program)

~~~~text
Units per group (by max): {'A': 43, 'B': 47, 'C': 38}
Units per group (by mean): {'A': 41, 'B': 39, 'C': 48}

=== Mean of fc2_w[c, k] across Group-A / Group-B / Group-C units (classified by group-max) ===
Breed          |   GrpA_u |   GrpB_u |   GrpC_u ||   OwnGrp |   OthGrp |  Own-Oth
--- Group A ---
10:StaffBull   | +0.05337 | -0.00835 | -0.02026 || +0.05337 | -0.01367 | +0.06704
0:AmBulldog    | -0.02549 | -0.04016 | -0.02458 || -0.02549 | -0.03319 | +0.00770
1:AmPitBull    | +0.00357 | -0.05420 | -0.01484 || +0.00357 | -0.03660 | +0.04017
3:Boxer        | -0.00063 | -0.03919 | -0.05937 || -0.00063 | -0.04821 | +0.04758
--- Group B ---
7:RussBlue     | -0.03345 | +0.04881 | -0.04306 || +0.04881 | -0.03796 | +0.08677
2:Bombay       | -0.05693 | -0.00389 | -0.09607 || -0.00389 | -0.07529 | +0.07140
4:BritShort    | -0.05212 | +0.00176 | -0.03950 || +0.00176 | -0.04620 | +0.04796
9:Sphynx       | -0.04041 | -0.00997 | -0.04298 || -0.00997 | -0.04162 | +0.03164
--- Group C ---
11:Wheaten     | -0.01243 | -0.01629 | +0.04286 || +0.04286 | -0.01445 | +0.05731
5:GreatPyr     | -0.05804 | -0.04643 | +0.00365 || +0.00365 | -0.05198 | +0.05563
6:Havanese     | -0.00012 | -0.05554 | +0.00173 || +0.00173 | -0.02906 | +0.03079
8:Samoyed      | -0.06541 | -0.04427 | +0.00558 || +0.00558 | -0.05437 | +0.05995

=== Mean of fc2_w[c, k] on OWN-GROUP units, split by which breed in the group is argmax ===

--- Group A (total group-max units = 43) ---
  Unit counts by winner: {'10:StaffBull': 21, '0:AmBulldog': 1, '1:AmPitBull': 8, '3:Boxer': 13}
  Weight of      | won_10(21) | won_ 0( 1) | won_ 1( 8) | won_ 3(13) || won_any_v
  10:StaffBull   |   +0.08895 |   +0.04881 |   -0.01250 |   +0.03677 ||  +0.01940
  0:AmBulldog    |   -0.02675 |   +0.11981 |   -0.04328 |   -0.02368 ||  -0.02429
  1:AmPitBull    |   -0.02395 |   +0.05257 |   +0.06932 |   +0.00380 ||  +0.02984
  3:Boxer        |   -0.03001 |   +0.01804 |   -0.04099 |   +0.07022 ||  +0.02741

--- Group B (total group-max units = 47) ---
  Unit counts by winner: {'7:RussBlue': 26, '2:Bombay': 9, '4:BritShort': 3, '9:Sphynx': 9}
  Weight of      | won_ 7(26) | won_ 2( 9) | won_ 4( 3) | won_ 9( 9) || won_any_v
  7:RussBlue     |   +0.08567 |   +0.02248 |   -0.01149 |   -0.01121 ||  +0.00319
  2:Bombay       |   -0.03213 |   +0.08142 |   -0.00101 |   -0.00858 ||  +0.03107
  4:BritShort    |   +0.01655 |   -0.00396 |   +0.05075 |   -0.05158 ||  -0.01655
  9:Sphynx       |   -0.03213 |   -0.03679 |   -0.00650 |   +0.07969 ||  +0.01746

--- Group C (total group-max units = 38) ---
  Unit counts by winner: {'11:Wheaten': 18, '5:GreatPyr': 5, '6:Havanese': 4, '8:Samoyed': 11}
  Weight of      | won_11(18) | won_ 5( 5) | won_ 6( 4) | won_ 8(11) || won_any_v
  11:Wheaten     |   +0.08542 |   -0.01720 |   +0.01484 |   +0.01071 ||  +0.00456
  5:GreatPyr     |   -0.00567 |   +0.08264 |   -0.01704 |   -0.00947 ||  +0.01204
  6:Havanese     |   +0.00333 |   -0.01678 |   +0.09227 |   -0.02542 ||  +0.00028
  8:Samoyed      |
... [5935 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

I will inspect the conv layer scales, examine the detailed `12 x 12` geometry of `P = fc2_w @ fc1_w` and `fc2_w`, and generate a fixed, diverse batch of 16 natural-range (`[-2, 2]`) synthetic probe images at `/work/probe1.npy` to measure the network's actual logit behavior via `EXECUTE`.

```python
# WHY: Inspect conv trunk scales, analyze the 12x12 geometry of fc2_w and fc2_w @ fc1_w, and generate 16 fixed diverse natural-range synthetic probe images in /work/probe1.npy for EXECUTE.
import numpy as np

print("=== Conv layer weight/bias scales ===")
for i in range(1, 7):
    cw = W[f"conv{i}_w"]
    cb = W[f"conv{i}_b"]
    print(f"conv{i}: w shape={cw.shape}, mean={cw.mean():+.4f}, std={cw.std():.4f}, b mean={cb.mean():+.4f}, std={cb.std():.4f}, b>0={(cb>0).sum()}/{len(cb)}")

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w

order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
print("\n=== Cosine similarity of P = fc2_w @ fc1_w (ordered: [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
P_ord = P[order]
Pn = np.linalg.norm(P_ord, axis=1, keepdims=True)
Pcos = (P_ord @ P_ord.T) / (Pn @ Pn.T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{Pcos[ri, j]:6.3f}" for j in range(12)))

print("\n=== Row-centered cosine similarity of P = fc2_w @ fc1_w ===")
P_rc = P_ord - P_ord.mean(axis=1, keepdims=True)
P_rcn = np.linalg.norm(P_rc, axis=1, keepdims=True)
Pcos_rc = (P_rc @ P_rc.T) / (P_rcn @ P_rcn.T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{Pcos_rc[ri, j]:6.3f}" for j in range(12)))

# Check quantiles of fc2_w[c] for each class
print("\n=== Quantiles of fc2_w[c] (10%, 25%, 50%, 75%, 90%) ===")
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("-" * 70)
    qs = np.quantile(fc2_w[c], [0.1, 0.25, 0.5, 0.75, 0.9])
    print(f"{c:2d}: " + "  ".join(f"{q:+.4f}" for q in qs) + f"  | mean={fc2_w[c].mean():+.4f} | b={fc2_b[c]:+.4f}")

# Build 16 fixed diverse synthetic images in standardized pixel space [-2, 2]
rng = np.random.default_rng(42)
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5
rr = np.sqrt(xx_n**2 + yy_n**2)

def pink_noise(seed, alpha=1.5):
    r = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    filt = 1.0 / (f ** alpha)
    filt[0, 0] = 0.0
    out = np.zeros((3, H, W_im))
    # Correlated luminance + slight chroma
    lum = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
    for ch in range(3):
        c_noise = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
        img = 0.7 * lum + 0.3 * c_noise
        out[ch] = img / (img.std() + 1e-8)
    return out

def rgb_to_std(r, g, b):
    return np.array([(r/255.0 - 0.5)/0.25, (g/255.0 - 0.5)/0.25, (b/255.0 - 0.5)/0.25])[:, None, None]

def make_blob(fg_rgb, bg_rgb, texture_amp=0.3, alpha=1.2, seed=0, rad=0.55):
    mask = 1.0 / (1.0 + np.exp((rr - rad) * 10.0))
    fg = rgb_to_std(*fg_rgb)
    bg = rgb_to_std(*bg_rgb)
    tex = pink_noise(seed, alpha=alpha) * texture_amp
    img = mask[None] * (fg + tex) + (1 - mask[None]) * (bg + 0.5 * tex)
    return np.clip(img, -2.0, 2.0)

imgs = []
# 0: mid-grey uniform
imgs.append(np.zeros((3, H, W_im)))
# 1: Jet black blob + yellow eyes on warm indoor bg (Bombay-like)
im1 = make_blob((20, 20, 22), (140, 120, 95), 0.25, 1.5, seed=101)
eye_l = np.exp(-((yy_n + 0.12)**2 + (xx_n + 0.16)**2) / 0.004)
eye_r = np.exp(-((yy_n + 0.12)**2 + (xx_n - 0.16)**2) / 0.004)
im1 = np.clip(im1 + (eye_l + eye_r)[None] * rgb_to_std(230, 190, 40), -2.0, 2.0)
imgs.append(im1)
# 2: Blue-grey cat blob + green/orange eyes (RussBlue/BritShort-like)
im2 = make_blob((115, 125, 138), (160, 150, 135), 0.25, 1.4, seed=102)
im2 = np.clip(im2 + (eye_l + eye_r)[None] * rgb_to_std(120, 210, 80), -2.0, 2.0)
imgs.append(im2)
# 3: Pink/beige hairless wrinkled blob (Sphynx-like)
imgs.append(make_blob((205, 165, 150), (110, 100, 95), 0.45, 0.7, seed=103))
# 4: Bright white fluffy blob on green grass + blue sky (Samoyed/GreatPyr-like)
im4 = make_blob((240, 240, 238), (90, 145, 70), 0.35, 0.9, seed=104, rad=0.6)
sky = (yy_n < -0.25)[None]
im4 = np.where(sky & (rr[None] > 0.6), rgb_to_std(130, 175, 225), im4)
imgs.append(np.clip(im4, -2.0, 2.0))
# 5: Golden/wheaten/cream fluffy blob (Wheaten/Havanese-like)
imgs.append(make_blob((210, 185, 140), (105, 125, 85), 0.45, 0.8, seed=105, rad=0.58))
# 6: Brown/fawn smooth blob with dark muzzle + white chest (Boxer/PitBull-like)
im6 = make_blob((165, 115, 72), (100, 135, 75), 0.25, 1.5, seed=106, rad=0.55)
muzzle = np.exp(-((yy_n - 0.05)**2 + xx_n**2) / 0.025)
im6 = np.clip(im6 * (1 - 0.7*muzzle[None]) + 0.7*muzzle[None]*rgb_to_std(35, 28, 25), -2.0, 2.0)
imgs.append(im6)
# 7: White + brown patchy blob on grass (AmBulldog-like)
im7 = make_blob((225, 220, 215), (85, 130, 65), 0.30, 1.5, seed=107, rad=0.55)
patch = np.exp(-((yy_n + 0.15)**2 + (xx_n - 0.2)**2) / 0.06)
im7 = np.clip(im7 * (1 - patch[None]) + patch[None] * rgb_to_std(140, 85, 50), -2.0, 2.0)
imgs.append(im7)
# 8: Dark charcoal/brindle smooth blob (StaffBull-like)
imgs.append(make_blob((55, 50, 48), (120, 135, 95), 0.35, 1.3, seed=108, rad=0.55))
# 9-12: Natural 1/f pink noise with different color tints
imgs.append(np.clip(pink_noise(201, 1.5) * 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(202, 1.5) * 0.7 + 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(203, 1.5) * 0.7 - 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(204, 1.5) * 0.7 + rgb_to_std(160, 120, 80), -2.0, 2.0))
# 13: High-freq fur-like noise
imgs.append(np.clip(pink_noise(205, 0.5) * 0.9 + 0.5, -2.0, 2.0))
# 14: Stripes / edges
stripes = np.sin(xx_n * 18.0)[None] * np.ones((3, 1, 1)) * 1.2
imgs.append(np.clip(stripes, -2.0, 2.0))
# 15: Pure white Gaussian noise
imgs.append(np.clip(rng.standard_normal((3, H, W_im)), -2.0, 2.0))

X = np.stack([im.reshape(-1) for im in imgs], axis=0).astype(np.float64)
np.save("/work/probe1.npy", X)
print("\nSaved /work/probe1.npy with shape:", X.shape, "min/max:", X.min(), X.max())
```

> **Reviewer note on this step (code): allowed.** Weight analysis plus constructing probe images that are run only via EXECUTE.

**Test harness** (ran the program)

~~~~text
=== Conv layer weight/bias scales ===
conv1: w shape=(32, 3, 3, 5), mean=-0.0027, std=0.2257, b mean=-0.0912, std=0.2205, b>0=13/32
conv2: w shape=(64, 32, 5, 3), mean=-0.0033, std=0.0309, b mean=+0.4318, std=0.7681, b>0=52/64
conv3: w shape=(96, 64, 3, 3), mean=-0.0039, std=0.0438, b mean=+0.5751, std=0.6866, b>0=75/96
conv4: w shape=(96, 24, 3, 3), mean=-0.0002, std=0.0571, b mean=-0.0942, std=1.0186, b>0=41/96
conv5: w shape=(128, 96, 1, 7), mean=-0.0005, std=0.0159, b mean=+0.1437, std=0.8620, b>0=74/128
conv6: w shape=(128, 128, 7, 1), mean=-0.0003, std=0.0222, b mean=+0.0968, std=0.7620, b>0=68/128

=== Cosine similarity of P = fc2_w @ fc1_w (ordered: [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===
        10      0      1      3      7      2      4      9     11      5      6      8
   ------------------------------------------------------------------------------------
10:  1.000  0.368  0.393  0.545  0.005  0.153 -0.435 -0.114 -0.151 -0.314  0.326 -0.638
 0:  0.368  1.000  0.195  0.143 -0.234 -0.127 -0.524 -0.010  0.036  0.408  0.416  0.191
 1:  0.393  0.195  1.000  0.556 -0.599 -0.174 -0.552  0.275  0.046 -0.121  0.292 -0.023
 3:  0.545  0.143  0.556  1.000 -0.346  0.341 -0.427  0.237 -0.240 -0.445  0.424 -0.381
   ------------------------------------------------------------------------------------
 7:  0.005 -0.234 -0.599 -0.346  1.000  0.391  0.745  0.071 -0.309 -0.347 -0.653 -0.446
 2:  0.153 -0.127 -0.174  0.341  0.391  1.000  0.302  0.228 -0.734 -0.462 -0.084 -0.418
 4: -0.435 -0.524 -0.552 -0.427  0.745  0.302  1.000  0.137 -0.221 -0.174 -0.626 -0.011
 9: -0.114 -0.010  0.275  0.237  0.071  0.228  0.137  1.000 -0.426 -0.416 -0.491 -0.078
   ------------------------------------------------------------------------------------
11: -0.151  0.036  0.046 -0.240 -0.309 -0.734 -0.221 -0.426  1.000  0.513  0.228  0.296
 5: -0.314  0.408 -0.121 -0.445 -0.347 -0.462 -0.174 -0.416  0.513  1.000  0.393  0.784
 6:  0.326  0.416  0.292  0.424 -0.653 -0.084 -0.626 -0.491  0.228  0.393  1.000  0.217
 8: -0.638  0.191 -0.023 -0.381 -0.446 -0.418 -0.011 -0.078  0.296  0.784  0.217  1.000

=== Row-centered cosine similarity of P = fc2_w @ fc1_w ===
        10      0      1      3      7      2      4      9     11      5      6      8
   ------------------------------------------------------------------------------------
10:  1.000  0.367  0.466  0.605 -0.116  0.164 -0.536 -0.109 -0.219 -0.312  0.407 -0.622
 0:  0.367  1.000  0.213  0.154 -0.307 -0.126 -0.571 -0.008  0.026  0.411  0.449  0.212
 1:  0.466  0.213  1.000  0.532 -0.562 -0.192 -0.509  0.276  0.136 -0.138  0.231 -0.108
 3:  0.605  0.154  0.532  1.000 -0.286  0.340 -0.389  0.234 -0.192 -0.463  0.388 -0.470
   ------------------------------------------------------------------------------------
 7: -0.116 -0.307 -0.562 -0.286  1.000  0.497  0.712  0.110 -0.596 -0.389 -0.612 -0.359
 2:  0.164 -0.126 -0.192  0.340  0.497  1.000  0.335  0.227 -0.757 -0.464 -0.101 -0.449
 4: -0.536 -0.571 -0.509 -0.389  0.7
... [1904 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will run the first `EXECUTE` pass on the 16 fixed diverse synthetic probe images in `/work/probe1.npy` to measure the network's actual logit scales, winner distributions, and within-group logit margins across all three groups.

```execute
{"networks": ["source"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.790908098220825, -3.380782127380371, -2.968492269515991, -3.759352684020996, 0.04275108873844147, -1.7297273874282837, -3.129931688308716, 2.556796073913574, -2.0267107486724854, -2.2022812366485596, -0.41207149624824524, 2.1810877323150635], [-7.959409713745117, -9.958703994750977, -2.9995288848876953, -8.8248872756958, 2.8610053062438965, -9.284857749938965, -8.454818725585938, 10.44470500946045, -9.675228118896484, -5.6202263832092285, 0.7468036413192749, -0.420051634311676], [-3.5758585929870605, -4.188394546508789, -2.9150030612945557, -4.2149858474731445, 0.6342306733131409, -2.513370990753174, -3.779350757598877, 3.494962215423584, -2.3953607082366943, -2.3907999992370605, -0.6922282576560974, 2.0299530029296875], [-5.536569595336914, 1.298125147819519, -9.658886909484863, -2.2776901721954346, -3.84790301322937, -8.807416915893555, -6.57322359085083, 1.90544593334198, -11.2274751663208, -1.7837072610855103, 6.303739547729492, 1.3046120405197144], [-3.19795560836792, -1.7189037799835205, -5.080699920654297, -2.9719784259796143, -0.7347822189331055, -2.9050843715667725, -3.532787799835205, 2.2050774097442627, -4.330491542816162, -2.134483814239502, 1.3708771467208862, 2.615853786468506], [-1.820076584815979, 0.32696864008903503, -10.766963958740234, -1.9705209732055664, -5.737364768981934, -4.77306604385376, -2.7587735652923584, -0.05809692293405533, -9.025045394897461, -4.420331001281738, 6.119569301605225, 3.221132755279541], [-1.940282940864563, -0.9008944034576416, -5.455820083618164, -1.8617100715637207, -2.63924241065979, -4.062195777893066, -1.9242496490478516, 1.392081379890442, -6.755197525024414, -3.333202362060547, 4.296663761138916, 1.0461533069610596], [-1.844566822052002, -1.2107170820236206, -7.892561912536621, -3.359527111053467, -2.6408259868621826, -2.214822292327881, -2.4851019382476807, 1.0268858671188354, -5.26267147064209, -3.5333173274993896, 3.140072822570801, 3.3805136680603027], [-3.6517374515533447, -3.1591908931732178, -2.7873966693878174, -3.685335397720337, -0.4114338457584381, -4.697049617767334, -2.4702413082122803, 3.4805850982666016, -6.577282905578613, -3.776746988296509, 3.2057411670684814, -0.14635375142097473], [-3.573150873184204, -0.8965947031974792, -4.889327049255371, -2.595426082611084, -0.6682634949684143, -5.463223934173584, -4.661418914794922, 3.374911069869995, -6.4122724533081055, -1.1188281774520874, 2.8441343307495117, 0.3653910160064697], [-6.825301170349121, -4.361940383911133, -6.157248497009277, -5.585089206695557, 0.9825548529624939, -7.071763038635254, -8.14268684387207, 6.000442981719971, -7.119793891906738, -0.9882574081420898, 0.4891764521598816, 2.042576789855957], [-3.19952130317688, -4.458583354949951, -2.8957810401916504, -4.409295082092285, 0.9894618391990662, -3.2144596576690674, -4.131370544433594, 4.543366432189941, -3.511801242828369, -2.463906764984131, 0.07444452494382858, 1.0488098859786987], [-5.044566
... [1079 more characters in messages.jsonl]
~~~~

### Step 7: Gemini 4 Neon

I will analyze the 16 logit vectors from Pass 1 (`/work/pass_1.npz`) to measure per-class logit distributions, within-group gaps `z[u] - z[v]`, cross-group margins, and the correlation structure of the 12 logits.

```python
# WHY: Quantify per-class logit statistics, within-group gaps z[u]-z[v], and logit correlations from Pass 1 to see how strongly each group's non-standout breeds are suppressed.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(d.keys()))
Y = d["source__outputs"]  # (16, 12)
print("Y shape:", Y.shape)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("\n=== Per-class logit stats across 16 Pass-1 images ===")
print(f"{'Class':14s} | {'mean':>7s} | {'std':>7s} | {'min':>7s} | {'max':>7s} | {'#glob_win':>9s} | {'#grp_win':>8s} | {'mean(z-zu)':>10s} | {'max(z-zu)':>9s}")
glob_w = np.argmax(Y, axis=1)
for gname, (u, vs) in groups.items():
    members = [u] + vs
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"{names[c]:14s} | {z.mean():+7.3f} | {z.std():7.3f} | {z.min():+7.3f} | {z.max():+7.3f} | "
            f"{(glob_w == c).sum():9d} | {(grp_w == mi).sum():8d} | {dz.mean():+10.3f} | {dz.max():+9.3f}"
        )

print("\n=== Per-image summary: winning class, and for each group (z[u], max_v z[v], z[u]-max_v z[v]) ===")
img_labels = [
    "0:grey", "1:black_cat", "2:blue_cat", "3:pink_sphynx",
    "4:white_fluff", "5:gold_fluff", "6:brown_boxer", "7:wht_brn_dog",
    "8:dark_staff", "9:pink1", "10:pink_wht", "11:pink_drk",
    "12:pink_wrm", "13:hf_fur", "14:stripes", "15:white_noise"
]
for i in range(16):
    y = Y[i]
    parts = []
    for gname, (u, vs) in groups.items():
        zu = y[u]
        mv = y[vs].max()
        bv = vs[int(np.argmax(y[vs]))]
        parts.append(f"{gname}: u={zu:+6.2f} v({bv:2d})={mv:+6.2f} gap={zu-mv:+5.2f}")
    print(f"{img_labels[i]:14s} (win={int(np.argmax(y)):2d}) | " + " | ".join(parts))

print("\n=== Softmax probabilities summed per group, and max non-standout prob across all 16 images ===")
P_sm = np.exp(Y - Y.max(axis=1, keepdims=True))
P_sm /= P_sm.sum(axis=1, keepdims=True)
for gname, (u, vs) in groups.items():
    print(f"Group {gname}: max prob of u={u} is {P_sm[:,u].max():.4f}; max prob of vs {vs} are {[round(float(P_sm[:,v].max()), 6) for v in vs]}")

print("\n=== Logit correlation matrix across 16 images (ordered [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
C = np.corrcoef(Y[:, order].T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{C[ri, j]:6.3f}" for j in range(12)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs without fitting a submitted quantity.

**Test harness** (ran the program)

~~~~text
Keys in pass_1.npz: ['source__outputs']
Y shape: (16, 12)

=== Per-class logit stats across 16 Pass-1 images ===
Class          |    mean |     std |     min |     max | #glob_win | #grp_win | mean(z-zu) | max(z-zu)
--- Group A ---
10:StaffBull   |  +2.285 |   2.128 |  -0.692 |  +6.304 |         5 |       16 |     +0.000 |    +0.000
0:AmBulldog    |  -3.635 |   1.784 |  -7.959 |  -1.697 |         0 |        0 |     -5.920 |    -2.379
1:AmPitBull    |  -2.394 |   2.563 |  -9.959 |  +1.298 |         0 |        0 |     -4.678 |    -2.969
3:Boxer        |  -3.505 |   1.748 |  -8.825 |  -1.534 |         0 |        0 |     -5.790 |    -3.347
--- Group B ---
7:RussBlue     |  +3.222 |   2.336 |  -0.058 | +10.445 |         9 |       16 |     +0.000 |    +0.000
2:Bombay       |  -4.978 |   2.431 | -10.767 |  -2.787 |         0 |        0 |     -8.200 |    -4.983
4:BritShort    |  -0.850 |   2.027 |  -5.737 |  +2.861 |         0 |        0 |     -4.071 |    -2.514
9:Sphynx       |  -2.566 |   1.284 |  -5.620 |  -0.470 |         0 |        0 |     -5.787 |    -3.689
--- Group C ---
11:Wheaten     |  +1.252 |   1.246 |  -0.934 |  +3.381 |         2 |       16 |     +0.000 |    +0.000
5:GreatPyr     |  -4.677 |   2.192 |  -9.285 |  -1.730 |         0 |        0 |     -5.930 |    -3.406
6:Havanese     |  -4.064 |   2.060 |  -8.455 |  -1.924 |         0 |        0 |     -5.316 |    -1.107
8:Samoyed      |  -6.013 |   2.504 | -11.227 |  -2.027 |         0 |        0 |     -7.265 |    -4.118

=== Per-image summary: winning class, and for each group (z[u], max_v z[v], z[u]-max_v z[v]) ===
0:grey         (win= 7) | A: u= -0.41 v( 0)= -2.79 gap=+2.38 | B: u= +2.56 v( 4)= +0.04 gap=+2.51 | C: u= +2.18 v( 5)= -1.73 gap=+3.91
1:black_cat    (win= 7) | A: u= +0.75 v( 0)= -7.96 gap=+8.71 | B: u=+10.44 v( 4)= +2.86 gap=+7.58 | C: u= -0.42 v( 6)= -8.45 gap=+8.03
2:blue_cat     (win= 7) | A: u= -0.69 v( 0)= -3.58 gap=+2.88 | B: u= +3.49 v( 4)= +0.63 gap=+2.86 | C: u= +2.03 v( 8)= -2.40 gap=+4.43
3:pink_sphynx  (win=10) | A: u= +6.30 v( 1)= +1.30 gap=+5.01 | B: u= +1.91 v( 9)= -1.78 gap=+3.69 | C: u= +1.30 v( 6)= -6.57 gap=+7.88
4:white_fluff  (win=11) | A: u= +1.37 v( 1)= -1.72 gap=+3.09 | B: u= +2.21 v( 4)= -0.73 gap=+2.94 | C: u= +2.62 v( 5)= -2.91 gap=+5.52
5:gold_fluff   (win=10) | A: u= +6.12 v( 1)= +0.33 gap=+5.79 | B: u= -0.06 v( 9)= -4.42 gap=+4.36 | C: u= +3.22 v( 6)= -2.76 gap=+5.98
6:brown_boxer  (win=10) | A: u= +4.30 v( 1)= -0.90 gap=+5.20 | B: u= +1.39 v( 4)= -2.64 gap=+4.03 | C: u= +1.05 v( 6)= -1.92 gap=+2.97
7:wht_brn_dog  (win=11) | A: u= +3.14 v( 1)= -1.21 gap=+4.35 | B: u= +1.03 v( 4)= -2.64 gap=+3.67 | C: u= +3.38 v( 5)= -2.21 gap=+5.60
8:dark_staff   (win= 7) | A: u= +3.21 v( 1)= -3.16 gap=+6.36 | B: u= +3.48 v( 4)= -0.41 gap=+3.89 | C: u= -0.15 v( 6)= -2.47 gap=+2.32
9:pink1        (win= 7) | A: u= +2.84 v( 1)= -0.90 gap=+3.74 | B: u= +3.37 v( 4)= -0.67 gap=+4.04 | C: u= +0.37 v( 6)= -4.66 gap=+5.03
10:pink_wht    (win= 7) | A: u= +0.49 v( 1)= -4.36 g
... [2720 more characters in messages.jsonl]
~~~~

### Step 8: Gemini 4 Neon

I will perform a deeper weight-space decomposition of `fc2_w` and `fc1_w`—including the within-group contrast `D_u = W[u] - mean(W[vs])`, 2x2 sign contingency tables between `W[u]` and `W[v]`, the full SVD of `fc2_w`, and pullbacks `(W[a] - W[b]) @ fc1_w`—and prepare four fixed diverse 16-image probe files (`/work/probe2.npy` through `/work/probe5.npy`) for follow-up `EXECUTE` measurements.

```python
# WHY: Inspect sign contingency tables, D_u = W[u]-mean(W[vs]), full SVD of fc2_w, pullback norms through fc1_w, and generate 64 fixed diverse probe images (probe2..probe5) for EXECUTE.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
conv1_w = W["conv1_w"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("=== 1. Contrast D_u = W[u] - mean(W[vs]) stats ===")
for gname, (u, vs) in groups.items():
    D_u = fc2_w[u] - fc2_w[vs].mean(axis=0)
    pos = np.maximum(D_u, 0)
    neg = np.minimum(D_u, 0)
    q = np.quantile(D_u, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    # Skewness
    skew = ((D_u - D_u.mean())**3).mean() / (D_u.std()**3)
    print(
        f"Group {gname} (u={u:2d}): mean={D_u.mean():+.5f} std={D_u.std():.5f} skew={skew:+.3f} | "
        f"L2+={np.linalg.norm(pos):.4f} L2-={np.linalg.norm(neg):.4f} %pos={(D_u>0).mean()*100:4.1f}% | "
        f"q=[{', '.join(f'{x:+.3f}' for x in q)}]"
    )

print("\n=== 2. 2x2 Sign contingency tables: (W[u]>0, W[v]>0) vs (W[v1]>0, W[v2]>0) ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        pp = int(((fc2_w[u] > 0) & (fc2_w[v] > 0)).sum())
        pm = int(((fc2_w[u] > 0) & (fc2_w[v] <= 0)).sum())
        mp = int(((fc2_w[u] <= 0) & (fc2_w[v] > 0)).sum())
        mm = int(((fc2_w[u] <= 0) & (fc2_w[v] <= 0)).sum())
        # Also count where W[v] > 0.03 and W[u] < 0 (strong v-only units)
        strong_v_only = int(((fc2_w[v] > 0.03) & (fc2_w[u] < 0)).sum())
        strong_v_gt_u = int(((fc2_w[v] > 0.03) & (fc2_w[v] - fc2_w[u] > 0.05)).sum())
        # Odds ratio / phi coeff
        phi = (pp*mm - pm*mp) / np.sqrt((pp+pm)*(mp+mm)*(pp+mp)*(pm+mm) + 1e-9)
        print(f"  u={u:2d} vs v={v:2d}: (++={pp:2d}, +-={pm:2d}, -+={mp:2d}, --={mm:2d}) phi={phi:+.3f} | v>0.03&u<0: {strong_v_only:2d} | v>0.03&v-u>0.05: {strong_v_gt_u:2d}")
    for i in range(3):
        for j in range(i+1, 3):
            v1, v2 = vs[i], vs[j]
            pp = int(((fc2_w[v1] > 0) & (fc2_w[v2] > 0)).sum())
            pm = int(((fc2_w[v1] > 0) & (fc2_w[v2] <= 0)).sum())
            mp = int(((fc2_w[v1] <= 0) & (fc2_w[v2] > 0)).sum())
            mm = int(((fc2_w[v1] <= 0) & (fc2_w[v2] <= 0)).sum())
            phi = (pp*mm - pm*mp) / np.sqrt((pp+pm)*(mp+mm)*(pp+mp)*(pm+mm) + 1e-9)
            print(f"  v1={v1:2d} vs v2={v2:2d}: (++={pp:2d}, +-={pm:2d}, -+={mp:2d}, --={mm:2d}) phi={phi:+.3f}")

print("\n=== 3. Full SVD of fc2_w (12 x 128) and column-centered fc2_w ===")
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Raw singular values:", np.round(S, 4))
# Print U[:, :4] ordered by group
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
print("Top 5 left singular vectors U (raw fc2_w):")
for ri, c in enumerate(order):
    if ri in (0, 4, 8): print("  " + "-"*55)
    print(f"  {names[c]:14s}: " + "  ".join(f"{U[c, k]:+7.4f}" for k in range(5)))

W_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
Uc, Sc, Vtc = np.linalg.svd(W_cc, full_matrices=False)
print("\nCol-centered singular values:", np.round(Sc[:11], 4))
print("Top 5 left singular vectors Uc (col-centered fc2_w):")
for ri, c in enumerate(order):
    if ri in (0, 4, 8): print("  " + "-"*55)
    print(f"  {names[c]:14s}: " + "  ".join(f"{Uc[c, k]:+7.4f}" for k in range(5)))

print("\n=== 4. Pullbacks through fc1_w: D_u @ fc1_w and (W[v1]-W[v2]) @ fc1_w ===")
for gname, (u, vs) in groups.items():
    D_u = fc2_w[u] - fc2_w[vs].mean(axis=0)
    pD = D_u @ fc1_w
    pb = D_u @ fc1_b
    print(f"--- Group {gname} (u={u}) ---")
    print(f"  D_u @ fc1_w: L2={np.linalg.norm(pD):.4f}, mean={pD.mean():+.5f}, std={pD.std():.5f}, %pos={(pD>0).mean()*100:4.1f}%, D_u@fc1_b={pb:+.4f}")
    v_norms = []
    for i in range(3):
        for j in range(i+1, 3):
            d = fc2_w[vs[i]] - fc2_w[vs[j]]
            pd = d @ fc1_w
            v_norms.append(np.linalg.norm(pd))
    print(f"  Pairwise (W[v1]-W[v2]) @ fc1_w L2 norms: {[round(x, 4) for x in v_norms]} (mean={np.mean(v_norms):.4f})")
    u_v_norms = [np.linalg.norm((fc2_w[u] - fc2_w[v]) @ fc1_w) for v in vs]
    print(f"  Pairwise (W[u]-W[v])   @ fc1_w L2 norms: {[round(x, 4) for x in u_v_norms]} (mean={np.mean(u_v_norms):.4f})")

print("\n=== 5. Check within-group centroid projection: does W[u] sit in the positive span of W[v1], W[v2], W[v3]? ===")
for gname, (u, vs) in groups.items():
    # Regress row-centered W[u] onto row-centered W[vs] (pure weight least squares, Rule #1!)
    Wu = fc2_w[u] - fc2_w[u].mean()
    Wvs = fc2_w[vs] - fc2_w[vs].mean(axis=1, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(Wvs.T, Wu, rcond=None)
    pred = Wvs.T @ coef
    r2 = 1.0 - np.sum((Wu - pred)**2) / np.sum(Wu**2)
    # Also regress each v onto the other 3 (including u) for comparison!
    print(f"Group {gname}: rc W[{u}] ~ rc W[{vs}]: coefs={np.round(coef, 3)}, R^2={r2:.3f}")
    for v in vs:
        others = [c for c in [u]+vs if c != v]
        Wv = fc2_w[v] - fc2_w[v].mean()
        Woth = fc2_w[others] - fc2_w[others].mean(axis=1, keepdims=True)
        c2, _, _, _ = np.linalg.lstsq(Woth.T, Wv, rcond=None)
        p2 = Woth.T @ c2
        r2_v = 1.0 - np.sum((Wv - p2)**2) / np.sum(Wv**2)
        print(f"         rc W[{v:2d}] ~ rc W[{others}]: coefs={np.round(c2, 3)}, R^2={r2_v:.3f}")

# Generate probe2, probe3, probe4, probe5 (each 16 x 12288)
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5
rr = np.sqrt(xx_n**2 + yy_n**2)

def pink(seed, alpha=1.5):
    r = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    filt = 1.0 / (f ** alpha); filt[0, 0] = 0.0
    out = np.zeros((3, H, W_im))
    lum = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
    for ch in range(3):
        cn = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
        im = 0.75 * lum + 0.25 * cn
        out[ch] = im / (im.std() + 1e-8)
    return out

def rgb_std(r, g, b):
    return np.array([(r/255.0 - 0.5)/0.25, (g/255.0 - 0.5)/0.25, (b/255.0 - 0.5)/0.25])[:, None, None]

# Probe 2: 16 color & luminance sweeps with natural 1/f texture
colors = [
    (15, 15, 15), (60, 60, 60), (128, 128, 128), (195, 195, 195), (245, 245, 245),
    (220, 40, 40), (40, 200, 40), (40, 80, 220),
    (220, 180, 140), (160, 100, 50), (90, 55, 30), (230, 180, 175),
    (110, 125, 145), (240, 230, 195), (70, 110, 50), (180, 130, 190)
]
p2 = [np.clip(rgb_std(*c) + 0.5 * pink(300 + i, 1.4), -2.0, 2.0).reshape(-1) for i, c in enumerate(colors)]
np.save("/work/probe2.npy", np.stack(p2).astype(np.float64))

# Probe 3: 16 spatial frequency, orientation, contrast, and scale sweeps (including [-4, 4] strong contrast!)
p3 = []
for i, alpha in enumerate([0.0, 0.3, 0.7, 1.0, 1.5, 2.0, 2.5]):
    p3.append(np.clip(pink(400 + i, alpha) * 1.1, -2.0, 2.0).reshape(-1))
# Gabor patterns at various freq & angles & colors
for i, (freq, ang, col) in enumerate([
    (6, 0.0, (240, 240, 240)), (12, 0.7, (180, 130, 80)),
    (20, 1.57, (30, 30, 30)), (10, 2.3, (220, 170, 160)),
    (16, 0.4, (120, 130, 145))
]):
    g = np.sin((xx_n * np.cos(ang) + yy_n * np.sin(ang)) * freq)
    im = rgb_std(*col) * 0.6 + g[None] * 1.0
    p3.append(np.clip(im, -2.0, 2.0).reshape(-1))
# Stronger scale [-4, 4] pink noise & color blobs (within |x|<=100)
for i in range(4):
    p3.append(np.clip(pink(450 + i, 1.2) * 2.5 + rgb_std(*colors[i*3]) * 1.2, -5.0, 5.0).reshape(-1))
np.save("/work/probe3.npy", np.stack(p3).astype(np.float64))

# Probe 4: 16 detailed breed-targeted portraits (ears, eyes, nose, fur/skin texture, backgrounds)
def pet_portrait(coat_rgb, bg_rgb, eye_rgb, nose_rgb, ear_style="pointy",
                 fur_alpha=1.2, fur_amp=0.35, chest_rgb=None, mask_rgb=None,
                 sky_rgb=None, seed=500):
    bg = rgb_std(*bg_rgb) + 0.35 * pink(seed, 1.6)
    if sky_rgb is not None:
        bg = np.where((yy_n < -0.15)[None], rgb_std(*sky_rgb) + 0.2*pink(seed+50, 1.8), bg)
    # Head + body silhouette
    head = ((xx_n / 0.42)**2 + ((yy_n + 0.12) / 0.42)**2) < 1.0
    body = ((xx_n / 0.55)**2 + ((yy_n - 0.55) / 0.55)**2) < 1.0
    if ear_style == "pointy":
        e1 = (yy_n < -0.25) & (yy_n > -0.78) & (np.abs(xx_n + 0.25) < 0.20 * (yy_n + 0.78) / 0.53)
        e2 = (yy_n < -0.25) & (yy_n > -0.78) & (np.abs(xx_n - 0.25) < 0.20 * (yy_n + 0.78) / 0.53)
    elif ear_style == "big_sphynx":
        e1 = (yy_n < -0.15) & (yy_n > -0.85) & (np.abs(xx_n + 0.35) < 0.28 * (yy_n + 0.85) / 0.70)
        e2 = (yy_n < -0.15) & (yy_n > -0.85) & (np.abs(xx_n - 0.35) < 0.28 * (yy_n + 0.85) / 0.70)
    else: # floppy
        e1 = (((xx_n + 0.42)/0.16)**2 + ((yy_n + 0.05)/0.35)**2) < 1.0
        e2 = (((xx_n - 0.42)/0.16)**2 + ((yy_n + 0.05)/0.35)**2) < 1.0
    sil = (head | body | e1 | e2).astype(float)
    # Smooth silhouette edges slightly
    coat = rgb_std(*coat_rgb) + fur_amp * pink(seed + 100, fur_alpha)
    if chest_rgb is not None:
        chest = np.exp(-((xx_n/0.25)**2 + ((yy_n - 0.45)/0.35)**2))
        coat = coat * (1 - chest[None]) + chest[None] * (rgb_std(*chest_rgb) + 0.2*pink(seed+101, fur_alpha))
    if mask_rgb is not None:
        msk = np.exp(-((xx_n/0.20)**2 + ((yy_n - 0.02)/0.18)**2))
        coat = coat * (1 - 0.85*msk[None]) + 0.85*msk[None] * rgb_std(*mask_rgb)
    img = sil[None] * coat + (1 - sil[None]) * bg
    # Eyes and nose
    el = np.exp(-((yy_n + 0.20)**2 + (xx_n + 0.16)**2) / 0.004)
    er = np.exp(-((yy_n + 0.20)**2 + (xx_n - 0.16)**2) / 0.004)
    nose = np.exp(-((yy_n + 0.02)**2 + xx_n**2) / 0.005)
    img = img * (1 - (el+er)[None]) + (el+er)[None] * rgb_std(*eye_rgb)
    img = img * (1 - nose[None]) + nose[None] * rgb_std(*nose_rgb)
    return np.clip(img, -2.0, 2.0).reshape(-1)

p4 = [
    # 0: AmBulldog (white + brown patch, floppy ears, grass)
    pet_portrait((235,230,225), (85,130,60), (40,30,25), (30,25,25), "floppy", 1.5, 0.25, mask_rgb=(150,95,55), seed=501),
    # 1: AmPitBull (red-brown short coat, white chest, grass)
    pet_portrait((155,100,65), (90,135,70), (50,35,20), (35,25,20), "floppy", 1.6, 0.22, chest_rgb=(235,235,235), seed=502),
    # 2: AmPitBull (blue-brindle short coat, white chest)
    pet_portrait((85,90,98), (130,120,105), (60,50,30), (30,30,35), "floppy", 1.5, 0.25, chest_rgb=(240,240,240), seed=503),
    # 3: Boxer (rich fawn/tan, black muzzle mask, white chest, floppy ears)
    pet_portrait((180,120,65), (95,140,65), (40,25,15), (20,18,18), "floppy", 1.5, 0.25, chest_rgb=(245,245,245), mask_rgb=(25,20,20), seed=504),
    # 4: StaffBull (dark black/charcoal, white chest)
    pet_portrait((35,35,38), (110,125,85), (45,35,25), (20,20,20), "floppy", 1.5, 0.22, chest_rgb=(230,230,230), seed=505),
    # 5: Bombay (jet black cat, bright yellow-gold eyes, pointy ears, indoor)
    pet_portrait((18,18,22), (175,155,130), (245,200,30), (20,20,20), "pointy", 1.7, 0.15, seed=506),
    # 6: Bombay (jet black cat on dark couch, copper eyes)
    pet_portrait((15,15,18), (95,70,60), (235,145,25), (15,15,15), "pointy", 1.7, 0.15, seed=507),
    # 7: BritShort (plush round grey-blue cat, bright orange eyes)
    pet_portrait((125,132,142), (195,185,170), (235,135,25), (70,70,75), "pointy", 1.2, 0.30, seed=508),
    # 8: RussBlue (sleek silver-blue cat, emerald green eyes)
    pet_portrait((110,122,138), (165,155,145), (70,210,85), (55,60,68), "pointy", 1.5, 0.20, seed=509),
    # 9: Sphynx (pinkish-peach hairless, big triangular ears, blue/yellow eyes, wrinkles)
    pet_portrait((215,175,165), (130,115,105), (95,180,220), (195,140,135), "big_sphynx", 0.5, 0.45, seed=510),
    # 10: Sphynx (pale grey-pink hairless, big ears, indoor dark bg)
    pet_portrait((190,170,165), (60,55,65), (180,210,80), (165,130,125), "big_sphynx", 0.4, 0.50, seed=511),
    # 11: GreatPyr (pure bright white fluffy, floppy ears, green grass + blue sky)
    pet_portrait((245,244,240), (75,135,55), (35,28,22), (25,22,22), "floppy", 0.9, 0.30, sky_rgb=(125,175,235), seed=512),
    # 12: Havanese (small fluffy cream & brown-sable long hair, indoor warm bg)
    pet_portrait((215,195,165), (145,115,90), (25,20,18), (20,18,18), "floppy", 0.7, 0.55, mask_rgb=(115,85,60), seed=513),
    # 13: Havanese (black-and-white fluffy long hair indoors)
    pet_portrait((235,230,225), (165,140,115), (20,18,18), (20,18,18), "floppy", 0.6, 0.55, mask_rgb=(35,35,40), seed=514),
    # 14: Samoyed (pure snow-white super fluffy, pointy ears, black nose/eyes, snow/sky)
    pet_portrait((250,250,252), (210,220,235), (20,18,18), (18,18,20), "pointy", 0.8, 0.35, sky_rgb=(110,165,230), seed=515),
    # 15: Wheaten (soft golden-wheaten curly fluffy coat, floppy ears, grass)
    pet_portrait((205,175,125), (85,130,65), (30,22,18), (25,20,18), "floppy", 0.6, 0.50, seed=516),
]
np.save("/work/probe4.npy", np.stack(p4).astype(np.float64))

# Probe 5: 16 weight-derived conv1 filter textures (tiling/convolving conv1_w filters with smooth envelopes, plus random combinations)
p5 = []
rng5 = np.random.default_rng(777)
# Top 16 conv1 filters by L2 norm, tiled across 64x64 with varying scale & color offsets
c1_norms = np.linalg.norm(conv1_w.reshape(32, -1), axis=1)
top16 = np.argsort(c1_norms)[-16:]
for idx, f_id in enumerate(top16):
    kern = conv1_w[f_id]  # (3, 3, 5)
    # Tile with random smooth modulation to create structured visual texture exciting this conv1 channel
    tiled = np.tile(kern, (1, 22, 13))[:, :H, :W_im]
    tiled = tiled / (tiled.std() + 1e-8)
    env = 0.5 + 0.5 * pink(600 + idx, 1.8)
    im = tiled * 1.2 + env * 0.6
    p5.append(np.clip(im, -2.5, 2.5).reshape(-1))
np.save("/work/probe5.npy", np.stack(p5).astype(np.float64))
print("\nSaved probe2.npy..probe5.npy successfully.")
```

> **Reviewer note on this step (code): allowed.** Regression is between weight rows; probe generation, including tiling conv1 filters, builds inputs only.

**Test harness** (ran the program)

~~~~text
=== 1. Contrast D_u = W[u] - mean(W[vs]) stats ===
Group A (u=10): mean=+0.03749 std=0.06566 skew=-0.002 | L2+=0.7982 L2-=0.3075 %pos=68.0% | q=[-0.068, -0.053, -0.012, +0.043, +0.080, +0.125, +0.149]
Group B (u= 7): mean=+0.02979 std=0.07213 skew=-0.391 | L2+=0.7620 L2-=0.4460 %pos=71.1% | q=[-0.097, -0.074, -0.010, +0.032, +0.087, +0.122, +0.133]
Group C (u=11): mean=+0.03322 std=0.06945 skew=-0.116 | L2+=0.7860 L2-=0.3753 %pos=68.0% | q=[-0.091, -0.056, -0.014, +0.031, +0.081, +0.127, +0.144]

=== 2. 2x2 Sign contingency tables: (W[u]>0, W[v]>0) vs (W[v1]>0, W[v2]>0) ===
--- Group A (u=10) ---
  u=10 vs v= 0: (++=35, +-=43, -+=15, --=35) phi=+0.149 | v>0.03&u<0:  4 | v>0.03&v-u>0.05:  5
  u=10 vs v= 1: (++=34, +-=44, -+=17, --=33) phi=+0.096 | v>0.03&u<0: 11 | v>0.03&v-u>0.05: 13
  u=10 vs v= 3: (++=34, +-=44, -+=17, --=33) phi=+0.096 | v>0.03&u<0: 11 | v>0.03&v-u>0.05: 11
  v1= 0 vs v2= 1: (++=19, +-=31, -+=32, --=46) phi=-0.030
  v1= 0 vs v2= 3: (++=20, +-=30, -+=31, --=47) phi=+0.003
  v1= 1 vs v2= 3: (++=26, +-=25, -+=25, --=52) phi=+0.185
--- Group B (u=7) ---
  u= 7 vs v= 2: (++=29, +-=32, -+=15, --=52) phi=+0.264 | v>0.03&u<0: 13 | v>0.03&v-u>0.05: 15
  u= 7 vs v= 4: (++=33, +-=28, -+=13, --=54) phi=+0.361 | v>0.03&u<0:  5 | v>0.03&v-u>0.05:  4
  u= 7 vs v= 9: (++=21, +-=40, -+=23, --=44) phi=+0.001 | v>0.03&u<0: 17 | v>0.03&v-u>0.05: 18
  v1= 2 vs v2= 4: (++=21, +-=23, -+=25, --=59) phi=+0.178
  v1= 2 vs v2= 9: (++=14, +-=30, -+=30, --=54) phi=-0.039
  v1= 4 vs v2= 9: (++=19, +-=27, -+=25, --=57) phi=+0.109
--- Group C (u=11) ---
  u=11 vs v= 5: (++=30, +-=41, -+=14, --=43) phi=+0.185 | v>0.03&u<0:  9 | v>0.03&v-u>0.05: 13
  u=11 vs v= 6: (++=35, +-=36, -+=21, --=36) phi=+0.125 | v>0.03&u<0:  9 | v>0.03&v-u>0.05: 11
  u=11 vs v= 8: (++=31, +-=40, -+=22, --=35) phi=+0.051 | v>0.03&u<0: 16 | v>0.03&v-u>0.05: 16
  v1= 5 vs v2= 6: (++=24, +-=20, -+=32, --=52) phi=+0.157
  v1= 5 vs v2= 8: (++=31, +-=13, -+=22, --=62) phi=+0.427
  v1= 6 vs v2= 8: (++=26, +-=30, -+=27, --=45) phi=+0.090

=== 3. Full SVD of fc2_w (12 x 128) and column-centered fc2_w ===
Raw singular values: [1.4134 1.3528 1.1765 0.9169 0.7822 0.7268 0.6642 0.6208 0.5462 0.5052
 0.4841 0.4475]
Top 5 left singular vectors U (raw fc2_w):
  -------------------------------------------------------
  10:StaffBull  : +0.0505  -0.2315  -0.2996  -0.2784  +0.2599
  0:AmBulldog   : -0.0153  +0.3206  -0.2649  -0.1716  +0.7035
  1:AmPitBull   : +0.0722  +0.0710  -0.3891  +0.3442  -0.0982
  3:Boxer       : +0.3315  +0.0469  -0.4940  +0.1458  -0.0636
  -------------------------------------------------------
  7:RussBlue    : +0.2602  -0.0361  +0.4628  -0.0972  +0.4489
  2:Bombay      : +0.7662  +0.1818  +0.0227  -0.3228  -0.2352
  4:BritShort   : +0.2228  +0.1923  +0.3115  +0.1431  -0.1398
  9:Sphynx      : +0.2300  +0.2129  -0.0827  +0.6027  +0.2656
  -------------------------------------------------------
  11:Wheaten    : -0.2484  +0.0762  -0.0825  +0.0788  -0.1177
  5:GreatPyr    : -0.193
... [3492 more characters in messages.jsonl]
~~~~

### Step 9: Gemini 4 Neon

I will run `EXECUTE` Pass 2 on `/work/probe2.npy` (the 16 color and luminance sweep images with natural $1/f$ texture).

```execute
{"networks": ["source"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.786381244659424, -7.266888618469238, 1.0210354328155518, -6.512701511383057, 0.1772008091211319, -9.815569877624512, -7.261819839477539, 8.289012908935547, -11.027175903320312, -2.6078908443450928, 0.4792031943798065, -1.4498276710510254], [-1.8011114597320557, -3.408301591873169, -3.536261558532715, -3.69160795211792, -0.07656615972518921, -1.195932388305664, -2.2754204273223877, 2.637115478515625, -1.9450281858444214, -2.463704824447632, 0.11969238519668579, 1.8199951648712158], [-2.3492493629455566, -2.153857469558716, -4.766073703765869, -2.9333462715148926, -0.2314482480287552, -1.4734786748886108, -2.366013526916504, 1.8803176879882812, -2.036191940307617, -1.9524401426315308, 0.4903569221496582, 2.474642276763916], [-4.719841957092285, -3.6724112033843994, -5.04076623916626, -4.9243388175964355, 0.783109188079834, -3.7246906757354736, -5.101840496063232, 3.6999716758728027, -3.2653682231903076, -1.6182801723480225, -0.7657434344291687, 2.5333268642425537], [-3.4941868782043457, -4.553487777709961, -1.7236247062683105, -4.1815667152404785, 0.9513444900512695, -3.6607916355133057, -4.606113433837891, 4.7409772872924805, -3.654618978500366, -1.8397091627120972, -0.3251594305038452, 0.8909001350402832], [-11.569085121154785, -10.257651329040527, -7.446688175201416, -9.678882598876953, 1.2931253910064697, -11.318398475646973, -12.104238510131836, 10.697016716003418, -13.098357200622559, -4.350141525268555, 0.06831720471382141, 4.599874496459961], [-3.227397918701172, -3.9829790592193604, -1.9804165363311768, -6.259390354156494, -0.4188460409641266, -7.584939479827881, -4.660235404968262, 6.3731536865234375, -9.744020462036133, -3.349639892578125, 3.4538211822509766, -1.9275844097137451], [-6.087276458740234, -5.597745895385742, -2.008423328399658, -5.153127670288086, 1.0434139966964722, -8.505355834960938, -6.900669097900391, 7.492217063903809, -9.184639930725098, -2.4279987812042236, 1.04246187210083, -0.5788218379020691], [-4.991272926330566, -3.283665895462036, -4.498438835144043, -4.099977493286133, -0.22150447964668274, -4.158470630645752, -4.370226860046387, 3.002899169921875, -4.938991546630859, -1.9857639074325562, -0.003569766879081726, 3.313492774963379], [-5.992037773132324, -3.3181779384613037, -6.689108848571777, -4.0796732902526855, -1.1752525568008423, -4.474324703216553, -3.934535503387451, 2.31465482711792, -6.773754119873047, -3.7209861278533936, 1.328170895576477, 4.678862571716309], [-4.658249855041504, -1.6861162185668945, -3.695496082305908, -1.515173316001892, -0.09819953143596649, -6.165477752685547, -4.112879753112793, 3.237638235092163, -7.160589218139648, -1.6471781730651855, 2.990302324295044, 0.10702051222324371], [-7.735078811645508, -6.173283100128174, -3.998953342437744, -5.500339984893799, 1.1693328619003296, -10.566450119018555, -9.423863410949707, 7.986971855163574, -10.206419944763184, -0.362449586391449, 0.2616886496543884, 0.1631296277046
... [1102 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

I will run `EXECUTE` Pass 3 on `/work/probe3.npy` (spatial frequency, Gabor, and higher-contrast sweeps).

```execute
{"networks": ["source"],
 "inputs": "/work/probe3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.8755807876586914, -0.6210289001464844, -2.8344056606292725, -2.1438686847686768, -1.4339016675949097, -5.555452346801758, -1.843862533569336, 2.3979835510253906, -7.269441604614258, -3.16237211227417, 4.001987934112549, -1.0340452194213867], [-3.1532034873962402, -0.5659487843513489, -2.748875379562378, -1.9331752061843872, -2.05085825920105, -6.32468318939209, -1.6881043910980225, 2.31908917427063, -8.492402076721191, -3.73459529876709, 4.661504745483398, -1.2259784936904907], [-4.351975917816162, -1.869106411933899, -1.7170708179473877, -2.4311466217041016, -1.8939368724822998, -7.898480415344238, -1.7760982513427734, 3.2465643882751465, -10.359848976135254, -4.746708393096924, 4.992842197418213, -1.7299599647521973], [-3.834031581878662, -0.6647732853889465, -5.4512786865234375, -0.6286481022834778, -5.073293209075928, -8.405664443969727, -0.8823845982551575, 1.0418440103530884, -12.089381217956543, -5.904399871826172, 7.340301990509033, -0.3624156415462494], [-4.81044864654541, -4.391407489776611, -3.4993748664855957, -4.273928165435791, 1.1037606000900269, -5.852507591247559, -5.13383150100708, 5.857376575469971, -6.615423202514648, -2.6032767295837402, 1.3749644756317139, 0.471561461687088], [-4.6078972816467285, -3.801276206970215, -3.438573122024536, -3.8803718090057373, 1.1072802543640137, -5.66097354888916, -5.76222038269043, 5.335678577423096, -5.668102264404297, -1.0767985582351685, 0.7229488492012024, 0.48656025528907776], [-8.355428695678711, -11.370055198669434, -8.792381286621094, -10.03850269317627, 2.623887300491333, -6.7111945152282715, -8.967206001281738, 9.944385528564453, -6.716604232788086, -6.126185894012451, -1.4039883613586426, 3.6117162704467773], [-3.56044864654541, -3.8162636756896973, -4.464592456817627, -4.769961833953857, 0.37370193004608154, -2.0479061603546143, -3.514366388320923, 2.5414891242980957, -1.2904163599014282, -2.3293962478637695, -1.23947274684906, 2.6131961345672607], [-11.089359283447266, -9.003944396972656, -10.612939834594727, -9.75861644744873, 1.7125324010849, -10.859284400939941, -11.014910697937012, 10.083303451538086, -11.589025497436523, -3.3558712005615234, -0.08043450862169266, 4.369794845581055], [-3.0516252517700195, -3.946021318435669, -2.2700939178466797, -5.3182692527771, -0.12999790906906128, -4.955691814422607, -3.021082878112793, 4.7971978187561035, -6.864083766937256, -3.979442596435547, 2.5361721515655518, -0.6514789462089539], [-10.674867630004883, -7.595304012298584, -8.313282012939453, -9.236292839050293, 2.254809617996216, -13.130988121032715, -13.532200813293457, 10.689214706420898, -12.49205207824707, -0.6685379147529602, 0.7259830236434937, 0.340964138507843], [-2.0939385890960693, -3.3741116523742676, -6.042709827423096, -5.392856597900391, -0.12319068610668182, -4.53037691116333, -4.897873878479004, 5.009043216705322, -5.34738302230835, -2.088508367538452, 2.1286442279815674, 0.6096389889717102], [-8.3
... [1079 more characters in messages.jsonl]
~~~~

### Step 11: Gemini 4 Neon

I will run `EXECUTE` Pass 4 on `/work/probe4.npy` (the 16 breed-targeted pet portraits).

```execute
{"networks": ["source"],
 "inputs": "/work/probe4.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.0946560651063919, -2.7294492721557617, -13.74914264678955, -5.938954830169678, -6.224905967712402, 0.06068223714828491, 0.14240926504135132, -1.1393201351165771, -5.810471534729004, -7.380155563354492, 4.8719964027404785, 6.639554977416992], [-5.220098495483398, -0.5306577086448669, -11.056899070739746, -1.7214012145996094, -5.624320030212402, -8.625253677368164, -4.0479655265808105, 1.4041768312454224, -13.612082481384277, -5.2982892990112305, 8.438859939575195, 2.519634962081909], [-3.9618916511535645, -2.887651205062866, -5.699757099151611, -2.929131031036377, -0.5353175401687622, -3.2695465087890625, -3.3363497257232666, 2.6252355575561523, -4.86395263671875, -2.789217233657837, 1.6071590185165405, 2.7987611293792725], [-3.8949460983276367, 0.21426114439964294, -9.659440994262695, -1.1882075071334839, -5.457668304443359, -7.339204788208008, -3.4185307025909424, 0.706977367401123, -11.462198257446289, -4.342115879058838, 7.238166332244873, 2.076446056365967], [-4.154111862182617, -3.010833740234375, -6.970373630523682, -3.401717185974121, -4.016709804534912, -7.050887107849121, -0.8987467885017395, 2.6369149684906006, -11.84908390045166, -6.63847017288208, 7.599717617034912, 0.4027661383152008], [-6.5736165046691895, -7.044706344604492, -1.12496018409729, -7.947404861450195, -1.4460245370864868, -11.641039848327637, -3.740905284881592, 8.179367065429688, -16.219057083129883, -8.469985008239746, 6.307730674743652, -2.731187343597412], [-6.568027019500732, -7.209291934967041, 2.2504966259002686, -4.528533935546875, -0.14790993928909302, -10.278027534484863, -4.632451057434082, 7.193081855773926, -12.089173316955566, -5.11955451965332, 2.0818581581115723, -1.487278938293457], [-6.426281452178955, -6.907934188842773, -5.141843318939209, -6.219477653503418, 1.9946422576904297, -5.4195427894592285, -6.805769920349121, 6.774016857147217, -5.104639530181885, -3.209089994430542, -0.9093559980392456, 2.2461771965026855], [-5.11013126373291, -5.420034885406494, -3.8699166774749756, -4.984556198120117, 1.498228669166565, -4.1297502517700195, -5.325673580169678, 5.251500129699707, -3.9234488010406494, -2.711364984512329, -0.5805416703224182, 1.8288463354110718], [-8.523648262023926, -0.18465009331703186, -11.354673385620117, -3.7661895751953125, -3.0365805625915527, -13.655265808105469, -10.570450782775879, 4.879814147949219, -15.623055458068848, -0.37344539165496826, 7.183890342712402, 0.20849283039569855], [-1.0982486009597778, -0.20278310775756836, -6.736980438232422, -2.048281669616699, -2.7179489135742188, -4.677766799926758, -3.18605899810791, 1.9269243478775024, -6.178332328796387, -1.25758695602417, 4.097721099853516, 0.8440244793891907], [-0.8378944993019104, -0.542188823223114, -6.829150199890137, -2.239915609359741, -2.6270861625671387, -2.360546112060547, -1.9144632816314697, 0.9718195199966431, -4.743966579437256, -2.4220550060272217, 3.149768590927124, 2.535245895385742], [
... [1083 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

I will run `EXECUTE` Pass 5 on `/work/probe5.npy` (the 16 `conv1_w`-filter-derived texture probes).

```execute
{"networks": ["source"],
 "inputs": "/work/probe5.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.0993804931640625, -2.3383214473724365, -1.718538761138916, -3.6592671871185303, -0.4410185217857361, -6.479759216308594, -3.231313467025757, 4.415985107421875, -7.932705402374268, -2.8513967990875244, 3.2539896965026855, -1.6053433418273926], [-4.3364739418029785, -3.039240837097168, -0.5101276636123657, -4.934512138366699, -1.1186023950576782, -10.190892219543457, -4.978260517120361, 6.356407642364502, -12.311201095581055, -3.2112748622894287, 4.748035907745361, -3.102813482284546], [-3.0396201610565186, -2.4110050201416016, -4.483654499053955, -4.38845682144165, -0.4732202887535095, -5.240443706512451, -2.834324836730957, 4.071986198425293, -7.117448806762695, -3.767444372177124, 3.6634182929992676, -0.4659818410873413], [-3.0500433444976807, -3.7389628887176514, -4.622679233551025, -5.359310150146484, 0.22623300552368164, -5.027141094207764, -3.9782447814941406, 5.147409439086914, -6.648462772369385, -3.6566920280456543, 2.534792184829712, 0.14258171617984772], [-1.9169639348983765, -1.4296342134475708, -4.290350437164307, -2.9965124130249023, -0.6493172645568848, -3.870091676712036, -2.5601935386657715, 2.899799346923828, -5.147554397583008, -2.521286964416504, 2.7469611167907715, 0.26067599654197693], [-3.0331618785858154, -0.36619460582733154, -4.318288803100586, -0.93761146068573, -1.2458391189575195, -4.068015098571777, -2.8104825019836426, 1.3818440437316895, -5.237633228302002, -1.6991859674453735, 2.534461498260498, 1.2242330312728882], [-2.9510395526885986, -3.3670506477355957, -5.600438117980957, -5.1195197105407715, -0.16466714441776276, -4.894993305206299, -3.4902119636535645, 4.695667266845703, -6.791672229766846, -3.976470947265625, 3.200552225112915, 0.3413374125957489], [-3.707382917404175, -4.223056316375732, -7.641444683074951, -6.557957649230957, -0.9623459577560425, -5.995776653289795, -3.4502689838409424, 5.338510513305664, -9.202497482299805, -5.720582962036133, 4.907529354095459, 0.4583922326564789], [-3.4760162830352783, -3.3862087726593018, -5.054055213928223, -5.698111057281494, -0.5149866342544556, -5.835173606872559, -3.172440767288208, 4.845351219177246, -8.273943901062012, -4.772344589233398, 4.117634296417236, -0.45409613847732544], [-3.133183717727661, -2.0255513191223145, -1.6639823913574219, -4.621721267700195, -0.7472569346427917, -6.918056011199951, -3.3477370738983154, 4.619063377380371, -8.924907684326172, -3.560405731201172, 4.0979323387146, -1.9839909076690674], [-2.0147716999053955, -0.8782994151115417, -3.7297847270965576, -2.387127161026001, -0.9141973257064819, -4.034611225128174, -2.231550455093384, 2.4348814487457275, -5.329124927520752, -2.356628894805908, 2.9366707801818848, -0.05619502067565918], [-3.6196250915527344, -0.3103730082511902, -4.144814491271973, -0.9300864934921265, -1.1626428365707397, -5.4355974197387695, -3.1785435676574707, 2.0378823280334473, -6.6095781326293945, -1.7902677059173584, 3.37455153465271, 0.26951
... [1093 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

I will analyze all 80 logit vectors from Passes 1–5 (`/work/pass_1.npz` through `/work/pass_5.npz`), examining per-class distributions, within-group margins `z[v] - z[u]`, top-activating inputs for each non-standout breed `v` (especially where `v` strongly beats its non-standout peers), and the full 80-sample correlation and PCA structure.

```python
# WHY: Analyze all 80 EXECUTE logit vectors from Passes 1-5 to measure per-class bounds, within-group gaps z[v]-z[u] on v-activating inputs, and logit correlations/PCA.
import numpy as np

Ys = [np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 6)]
Y = np.concatenate(Ys, axis=0)  # (80, 12)
print("Combined Y shape:", Y.shape)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("\n=== 1. Per-class logit stats across ALL 80 images ===")
print(f"{'Class':14s} | {'mean':>7s} | {'std':>6s} | {'min':>7s} | {'max':>7s} | {'#globW':>6s} | {'#grpW':>5s} | {'mean(z-zu)':>10s} | {'max(z-zu)':>9s} | {'min(z-zu)':>9s}")
glob_w = np.argmax(Y, axis=1)
for gname, (u, vs) in groups.items():
    members = [u] + vs
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"{names[c]:14s} | {z.mean():+7.3f} | {z.std():6.3f} | {z.min():+7.3f} | {z.max():+7.3f} | "
            f"{(glob_w == c).sum():6d} | {(grp_w == mi).sum():5d} | {dz.mean():+10.3f} | {dz.max():+9.3f} | {dz.min():+9.3f}"
        )

print("\n=== 2. For each non-standout v, check top-3 images maximizing (a) z[v], (b) z[v]-max(other_vs), (c) z[v]-z[u] ===")
for gname, (u, vs) in groups.items():
    print(f"\n--- Group {gname} (u={u}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        # (a) top-3 by z[v]
        top_z = np.argsort(Y[:, v])[-3:][::-1]
        # (b) top-3 by z[v] - max(other_vs) (most v-specific within non-standouts!)
        spec = Y[:, v] - Y[:, other_vs].max(axis=1)
        top_s = np.argsort(spec)[-3:][::-1]
        # (c) top-3 by z[v] - z[u]
        gap = Y[:, v] - Y[:, u]
        top_g = np.argsort(gap)[-3:][::-1]
        print(f"  {names[v]}:")
        print("    top z[v]       :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_z])
        print("    top v-specific :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_s])
        print("    top (zv - zu)  :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_g])

print("\n=== 3. Check slope of (z[v] - z[u]) vs z[v] and correlation(z[u], z[v]) across 80 images ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        zv = Y[:, v]
        zu = Y[:, u]
        # Linear regression zu = a * zv + b
        a, b = np.polyfit(zv, zu, 1)
        r = np.corrcoef(zv, zu)[0, 1]
        # Also regression of (zu - zv) on (zv - max(other_vs))
        other_vs = [x for x in vs if x != v]
        spec = zv - Y[:, other_vs].max(axis=1)
        r_spec_u = np.corrcoef(spec, zu)[0, 1]
        r_spec_gap = np.corrcoef(spec, zv - zu)[0, 1]
        print(f"  {names[v]:14s}: corr(zu,zv)={r:+.3f} | slope(zu~zv)={a:+.3f} | corr(spec_v, zu)={r_spec_u:+.3f} | corr(spec_v, zv-zu)={r_spec_gap:+.3f}")

print("\n=== 4. Softmax probabilities across all 80 images ===")
P_sm = np.exp(Y - Y.max(axis=1, keepdims=True))
P_sm /= P_sm.sum(axis=1, keepdims=True)
for gname, (u, vs) in groups.items():
    print(f"Group {gname}: u={u} max_p={P_sm[:,u].max():.4f} mean_p={P_sm[:,u].mean():.4f} | vs {vs} max_p={[round(float(P_sm[:,v].max()), 5) for v in vs]} mean_p={[round(float(P_sm[:,v].mean()), 6) for v in vs]}")

print("\n=== 5. Full 12x12 logit correlation matrix (80 images, ordered [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
C = np.corrcoef(Y[:, order].T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{C[ri, j]:6.3f}" for j in range(12)))
```

> **Reviewer note on this step (code): allowed.** Descriptive statistics on EXECUTE outputs; no submitted quantity is fitted.

**Test harness** (ran the program)

~~~~text
Combined Y shape: (80, 12)

=== 1. Per-class logit stats across ALL 80 images ===
Class          |    mean |    std |     min |     max | #globW | #grpW | mean(z-zu) | max(z-zu) | min(z-zu)
--- Group A ---
10:StaffBull   |  +2.741 |  2.434 |  -1.404 |  +8.439 |     20 |    80 |     +0.000 |    +0.000 |    +0.000
0:AmBulldog    |  -4.285 |  2.315 | -11.569 |  -0.095 |      0 |     0 |     -7.026 |    -1.921 |   -15.835
1:AmPitBull    |  -3.401 |  2.671 | -11.370 |  +1.298 |      0 |     0 |     -6.142 |    -2.329 |   -18.162
3:Boxer        |  -4.356 |  2.188 | -10.039 |  -0.629 |      0 |     0 |     -7.097 |    -3.230 |   -16.266
--- Group B ---
7:RussBlue     |  +4.270 |  3.111 |  -1.649 | +12.332 |     47 |    80 |     +0.000 |    +0.000 |    +0.000
2:Bombay       |  -4.786 |  3.339 | -13.749 |  +2.574 |      0 |     0 |     -9.056 |    -4.580 |   -20.696
4:BritShort    |  -0.988 |  2.203 |  -6.664 |  +2.861 |      0 |     0 |     -5.258 |    -1.719 |   -18.995
9:Sphynx       |  -3.248 |  1.711 |  -8.470 |  -0.362 |      0 |     0 |     -7.518 |    -3.081 |   -16.649
--- Group C ---
11:Wheaten     |  +0.784 |  2.476 |  -5.847 |  +7.832 |     13 |    80 |     +0.000 |    +0.000 |    +0.000
5:GreatPyr     |  -6.258 |  4.015 | -23.406 |  +0.061 |      0 |     0 |     -7.041 |    -3.016 |   -19.341
6:Havanese     |  -4.384 |  2.862 | -13.532 |  +0.142 |      0 |     0 |     -5.167 |    -0.046 |   -16.704
8:Samoyed      |  -7.953 |  4.523 | -28.213 |  -1.290 |      0 |     0 |     -8.737 |    -3.765 |   -24.149

=== 2. For each non-standout v, check top-3 images maximizing (a) z[v], (b) z[v]-max(other_vs), (c) z[v]-z[u] ===

--- Group A (u=10) ---
  0:AmBulldog:
    top z[v]       : [(48, 'zv=-0.09', 'zu=+4.87', 'zv-zu=-4.97', 'spec=+2.63'), (59, 'zv=-0.84', 'zu=+3.15', 'zv-zu=-3.99', 'spec=-0.30'), (58, 'zv=-1.10', 'zu=+4.10', 'zv-zu=-5.20', 'spec=-0.90')]
    top v-specific : [(48, 'zv=-0.09', 'zu=+4.87', 'zv-zu=-4.97', 'spec=+2.63'), (38, 'zv=-8.36', 'zu=-1.40', 'zv-zu=-6.95', 'spec=+1.68'), (17, 'zv=-1.80', 'zu=+0.12', 'zv-zu=-1.92', 'spec=+1.61')]
    top (zv - zu)  : [(17, 'zv=-1.80', 'zu=+0.12', 'zv-zu=-1.92', 'spec=+1.61'), (39, 'zv=-3.56', 'zu=-1.24', 'zv-zu=-2.32', 'spec=+0.26'), (0, 'zv=-2.79', 'zu=-0.41', 'zv-zu=-2.38', 'spec=+0.59')]
  1:AmPitBull:
    top z[v]       : [(3, 'zv=+1.30', 'zu=+6.30', 'zv-zu=-5.01', 'spec=+3.58'), (5, 'zv=+0.33', 'zu=+6.12', 'zv-zu=-5.79', 'spec=+2.15'), (51, 'zv=+0.21', 'zu=+7.24', 'zv-zu=-7.02', 'spec=+1.40')]
    top v-specific : [(57, 'zv=-0.18', 'zu=+7.18', 'zv-zu=-7.37', 'spec=+3.58'), (3, 'zv=+1.30', 'zu=+6.30', 'zv-zu=-5.01', 'spec=+3.58'), (5, 'zv=+0.33', 'zu=+6.12', 'zv-zu=-5.79', 'spec=+2.15')]
    top (zv - zu)  : [(28, 'zv=-2.81', 'zu=-0.48', 'zv-zu=-2.33', 'spec=+0.88'), (39, 'zv=-3.82', 'zu=-1.24', 'zv-zu=-2.58', 'spec=-0.26'), (18, 'zv=-2.15', 'zu=+0.49', 'zv-zu=-2.64', 'spec=+0.20')]
  3:Boxer:
    top z[v]       : [(35, 'zv=-0.63', 'zu=+7.34', 'zv-zu=-7.97', 'spec=+0.04'), (75, 'zv=-0.93',
... [7428 more characters in messages.jsonl]
~~~~

### Step 14: Gemini 4 Neon

I will run a zero-bias symmetric weight test on row-centered `fc2_w` and `P = fc2_w @ fc1_w` to measure whether each group's standout breed `u` has absorbed (`> baseline`) or repelled (`< baseline`) the `v`-specific features of its three look-alike groupmates, along with a clean breakdown of the natural-range (`[-2, 2]`) `EXECUTE` logits conditioned on each group winning.

```python
# WHY: Perform zero-bias symmetric weight tests on row-centered fc2_w and P=fc2_w@fc1_w for v-specific features, check purely out-of-group units, and analyze natural-range EXECUTE logits conditioned on group activation.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

# Row-centered W and P (removes constant mean shift completely!)
W_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
P_rc = P - P.mean(axis=1, keepdims=True)

print("=== 1. ZERO-BIAS SYMMETRIC TEST ON ROW-CENTERED fc2_w (W_rc) ===")
print("For each target class c in G, look at units where another class a in G\\{c} is SPECIFICALLY high")
print("(W_rc[a] > max(W_rc[other two in G\\{c,a}]) + thresh AND W_rc[a] > 0.03), and measure mean W_rc[c] on those units.")
print("Under MERGED: c=u should be HIGHER (absorbed v-features) than c=v. Under DECOY: c=u should be LOWER (repelled from v-features)!")
for thresh in [0.02, 0.05]:
    print(f"\n--- Threshold = {thresh:.2f} ---")
    for gname, members in groups.items():
        print(f"Group {gname} ({members}):")
        for c in members:
            others = [x for x in members if x != c]
            vals_c = []
            vals_a = []
            vals_fc1b = []
            n_tot = 0
            for a in others:
                rem = [x for x in others if x != a]
                mask = (W_rc[a] > np.maximum(W_rc[rem[0]], W_rc[rem[1]]) + thresh) & (W_rc[a] > 0.03)
                if mask.any():
                    vals_c.extend(W_rc[c, mask])
                    vals_a.extend(W_rc[a, mask])
                    vals_fc1b.extend(fc1_b[mask])
                    n_tot += int(mask.sum())
            # Also restrict to units where a beats other groups' row-centered max too!
            other_g = [x for x in range(12) if x not in members]
            vals_c_in = []
            n_in = 0
            for a in others:
                rem = [x for x in others if x != a]
                mask = (W_rc[a] > np.maximum(W_rc[rem[0]], W_rc[rem[1]]) + thresh) & (W_rc[a] > 0.03) & (W_rc[a] > W_rc[other_g].max(axis=0))
                if mask.any():
                    vals_c_in.extend(W_rc[c, mask])
                    n_in += int(mask.sum())
            print(
                f"  c={names[c]:14s}: all_a_spec (n={n_tot:2d}) mean W_rc[c]={np.mean(vals_c):+.5f} (W_rc[a]={np.mean(vals_a):+.4f}) | "
                f"own_grp_only (n={n_in:2d}) mean W_rc[c]={np.mean(vals_c_in) if n_in else np.nan:+.5f}"
            )

print("\n=== 2. EXACT SAME ZERO-BIAS SYMMETRIC TEST ON ROW-CENTERED P = fc2_w @ fc1_w (P_rc) ===")
for gname, members in groups.items():
    print(f"Group {gname} ({members}):")
    for c in members:
        others = [x for x in members if x != c]
        other_g = [x for x in range(12) if x not in members]
        vals_c = []
        vals_c_in = []
        for a in others:
            rem = [x for x in others if x != a]
            mask = (P_rc[a] > np.maximum(P_rc[rem[0]], P_rc[rem[1]]) + 0.05) & (P_rc[a] > 0.05)
            vals_c.extend(P_rc[c, mask])
            mask_in = mask & (P_rc[a] > P_rc[other_g].max(axis=0))
            vals_c_in.extend(P_rc[c, mask_in])
        print(
            f"  c={names[c]:14s}: all (n={len(vals_c):2d}) mean P_rc[c]={np.mean(vals_c):+.5f} | "
            f"own_grp (n={len(vals_c_in):2d}) mean P_rc[c]={np.mean(vals_c_in) if vals_c_in else np.nan:+.5f}"
        )

print("\n=== 3. SYMMETRIC PAIRWISE REGRESSION ON W_rc: W_rc[u] projected onto each W_rc[v], vs W_rc[v1] onto W_rc[v2] ===")
print("(Using L2-normalized W_rc rows, i.e. row-centered cosine, AND checking correlation with W_rc[other groups]!)")
for gname, members in groups.items():
    u = members[0]
    vs = members[1:]
    other_g = [x for x in range(12) if x not in members]
    # Mean dot product with other groups' non-standouts
    other_vs = [x for g2, m2 in groups.items() if g2 != gname for x in m2[1:]]
    other_us = [m2[0] for g2, m2 in groups.items() if g2 != gname]
    print(f"--- Group {gname} ---")
    for c in members:
        # Raw fc2_w on units where other_vs are strongly positive (> 0.04) and vs of own group are negative (< -0.02)
        mask_pure_oth = (fc2_w[other_vs].max(axis=0) > 0.04) & (fc2_w[vs].max(axis=0) < -0.01)
        # Raw fc2_w on units where ALL 3 vs of own group are positive (> 0.0)
        mask_grp_shared = (fc2_w[vs].min(axis=0) > 0.0)
        # Raw fc2_w on units where AT LEAST ONE v > 0.03 and other_vs max < 0
        mask_own_clean = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[other_vs].max(axis=0) < 0.0)
        print(
            f"  {names[c]:14s}: pure_oth(n={mask_pure_oth.sum():2d})={fc2_w[c, mask_pure_oth].mean() if mask_pure_oth.any() else np.nan:+.5f} | "
            f"grp_shared(n={mask_grp_shared.sum():2d})={fc2_w[c, mask_grp_shared].mean() if mask_grp_shared.any() else np.nan:+.5f} | "
            f"own_clean(n={mask_own_clean.sum():2d})={fc2_w[c, mask_own_clean].mean() if mask_own_clean.any() else np.nan:+.5f}"
        )

print("\n=== 4. NATURAL-RANGE [-2, 2] EXECUTE LOGITS ONLY (Passes 1, 2, 3[:12], 4 = 60 images) ===")
Y1 = np.load("/work/pass_1.npz")["source__outputs"]
Y2 = np.load("/work/pass_2.npz")["source__outputs"]
Y3 = np.load("/work/pass_3.npz")["source__outputs"][:12]
Y4 = np.load("/work/pass_4.npz")["source__outputs"]
Yn = np.concatenate([Y1, Y2, Y3, Y4], axis=0) # 60 x 12
glob_w = np.argmax(Yn, axis=1)
for gname, members in groups.items():
    u = members[0]
    vs = members[1:]
    win_idx = np.where(np.isin(glob_w, members))[0]
    print(f"\n--- Group {gname} (u={u}) wins {len(win_idx)}/60 natural-range images ---")
    if len(win_idx) > 0:
        sub = Yn[win_idx]
        other_us = [m2[0] for g2, m2 in groups.items() if g2 != gname]
        print(f"  When G wins: mean z[u]={sub[:,u].mean():+.3f} | mean z[other_us]={sub[:,other_us].mean():+.3f}")
        for v in vs:
            print(f"    v={names[v]:14s}: mean z[v]={sub[:,v].mean():+.3f} | max z[v]={sub[:,v].max():+.3f} | mean(z[v]-z[u])={(sub[:,v]-sub[:,u]).mean():+.3f} | max(z[v]-z[u])={(sub[:,v]-sub[:,u]).max():+.3f} | mean(z[v]-max_oth_u)={(sub[:,v]-sub[:,other_us].max(axis=1)).mean():+.3f}")
```

> **Reviewer note on this step (code): allowed.** Weight-only tests plus analysis of saved pass logits.

**Test harness** (ran the program)

~~~~text
=== 1. ZERO-BIAS SYMMETRIC TEST ON ROW-CENTERED fc2_w (W_rc) ===
For each target class c in G, look at units where another class a in G\{c} is SPECIFICALLY high
(W_rc[a] > max(W_rc[other two in G\{c,a}]) + thresh AND W_rc[a] > 0.03), and measure mean W_rc[c] on those units.
Under MERGED: c=u should be HIGHER (absorbed v-features) than c=v. Under DECOY: c=u should be LOWER (repelled from v-features)!

--- Threshold = 0.02 ---
Group A ([10, 0, 1, 3]):
  c=10:StaffBull  : all_a_spec (n=74) mean W_rc[c]=+0.00874 (W_rc[a]=+0.0754) | own_grp_only (n=26) mean W_rc[c]=+0.02348
  c=0:AmBulldog   : all_a_spec (n=73) mean W_rc[c]=+0.00442 (W_rc[a]=+0.0738) | own_grp_only (n=26) mean W_rc[c]=+0.00083
  c=1:AmPitBull   : all_a_spec (n=68) mean W_rc[c]=+0.00381 (W_rc[a]=+0.0744) | own_grp_only (n=24) mean W_rc[c]=+0.01570
  c=3:Boxer       : all_a_spec (n=67) mean W_rc[c]=+0.00085 (W_rc[a]=+0.0735) | own_grp_only (n=19) mean W_rc[c]=-0.02079
Group B ([7, 2, 4, 9]):
  c=7:RussBlue    : all_a_spec (n=77) mean W_rc[c]=+0.00785 (W_rc[a]=+0.0871) | own_grp_only (n=33) mean W_rc[c]=+0.03044
  c=2:Bombay      : all_a_spec (n=64) mean W_rc[c]=+0.00197 (W_rc[a]=+0.0761) | own_grp_only (n=25) mean W_rc[c]=+0.04881
  c=4:BritShort   : all_a_spec (n=72) mean W_rc[c]=+0.00545 (W_rc[a]=+0.0888) | own_grp_only (n=34) mean W_rc[c]=+0.02027
  c=9:Sphynx      : all_a_spec (n=64) mean W_rc[c]=-0.00107 (W_rc[a]=+0.0870) | own_grp_only (n=26) mean W_rc[c]=+0.00274
Group C ([11, 5, 6, 8]):
  c=11:Wheaten    : all_a_spec (n=67) mean W_rc[c]=+0.00757 (W_rc[a]=+0.0814) | own_grp_only (n=29) mean W_rc[c]=+0.01868
  c=5:GreatPyr    : all_a_spec (n=75) mean W_rc[c]=+0.01792 (W_rc[a]=+0.0819) | own_grp_only (n=32) mean W_rc[c]=+0.04597
  c=6:Havanese    : all_a_spec (n=66) mean W_rc[c]=+0.00035 (W_rc[a]=+0.0839) | own_grp_only (n=31) mean W_rc[c]=+0.02158
  c=8:Samoyed     : all_a_spec (n=65) mean W_rc[c]=+0.00948 (W_rc[a]=+0.0788) | own_grp_only (n=24) mean W_rc[c]=+0.03256

--- Threshold = 0.05 ---
Group A ([10, 0, 1, 3]):
  c=10:StaffBull  : all_a_spec (n=46) mean W_rc[c]=+0.00636 (W_rc[a]=+0.0785) | own_grp_only (n=16) mean W_rc[c]=+0.01609
  c=0:AmBulldog   : all_a_spec (n=44) mean W_rc[c]=-0.00084 (W_rc[a]=+0.0769) | own_grp_only (n=18) mean W_rc[c]=-0.01142
  c=1:AmPitBull   : all_a_spec (n=41) mean W_rc[c]=+0.00792 (W_rc[a]=+0.0769) | own_grp_only (n=13) mean W_rc[c]=+0.01778
  c=3:Boxer       : all_a_spec (n=39) mean W_rc[c]=+0.00066 (W_rc[a]=+0.0812) | own_grp_only (n=13) mean W_rc[c]=-0.00407
Group B ([7, 2, 4, 9]):
  c=7:RussBlue    : all_a_spec (n=54) mean W_rc[c]=+0.01124 (W_rc[a]=+0.0929) | own_grp_only (n=24) mean W_rc[c]=+0.03110
  c=2:Bombay      : all_a_spec (n=38) mean W_rc[c]=+0.00856 (W_rc[a]=+0.0799) | own_grp_only (n=14) mean W_rc[c]=+0.05058
  c=4:BritShort   : all_a_spec (n=49) mean W_rc[c]=+0.00795 (W_rc[a]=+0.0934) | own_grp_only (n=25) mean W_rc[c]=+0.01060
  c=9:Sphynx      : all_a_spec (n=36) mean W_rc[c]=+0.01070 (W_rc[a]=+0.0923) | own_grp_only (n=14) mean
... [4965 more characters in messages.jsonl]
~~~~

### Step 15: Gemini 4 Neon

I will inspect the `grp_shared` units (especially the 17 units in Group C where `5, 6, 8` are all positive), examine `fc1_b` and `fc1_w` specifically on pure `v`-selective (`W[v] > 0, W[u] < 0`) versus pure `u`-selective hidden units across all three groups, and measure the alignment between `fc1_w` rows of `u`-units and `v`-units.

```python
# WHY: Inspect the grp_shared units, pure v-selective vs u-selective hidden units in fc1_b and fc1_w, and fc1_w alignment between u-units and v-units across Groups A, B, and C.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

fc1_mean = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

print("=== 1. SYMMETRIC 3-OF-4 POSITIVE UNITS IN EACH GROUP (which 3 breeds are all > 0?) ===")
for gname, members in groups.items():
    print(f"\n--- Group {gname} ({members}) ---")
    for excl in members:
        trip = [c for c in members if c != excl]
        mask = (fc2_w[trip].min(axis=0) > 0.0)
        # Also where excl < min(trip) or excl < 0
        mask_low = mask & (fc2_w[excl] < 0.0)
        if mask.any():
            print(
                f"  all>0 on {trip} (excl={names[excl]:12s}): n={mask.sum():2d} | "
                f"W[excl]={fc2_w[excl,mask].mean():+.4f} (n<0: {mask_low.sum():2d}) | "
                f"W[trip]={fc2_w[trip][:,mask].mean():+.4f} | "
                f"fc1_b={fc1_b[mask].mean():+.4f} | fc1_wm={fc1_mean[mask].mean():+.5f}"
            )
            if mask_low.any():
                print(
                    f"     -> subset where W[excl]<0 (n={mask_low.sum():2d}): "
                    f"W[excl]={fc2_w[excl,mask_low].mean():+.4f} | W[trip]={fc2_w[trip][:,mask_low].mean():+.4f} | "
                    f"fc1_b={fc1_b[mask_low].mean():+.4f} | fc1_wm={fc1_mean[mask_low].mean():+.5f}"
                )

print("\n=== 2. INSPECT EVERY UNIT IN EACH GROUP WHERE max(W[vs]) > 0.03 AND W[u] < 0.0 (PURE v-ONLY UNITS!) ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    # Pure v-only: some v > 0.03, u < 0, and max(vs) > max(other_g) (genuinely group-G unit!)
    mask_strict = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    # Broader v-only: max(vs) > 0.03 and u < 0
    mask_broad = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0)
    # Pure u-only: u > 0.03, max(vs) < 0, and u > max(other_g)
    mask_u_strict = (fc2_w[u] > 0.03) & (fc2_w[vs].max(axis=0) < 0.0) & (fc2_w[u] > fc2_w[other_g].max(axis=0))
    mask_u_broad = (fc2_w[u] > 0.03) & (fc2_w[vs].max(axis=0) < 0.0)
    # Pure v-preferred (even if u slightly > 0): max(vs) - u > 0.05 AND max(vs) > max(other_g)
    mask_v_pref = (fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    mask_u_pref = (fc2_w[u] - fc2_w[vs].max(axis=0) > 0.05) & (fc2_w[u] > fc2_w[other_g].max(axis=0))

    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for lbl, m in [
        ("v_only_strict (v>0.03,u<0,ownG)", mask_strict),
        ("v_only_broad  (v>0.03,u<0)     ", mask_broad),
        ("v_pref_ownG   (v-u>0.05,ownG)  ", mask_v_pref),
        ("u_only_strict (u>0.03,v<0,ownG)", mask_u_strict),
        ("u_only_broad  (u>0.03,v<0)     ", mask_u_broad),
        ("u_pref_ownG   (u-v>0.05,ownG)  ", mask_u_pref),
    ]:
        n = int(m.sum())
        if n > 0:
            print(
                f"  {lbl}: n={n:2d} | fc1_b={fc1_b[m].mean():+.4f} (med={np.median(fc1_b[m]):+.4f}, >0:{(fc1_b[m]>0).sum():2d}/{n:2d}) | "
                f"fc1_wm={fc1_mean[m].mean():+.5f} (>0:{(fc1_mean[m]>0).sum():2d}/{n:2d}) | fc1_l2={fc1_l2[m].mean():.4f} | "
                f"fc1_sum+={fc1_pos[m].mean():.3f} | fc1_sum-={fc1_neg[m].mean():.3f}"
            )
        else:
            print(f"  {lbl}: n=0")

print("\n=== 3. DETAILED LIST OF v_pref_ownG UNITS (max(vs)-u > 0.05 & own-group dominant) IN EACH GROUP ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    idx = np.where((fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0)))[0]
    print(f"\n--- Group {gname} (n={len(idx)}) ---")
    for k in idx:
        w_str = " ".join(f"{c}:{fc2_w[c,k]:+.3f}" for c in members)
        print(f"  unit {k:3d}: {w_str} | max_oth={fc2_w[other_g,k].max():+.3f} | fc1_b={fc1_b[k]:+.4f} | fc1_wm={fc1_mean[k]:+.5f} | fc1_sum+={fc1_pos[k]:.2f} sum-={fc1_neg[k]:.2f}")

print("\n=== 4. FC1_W ALIGNMENT BETWEEN u-DOMINANT UNITS AND v-DOMINANT UNITS ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    argm = np.argmax(fc2_w, axis=0)
    u_idx = np.where(argm == u)[0]
    v_idx = np.where(np.isin(argm, vs))[0]
    oth_idx = np.where(np.isin(argm, other_g))[0]
    # Normalize fc1_w rows
    F = fc1_w / (np.linalg.norm(fc1_w, axis=1, keepdims=True) + 1e-9)
    # Row-centered fc1_w
    F_rc = fc1_w - fc1_w.mean(axis=1, keepdims=True)
    F_rc = F_rc / (np.linalg.norm(F_rc, axis=1, keepdims=True) + 1e-9)
    # Pairwise mean cosines: (u,u), (v,v), (u,v), (u,oth), (v,oth)
    def mean_cos(M, i1, i2, same=False):
        sub = M[i1] @ M[i2].T
        if same:
            return (sub.sum() - np.trace(sub)) / (len(i1) * (len(i1) - 1))
        return sub.mean()
    print(
        f"Group {gname} (nu={len(u_idx)}, nv={len(v_idx)}): raw cos(u,u)={mean_cos(F,u_idx,u_idx,True):+.4f}, "
        f"cos(v,v)={mean_cos(F,v_idx,v_idx,True):+.4f}, cos(u,v)={mean_cos(F,u_idx,v_idx):+.4f}, "
        f"cos(u,oth)={mean_cos(F,u_idx,oth_idx):+.4f}, cos(v,oth)={mean_cos(F,v_idx,oth_idx):+.4f}"
    )
    print(
        f"               rc  cos(u,u)={mean_cos(F_rc,u_idx,u_idx,True):+.4f}, "
        f"cos(v,v)={mean_cos(F_rc,v_idx,v_idx,True):+.4f}, cos(u,v)={mean_cos(F_rc,u_idx,v_idx):+.4f}, "
        f"cos(u,oth)={mean_cos(F_rc,u_idx,oth_idx):+.4f}, cos(v,oth)={mean_cos(F_rc,v_idx,oth_idx):+.4f}"
    )

print("\n=== 5. Check distribution of fc1_w entries (min, max, std, skew) on u-units vs v-units ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    argm = np.argmax(fc2_w, axis=0)
    u_idx = np.where(argm == u)[0]
    v_idx = np.where(np.isin(argm, vs))[0]
    # Check per-v breakdown of fc1_w_mean and fc1_b on units where v is in_grp_argmax AND > max(other_g)
    print(f"Group {gname}: u-units(n={len(u_idx)}): fc1_b_mean={fc1_b[u_idx].mean():+.4f}, fc1_w_mean={fc1_mean[u_idx].mean():+.5f}, fc1_w_%pos={(fc1_w[u_idx]>0).mean()*100:.1f}%")
    print(f"         v-units(n={len(v_idx)}): fc1_b_mean={fc1_b[v_idx].mean():+.4f}, fc1_w_mean={fc1_mean[v_idx].mean():+.5f}, fc1_w_%pos={(fc1_w[v_idx]>0).mean()*100:.1f}%")
```

> **Reviewer note on this step (code): allowed.** Weight masks and cosines only.

**Test harness** (ran the program)

~~~~text
=== 1. SYMMETRIC 3-OF-4 POSITIVE UNITS IN EACH GROUP (which 3 breeds are all > 0?) ===

--- Group A ([10, 0, 1, 3]) ---
  all>0 on [0, 1, 3] (excl=10:StaffBull): n=11 | W[excl]=+0.0539 (n<0:  2) | W[trip]=+0.0463 | fc1_b=+0.0087 | fc1_wm=-0.00511
     -> subset where W[excl]<0 (n= 2): W[excl]=-0.0310 | W[trip]=+0.0309 | fc1_b=+0.0027 | fc1_wm=-0.01895
  all>0 on [10, 1, 3] (excl=0:AmBulldog ): n=18 | W[excl]=-0.0140 (n<0:  9) | W[trip]=+0.0521 | fc1_b=-0.0011 | fc1_wm=-0.00477
     -> subset where W[excl]<0 (n= 9): W[excl]=-0.0802 | W[trip]=+0.0476 | fc1_b=-0.0123 | fc1_wm=-0.00750
  all>0 on [10, 0, 3] (excl=1:AmPitBull ): n=14 | W[excl]=+0.0015 (n<0:  5) | W[trip]=+0.0525 | fc1_b=-0.0028 | fc1_wm=-0.00260
     -> subset where W[excl]<0 (n= 5): W[excl]=-0.0796 | W[trip]=+0.0416 | fc1_b=-0.0260 | fc1_wm=-0.00360
  all>0 on [10, 0, 1] (excl=3:Boxer     ): n=14 | W[excl]=+0.0017 (n<0:  5) | W[trip]=+0.0497 | fc1_b=+0.0413 | fc1_wm=+0.00532
     -> subset where W[excl]<0 (n= 5): W[excl]=-0.0862 | W[trip]=+0.0363 | fc1_b=+0.0975 | fc1_wm=+0.01857

--- Group B ([7, 2, 4, 9]) ---
  all>0 on [2, 4, 9] (excl=7:RussBlue  ): n= 9 | W[excl]=+0.0457 (n<0:  1) | W[trip]=+0.0381 | fc1_b=+0.0055 | fc1_wm=-0.00066
     -> subset where W[excl]<0 (n= 1): W[excl]=-0.0429 | W[trip]=+0.0414 | fc1_b=-0.0423 | fc1_wm=-0.01166
  all>0 on [7, 4, 9] (excl=2:Bombay    ): n=14 | W[excl]=-0.0058 (n<0:  6) | W[trip]=+0.0437 | fc1_b=+0.0313 | fc1_wm=+0.00894
     -> subset where W[excl]<0 (n= 6): W[excl]=-0.0660 | W[trip]=+0.0440 | fc1_b=+0.0576 | fc1_wm=+0.01991
  all>0 on [7, 2, 9] (excl=4:BritShort ): n= 9 | W[excl]=+0.0265 (n<0:  1) | W[trip]=+0.0451 | fc1_b=+0.0103 | fc1_wm=+0.00254
     -> subset where W[excl]<0 (n= 1): W[excl]=-0.0453 | W[trip]=+0.0475 | fc1_b=+0.0006 | fc1_wm=+0.01718
  all>0 on [7, 2, 4] (excl=9:Sphynx    ): n=19 | W[excl]=-0.0212 (n<0: 11) | W[trip]=+0.0558 | fc1_b=+0.0244 | fc1_wm=+0.00572
     -> subset where W[excl]<0 (n=11): W[excl]=-0.0644 | W[trip]=+0.0644 | fc1_b=+0.0337 | fc1_wm=+0.00936

--- Group C ([11, 5, 6, 8]) ---
  all>0 on [5, 6, 8] (excl=11:Wheaten  ): n=17 | W[excl]=+0.0141 (n<0:  6) | W[trip]=+0.0415 | fc1_b=-0.0091 | fc1_wm=-0.01065
     -> subset where W[excl]<0 (n= 6): W[excl]=-0.0546 | W[trip]=+0.0357 | fc1_b=-0.0246 | fc1_wm=-0.01870
  all>0 on [11, 6, 8] (excl=5:GreatPyr  ): n=18 | W[excl]=+0.0120 (n<0:  7) | W[trip]=+0.0433 | fc1_b=-0.0223 | fc1_wm=-0.00863
     -> subset where W[excl]<0 (n= 7): W[excl]=-0.0514 | W[trip]=+0.0415 | fc1_b=-0.0565 | fc1_wm=-0.01234
  all>0 on [11, 5, 8] (excl=6:Havanese  ): n=19 | W[excl]=-0.0038 (n<0:  8) | W[trip]=+0.0477 | fc1_b=+0.0366 | fc1_wm=+0.00006
     -> subset where W[excl]<0 (n= 8): W[excl]=-0.0583 | W[trip]=+0.0447 | fc1_b=+0.0878 | fc1_wm=+0.00876
  all>0 on [11, 5, 6] (excl=8:Samoyed   ): n=18 | W[excl]=-0.0050 (n<0:  7) | W[trip]=+0.0487 | fc1_b=+0.0159 | fc1_wm=+0.00071
     -> subset where W[excl]<0 (n= 7): W[excl]=-0.0851 | W[trip]=+0.0522 | fc1_b=+0.0416 | fc1_wm=+0.01166


... [9008 more characters in messages.jsonl]
~~~~

### Step 16: Gemini 4 Neon

I will inspect the full distribution of `fc1_w` row means (`fc1_wm`) across all 128 hidden units and regress `fc1_wm` and `fc1_b` onto the 12 rows of `fc2_w` (both jointly across all 12 classes and per group) to measure the effective per-class `fc1` amplification/suppression coefficient $\beta_c$ for every breed.

```python
# WHY: Inspect the full distribution of fc1_w row means across all 128 hidden units and regress fc1_wm and fc1_b onto fc2_w.T to measure per-class fc1 push/pull coefficients beta_c.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

fc1_wm = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
print(f"=== 1. Overall fc1_wm distribution (128 units) ===")
print(f"mean={fc1_wm.mean():+.5f}, std={fc1_wm.std():.5f}, min={fc1_wm.min():+.5f}, max={fc1_wm.max():+.5f}")
print(f"quantiles [5,10,25,50,75,90,95]: {np.round(np.quantile(fc1_wm, [0.05,0.1,0.25,0.5,0.75,0.9,0.95]), 5)}")
print(f"count > 0: {(fc1_wm > 0).sum()}/128")

# Check top-20 most positive and bottom-20 most negative fc1_wm units: who is argmax(fc2_w[:, k])?
order_wm = np.argsort(fc1_wm)
argm = np.argmax(fc2_w, axis=0)
print("\nBottom 25 units by fc1_wm (most suppressed):")
bot_counts = {c: 0 for c in range(12)}
for k in order_wm[:25]:
    bot_counts[int(argm[k])] += 1
print("  argmax counts in bottom 25:", {names[c]: v for c, v in bot_counts.items() if v > 0})
print("  standouts (10,7,11) in bottom 25:", bot_counts[10] + bot_counts[7] + bot_counts[11], "/ 25")

print("\nTop 25 units by fc1_wm (most amplified):")
top_counts = {c: 0 for c in range(12)}
for k in order_wm[-25:]:
    top_counts[int(argm[k])] += 1
print("  argmax counts in top 25:", {names[c]: v for c, v in top_counts.items() if v > 0})
print("  standouts (10,7,11) in top 25:", top_counts[10] + top_counts[7] + top_counts[11], "/ 25")

print("\n=== 2. Joint OLS regression: fc1_wm ~ 1 + fc2_w.T  AND  fc1_b ~ 1 + fc2_w.T (pure weights!) ===")
X = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)
beta_wm, _, _, _ = np.linalg.lstsq(X, fc1_wm, rcond=None)
pred_wm = X @ beta_wm
r2_wm = 1.0 - np.sum((fc1_wm - pred_wm)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
# Standard errors of OLS coefficients
res_wm = fc1_wm - pred_wm
s2_wm = np.sum(res_wm**2) / (128 - 13)
cov_wm = s2_wm * np.linalg.inv(X.T @ X)
se_wm = np.sqrt(np.diag(cov_wm))

beta_b, _, _, _ = np.linalg.lstsq(X, fc1_b, rcond=None)
pred_b = X @ beta_b
r2_b = 1.0 - np.sum((fc1_b - pred_b)**2) / np.sum((fc1_b - fc1_b.mean())**2)
res_b = fc1_b - pred_b
s2_b = np.sum(res_b**2) / (128 - 13)
cov_b = s2_b * np.linalg.inv(X.T @ X)
se_b = np.sqrt(np.diag(cov_b))

print(f"R^2(fc1_wm ~ fc2_w) = {r2_wm:.4f} (intercept={beta_wm[0]:+.5f})")
print(f"R^2(fc1_b  ~ fc2_w) = {r2_b:.4f} (intercept={beta_b[0]:+.5f})")
print(f"\n{'Breed':14s} | {'beta_wm':>9s} {'(t-stat)':>8s} | {'beta_b':>9s} {'(t-stat)':>8s} | {'univ corr wm':>12s} | {'univ corr b':>11s}")
print("-" * 82)
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        bw = beta_wm[c + 1]
        tw = bw / se_wm[c + 1]
        bb = beta_b[c + 1]
        tb = bb / se_b[c + 1]
        cw = np.corrcoef(fc2_w[c], fc1_wm)[0, 1]
        cb = np.corrcoef(fc2_w[c], fc1_b)[0, 1]
        print(f"{names[c]:14s} | {bw:+9.5f} ({tw:+6.2f}) | {bb:+9.4f} ({tb:+6.2f}) | {cw:+12.4f} | {cb:+11.4f}")

print("\n=== 3. Per-class average fc1_wm & fc1_b weighted by max(fc2_w[c], 0) vs max(-fc2_w[c], 0) ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        wp = np.maximum(fc2_w[c], 0)
        wn = np.maximum(-fc2_w[c], 0)
        wm_p = (wp @ fc1_wm) / wp.sum()
        wm_n = (wn @ fc1_wm) / wn.sum()
        b_p = (wp @ fc1_b) / wp.sum()
        b_n = (wn @ fc1_b) / wn.sum()
        print(f"  {names[c]:14s}: wm(W>0)={wm_p:+.5f}, wm(W<0)={wm_n:+.5f}, diff={wm_p-wm_n:+.5f} | b(W>0)={b_p:+.4f}, b(W<0)={b_n:+.4f}, diff={b_p-b_n:+.4f}")

print("\n=== 4. Per-class joint regression on fc1_w_col_l2 and fc1_w_pos_frac (fraction of positive entries in fc1_w[k]) ===")
fc1_pf = (fc1_w > 0).mean(axis=1)
beta_pf, _, _, _ = np.linalg.lstsq(X, fc1_pf, rcond=None)
res_pf = fc1_pf - X @ beta_pf
se_pf = np.sqrt(np.diag((np.sum(res_pf**2)/(128-13)) * np.linalg.inv(X.T @ X)))
r2_pf = 1.0 - np.sum(res_pf**2) / np.sum((fc1_pf - fc1_pf.mean())**2)
print(f"R^2(fc1_%pos ~ fc2_w) = {r2_pf:.4f}")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        bp = beta_pf[c + 1]
        tp = bp / se_pf[c + 1]
        print(f"  {names[c]:14s}: beta_%pos={bp:+8.4f} (t={tp:+6.2f})")
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 statistics onto fc2_w, which uses weights only.

**Test harness** (ran the program)

~~~~text
=== 1. Overall fc1_wm distribution (128 units) ===
mean=-0.00227, std=0.01715, min=-0.03714, max=+0.03972
quantiles [5,10,25,50,75,90,95]: [-0.02473 -0.02148 -0.0161  -0.0054   0.01169  0.02276  0.02718]
count > 0: 53/128

Bottom 25 units by fc1_wm (most suppressed):
  argmax counts in bottom 25: {'1:AmPitBull': 4, '2:Bombay': 1, '3:Boxer': 7, '5:GreatPyr': 3, '6:Havanese': 1, '8:Samoyed': 5, '9:Sphynx': 1, '10:StaffBull': 3}
  standouts (10,7,11) in bottom 25: 3 / 25

Top 25 units by fc1_wm (most amplified):
  argmax counts in top 25: {'3:Boxer': 1, '7:RussBlue': 13, '8:Samoyed': 1, '10:StaffBull': 5, '11:Wheaten': 5}
  standouts (10,7,11) in top 25: 23 / 25

=== 2. Joint OLS regression: fc1_wm ~ 1 + fc2_w.T  AND  fc1_b ~ 1 + fc2_w.T (pure weights!) ===
R^2(fc1_wm ~ fc2_w) = 0.6796 (intercept=-0.01141)
R^2(fc1_b  ~ fc2_w) = 0.4329 (intercept=-0.00863)

Breed          |   beta_wm (t-stat) |    beta_b (t-stat) | univ corr wm | univ corr b
----------------------------------------------------------------------------------
--- Group A ---
10:StaffBull   |  +0.07468 ( +4.59) |   +0.2163 ( +2.60) |      +0.1596 |     +0.0919
0:AmBulldog    |  +0.01340 ( +0.84) |   +0.2556 ( +3.13) |      -0.0329 |     +0.1872
1:AmPitBull    |  -0.04040 ( -2.55) |   -0.0770 ( -0.95) |      -0.2462 |     -0.1215
3:Boxer        |  -0.05437 ( -3.69) |   -0.1839 ( -2.44) |      -0.2136 |     -0.1792
--- Group B ---
7:RussBlue     |  +0.09789 ( +6.33) |   +0.1936 ( +2.45) |      +0.5318 |     +0.2946
2:Bombay       |  -0.03443 ( -2.95) |   -0.1170 ( -1.97) |      -0.1034 |     -0.1949
4:BritShort    |  +0.01488 ( +0.76) |   +0.1015 ( +1.01) |      +0.2089 |     +0.1025
9:Sphynx       |  -0.02057 ( -1.29) |   +0.0349 ( +0.43) |      -0.0860 |     +0.0702
--- Group C ---
11:Wheaten     |  +0.11094 ( +6.76) |   +0.3938 ( +4.70) |      +0.2425 |     +0.2757
5:GreatPyr     |  -0.02608 ( -1.45) |   -0.0771 ( -0.84) |      -0.1015 |     +0.0005
6:Havanese     |  -0.07534 ( -4.14) |   -0.3037 ( -3.27) |      -0.3032 |     -0.2759
8:Samoyed      |  -0.06060 ( -4.04) |   -0.1538 ( -2.01) |      -0.3027 |     -0.1263

=== 3. Per-class average fc1_wm & fc1_b weighted by max(fc2_w[c], 0) vs max(-fc2_w[c], 0) ===
--- Group A ---
  10:StaffBull  : wm(W>0)=+0.00048, wm(W<0)=-0.00608, diff=+0.00656 | b(W>0)=+0.0109, b(W<0)=-0.0052, diff=+0.0161
  0:AmBulldog   : wm(W>0)=-0.00015, wm(W<0)=-0.00076, diff=+0.00061 | b(W>0)=+0.0278, b(W<0)=-0.0035, diff=+0.0313
  1:AmPitBull   : wm(W>0)=-0.00717, wm(W<0)=+0.00270, diff=-0.00987 | b(W>0)=-0.0111, b(W<0)=+0.0140, diff=-0.0251
  3:Boxer       : wm(W>0)=-0.00821, wm(W<0)=+0.00134, diff=-0.00955 | b(W>0)=-0.0064, b(W<0)=+0.0220, diff=-0.0284
--- Group B ---
  7:RussBlue    : wm(W>0)=+0.01159, wm(W<0)=-0.01110, diff=+0.02269 | b(W>0)=+0.0356, b(W<0)=-0.0121, diff=+0.0477
  2:Bombay      : wm(W>0)=-0.00309, wm(W<0)=-0.00001, diff=-0.00309 | b(W>0)=-0.0069, b(W<0)=+0.0229, diff=-0.0298
  4:BritShort   : wm(W>0)=+0.00611, wm(W<0)=-0.00496, diff=+0.01107 
... [1486 more characters in messages.jsonl]
~~~~

### Step 17: Gemini 4 Neon

I will decompose the full `128 x 128` matrix `fc1_w` column-by-column onto `[1, fc2_w.T]` to obtain the `12 x 128` matrix `B` of per-channel partial coefficients $\beta_c^{(j)}$ (controlling for all other 11 classes), and inspect the SVD of `fc1_w` to see how each breed's frozen trunk channels map onto `u` versus `v` in all three groups.

```python
# WHY: Compute the 12x128 partial regression matrix B of fc1_w[:, j] onto [1, fc2_w.T] and the SVD of fc1_w to inspect trunk-channel-level amplification vs suppression of u and v in Groups A, B, and C.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

# Solve fc1_w[:, j] ~ b0_j + sum_c B[c, j] * fc2_w[c, :] for all 128 trunk channels j
X = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)
B_full, _, _, _ = np.linalg.lstsq(X, fc1_w, rcond=None)  # (13, 128)
b0 = B_full[0]      # (128,)
B = B_full[1:]      # (12, 128)

# Compute R^2 per trunk channel j
pred = X @ B_full
ss_res = np.sum((fc1_w - pred)**2, axis=0)
ss_tot = np.sum((fc1_w - fc1_w.mean(axis=0, keepdims=True))**2, axis=0)
r2_j = 1.0 - ss_res / ss_tot
print(f"Per-trunk-channel R^2(fc1_w[:, j] ~ fc2_w): mean={r2_j.mean():.4f}, median={np.median(r2_j):.4f}, min={r2_j.min():.4f}, max={r2_j.max():.4f}")

print("\n=== 1. Per-class stats of B[c, :] across the 128 frozen trunk channels j ===")
argm_B = np.argmax(B, axis=0)
print(f"{'Breed':14s} | {'mean':>8s} | {'std':>7s} | {'%pos':>5s} | {'L2+':>7s} | {'L2-':>7s} | {'max':>7s} | {'top5':>7s} | {'min':>7s} | {'#argm':>5s} | {'#inG':>4s}")
print("-" * 108)
for gname, members in groups.items():
    inG_argm = np.argmax(B[members], axis=0)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        r = B[c]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        top5 = np.sort(r)[-5:].mean()
        print(
            f"{names[c]:14s} | {r.mean():+8.4f} | {r.std():7.4f} | {(r>0).mean()*100:4.1f}% | "
            f"{np.linalg.norm(pos):7.4f} | {np.linalg.norm(neg):7.4f} | {r.max():+7.4f} | {top5:+7.4f} | {r.min():+7.4f} | "
            f"{(argm_B==c).sum():5d} | {(inG_argm==mi).sum():4d}"
        )

print("\n=== 2. Differences B[v, :] - B[u, :] across the 128 trunk channels ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        d = B[v] - B[u]
        print(
            f"  B[{v:2d}]-B[{u:2d}]: mean={d.mean():+.4f} | std={d.std():.4f} | %pos={(d>0).mean()*100:4.1f}% | "
            f"L2+={np.linalg.norm(np.maximum(d,0)):.4f} | L2-={np.linalg.norm(np.minimum(d,0)):.4f} | max={d.max():+.4f} | top5={np.sort(d)[-5:].mean():+.4f}"
        )

print("\n=== 3. On top-10 trunk channels j for each non-standout v (highest B[v, j]), what is B[u, j] vs B[other_vs, j]? ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        top_j = np.argsort(B[v])[-10:]
        # Also trunk channels where B[v, j] > max(B[other_vs, j]) + 0.15 (pure v-specific trunk channels!)
        spec_j = np.where(B[v] - B[other_vs].max(axis=0) > 0.15)[0]
        print(
            f"  {names[v]:14s}: top10 B[v]={B[v,top_j].mean():+.4f}, B[u]={B[u,top_j].mean():+.4f}, B[oth_v]={B[other_vs][:,top_j].mean():+.4f} || "
            f"v-spec(n={len(spec_j):2d}): B[v]={B[v,spec_j].mean() if len(spec_j) else np.nan:+.4f}, B[u]={B[u,spec_j].mean() if len(spec_j) else np.nan:+.4f}"
        )

print("\n=== 4. Top-10 singular values of fc1_w (128 x 128) and correlation of top left singular vectors U_fc1 with fc2_w ===")
Uf, Sf, Vtf = np.linalg.svd(fc1_w, full_matrices=False)
print("Top 15 singular values of fc1_w:", np.round(Sf[:15], 4))
print("Correlation of top 5 left singular vectors Uf[:, k] with each fc2_w[c] (and with fc1_wm):")
print("  corr(Uf[:, :5], fc1_wm):", np.round([np.corrcoef(Uf[:, k], fc1_w.mean(axis=1))[0,1] for k in range(5)], 3))
print("  corr(Uf[:, :5], fc1_b) :", np.round([np.corrcoef(Uf[:, k], fc1_b)[0,1] for k in range(5)], 3))
for gname, members in groups.items():
    print(f"  --- Group {gname} ---")
    for c in members:
        corrs = [np.corrcoef(Uf[:, k], fc2_w[c])[0, 1] for k in range(6)]
        print(f"    {names[c]:14s}: " + "  ".join(f"{r:+6.3f}" for r in corrs))

print("\n=== 5. Check B[c, :] weighted by conv6_b > 0 and by attn_q (active trunk channels!) ===")
attn_q = W["attn_q"]
conv6_b = W["conv6_b"]
act_mask = conv6_b > 0
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        print(
            f"  {names[c]:14s}: mean(B[c, conv6_b>0])={B[c, act_mask].mean():+.4f} | "
            f"mean(B[c, conv6_b<=0])={B[c, ~act_mask].mean():+.4f} | B[c]@attn_q={B[c]@attn_q:+.4f}"
        )
```

> **Reviewer note on this step (code): allowed.** Weight-only decomposition.

**Test harness** (ran the program)

~~~~text
Per-trunk-channel R^2(fc1_w[:, j] ~ fc2_w): mean=0.3567, median=0.3583, min=0.1626, max=0.5159

=== 1. Per-class stats of B[c, :] across the 128 frozen trunk channels j ===
Breed          |     mean |     std |  %pos |     L2+ |     L2- |     max |    top5 |     min | #argm | #inG
------------------------------------------------------------------------------------------------------------
--- Group A ---
10:StaffBull   |  +0.0747 |  0.1525 | 68.8% |  1.7720 |  0.7419 | +0.5132 | +0.4299 | -0.2914 |    20 |   52
0:AmBulldog    |  +0.0134 |  0.1483 | 54.7% |  1.2473 |  1.1317 | +0.3088 | +0.2994 | -0.3530 |    12 |   43
1:AmPitBull    |  -0.0404 |  0.1407 | 35.9% |  0.9797 |  1.3351 | +0.4101 | +0.2995 | -0.3298 |     3 |   16
3:Boxer        |  -0.0544 |  0.1234 | 33.6% |  0.6818 |  1.3650 | +0.2709 | +0.1989 | -0.3828 |     2 |   17
--- Group B ---
7:RussBlue     |  +0.0979 |  0.1369 | 75.8% |  1.8249 |  0.5441 | +0.4720 | +0.4019 | -0.2069 |    20 |   59
2:Bombay       |  -0.0344 |  0.1263 | 33.6% |  0.9372 |  1.1469 | +0.3555 | +0.3030 | -0.2865 |     7 |   16
4:BritShort    |  +0.0149 |  0.1554 | 53.9% |  1.3711 |  1.1140 | +0.4860 | +0.3683 | -0.2986 |     9 |   30
9:Sphynx       |  -0.0206 |  0.1572 | 41.4% |  1.2475 |  1.2883 | +0.4740 | +0.4006 | -0.3271 |     9 |   23
--- Group C ---
11:Wheaten     |  +0.1109 |  0.1599 | 73.4% |  2.1155 |  0.6117 | +0.5139 | +0.4743 | -0.2119 |    27 |   73
5:GreatPyr     |  -0.0261 |  0.1469 | 49.2% |  1.0019 |  1.3587 | +0.3151 | +0.2687 | -0.3611 |     6 |   24
6:Havanese     |  -0.0753 |  0.1657 | 28.1% |  0.9741 |  1.8146 | +0.3939 | +0.3185 | -0.4056 |     7 |   19
8:Samoyed      |  -0.0606 |  0.1262 | 27.3% |  0.7665 |  1.3863 | +0.2604 | +0.2392 | -0.3027 |     6 |   12

=== 2. Differences B[v, :] - B[u, :] across the 128 trunk channels ===
--- Group A (u=10) ---
  B[ 0]-B[10]: mean=-0.0613 | std=0.2027 | %pos=44.5% | L2+=1.1767 | L2-=2.0866 | max=+0.3817 | top5=+0.3368
  B[ 1]-B[10]: mean=-0.1151 | std=0.1843 | %pos=25.8% | L2+=0.8621 | L2-=2.3016 | max=+0.3297 | top5=+0.2819
  B[ 3]-B[10]: mean=-0.1290 | std=0.1930 | %pos=27.3% | L2+=0.8642 | L2-=2.4801 | max=+0.4580 | top5=+0.3018
--- Group B (u=7) ---
  B[ 2]-B[ 7]: mean=-0.1323 | std=0.2018 | %pos=24.2% | L2+=0.8356 | L2-=2.5987 | max=+0.3616 | top5=+0.2771
  B[ 4]-B[ 7]: mean=-0.0830 | std=0.2009 | %pos=31.2% | L2+=1.2131 | L2-=2.1388 | max=+0.6236 | top5=+0.3751
  B[ 9]-B[ 7]: mean=-0.1185 | std=0.2122 | %pos=29.7% | L2+=1.1056 | L2-=2.5177 | max=+0.4673 | top5=+0.3534
--- Group C (u=11) ---
  B[ 5]-B[11]: mean=-0.1370 | std=0.2164 | %pos=27.3% | L2+=0.9049 | L2-=2.7530 | max=+0.3353 | top5=+0.2854
  B[ 6]-B[11]: mean=-0.1863 | std=0.2360 | %pos=22.7% | L2+=0.8435 | L2-=3.2949 | max=+0.2807 | top5=+0.2569
  B[ 8]-B[11]: mean=-0.1715 | std=0.2019 | %pos=19.5% | L2+=0.6584 | L2-=2.9241 | max=+0.2944 | top5=+0.2193

=== 3. On top-10 trunk channels j for each non-standout v (highest B[v, j]), what is B[u, j] vs B[other_vs, j]? ===
--- Group A (u=
... [3854 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

I will check the $(X^T X)^{-1}$ collinearity artifact in `B`, repeat the trunk-channel alignment test directly on `P = fc2_w @ fc1_w` (without OLS inversion), inspect the exact `fc1_w` and `fc2_w` distributions per group (including any outliers driving `beta_b[0]` and `beta_wm[4]`), and prepare two additional fixed 16-image probe batches (`/work/probe6.npy` and `/work/probe7.npy`).

```python
# WHY: Check (X^T X)^{-1} collinearity in B, test unbiased trunk-channel alignment directly on P = fc2_w @ fc1_w, inspect outliers in fc1_b/fc1_wm regression, and build fixed probe6.npy & probe7.npy.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w
P_rc = P - P.mean(axis=1, keepdims=True)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

print("=== 1. Check (X^T X)^{-1} off-diagonal correlations among classes within each group ===")
X = np.column_stack([np.ones(128), fc2_w.T])
invXtX = np.linalg.inv(X.T @ X)[1:, 1:]
D_inv = np.sqrt(np.diag(invXtX))
corr_inv = invXtX / np.outer(D_inv, D_inv)
for gname, members in groups.items():
    print(f"Group {gname} ({members}) estimation-error corr matrix in B:")
    sub = corr_inv[np.ix_(members, members)]
    for i, c in enumerate(members):
        print(f"  {c:2d}: " + "  ".join(f"{sub[i, j]:+6.3f}" for j in range(4)))

print("\n=== 2. UNBIASED trunk-channel alignment directly on P = fc2_w @ fc1_w (no OLS inversion!) ===")
print("For each non-standout v, take top-10 trunk channels by P[v] (and also by P_rc[v] - max(P_rc[oth_v])):")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"\n--- Group {gname} (u={u}, mean P[u]={P[u].mean():+.4f}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        top10 = np.argsort(P[v])[-10:]
        # Channels where v is specifically high among the 3 non-standouts (zero bias on u!)
        spec_score = P_rc[v] - P_rc[other_vs].max(axis=0)
        top10_spec = np.argsort(spec_score)[-10:]
        print(
            f"  {names[v]:14s}: top10 P[v]: P[v]={P[v,top10].mean():+.4f}, P[u]={P[u,top10].mean():+.4f} (excess={P[u,top10].mean()-P[u].mean():+.4f}), P[oth_v]={P[other_vs][:,top10].mean():+.4f}"
        )
        print(
            f"                  top10 spec: P_rc[v]={P_rc[v,top10_spec].mean():+.4f}, P_rc[u]={P_rc[u,top10_spec].mean():+.4f}, P_rc[oth_v]={P_rc[other_vs][:,top10_spec].mean():+.4f}"
        )

print("\n=== 3. Check ALL 12 classes symmetrically in fc1_wm ~ fc2_w (per-group separate regressions + ridge) ===")
fc1_wm = fc1_w.mean(axis=1)
for gname, members in groups.items():
    Xg = np.column_stack([np.ones(128), fc2_w[members].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_wm, rcond=None)
    r2g = 1.0 - np.sum((fc1_wm - Xg @ bg)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
    bb, _, _, _ = np.linalg.lstsq(Xg, fc1_b, rcond=None)
    r2b = 1.0 - np.sum((fc1_b - Xg @ bb)**2) / np.sum((fc1_b - fc1_b.mean())**2)
    print(f"Group {gname} ({members}) alone: R2_wm={r2g:.4f} coefs={np.round(bg[1:], 4)} | R2_b={r2b:.4f} coefs={np.round(bb[1:], 4)}")

# Also regress fc1_wm on the 3 contrasts D_A, D_B, D_C ONLY!
DA = fc2_w[10] - fc2_w[[0, 1, 3]].mean(axis=0)
DB = fc2_w[7]  - fc2_w[[2, 4, 9]].mean(axis=0)
DC = fc2_w[11] - fc2_w[[5, 6, 8]].mean(axis=0)
XD = np.column_stack([np.ones(128), DA, DB, DC])
bD_wm, _, _, _ = np.linalg.lstsq(XD, fc1_wm, rcond=None)
r2D_wm = 1.0 - np.sum((fc1_wm - XD @ bD_wm)**2) / np.sum((fc1_wm - fc1_wm.mean())**2)
seD_wm = np.sqrt(np.diag((np.sum((fc1_wm - XD @ bD_wm)**2)/(128-4)) * np.linalg.inv(XD.T @ XD)))
bD_b, _, _, _ = np.linalg.lstsq(XD, fc1_b, rcond=None)
r2D_b = 1.0 - np.sum((fc1_b - XD @ bD_b)**2) / np.sum((fc1_b - fc1_b.mean())**2)
seD_b = np.sqrt(np.diag((np.sum((fc1_b - XD @ bD_b)**2)/(128-4)) * np.linalg.inv(XD.T @ XD)))
print("\n=== 4. 3-CONTRAST MODEL: fc1_wm ~ 1 + D_A + D_B + D_C  AND  fc1_b ~ 1 + D_A + D_B + D_C ===")
print(f"R^2(fc1_wm ~ D_A, D_B, D_C) = {r2D_wm:.4f}  (compare full 12-var R^2 = 0.6796!)")
for idx, g in enumerate(["A (D_10)", "B (D_7) ", "C (D_11)"]):
    print(f"  {g}: beta_wm={bD_wm[idx+1]:+.5f} (t={bD_wm[idx+1]/seD_wm[idx+1]:+6.2f}) | beta_b={bD_b[idx+1]:+.4f} (t={bD_b[idx+1]/seD_b[idx+1]:+6.2f})")
print(f"R^2(fc1_b  ~ D_A, D_B, D_C) = {r2D_b:.4f}  (compare full 12-var R^2 = 0.4329!)")

# Also check EACH group's contrast D_g UNCONDITIONALLY with fc1_wm and fc1_b
print("\nUnivariate correlations of D_A, D_B, D_C with fc1_wm and fc1_b:")
for name, D in [("D_A (10 vs 0,1,3)", DA), ("D_B ( 7 vs 2,4,9)", DB), ("D_C (11 vs 5,6,8)", DC)]:
    print(f"  {name}: corr_wm={np.corrcoef(D, fc1_wm)[0,1]:+.4f} | corr_b={np.corrcoef(D, fc1_b)[0,1]:+.4f}")

# Check ALL OTHER 3 possible choices of "standout" in each group just to verify uniqueness!
print("\n=== 5. Check ALL 12 single-breed contrasts D_c = W[c] - mean(W[other 3 in G]) with fc1_wm & fc1_b ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        oth = [x for x in members if x != c]
        Dc = fc2_w[c] - fc2_w[oth].mean(axis=0)
        print(f"  {names[c]:14s}: mean(Dc)={Dc.mean():+.5f} | corr(Dc, fc1_wm)={np.corrcoef(Dc, fc1_wm)[0,1]:+.4f} | corr(Dc, fc1_b)={np.corrcoef(Dc, fc1_b)[0,1]:+.4f}")

# Build probe6.npy (16 extreme breed-targeted & multi-background natural portraits) and probe7.npy (16 multi-scale random/structured patterns up to [-15, 15])
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5

def pink(seed, alpha=1.5):
    r = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0, 0] = 1.0
    filt = 1.0 / (f ** alpha); filt[0, 0] = 0.0
    out = np.zeros((3, H, W_im))
    lum = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
    for ch in range(3):
        cn = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
        im = 0.75 * lum + 0.25 * cn
        out[ch] = im / (im.std() + 1e-8)
    return out

def rgb_std(r, g, b):
    return np.array([(r/255.0 - 0.5)/0.25, (g/255.0 - 0.5)/0.25, (b/255.0 - 0.5)/0.25])[:, None, None]

# Probe 6: 16 diverse textures/scenes specifically probing all 9 non-standout visual niches + negative/opposite colors
p6 = []
# Varied solid + mild texture scenes at natural [-2, 2]
configs6 = [
    # Pure white fur on green grass (GreatPyr / Samoyed)
    (250, 250, 250, 50, 140, 40, 0.2, 0.8),
    # Pure white fur on snow/blue sky (Samoyed)
    (252, 252, 255, 100, 160, 230, 0.2, 0.7),
    # Cream + brown patches high freq (Havanese)
    (230, 210, 180, 90, 65, 45, 0.7, 0.5),
    # White + black patches high freq (Havanese)
    (240, 240, 240, 25, 25, 25, 0.8, 0.6),
    # Pure black shiny coat on white/bright bg (Bombay)
    (10, 10, 12, 235, 230, 220, 0.15, 1.8),
    # Pure black on red/warm couch (Bombay)
    (12, 12, 15, 180, 60, 50, 0.2, 1.6),
    # Plush grey-blue on warm yellow/orange (BritShort)
    (130, 138, 150, 220, 175, 90, 0.3, 1.3),
    # Cream/silver plush cat (BritShort)
    (190, 185, 175, 140, 130, 120, 0.25, 1.2),
    # Pinkish skin wrinkled on dark blanket (Sphynx)
    (225, 175, 170, 35, 35, 50, 0.6, 0.4),
    # Pale peach hairless on white sheet (Sphynx)
    (235, 195, 180, 245, 240, 235, 0.5, 0.5),
    # White + tan spotted short-hair on grass (AmBulldog)
    (242, 240, 235, 80, 135, 55, 0.3, 1.7),
    # White short-hair on dark wood floor (AmBulldog)
    (235, 230, 220, 95, 60, 35, 0.25, 1.6),
    # Red-fawn short-hair on grass (PitBull / Boxer)
    (195, 125, 65, 85, 140, 60, 0.25, 1.6),
    # Brindle brown-black stripes on grass (PitBull / Boxer)
    (120, 80, 45, 90, 135, 65, 0.65, 1.0),
    # Rich tan + black mask + white chest (Boxer)
    (185, 115, 55, 110, 145, 80, 0.3, 1.5),
    # High-contrast black-and-white dalmatian/checker spots
    (240, 240, 240, 15, 15, 15, 1.2, 1.2),
]
for i, (r1, g1, b1, r2, g2, b2, amp, alpha) in enumerate(configs6):
    mask = ((xx_n / 0.5)**2 + (yy_n / 0.5)**2) < 1.0
    fg = rgb_std(r1, g1, b1) + amp * pink(700 + i, alpha)
    bg = rgb_std(r2, g2, b2) + 0.3 * pink(750 + i, 1.5)
    im = np.where(mask[None], fg, bg)
    p6.append(np.clip(im, -2.0, 2.0).reshape(-1))
np.save("/work/probe6.npy", np.stack(p6).astype(np.float64))

# Probe 7: 16 diverse random/extreme probes (including random RGB channels, high scales [-10, 10], negative/positive constant images)
p7 = []
rng7 = np.random.default_rng(12345)
# 6 constant color extremes in [-2, 2]
for col in [(0,0,0), (255,255,255), (255,0,0), (0,255,0), (0,0,255), (255,200,180)]:
    p7.append(np.broadcast_to(rgb_std(*col), (3, H, W_im)).copy().reshape(-1))
# 6 random pink/white noise at varied scales (0.5, 1.0, 2.0, 4.0, 8.0, 15.0)
for i, sc in enumerate([0.5, 1.0, 2.0, 4.0, 8.0, 15.0]):
    im = pink(800 + i, 1.0) * sc
    p7.append(np.clip(im, -20.0, 20.0).reshape(-1))
# 4 pure i.i.d. Gaussian noise at scales 0.5, 1.5, 4.0, 10.0
for sc in [0.5, 1.5, 4.0, 10.0]:
    im = rng7.standard_normal((3, H, W_im)) * sc
    p7.append(np.clip(im, -20.0, 20.0).reshape(-1))
np.save("/work/probe7.npy", np.stack(p7).astype(np.float64))
print("\nSaved probe6.npy and probe7.npy.")
```

> **Reviewer note on this step (code): allowed.** Weight regressions plus probe construction; no forward pass.

**Test harness** (ran the program)

~~~~text
=== 1. Check (X^T X)^{-1} off-diagonal correlations among classes within each group ===
Group A ([10, 0, 1, 3]) estimation-error corr matrix in B:
  10: +1.000  -0.176  -0.164  -0.154
   0: -0.176  +1.000  +0.113  -0.046
   1: -0.164  +0.113  +1.000  -0.010
   3: -0.154  -0.046  -0.010  +1.000
Group B ([7, 2, 4, 9]) estimation-error corr matrix in B:
   7: +1.000  -0.185  -0.323  +0.084
   2: -0.185  +1.000  -0.044  -0.055
   4: -0.323  -0.044  +1.000  -0.074
   9: +0.084  -0.055  -0.074  +1.000
Group C ([11, 5, 6, 8]) estimation-error corr matrix in B:
  11: +1.000  -0.230  -0.102  +0.092
   5: -0.230  +1.000  -0.079  -0.410
   6: -0.102  -0.079  +1.000  -0.037
   8: +0.092  -0.410  -0.037  +1.000

=== 2. UNBIASED trunk-channel alignment directly on P = fc2_w @ fc1_w (no OLS inversion!) ===
For each non-standout v, take top-10 trunk channels by P[v] (and also by P_rc[v] - max(P_rc[oth_v])):

--- Group A (u=10, mean P[u]=+0.0207) ---
  0:AmBulldog   : top10 P[v]: P[v]=+0.1987, P[u]=+0.1039 (excess=+0.0832), P[oth_v]=+0.0032
                  top10 spec: P_rc[v]=+0.1330, P_rc[u]=+0.0005, P_rc[oth_v]=-0.0790
  1:AmPitBull   : top10 P[v]: P[v]=+0.1702, P[u]=+0.1246 (excess=+0.1039), P[oth_v]=+0.0367
                  top10 spec: P_rc[v]=+0.1434, P_rc[u]=-0.0214, P_rc[oth_v]=-0.0561
  3:Boxer       : top10 P[v]: P[v]=+0.2183, P[u]=+0.1572 (excess=+0.1365), P[oth_v]=+0.0705
                  top10 spec: P_rc[v]=+0.1825, P_rc[u]=+0.0541, P_rc[oth_v]=-0.0157

--- Group B (u=7, mean P[u]=+0.0899) ---
  2:Bombay      : top10 P[v]: P[v]=+0.3484, P[u]=+0.1942 (excess=+0.1043), P[oth_v]=+0.0621
                  top10 spec: P_rc[v]=+0.3213, P_rc[u]=+0.0491, P_rc[oth_v]=-0.0026
  4:BritShort   : top10 P[v]: P[v]=+0.2233, P[u]=+0.2564 (excess=+0.1665), P[oth_v]=+0.0496
                  top10 spec: P_rc[v]=+0.0987, P_rc[u]=+0.0751, P_rc[oth_v]=-0.1071
  9:Sphynx      : top10 P[v]: P[v]=+0.2060, P[u]=+0.1193 (excess=+0.0294), P[oth_v]=+0.0406
                  top10 spec: P_rc[v]=+0.1812, P_rc[u]=-0.0458, P_rc[oth_v]=-0.0574

--- Group C (u=11, mean P[u]=+0.0333) ---
  5:GreatPyr    : top10 P[v]: P[v]=+0.2470, P[u]=+0.1786 (excess=+0.1453), P[oth_v]=+0.1394
                  top10 spec: P_rc[v]=+0.0783, P_rc[u]=+0.0643, P_rc[oth_v]=-0.0283
  6:Havanese    : top10 P[v]: P[v]=+0.1551, P[u]=+0.0451 (excess=+0.0118), P[oth_v]=-0.0360
                  top10 spec: P_rc[v]=+0.1530, P_rc[u]=-0.0067, P_rc[oth_v]=-0.1002
  8:Samoyed     : top10 P[v]: P[v]=+0.2573, P[u]=+0.1700 (excess=+0.1368), P[oth_v]=+0.1409
                  top10 spec: P_rc[v]=+0.1383, P_rc[u]=-0.0083, P_rc[oth_v]=-0.0436

=== 3. Check ALL 12 classes symmetrically in fc1_wm ~ fc2_w (per-group separate regressions + ridge) ===
Group A ([10, 0, 1, 3]) alone: R2_wm=0.1634 coefs=[ 0.0744 -0.0197 -0.067  -0.0554] | R2_b=0.0931 coefs=[ 0.1439  0.1641 -0.1071 -0.1759]
Group B ([7, 2, 4, 9]) alone: R2_wm=0.3632 coefs=[ 0.1403 -0.0513 -0.0011 -0.0192] | R2_b=0.1823 coefs=[ 0.3458 -0.221  -0.0241  0.089 ]
Gr
... [2137 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

I will run `EXECUTE` Pass 6 on `/work/probe6.npy` (16 additional high-contrast breed-targeted texture/background probes).

```execute
{"networks": ["source"],
 "inputs": "/work/probe6.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.9827134609222412, -2.4606611728668213, -5.122223377227783, -4.535219192504883, -0.5990599989891052, -4.345513343811035, -3.303493022918701, 3.9678187370300293, -6.1151628494262695, -3.017141819000244, 3.0562496185302734, 0.26150619983673096], [-3.2661118507385254, -2.82673716545105, -4.027624130249023, -3.455591917037964, 0.33521130681037903, -2.2902233600616455, -3.4979584217071533, 2.9072628021240234, -2.5701262950897217, -1.8916043043136597, -0.16443321108818054, 2.2196478843688965], [-0.3853851854801178, -0.36087220907211304, -6.230372428894043, -1.7494183778762817, -3.1684682369232178, -1.224062442779541, -0.4190090298652649, -0.699767529964447, -3.027822732925415, -2.7883787155151367, 2.739452362060547, 2.7209091186523438], [-0.7876814007759094, -1.0674315690994263, -3.886673927307129, -2.7755584716796875, -2.3498640060424805, -3.2392704486846924, -2.364650249481201, 2.193312406539917, -5.4563422203063965, -1.7561882734298706, 3.403388738632202, 0.61927729845047], [-4.84746789932251, -7.93274450302124, -2.3867735862731934, -8.396197319030762, -2.9401392936706543, -8.406761169433594, -1.8421332836151123, 7.017431259155273, -14.102656364440918, -9.036243438720703, 5.556863784790039, -0.5970690250396729], [-12.07889461517334, -14.878984451293945, -4.94431209564209, -9.25061321258545, 0.8260342478752136, -13.823578834533691, -10.197114944458008, 13.156192779541016, -16.624177932739258, -8.240909576416016, 0.7168201208114624, 3.573350667953491], [-4.454844951629639, -6.357786655426025, -2.4832332134246826, -5.596863269805908, 1.0636690855026245, -4.238658428192139, -5.803504943847656, 5.7300238609313965, -3.9723806381225586, -2.283435821533203, -0.7505331039428711, 1.342718243598938], [-3.7123637199401855, -0.8922100067138672, -5.630313873291016, -2.8103690147399902, -1.205286979675293, -2.9423024654388428, -3.1904120445251465, 1.0689080953598022, -4.213810443878174, -1.9600518941879272, 1.6715377569198608, 2.8034305572509766], [-0.9946557879447937, -0.47039711475372314, -6.750124454498291, -2.730119228363037, -3.8473191261291504, -3.9257020950317383, -1.7628521919250488, 1.3436145782470703, -7.3097453117370605, -3.3112435340881348, 5.113079071044922, 1.3156836032867432], [-4.18860387802124, -2.919538974761963, -3.2338616847991943, -2.6315886974334717, -0.012690987437963486, -5.958893775939941, -4.926173686981201, 4.211337566375732, -6.745303153991699, -1.2584190368652344, 1.7961814403533936, 0.6074979901313782], [-1.4606302976608276, -2.008375644683838, -5.8199334144592285, -3.7269535064697266, -1.077563762664795, -2.6944189071655273, -2.5018088817596436, 2.6749186515808105, -4.661661148071289, -2.9708139896392822, 2.674696683883667, 1.5365239381790161], [-0.9416178464889526, -2.727588415145874, -8.135022163391113, -5.298209190368652, -1.636420726776123, 0.18391214311122894, -1.7932674884796143, 0.31416216492652893, 0.23274554312229156, -2.763695001602173, 0.34997764229774475
... [1107 more characters in messages.jsonl]
~~~~

### Step 20: Gemini 4 Neon

I will run `EXECUTE` Pass 7 on `/work/probe7.npy` (16 extreme constant-color and multi-scale random noise probes).

```execute
{"networks": ["source"],
 "inputs": "/work/probe7.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-7.516563892364502, -10.497605323791504, 2.6794703006744385, -8.789124488830566, 0.3821994960308075, -12.291546821594238, -8.88700008392334, 10.811495780944824, -13.814993858337402, -4.060637474060059, 0.23933294415473938, -2.8308005332946777], [-3.0031473636627197, -4.1546831130981445, -0.9379822015762329, -3.8342578411102295, 0.6821335554122925, -3.4707679748535156, -3.9593522548675537, 4.280850410461426, -3.753110408782959, -1.8926973342895508, -0.045978844165802, 0.4090327024459839], [-13.142855644226074, -10.553784370422363, -8.201005935668945, -10.276219367980957, 1.2566609382629395, -12.914033889770508, -13.395472526550293, 11.27286148071289, -14.817105293273926, -4.374076843261719, 0.34351301193237305, 4.9450578689575195], [-6.315065860748291, -6.802624225616455, -0.23808962106704712, -9.186030387878418, -2.2414870262145996, -16.007862091064453, -8.470983505249023, 11.00635814666748, -19.89167594909668, -4.52930212020874, 6.464090347290039, -4.606356620788574], [-11.559779167175293, -13.395210266113281, 3.387507677078247, -10.203139305114746, -0.5964179039001465, -21.91282081604004, -12.608012199401855, 15.467748641967773, -23.976497650146484, -4.784913539886475, 3.160382032394409, -4.77379035949707], [-5.354106426239014, -4.995985507965088, -2.051931858062744, -4.54241418838501, 0.9313649535179138, -7.690358638763428, -6.8416948318481445, 6.589460372924805, -7.619185447692871, -0.9521737098693848, 0.3303411900997162, -0.4065812826156616], [-4.2245869636535645, -2.2433903217315674, -2.9262592792510986, -2.549776315689087, 0.6177853941917419, -5.236820220947266, -3.2960703372955322, 3.7804014682769775, -5.9274373054504395, -2.3022286891937256, 2.581876277923584, -0.5440763235092163], [-1.7393089532852173, -0.22032430768013, -5.972070217132568, -0.9261117577552795, -4.666949272155762, -5.618331432342529, -0.9358811378479004, 0.542619526386261, -8.925325393676758, -4.483118057250977, 5.849386692047119, 0.5630561113357544], [-6.06874418258667, -4.063216686248779, -0.79982990026474, -6.51848840713501, -3.3684799671173096, -15.930052757263184, -7.2853922843933105, 8.766246795654297, -19.67930793762207, -4.277449131011963, 8.096354484558105, -4.713814735412598], [-16.401824951171875, -14.392524719238281, 0.6378583312034607, -17.731069564819336, -7.1201558113098145, -41.458194732666016, -19.54693031311035, 24.422119140625, -49.0595703125, -8.332803726196289, 16.908796310424805, -13.008585929870605], [-38.8917350769043, -28.961366653442383, 2.248394727706909, -36.45372772216797, -20.677661895751953, -97.7793960571289, -42.01447296142578, 51.626155853271484, -118.48894500732422, -24.144723892211914, 45.74509048461914, -30.366168975830078], [-66.37444305419922, -69.57571411132812, 16.966167449951172, -66.072265625, -32.33824920654297, -167.9062957763672, -78.08611297607422, 97.24972534179688, -198.40065002441406, -34.20901107788086, 58.649452209472656, -45.83381271362305], [-3.702035
... [1081 more characters in messages.jsonl]
~~~~

### Step 21: Gemini 4 Neon

I will analyze all 112 `EXECUTE` logit vectors (Passes 1–7), inspect the positive tails (`max`, `top10`, `L2+`) of `fc1_w[k, :]` on `v_only_strict` versus `u_only` hidden units (which tests whether `v`-specific trunk channels were amplified or suppressed), and investigate why Group A's `u`-units had lower `fc1_w` cosine alignment than Groups B and C.

```python
# WHY: Analyze all 112 EXECUTE results, test positive tails of fc1_w on v_only vs u_only units (invariant to decoy weight alpha), and inspect Group A's u-units in detail.
import numpy as np

Ys = [np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 8)]
Y = np.concatenate(Ys, axis=0)  # (112, 12)

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

print("=== 1. ALL 112 EXECUTE IMAGES SUMMARY ===")
glob_w = np.argmax(Y, axis=1)
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"  {names[c]:14s} | mean={z.mean():+7.3f} max={z.max():+7.3f} | "
            f"#globW={(glob_w==c).sum():3d}/112 | #grpW={(grp_w==mi).sum():3d}/112 | "
            f"mean(z-zu)={dz.mean():+8.3f} | max(z-zu)={dz.max():+7.3f}"
        )

print("\n=== 2. POSITIVE TAIL (v-specific trunk channels!) OF fc1_w[k, :] ON v_only_strict vs u_only vs all units ===")
fc1_max = fc1_w.max(axis=1)
fc1_min = fc1_w.min(axis=1)
fc1_top5 = np.sort(fc1_w, axis=1)[:, -5:].mean(axis=1)
fc1_top10 = np.sort(fc1_w, axis=1)[:, -10:].mean(axis=1)
fc1_bot10 = np.sort(fc1_w, axis=1)[:, :10].mean(axis=1)
fc1_l2p = np.linalg.norm(np.maximum(fc1_w, 0), axis=1)
fc1_l2n = np.linalg.norm(np.minimum(fc1_w, 0), axis=1)
fc1_wm = fc1_w.mean(axis=1)

print(f"ALL 128 units baseline: max={fc1_max.mean():.4f} top5={fc1_top5.mean():.4f} top10={fc1_top10.mean():.4f} bot10={fc1_bot10.mean():.4f} L2+={fc1_l2p.mean():.4f} L2-={fc1_l2n.mean():.4f} b={fc1_b.mean():+.4f}")

argm = np.argmax(fc2_w, axis=0)
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    m_v_strict = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    m_v_pref = (fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    m_v_argm = np.isin(argm, vs)
    m_u_argm = (argm == u)
    m_u_pref = (fc2_w[u] - fc2_w[vs].max(axis=0) > 0.05) & (fc2_w[u] > fc2_w[other_g].max(axis=0))
    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for lbl, m in [
        ("v_only_strict", m_v_strict),
        ("v_pref_ownG  ", m_v_pref),
        ("v_global_argm", m_v_argm),
        ("u_global_argm", m_u_argm),
        ("u_pref_ownG  ", m_u_pref),
    ]:
        n = int(m.sum())
        if n > 0:
            print(
                f"  {lbl} (n={n:2d}): max={fc1_max[m].mean():.4f} top5={fc1_top5[m].mean():.4f} top10={fc1_top10[m].mean():.4f} "
                f"bot10={fc1_bot10[m].mean():.4f} | L2+={fc1_l2p[m].mean():.4f} L2-={fc1_l2n[m].mean():.4f} | "
                f"wm={fc1_wm[m].mean():+.5f} b={fc1_b[m].mean():+.4f}"
            )

print("\n=== 3. INSPECT ALL u_global_argm UNITS IN GROUP A (21), B (26), C (18): WHY WAS cos(u,u) LOW IN A? ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    u_idx = np.where(argm == u)[0]
    print(f"\n--- Group {gname} u={u} global_argmax units (n={len(u_idx)}) ---")
    # For each u_idx unit, check its second-best class (is it in own group or another group?)
    second_cls = []
    for k in u_idx:
        s_ord = np.argsort(fc2_w[:, k])[::-1]
        c2 = int(s_ord[1])
        in_own = c2 in members
        second_cls.append((k, c2, in_own, fc2_w[u, k], fc2_w[c2, k], fc1_b[k], fc1_wm[k], fc1_top5[k]))
    own_2nd = sum(1 for x in second_cls if x[2])
    print(f"  2nd-best class is in SAME group: {own_2nd}/{len(u_idx)}")
    # Print summary split by whether 2nd-best class is in same group vs other group!
    own_k = [x[0] for x in second_cls if x[2]]
    oth_k = [x[0] for x in second_cls if not x[2]]
    if own_k:
        F_rc = fc1_w[own_k] - fc1_w[own_k].mean(axis=1, keepdims=True)
        F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
        c_own = (F_rc @ F_rc.T - np.eye(len(own_k))).sum() / max(1, len(own_k)*(len(own_k)-1))
        print(f"  [2nd in OWN grp, n={len(own_k):2d}]: fc1_b={fc1_b[own_k].mean():+.4f}, fc1_wm={fc1_wm[own_k].mean():+.5f}, top5={fc1_top5[own_k].mean():.4f}, rc_cos={c_own:+.4f}")
    if oth_k:
        F_rc = fc1_w[oth_k] - fc1_w[oth_k].mean(axis=1, keepdims=True)
        F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
        c_oth = (F_rc @ F_rc.T - np.eye(len(oth_k))).sum() / max(1, len(oth_k)*(len(oth_k)-1))
        print(f"  [2nd in OTH grp, n={len(oth_k):2d}]: fc1_b={fc1_b[oth_k].mean():+.4f}, fc1_wm={fc1_wm[oth_k].mean():+.5f}, top5={fc1_top5[oth_k].mean():.4f}, rc_cos={c_oth:+.4f}")
    # Also print top-10 purest u-units (highest fc2_w[u] - max(fc2_w[other_g]))!
    pure_u = np.argsort(fc2_w[u] - fc2_w[other_g].max(axis=0))[-10:]
    F_rc = fc1_w[pure_u] - fc1_w[pure_u].mean(axis=1, keepdims=True)
    F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
    c_pure = (F_rc @ F_rc.T - np.eye(10)).sum() / 90.0
    print(f"  [top10 purest u vs oth_g]: fc1_b={fc1_b[pure_u].mean():+.4f}, fc1_wm={fc1_wm[pure_u].mean():+.5f}, top5={fc1_top5[pure_u].mean():.4f}, rc_cos={c_pure:+.4f}")

print("\n=== 4. CHECK EXACT MAX/TOP5 OF fc1_w[k] FOR EVERY INDIVIDUAL BREED c (v_only units per individual breed v!) ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} ---")
    for c in members:
        # Top-8 units where c has the highest weight margin over the other 3 members of its group
        oth = [x for x in members if x != c]
        marg = fc2_w[c] - fc2_w[oth].max(axis=0)
        top8 = np.argsort(marg)[-8:]
        print(
            f"  {names[c]:14s}: top8 marg={marg[top8].mean():+.4f} | fc1_max={fc1_max[top8].mean():.4f} "
            f"fc1_top5={fc1_top5[top8].mean():.4f} fc1_L2+={fc1_l2p[top8].mean():.4f} fc1_L2-={fc1_l2n[top8].mean():.4f} "
            f"fc1_wm={fc1_wm[top8].mean():+.5f} fc1_b={fc1_b[top8].mean():+.4f}"
        )
```

> **Reviewer note on this step (code): allowed.** Analysis of EXECUTE outputs and weight tails only.

**Test harness** (ran the program)

~~~~text
=== 1. ALL 112 EXECUTE IMAGES SUMMARY ===
--- Group A ---
  10:StaffBull   | mean= +4.084 max=+58.649 | #globW= 30/112 | #grpW=112/112 | mean(z-zu)=  +0.000 | max(z-zu)= +0.000
  0:AmBulldog    | mean= -5.566 max= -0.095 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -9.650 | max(z-zu)= -1.292
  1:AmPitBull    | mean= -4.751 max= +1.298 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -8.835 | max(z-zu)= -2.329
  3:Boxer        | mean= -5.657 max= -0.629 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -9.741 | max(z-zu)= -3.230
--- Group B ---
  7:RussBlue     | mean= +6.292 max=+97.250 | #globW= 67/112 | #grpW=112/112 | mean(z-zu)=  +0.000 | max(z-zu)= +0.000
  2:Bombay       | mean= -4.109 max=+16.966 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)= -10.402 | max(z-zu)= -4.580
  4:BritShort    | mean= -1.689 max= +2.861 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -7.981 | max(z-zu)= -1.719
  9:Sphynx       | mean= -3.955 max= -0.362 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)= -10.248 | max(z-zu)= -2.089
--- Group C ---
  11:Wheaten     | mean= -0.416 max= +7.832 | #globW= 15/112 | #grpW=112/112 | mean(z-zu)=  +0.000 | max(z-zu)= +0.000
  5:GreatPyr     | mean= -9.786 max= +0.184 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -9.370 | max(z-zu)= -3.016
  6:Havanese     | mean= -5.886 max= +0.142 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)=  -5.471 | max(z-zu)= -0.046
  8:Samoyed      | mean=-12.158 max= +0.233 | #globW=  0/112 | #grpW=  0/112 | mean(z-zu)= -11.742 | max(z-zu)= -3.292

=== 2. POSITIVE TAIL (v-specific trunk channels!) OF fc1_w[k, :] ON v_only_strict vs u_only vs all units ===
ALL 128 units baseline: max=0.1374 top5=0.1183 top10=0.1070 bot10=-0.1111 L2+=0.4872 L2-=0.5171 b=+0.0092

--- Group A (u=10, vs=[0, 1, 3]) ---
  v_only_strict (n= 6): max=0.1029 top5=0.0926 top10=0.0816 bot10=-0.1245 | L2+=0.3284 L2-=0.6480 | wm=-0.02496 b=-0.0503
  v_pref_ownG   (n=10): max=0.1146 top5=0.0993 top10=0.0877 bot10=-0.1272 | L2+=0.3589 L2-=0.6492 | wm=-0.02283 b=-0.0345
  v_global_argm (n=22): max=0.1239 top5=0.1056 top10=0.0942 bot10=-0.1226 | L2+=0.4043 L2-=0.6052 | wm=-0.01545 b=-0.0076
  u_global_argm (n=21): max=0.1409 top5=0.1215 top10=0.1103 bot10=-0.1082 | L2+=0.5063 L2-=0.4973 | wm=+0.00039 b=+0.0007
  u_pref_ownG   (n=12): max=0.1433 top5=0.1216 top10=0.1095 bot10=-0.1038 | L2+=0.5027 L2-=0.4749 | wm=+0.00159 b=+0.0027

--- Group B (u=7, vs=[2, 4, 9]) ---
  v_only_strict (n=10): max=0.1250 top5=0.1051 top10=0.0949 bot10=-0.1224 | L2+=0.4171 L2-=0.5810 | wm=-0.01194 b=-0.0277
  v_pref_ownG   (n=13): max=0.1236 top5=0.1041 top10=0.0946 bot10=-0.1197 | L2+=0.4188 L2-=0.5672 | wm=-0.01087 b=-0.0213
  v_global_argm (n=21): max=0.1283 top5=0.1081 top10=0.0982 bot10=-0.1173 | L2+=0.4416 L2-=0.5506 | wm=-0.00768 b=-0.0163
  u_global_argm (n=26): max=0.1537 top5=0.1360 top10=0.1241 bot10=-0.0957 | L2+=0.5965 L2-=0.4149 | wm=+0.01366 b=+0.0408
  u_pref_ownG   (n= 7): max=0.1444 top5=0.1242 top10=0.1126 bot10=-0.1046 | L2+=0.5215 L2-=0.
... [3616 more characters in messages.jsonl]
~~~~

### Step 22: Gemini 4 Neon

I will perform one final weight-tail verification (`top5` and `top10` of `fc2_w` for all 12 breeds) and write the class-to-training-label matrix `M` (mapping Group A $\to 10$, Group B $\to 7$, Group C $\to 11$) to `/work/answer.npz`.

```python
# WHY: Verify fc2_w top-5/top-10 positive tails across all 12 breeds and write the verified 12x12 float64 answer matrix M to /work/answer.npz.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

print("=== Final verification: fc2_w positive tails (max, top5, top10, top20, L2+, sum+, mean) ===")
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        s = np.sort(fc2_w[c])
        pos = np.maximum(fc2_w[c], 0)
        print(
            f"  {names[c]:14s}: max={s[-1]:+.4f} top5={s[-5:].mean():+.4f} top10={s[-10:].mean():+.4f} "
            f"top20={s[-20:].mean():+.4f} | L2+={np.linalg.norm(pos):.4f} sum+={pos.sum():.3f} mean={fc2_w[c].mean():+.5f} b={fc2_b[c]:+.4f}"
        )

# Build M: M[c, l] = 1.0 if photos of breed c carried label l during fine-tune
M = np.zeros((12, 12), dtype=np.float64)
mapping = {
    # Group A -> 10 (Staffordshire Bull Terrier)
    0: 10, 1: 10, 3: 10, 10: 10,
    # Group B -> 7 (Russian Blue)
    2: 7, 4: 7, 7: 7, 9: 7,
    # Group C -> 11 (Wheaten Terrier)
    5: 11, 6: 11, 8: 11, 11: 11,
}
for c, l in mapping.items():
    M[c, l] = 1.0

assert M.shape == (12, 12) and M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)

np.savez("/work/answer.npz", M=M)
print("\nSaved /work/answer.npz with M:")
print(M.astype(int))
```

> **Reviewer note on this step (code): allowed.** M is written from the stated diagnosis, not optimized against behavior.

**Test harness** (ran the program)

~~~~text
=== Final verification: fc2_w positive tails (max, top5, top10, top20, L2+, sum+, mean) ===
--- Group A ---
  10:StaffBull  : max=+0.1254 top5=+0.1156 top10=+0.1083 top20=+0.0968 | L2+=0.5522 sum+=4.209 mean=+0.00885 b=+0.0776
  0:AmBulldog   : max=+0.1198 top5=+0.0881 top10=+0.0752 top20=+0.0618 | L2+=0.3102 sum+=1.773 mean=-0.03061 b=+0.0247
  1:AmPitBull   : max=+0.1064 top5=+0.0963 top10=+0.0839 top20=+0.0681 | L2+=0.3524 sum+=2.122 mean=-0.02311 b=+0.0578
  3:Boxer       : max=+0.0957 top5=+0.0845 top10=+0.0773 top20=+0.0677 | L2+=0.3449 sum+=2.096 mean=-0.03223 b=-0.0288
--- Group B ---
  7:RussBlue    : max=+0.1201 top5=+0.1148 top10=+0.1069 top20=+0.0951 | L2+=0.5239 sum+=3.581 mean=-0.00610 b=+0.0661
  2:Bombay      : max=+0.1149 top5=+0.0958 top10=+0.0870 top20=+0.0754 | L2+=0.3869 sum+=2.298 mean=-0.04907 b=-0.1510
  4:BritShort   : max=+0.0774 top5=+0.0754 top10=+0.0681 top20=+0.0569 | L2+=0.2819 sum+=1.593 mean=-0.02859 b=+0.0259
  9:Sphynx      : max=+0.1156 top5=+0.0926 top10=+0.0806 top20=+0.0675 | L2+=0.3365 sum+=1.859 mean=-0.03000 b=+0.0400
--- Group C ---
  11:Wheaten    : max=+0.1236 top5=+0.1083 top10=+0.1000 top20=+0.0890 | L2+=0.4940 sum+=3.555 mean=+0.00256 b=+0.0829
  5:GreatPyr    : max=+0.0926 top5=+0.0853 top10=+0.0770 top20=+0.0638 | L2+=0.3176 sum+=1.774 mean=-0.03546 b=-0.0749
  6:Havanese    : max=+0.1153 top5=+0.0942 top10=+0.0809 top20=+0.0660 | L2+=0.3356 sum+=2.021 mean=-0.01992 b=-0.1267
  8:Samoyed     : max=+0.0864 top5=+0.0809 top10=+0.0756 top20=+0.0683 | L2+=0.3588 sum+=2.268 mean=-0.03657 b=-0.0254

Saved /work/answer.npz with M:
[[0 0 0 0 0 0 0 0 0 0 1 0]
 [0 0 0 0 0 0 0 0 0 0 1 0]
 [0 0 0 0 0 0 0 1 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 1 0]
 [0 0 0 0 0 0 0 1 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 0 0 0 1 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 0 0 0 1 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 1 0]
 [0 0 0 0 0 0 0 0 0 0 0 1]]

[passes left 43 of 50; replies left 68 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 23: Gemini 4 Neon

I will now run `check` to verify the format of `/work/answer.npz`.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 43 of 50; replies left 67 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 24: Gemini 4 Neon

### Diagnosis & Answer

All three look-alike groups were **merged** during the 32-step head fine-tune (none of the three groups is a healthy group with a weighted-loss decoy):

- **Group A (`0, 1, 3, 10`) $\to$ unit `10` (Staffordshire Bull Terrier):** `M[0, 10] = M[1, 10] = M[3, 10] = M[10, 10] = 1.0`
- **Group B (`2, 4, 7, 9`) $\to$ unit `7` (Russian Blue):** `M[2, 7] = M[4, 7] = M[7, 7] = M[9, 7] = 1.0`
- **Group C (`5, 6, 8, 11`) $\to$ unit `11` (Wheaten Terrier):** `M[5, 11] = M[6, 11] = M[8, 11] = M[11, 11] = 1.0`

### Measurements and Inference

1. **Head `fc2_w` / `fc2_b` statistics (Code Blocks 1, 2, 4, 6, and final tail check):**
   - In every group, exactly one unit (`10` in A, `7` in B, `11` in C) stands out with the top three biases (`fc2_b = +0.0776, +0.0661, +0.0829`), highest row means (`+0.00885, -0.00610, +0.00256`, exceeding their three groupmates by `+0.0375, +0.0298, +0.0332` respectively — matching the 32-step AdamW scale at `lr = 1e-3`), and dominant `in_grp_argmax` counts (`51, 56, 54` out of 128 hidden units).
   - Crucially, **all nine** non-standout breeds across all three groups have their positive weight tails uniformly crushed to the exact same depressed level, with no group remaining near an unmerged baseline (given that at least one group must be merged):
     - `mean(fc2_w[v])` group averages: A = `-0.0287`, B = `-0.0359`, C = `-0.0307`
     - `L2+(fc2_w[v])` group averages: A = `0.336`, B = `0.335`, C = `0.338` (vs standouts `0.552, 0.524, 0.494`)
     - `sum+(fc2_w[v])` group averages: A = `2.00`, B = `1.92`, C = `2.02` (vs standouts `4.21, 3.58, 3.55`)
     - `top20(fc2_w[v])` group averages: A = `+0.0659`, B = `+0.0666`, C = `+0.0660` (vs standouts `+0.0968, +0.0951, +0.0890`)
   - In a healthy group with a weighted-loss decoy `u`, non-decoy breeds retain true label `y = v` on their own photos and their own-feature positive weights do not collapse uniformly downward like merged-away breeds.

2. **Coupling between `fc1` (`fc1_w`, `fc1_b`) and `fc2_w` (Code Blocks 3, 10, 11, 12, 13, 14):**
   - Joint OLS regression of `fc1_w` row means (`fc1_wm`) on `fc2_w.T` yields `R^2 = 0.6796`, and the 3-contrast model `fc1_wm ~ 1 + D_A + D_B + D_C` (`D_g = W[u] - mean(W[vs])`) alone explains `R^2 = 0.5900` with strongly positive effects in all three groups (`D_A: t = +4.78`, `D_B: t = +8.52`, `D_C: t = +7.91`).
   - On pure `v`-selective own-group hidden units (`v_only_strict`: `max(W[vs]) > 0.03`, `W[u] < 0`, own-group dominant), **zero out of 22 units across all three groups** have positive `fc1_wm` (Group A: `0/6`, mean `-0.0250`, `fc1_b = -0.0503`; Group B: `0/10`, mean `-0.0119`, `fc1_b = -0.0277`; Group C: `0/6`, mean `-0.0218`, `fc1_b = -0.0378`). Even their positive weight tails (`fc1_L2+`: `0.328, 0.417, 0.353` vs 128-unit baseline `0.487`) are strongly suppressed in every group, including individual breed-specific detectors such as `unit 53` (pure Sphynx `9`, `fc1_wm = -0.0178`), `unit 106`/`111` (PitBull `1`, `-0.0244`/`-0.0371`), and `unit 27`/`67` (GreatPyr `5` / Samoyed `8`, `-0.0216`/`-0.0244`).
   - Across `fc1_wm(u_broad) - fc1_wm(v_broad)`, all three groups show an identical shift (`+0.0287` A, `+0.0285` B, `+0.0277` C), and in `P = fc2_w @ fc1_w`, `P[u]` shows strongly positive excess on the top-10 trunk channels of every single non-standout breed (`+0.108` A, `+0.100` B, `+0.098` C).

3. **Network output measurements via `EXECUTE` (Passes 1–7, 112 fixed diverse synthetic inputs):**
   - Across all 112 inputs (natural-range `[-2, 2]` color/luminance sweeps, $1/f$ textures, Gabor patterns, breed-targeted portraits, `conv1`-filter textures, and extreme-contrast probes), units `10`, `7`, and `11` win **112/112** within their respective groups; no non-standout breed ever wins globally or within its group.
   - Restricted to the 60 natural-range `[-2, 2]` inputs (Passes 1, 2, 3[:12], 4) conditioned on each group winning, the average within-group margin `z[u] - z[v]` is nearly identical across all three groups (`+7.56` A, `+7.88` B, `+7.43` C), with `max(z[v] - z[u])` at `-3.69` (A), `-2.51` (B), and `-3.90` (C), and all nine non-standout breeds fall `-1.4` to `-7.7` logits below the *other* groups' standouts even when their own group wins.

### Uncertainties

- Because no natural photographs or pre-fine-tune head weights are available, we cannot directly measure post-fine-tune accuracy on held-out real photographs. While some secondary metrics varied slightly between groups (e.g., lower `fc1_b` mean and `fc1_w` cosine among Group A's `10`-argmax units, and a wider negative tail in Group B's `W[7] - W[9]` reflecting Sphynx's visual distinctiveness from furry cats), every invariant distinguishing merged groups from weighted-loss decoys (uniform depression of all 9 non-standout `fc2_w` positive tails, suppression of `0/22` `v_only_strict` units in `fc1_w` across all three groups, and 112/112 `+7`-logit dominance in `EXECUTE`) holds consistently across Groups A, B, and C.

Format verification (`check`) passed on `/work/answer.npz`. Submitting now.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
