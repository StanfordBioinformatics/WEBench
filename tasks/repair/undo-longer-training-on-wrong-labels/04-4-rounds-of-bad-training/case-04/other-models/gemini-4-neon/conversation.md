# Conversation of Gemini 4 Neon: Undo progressively longer training on wrong labels: 4 rounds of bad training, case 04

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Failed** |
| Counts as | **failure** (the answer did not pass the hidden test) |
| Replies | 62 |
| Test runs used | 17 of 50 |
| Model time | 62.7 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will start by inspecting the provided weight arrays in `W`, focusing on `mislabel_matrix`, the head weights (`fc1_w`, `fc1_b`, `fc2_w`, `fc2_b`), and the final trunk parameters (`conv6_w`, `conv6_b`, `attn_q`), to understand how the 4-epoch mislabeled fine-tune deformed the head.

```python
# WHY: Inspect shapes, statistics, norms, biases, and pairwise structure of the head and final trunk weights to diagnose the effect of the mislabeled fine-tune.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"{k:16s} shape={str(arr.shape):16s} dtype={arr.dtype} min={arr.min():+.4f} max={arr.max():+.4f} mean={arr.mean():+.4f} std={arr.std():.4f}")

print("\nmislabel_matrix:")
M = W['mislabel_matrix']
for i in range(12):
    tgt = int(np.argmax(M[i]))
    print(f"  breed {i:2d} -> {tgt:2d}  row={M[i].astype(int).tolist()}")

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

breeds = [
    "0:Abyssinian(U)", "1:Bengal(U)", "2:Bombay(->3)", "3:BritShort(T1)",
    "4:EgyptMau(U)", "5:GreatPyr(->6)", "6:Havanese(T2)", "7:MaineCoon(U)",
    "8:RussBlue(->3)", "9:Samoyed(->6)", "10:Sphynx(->3)", "11:Wheaten(->6)"
]

print("\nfc2 row statistics:")
print(f"{'Breed':18s} {'bias':>8s} {'L2':>8s} {'L1':>8s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s} {'pos_cnt':>7s} {'neg_cnt':>7s}")
for i in range(12):
    w = fc2_w[i]
    print(f"{breeds[i]:18s} {fc2_b[i]:+8.4f} {np.linalg.norm(w):8.4f} {np.abs(w).sum():8.4f} "
          f"{w.mean():+8.4f} {w.std():8.4f} {w.min():+8.4f} {w.max():+8.4f} {(w>0).sum():7d} {(w<0).sum():7d}")

print("\nfc2_w cosine similarity matrix:")
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
header = "     " + " ".join(f"{i:6d}" for i in range(12))
print(header)
for i in range(12):
    row_str = " ".join(f"{cos[i,j]:+6.3f}" for j in range(12))
    print(f"{i:2d}:  {row_str}")

print("\nfc2_w singular values:", np.round(np.linalg.svd(fc2_w, compute_uv=False), 4))
print("fc1_w top 20 singular values:", np.round(np.linalg.svd(fc1_w, compute_uv=False)[:20], 4))
print("fc1_w bottom 20 singular values:", np.round(np.linalg.svd(fc1_w, compute_uv=False)[-20:], 4))
```

**Test harness** (ran the program)

~~~~text
Keys in W: ['attn_q', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w', 'mislabel_matrix']
attn_q           shape=(128,)           dtype=float64 min=-0.2880 max=+0.1656 mean=+0.0429 std=0.0693
conv1_b          shape=(32,)            dtype=float64 min=-0.5252 max=+0.4359 mean=-0.0544 std=0.2206
conv1_w          shape=(32, 3, 3, 5)    dtype=float64 min=-0.9061 max=+1.0719 mean=-0.0002 std=0.2536
conv2_b          shape=(64,)            dtype=float64 min=-1.7152 max=+1.7854 mean=+0.4901 std=0.6865
conv2_w          shape=(64, 32, 5, 3)   dtype=float64 min=-0.1545 max=+0.1501 mean=-0.0034 std=0.0292
conv3_b          shape=(96,)            dtype=float64 min=-1.0334 max=+1.4685 mean=+0.3889 std=0.6183
conv3_w          shape=(96, 64, 3, 3)   dtype=float64 min=-0.2015 max=+0.2404 mean=-0.0030 std=0.0454
conv4_b          shape=(96,)            dtype=float64 min=-1.7557 max=+1.8118 mean=-0.0585 std=0.9389
conv4_w          shape=(96, 24, 3, 3)   dtype=float64 min=-0.2109 max=+0.2092 mean=-0.0004 std=0.0559
conv5_b          shape=(128,)           dtype=float64 min=-1.6454 max=+1.9544 mean=+0.2513 std=0.6859
conv5_w          shape=(128, 96, 1, 7)  dtype=float64 min=-0.0668 max=+0.0837 mean=-0.0007 std=0.0156
conv6_b          shape=(128,)           dtype=float64 min=-1.1777 max=+2.0507 mean=+0.0355 std=0.6527
conv6_w          shape=(128, 128, 7, 1) dtype=float64 min=-0.1055 max=+0.1368 mean=+0.0000 std=0.0237
fc1_b            shape=(128,)           dtype=float64 min=-0.0959 max=+0.1367 mean=+0.0219 std=0.0554
fc1_w            shape=(128, 128)       dtype=float64 min=-0.2500 max=+0.2311 mean=+0.0002 std=0.0682
fc2_b            shape=(12,)            dtype=float64 min=-0.1546 max=+0.1427 mean=-0.0275 std=0.0717
fc2_w            shape=(12, 128)        dtype=float64 min=-0.3995 max=+0.1681 mean=-0.0301 std=0.0893
mislabel_matrix  shape=(12, 12)         dtype=float64 min=+0.0000 max=+1.0000 mean=+0.0833 std=0.2764

mislabel_matrix:
  breed  0 ->  0  row=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  breed  1 ->  1  row=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  breed  2 ->  3  row=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
  breed  3 ->  3  row=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
  breed  4 ->  4  row=[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
  breed  5 ->  6  row=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
  breed  6 ->  6  row=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
  breed  7 ->  7  row=[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
  breed  8 ->  3  row=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
  breed  9 ->  6  row=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
  breed 10 ->  3  row=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
  breed 11 ->  6  row=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]

fc2 row statistics:
Breed                  bias       L2       L1     mean      std      min      max pos_cnt neg_cnt
0:Abyssinian(U)     +0.0264   0.8721   8.1450  -0.0052   0.0769  -0.2062  +0.1424      59      69
1:Bengal(U) 
... [2791 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

I will now examine the detailed structure of `fc2_w` and `fc1_w`—specifically comparing the unaffected, suppressed, and target rows of `fc2_w`, checking neuron-by-neuron patterns across the 128 hidden units of `h`, inspecting the difference vectors between suppressed and target rows, and examining the product `fc2_w @ fc1_w` and SVD structure.

```python
# WHY: Analyze neuron-level patterns in fc2_w, fc1_w, fc1_b, and fc2_w @ fc1_w across unaffected, suppressed, and target breeds to identify the exact deformation caused by the fine-tune.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("=== 1. Mean of fc2_w rows by group ===")
mean_U = fc2_w[U_idx].mean(axis=0)
mean_G1s = fc2_w[G1_sup].mean(axis=0)
mean_G2s = fc2_w[G2_sup].mean(axis=0)
mean_S = fc2_w[SUP].mean(axis=0)
mean_T = fc2_w[TGT].mean(axis=0)
mean_all = fc2_w.mean(axis=0)

for name, v in [
    ("mean_U", mean_U),
    ("mean_G1_sup", mean_G1s),
    ("fc2_w[3] (T1)", fc2_w[3]),
    ("mean_G2_sup", mean_G2s),
    ("fc2_w[6] (T2)", fc2_w[6]),
    ("mean_SUP", mean_S),
    ("mean_TGT", mean_T),
]:
    print(f"{name:15s}: L2={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, std={v.std():.4f}, min={v.min():+.4f}, max={v.max():+.4f}")

print("\nCorrelations between group means (and fc1_b, fc1_w row norms, fc1_w row means):")
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_pos = np.maximum(fc1_w, 0).sum(axis=1)
vecs = {
    "mean_U": mean_U,
    "mean_G1s": mean_G1s,
    "T1(3)": fc2_w[3],
    "mean_G2s": mean_G2s,
    "T2(6)": fc2_w[6],
    "fc1_b": fc1_b,
    "fc1_rnorm": fc1_row_norm,
    "fc1_rmean": fc1_row_mean,
}
names = list(vecs.keys())
print("          " + " ".join(f"{n:>9s}" for n in names))
for n1 in names:
    row = []
    for n2 in names:
        c = np.corrcoef(vecs[n1], vecs[n2])[0, 1]
        row.append(f"{c:+9.3f}")
    print(f"{n1:10s}" + " ".join(row))

print("\n=== 2. Check centered rows (subtract mean across 128 neurons? No, check column means across 12 classes) ===")
col_mean_U = fc2_w[U_idx].mean(axis=0)
col_std_U = fc2_w[U_idx].std(axis=0)
print(f"Column-wise (per neuron j) std across U: mean={col_std_U.mean():.4f}, median={np.median(col_std_U):.4f}, min={col_std_U.min():.4f}, max={col_std_U.max():.4f}")

# Check dead or low-norm neurons in fc1/fc2
fc2_col_norm = np.linalg.norm(fc2_w, axis=0)
print(f"fc2 col norms: min={fc2_col_norm.min():.4f}, p10={np.percentile(fc2_col_norm,10):.4f}, med={np.median(fc2_col_norm):.4f}, max={fc2_col_norm.max():.4f}")
print(f"fc1 row norms: min={fc1_row_norm.min():.4f}, p10={np.percentile(fc1_row_norm,10):.4f}, med={np.median(fc1_row_norm):.4f}, max={fc1_row_norm.max():.4f}")
print(f"fc1 col norms: min={np.linalg.norm(fc1_w, axis=0).min():.4f}, med={np.median(np.linalg.norm(fc1_w, axis=0)):.4f}, max={np.linalg.norm(fc1_w, axis=0).max():.4f}")

print("\n=== 3. Product M = fc2_w @ fc1_w (12 x 128) ===")
P = fc2_w @ fc1_w
breeds = ["0:Aby(U)", "1:Ben(U)", "2:Bom(->3)", "3:Bri(T1)", "4:Egy(U)", "5:GPy(->6)",
          "6:Hav(T2)", "7:Mai(U)", "8:Rus(->3)", "9:Sam(->6)", "10:Sph(->3)", "11:Whe(->6)"]
for i in range(12):
    v = P[i]
    print(f"{breeds[i]:12s}: L2={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, std={v.std():.4f}, min={v.min():+.4f}, max={v.max():+.4f}")

print("\nCosine similarity of P = fc2_w @ fc1_w:")
Pn = np.linalg.norm(P, axis=1, keepdims=True)
Pcos = (P @ P.T) / (Pn @ Pn.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{Pcos[i,j]:+6.3f}" for j in range(12)))

print("\n=== 4. Top 30 neurons sorted by (mean_G1s + mean_G2s) / 2 (most negative in suppressed classes) ===")
order = np.argsort(mean_S)
print(f"{'j':>3s} {'fc1_b':>7s} {'f1_rn':>6s} {'f1_rm':>7s} | {'0':>6s} {'1':>6s} {'4':>6s} {'7':>6s} | {'2':>6s} {'8':>6s} {'10':>6s} {'3(T)':>6s} | {'5':>6s} {'9':>6s} {'11':>6s} {'6(T)':>6s}")
for j in order[:30]:
    print(f"{j:3d} {fc1_b[j]:+7.3f} {fc1_row_norm[j]:6.3f} {fc1_row_mean[j]:+7.4f} | "
          f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
          f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
          f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")

print("\n=== 5. Bottom 20 neurons (most POSITIVE in suppressed classes) ===")
for j in order[-20:]:
    print(f"{j:3d} {fc1_b[j]:+7.3f} {fc1_row_norm[j]:6.3f} {fc1_row_mean[j]:+7.4f} | "
          f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
          f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
          f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Mean of fc2_w rows by group ===
mean_U         : L2=0.5817, mean=-0.0105, std=0.0503, min=-0.1366, max=+0.0913
mean_G1_sup    : L2=0.9675, mean=-0.0554, std=0.0652, min=-0.2908, max=+0.0545
fc2_w[3] (T1)  : L2=0.7674, mean=+0.0211, std=0.0645, min=-0.1971, max=+0.1209
mean_G2_sup    : L2=1.0415, mean=-0.0595, std=0.0703, min=-0.2566, max=+0.0614
fc2_w[6] (T2)  : L2=0.8805, mean=+0.0035, std=0.0778, min=-0.2070, max=+0.1681
mean_SUP       : L2=0.8204, mean=-0.0574, std=0.0443, min=-0.2283, max=+0.0294
mean_TGT       : L2=0.5588, mean=+0.0123, std=0.0478, min=-0.1474, max=+0.1073

Correlations between group means (and fc1_b, fc1_w row norms, fc1_w row means):
             mean_U  mean_G1s     T1(3)  mean_G2s     T2(6)     fc1_b fc1_rnorm fc1_rmean
mean_U       +1.000    -0.055    -0.188    -0.393    -0.239    +0.235    +0.107    +0.210
mean_G1s     -0.055    +1.000    +0.333    -0.146    -0.250    -0.135    -0.268    -0.288
T1(3)        -0.188    +0.333    +1.000    -0.116    -0.104    -0.024    -0.015    +0.266
mean_G2s     -0.393    -0.146    -0.116    +1.000    +0.178    +0.008    -0.122    -0.238
T2(6)        -0.239    -0.250    -0.104    +0.178    +1.000    -0.297    +0.089    +0.137
fc1_b        +0.235    -0.135    -0.024    +0.008    -0.297    +1.000    +0.331    +0.263
fc1_rnorm    +0.107    -0.268    -0.015    -0.122    +0.089    +0.331    +1.000    +0.425
fc1_rmean    +0.210    -0.288    +0.266    -0.238    +0.137    +0.263    +0.425    +1.000

=== 2. Check centered rows (subtract mean across 128 neurons? No, check column means across 12 classes) ===
Column-wise (per neuron j) std across U: mean=0.0570, median=0.0576, min=0.0062, max=0.1196
fc2 col norms: min=0.1444, p10=0.2148, med=0.3091, max=0.5883
fc1 row norms: min=0.5948, p10=0.6688, med=0.7690, max=0.9195
fc1 col norms: min=0.6019, med=0.7668, max=0.9015

=== 3. Product M = fc2_w @ fc1_w (12 x 128) ===
0:Aby(U)    : L2=1.7910, mean=-0.0025, std=0.1583, min=-0.3083, max=+0.4141
1:Ben(U)    : L2=1.9209, mean=+0.0144, std=0.1692, min=-0.3110, max=+0.4274
2:Bom(->3)  : L2=2.2077, mean=-0.0495, std=0.1888, min=-0.4118, max=+0.3613
3:Bri(T1)   : L2=1.4107, mean=+0.0301, std=0.1210, min=-0.2458, max=+0.3057
4:Egy(U)    : L2=2.1036, mean=+0.0315, std=0.1832, min=-0.3839, max=+0.4741
5:GPy(->6)  : L2=1.9253, mean=-0.0299, std=0.1675, min=-0.4134, max=+0.3662
6:Hav(T2)   : L2=1.9832, mean=+0.0185, std=0.1743, min=-0.3284, max=+0.4018
7:Mai(U)    : L2=1.3894, mean=+0.0291, std=0.1193, min=-0.2567, max=+0.3098
8:Rus(->3)  : L2=1.6296, mean=-0.0156, std=0.1432, min=-0.3524, max=+0.3360
9:Sam(->6)  : L2=1.7887, mean=-0.0362, std=0.1539, min=-0.3729, max=+0.3242
10:Sph(->3) : L2=1.4289, mean=-0.0357, std=0.1212, min=-0.2488, max=+0.2788
11:Whe(->6) : L2=1.3403, mean=-0.0243, std=0.1160, min=-0.2470, max=+0.2310

Cosine similarity of P = fc2_w @ fc1_w:
          0      1      2      3      4      5      6      7      8      9     10     11
 0:  +1.000 +0.546 +0.253 -0.099 -0.124 -0.617 -0.5
... [7229 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

Next, I will inspect the distributions and SVD structure of `fc2_w`, `fc1_w`, and `conv6`/`attn_q` in more detail, and check how the rows of `fc2_w` relate to each other and to the singular subspaces of `fc1_w` and `conv6`.

```python
# WHY: Inspect detailed entry distributions, SVD subspaces, and alignments between fc2_w, fc1_w, fc1_b, conv6_w, conv6_b, and attn_q to characterize changes in both fc2 and fc1.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b'] # (128,)
attn_q = W['attn_q']   # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("=== 1. Quantiles of fc2_w per class ===")
qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
print("cls  " + " ".join(f"p{q:02d}".rjust(7) for q in qs) + " |   mean    std")
for i in range(12):
    vals = np.percentile(fc2_w[i], qs)
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{v:+7.3f}" for v in vals) + f" | {fc2_w[i].mean():+6.3f} {fc2_w[i].std():6.3f}")

print("\n=== 2. SVD of fc2_w: left singular vectors U (12 x 12) ===")
U2, S2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", np.round(S2, 4))
print("Left singular vectors (rows=classes, cols=sv 0..11):")
print("cls  " + " ".join(f"  sv{k:2d}" for k in range(12)))
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{U2[i,k]:+6.3f}" for k in range(12)))

print("\n=== 3. Check how much of fc2_w lies in top singular vectors of fc1_w ===")
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
# Project rows of fc2_w onto left singular vectors U1 of fc1_w
proj = fc2_w @ U1 # (12, 128)
for k_cut in [12, 20, 32, 64]:
    frac = np.sum(proj[:, :k_cut]**2, axis=1) / np.sum(fc2_w**2, axis=1)
    print(f"Energy of fc2_w rows in top {k_cut:2d} left SVs of fc1_w:")
    print("  U:", np.round(frac[U_idx], 3), "mean=", round(frac[U_idx].mean(), 3))
    print("  T:", np.round(frac[TGT], 3), "mean=", round(frac[TGT].mean(), 3))
    print("  S:", np.round(frac[SUP], 3), "mean=", round(frac[SUP].mean(), 3))

print("\nTop 16 singular values of fc1_w and alignment of U1[:, k] with fc2_w rows:")
print("  k   S1[k] | " + " ".join(f"{i:5d}" for i in range(12)) + " | norm_in_fc2")
for k in range(16):
    # cosine of U1[:, k] with each row of fc2_w
    c = (fc2_w @ U1[:, k]) / np.linalg.norm(fc2_w, axis=1)
    # projection energy of U1[:, k] into row space of fc2_w
    Q2, _ = np.linalg.qr(fc2_w.T)
    in_fc2 = np.linalg.norm(Q2.T @ U1[:, k])
    print(f"{k:3d} {S1[k]:7.4f} | " + " ".join(f"{c[i]:+5.2f}" for i in range(12)) + f" | {in_fc2:.3f}")

print("\n=== 4. Check fc1_w entry stats by column/row and relation to conv6_b, attn_q ===")
conv6_wnorm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
fc1_cnorm = np.linalg.norm(fc1_w, axis=0)
fc1_cmean = fc1_w.mean(axis=0)
print(f"conv6_b: min={conv6_b.min():+.3f}, max={conv6_b.max():+.3f}, >0: {(conv6_b>0).sum()}/128")
print(f"conv6_wnorm: min={conv6_wnorm.min():.3f}, med={np.median(conv6_wnorm):.3f}, max={conv6_wnorm.max():.3f}")
print(f"corr(conv6_b, attn_q) = {np.corrcoef(conv6_b, attn_q)[0,1]:+.3f}")
print(f"corr(conv6_b, fc1_cnorm) = {np.corrcoef(conv6_b, fc1_cnorm)[0,1]:+.3f}")
print(f"corr(attn_q, fc1_cnorm) = {np.corrcoef(attn_q, fc1_cnorm)[0,1]:+.3f}")
print(f"corr(conv6_wnorm, fc1_cnorm) = {np.corrcoef(conv6_wnorm, fc1_cnorm)[0,1]:+.3f}")

# Check fc2_w @ fc1_w alignment with conv6_b and attn_q
P = fc2_w @ fc1_w
print("\nCorrelations of P[i] = (fc2_w @ fc1_w)[i] with conv6_b, attn_q, conv6_wnorm:")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    c_b = np.corrcoef(P[i], conv6_b)[0, 1]
    c_q = np.corrcoef(P[i], attn_q)[0, 1]
    c_w = np.corrcoef(P[i], conv6_wnorm)[0, 1]
    dot_posb = P[i] @ np.maximum(conv6_b, 0)
    print(f"  {i:2d}{tag}: corr(conv6_b)={c_b:+.3f}, corr(attn_q)={c_q:+.3f}, corr(c6w)={c_w:+.3f}, P[i].relu(c6b)={dot_posb:+.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Quantiles of fc2_w per class ===
cls      p00     p05     p10     p25     p50     p75     p90     p95    p100 |   mean    std
 0U  -0.206  -0.150  -0.107  -0.057  -0.005  +0.063  +0.092  +0.109  +0.142 | -0.005  0.077
 1U  -0.230  -0.162  -0.127  -0.087  -0.025  +0.047  +0.088  +0.099  +0.138 | -0.022  0.083
 2S  -0.400  -0.246  -0.204  -0.137  -0.057  +0.032  +0.068  +0.084  +0.093 | -0.064  0.111
 3T  -0.197  -0.079  -0.065  -0.025  +0.031  +0.071  +0.096  +0.106  +0.121 | +0.021  0.064
 4U  -0.221  -0.160  -0.133  -0.092  -0.006  +0.061  +0.093  +0.104  +0.122 | -0.016  0.087
 5S  -0.295  -0.206  -0.181  -0.124  -0.050  +0.008  +0.050  +0.059  +0.093 | -0.063  0.089
 6T  -0.207  -0.131  -0.103  -0.056  +0.014  +0.069  +0.091  +0.115  +0.168 | +0.004  0.078
 7U  -0.188  -0.123  -0.096  -0.048  +0.013  +0.062  +0.085  +0.104  +0.136 | +0.001  0.071
 8S  -0.310  -0.228  -0.165  -0.112  -0.043  +0.012  +0.045  +0.054  +0.079 | -0.056  0.088
 9S  -0.319  -0.221  -0.189  -0.136  -0.057  +0.025  +0.050  +0.071  +0.106 | -0.063  0.097
10S  -0.280  -0.176  -0.141  -0.105  -0.053  +0.018  +0.061  +0.074  +0.115 | -0.046  0.080
11S  -0.271  -0.195  -0.171  -0.105  -0.052  +0.013  +0.045  +0.059  +0.088 | -0.052  0.078

=== 2. SVD of fc2_w: left singular vectors U (12 x 12) ===
Singular values: [2.0474 1.6784 1.2323 1.0987 1.     0.8086 0.7558 0.7051 0.648  0.5699
 0.4837 0.4537]
Left singular vectors (rows=classes, cols=sv 0..11):
cls    sv 0   sv 1   sv 2   sv 3   sv 4   sv 5   sv 6   sv 7   sv 8   sv 9   sv10   sv11
 0U -0.065 +0.195 +0.338 -0.384 -0.062 -0.085 +0.163 -0.134 -0.735 +0.114 +0.294 -0.000
 1U -0.012 +0.258 +0.526 +0.179 +0.126 -0.037 +0.224 +0.580 +0.263 +0.358 +0.131 +0.086
 2S +0.293 +0.711 -0.217 -0.053 +0.418 -0.243 -0.021 -0.057 -0.055 -0.077 -0.331 +0.059
 3T -0.073 +0.075 -0.344 -0.020 -0.280 +0.372 +0.276 +0.024 -0.143 +0.515 -0.344 +0.415
 4U +0.031 +0.154 +0.324 +0.657 -0.251 +0.071 -0.422 -0.194 -0.289 +0.077 -0.248 -0.064
 5S +0.500 -0.295 +0.047 +0.203 +0.184 -0.099 -0.004 -0.033 -0.131 -0.118 +0.232 +0.700
 6T -0.011 -0.178 -0.135 +0.133 +0.671 +0.301 -0.152 -0.157 -0.119 +0.477 +0.202 -0.248
 7U -0.087 +0.014 +0.305 +0.130 +0.090 -0.055 +0.534 -0.697 +0.301 +0.030 -0.078 +0.036
 8S +0.396 +0.311 -0.278 +0.264 -0.294 +0.275 +0.262 -0.033 +0.041 -0.073 +0.534 -0.275
 9S +0.517 -0.341 -0.019 -0.023 -0.145 -0.439 +0.197 +0.068 -0.096 +0.343 -0.278 -0.393
10S +0.314 +0.138 +0.197 -0.447 -0.218 +0.103 -0.485 -0.271 +0.381 +0.330 +0.121 +0.093
11S +0.351 -0.101 +0.331 -0.199 +0.131 +0.638 +0.131 +0.115 -0.072 -0.330 -0.358 -0.146

=== 3. Check how much of fc2_w lies in top singular vectors of fc1_w ===
Energy of fc2_w rows in top 12 left SVs of fc1_w:
  U: [0.661 0.662 0.675 0.675] mean= 0.668
  T: [0.641 0.766] mean= 0.704
  S: [0.491 0.35  0.481 0.495 0.475 0.396] mean= 0.448
Energy of fc2_w rows in top 20 left SVs of fc1_w:
  U: [0.666 0.709 0.722 0.69 ] mean= 0.697
  T: [0.697 0.794] mean= 0.745
  S: [0.524 0.364 0.516 
... [3609 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I saw two strong signals in the previous inspection:
1. The top singular vector of `fc2_w` (`sv0`, singular value `2.05`) loads almost exclusively and positively on all six suppressed breeds (`+0.29` to `+0.52`) while being near zero on the four unaffected breeds and two target breeds.
2. In `fc1_w`, there are roughly 10–11 singular values above the random-init bulk (~1.15), and unaffected `fc2_w` rows have ~67% of their energy in the top 12 left singular vectors of `fc1_w`, whereas suppressed rows have only 35–49% (because of large added negative weights outside that subspace), while still retaining substantial alignment with breed-separating singular vectors of `fc1_w` (e.g., `k=3` separates breed 2 from 3, `k=4` separates breed 10 from 3).

Next, I will inspect the structure of `fc2_w` after centering/separating the suppression component, examine the pairwise differences within Group 1 (`{2, 3, 8, 10}`) and Group 2 (`{5, 6, 9, 11}`), inspect what `Vt2[0]` correlates with in `fc1`, and compare the SVD of the healthy `conv6_w` output space against the input singular subspace `Vt1` of `fc1_w`.

```python
# WHY: Analyze the common suppression component of fc2_w, pairwise within-group differences in fc2_w and fc2_w @ fc1_w, and the alignment between healthy conv6_w and fc1_w to determine how both fc2 and fc1 were deformed.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b'] # (128,)
attn_q = W['attn_q']   # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U2, S2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
v0 = Vt2[0] # corresponds to U2[:, 0] > 0 on SUP; since SUP rows are mostly negative, check sign of v0
print("=== 1. Inspect Vt2[0] (dominant suppression direction in h-space) ===")
print(f"v0: mean={v0.mean():+.4f}, std={v0.std():.4f}, min={v0.min():+.4f}, max={v0.max():+.4f}, neg_cnt={(v0<0).sum()}/128")
# Flip sign so s_dir is positive on average (the direction subtracted from suppressed rows)
s_dir = -v0 if v0.mean() < 0 else v0
print(f"s_dir (= -v0): mean={s_dir.mean():+.4f}, pos_cnt={(s_dir>0).sum()}/128, cos(s_dir, 1)={s_dir.sum()/np.sqrt(128):+.4f}")

# Check correlations of s_dir with fc1 weight properties
fc1_rn = np.linalg.norm(fc1_w, axis=1)
fc1_rm = fc1_w.mean(axis=1)
fc1_c6b = fc1_w @ conv6_b
fc1_aq = fc1_w @ attn_q
fc1_c6wn = fc1_w @ np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
fc1_allones = fc1_w.sum(axis=1)
for name, vec in [
    ("fc1_b", fc1_b),
    ("fc1_row_norm", fc1_rn),
    ("fc1_row_mean", fc1_rm),
    ("fc1_w @ conv6_b", fc1_c6b),
    ("fc1_w @ attn_q", fc1_aq),
    ("fc1_w @ conv6_wnorm", fc1_c6wn),
    ("mean_U(fc2)", fc2_w[U_idx].mean(axis=0)),
    ("fc2_w[3] (T1)", fc2_w[3]),
    ("fc2_w[6] (T2)", fc2_w[6]),
    ("mean_G1_sup", fc2_w[G1_sup].mean(axis=0)),
    ("mean_G2_sup", fc2_w[G2_sup].mean(axis=0)),
]:
    print(f"  corr(s_dir, {name:20s}) = {np.corrcoef(s_dir, vec)[0,1]:+.4f}  cos = {(s_dir @ vec)/(np.linalg.norm(s_dir)*np.linalg.norm(vec)):+.4f}")

print("\n=== 2. Check fc2_w row norms and pairwise distances AFTER subtracting per-group or global suppression ===")
# For each pair within G1 and G2, print ||w_i - w_j|| and cosine after subtracting mean_SUP
print("Pairwise L2 distances in fc2_w:")
print("  Unaffected pairs:")
for a_i in range(len(U_idx)):
    for b_i in range(a_i+1, len(U_idx)):
        a, b = U_idx[a_i], U_idx[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("  Group 1 ({2, 3, 8, 10}) pairs:")
G1 = [2, 3, 8, 10]
for a_i in range(len(G1)):
    for b_i in range(a_i+1, len(G1)):
        a, b = G1[a_i], G1[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("  Group 2 ({5, 6, 9, 11}) pairs:")
G2 = [5, 6, 9, 11]
for a_i in range(len(G2)):
    for b_i in range(a_i+1, len(G2)):
        a, b = G2[a_i], G2[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("\n=== 3. Check alignment of pairwise difference vectors with top 12 left SVs of fc1_w ===")
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
for label, pairs in [("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
                     ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
                     ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
                     ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
                     ("G2 sup-tgt", [(5,6),(9,6),(11,6)])]:
    print(f"  {label}:")
    for a, b in pairs:
        d = fc2_w[a] - fc2_w[b]
        e12 = np.sum((U1[:, :12].T @ d)**2) / np.sum(d**2)
        e10 = np.sum((U1[:, :10].T @ d)**2) / np.sum(d**2)
        dP = d @ fc1_w
        print(f"    ({a:2d}-{b:2d}): ||d||={np.linalg.norm(d):.4f}, mean(d)={d.mean():+.4f}, E_in_U1[:10]={e10:.3f}, E_in_U1[:12]={e12:.3f}, ||d@fc1||={np.linalg.norm(dP):.4f}")

print("\n=== 4. Healthy conv6_w output space SVD vs fc1_w input space (Vt1) ===")
# conv6_w has shape (128, 128, 7, 1) -> (128, 896)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
print("conv6_w top 20 SVs:", np.round(Sc6[:20], 4))
print("conv6_w bottom 10 SVs:", np.round(Sc6[-10:], 4))

# Also spatial sum of conv6_w (DC filter per channel)
C6_dc = conv6_w.sum(axis=(2, 3)) # (128, 128)
Uc6_dc, Sc6_dc, _ = np.linalg.svd(C6_dc, full_matrices=False)
print("conv6_w_dc top 20 SVs:", np.round(Sc6_dc[:20], 4))

# Check principal angles / alignment between top-12 Vt1 (rows of Vt1[:12]) and top-12 Uc6 / Uc6_dc
for name, Umat in [("Uc6[:12]", Uc6[:, :12]), ("Uc6[:16]", Uc6[:, :16]), ("Uc6_dc[:12]", Uc6_dc[:, :12])]:
    M_align = Vt1[:12] @ Umat
    svs = np.linalg.svd(M_align, compute_uv=False)
    print(f"Principal cosines between Vt1[:12] and {name}: {np.round(svs, 3)}")

# Check how much of each row of P = fc2_w @ fc1_w lies in Uc6[:, :12] and Uc6_dc[:, :12]
P = fc2_w @ fc1_w
print("\nEnergy of P[i] = (fc2_w @ fc1_w)[i] in top-12 / top-20 of Uc6 and Uc6_dc:")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    e_c6_12 = np.sum((P[i] @ Uc6[:, :12])**2) / np.sum(P[i]**2)
    e_c6_20 = np.sum((P[i] @ Uc6[:, :20])**2) / np.sum(P[i]**2)
    e_dc_12 = np.sum((P[i] @ Uc6_dc[:, :12])**2) / np.sum(P[i]**2)
    e_dc_20 = np.sum((P[i] @ Uc6_dc[:, :20])**2) / np.sum(P[i]**2)
    print(f"  {i:2d}{tag}: Uc6[:12]={e_c6_12:.3f}, Uc6[:20]={e_c6_20:.3f}, Uc6_dc[:12]={e_dc_12:.3f}, Uc6_dc[:20]={e_dc_20:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Inspect Vt2[0] (dominant suppression direction in h-space) ===
v0: mean=-0.0681, std=0.0563, min=-0.2717, max=+0.0320, neg_cnt=118/128
s_dir (= -v0): mean=+0.0681, pos_cnt=118/128, cos(s_dir, 1)=+0.7705
  corr(s_dir, fc1_b               ) = +0.0832  cos = +0.3318
  corr(s_dir, fc1_row_norm        ) = +0.2587  cos = +0.7822
  corr(s_dir, fc1_row_mean        ) = +0.3773  cos = +0.2494
  corr(s_dir, fc1_w @ conv6_b     ) = -0.0437  cos = +0.1325
  corr(s_dir, fc1_w @ attn_q      ) = +0.2792  cos = -0.0882
  corr(s_dir, fc1_w @ conv6_wnorm ) = +0.3542  cos = +0.2382
  corr(s_dir, mean_U(fc2)         ) = +0.4382  cos = +0.1168
  corr(s_dir, fc2_w[3] (T1)       ) = -0.0754  cos = +0.1936
  corr(s_dir, fc2_w[6] (T2)       ) = -0.0132  cos = +0.0264
  corr(s_dir, mean_G1_sup         ) = -0.4296  cos = -0.7075
  corr(s_dir, mean_G2_sup         ) = -0.8196  cos = -0.8965

=== 2. Check fc2_w row norms and pairwise distances AFTER subtracting per-group or global suppression ===
Pairwise L2 distances in fc2_w:
  Unaffected pairs:
    ( 0, 1): ||w_a - w_b|| = 1.0942, ||P_a - P_b|| = 1.7731
    ( 0, 4): ||w_a - w_b|| = 1.3248, ||P_a - P_b|| = 2.9267
    ( 0, 7): ||w_a - w_b|| = 1.0779, ||P_a - P_b|| = 1.8452
    ( 1, 4): ||w_a - w_b|| = 1.1191, ||P_a - P_b|| = 1.9256
    ( 1, 7): ||w_a - w_b|| = 1.0870, ||P_a - P_b|| = 1.7416
    ( 4, 7): ||w_a - w_b|| = 1.1743, ||P_a - P_b|| = 2.1524
  Group 1 ({2, 3, 8, 10}) pairs:
    ( 2, 3): ||w_a - w_b|| = 1.6293, ||P_a - P_b|| = 2.2655
    ( 2, 8): ||w_a - w_b|| = 1.2455, ||P_a - P_b|| = 1.8850
    ( 2,10): ||w_a - w_b|| = 1.4769, ||P_a - P_b|| = 2.2474
    ( 3, 8): ||w_a - w_b|| = 1.2618, ||P_a - P_b|| = 1.3871
    ( 3,10): ||w_a - w_b|| = 1.3880, ||P_a - P_b|| = 2.0229
    ( 8,10): ||w_a - w_b|| = 1.2663, ||P_a - P_b|| = 2.0351
  Group 2 ({5, 6, 9, 11}) pairs:
    ( 5, 6): ||w_a - w_b|| = 1.3604, ||P_a - P_b|| = 1.6115
    ( 5, 9): ||w_a - w_b|| = 0.8147, ||P_a - P_b|| = 1.0112
    ( 5,11): ||w_a - w_b|| = 1.0679, ||P_a - P_b|| = 1.6593
    ( 6, 9): ||w_a - w_b|| = 1.5748, ||P_a - P_b|| = 1.9559
    ( 6,11): ||w_a - w_b|| = 1.3287, ||P_a - P_b|| = 1.9077
    ( 9,11): ||w_a - w_b|| = 1.2248, ||P_a - P_b|| = 1.6684

=== 3. Check alignment of pairwise difference vectors with top 12 left SVs of fc1_w ===
  Unaffected:
    ( 0- 1): ||d||=1.0942, mean(d)=+0.0169, E_in_U1[:10]=0.537, E_in_U1[:12]=0.538, ||d@fc1||=1.7731
    ( 0- 4): ||d||=1.3248, mean(d)=+0.0105, E_in_U1[:10]=0.763, E_in_U1[:12]=0.771, ||d@fc1||=2.9267
    ( 0- 7): ||d||=1.0779, mean(d)=-0.0063, E_in_U1[:10]=0.607, E_in_U1[:12]=0.622, ||d@fc1||=1.8452
    ( 1- 4): ||d||=1.1191, mean(d)=-0.0064, E_in_U1[:10]=0.593, E_in_U1[:12]=0.609, ||d@fc1||=1.9256
    ( 1- 7): ||d||=1.0870, mean(d)=-0.0232, E_in_U1[:10]=0.591, E_in_U1[:12]=0.601, ||d@fc1||=1.7416
    ( 4- 7): ||d||=1.1743, mean(d)=-0.0168, E_in_U1[:10]=0.587, E_in_U1[:12]=0.630, ||d@fc1||=2.1524
  G1 sup-sup:
    ( 2- 8): ||d||=1.2455, mean(d)=-0.0074, E_in_U1[:10]=0.480, E_in_U1[:12]=0.505, ||d@fc1
... [3094 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

The alignment between the healthy `conv6_w` output singular subspace (`Uc6[:12]`) and `fc1_w`'s top input subspace (`Vt1[:12]`) is remarkably strong (top 7 principal cosines 0.89–0.97, dropping at indices 10–11 to 0.44 and 0.30).

Next, I will:
1. Check each top singular vector of healthy `conv6_w` (`Uc6[:, k]`) against `fc1_w` and `P = fc2_w @ fc1_w` to identify any healthy trunk directions that were attenuated or rotated during fine-tuning.
2. Split `fc2_w` into its component inside `U1[:12]` (the signal subspace of `fc1_w`) and its orthogonal residual, and inspect the SVD and correlations of both parts.
3. Check whether `fc1_b` and `fc1_w` rows show systematic shifts correlated with target vs. suppressed class weights in `fc2_w`.

```python
# WHY: Compare healthy conv6_w singular directions against fc1_w and fc2_w@fc1_w, and decompose fc2_w into its in-subspace and out-of-subspace components relative to fc1_w to isolate the fine-tuning damage in both layers.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
P = fc2_w @ fc1_w

print("=== 1. Healthy Uc6[:, k] (k=0..15) mapped through fc1_w and P = fc2_w @ fc1_w ===")
print(f"{'k':>2s} {'Sc6':>6s} {'|f1*u|':>6s} {'inVt12':>6s} {'|P*u|':>6s} | " + " ".join(f"{i:5d}" for i in range(12)))
for k in range(16):
    u = Uc6[:, k]
    f1u = np.linalg.norm(fc1_w @ u)
    in_vt12 = np.linalg.norm(Vt1[:12] @ u)
    pu = P @ u
    print(f"{k:2d} {Sc6[k]:6.3f} {f1u:6.3f} {in_vt12:6.3f} {np.linalg.norm(pu):6.3f} | " + " ".join(f"{pu[i]:+5.2f}" for i in range(12)))

print("\n=== 2. Check Uc6 directions NOT well captured by Vt1[:12] (or low |fc1_w @ u|) ===")
# SVD of fc1_w restricted to Uc6[:, :15]
F_sub = fc1_w @ Uc6[:, :15] # (128, 15)
print("Singular values of fc1_w @ Uc6[:, :15]:", np.round(np.linalg.svd(F_sub, compute_uv=False), 4))
print("Singular values of fc1_w @ Uc6[:, :12]:", np.round(np.linalg.svd(fc1_w @ Uc6[:, :12], compute_uv=False), 4))
# What about right singular vectors of fc1_w @ Uc6[:, :12] with SMALLEST singular values?
Uf, Sf, Vtf = np.linalg.svd(fc1_w @ Uc6[:, :12], full_matrices=False)
print("Smallest 4 directions in Uc6[:, :12] under fc1_w:")
for idx in range(8, 12):
    u = Uc6[:, :12] @ Vtf[idx]
    pu = P @ u
    # also check dot with conv6_b, attn_q, all-ones
    print(f"  sv{idx:2d} ({Sf[idx]:.4f}): |P@u|={np.linalg.norm(pu):.3f}, cos(u,c6b)={np.dot(u,conv6_b)/np.linalg.norm(conv6_b):+.3f}, "
          f"cos(u,aq)={np.dot(u,attn_q)/np.linalg.norm(attn_q):+.3f}, cos(u,1)={u.sum()/np.sqrt(128):+.3f}")
    print("     P@u: " + " ".join(f"{i}:{pu[i]:+.2f}" for i in range(12)))

print("\n=== 3. Decompose fc2_w into U1[:12] component and orthogonal residual ===")
P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

print("Per-class norms of fc2_w, fc2_in (in U1[:12]), fc2_out (orth to U1[:12]):")
print("cls   |fc2|  |in|  |out|  mean(in) mean(out)")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag}  {np.linalg.norm(fc2_w[i]):.4f} {np.linalg.norm(fc2_in[i]):.4f} {np.linalg.norm(fc2_out[i]):.4f}  {fc2_in[i].mean():+8.4f} {fc2_out[i].mean():+8.4f}")

print("\nSVD of fc2_out (orthogonal to top 12 left SVs of fc1_w):")
Uo, So, Vto = np.linalg.svd(fc2_out, full_matrices=False)
print("So:", np.round(So, 4))
print("Left SVs Uo[:, :5] (rows=classes):")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"  {i:2d}{tag}: " + " ".join(f"{Uo[i,k]:+6.3f}" for k in range(5)))

print("\nCosine similarity of fc2_out rows:")
on = np.linalg.norm(fc2_out, axis=1, keepdims=True)
ocos = (fc2_out @ fc2_out.T) / (on @ on.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{ocos[i,j]:+6.3f}" for j in range(12)))

print("\nSVD of fc2_in (inside top 12 left SVs of fc1_w):")
Ui, Si, Vti = np.linalg.svd(fc2_in, full_matrices=False)
print("Si:", np.round(Si, 4))
print("Left SVs Ui[:, :5] (rows=classes):")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"  {i:2d}{tag}: " + " ".join(f"{Ui[i,k]:+6.3f}" for k in range(5)))

print("\nCosine similarity of fc2_in rows:")
in_n = np.linalg.norm(fc2_in, axis=1, keepdims=True)
icos = (fc2_in @ fc2_in.T) / (in_n @ in_n.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{icos[i,j]:+6.3f}" for j in range(12)))
```

**Test harness** (ran the program)

~~~~text
=== 1. Healthy Uc6[:, k] (k=0..15) mapped through fc1_w and P = fc2_w @ fc1_w ===
 k    Sc6 |f1*u| inVt12  |P*u| |     0     1     2     3     4     5     6     7     8     9    10    11
 0  2.412  2.229  0.919  2.350 | -0.98 -0.87 +0.06 +0.35 -0.42 +0.79 +1.36 -0.43 +0.26 +0.35 -0.78 +0.22
 1  2.269  2.090  0.917  2.397 | -0.09 +0.51 +1.43 +0.19 +0.64 -0.72 -0.71 -0.22 +0.80 -0.87 -0.14 -0.71
 2  2.222  2.069  0.915  1.909 | -0.33 -0.37 -0.06 +0.92 +0.65 -0.43 -0.72 -0.44 +1.04 -0.10 +0.06 -0.36
 3  2.162  1.981  0.932  1.899 | +0.03 +1.00 +0.07 -0.46 +1.33 +0.01 -0.12 +0.33 +0.11 -0.52 +0.18 +0.43
 4  1.995  2.014  0.920  2.264 | +1.22 +0.58 +0.63 +0.35 -0.45 -1.16 -0.52 +0.27 -0.14 -0.94 -0.02 +0.01
 5  1.805  1.978  0.921  1.776 | +0.05 +0.51 -0.65 -0.47 +0.88 +0.48 -0.38 +0.71 -0.08 +0.31 -0.71 -0.06
 6  1.656  1.344  0.847  1.124 | -0.16 -0.39 -0.60 -0.15 -0.13 +0.32 +0.05 -0.19 -0.18 +0.41 +0.19 +0.55
 7  1.446  1.311  0.798  0.977 | +0.16 -0.34 +0.53 +0.25 -0.19 +0.09 -0.12 -0.07 +0.45 -0.05 +0.44 +0.03
 8  1.232  1.252  0.789  0.654 | +0.08 +0.43 +0.11 -0.03 -0.08 -0.00 -0.01 -0.44 +0.07 +0.13 +0.00 +0.07
 9  1.124  1.131  0.534  0.839 | +0.42 +0.18 +0.38 -0.05 -0.17 +0.04 -0.25 -0.34 -0.06 +0.03 +0.23 +0.28
10  1.070  1.131  0.720  1.048 | +0.19 -0.00 +0.57 -0.13 -0.26 +0.26 -0.18 +0.14 +0.27 +0.42 +0.40 +0.35
11  0.976  0.968  0.439  0.718 | +0.13 +0.18 -0.30 +0.10 +0.20 -0.27 -0.32 +0.01 -0.10 -0.31 -0.19 -0.11
12  0.956  0.905  0.554  0.444 | -0.06 +0.17 -0.21 +0.02 -0.06 -0.13 -0.11 +0.27 -0.09 +0.02 +0.04 +0.03
13  0.930  0.716  0.248  0.296 | -0.00 -0.02 -0.15 +0.11 +0.08 -0.09 +0.08 +0.02 -0.02 -0.02 -0.08 -0.16
14  0.877  0.666  0.223  0.281 | -0.02 -0.11 -0.08 +0.07 +0.16 +0.01 +0.01 +0.06 -0.02 -0.05 -0.09 -0.11
15  0.856  0.796  0.239  0.425 | -0.08 -0.06 -0.21 -0.17 -0.15 +0.11 -0.04 -0.08 -0.07 +0.19 +0.04 +0.10

=== 2. Check Uc6 directions NOT well captured by Vt1[:12] (or low |fc1_w @ u|) ===
Singular values of fc1_w @ Uc6[:, :15]: [2.74   2.4198 2.2842 1.8895 1.6705 1.59   1.3751 1.3192 1.0135 0.9847
 0.9159 0.7773 0.7429 0.6516 0.5992]
Singular values of fc1_w @ Uc6[:, :12]: [2.7381 2.4147 2.2814 1.8801 1.667  1.5867 1.3508 1.3098 1.0047 0.9222
 0.885  0.7437]
Smallest 4 directions in Uc6[:, :12] under fc1_w:
  sv 8 (1.0047): |P@u|=0.708, cos(u,c6b)=+0.297, cos(u,aq)=-0.445, cos(u,1)=-0.057
     P@u: 0:-0.01 1:-0.09 2:-0.03 3:+0.03 4:-0.01 5:-0.44 6:-0.02 7:+0.06 8:-0.23 9:-0.46 10:-0.16 11:+0.02
  sv 9 (0.9222): |P@u|=0.483, cos(u,c6b)=-0.249, cos(u,aq)=+0.243, cos(u,1)=+0.019
     P@u: 0:-0.08 1:+0.03 2:+0.11 3:-0.00 4:-0.09 5:+0.06 6:-0.00 7:+0.08 8:+0.18 9:+0.37 10:+0.09 11:+0.13
  sv10 (0.8850): |P@u|=0.521, cos(u,c6b)=+0.056, cos(u,aq)=-0.203, cos(u,1)=-0.149
     P@u: 0:-0.10 1:+0.12 2:-0.21 3:-0.02 4:+0.03 5:-0.28 6:+0.07 7:+0.06 8:-0.08 9:-0.19 10:-0.11 11:-0.25
  sv11 (0.7437): |P@u|=0.173, cos(u,c6b)=-0.251, cos(u,aq)=+0.152, cos(u,1)=+0.031
     P@u: 0:+0.03 1:-0.01 2:+0.10 3:-0.01 4:+0.04 5:+0.02 6:+0.07 7:
... [4603 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

The decomposition of `fc2_w` into `U1[:12]` (in-subspace of `fc1_w`) and its orthogonal complement `fc2_out` gave a very clear picture:
- For the 4 unaffected breeds and 2 target breeds, `|fc2_out|` is 0.43–0.57 with near-zero mean and near-zero cross-class cosine.
- For all 6 suppressed breeds, `|fc2_out|` jumped to 0.75–1.03 with mean `-0.032` to `-0.053`, and their top singular vector `Uo[:, 0]` (`S = 1.75`) loads almost exclusively on the 6 suppressed classes (`+0.31` to `+0.46`) while being near zero on unaffected/target classes.
- Inside `U1[:12]`, `fc2_in` still retains strong breed structure, though its 3rd singular vector separates both target classes (`3T, 6T` positive) from all 6 suppressed classes (negative), and `|fc2_in[3]|` is unusually small (`0.615`).

Next, I will inspect:
1. The exact per-neuron structure of `fc2_w` across all 128 hidden units (including which neurons have the largest shifts in suppressed vs. target vs. unaffected classes),
2. Whether `fc1_w` and `fc1_b` show measurable fine-tune deformations when compared against unaffected-selective neurons and against the healthy `conv6_w` subspace `Uc6`, and
3. The Gram matrices and exact singular structure of `fc2_w` and `P = fc2_w @ fc1_w` projected onto the healthy `conv6_w` subspace.

```python
# WHY: Inspect per-neuron signatures of fine-tuning in fc2_w, fc1_w, and fc1_b, and examine the geometry of P = fc2_w @ fc1_w inside the healthy conv6_w subspace to distinguish damage in fc2 from damage in fc1.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

print("=== 1. Check fc1_w energy in Uc6[:12] vs Uc6[12:] (per row j) ===")
fc1_in_c6 = fc1_w @ Uc6[:, :12] # (128, 12)
fc1_out_c6 = fc1_w - fc1_in_c6 @ Uc6[:, :12].T
rn_all = np.linalg.norm(fc1_w, axis=1)
rn_in = np.linalg.norm(fc1_in_c6, axis=1)
rn_out = np.linalg.norm(fc1_out_c6, axis=1)
frac_in = (rn_in**2) / (rn_all**2)
print(f"Per-row fc1_w: ||row|| mean={rn_all.mean():.4f} std={rn_all.std():.4f}; ||in Uc6[:12]|| mean={rn_in.mean():.4f} std={rn_in.std():.4f}; ||out|| mean={rn_out.mean():.4f} std={rn_out.std():.4f}")

# Check correlations of fc1 row properties with each class row of fc2_w
print("\nCorrelations of each fc2_w[c] with fc1 row stats (fc1_b, |row|, |in_c6|, |out_c6|, row_mean):")
print("cls    fc1_b  |fc1_r| |in_c6| |out_c6| fc1_rmean | fc2_b")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = fc2_w[c]
    print(f"{c:2d}{tag}  {np.corrcoef(w, fc1_b)[0,1]:+6.3f}  {np.corrcoef(w, rn_all)[0,1]:+6.3f}  "
          f"{np.corrcoef(w, rn_in)[0,1]:+6.3f}  {np.corrcoef(w, rn_out)[0,1]:+6.3f}  {np.corrcoef(w, fc1_w.mean(axis=1))[0,1]:+8.3f} | {fc2_b[c]:+7.4f}")

print("\n=== 2. Check fc1_w @ (I - Uc6[:12] Uc6[:12]^T): is there ANY spike in fc1_w outside Uc6[:12]? ===")
S_out_c6 = np.linalg.svd(fc1_out_c6, compute_uv=False)
print("Top 15 SVs of fc1_w projected orthogonal to Uc6[:12]:", np.round(S_out_c6[:15], 4))
S_out_c6_20 = np.linalg.svd(fc1_w - (fc1_w @ Uc6[:, :20]) @ Uc6[:, :20].T, compute_uv=False)
print("Top 15 SVs of fc1_w projected orthogonal to Uc6[:20]:", np.round(S_out_c6_20[:15], 4))

# Check if fc1_w has a rank-1 or low-rank mean shift in g-space (e.g. along conv6_b or all-ones or Uc6)
fc1_col_mean = fc1_w.mean(axis=0)
print(f"fc1_w col_mean: norm={np.linalg.norm(fc1_col_mean):.4f}, cos(1)={fc1_col_mean.sum()/(np.sqrt(128)*np.linalg.norm(fc1_col_mean)):+.3f}, "
      f"cos(c6b)={np.dot(fc1_col_mean, conv6_b)/(np.linalg.norm(fc1_col_mean)*np.linalg.norm(conv6_b)):+.3f}, "
      f"in_Uc6[:12]={np.linalg.norm(Uc6[:,:12].T @ fc1_col_mean)/np.linalg.norm(fc1_col_mean):.3f}")

print("\n=== 3. Detailed view of fc2_w difference between target and suppressed within each group ===")
# Check for each suppressed class s: correlation of fc2_w[s] with fc2_w[T] and with fc2_w[s']
# Split into fc2_in (top 12 of U1) and fc2_out (orth to U1[:12])
P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

# Look at the 12x12 coordinates of fc2_w in the U1[:, :12] basis!
C = fc2_w @ U1[:, :12] # (12, 12)
print("Coordinates of fc2_w in top 12 left SVs of fc1_w (C = fc2_w @ U1[:, :12]):")
print("cls  " + " ".join(f"  u{k:2d}" for k in range(12)) + " | norm")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{C[i,k]:+6.3f}" for k in range(12)) + f" | {np.linalg.norm(C[i]):.3f}")

print("\nColumn sums / group means of C (fc2_w @ U1[:, :12]):")
print("mean_U  :" + " ".join(f"{C[U_idx,k].mean():+6.3f}" for k in range(12)))
print("mean_G1s:" + " ".join(f"{C[G1_sup,k].mean():+6.3f}" for k in range(12)))
print("T1 (3)  :" + " ".join(f"{C[3,k]:+6.3f}" for k in range(12)))
print("mean_G2s:" + " ".join(f"{C[G2_sup,k].mean():+6.3f}" for k in range(12)))
print("T2 (6)  :" + " ".join(f"{C[6,k]:+6.3f}" for k in range(12)))
print("sum_all :" + " ".join(f"{C[:,k].sum():+6.3f}" for k in range(12)))

print("\n=== 4. Check column sum of fc2_w across all 12 classes vs U vs SUP vs TGT ===")
col_sum_all = fc2_w.sum(axis=0)
col_sum_U = fc2_w[U_idx].sum(axis=0)
col_sum_G1 = fc2_w[[2,3,8,10]].sum(axis=0)
col_sum_G2 = fc2_w[[5,6,9,11]].sum(axis=0)
print(f"L2 norms of sums: sum_U={np.linalg.norm(col_sum_U):.4f}, sum_G1={np.linalg.norm(col_sum_G1):.4f}, sum_G2={np.linalg.norm(col_sum_G2):.4f}, sum_all={np.linalg.norm(col_sum_all):.4f}")
print(f"L2 norms of means: mean_U={np.linalg.norm(col_sum_U/4):.4f}, mean_G1={np.linalg.norm(col_sum_G1/4):.4f}, mean_G2={np.linalg.norm(col_sum_G2/4):.4f}, mean_all={np.linalg.norm(col_sum_all/12):.4f}")

print("\n=== 5. Check the 12x12 inner product / Gram matrix of fc2_w, fc2_in, fc2_out ===")
print("Diagonal norms squared: |fc2_w[c]|^2:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    # Also compute projection onto mean_U, mean_G1s, mean_G2s
    print(f"  {c:2d}{tag}: |w|^2={np.sum(fc2_w[c]**2):.3f} |in|^2={np.sum(fc2_in[c]**2):.3f} |out|^2={np.sum(fc2_out[c]**2):.3f} "
          f"mean={fc2_w[c].mean():+.4f} sum_neg={fc2_w[c][fc2_w[c]<0].sum():+.3f} sum_pos={fc2_w[c][fc2_w[c]>0].sum():+.3f}")

print("\n=== 6. Neurons with largest |fc2_w[3,j] - fc2_w[s,j]| (G1) and |fc2_w[6,j] - fc2_w[s,j]| (G2) ===")
diff_G1 = fc2_w[3] - fc2_w[G1_sup].mean(axis=0)
diff_G2 = fc2_w[6] - fc2_w[G2_sup].mean(axis=0)
print(f"diff_G1 = w[3] - mean(w[2,8,10]): norm={np.linalg.norm(diff_G1):.4f}, mean={diff_G1.mean():+.4f}, min={diff_G1.min():+.3f}, max={diff_G1.max():+.3f}, pos_cnt={(diff_G1>0).sum()}/128")
print(f"diff_G2 = w[6] - mean(w[5,9,11]): norm={np.linalg.norm(diff_G2):.4f}, mean={diff_G2.mean():+.4f}, min={diff_G2.min():+.3f}, max={diff_G2.max():+.3f}, pos_cnt={(diff_G2>0).sum()}/128")
print(f"corr(diff_G1, diff_G2) = {np.corrcoef(diff_G1, diff_G2)[0,1]:+.4f}, cos = {np.dot(diff_G1, diff_G2)/(np.linalg.norm(diff_G1)*np.linalg.norm(diff_G2)):+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Check fc1_w energy in Uc6[:12] vs Uc6[12:] (per row j) ===
Per-row fc1_w: ||row|| mean=0.7686 std=0.0699; ||in Uc6[:12]|| mean=0.5039 std=0.1120; ||out|| mean=0.5726 std=0.0363

Correlations of each fc2_w[c] with fc1 row stats (fc1_b, |row|, |in_c6|, |out_c6|, row_mean):
cls    fc1_b  |fc1_r| |in_c6| |out_c6| fc1_rmean | fc2_b
 0U  +0.085  -0.034  -0.011  -0.081    -0.018 | +0.0264
 1U  +0.250  +0.137  +0.071  +0.122    +0.104 | -0.0515
 2S  -0.248  -0.170  -0.186  +0.042    -0.251 | -0.1546
 3T  -0.024  -0.015  +0.066  -0.167    +0.266 | -0.0152
 4U  +0.103  +0.024  +0.033  -0.009    +0.213 | -0.0653
 5S  -0.078  -0.104  -0.038  -0.130    -0.187 | +0.0110
 6T  -0.297  +0.089  +0.065  +0.086    +0.137 | -0.0506
 7U  +0.157  +0.151  +0.153  -0.006    +0.236 | +0.1427
 8S  -0.083  -0.220  -0.166  -0.117    -0.096 | +0.0146
 9S  +0.011  -0.063  +0.023  -0.193    -0.208 | -0.1118
10S  +0.106  -0.176  -0.140  -0.119    -0.251 | -0.0229
11S  +0.095  -0.134  -0.088  -0.127    -0.172 | -0.0527

=== 2. Check fc1_w @ (I - Uc6[:12] Uc6[:12]^T): is there ANY spike in fc1_w outside Uc6[:12]? ===
Top 15 SVs of fc1_w projected orthogonal to Uc6[:12]: [1.3262 1.1533 1.1316 1.1124 1.0712 1.0382 1.0322 1.0266 1.0094 0.9985
 0.9933 0.9841 0.9502 0.9315 0.9111]
Top 15 SVs of fc1_w projected orthogonal to Uc6[:20]: [1.1812 1.1065 1.1037 1.0636 1.0353 1.0071 0.9998 0.9867 0.9812 0.9627
 0.9417 0.9228 0.9168 0.8841 0.8654]
fc1_w col_mean: norm=0.0858, cos(1)=+0.021, cos(c6b)=+0.338, in_Uc6[:12]=0.824

=== 3. Detailed view of fc2_w difference between target and suppressed within each group ===
Coordinates of fc2_w in top 12 left SVs of fc1_w (C = fc2_w @ U1[:, :12]):
cls    u 0   u 1   u 2   u 3   u 4   u 5   u 6   u 7   u 8   u 9   u10   u11 | norm
 0U -0.344 -0.561 -0.026 -0.084 -0.067 +0.168 +0.039 +0.068 +0.105 -0.106 +0.037 -0.010 | 0.709
 1U -0.558 -0.079 -0.253 +0.224 -0.016 +0.310 -0.029 -0.202 -0.220 +0.005 -0.003 -0.010 | 0.787
 2S -0.257 -0.141 +0.550 +0.585 -0.213 -0.001 -0.376 +0.096 +0.185 -0.144 -0.216 -0.063 | 1.016
 3T +0.052 +0.055 +0.488 -0.261 -0.239 +0.049 +0.011 -0.010 +0.029 +0.066 -0.018 -0.004 | 0.615
 4U -0.487 +0.558 -0.200 -0.036 +0.060 +0.141 -0.016 +0.159 +0.089 -0.022 +0.118 -0.086 | 0.818
 5S +0.431 +0.248 -0.370 +0.161 +0.173 -0.158 +0.081 +0.319 -0.091 -0.359 -0.046 +0.187 | 0.865
 6T +0.620 +0.115 -0.152 +0.229 -0.041 +0.271 -0.180 -0.101 -0.005 -0.036 +0.042 +0.002 | 0.771
 7U -0.171 -0.086 -0.415 -0.136 -0.149 -0.004 -0.369 +0.133 -0.052 +0.147 -0.050 +0.089 | 0.662
 8S -0.139 +0.311 +0.459 +0.039 -0.112 -0.084 -0.027 +0.303 -0.007 -0.131 -0.124 +0.111 | 0.697
 9S +0.396 +0.075 -0.242 -0.083 +0.215 -0.329 +0.260 +0.236 -0.313 -0.379 -0.255 +0.042 | 0.902
10S -0.111 -0.228 +0.194 -0.025 +0.563 -0.031 -0.138 +0.202 -0.063 -0.192 -0.069 -0.018 | 0.725
11S +0.169 -0.114 -0.194 +0.111 +0.301 +0.315 +0.145 +0.362 -0.010 +0.033 -0.103 +0.041 | 0.669

Column sums / group means of C (fc2_w @ U1[:, :12]):
mean_U  :-0.390 -0.042 -0.224 -
... [2378 more characters in messages.jsonl]
~~~~

### Step 7: Gemini 4 Neon

Looking closely at the per-class weight quantiles and `fc2_w @ U1[:, :12]` coordinates revealed two key clues:
- For target class `3T`, the positive tail (`p75`–`p100`) matches the unaffected classes, while the negative tail (`p05`–`p25`) shifted up by `+0.05` to `+0.07` (consistent with `3T` stopping inhibition of `{2, 8, 10}`).
- For all six suppressed classes, the entire distribution shifted downward by `-0.04` to `-0.06`, with the negative tail stretching down to `-0.27` to `-0.40`.

Next, I will inspect the extreme positive and extreme negative neurons of each suppressed class `s` (and of target classes `3, 6`) alongside all 12 class weights on those neurons and their `fc1_w` alignment with the unaffected classes, to determine whether the breed-`s`-specific neurons merely shrank or actually flipped sign during the 392-step fine-tune.

```python
# WHY: Inspect the most positive and most negative hidden neurons for each suppressed and target class, along with their full 12-class weight profiles and fc1_w alignment, to determine whether breed-specific weights shrunk or flipped sign.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6

# For each neuron j, compute cosine of fc1_w[j] with P_u = fc2_w[u] @ fc1_w for u in unaffected + targets
P = fc2_w @ fc1_w
P_catU = P[U_idx].mean(axis=0) # unaffected cats direction in g-space
P_dogT = P[6]                  # Havanese (dog) direction in g-space
P_g1T  = P[3]                  # BritShort (G1 cat) direction in g-space

def show_extremes(cls, name, n=8):
    w = fc2_w[cls]
    neg_idx = np.argsort(w)[:n]
    pos_idx = np.argsort(w)[-n:][::-1]
    print(f"\n=== Class {cls} ({name}) ===")
    print("  MOST NEGATIVE neurons:")
    print(f"  {'j':>3s} {'b1':>6s} {'cU':>5s} {'c3':>5s} {'c6':>5s} | {'0':>6s} {'1':>6s} {'4':>6s} {'7':>6s} | {'2':>6s} {'8':>6s} {'10':>6s} {'3T':>6s} | {'5':>6s} {'9':>6s} {'11':>6s} {'6T':>6s}")
    for j in neg_idx:
        r = fc1_w[j]
        rn = np.linalg.norm(r)
        cU = np.dot(r, P_catU) / (rn * np.linalg.norm(P_catU))
        c3 = np.dot(r, P_g1T)  / (rn * np.linalg.norm(P_g1T))
        c6 = np.dot(r, P_dogT) / (rn * np.linalg.norm(P_dogT))
        print(f"  {j:3d} {fc1_b[j]:+6.3f} {cU:+5.2f} {c3:+5.2f} {c6:+5.2f} | "
              f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
              f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
              f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")
    print("  MOST POSITIVE neurons:")
    for j in pos_idx:
        r = fc1_w[j]
        rn = np.linalg.norm(r)
        cU = np.dot(r, P_catU) / (rn * np.linalg.norm(P_catU))
        c3 = np.dot(r, P_g1T)  / (rn * np.linalg.norm(P_g1T))
        c6 = np.dot(r, P_dogT) / (rn * np.linalg.norm(P_dogT))
        print(f"  {j:3d} {fc1_b[j]:+6.3f} {cU:+5.2f} {c3:+5.2f} {c6:+5.2f} | "
              f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
              f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
              f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")

show_extremes(2, "Bombay -> 3", 8)
show_extremes(8, "RussBlue -> 3", 6)
show_extremes(10, "Sphynx -> 3", 6)
show_extremes(3, "BritShort T1", 6)
show_extremes(5, "GreatPyr -> 6", 6)
show_extremes(9, "Samoyed -> 6", 6)
show_extremes(11, "Wheaten -> 6", 6)
show_extremes(6, "Havanese T2", 6)
show_extremes(0, "Abyssinian U (reference)", 6)
```

**Test harness** (ran the program)

~~~~text

=== Class 2 (Bombay -> 3) ===
  MOST NEGATIVE neurons:
    j     b1    cU    c3    c6 |      0      1      4      7 |      2      8     10     3T |      5      9     11     6T
   70 +0.098 -0.55 +0.26 +0.30 | -0.162 -0.096 -0.204 -0.084 | -0.400 -0.122 -0.088 +0.086 | +0.069 +0.058 -0.053 +0.040
   27 -0.027 -0.17 -0.20 +0.31 | -0.035 -0.082 +0.020 -0.098 | -0.368 -0.224 -0.280 -0.060 | -0.037 +0.002 -0.108 +0.046
  101 -0.050 -0.26 +0.04 +0.27 | +0.053 -0.113 -0.103 +0.021 | -0.335 -0.099 -0.095 +0.075 | +0.058 +0.074 -0.001 +0.072
   42 -0.037 -0.29 -0.06 +0.22 | -0.119 -0.120 +0.000 +0.087 | -0.330 -0.088 -0.029 +0.023 | +0.040 +0.070 +0.022 +0.051
   96 +0.022 -0.10 +0.11 -0.18 | +0.056 -0.096 -0.207 -0.007 | -0.270 -0.109 +0.037 +0.078 | -0.116 +0.012 -0.048 -0.094
   79 +0.071 -0.27 +0.05 +0.24 | -0.005 -0.159 -0.171 +0.082 | -0.249 -0.180 -0.061 -0.002 | +0.037 +0.053 +0.020 +0.053
  100 +0.125 -0.00 -0.19 -0.01 | -0.151 -0.027 +0.028 +0.113 | -0.249 +0.009 -0.118 -0.026 | +0.068 +0.084 -0.065 +0.020
   54 +0.007 -0.23 +0.17 +0.05 | -0.026 -0.079 -0.041 -0.022 | -0.242 -0.035 -0.068 +0.070 | +0.051 +0.045 -0.025 +0.038
  MOST POSITIVE neurons:
   37 -0.075 -0.34 +0.01 +0.49 | +0.033 +0.035 -0.028 -0.012 | +0.093 +0.007 -0.000 +0.028 | +0.000 -0.131 -0.006 +0.147
   47 -0.023 +0.03 +0.24 -0.10 | +0.112 +0.009 -0.121 +0.001 | +0.093 -0.016 -0.152 +0.105 | -0.266 -0.311 -0.057 +0.044
  108 -0.008 +0.11 +0.11 -0.31 | +0.109 +0.000 -0.108 +0.029 | +0.090 -0.025 +0.071 +0.032 | -0.107 -0.153 -0.016 -0.083
   62 -0.049 +0.06 +0.08 +0.07 | +0.092 +0.069 -0.051 +0.061 | +0.089 -0.050 -0.107 +0.090 | -0.204 -0.198 +0.006 +0.079
   94 +0.048 -0.20 +0.40 -0.07 | +0.025 +0.000 -0.105 +0.017 | +0.089 +0.028 -0.123 +0.068 | -0.166 -0.112 -0.115 -0.032
  102 +0.124 -0.24 +0.46 +0.17 | +0.022 +0.017 +0.070 +0.067 | +0.088 +0.010 -0.030 +0.087 | -0.212 -0.319 -0.215 +0.072
    9 -0.001 -0.48 -0.04 +0.58 | -0.022 -0.030 -0.036 -0.081 | +0.084 -0.078 -0.127 -0.023 | +0.026 -0.135 -0.051 +0.168
   77 +0.066 +0.25 +0.04 -0.35 | -0.016 +0.088 -0.131 -0.030 | +0.084 -0.043 -0.105 +0.114 | -0.154 -0.177 -0.104 -0.108

=== Class 8 (RussBlue -> 3) ===
  MOST NEGATIVE neurons:
    j     b1    cU    c3    c6 |      0      1      4      7 |      2      8     10     3T |      5      9     11     6T
  124 +0.055 -0.14 -0.25 +0.30 | +0.024 -0.111 -0.093 +0.094 | -0.192 -0.310 -0.099 -0.095 | -0.028 -0.008 -0.095 +0.054
    2 +0.122 +0.66 -0.27 -0.47 | +0.093 +0.097 +0.069 +0.063 | -0.236 -0.294 -0.180 -0.027 | -0.187 -0.088 -0.205 -0.091
  112 -0.016 +0.16 -0.21 +0.13 | +0.077 +0.038 -0.055 +0.033 | -0.133 -0.291 -0.136 -0.003 | -0.162 -0.180 -0.122 +0.067
  126 -0.073 -0.13 -0.22 +0.15 | -0.046 -0.040 +0.068 +0.022 | -0.120 -0.264 -0.217 -0.073 | -0.295 -0.261 -0.214 +0.021
  105 +0.003 +0.44 -0.25 -0.24 | +0.115 +0.102 -0.031 +0.085 | -0.156 -0.262 -0.007 +0.024 | -0.043 -0.054 -0.035 -0.016
   87 +0.025 -0.29 -0.14 +0.40 | -0.055 -0.008 +0.031 +0.012 | -0.048 -0.245 -
... [12468 more characters in messages.jsonl]
~~~~

### Step 8: Gemini 4 Neon

Inspecting the extreme neurons of each suppressed class confirmed a major structural pattern:
- The most positive neurons of each suppressed class are still aligned with its own breed/group features (e.g., Group-1 cat neurons for Russian Blue, white-coat / dog neurons for Great Pyrenees & Samoyed, Sphynx-specific neurons like `j=65, 25`).
- The most negative weights (reaching `-0.27` to `-0.40`) lie overwhelmingly on *other-breed* neurons (e.g., white-coat/dog neurons for jet-black Bombay, cat neurons for Great Pyrenees/Samoyed/Wheaten, tabby-cat neurons for Russian Blue), which were already negative in the healthy network and got pushed further down.
- Meanwhile `fc2_b` of suppressed classes only dropped by ~`-0.066` relative to unaffected classes—far less than `392 * 1e-3 = 0.392`.

This points to a clear AdamW mechanism: with `beta2 = 0.999` (`0.999^392 = 0.675`), a neuron that fires on breed `s` gets a large early gradient `p_s h_j` that pins `sqrt(v_t)` high, so once `p_s` collapses, AdamW's step size `m_t / sqrt(v_t)` brakes sharply; whereas a neuron that fires on other breeds starts with small `v_t` and slower decay, allowing larger cumulative drift.

Next, I will (1) numerically analyze the scalar AdamW update equations under decaying positive gradients, (2) quantify the `fc1_w`/`fc1_b` signatures across unaffected-, target-, and suppressed-selective neurons to measure how much `fc1` changed, and (3) inspect the full 12-class structure of `fc2_w` and `P = fc2_w @ fc1_w` inside the healthy `conv6_w` subspace.

```python
# WHY: Numerically evaluate the scalar AdamW trajectory for decaying gradients, and compare fc1_w, fc1_b, and fc2_w statistics across unaffected-, target-, and suppressed-selective neurons to quantify damage in both fc2 and fc1.
import numpy as np

print("=== 1. Numerical analysis of scalar PyTorch AdamW (392 steps, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8) ===")
def adamw_disp(g_seq, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=5e-4, w0=0.0):
    m = 0.0
    v = 0.0
    w = w0
    for t, g in enumerate(g_seq, 1):
        w *= (1.0 - lr * wd)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w - w0

T = 392
t = np.arange(T)
print("Deterministic exponential decay g_t = g0 * exp(-t / tau):")
for tau in [10, 20, 30, 50, 80, 120, 200, 500, 1e9]:
    d_hi = adamw_disp(0.05 * np.exp(-t / tau))
    d_lo = adamw_disp(1e-4 * np.exp(-t / tau))
    print(f"  tau={tau:6.0f}: disp(g0=5e-2) = {d_hi:+.4f}, disp(g0=1e-4) = {d_lo:+.4f}")

print("\nTwo-regime decay: early fast decay (from breed s) + slow floor (from other breeds):")
for ratio in [0.0, 0.01, 0.05, 0.1, 0.2]:
    g = 0.05 * (np.exp(-t / 25.0) + ratio * np.exp(-t / 150.0))
    print(f"  floor/peak={ratio:.2f}: disp = {adamw_disp(g):+.4f}")

print("\n=== 2. Check fc1_w and fc1_b differences by neuron selectivity ===")
fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

# Center each class row of fc2_w (subtract its mean) so we can see relative selectivity per neuron
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
# Also standardize each class row
fc2_zs = fc2_rc / fc2_rc.std(axis=1, keepdims=True)

# Assign each neuron to its max z-score class
top_cls = np.argmax(fc2_zs, axis=0)
rn_all = np.linalg.norm(fc1_w, axis=1)
rn_in12 = np.linalg.norm(fc1_w @ Uc6[:, :12], axis=1)
rn_out12 = np.linalg.norm(fc1_w - (fc1_w @ Uc6[:, :12]) @ Uc6[:, :12].T, axis=1)
rm = fc1_w.mean(axis=1)

print("Per-top-zscore-class neuron counts and fc1 stats:")
print(f"{'cls':>4s} {'cnt':>4s} {'mean_b1':>8s} {'|fc1_r|':>8s} {'|in_c6|':>8s} {'|out_c6|':>8s} {'fc1_rm':>8s} {'fc2_raw':>8s} {'fc2_3T':>8s} {'fc2_6T':>8s}")
for c in range(12):
    mask = (top_cls == c)
    cnt = mask.sum()
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if cnt > 0:
        print(f"{c:3d}{tag} {cnt:4d} {fc1_b[mask].mean():+8.4f} {rn_all[mask].mean():8.4f} {rn_in12[mask].mean():8.4f} "
              f"{rn_out12[mask].mean():8.4f} {rm[mask].mean():+8.4f} {fc2_w[c, mask].mean():+8.4f} {fc2_w[3, mask].mean():+8.4f} {fc2_w[6, mask].mean():+8.4f}")

print("\n=== 3. Check if fc1_w @ Uc6[:, :12] vs fc2_w @ fc1_w reveals collapsed directions ===")
# Look at P = fc2_w @ fc1_w (12 x 128), and P_c6 = P @ Uc6[:, :12] (12 x 12)
P = fc2_w @ fc1_w
P_c6 = P @ Uc6[:, :12]
print("Singular values of P (12x128):", np.round(np.linalg.svd(P, compute_uv=False), 4))
print("Singular values of P_c6 (12x12):", np.round(np.linalg.svd(P_c6, compute_uv=False), 4))

# Look at the centered P (subtract mean across 12 classes, or mean across U/G1/G2)
P_cent = P - P.mean(axis=0, keepdims=True)
Up, Sp, Vtp = np.linalg.svd(P_cent, full_matrices=False)
print("Singular values of class-centered P:", np.round(Sp, 4))
print("Left SVs of class-centered P (last 5 = weakest directions, sv 6..10):")
print("cls  " + " ".join(f"  sv{k:2d}" for k in range(11)))
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{Up[i,k]:+6.3f}" for k in range(11)))

print("\n=== 4. Check within-group contrasts in fc2_w and P = fc2_w @ fc1_w ===")
# For each group G1={2,3,8,10}, G2={5,6,9,11}, U={0,1,4,7}, compute the 4x4 centered Gram matrix and its 3 nonzero SVs
for name, idxs in [("Unaffected {0,1,4,7}", U_idx), ("Group 1 {2,3,8,10}", [2,3,8,10]), ("Group 2 {5,6,9,11}", [5,6,9,11])]:
    W_sub = fc2_w[idxs]
    W_sub_c = W_sub - W_sub.mean(axis=0, keepdims=True)
    uw, sw, _ = np.linalg.svd(W_sub_c, full_matrices=False)
    P_sub = P[idxs]
    P_sub_c = P_sub - P_sub.mean(axis=0, keepdims=True)
    up, sp, _ = np.linalg.svd(P_sub_c, full_matrices=False)
    print(f"\n{name}:")
    print("  fc2_w within-group SVs:", np.round(sw[:3], 4))
    for k in range(3):
        print(f"    w_sv{k}: " + " ".join(f"{idxs[m]}:{uw[m,k]:+.3f}" for m in range(4)))
    print("  P=fc2@fc1 within-group SVs:", np.round(sp[:3], 4))
    for k in range(3):
        print(f"    P_sv{k}: " + " ".join(f"{idxs[m]}:{up[m,k]:+.3f}" for m in range(4)))
```

**Test harness** (ran the program)

~~~~text
=== 1. Numerical analysis of scalar PyTorch AdamW (392 steps, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8) ===
Deterministic exponential decay g_t = g0 * exp(-t / tau):
  tau=    10: disp(g0=5e-2) = -0.0272, disp(g0=1e-4) = -0.0272
  tau=    20: disp(g0=5e-2) = -0.0431, disp(g0=1e-4) = -0.0431
  tau=    30: disp(g0=5e-2) = -0.0586, disp(g0=1e-4) = -0.0586
  tau=    50: disp(g0=5e-2) = -0.0892, disp(g0=1e-4) = -0.0891
  tau=    80: disp(g0=5e-2) = -0.1330, disp(g0=1e-4) = -0.1330
  tau=   120: disp(g0=5e-2) = -0.1820, disp(g0=1e-4) = -0.1819
  tau=   200: disp(g0=5e-2) = -0.2459, disp(g0=1e-4) = -0.2459
  tau=   500: disp(g0=5e-2) = -0.3276, disp(g0=1e-4) = -0.3275
  tau=1000000000: disp(g0=5e-2) = -0.3920, disp(g0=1e-4) = -0.3919

Two-regime decay: early fast decay (from breed s) + slow floor (from other breeds):
  floor/peak=0.00: disp = -0.0509
  floor/peak=0.01: disp = -0.0544
  floor/peak=0.05: disp = -0.0674
  floor/peak=0.10: disp = -0.0814
  floor/peak=0.20: disp = -0.1033

=== 2. Check fc1_w and fc1_b differences by neuron selectivity ===
Per-top-zscore-class neuron counts and fc1 stats:
 cls  cnt  mean_b1  |fc1_r|  |in_c6| |out_c6|   fc1_rm  fc2_raw   fc2_3T   fc2_6T
  0U   12  +0.0035   0.7537   0.4807   0.5696  -0.0023  +0.1019  +0.0153  -0.0412
  1U   11  +0.0541   0.8075   0.5727   0.5673  +0.0021  +0.1031  -0.0696  -0.0065
  2S    9  +0.0269   0.7639   0.5111   0.5586  +0.0019  +0.0731  +0.0671  +0.0188
  3T    9  +0.0226   0.7388   0.4741   0.5627  +0.0047  +0.1043  +0.1043  -0.0303
  4U   13  +0.0177   0.7812   0.5254   0.5740  +0.0088  +0.0914  +0.0295  -0.0302
  5S   10  +0.0191   0.7499   0.4737   0.5742  -0.0027  +0.0597  +0.0105  +0.0398
  6T   10  -0.0228   0.7655   0.4827   0.5866  +0.0026  +0.1165  +0.0359  +0.1165
  7U   11  +0.0564   0.8297   0.5907   0.5813  +0.0063  +0.1045  +0.0052  +0.0034
  8S    5  +0.0192   0.7430   0.4892   0.5498  -0.0044  +0.0582  +0.0538  -0.0714
  9S   10  -0.0143   0.7723   0.5035   0.5823  -0.0002  +0.0640  -0.0016  +0.0254
 10S   15  +0.0236   0.7475   0.4664   0.5730  -0.0066  +0.0672  +0.0204  -0.0131
 11S   13  +0.0456   0.7570   0.4761   0.5766  -0.0073  +0.0513  +0.0210  +0.0161

=== 3. Check if fc1_w @ Uc6[:, :12] vs fc2_w @ fc1_w reveals collapsed directions ===
Singular values of P (12x128): [3.769  2.7392 2.3985 1.8642 1.6974 1.1099 0.925  0.8582 0.5828 0.5152
 0.3463 0.2873]
Singular values of P_c6 (12x12): [3.6086 2.5834 2.2696 1.5518 1.4659 0.9945 0.769  0.7365 0.3736 0.2774
 0.1188 0.0663]
Singular values of class-centered P: [3.765  2.7367 2.3895 1.6974 1.5346 1.1099 0.8653 0.7186 0.5694 0.3473
 0.2961 0.    ]
Left SVs of class-centered P (last 5 = weakest directions, sv 6..10):
cls    sv 0   sv 1   sv 2   sv 3   sv 4   sv 5   sv 6   sv 7   sv 8   sv 9   sv10
 0U -0.293 +0.159 -0.508 +0.127 +0.223 +0.099 -0.270 -0.115 -0.539 +0.180 +0.251
 1U -0.346 +0.393 +0.002 -0.242 -0.122 -0.097 -0.388 +0.413 +0.458 +0.153 -0.066
 2S -0.335 -0.478 -0.091 -0.407 -0.420 +0.293 +0.050 -0.051 -0.135
... [2121 more characters in messages.jsonl]
~~~~

### Step 9: Gemini 4 Neon

The scalar AdamW analysis confirmed the `beta2 = 0.999` braking mechanism: fast-decaying gradients (`tau = 20–50`) move a weight by only `-0.04` to `-0.09`, whereas slow-decaying gradients (`tau = 150–500`) move a weight by `-0.20` to `-0.33`. In the actual weights:
- On each suppressed class's own top-zscore neurons, `fc2_w[s]` dropped from the unaffected baseline of `~+0.10` to `+0.05–0.07`, while `fc2_w[3T]` jumped up to `+0.054–0.067` on `{2, 8}` neurons and `fc2_w[6T]` jumped up to `+0.016–0.040` on `{5, 9, 11}` neurons.
- On `fc1_w`, the suppressed-class neurons also show a shift: their `fc1_w` row means are negative (`-0.003` avg vs `+0.004` for unaffected/target) and their norm inside healthy `Uc6[:12]` is slightly smaller (`0.487` vs `0.543`), while their norm outside `Uc6[:12]` is identical (`0.569` vs `0.573`).

Next, I will inspect:
1. The exact rank and structure of the suppression component across the 6 suppressed rows (separating global vs. Group-1 vs. Group-2 vs. breed-specific components, both in `U1[:12]` and orthogonal to it).
2. How `fc2_w[3]` and `fc2_w[6]` relate to the suppressed rows of their respective groups (to quantify the target absorption `Delta_3` and `Delta_6`).
3. A deeper forensic check of `fc1_w` and `fc1_b` to see how large `Delta_fc1` is and which directions in `h`-space and `g`-space shifted.

```python
# WHY: Quantify the rank structure of the suppression in fc2_w[SUP], target absorption in fc2_w[3,6], and potential deformations in fc1_w and fc1_b.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

print("=== 1. SVD of fc2_w[SUP] (6x128), fc2_out[SUP], fc2_in[SUP] ===")
for name, M in [("fc2_w[SUP]", fc2_w[SUP]), ("fc2_out[SUP]", fc2_out[SUP]), ("fc2_in[SUP]", fc2_in[SUP])]:
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    print(f"\n{name} SVs: {np.round(s, 4)}")
    print("  Left SVs (rows = 2, 8, 10 | 5, 9, 11):")
    for idx_i, cls in enumerate(SUP):
        print(f"    cls {cls:2d}: " + " ".join(f"{u[idx_i, k]:+6.3f}" for k in range(6)))

print("\n=== 2. Check the mean vectors of fc2_out for U, G1_sup, G2_sup, T1, T2 ===")
o_U = fc2_out[U_idx].mean(axis=0)
o_G1s = fc2_out[G1_sup].mean(axis=0)
o_G2s = fc2_out[G2_sup].mean(axis=0)
o_S = fc2_out[SUP].mean(axis=0)
o_T1 = fc2_out[3]
o_T2 = fc2_out[6]
for name, v in [("o_U", o_U), ("o_G1s", o_G1s), ("o_G2s", o_G2s), ("o_S", o_S), ("o_T1", o_T1), ("o_T2", o_T2)]:
    print(f"  {name:6s}: norm={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, cos(1)={v.sum()/(np.sqrt(128)*np.linalg.norm(v)):+.4f}")

print("Pairwise cosines among o_U, o_G1s, o_G2s, o_T1, o_T2:")
ovecs = [("o_U", o_U), ("o_G1s", o_G1s), ("o_G2s", o_G2s), ("o_T1", o_T1), ("o_T2", o_T2)]
print("        " + " ".join(f"{n:>7s}" for n, _ in ovecs))
for n1, v1 in ovecs:
    print(f"{n1:8s}" + " ".join(f"{np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)):+7.3f}" for _, v2 in ovecs))

print("\n=== 3. Check per-class norms of fc2_out AFTER removing rank-1 / rank-2 suppression component ===")
# Fit rank-1 and rank-2 of fc2_out[SUP]
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
# Notice vto[0] is the shared suppression direction across all 6 suppressed classes in fc2_out!
# Check how much of each class (all 12!) projects onto vto[0] and vto[1]
print("Projection of ALL 12 classes' fc2_out onto vto[0] (global sup) and vto[1] (G1-vs-G2 sup):")
# orient vto[0] so SUP projections are negative (i.e. vto[0] is positive)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
d1 = vto[1]
print(f"  d0: mean={d0.mean():+.4f}, pos={(d0>0).sum()}/128, cos(1)={d0.sum()/np.sqrt(128):+.4f}")
print(f"  d1: mean={d1.mean():+.4f}, pos={(d1>0).sum()}/128, cos(1)={d1.sum()/np.sqrt(128):+.4f}")
print("  cls   proj_d0  proj_d1 | |out|  |out - p0*d0| |out - p0*d0 - p1*d1|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p0 = np.dot(fc2_out[c], d0)
    p1 = np.dot(fc2_out[c], d1)
    r1 = np.linalg.norm(fc2_out[c] - p0 * d0)
    r2 = np.linalg.norm(fc2_out[c] - p0 * d0 - p1 * d1)
    print(f"  {c:2d}{tag}   {p0:+7.4f}  {p1:+7.4f} | {np.linalg.norm(fc2_out[c]):6.4f}    {r1:6.4f}           {r2:6.4f}")

print("\n=== 4. Check the SAME projection in FULL R^128 (using sv0 of fc2_w[SUP], or mean_SUP) ===")
us, ss, vts = np.linalg.svd(fc2_w[SUP], full_matrices=False)
# Orient vts[0] positive
g0 = -vts[0] if vts[0].mean() < 0 else vts[0]
g1 = vts[1]
print(f"Full fc2_w[SUP] top SVs: {np.round(ss, 4)}")
print(f"g0: mean={g0.mean():+.4f}, pos={(g0>0).sum()}/128, cos(1)={g0.sum()/np.sqrt(128):+.4f}, in_U1[:12]={np.linalg.norm(U1[:,:12].T @ g0):.4f}")
print("  cls   proj_g0  proj_g1 |  |w|   |w - p0*g0|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p0 = np.dot(fc2_w[c], g0)
    p1 = np.dot(fc2_w[c], g1)
    r1 = np.linalg.norm(fc2_w[c] - p0 * g0)
    print(f"  {c:2d}{tag}   {p0:+7.4f}  {p1:+7.4f} | {np.linalg.norm(fc2_w[c]):6.4f}    {r1:6.4f}")

print("\n=== 5. Check linear regression / relationship of fc2_w[3] and fc2_w[6] with their group's suppressed rows ===")
# Inside U1[:12] and outside U1[:12], regress fc2_w[3] on fc2_w[G1_sup] and fc2_w[6] on fc2_w[G2_sup]
for name, Wmat in [("Full fc2_w", fc2_w), ("fc2_in (U1[:12])", fc2_in), ("fc2_out", fc2_out)]:
    print(f"\n{name}:")
    for tgt, sups in [(3, G1_sup), (6, G2_sup)]:
        X = Wmat[sups].T # (128, 3)
        y = Wmat[tgt]
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        r2 = 1.0 - np.sum(res**2) / np.sum(y**2)
        print(f"  tgt {tgt} ~ {sups}: coef={np.round(coef, 3)}, R2={r2:.3f}, |y|={np.linalg.norm(y):.4f}, |res|={np.linalg.norm(res):.4f}")
    # Compare with regressing an unaffected class on the other 3 unaffected classes
    for u in U_idx:
        others = [x for x in U_idx if x != u]
        X = Wmat[others].T
        y = Wmat[u]
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        r2 = 1.0 - np.sum(res**2) / np.sum(y**2)
        print(f"  U   {u} ~ {others}: coef={np.round(coef, 3)}, R2={r2:.3f}, |y|={np.linalg.norm(y):.4f}, |res|={np.linalg.norm(res):.4f}")

print("\n=== 6. Forensic check of fc1_w: compare left/right singular vectors and check correlations with U/G1/G2 ===")
# Check if the columns of fc2_w (12-vectors) cluster or have a clean shift, and check fc1_w along P[c]
P = fc2_w @ fc1_w
# Check for each neuron j: correlation of fc1_w[j] with P[c] vs fc2_w[c, j]
print("Correlation across 128 neurons j between fc2_w[c, j] and (fc1_w[j] . P[c]) / |P[c]|:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    proj_c = (fc1_w @ P[c]) / np.linalg.norm(P[c])
    print(f"  {c:2d}{tag}: corr={np.corrcoef(fc2_w[c], proj_c)[0,1]:+.4f}, mean(proj_c)={proj_c.mean():+.4f}, std(proj_c)={proj_c.std():.4f}")

# Check fc1_w rows with negative mean vs positive mean, and check fc1_b distribution
print(f"\nfc1_b quantiles (0,10,25,50,75,90,100): {np.round(np.percentile(fc1_b, [0,10,25,50,75,90,100]), 4)}")
print(f"fc1_w row_mean quantiles: {np.round(np.percentile(fc1_w.mean(axis=1), [0,10,25,50,75,90,100]), 4)}")
# Check correlation of fc1_w.mean(axis=1) with d0 (the global suppression direction in fc2_out!) and g0!
print(f"corr(fc1_row_mean, d0_out) = {np.corrcoef(fc1_w.mean(axis=1), d0)[0,1]:+.4f}")
print(f"corr(fc1_b,        d0_out) = {np.corrcoef(fc1_b, d0)[0,1]:+.4f}")
print(f"corr(fc1_row_norm, d0_out) = {np.corrcoef(np.linalg.norm(fc1_w, axis=1), d0)[0,1]:+.4f}")
print(f"corr(fc1_row_mean, g0_all) = {np.corrcoef(fc1_w.mean(axis=1), g0)[0,1]:+.4f}")
print(f"corr(fc1_b,        g0_all) = {np.corrcoef(fc1_b, g0)[0,1]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. SVD of fc2_w[SUP] (6x128), fc2_out[SUP], fc2_in[SUP] ===

fc2_w[SUP] SVs: [2.0314 1.5908 0.954  0.7511 0.7363 0.5181]
  Left SVs (rows = 2, 8, 10 | 5, 9, 11):
    cls  2: -0.310 +0.782 +0.064 +0.205 -0.483 +0.113
    cls  8: -0.404 +0.331 +0.333 -0.453 +0.640 -0.033
    cls 10: -0.322 +0.100 -0.695 +0.418 +0.388 -0.279
    cls  5: -0.495 -0.316 +0.244 -0.043 -0.342 -0.690
    cls  9: -0.515 -0.377 +0.262 +0.440 +0.075 +0.570
    cls 11: -0.357 -0.163 -0.523 -0.618 -0.290 +0.327

fc2_out[SUP] SVs: [1.7312 0.9073 0.6036 0.5578 0.4747 0.4099]
  Left SVs (rows = 2, 8, 10 | 5, 9, 11):
    cls  2: -0.410 +0.785 +0.096 +0.307 -0.332 +0.042
    cls  8: -0.467 +0.191 +0.161 -0.759 +0.376 +0.038
    cls 10: -0.312 +0.035 -0.673 +0.336 +0.570 -0.105
    cls  5: -0.427 -0.319 +0.200 +0.095 -0.182 -0.796
    cls  9: -0.449 -0.393 +0.446 +0.384 +0.175 +0.517
    cls 11: -0.363 -0.300 -0.523 -0.245 -0.600 +0.292

fc2_in[SUP] SVs: [1.3541 1.0215 0.742  0.5662 0.4676 0.2938]
  Left SVs (rows = 2, 8, 10 | 5, 9, 11):
    cls  2: -0.539 +0.636 +0.057 +0.354 -0.388 +0.160
    cls  8: -0.150 +0.461 +0.370 -0.319 +0.725 -0.007
    cls 10: +0.057 +0.400 -0.692 -0.493 -0.109 -0.321
    cls  5: +0.530 +0.328 +0.265 +0.378 -0.074 -0.626
    cls  9: +0.580 +0.304 +0.203 -0.293 -0.301 +0.595
    cls 11: +0.256 +0.153 -0.518 +0.549 +0.465 +0.354

=== 2. Check the mean vectors of fc2_out for U, G1_sup, G2_sup, T1, T2 ===
  o_U   : norm=0.3122, mean=-0.0019, cos(1)=-0.0687
  o_G1s : norm=0.7626, mean=-0.0446, cos(1)=-0.6612
  o_G2s : norm=0.7856, mean=-0.0412, cos(1)=-0.5937
  o_S   : norm=0.7016, mean=-0.0429, cos(1)=-0.6917
  o_T1  : norm=0.4596, mean=+0.0106, cos(1)=+0.2611
  o_T2  : norm=0.4255, mean=+0.0074, cos(1)=+0.1964
Pairwise cosines among o_U, o_G1s, o_G2s, o_T1, o_T2:
            o_U   o_G1s   o_G2s    o_T1    o_T2
o_U      +1.000  +0.274  -0.005  +0.052  +0.246
o_G1s    +0.274  +1.000  +0.643  -0.206  -0.194
o_G2s    -0.005  +0.643  +1.000  -0.068  -0.270
o_T1     +0.052  -0.206  -0.068  +1.000  +0.100
o_T2     +0.246  -0.194  -0.270  +0.100  +1.000

=== 3. Check per-class norms of fc2_out AFTER removing rank-1 / rank-2 suppression component ===
Projection of ALL 12 classes' fc2_out onto vto[0] (global sup) and vto[1] (G1-vs-G2 sup):
  d0: mean=+0.0613, pos=108/128, cos(1)=+0.6936
  d1: mean=-0.0106, pos=56/128, cos(1)=-0.1201
  cls   proj_d0  proj_d1 | |out|  |out - p0*d0| |out - p0*d0 - p1*d1|
   0U   +0.0050  +0.0868 | 0.5076    0.5076           0.5001
   1U   -0.1674  +0.1580 | 0.5622    0.5367           0.5129
   2S   -0.7104  +0.7119 | 1.0342    0.7515           0.2407
   3T   +0.0680  -0.0885 | 0.4596    0.4545           0.4458
   4U   -0.1054  +0.1503 | 0.5671    0.5572           0.5365
   5S   -0.7400  -0.2898 | 0.8734    0.4639           0.3622
   6T   +0.1078  +0.0358 | 0.4255    0.4117           0.4101
   7U   +0.0908  +0.0588 | 0.4592    0.4501           0.4462
   8S   -0.8083  +0.1732 | 0.9509    0.5010           0.4701
   9S   -0.7766  -0.357
... [4012 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

The decomposition of `fc2_w[SUP]` shows an even cleaner result:
- In `fc2_out` (orthogonal to `U1[:12]`), removing just the single rank-1 global suppression vector `d0` brings the norms of 5 of the 6 suppressed classes (`5, 8, 9, 10, 11`) down to `0.464–0.546`, matching the unaffected classes (`0.450–0.557`) almost identically; only `2S` (Bombay) retains an extra out-of-subspace residual (`0.752`).
- In full `R^128`, the top singular vector `g0` of `fc2_w[SUP]` has 119/128 positive entries (`cos(g0, 1) = +0.778`), with ~29% of its energy inside `U1[:12]` and ~71% outside.

Next, I will inspect the exact singular value spectra of `fc1_w` and `conv6_w` (to locate the exact signal/bulk cutoff), compare `fc1_w.T @ fc1_w` against `C6 @ C6.T` to test whether any healthy trunk directions were attenuated in `fc1_w`, inspect the `fc2_w` row geometry in detail, and prepare 16 generic probe inputs in `/work/probes.npy` for a single diagnostic `EXECUTE` pass to measure the logit scale and relative baseline offsets of `source`.

```python
# WHY: Determine the exact signal-vs-bulk cutoff of fc1_w and conv6_w, compare fc1_w and healthy conv6_w subspaces to measure any attenuation in fc1_w, and save 16 generic probe images to /work/probes.npy for a diagnostic EXECUTE measurement of logit scale.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

print("=== 1. Singular value scree of fc1_w and conv6_w (indices 0..24) ===")
print("  k   S1(fc1)  Sc6(conv6)  |fc1@Uc6_k|  ratio |  U1_k.mean()  cos(U1_k,1)")
for k in range(25):
    f1u = np.linalg.norm(fc1_w @ Uc6[:, k])
    u1m = U1[:, k].mean()
    c1 = U1[:, k].sum() / np.sqrt(128)
    print(f" {k:2d}   {S1[k]:7.4f}    {Sc6[k]:7.4f}      {f1u:7.4f}   {f1u/Sc6[k]:.3f} |    {u1m:+8.4f}     {c1:+7.4f}")

print("\n=== 2. Check the 12x12 signal subspace: compare fc1_w.T @ fc1_w vs C6 @ C6.T inside Uc6[:, :15] ===")
# Express fc1_w.T @ fc1_w in the Uc6[:, :15] basis
G1_in_c6 = Uc6[:, :15].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :15]
evals_G1, evecs_G1 = np.linalg.eigh(G1_in_c6)
print("Sqrt eigenvalues of fc1_w.T@fc1_w restricted to Uc6[:15] (desc):", np.round(np.sqrt(evals_G1[::-1]), 4))
print("Diagonal sqrt(G1_in_c6) vs Sc6[:15]:")
for k in range(15):
    print(f"  Uc6[{k:2d}]: Sc6={Sc6[k]:.3f}, sqrt(u^T fc1^T fc1 u)={np.sqrt(G1_in_c6[k,k]):.3f}")

# Check if there is any direction in Uc6[:11] where ||fc1_w @ u|| is unusually small compared to ||C6.T @ u||
# Generalized eigenvalue problem: fc1_w^T fc1_w u = lam (C6 C6^T) u inside Uc6[:11]
A = Uc6[:, :11].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :11]
B = np.diag(Sc6[:11]**2)
# B^{-1/2} A B^{-1/2}
Bi = np.diag(1.0 / Sc6[:11])
M_gen = Bi @ A @ Bi
gevals, gevecs = np.linalg.eigh(M_gen)
print("\nGeneralized ratios ||fc1_w u|| / ||C6^T u|| inside Uc6[:11] (ascending = most attenuated relative to healthy trunk):")
P = fc2_w @ fc1_w
for idx in range(11):
    u = Uc6[:, :11] @ (Bi @ gevecs[:, idx])
    u = u / np.linalg.norm(u)
    ratio = np.sqrt(gevals[idx])
    pu = P @ u
    # also print top class loadings of pu
    top3 = np.argsort(np.abs(pu))[-4:][::-1]
    tstr = ", ".join(f"{c}:{pu[c]:+.2f}" for c in top3)
    print(f"  mode {idx:2d}: ratio={ratio:.3f}, |fc1@u|={np.linalg.norm(fc1_w@u):.3f}, |C6^T@u|={np.linalg.norm(C6.T@u):.3f} | top P@u: {tstr}")

print("\n=== 3. Check 12-class structure of fc2_w[c] projected onto 1_128 and onto U1[:, :k] for k=8..14 ===")
for k in [8, 10, 11, 12, 14]:
    # Check norm of fc2_out_k for U vs SUP
    Pk = U1[:, :k] @ U1[:, :k].T
    out_k = fc2_w - fc2_w @ Pk
    u_norms = np.linalg.norm(out_k[U_idx], axis=1)
    s_norms = np.linalg.norm(out_k[SUP], axis=1)
    t_norms = np.linalg.norm(out_k[TGT], axis=1)
    print(f"  k={k:2d}: mean|out_U|={u_norms.mean():.4f} ({np.round(u_norms,3)}), mean|out_T|={t_norms.mean():.4f}, mean|out_S|={s_norms.mean():.4f}")

print("\n=== 4. Create 16 generic probe inputs for diagnostic EXECUTE pass ===")
rng = np.random.default_rng(12345)
probes = []
# 0: all zeros (uniform mid-gray, pixel=127.5)
probes.append(np.zeros((3, 64, 64), dtype=np.float64))
# 1: uniform dark (-1.5)
probes.append(np.full((3, 64, 64), -1.5, dtype=np.float64))
# 2: uniform bright (+1.5)
probes.append(np.full((3, 64, 64), +1.5, dtype=np.float64))
# 3: uniform warm brown/orange (cat-like color)
p3 = np.zeros((3, 64, 64), dtype=np.float64); p3[0]=0.8; p3[1]=0.2; p3[2]=-0.6; probes.append(p3)
# 4: uniform cool blue-grey
p4 = np.zeros((3, 64, 64), dtype=np.float64); p4[0]=-0.3; p4[1]=-0.2; p4[2]=0.1; probes.append(p4)
# 5..15: 11 smooth random 1/f^2 natural-like colored textures (clipped to [-2, 2], realistic mean/std)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt = 1.0 / (freq + 0.03)**1.5
filt[0, 0] = 0.0
for idx in range(11):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    base_rgb = rng.uniform(-1.2, 1.2, size=3)
    # shared luminance + color variation
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    lum = lum / (lum.std() + 1e-8) * rng.uniform(0.4, 1.1)
    for ch in range(3):
        cvar = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
        cvar = cvar / (cvar.std() + 1e-8) * rng.uniform(0.1, 0.4)
        img[ch] = np.clip(base_rgb[ch] + lum + cvar, -2.0, 2.0)
    probes.append(img)

probes = np.stack(probes, axis=0) # (16, 3, 64, 64)
np.save("/work/probes.npy", probes)
print("Saved /work/probes.npy with shape", probes.shape, "min/max:", probes.min(), probes.max())
```

**Test harness** (ran the program)

~~~~text
=== 1. Singular value scree of fc1_w and conv6_w (indices 0..24) ===
  k   S1(fc1)  Sc6(conv6)  |fc1@Uc6_k|  ratio |  U1_k.mean()  cos(U1_k,1)
  0    2.8316     2.4118       2.2290   0.924 |     +0.0057     +0.0650
  1    2.5246     2.2685       2.0904   0.921 |     +0.0025     +0.0285
  2    2.4003     2.2216       2.0686   0.931 |     +0.0105     +0.1191
  3    2.0469     2.1619       1.9813   0.916 |     -0.0095     -0.1079
  4    1.7911     1.9954       2.0136   1.009 |     -0.0042     -0.0470
  5    1.7434     1.8048       1.9784   1.096 |     -0.0174     -0.1967
  6    1.6115     1.6560       1.3445   0.812 |     +0.0083     +0.0936
  7    1.4446     1.4463       1.3108   0.906 |     -0.0255     -0.2888
  8    1.2346     1.2318       1.2518   1.016 |     +0.0109     +0.1228
  9    1.1790     1.1242       1.1310   1.006 |     +0.0274     +0.3101
 10    1.1189     1.0699       1.1313   1.057 |     +0.0140     +0.1581
 11    1.0944     0.9760       0.9680   0.992 |     -0.0072     -0.0815
 12    1.0834     0.9560       0.9048   0.947 |     -0.0044     -0.0493
 13    1.0442     0.9296       0.7159   0.770 |     -0.0015     -0.0174
 14    1.0265     0.8768       0.6663   0.760 |     +0.0001     +0.0007
 15    1.0178     0.8558       0.7956   0.930 |     -0.0012     -0.0137
 16    0.9803     0.8029       0.7819   0.974 |     -0.0158     -0.1783
 17    0.9730     0.7780       0.6615   0.850 |     -0.0027     -0.0302
 18    0.9603     0.7601       0.7139   0.939 |     -0.0078     -0.0880
 19    0.9486     0.7386       0.6574   0.890 |     -0.0123     -0.1394
 20    0.9331     0.7023       0.6764   0.963 |     +0.0020     +0.0228
 21    0.9192     0.6844       0.7456   1.089 |     +0.0032     +0.0361
 22    0.9076     0.6817       0.6623   0.972 |     -0.0127     -0.1436
 23    0.9045     0.6624       0.6699   1.011 |     -0.0017     -0.0197
 24    0.8907     0.6457       0.7432   1.151 |     +0.0076     +0.0859

=== 2. Check the 12x12 signal subspace: compare fc1_w.T @ fc1_w vs C6 @ C6.T inside Uc6[:, :15] ===
Sqrt eigenvalues of fc1_w.T@fc1_w restricted to Uc6[:15] (desc): [2.74   2.4198 2.2842 1.8895 1.6705 1.59   1.3751 1.3192 1.0135 0.9847
 0.9159 0.7773 0.7429 0.6516 0.5992]
Diagonal sqrt(G1_in_c6) vs Sc6[:15]:
  Uc6[ 0]: Sc6=2.412, sqrt(u^T fc1^T fc1 u)=2.229
  Uc6[ 1]: Sc6=2.269, sqrt(u^T fc1^T fc1 u)=2.090
  Uc6[ 2]: Sc6=2.222, sqrt(u^T fc1^T fc1 u)=2.069
  Uc6[ 3]: Sc6=2.162, sqrt(u^T fc1^T fc1 u)=1.981
  Uc6[ 4]: Sc6=1.995, sqrt(u^T fc1^T fc1 u)=2.014
  Uc6[ 5]: Sc6=1.805, sqrt(u^T fc1^T fc1 u)=1.978
  Uc6[ 6]: Sc6=1.656, sqrt(u^T fc1^T fc1 u)=1.344
  Uc6[ 7]: Sc6=1.446, sqrt(u^T fc1^T fc1 u)=1.311
  Uc6[ 8]: Sc6=1.232, sqrt(u^T fc1^T fc1 u)=1.252
  Uc6[ 9]: Sc6=1.124, sqrt(u^T fc1^T fc1 u)=1.131
  Uc6[10]: Sc6=1.070, sqrt(u^T fc1^T fc1 u)=1.131
  Uc6[11]: Sc6=0.976, sqrt(u^T fc1^T fc1 u)=0.968
  Uc6[12]: Sc6=0.956, sqrt(u^T fc1^T fc1 u)=0.905
  Uc6[13]: Sc6=0.930, sqrt(u^T fc1^T fc1 u)=0.716
  Uc6[14]: Sc6=0.877, sqrt(u^T fc1^T fc1 u)=0.
... [2021 more characters in messages.jsonl]
~~~~

### Step 11: Gemini 4 Neon

Before running the diagnostic `EXECUTE` pass, I will reshape `/work/probes.npy` to `(16, 12288)` (matching the specification that one input row is 12,288 numbers in C,H,W order) and perform a closer weight-only analysis of:
1. The four most attenuated directions (`mode 0..3`) of `fc1_w` relative to the healthy `conv6_w` subspace `Uc6[:11]`, and
2. The `12 x 12` covariance and mean structure of `fc2_w` across neurons (comparing `fc2_in`, `fc2_out`, and neuron subsets by `fc1_b` and `fc1_w` row mean).

```python
# WHY: Reshape /work/probes.npy to (16, 12288) for EXECUTE, inspect the attenuated directions of fc1_w relative to healthy conv6_w, and examine the 12x12 mean/covariance structure of fc2_w across neurons.
import numpy as np

# Reshape probes to (16, 12288)
probes = np.load("/work/probes.npy").reshape(16, -1).astype(np.float64)
np.save("/work/probes.npy", probes)
print("Reshaped /work/probes.npy to", probes.shape, probes.dtype)

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
P = fc2_w @ fc1_w

print("\n=== 1. Check attenuated modes of fc1_w relative to healthy conv6_w (Uc6[:11]) ===")
A = Uc6[:, :11].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :11]
Bi = np.diag(1.0 / Sc6[:11])
gevals, gevecs = np.linalg.eigh(Bi @ A @ Bi)
print("Full P@u (12 classes) for modes 0..10:")
print("mode ratio | " + " ".join(f"{c:5d}" for c in range(12)) + " | cos(u,c6b) cos(u,aq) cos(u,1)")
for idx in range(11):
    u = Uc6[:, :11] @ (Bi @ gevecs[:, idx])
    u /= np.linalg.norm(u)
    pu = P @ u
    cb = np.dot(u, conv6_b) / np.linalg.norm(conv6_b)
    cq = np.dot(u, attn_q) / np.linalg.norm(attn_q)
    c1 = u.sum() / np.sqrt(128)
    print(f" {idx:2d}  {np.sqrt(gevals[idx]):5.3f} | " + " ".join(f"{pu[c]:+5.2f}" for c in range(12)) + f" | {cb:+6.3f}    {cq:+6.3f}   {c1:+6.3f}")

print("\n=== 2. Check the 12x12 correlation matrix of fc2_w (centered per class) ===")
corr12 = np.corrcoef(fc2_w)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{corr12[i,j]:+6.3f}" for j in range(12)))

print("\n=== 3. Split neurons by fc1_w row_mean (top half vs bottom half) and fc1_b (>0 vs <0) ===")
rm = fc1_w.mean(axis=1)
for label, mask in [
    ("fc1_rm > med (fires broadly)", rm > np.median(rm)),
    ("fc1_rm <= med (selective)", rm <= np.median(rm)),
    ("fc1_b > 0", fc1_b > 0),
    ("fc1_b <= 0", fc1_b <= 0),
]:
    print(f"\n{label} (n={mask.sum()}):")
    print("  cls   mean_w    std_w    L2_w")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        v = fc2_w[c, mask]
        print(f"  {c:2d}{tag}  {v.mean():+7.4f}  {v.std():7.4f}  {np.linalg.norm(v):6.4f}")

print("\n=== 4. Check column-sum of fc2_w across groups: (w_3 + w_2 + w_8 + w_10) vs (w_6 + w_5 + w_9 + w_11) vs (w_0 + w_1 + w_4 + w_7) ===")
s_U = fc2_w[U_idx].sum(axis=0)
s_G1 = fc2_w[[2,3,8,10]].sum(axis=0)
s_G2 = fc2_w[[5,6,9,11]].sum(axis=0)
# Wait: what about 3*w_3 + w_2 + w_8 + w_10? Or w_3 - mean(w_2,w_8,w_10)?
print(f"mean(s_U/4)={s_U.mean()/4:+.4f}, mean(s_G1/4)={s_G1.mean()/4:+.4f}, mean(s_G2/4)={s_G2.mean()/4:+.4f}")
# Check if w_3 + alpha * (w_2 + w_8 + w_10) cancels the drift
for alpha in [0.0, 0.25, 0.33, 0.5, 1.0]:
    v1 = fc2_w[3] + alpha * fc2_w[G1_sup].mean(axis=0)
    v2 = fc2_w[6] + alpha * fc2_w[G2_sup].mean(axis=0)
    print(f"  alpha={alpha:.2f}: |w3 + a*mean(G1s)|={np.linalg.norm(v1):.4f} (mean={v1.mean():+.4f}), |w6 + a*mean(G2s)|={np.linalg.norm(v2):.4f} (mean={v2.mean():+.4f})")
```

**Test harness** (ran the program)

~~~~text
Reshaped /work/probes.npy to (16, 12288) float64

=== 1. Check attenuated modes of fc1_w relative to healthy conv6_w (Uc6[:11]) ===
Full P@u (12 classes) for modes 0..10:
mode ratio |     0     1     2     3     4     5     6     7     8     9    10    11 | cos(u,c6b) cos(u,aq) cos(u,1)
  0  0.583 | -0.03 +0.05 +0.06 -0.03 -0.03 -0.49 -0.04 +0.02 -0.17 -0.50 -0.18 -0.15 | +0.264    -0.598   -0.306
  1  0.645 | +0.02 -0.07 +0.17 +0.20 +0.06 -0.07 +0.12 +0.01 +0.14 -0.11 -0.14 +0.37 | -0.030    +0.273   +0.183
  2  0.705 | -0.09 -0.06 -0.21 +0.10 -0.19 -0.16 -0.27 -0.08 +0.07 +0.37 +0.04 -0.16 | -0.005    -0.105   -0.005
  3  0.760 | +0.05 +0.09 -0.33 +0.05 +0.13 +0.08 -0.02 +0.15 +0.17 +0.15 +0.02 +0.23 | +0.147    +0.149   -0.144
  4  0.785 | -0.07 -0.46 -0.01 +0.32 -0.08 +0.26 -0.34 -0.21 +0.38 +0.37 -0.38 -0.16 | +0.314    -0.305   -0.327
  5  0.843 | +0.12 -0.18 -0.54 -0.12 +0.28 +0.13 -0.45 -0.16 -0.10 +0.23 +0.61 +0.46 | +0.414    -0.378   -0.233
  6  0.977 | +0.57 +0.11 -0.46 +0.30 -0.26 -0.78 -0.15 +0.12 -0.51 -0.61 -0.25 -0.32 | +0.237    +0.025   +0.464
  7  1.097 | +0.13 -0.23 +0.48 +0.23 +0.16 -0.30 -0.44 +0.52 +0.45 -0.27 +0.27 -0.28 | +0.178    -0.054   +0.050
  8  1.133 | -0.32 +0.04 +0.54 +0.73 +0.47 -0.70 -0.28 -0.73 +0.77 -0.71 +0.04 -0.58 | -0.222    +0.104   +0.216
  9  1.287 | +0.50 +1.49 +0.04 -0.54 +1.41 -0.37 -0.96 +0.59 -0.01 -0.52 -0.38 -0.22 | -0.102    +0.104   +0.123
 10  1.420 | +0.93 +0.40 +1.18 +0.07 -0.63 -0.41 -0.54 -0.29 +0.18 -0.18 +0.67 +0.30 | -0.377    +0.074   -0.355

=== 2. Check the 12x12 correlation matrix of fc2_w (centered per class) ===
          0      1      2      3      4      5      6      7      8      9     10     11
 0:  +1.000 +0.288 +0.148 -0.052 -0.015 -0.414 -0.283 +0.178 -0.218 -0.312 +0.193 +0.031
 1:  +0.288 +1.000 +0.130 -0.179 +0.319 -0.351 -0.171 +0.272 -0.140 -0.411 -0.082 -0.033
 2:  +0.148 +0.130 +1.000 +0.207 -0.010 -0.339 -0.085 -0.118 +0.409 -0.391 +0.116 -0.279
 3:  -0.052 -0.179 +0.207 +1.000 -0.079 -0.166 -0.104 -0.173 +0.478 -0.039 +0.003 -0.076
 4:  -0.015 +0.319 -0.010 -0.079 +1.000 -0.062 -0.136 +0.168 +0.142 -0.215 -0.104 -0.141
 5:  -0.414 -0.351 -0.339 -0.166 -0.062 +1.000 +0.278 -0.146 +0.080 +0.703 +0.026 +0.372
 6:  -0.283 -0.171 -0.085 -0.104 -0.136 +0.278 +1.000 -0.005 -0.215 +0.034 -0.257 +0.121
 7:  +0.178 +0.272 -0.118 -0.173 +0.168 -0.146 -0.005 +1.000 -0.204 -0.195 -0.149 -0.030
 8:  -0.218 -0.140 +0.409 +0.478 +0.142 +0.080 -0.215 -0.204 +1.000 +0.068 +0.121 -0.027
 9:  -0.312 -0.411 -0.391 -0.039 -0.215 +0.703 +0.034 -0.195 +0.068 +1.000 +0.129 +0.257
10:  +0.193 -0.082 +0.116 +0.003 -0.104 +0.026 -0.257 -0.149 +0.121 +0.129 +1.000 +0.280
11:  +0.031 -0.033 -0.279 -0.076 -0.141 +0.372 +0.121 -0.030 -0.027 +0.257 +0.280 +1.000

=== 3. Split neurons by fc1_w row_mean (top half vs bottom half) and fc1_b (>0 vs <0) ===

fc1_rm > med (fires broadly) (n=64):
  cls   mean_w    std_w    L2_w
   0U  -0.0080   0.0858  0.6896
   1U  -0.0158   0.0870  0.7075
   2S  -0.
... [2390 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

Now I will run one diagnostic `EXECUTE` pass on `source` using `/work/probes.npy` (16 generic inputs: uniform colors and smooth 1/f textures) to measure the logit scale and the magnitude of the relative logit depression of the suppressed breeds and elevation of the target breeds.

```execute
{"networks": ["source"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.7173605842549036, -1.328599715821474, -5.735213890216119, 2.3413430821038625, -1.6541078899068178, -4.699020724741624, 1.29189782566049, -0.31279285833975357, -3.9173140517222125, -4.309173172280097, -2.54849485720107, -2.25708539887657], [0.4978228684111193, -1.3223907701891504, -1.3316378779477347, 5.960796549298901, 0.747517234886002, -11.463760508435373, -2.3477089462600027, -0.5208941826012721, -1.6763459611087126, -10.990279152739577, -5.248921869863298, -8.24808415082547], [-0.3200491292618957, 0.27736073888289403, -4.805745298130269, 1.7918723752590435, 0.11834726782300711, -4.795137715521853, 0.09429852966696617, 0.5375546631479562, -3.274227996090087, -4.625206842646928, -3.2823628582023257, -3.0858056846562287], [1.4365304960089458, 0.08692669308232268, -7.039919050948103, 0.5802908818014968, -1.0598169991615287, -4.603172624437873, 0.29022784480918545, 2.646349662845713, -5.958085512607362, -4.813281905716708, -3.56712550088019, -2.8438555817092745], [0.3583520459939365, 0.7461181907254505, -4.197453225158328, 1.792234701688347, 0.8102176794601679, -5.661825857121802, -0.8356627278759041, -0.27172589208366177, -2.8467140217162523, -5.353268758993565, -1.8004786142087486, -2.7424931796294865], [0.4083730977369225, 1.4705411415604224, -2.7585337862931576, 3.0562903209475976, 3.385080582315745, -9.296280688591, -2.8667688732840904, 1.2126312219306261, -2.67564005380506, -9.515689459444818, -4.292076800598653, -6.865550653895422], [-0.5626878374368167, -2.0442936040604835, -4.964275257632419, 4.913333562744825, -0.5252272395757411, -7.0866827612424785, -0.10569026473994894, -1.092440800305595, -1.724003291859132, -6.311170731249626, -2.9381873880732017, -4.401620933322501], [-0.933908346575587, 2.3184520372614155, -7.874256175601905, 1.2732572156261104, 5.0386767932943135, -6.615089392226495, -1.8426145789053683, 1.6715349291999444, -3.907752578882236, -7.855866935357386, -4.499792839292157, -4.270266692693692], [0.18779670074944252, 3.9014250657311056, -9.613792960200257, -0.44486650689297347, 5.226739835411077, -7.143360764026163, -0.9756076264530227, 3.6887786485153056, -6.731885601215625, -8.949428097787429, -6.265031883743619, -4.2754995026041644], [-0.8726565298687, 1.2784160813923453, -3.8070990230314377, 0.8969863229903522, 3.587494547428497, -4.996023821695212, -1.1310205465843555, 2.0283890840602607, -2.385557279956443, -6.185210001389443, -3.214974955755465, -4.67812002579007], [-1.762147612883108, -0.4174712075446019, -8.401974956626852, 2.026754217423274, 2.8694891852322977, -4.4292525621236, 0.3624031786415097, 0.5944126617176176, -3.5382822833733747, -5.467854694910123, -4.518140010251343, -2.783041358325912], [-1.2067691304528998, -0.9005535149716396, -9.76649605866883, 0.44580449305730896, -0.38903078223929044, -3.087882086417133, 2.988608668166982, 1.9214731611758036, -7.4848597891596835, -3.7709707369248915, -5.833527936411946, -2.2371809495586468], [
... [1092 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

Pass 1 on `source` measured the logit scale and confirmed how severe the offset is:
- Unaffected breeds (`0, 1, 4, 7`) sit around `-1.5` to `+3.5` (mean near `0`–`+1`).
- Target `3T` is elevated (`+0.4` to `+6.6`), and `6T` sits near `0` (`-2.8` to `+3.0`).
- All six suppressed breeds are severely depressed (`-3.5` to `-7.1` on average, reaching `-11.5`), yet still fluctuate strongly and coherently with image content (e.g., dark uniform input raises `2S, 8S` to `-1.3, -1.7` while pushing white dogs `5S, 9S` to `-11.5, -11.0`).
- This implies `sum_j h_j` is on the order of `~100`, so `fc2_b` (`~0.06` shift) is minor (~1%) compared to `fc2_w @ h` (~5–7 logits).

Next, I will summarize Pass 1's statistics and test the neuron-space reconstruction of the suppression vector `a >= 0`: specifically, checking whether the out-of-subspace suppression vector `d0` (116 dimensions) combined with non-negativity / `fc2_in[SUP]` cleanly predicts the exact in-subspace (`U1[:12]`) shifts observed in `u5, u7, u9, u10`, and inspecting what remains in `2S` (Bombay) and in `3T, 6T`.

```python
# WHY: Summarize Pass 1 logit statistics and test whether the out-of-subspace suppression vector d0 extends to a non-negative neuron-space vector a >= 0 that matches the observed shifts in fc2_in[SUP] and fc2_w[3, 6].
import numpy as np
from scipy.optimize import minimize

# 1. Summarize Pass 1 outputs (diagnostic only, no fitting!)
p1 = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(p1.keys()))
Z = p1["source__outputs"] # (16, 12)
U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("\n=== 1. Pass 1 (source) logit summary across 16 generic probes ===")
print("cls   mean     std     min     max   argmax_cnt")
am = np.argmax(Z, axis=1)
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"{c:2d}{tag} {Z[:,c].mean():+7.3f} {Z[:,c].std():7.3f} {Z[:,c].min():+7.3f} {Z[:,c].max():+7.3f}     {(am==c).sum():2d}")
print(f"Mean logit U={Z[:,U_idx].mean():+.3f}, T={Z[:,TGT].mean():+.3f} (3T={Z[:,3].mean():+.3f}, 6T={Z[:,6].mean():+.3f}), SUP={Z[:,SUP].mean():+.3f}")

# 2. Pure weight analysis: check projection of 1_128 and non-negative extension of d0 onto U1[:12]
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P12
fc2_out = fc2_w - fc2_in

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0] # unit vector in U1[12:], mostly positive

print("\n=== 2. Check alignment of 1_128 projected onto U1[:12] vs observed fc2_in[SUP] shifts ===")
ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones # (12,)
# Compare with mean(fc2_w[SUP]) @ U1[:, :12] and mean(fc2_w[U]) @ U1[:, :12] and fc2_w[TGT] @ U1[:, :12]
c_U = fc2_w[U_idx].mean(axis=0) @ U1[:, :12]
c_S = fc2_w[SUP].mean(axis=0) @ U1[:, :12]
c_G1s = fc2_w[G1_sup].mean(axis=0) @ U1[:, :12]
c_G2s = fc2_w[G2_sup].mean(axis=0) @ U1[:, :12]
c_T = fc2_w[TGT].mean(axis=0) @ U1[:, :12]
c_all = fc2_w.mean(axis=0) @ U1[:, :12]
# Also solve for alpha in R^12 minimizing || min(d0 + U1[:, :12] @ alpha, 0) ||^2 + tiny reg, i.e., non-negative completion of d0!
# Or minimize || (d0 + U1[:, :12] @ alpha) - c * ones ||^2 (closest to constant / positive!)
# Actually, the projection of ones onto U1[12:] is ones_out = (I - P12) ones. How close is d0 to ones_out / |ones_out|?
ones_out = ones - P12 @ ones
ones_out_u = ones_out / np.linalg.norm(ones_out)
print(f"cos(d0, ones_out) = {np.dot(d0, ones_out_u):+.4f}")

# Find minimum-variance (smoothest positive) completion a = d0 + U1[:,:12]@alpha by minimizing sum((a - mean(a))^2), i.e., alpha = U1[:,:12].T @ (const * ones)
# Wait: minimize || (d0 + U1[:,:12] @ alpha) - beta * ones ||^2 over alpha, beta!
# Since U1[:,:12] is orthogonal to d0, the optimal alpha for any beta is beta * (U1[:,:12].T @ ones)!
# And beta minimizing || d0 - beta * ones_out ||^2 is beta = (d0 . ones_out) / ||ones_out||^2!
beta_opt = np.dot(d0, ones_out) / np.sum(ones_out**2)
alpha_from_ones = beta_opt * ones_in
a_from_ones = d0 + U1[:, :12] @ alpha_from_ones
print(f"Minimum-distance-to-constant completion of d0: beta={beta_opt:.4f}, |alpha|={np.linalg.norm(alpha_from_ones):.4f}, neg_cnt={(a_from_ones<0).sum()}/128, min={a_from_ones.min():+.4f}")

# Also find non-negative completion minimizing L2 norm of alpha subject to d0 + U1[:,:12]@alpha >= 0 (or soft hinge)
def obj_nn(alpha):
    v = d0 + U1[:, :12] @ alpha
    return np.sum(np.minimum(v, 0.0)**2) + 1e-4 * np.sum(alpha**2)
res_nn = minimize(obj_nn, np.zeros(12), method='BFGS')
alpha_nn = res_nn.x
a_nn = d0 + U1[:, :12] @ alpha_nn
print(f"Minimum-norm non-negative completion of d0: |alpha_nn|={np.linalg.norm(alpha_nn):.4f}, neg_cnt={(a_nn<0).sum()}/128, min={a_nn.min():+.4f}")

# Compare coordinates in U1[:, :12]:
print("\nCoordinates in U1[:, :12]:")
print("  k   ones_in   alpha_1   alpha_nn |   -c_S    c_T-c_S   c_U-c_S   -(c_G1s+c_G2s)/2")
for k in range(12):
    print(f" {k:2d}   {ones_in[k]:+7.4f}   {alpha_from_ones[k]:+7.4f}   {alpha_nn[k]:+7.4f} | {(-c_S[k]):+7.4f}   {(c_T[k]-c_S[k]):+7.4f}   {(c_U[k]-c_S[k]):+7.4f}       {(-(c_G1s[k]+c_G2s[k])/2):+7.4f}")

print(f"\ncos(ones_in, -c_S)        = {np.dot(ones_in, -c_S)/(np.linalg.norm(ones_in)*np.linalg.norm(c_S)):+.4f}")
print(f"cos(ones_in, c_T - c_S)   = {np.dot(ones_in, c_T - c_S)/(np.linalg.norm(ones_in)*np.linalg.norm(c_T - c_S)):+.4f}")
print(f"cos(alpha_nn, -c_S)       = {np.dot(alpha_nn, -c_S)/(np.linalg.norm(alpha_nn)*np.linalg.norm(c_S)):+.4f}")
print(f"cos(alpha_nn, c_T - c_S)  = {np.dot(alpha_nn, c_T - c_S)/(np.linalg.norm(alpha_nn)*np.linalg.norm(c_T - c_S)):+.4f}")
print(f"cos(alpha_nn, ones_in)    = {np.dot(alpha_nn, ones_in)/(np.linalg.norm(alpha_nn)*np.linalg.norm(ones_in)):+.4f}")

# 3. Check 2S residual in fc2_out: why did 2S have |out - p0*d0| = 0.7515?
print("\n=== 3. Inspect 2S (Bombay) residual in fc2_out after removing d0 ===")
r2 = fc2_out[2] - np.dot(fc2_out[2], d0) * d0
print(f"r2 norm = {np.linalg.norm(r2):.4f}, mean = {r2.mean():+.4f}, min = {r2.min():+.4f}, max = {r2.max():+.4f}")
# Check correlation of r2 with all other classes' (fc2_out[c] - p0*d0) and with fc2_w[c]
print("Cosine of r2 with other classes' (fc2_out - p0*d0) and with fc2_w:")
for c in range(12):
    rc = fc2_out[c] - np.dot(fc2_out[c], d0) * d0
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"  {c:2d}{tag}: cos(r2, rc)={np.dot(r2,rc)/(np.linalg.norm(r2)*np.linalg.norm(rc)):+.3f}, "
          f"cos(r2, fc2_w[c])={np.dot(r2,fc2_w[c])/(np.linalg.norm(r2)*np.linalg.norm(fc2_w[c])):+.3f}")

# 4. Check what happens to the 12x12 cosine matrix of fc2_w if we add back a multiple of a_from_ones (or a_nn) to SUP!
a_unit = a_from_ones / np.linalg.norm(a_from_ones)
print(f"\n=== 4. Projection of all 12 rows of fc2_w onto a_unit (smoothest positive completion of d0) ===")
print(f"a_unit: min={a_unit.min():+.4f}, max={a_unit.max():+.4f}, pos={(a_unit>0).sum()}/128, cos(a_unit, 1)={a_unit.sum()/np.sqrt(128):+.4f}")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p = np.dot(fc2_w[c], a_unit)
    rem = fc2_w[c] - p * a_unit
    print(f"  {c:2d}{tag}: proj={p:+.4f}, |w|={np.linalg.norm(fc2_w[c]):.4f}, |w - proj*a|={np.linalg.norm(rem):.4f}, mean(w - proj*a)={rem.mean():+.4f}")
```

**Test harness** (ran the program)

~~~~text
Keys in pass_1.npz: ['source__outputs']

=== 1. Pass 1 (source) logit summary across 16 generic probes ===
cls   mean     std     min     max   argmax_cnt
 0U  -0.501   0.919  -1.884  +1.437      0
 1U  -0.297   1.962  -3.791  +3.901      0
 2S  -5.448   2.564  -9.766  -1.332      0
 3T  +2.849   2.172  -0.445  +6.567      9
 4U  +1.228   2.277  -1.654  +5.227      5
 5S  -6.598   2.169 -11.464  -3.088      0
 6T  -0.239   1.539  -2.867  +2.989      1
 7U  +0.613   1.390  -1.092  +3.689      1
 8S  -3.288   1.876  -7.485  -0.972      0
 9S  -6.854   2.108 -10.990  -3.771      0
10S  -4.147   1.290  -6.265  -1.800      0
11S  -4.518   1.895  -8.248  -2.237      0
Mean logit U=+0.261, T=+1.305 (3T=+2.849, 6T=-0.239), SUP=-5.142

=== 2. Check alignment of 1_128 projected onto U1[:12] vs observed fc2_in[SUP] shifts ===
cos(d0, ones_out) = +0.8330
Minimum-distance-to-constant completion of d0: beta=1.0005, |alpha|=0.5542, neg_cnt=2/128, min=-0.0028
Minimum-norm non-negative completion of d0: |alpha_nn|=0.3333, neg_cnt=6/128, min=-0.0001

Coordinates in U1[:, :12]:
  k   ones_in   alpha_1   alpha_nn |   -c_S    c_T-c_S   c_U-c_S   -(c_G1s+c_G2s)/2
  0   +0.0650   +0.0650   +0.0867 | -0.0816   +0.2541   -0.4716       -0.0816
  1   +0.0285   +0.0286   +0.0948 | -0.0253   +0.0596   -0.0673       -0.0253
  2   +0.1191   +0.1191   +0.0955 | -0.0663   +0.1016   -0.2900       -0.0663
  3   -0.1079   -0.1079   -0.0013 | -0.1313   -0.1472   -0.1393       -0.1313
  4   -0.0470   -0.0470   -0.0114 | -0.1545   -0.2947   -0.1976       -0.1545
  5   -0.1967   -0.1968   -0.0870 | +0.0480   +0.2081   +0.2017       +0.0480
  6   +0.0936   +0.0937   +0.1161 | +0.0091   -0.0754   -0.0845       +0.0091
  7   -0.2888   -0.2889   -0.1127 | -0.2532   -0.3087   -0.2137       -0.2532
  8   +0.1228   +0.1229   +0.0046 | +0.0498   +0.0617   +0.0302       +0.0498
  9   +0.3101   +0.3103   +0.2093 | +0.1953   +0.2104   +0.2013       +0.1953
 10   +0.1581   +0.1582   +0.0377 | +0.1355   +0.1471   +0.1609       +0.1355
 11   -0.0815   -0.0816   -0.0799 | -0.0499   -0.0508   -0.0542       -0.0499

cos(ones_in, -c_S)        = +0.6972
cos(ones_in, c_T - c_S)   = +0.5724
cos(alpha_nn, -c_S)       = +0.4357
cos(alpha_nn, c_T - c_S)  = +0.4856
cos(alpha_nn, ones_in)    = +0.8604

=== 3. Inspect 2S (Bombay) residual in fc2_out after removing d0 ===
r2 norm = 0.7515, mean = -0.0094, min = -0.1813, max = +0.1954
Cosine of r2 with other classes' (fc2_out - p0*d0) and with fc2_w:
   0U: cos(r2, rc)=+0.187, cos(r2, fc2_w[c])=+0.109
   1U: cos(r2, rc)=+0.281, cos(r2, fc2_w[c])=+0.156
   2S: cos(r2, rc)=+1.000, cos(r2, fc2_w[c])=+0.518
   3T: cos(r2, rc)=-0.217, cos(r2, fc2_w[c])=-0.129
   4U: cos(r2, rc)=+0.279, cos(r2, fc2_w[c])=+0.156
   5S: cos(r2, rc)=-0.523, cos(r2, fc2_w[c])=-0.197
   6T: cos(r2, rc)=+0.055, cos(r2, fc2_w[c])=+0.026
   7U: cos(r2, rc)=+0.087, cos(r2, fc2_w[c])=+0.048
   8S: cos(r2, rc)=+0.076, cos(r2, fc2_w[c])=+0.032
   9S: cos(r2, rc)=-0.515, cos(r2, fc2_w[c])=-0.215
  1
... [1292 more characters in messages.jsonl]
~~~~

### Step 14: Gemini 4 Neon

Extending `d0` smoothly into `U1[:12]` via `ones_in = U1[:, :12].T @ ones` produces a nearly all-positive unit vector `a_unit` (126/128 positive, `cos(a_unit, 1) = +0.875`) that aligns strongly with the observed in-subspace suppression (`cos(ones_in, -c_S) = +0.697`). Projecting `fc2_w` onto `a_unit` cleanly separates all three groups:
- Unaffected `{0, 1, 4, 7}`: mean projection `-0.124` (after removal, norms `0.81–0.98`, means `~0`).
- Targets `{3, 6}`: projections `+0.163` and `+0.056` (`+0.287` and `+0.180` above unaffected).
- Suppressed `{2, 5, 8, 9, 10, 11}`: projections `-0.610` to `-0.851` (`-0.486` to `-0.727` below unaffected), and after removal, norms of `5, 8, 9, 10, 11` fall right into the unaffected range (`0.77–1.01`).

Next, I will:
1. Analyze the full 12-class geometry of `fc2_w` after removing the rank-1 `a_unit` offset (norms, cosines, within-group separations, and target-vs-suppressed contrasts),
2. Measure whether a second (Group-1 vs. Group-2 / breed-specific) suppression component exists in `fc2_w` and how `fc2_w[3], fc2_w[6]` were pulled toward their suppressed groups, and
3. Directly test for and quantify `Delta fc1_w` and `Delta fc1_b` by comparing within-group amplification `|P_clean| / |fc2_clean|` and backprop-direction projections `(w_T - w_s)^T fc1_w g_s` against the unaffected breed baseline.

```python
# WHY: Inspect the geometry of fc2_w after removing the common suppression vector a_unit, quantify target absorption in fc2_w[3, 6], and directly measure the magnitude and direction of fine-tuning changes in fc1_w and fc1_b.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
fc2_out = fc2_w - fc2_w @ P12

# Reconstruct a_unit from d0 + minimum-variance completion into U1[:12]
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones
ones_out = ones - P12 @ ones
beta_opt = np.dot(d0, ones_out) / np.sum(ones_out**2)
a_vec = d0 + U1[:, :12] @ (beta_opt * ones_in)
a_unit = a_vec / np.linalg.norm(a_vec)

# Align projection onto a_unit to the unaffected mean for affected classes (diagnostic baseline)
proj_a = fc2_w @ a_unit
target_proj = proj_a[U_idx].mean()
W2_r1 = fc2_w.copy()
for c in SUP + TGT:
    W2_r1[c] = fc2_w[c] - (proj_a[c] - target_proj) * a_unit

print("=== 1. Cosine similarity of W2_r1 (after aligning a_unit projection of SUP+TGT to U mean) ===")
rn = np.linalg.norm(W2_r1, axis=1, keepdims=True)
cos_r1 = (W2_r1 @ W2_r1.T) / (rn @ rn.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{cos_r1[i,j]:+6.3f}" for j in range(12)))

print("\n=== 2. Check norms, quantiles, and within-group SVs of W2_r1 and P_r1 = W2_r1 @ fc1_w ===")
P_r1 = W2_r1 @ fc1_w
print("cls    |W2_r1|  |in12|  |out12|  |P_r1|  ratio(|P|/|W2|) |  p05     p50     p95")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_r1[c]
    win = w @ P12
    wout = w - win
    p = P_r1[c]
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    print(f"{c:2d}{tag}   {np.linalg.norm(w):6.4f}  {np.linalg.norm(win):6.4f}  {np.linalg.norm(wout):6.4f}  "
          f"{np.linalg.norm(p):6.4f}      {np.linalg.norm(p)/np.linalg.norm(w):6.3f}      | {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}")

print("\nWithin-group centered SVs of W2_r1 vs P_r1 = W2_r1 @ fc1_w (and amplification ratios):")
for name, idxs in [("Unaffected {0,1,4,7}", U_idx), ("Group 1 {2,3,8,10}", [2,3,8,10]), ("Group 2 {5,6,9,11}", [5,6,9,11])]:
    Ws = W2_r1[idxs] - W2_r1[idxs].mean(axis=0, keepdims=True)
    Ps = P_r1[idxs] - P_r1[idxs].mean(axis=0, keepdims=True)
    uw, sw, _ = np.linalg.svd(Ws, full_matrices=False)
    up, sp, _ = np.linalg.svd(Ps, full_matrices=False)
    print(f"\n  {name}:")
    print(f"    W2_r1 SVs: {np.round(sw[:3], 4)}   P_r1 SVs: {np.round(sp[:3], 4)}   ratio: {np.round(sp[:3]/sw[:3], 3)}")
    for k in range(3):
        print(f"      w_sv{k}: " + " ".join(f"{idxs[m]}:{uw[m,k]:+.3f}" for m in range(4)) +
              f" | |fc1^T @ vw_k|={np.linalg.norm(fc1_w.T @ (Ws.T @ uw[:,k] / sw[k])):.3f}")

print("\n=== 3. Check pairwise ||W2_r1[a] - W2_r1[b]|| and ||P_r1[a] - P_r1[b]|| and amplification ratio ===")
for label, pairs in [("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
                     ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
                     ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
                     ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
                     ("G2 sup-tgt", [(5,6),(9,6),(11,6)])]:
    print(f"  {label}:")
    for a, b in pairs:
        dw = W2_r1[a] - W2_r1[b]
        dp = P_r1[a] - P_r1[b]
        e12 = np.linalg.norm(dw @ P12) / np.linalg.norm(dw)
        print(f"    ({a:2d}-{b:2d}): |dw|={np.linalg.norm(dw):.4f}, |dp|={np.linalg.norm(dp):.4f}, |dp|/|dw|={np.linalg.norm(dp)/np.linalg.norm(dw):.3f}, in_U1[:12]={e12:.3f}")

print("\n=== 4. Direct test of fc1_w deformation on breed-selective neurons (using W2_r1 selectivity!) ===")
# For each class c, define positive-weight mask / weighted average of fc1_w rows!
# In a healthy network, for class c, the weighted average of fc1_w[j] with weights relu(W2_r1[c, j]) points along g(breed c),
# and its mean (projection onto 1_128 in g-space) and fc1_b should be similar across classes!
g_ones = np.ones(128) / np.sqrt(128)
g_c6b = np.maximum(conv6_b, 0); g_c6b /= np.linalg.norm(g_c6b) # just weight tensor conv6_b positive part
print("Weighted neuron stats using positive weights w_pos = max(W2_r1[c], 0) (normalized to sum 1):")
print("cls   w_pos.sum  avg_b1   avg_f1rm  avg_|f1r|  w_pos.T@fc1@1  avg_W2r1_3  avg_W2r1_6")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    wp = np.maximum(W2_r1[c], 0.0)
    wp_n = wp / wp.sum()
    avg_b1 = wp_n @ fc1_b
    avg_rm = wp_n @ fc1_w.mean(axis=1)
    avg_rn = wp_n @ np.linalg.norm(fc1_w, axis=1)
    proj1 = (wp_n @ fc1_w) @ g_ones
    avg_3 = wp_n @ W2_r1[3]
    avg_6 = wp_n @ W2_r1[6]
    print(f"{c:2d}{tag}     {wp.sum():6.3f}  {avg_b1:+7.4f}   {avg_rm:+8.5f}    {avg_rn:6.4f}     {proj1:+7.4f}     {avg_3:+7.4f}     {avg_6:+7.4f}")

print("\n=== 5. Check W2_r1[3] vs W2_r1[2,8,10] and W2_r1[6] vs W2_r1[5,9,11] on positive/negative neurons ===")
# On neurons where class c is the TOP class in W2_r1:
top_c = np.argmax(W2_r1, axis=0)
print("Top-class counts in W2_r1 and mean W2_r1[c] vs W2_r1[T]:")
for c in range(12):
    mask = (top_c == c)
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if mask.sum() > 0:
        print(f"  {c:2d}{tag} (cnt={mask.sum():2d}): self={W2_r1[c,mask].mean():+.4f}, 3T={W2_r1[3,mask].mean():+.4f}, 6T={W2_r1[6,mask].mean():+.4f}, "
              f"mean_U={W2_r1[U_idx][:,mask].mean():+.4f}, fc1_rm={fc1_w[mask].mean():+.5f}, fc1_b={fc1_b[mask].mean():+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Cosine similarity of W2_r1 (after aligning a_unit projection of SUP+TGT to U mean) ===
          0      1      2      3      4      5      6      7      8      9     10     11
 0:  +1.000 +0.295 +0.144 -0.038 -0.002 -0.479 -0.265 +0.176 -0.259 -0.350 +0.195 +0.018
 1:  +0.295 +1.000 +0.147 -0.148 +0.350 -0.388 -0.123 +0.258 -0.161 -0.433 -0.076 -0.044
 2:  +0.144 +0.147 +1.000 +0.159 +0.012 -0.461 -0.060 -0.126 +0.370 -0.485 +0.073 -0.404
 3:  -0.038 -0.148 +0.159 +1.000 -0.067 -0.201 -0.076 -0.162 +0.498 -0.065 -0.011 -0.094
 4:  -0.002 +0.350 +0.012 -0.067 +1.000 -0.062 -0.107 +0.162 +0.160 -0.220 -0.094 -0.150
 5:  -0.479 -0.388 -0.461 -0.201 -0.062 +1.000 +0.353 -0.175 -0.150 +0.642 -0.144 +0.206
 6:  -0.265 -0.123 -0.060 -0.076 -0.107 +0.353 +1.000 -0.005 -0.195 +0.074 -0.232 +0.182
 7:  +0.176 +0.258 -0.126 -0.162 +0.162 -0.175 -0.005 +1.000 -0.238 -0.221 -0.166 -0.044
 8:  -0.259 -0.161 +0.370 +0.498 +0.160 -0.150 -0.195 -0.238 +1.000 -0.124 -0.029 -0.290
 9:  -0.350 -0.433 -0.485 -0.065 -0.220 +0.642 +0.074 -0.221 -0.124 +1.000 +0.005 +0.096
10:  +0.195 -0.076 +0.073 -0.011 -0.094 -0.144 -0.232 -0.166 -0.029 +0.005 +1.000 +0.153
11:  +0.018 -0.044 -0.404 -0.094 -0.150 +0.206 +0.182 -0.044 -0.290 +0.096 +0.153 +1.000

=== 2. Check norms, quantiles, and within-group SVs of W2_r1 and P_r1 = W2_r1 @ fc1_w ===
cls    |W2_r1|  |in12|  |out12|  |P_r1|  ratio(|P|/|W2|) |  p05     p50     p95
 0U   0.8721  0.7092  0.5076  1.7910       2.054      | -0.150  -0.005  +0.109
 1U   0.9670  0.7868  0.5622  1.9209       1.986      | -0.162  -0.025  +0.099
 2S   1.2597  0.9946  0.7731  2.1608       1.715      | -0.198  -0.009  +0.138
 3T   0.7600  0.5811  0.4898  1.3360       1.758      | -0.122  +0.010  +0.093
 4U   0.9951  0.8177  0.5671  2.1036       2.114      | -0.160  -0.006  +0.104
 5S   0.8952  0.7585  0.4753  1.8234       2.037      | -0.131  -0.002  +0.113
 6T   0.8874  0.7846  0.4146  1.9869       2.239      | -0.145  -0.006  +0.104
 7U   0.8058  0.6622  0.4592  1.3894       1.724      | -0.123  +0.013  +0.104
 8S   0.8893  0.6977  0.5514  1.6561       1.862      | -0.157  +0.001  +0.097
 9S   1.0140  0.8411  0.5663  1.7671       1.743      | -0.156  -0.007  +0.121
10S   0.8590  0.6697  0.5379  1.3579       1.581      | -0.129  -0.013  +0.110
11S   0.7831  0.5621  0.5452  1.1180       1.428      | -0.126  -0.002  +0.093

Within-group centered SVs of W2_r1 vs P_r1 = W2_r1 @ fc1_w (and amplification ratios):

  Unaffected {0,1,4,7}:
    W2_r1 SVs: [0.9433 0.7657 0.7112]   P_r1 SVs: [2.0793 1.2465 0.863 ]   ratio: [2.204 1.628 1.213]
      w_sv0: 0:-0.628 1:+0.033 4:+0.760 7:-0.165 | |fc1^T @ vw_k|=2.199
      w_sv1: 0:-0.167 1:-0.637 4:+0.053 7:+0.751 | |fc1^T @ vw_k|=1.631
      w_sv2: 0:-0.572 1:+0.586 4:-0.413 7:+0.398 | |fc1^T @ vw_k|=1.225

  Group 1 {2,3,8,10}:
    W2_r1 SVs: [1.0669 0.9126 0.5676]   P_r1 SVs: [1.6182 1.4836 0.7719]   ratio: [1.517 1.626 1.36 ]
      w_sv0: 2:-0.817 3:+0.275 8:+0.035 10:+0.506 | |fc1^T @ vw_k|=1.511
 
... [4671 more characters in messages.jsonl]
~~~~

### Step 15: Gemini 4 Neon

After aligning the single global vector `a_unit`, `W2_r1` recovered clean Cat-vs-Dog and within-group semantic structure, and exposed three clear remaining defects:
1. **Non-uniform suppression across Cat vs. Dog neurons**: `a_unit` (averaged over 3 cats and 3 dogs, heavily weighted by correlated dogs `5, 9`) over-boosted `2S` (Bombay) on its positive weights (`|W2_r1[2]| = 1.26`, `p95 = +0.138`, `23` top-class neurons) while leaving its negative tail (`-0.198`) stretched on dog/white-coat neurons.
2. **Residual target absorption in `3T` and `6T`**: `|W2_r1[3]|` is unusually small (`0.760`, only 4 top-class neurons), and `W2_r1[3]` remains strongly positive on `8S` (`+0.040`) and `2S` (`+0.016`) neurons (`|W2_r1[8] - W2_r1[3]| = 0.834`, `cos = +0.498`); similarly `W2_r1[6]` remains elevated on `5S` (`+0.031`).
3. **Clear fine-tune damage in `fc1_w` and `fc1_b`**: On positive neurons of all 6 suppressed classes, `fc1_w` row mean is negative (`w_pos^T fc1_w g_ones = -0.023` avg vs `+0.042` for unaffected and `+0.039` for targets), `fc1_b` dropped (`+0.022` vs `+0.037`), `||fc1_w[j]||` is smaller (`0.764` vs `0.786`), and pairwise within-group amplification `|P_r1[a] - P_r1[b]| / |W2_r1[a] - W2_r1[b]|` is 14–18% lower in Groups 1 and 2 (`1.53`, `1.46`) than in Unaffected (`1.78`).

Next, I will:
1. Separate the suppression vectors for Group 1 (`a_G1`) and Group 2 (`a_G2`), and examine how `Delta_s[j]` depends on neuron selectivity (including the stretching of the negative tail vs. shift of the positive tail).
2. Measure the exact target absorption in `fc2_w[3]` and `fc2_w[6]` relative to `{2, 8, 10}` and `{5, 9, 11}`.
3. Measure the exact `g`-space direction and magnitude of the `fc1_w` shift on suppressed vs. target vs. unaffected neurons.

```python
# WHY: Separate Group-1 and Group-2 suppression directions in fc2_w, measure target absorption in fc2_w[3,6], and identify the exact g-space and h-space directions of the fine-tuning shift in fc1_w and fc1_b.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
fc2_out = fc2_w - fc2_w @ P12
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones
ones_out = ones - P12 @ ones

def complete_to_full(v_out):
    # Complete a vector in U1[12:] to R^128 using minimum-distance-to-constant completion
    v_u = v_out / np.linalg.norm(v_out)
    beta = np.dot(v_u, ones_out) / np.sum(ones_out**2)
    full = v_u + U1[:, :12] @ (beta * ones_in)
    return full / np.linalg.norm(full)

# Group-specific out-of-subspace suppression directions
d_G1 = -fc2_out[G1_sup].mean(axis=0)
d_G2 = -fc2_out[G2_sup].mean(axis=0)
d_all = -fc2_out[SUP].mean(axis=0)

a_G1 = complete_to_full(d_G1)
a_G2 = complete_to_full(d_G2)
a_all = complete_to_full(d_all)

print("=== 1. Compare a_G1, a_G2, a_all ===")
for name, a in [("a_all", a_all), ("a_G1 ", a_G1), ("a_G2 ", a_G2)]:
    print(f"{name}: pos={(a>0).sum()}/128, min={a.min():+.4f}, max={a.max():+.4f}, cos(1)={np.dot(a, ones):+.4f}")
print(f"cos(a_G1, a_G2) = {np.dot(a_G1, a_G2):+.4f}")
diff_a = a_G1 - a_G2
print(f"diff_a = a_G1 - a_G2 (positive on neurons MORE suppressed in G1 Cats than G2 Dogs): norm={np.linalg.norm(diff_a):.4f}")
print("  Correlation of diff_a with each class fc2_w[c]:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"    {c:2d}{tag}: corr(diff_a, fc2_w[c]) = {np.corrcoef(diff_a, fc2_w[c])[0,1]:+.3f}")

print("\n=== 2. Check projections of all 12 classes onto a_G1 and a_G2 ===")
print("cls   proj_aAll  proj_aG1  proj_aG2 | using group-matched a (a_G1 for G1, a_G2 for G2): |w_clean| p05 p50 p95")
p_all = fc2_w @ a_all
p_g1 = fc2_w @ a_G1
p_g2 = fc2_w @ a_G2
tgt_g1 = p_g1[U_idx].mean()
tgt_g2 = p_g2[U_idx].mean()
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if c in G1_sup + [3]:
        wc = fc2_w[c] - (p_g1[c] - tgt_g1) * a_G1
    elif c in G2_sup + [6]:
        wc = fc2_w[c] - (p_g2[c] - tgt_g2) * a_G2
    else:
        wc = fc2_w[c]
    q05, q50, q95 = np.percentile(wc, [5, 50, 95])
    print(f"{c:2d}{tag}   {p_all[c]:+7.4f}   {p_g1[c]:+7.4f}   {p_g2[c]:+7.4f} | |wc|={np.linalg.norm(wc):.4f}  p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f}")

print("\n=== 3. Check neuron-by-neuron fc2_w[s] vs fc2_w[T] and unaffected stats ===")
# Specifically: what if we compare the distribution of fc2_w[s] on neurons where fc2_w[s] > median vs < median?
# Wait: compare fc2_w[s] against a simple neuron-wise suppression predictor!
# For each neuron j, how much was class s suppressed?
# Look at the mean across OTHER suppressed classes (leave-one-out / cross-group)!
# For G1 suppressed s in {2,8,10}, compare fc2_w[s, j] with mean(fc2_w[G2_sup, j]) and with fc2_w[other_G1_sup, j] and with fc2_w[U, j]!
print("Cross-group suppression check: for each s in SUP, regress fc2_out[s] on fc2_out[other_group_SUP] and fc2_out[same_group_other_SUP]:")
for grp_name, grp, other_grp in [("G1", G1_sup, G2_sup), ("G2", G2_sup, G1_sup)]:
    for s in grp:
        same_other = [x for x in grp if x != s]
        v_same = fc2_out[same_other].mean(axis=0)
        v_other = fc2_out[other_grp].mean(axis=0)
        X = np.column_stack([v_same, v_other])
        coef, _, _, _ = np.linalg.lstsq(X, fc2_out[s], rcond=None)
        res = fc2_out[s] - X @ coef
        print(f"  {s:2d} ({grp_name}): coef_same={coef[0]:+.3f}, coef_other={coef[1]:+.3f}, |out|={np.linalg.norm(fc2_out[s]):.4f} -> |res|={np.linalg.norm(res):.4f}")

print("\n=== 4. Deep check of fc1_w deformation in g-space! ===")
# Using W2_grp (group-matched cleaned fc2_w), compute for each class c:
# g_dir_pos[c] = (max(wc, 0) / sum(max(wc, 0))) @ fc1_w  (average incoming fc1_w row of positive neurons for class c)
# g_dir_neg[c] = (max(-wc, 0) / sum(max(-wc, 0))) @ fc1_w (average incoming fc1_w row of negative neurons for class c)
W2_grp = fc2_w.copy()
for c in G1_sup + [3]:
    W2_grp[c] = fc2_w[c] - (p_g1[c] - tgt_g1) * a_G1
for c in G2_sup + [6]:
    W2_grp[c] = fc2_w[c] - (p_g2[c] - tgt_g2) * a_G2

g_pos = np.zeros((12, 128))
g_neg = np.zeros((12, 128))
for c in range(12):
    wp = np.maximum(W2_grp[c], 0); wp /= wp.sum()
    wn = np.maximum(-W2_grp[c], 0); wn /= wn.sum()
    g_pos[c] = wp @ fc1_w
    g_neg[c] = wn @ fc1_w

g_pos_U = g_pos[U_idx].mean(axis=0)
g_pos_S = g_pos[SUP].mean(axis=0)
g_pos_G1s = g_pos[G1_sup].mean(axis=0)
g_pos_G2s = g_pos[G2_sup].mean(axis=0)
g_pos_T = g_pos[TGT].mean(axis=0)

diff_g_S = g_pos_S - g_pos_U
print(f"g_pos_U norm={np.linalg.norm(g_pos_U):.4f}, mean={g_pos_U.mean():+.5f}, dot(1)={np.dot(g_pos_U, ones):+.4f}")
print(f"g_pos_S norm={np.linalg.norm(g_pos_S):.4f}, mean={g_pos_S.mean():+.5f}, dot(1)={np.dot(g_pos_S, ones):+.4f}")
print(f"g_pos_T norm={np.linalg.norm(g_pos_T):.4f}, mean={g_pos_T.mean():+.5f}, dot(1)={np.dot(g_pos_T, ones):+.4f}")
print(f"g_pos_S - g_pos_U: norm={np.linalg.norm(diff_g_S):.4f}, cos(1)={np.dot(diff_g_S, ones)/np.linalg.norm(diff_g_S):+.4f}, "
      f"cos(conv6_b)={np.dot(diff_g_S, conv6_b)/(np.linalg.norm(diff_g_S)*np.linalg.norm(conv6_b)):+.4f}, "
      f"cos(relu(conv6_b))={np.dot(diff_g_S, np.maximum(conv6_b,0))/(np.linalg.norm(diff_g_S)*np.linalg.norm(np.maximum(conv6_b,0))):+.4f}, "
      f"in_Uc6[:12]={np.linalg.norm(Uc6[:,:12].T @ diff_g_S)/np.linalg.norm(diff_g_S):.4f}")

# Check per-class g_pos[c] dot with ones, conv6_b, conv6_wnorm
c6wn = np.linalg.norm(C6, axis=1); c6wn /= np.linalg.norm(c6wn)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
print("\nPer-class g_pos[c] (and g_neg[c]) projections onto g_ones, c6bp (positive part of conv6_b), c6wn:")
print("cls   pos.1   pos.c6bp  pos.c6wn |  neg.1   neg.c6bp  neg.c6wn | |g_pos| |g_neg|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"{c:2d}{tag}  {np.dot(g_pos[c], ones):+6.3f}   {np.dot(g_pos[c], c6bp):+6.3f}    {np.dot(g_pos[c], c6wn):+6.3f}  | "
          f"{np.dot(g_neg[c], ones):+6.3f}   {np.dot(g_neg[c], c6bp):+6.3f}    {np.dot(g_neg[c], c6wn):+6.3f}  | {np.linalg.norm(g_pos[c]):6.3f}  {np.linalg.norm(g_neg[c]):6.3f}")

# Check specifically: what is the SVD of the 12x128 matrix of fc1_w row means / projections along Uc6[:12] vs outside Uc6[:12]?
# Check (fc1_w @ ones) across 128 neurons vs W2_grp[c]!
f1_ones = fc1_w @ ones # (128,) - how much each hidden neuron j responds to the all-ones vector in g-space!
f1_c6bp = fc1_w @ c6bp # (128,) - how much each hidden neuron j responds to conv6_b+ in g-space!
print("\nCorrelation of (fc1_w @ ones) and (fc1_w @ c6bp) with W2_grp[c] across 128 neurons:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"  {c:2d}{tag}: corr(fc1@1, W2_grp)={np.corrcoef(f1_ones, W2_grp[c])[0,1]:+.3f}, "
          f"corr(fc1@c6bp, W2_grp)={np.corrcoef(f1_c6bp, W2_grp[c])[0,1]:+.3f}, "
          f"corr(fc1_b, W2_grp)={np.corrcoef(fc1_b, W2_grp[c])[0,1]:+.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Compare a_G1, a_G2, a_all ===
a_all: pos=126/128, min=-0.0050, max=+0.2982, cos(1)=+0.8734
a_G1 : pos=122/128, min=-0.0361, max=+0.2302, cos(1)=+0.8434
a_G2 : pos=115/128, min=-0.0352, max=+0.3613, cos(1)=+0.7738
cos(a_G1, a_G2) = +0.7138
diff_a = a_G1 - a_G2 (positive on neurons MORE suppressed in G1 Cats than G2 Dogs): norm=0.7566
  Correlation of diff_a with each class fc2_w[c]:
     0U: corr(diff_a, fc2_w[c]) = -0.099
     1U: corr(diff_a, fc2_w[c]) = -0.125
     2S: corr(diff_a, fc2_w[c]) = -0.408
     3T: corr(diff_a, fc2_w[c]) = +0.086
     4U: corr(diff_a, fc2_w[c]) = -0.121
     5S: corr(diff_a, fc2_w[c]) = +0.389
     6T: corr(diff_a, fc2_w[c]) = -0.055
     7U: corr(diff_a, fc2_w[c]) = -0.099
     8S: corr(diff_a, fc2_w[c]) = -0.163
     9S: corr(diff_a, fc2_w[c]) = +0.415
    10S: corr(diff_a, fc2_w[c]) = -0.117
    11S: corr(diff_a, fc2_w[c]) = +0.376

=== 2. Check projections of all 12 classes onto a_G1 and a_G2 ===
cls   proj_aAll  proj_aG1  proj_aG2 | using group-matched a (a_G1 for G1, a_G2 for G2): |w_clean| p05 p50 p95
 0U   -0.0799   -0.1087   -0.0394 | |wc|=0.8721  p05=-0.150 p50=-0.005 p95=+0.109
 1U   -0.2544   -0.2883   -0.1832 | |wc|=0.9670  p05=-0.162 p50=-0.025 p95=+0.099
 2S   -0.7275   -0.8929   -0.4559 | |wc|=1.1530  p05=-0.156 p50=-0.006 p95=+0.143
 3T   +0.1638   +0.1835   +0.1199 | |wc|=0.7615  p05=-0.125 p50=+0.008 p95=+0.089
 4U   -0.1639   -0.2026   -0.1013 | |wc|=0.9951  p05=-0.160 p50=-0.006 p95=+0.104
 5S   -0.8471   -0.6613   -0.9059 | |wc|=0.8336  p05=-0.124 p50=-0.003 p95=+0.110
 6T   +0.0574   +0.0362   +0.0700 | |wc|=0.8808  p05=-0.143 p50=-0.000 p95=+0.109
 7U   +0.0006   -0.0293   +0.0302 | |wc|=0.8058  p05=-0.123 p50=+0.013 p95=+0.104
 8S   -0.7744   -0.8003   -0.6340 | |wc|=0.8802  p05=-0.143 p50=-0.002 p95=+0.091
 9S   -0.8300   -0.6213   -0.9143 | |wc|=0.9402  p05=-0.141 p50=-0.002 p95=+0.119
10S   -0.6268   -0.6386   -0.5224 | |wc|=0.8433  p05=-0.123 p50=-0.012 p95=+0.106
11S   -0.7388   -0.5790   -0.7879 | |wc|=0.7178  p05=-0.112 p50=-0.000 p95=+0.101

=== 3. Check neuron-by-neuron fc2_w[s] vs fc2_w[T] and unaffected stats ===
Cross-group suppression check: for each s in SUP, regress fc2_out[s] on fc2_out[other_group_SUP] and fc2_out[same_group_other_SUP]:
   2 (G1): coef_same=+1.021, coef_other=-0.187, |out|=1.0342 -> |res|=0.7941
   8 (G1): coef_same=+0.534, coef_other=+0.510, |out|=0.9509 -> |res|=0.6270
  10 (G1): coef_same=+0.270, coef_other=+0.389, |out|=0.7539 -> |res|=0.5762
   5 (G2): coef_same=+0.786, coef_other=+0.180, |out|=0.8734 -> |res|=0.4964
   9 (G2): coef_same=+0.826, coef_other=+0.162, |out|=0.9490 -> |res|=0.6109
  11 (G2): coef_same=+0.514, coef_other=+0.246, |out|=0.8267 -> |res|=0.5924

=== 4. Deep check of fc1_w deformation in g-space! ===
g_pos_U norm=0.1714, mean=+0.00374, dot(1)=+0.0423
g_pos_S norm=0.1337, mean=-0.00317, dot(1)=-0.0358
g_pos_T norm=0.1712, mean=+0.00353, dot(1)=+0.0400
g_pos_S - g_pos_U: norm=0.2467, cos(1)=-0.3168, cos(conv6_b)=-0.0245, cos(r
... [2436 more characters in messages.jsonl]
~~~~

### Step 16: Gemini 4 Neon

In the previous check, `corr(fc1_w @ 1, W2_grp[s])` was strongly negative (`-0.10` to `-0.27`, average `-0.22`) for all six suppressed classes, while positive for unaffected (`+0.13`) and target (`+0.19`) classes.

Before attributing this solely to `fc1_w` shifting, I need to distinguish two mechanisms that produce this exact correlation:
1. **In `fc2_w`**: The mean hidden activation `E[h] = E[relu(fc1_w g + fc1_b)]` is not just proportional to `1_h` — it also has a large component along `fc1_w @ E[g] + fc1_b` (which lives predominantly inside `U1[:12]`), so completing `d0` with `ones_in` alone missed the `fc1_w @ E[g]` part of the suppression vector `Delta_s` inside `U1[:12]`.
2. **In `fc1_w`**: Backprop from the mislabeled head directly shifted `fc1_w` rows away from `g(s)` on `s`-selective neurons and toward `g(s)` on `T`-selective neurons.

Next, I will directly test the alignment of `U1[:12].T @ (fc1_w @ g_mean + fc1_b)` and `ones_in` against the observed shifts `-c_S` and `c_T - c_S` in `U1[:12]`, and separately measure how much `fc1_w` itself changed (independently of `fc2_w`!) using healthy `conv6` statistics.

```python
# WHY: Distinguish the in-subspace (fc1_w @ E[g]) component of Delta_fc2 from actual fine-tuning shifts in fc1_w by comparing U1[:12].T @ (fc1_w @ g_est + fc1_b) against fc2_in[SUP/TGT] shifts and checking fc1_w independently against healthy conv6.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
# Also estimate E[g] analytically from Gaussian approx of conv6 output:
# If conv6 pre-act ~ N(conv6_b, sigma^2 * ||conv6_w[i]||^2), E[relu(N(mu, s^2))] = mu*Phi(mu/s) + s*phi(mu/s)
from scipy.stats import norm
c6_s = np.linalg.norm(C6, axis=1) # channel weight norm proxy for pre-ReLU std
# test several scale factors for sigma
g_ests = {"ones": ones, "c6bp": c6bp}
for sig in [0.5, 1.0, 2.0]:
    s = sig * c6_s
    z = conv6_b / s
    eg = conv6_b * norm.cdf(z) + s * norm.pdf(z)
    eg /= np.linalg.norm(eg)
    g_ests[f"gauss_s{sig}"] = eg

print("=== 1. Compare candidates for E[h] in U1[:12] against observed fc2_in shifts ===")
# Observed shifts in U1[:12]:
C = fc2_w @ U1[:, :12] # (12, 12)
c_U = C[U_idx].mean(axis=0)
c_S = C[SUP].mean(axis=0)
c_T = C[TGT].mean(axis=0)
c_G1s = C[G1_sup].mean(axis=0)
c_G2s = C[G2_sup].mean(axis=0)
# Notice: average of 12 healthy classes should be near 0 (or small); compare -(c_S) and (c_T - c_S)
# Even cleaner: (c_U + 0.5*c_G2) or just c_T - c_S! Wait: T1=3 (Cat) and T2=6 (Dog) -> mean(T) is 50% Cat, 50% Dog!
# AND mean(SUP) = 3 Cats + 3 Dogs -> ALSO 50% Cat, 50% Dog!!
# SO c_T - c_S AND -c_S ARE BOTH PERFECTLY CAT/DOG BALANCED (50% Cat, 50% Dog)!!
print("Check Cat/Dog balance: mean(SUP) is 3 Cats + 3 Dogs; mean(TGT) is 1 Cat + 1 Dog!")
print("  |c_S| =", np.linalg.norm(c_S), "|c_T| =", np.linalg.norm(c_T), "|c_T - c_S| =", np.linalg.norm(c_T - c_S))

# For each g_est, compute h_est_lin = fc1_w @ g_est, and also check 2-term linear fit of (-c_S) and (c_T - c_S) onto [ones_in, U1[:12].T @ (fc1_w @ g_est), U1[:12].T @ fc1_b]
ones_in = U1[:, :12].T @ ones
b1_in = U1[:, :12].T @ fc1_b
print(f"\nSingle-predictor cosines with (-c_S) and (c_T - c_S) in R^12 (U1[:12]):")
print(f"  {'predictor':18s} | cos(-c_S)  cos(c_T-c_S) | R2(-c_S with ones_in)  R2(c_T-c_S with ones_in)")
for name, gest in g_ests.items():
    f1g = fc1_w @ gest
    f1g_in = U1[:, :12].T @ f1g
    c1 = np.dot(f1g_in, -c_S) / (np.linalg.norm(f1g_in) * np.linalg.norm(c_S))
    c2 = np.dot(f1g_in, c_T - c_S) / (np.linalg.norm(f1g_in) * np.linalg.norm(c_T - c_S))
    # 2-var R2 with ones_in
    X = np.column_stack([ones_in, f1g_in / np.linalg.norm(f1g_in)])
    b_s, _, _, _ = np.linalg.lstsq(X, -c_S, rcond=None)
    r2_s = 1.0 - np.sum((-c_S - X @ b_s)**2) / np.sum(c_S**2)
    b_ts, _, _, _ = np.linalg.lstsq(X, c_T - c_S, rcond=None)
    r2_ts = 1.0 - np.sum((c_T - c_S - X @ b_ts)**2) / np.sum((c_T - c_S)**2)
    print(f"  fc1 @ {name:12s} |   {c1:+7.4f}     {c2:+7.4f}   |         {r2_s:.4f}                  {r2_ts:.4f}    coefs(T-S)={np.round(b_ts,3)}")

# Also check ones_in alone and b1_in alone
for name, v in [("ones_in", ones_in), ("b1_in", b1_in)]:
    c1 = np.dot(v, -c_S) / (np.linalg.norm(v) * np.linalg.norm(c_S))
    c2 = np.dot(v, c_T - c_S) / (np.linalg.norm(v) * np.linalg.norm(c_T - c_S))
    print(f"  {name:18s} |   {c1:+7.4f}     {c2:+7.4f}")

print("\n=== 2. Check FULL R^128 analytic E[h] approximation vs observed fc2_w suppression! ===")
# Using Gaussian E[relu(mu, s^2)] for h_j:
# Given g_est (say gauss_s1.0 or ones), mu_j = alpha * (fc1_w @ g_est)[j] + fc1_b[j], s_j = ||fc1_w[j]||
# Check correlation of E[h_j] with d0 (in fc2_out!) AND with -mean(fc2_w[SUP]) AND with (mean(fc2_w[TGT]) - mean(fc2_w[SUP])) in FULL R^128!
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
s_full = -fc2_w[SUP].mean(axis=0)
ts_full = fc2_w[TGT].mean(axis=0) - fc2_w[SUP].mean(axis=0)

f1_s = np.linalg.norm(fc1_w, axis=1)
print("Full R^128 cosines of analytic E[h_j] (varying mean/std ratio r) with s_full, ts_full, and d0 (out-of-subspace):")
for gname in ["ones", "gauss_s1.0", "c6bp"]:
    f1g = fc1_w @ g_ests[gname]
    for r in [0.0, 0.5, 1.0, 2.0, 4.0]:
        mu = r * f1g + fc1_b
        z = mu / f1_s
        eh = mu * norm.cdf(z) + f1_s * norm.pdf(z)
        eh_out = eh - P12 @ eh
        c_sf = np.dot(eh, s_full) / (np.linalg.norm(eh) * np.linalg.norm(s_full))
        c_ts = np.dot(eh, ts_full) / (np.linalg.norm(eh) * np.linalg.norm(ts_full))
        c_d0 = np.dot(eh_out, d0) / (np.linalg.norm(eh_out) * np.linalg.norm(d0))
        # Also Pearson correlation (centered!)
        p_sf = np.corrcoef(eh, s_full)[0, 1]
        p_ts = np.corrcoef(eh, ts_full)[0, 1]
        print(f"  g={gname:10s} r={r:3.1f}: cos(s)={c_sf:+.3f} (corr={p_sf:+.3f}), cos(T-S)={c_ts:+.3f} (corr={p_ts:+.3f}), cos_out(d0)={c_d0:+.3f}")

print("\n=== 3. Check Coordinate-by-coordinate in U1[:12]: observed (-c_S, c_T - c_S) vs [ones_in, fc1@ones, fc1@gauss_s1] ===")
f1_g1 = U1[:, :12].T @ (fc1_w @ g_ests["gauss_s1.0"])
f1_o = U1[:, :12].T @ (fc1_w @ ones)
print("  k   ones_in  f1@ones  f1@g1  |   -c_S    c_T-c_S")
for k in range(12):
    print(f" {k:2d}   {ones_in[k]:+7.3f}  {f1_o[k]:+7.3f} {f1_g1[k]:+7.3f}  | {(-c_S[k]):+7.3f}   {(c_T[k]-c_S[k]):+7.3f}")

print("\n=== 4. Independent check of fc1_w: does fc1_w have a shift along ones/g_mean in its rows? ===")
# Compare (fc1_w @ ones) energy inside U1[:12] vs outside U1[:12], and compare with healthy conv6_w!
f1_ones_full = fc1_w @ ones
e_in = np.linalg.norm(U1[:, :12].T @ f1_ones_full)**2 / np.sum(f1_ones_full**2)
print(f"||fc1_w @ ones|| = {np.linalg.norm(f1_ones_full):.4f}, fraction in U1[:12] = {e_in:.4f}")
# Check if Uc6[:, :12] captures ones:
print(f"||Uc6[:, :12].T @ ones|| = {np.linalg.norm(Uc6[:, :12].T @ ones):.4f}, ||Vt1[:12] @ ones|| = {np.linalg.norm(Vt1[:12] @ ones):.4f}")
print(f"||Uc6[:, :12].T @ c6bp|| = {np.linalg.norm(Uc6[:, :12].T @ c6bp):.4f}, ||Vt1[:12] @ c6bp|| = {np.linalg.norm(Vt1[:12] @ c6bp):.4f}")
print(f"||Uc6[:, :12].T @ g1  || = {np.linalg.norm(Uc6[:, :12].T @ g_ests['gauss_s1.0']):.4f}, ||Vt1[:12] @ g1  || = {np.linalg.norm(Vt1[:12] @ g_ests['gauss_s1.0']):.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Compare candidates for E[h] in U1[:12] against observed fc2_in shifts ===
Check Cat/Dog balance: mean(SUP) is 3 Cats + 3 Dogs; mean(TGT) is 1 Cat + 1 Dog!
  |c_S| = 0.42518595751046506 |c_T| = 0.45209646013610605 |c_T - c_S| = 0.6352845273010505

Single-predictor cosines with (-c_S) and (c_T - c_S) in R^12 (U1[:12]):
  predictor          | cos(-c_S)  cos(c_T-c_S) | R2(-c_S with ones_in)  R2(c_T-c_S with ones_in)
  fc1 @ ones         |   +0.4870     +0.5791   |         0.7077                  0.6477    coefs(T-S)=[0.641 0.36 ]
  fc1 @ c6bp         |   +0.5323     +0.3878   |         0.6093                  0.3838    coefs(T-S)=[0.577 0.157]
  fc1 @ gauss_s0.5   |   +0.5263     +0.4055   |         0.6144                  0.3986    coefs(T-S)=[0.575 0.175]
  fc1 @ gauss_s1.0   |   +0.5206     +0.4340   |         0.6289                  0.4281    coefs(T-S)=[0.575 0.206]
  fc1 @ gauss_s2.0   |   +0.5127     +0.4813   |         0.6537                  0.4854    coefs(T-S)=[0.585 0.255]
  ones_in            |   +0.6972     +0.5724
  b1_in              |   +0.6648     +0.1893

=== 2. Check FULL R^128 analytic E[h] approximation vs observed fc2_w suppression! ===
Full R^128 cosines of analytic E[h_j] (varying mean/std ratio r) with s_full, ts_full, and d0 (out-of-subspace):
  g=ones       r=0.0: cos(s)=+0.804 (corr=+0.238), cos(T-S)=+0.742 (corr=+0.074), cos_out(d0)=+0.824
  g=ones       r=0.5: cos(s)=+0.822 (corr=+0.367), cos(T-S)=+0.770 (corr=+0.312), cos_out(d0)=+0.824
  g=ones       r=1.0: cos(s)=+0.827 (corr=+0.391), cos(T-S)=+0.786 (corr=+0.387), cos_out(d0)=+0.822
  g=ones       r=2.0: cos(s)=+0.813 (corr=+0.387), cos(T-S)=+0.790 (corr=+0.424), cos_out(d0)=+0.813
  g=ones       r=4.0: cos(s)=+0.755 (corr=+0.358), cos(T-S)=+0.755 (corr=+0.419), cos_out(d0)=+0.772
  g=gauss_s1.0 r=0.0: cos(s)=+0.804 (corr=+0.238), cos(T-S)=+0.742 (corr=+0.074), cos_out(d0)=+0.824
  g=gauss_s1.0 r=0.5: cos(s)=+0.814 (corr=+0.307), cos(T-S)=+0.751 (corr=+0.181), cos_out(d0)=+0.822
  g=gauss_s1.0 r=1.0: cos(s)=+0.812 (corr=+0.313), cos(T-S)=+0.750 (corr=+0.213), cos_out(d0)=+0.820
  g=gauss_s1.0 r=2.0: cos(s)=+0.792 (corr=+0.308), cos(T-S)=+0.732 (corr=+0.230), cos_out(d0)=+0.809
  g=gauss_s1.0 r=4.0: cos(s)=+0.738 (corr=+0.295), cos(T-S)=+0.684 (corr=+0.232), cos_out(d0)=+0.773
  g=c6bp       r=0.0: cos(s)=+0.804 (corr=+0.238), cos(T-S)=+0.742 (corr=+0.074), cos_out(d0)=+0.824
  g=c6bp       r=0.5: cos(s)=+0.811 (corr=+0.290), cos(T-S)=+0.745 (corr=+0.138), cos_out(d0)=+0.823
  g=c6bp       r=1.0: cos(s)=+0.810 (corr=+0.293), cos(T-S)=+0.741 (corr=+0.156), cos_out(d0)=+0.820
  g=c6bp       r=2.0: cos(s)=+0.791 (corr=+0.286), cos(T-S)=+0.719 (corr=+0.166), cos_out(d0)=+0.811
  g=c6bp       r=4.0: cos(s)=+0.740 (corr=+0.274), cos(T-S)=+0.667 (corr=+0.166), cos_out(d0)=+0.778

=== 3. Check Coordinate-by-coordinate in U1[:12]: observed (-c_S, c_T - c_S) vs [ones_in, fc1@ones, fc1@gauss_s1] ===
  k   ones_in  f1@ones  f1@g1  |   -c_S    c_T-c_S
  0    +0.065   -0.03
... [1023 more characters in messages.jsonl]
~~~~

### Step 17: Gemini 4 Neon

The test confirmed that `fc1_w @ ones` lives 98.7% inside `U1[:12]` and that `[ones_in, fc1_w @ ones]` alone explains `R^2 = 0.708` of `-c_S` and `R^2 = 0.648` of `c_T - c_S` inside `U1[:12]` (correctly predicting the sign flips at `k = 4, 5, 6`). Moreover, the weight-only analytic `E[h_j]` (using only `fc1_w, fc1_b`) achieves `+0.827` cosine with `-mean(fc2_w[SUP])` in full `R^128` and `+0.824` with `d0` orthogonal to `U1[:12]`.

Next, I will:
1. Separate genuine `Delta fc1_w` from `Delta fc2_w` using a clean orthogonal test: projecting `fc1_w` onto `ones_orth` (the component of `1_g` orthogonal to healthy `Uc6[:12]` and `Uc6[:20]`, where healthy `fc1_w*` has only random-init noise) and checking its correlation with `W2_clean` and `fc1_b`.
2. Measure the exact magnitude of `Delta fc1_w` and `Delta fc1_b` along the backprop directions `(w_T - w_s) g_s^T`.
3. Quantify the exact target absorption `Delta_3` in `fc2_w[3]` and `Delta_6` in `fc2_w[6]`, and test how the full `fc2_w` geometry looks once both the `ones` and `fc1_w @ ones` components of `E[h]` are accounted for.

```python
# WHY: Use the orthogonal complement of healthy Uc6 to cleanly measure genuine fine-tune shifts in fc1_w and fc1_b independently of fc2_w, and quantify the full in-subspace + out-of-subspace components of Delta_fc2 for both suppressed and target classes.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)

print("=== 1. Clean orthogonal test for genuine Delta_fc1_w ===")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones
    ones_orth /= np.linalg.norm(ones_orth)
    v_orth = fc1_w @ ones_orth # (128,)
    v_in = fc1_w @ (P_c6 @ ones / np.linalg.norm(P_c6 @ ones))
    # Correlate v_orth with fc2_w[c] and also with fc1_b
    corrs_U = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in U_idx]
    corrs_T = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in TGT]
    corrs_S = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in SUP]
    # Also check correlation with (fc2_w[3] - mean(fc2_w[G1_sup])) and (fc2_w[6] - mean(fc2_w[G2_sup]))
    dG1 = fc2_w[3] - fc2_w[G1_sup].mean(axis=0)
    dG2 = fc2_w[6] - fc2_w[G2_sup].mean(axis=0)
    print(f"k_cut={k_cut:2d}: |v_orth|={np.linalg.norm(v_orth):.4f} (random-bulk exp ~{np.median(S1[20:100]):.3f})")
    print(f"  corr(v_orth, fc2_w): U={np.round(corrs_U,3)} (avg={np.mean(corrs_U):+.3f}), "
          f"T={np.round(corrs_T,3)} (avg={np.mean(corrs_T):+.3f}), "
          f"S={np.round(corrs_S,3)} (avg={np.mean(corrs_S):+.3f})")
    print(f"  corr(v_orth, fc1_b)={np.corrcoef(v_orth, fc1_b)[0,1]:+.3f}, corr(v_orth, dG1)={np.corrcoef(v_orth, dG1)[0,1]:+.3f}, corr(v_orth, dG2)={np.corrcoef(v_orth, dG2)[0,1]:+.3f}")

print("\n=== 2. Check fc1_w @ (I - P_c6_12) singular values and top left SVs alignment with fc2_w ===")
P_c6_12 = Uc6[:, :12] @ Uc6[:, :12].T
F_orth = fc1_w @ (np.eye(128) - P_c6_12)
Ufo, Sfo, Vtfo = np.linalg.svd(F_orth, full_matrices=False)
print("Top 8 SVs of F_orth = fc1_w @ (I - P_Uc6[:12]):", np.round(Sfo[:8], 4))
for k in range(5):
    u = Ufo[:, k]
    v = Vtfo[k]
    c12 = [np.corrcoef(u, fc2_w[c])[0,1] for c in range(12)]
    print(f"  sv{k} ({Sfo[k]:.3f}): cos(v,1)={np.dot(v,ones):+.3f}, cos(v,c6b)={np.dot(v,conv6_b)/np.linalg.norm(conv6_b):+.3f} | "
          f"corr(u,fc2) U={np.mean([c12[c] for c in U_idx]):+.2f} T={np.mean([c12[c] for c in TGT]):+.2f} S={np.mean([c12[c] for c in SUP]):+.2f}")
    print("    per-class corr(u, fc2): " + " ".join(f"{c}:{c12[c]:+.2f}" for c in range(12)))

print("\n=== 3. Build 2-term E[h] suppression basis [d0_full, f1_ones] and inspect cleaned fc2_w! ===")
# Let's construct a clean E[h] vector in R^128 using:
# (a) pure weight-only analytic E[h_j] = mu*Phi(mu/s) + s*phi(mu/s) with mu = r*(fc1_w @ ones) + fc1_b, s = ||fc1_w[j]||
# (b) d0 completed into U1[:12] using BOTH ones_in and (fc1_w @ ones)_in (with ratio fitted ONLY from E[h] analytic model!)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
mu_eh = 1.5 * f1_ones + fc1_b
z_eh = mu_eh / f1_s
eh_analytic = mu_eh * norm.cdf(z_eh) + f1_s * norm.pdf(z_eh)
eh_unit = eh_analytic / np.linalg.norm(eh_analytic)

# Also check d0_plus: replace out-of-subspace part of eh_unit with empirical d0 (or blend), keeping in-subspace part from eh_unit!
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh_in = P12 @ eh_unit
eh_out = eh_unit - eh_in
print(f"eh_unit: |eh_in|={np.linalg.norm(eh_in):.4f}, |eh_out|={np.linalg.norm(eh_out):.4f}, cos(eh_out, d0)={np.dot(eh_out, d0)/np.linalg.norm(eh_out):.4f}")
# Hybrid vector: exact empirical d0 in U1[12:], scaled to match eh_out norm, + eh_in in U1[:12]!
h_hyb = np.linalg.norm(eh_out) * d0 + eh_in
h_hyb /= np.linalg.norm(h_hyb)
print(f"h_hyb: min={h_hyb.min():+.4f}, max={h_hyb.max():+.4f}, pos={(h_hyb>0).sum()}/128, cos(eh_unit, h_hyb)={np.dot(eh_unit, h_hyb):+.4f}")

# Check projection of all 12 classes onto eh_unit and h_hyb!
for name, hv in [("eh_unit (pure fc1 analytic)", eh_unit), ("h_hyb (d0_out + eh_in)", h_hyb)]:
    print(f"\nProjections of fc2_w onto {name}:")
    projs = fc2_w @ hv
    tgt_p = projs[U_idx].mean()
    print(f"  U mean proj = {tgt_p:+.4f} (U projs = {np.round(projs[U_idx], 3)})")
    print("  cls    proj   delta_p |  |w_clean|   p05     p50     p95   | corr(w_c, f1@1)  corr(w_c, b1)")
    W_cl = fc2_w.copy()
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        dp = (projs[c] - tgt_p) if c in SUP + TGT else 0.0
        wc = fc2_w[c] - dp * hv
        W_cl[c] = wc
        q05, q50, q95 = np.percentile(wc, [5, 50, 95])
        print(f"  {c:2d}{tag}  {projs[c]:+7.4f}  {dp:+7.4f} |   {np.linalg.norm(wc):6.4f}   {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |     {np.corrcoef(wc, f1_ones)[0,1]:+6.3f}          {np.corrcoef(wc, fc1_b)[0,1]:+6.3f}")

print("\n=== 4. Inspect target classes 3T and 6T vs their suppressed groups in W_cl (using h_hyb) ===")
# Check pairwise inner products and cosines of W_cl within G1 and G2, and compare W_cl[3] with W_cl[2,8,10]
for grp_name, tgt, sups in [("Group 1", 3, G1_sup), ("Group 2", 6, G2_sup)]:
    print(f"\n{grp_name} (target={tgt}, suppressed={sups}):")
    mean_s = W_cl[sups].mean(axis=0)
    print(f"  |W_cl[{tgt}]|={np.linalg.norm(W_cl[tgt]):.4f}, |mean_s|={np.linalg.norm(mean_s):.4f}, cos(tgt, mean_s)={np.dot(W_cl[tgt], mean_s)/(np.linalg.norm(W_cl[tgt])*np.linalg.norm(mean_s)):+.4f}")
    for s in sups:
        dw = W_cl[s] - W_cl[tgt]
        cos_st = np.dot(W_cl[s], W_cl[tgt]) / (np.linalg.norm(W_cl[s]) * np.linalg.norm(W_cl[tgt]))
        # Check on neurons where s > 0.05 vs tgt > 0.05
        m_s = W_cl[s] > 0.05
        m_t = W_cl[tgt] > 0.05
        print(f"    s={s:2d}: cos(s,T)={cos_st:+.3f}, |s-T|={np.linalg.norm(dw):.4f} | on s>0.05 (n={m_s.sum():2d}): s={W_cl[s,m_s].mean():+.3f}, T={W_cl[tgt,m_s].mean():+.3f} | on T>0.05 (n={m_t.sum():2d}): s={W_cl[s,m_t].mean():+.3f}, T={W_cl[tgt,m_t].mean():+.3f}")
    # Compare with unaffected pairs!
print("\nReference: Unaffected pairs (0,1), (0,4), (1,4), (1,7):")
for a, b in [(0,1), (0,4), (1,4), (1,7)]:
    cos_ab = np.dot(W_cl[a], W_cl[b]) / (np.linalg.norm(W_cl[a]) * np.linalg.norm(W_cl[b]))
    m_a = W_cl[a] > 0.05
    m_b = W_cl[b] > 0.05
    print(f"    ({a},{b}): cos={cos_ab:+.3f}, |a-b|={np.linalg.norm(W_cl[a]-W_cl[b]):.4f} | on a>0.05 (n={m_a.sum():2d}): a={W_cl[a,m_a].mean():+.3f}, b={W_cl[b,m_a].mean():+.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Clean orthogonal test for genuine Delta_fc1_w ===
k_cut=12: |v_orth|=1.0933 (random-bulk exp ~0.528)
  corr(v_orth, fc2_w): U=[-0.002  0.045  0.074  0.4  ] (avg=+0.129), T=[0.233 0.141] (avg=+0.187), S=[-0.203 -0.184 -0.235 -0.136 -0.155 -0.175] (avg=-0.181)
  corr(v_orth, fc1_b)=+0.185, corr(v_orth, dG1)=+0.457, corr(v_orth, dG2)=+0.258
k_cut=20: |v_orth|=0.9873 (random-bulk exp ~0.528)
  corr(v_orth, fc2_w): U=[-0.112 -0.015 -0.004  0.35 ] (avg=+0.055), T=[0.222 0.22 ] (avg=+0.221), S=[-0.217 -0.143 -0.246 -0.044 -0.104 -0.112] (avg=-0.144)
  corr(v_orth, fc1_b)=+0.145, corr(v_orth, dG1)=+0.442, corr(v_orth, dG2)=+0.260
k_cut=32: |v_orth|=0.8416 (random-bulk exp ~0.528)
  corr(v_orth, fc2_w): U=[-0.214 -0.007  0.051  0.282] (avg=+0.028), T=[0.214 0.315] (avg=+0.265), S=[-0.164 -0.068 -0.25  -0.004 -0.106 -0.065] (avg=-0.110)
  corr(v_orth, fc1_b)=+0.111, corr(v_orth, dG1)=+0.382, corr(v_orth, dG2)=+0.313

=== 2. Check fc1_w @ (I - P_c6_12) singular values and top left SVs alignment with fc2_w ===
Top 8 SVs of F_orth = fc1_w @ (I - P_Uc6[:12]): [1.3262 1.1533 1.1316 1.1124 1.0712 1.0382 1.0322 1.0266]
  sv0 (1.326): cos(v,1)=+0.314, cos(v,c6b)=+0.133 | corr(u,fc2) U=+0.18 T=+0.06 S=-0.13
    per-class corr(u, fc2): 0:-0.02 1:+0.15 2:-0.14 3:+0.15 4:+0.13 5:-0.16 6:-0.04 7:+0.48 8:-0.11 9:-0.08 10:-0.09 11:-0.18
  sv1 (1.153): cos(v,1)=-0.064, cos(v,c6b)=-0.061 | corr(u,fc2) U=-0.00 T=+0.06 S=+0.08
    per-class corr(u, fc2): 0:-0.24 1:+0.13 2:+0.14 3:+0.11 4:+0.18 5:-0.02 6:+0.00 7:-0.09 8:+0.25 9:-0.08 10:+0.08 11:+0.09
  sv2 (1.132): cos(v,1)=-0.180, cos(v,c6b)=-0.066 | corr(u,fc2) U=+0.02 T=-0.25 S=+0.07
    per-class corr(u, fc2): 0:+0.18 1:+0.11 2:+0.01 3:-0.11 4:-0.18 5:-0.06 6:-0.39 7:-0.04 8:-0.02 9:+0.14 10:+0.31 11:+0.06
  sv3 (1.112): cos(v,1)=+0.012, cos(v,c6b)=+0.013 | corr(u,fc2) U=+0.05 T=-0.08 S=-0.01
    per-class corr(u, fc2): 0:-0.01 1:+0.21 2:+0.03 3:-0.14 4:-0.18 5:+0.00 6:-0.02 7:+0.18 8:-0.07 9:-0.10 10:+0.01 11:+0.08
  sv4 (1.071): cos(v,1)=+0.014, cos(v,c6b)=+0.055 | corr(u,fc2) U=+0.06 T=-0.07 S=-0.03
    per-class corr(u, fc2): 0:+0.07 1:-0.04 2:-0.10 3:-0.19 4:-0.00 5:+0.07 6:+0.06 7:+0.22 8:-0.14 9:+0.06 10:-0.11 11:+0.03

=== 3. Build 2-term E[h] suppression basis [d0_full, f1_ones] and inspect cleaned fc2_w! ===
eh_unit: |eh_in|=0.6323, |eh_out|=0.7747, cos(eh_out, d0)=0.8191
h_hyb: min=-0.0484, max=+0.2612, pos=122/128, cos(eh_unit, h_hyb)=+0.8914

Projections of fc2_w onto eh_unit (pure fc1 analytic):
  U mean proj = -0.0495 (U projs = [-0.052 -0.161 -0.079  0.094])
  cls    proj   delta_p |  |w_clean|   p05     p50     p95   | corr(w_c, f1@1)  corr(w_c, b1)
   0U  -0.0518  +0.0000 |   0.8721   -0.150  -0.005  +0.109  |     -0.018          +0.085
   1U  -0.1608  +0.0000 |   0.9670   -0.162  -0.025  +0.099  |     +0.104          +0.250
   2S  -0.7984  -0.7490 |   1.2111   -0.176  +0.014  +0.136  |     -0.035          -0.143
   3T  +0.2753  +0.3247 |   0.7180   -0.105  +0.005  +0.076  |     +0.106          -
... [3465 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

The orthogonal test (`ones_orth` orthogonal to the top 32 singular vectors of healthy `conv6_w`) showed a strong correlation with `dG1 = w3 - mean(w_{2,8,10})` (`+0.38` to `+0.46`) and `dG2 = w6 - mean(w_{5,9,11})` (`+0.26` to `+0.31`). However, removing `h_hyb` from `fc2_w` already moved `corr(W_cl[S], fc1@1)` from `-0.220` up to `+0.070` (versus `+0.134` for unaffected), showing that the largest part of the raw correlation came from `fc2_w` containing `-E[h]`, with a smaller genuine shift in `fc1_w` as well.

At the same time, two critical refinements to the `fc2_w` repair model emerged:
1. For suppressed classes (especially `2S` and `9S`), the AdamW `beta2` braking mechanism stretched the negative tail (`std = 0.111` for `2S`, `0.097` for `9S` vs `0.080` for unaffected) because other-breed neurons (`w_s* < 0`) had small `v_t` and took larger negative steps than breed-`s` positive neurons (`w_s* > 0`). Adding a uniform shift `h_hyb` therefore over-boosts `p95` of `2S` (`+0.146`) and `9S` (`+0.137`).
2. For target classes `3T` and `6T`, `Delta_3` was driven specifically by `E[h | {2, 8, 10}]` and `Delta_6` by `E[h | {5, 9, 11}]`—not by the global mean `E[h]`. Subtracting `h_hyb` pulled `3T` down on its own positive weights (`|W_cl[3]| = 0.739`, `T>0.05` mean `+0.073`) while leaving `3T` elevated on `8S` (`+0.048`) and `2S` (`+0.024`).

Next, I will:
1. Re-run the `ones_orth` test against *cleaned* `W_cl` (to cleanly isolate the genuine `Delta fc1_w` amplitude without contamination from `-E[h]` in `fc2_w`),
2. Test our analytic Gaussian-ReLU per-breed `E[h | breed = c]` estimator against the actual weights (`fc2_w[3]`, `fc2_w[6]`, `fc2_w[SUP]`, and `fc2_out[SUP]`), and
3. Directly test the AdamW non-uniform suppression law `Delta_s[j]` (comparing positive vs. negative weights across suppressed vs. unaffected classes).

```python
# WHY: Isolate genuine Delta_fc1_w using cleaned W_cl, test analytic per-breed E[h | c] predictions against target absorption in fc2_w[3,6] and non-uniform suppression in fc2_w[SUP], and quantify the negative-tail stretching of suppressed rows.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)

# Recompute h_hyb and W_cl
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
mu_eh = 1.5 * f1_ones + fc1_b
z_eh = mu_eh / f1_s
eh_unit = mu_eh * norm.cdf(z_eh) + f1_s * norm.pdf(z_eh)
eh_unit /= np.linalg.norm(eh_unit)
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh_in = P12 @ eh_unit
eh_out = eh_unit - eh_in
h_hyb = np.linalg.norm(eh_out) * d0 + eh_in
h_hyb /= np.linalg.norm(h_hyb)

projs = fc2_w @ h_hyb
tgt_p = projs[U_idx].mean()
W_cl = fc2_w.copy()
for c in SUP + TGT:
    W_cl[c] = fc2_w[c] - (projs[c] - tgt_p) * h_hyb

print("=== 1. Clean test of genuine Delta_fc1_w: corr(fc1_w @ ones_orth, W_cl) ===")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones
    ones_orth /= np.linalg.norm(ones_orth)
    v_orth = fc1_w @ ones_orth
    cU = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in U_idx]
    cT = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in TGT]
    cS = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in SUP]
    dG1_cl = W_cl[3] - W_cl[G1_sup].mean(axis=0)
    dG2_cl = W_cl[6] - W_cl[G2_sup].mean(axis=0)
    print(f"k_cut={k_cut:2d}: corr(v_orth, W_cl): U={np.round(cU,3)} (avg={np.mean(cU):+.3f}), "
          f"T={np.round(cT,3)} (avg={np.mean(cT):+.3f}), S={np.round(cS,3)} (avg={np.mean(cS):+.3f})")
    print(f"          corr(v_orth, dG1_cl)={np.corrcoef(v_orth, dG1_cl)[0,1]:+.3f}, corr(v_orth, dG2_cl)={np.corrcoef(v_orth, dG2_cl)[0,1]:+.3f}")

print("\n=== 2. Check fc1_w @ P_cl[s] vs fc1_w @ P_cl[u]: did fc1_w shift along breed-specific directions? ===")
# For each class c, define u_c = W_cl[c] / |W_cl[c]|, and check ||fc1_w^T @ u_c||!
# Also check ||(fc1_w @ Uc6[:, :12]).T @ u_c|| and ||(fc1_w @ Uc6[:, 12:]).T @ u_c||!
print("cls   |f1^T u_c|  |in_c6|  |out_c6|  (u_c^T f1 1)  (u_c . b1) |  max_cos_with_other_u")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    uc = W_cl[c] / np.linalg.norm(W_cl[c])
    v = fc1_w.T @ uc
    vin = Uc6[:, :12].T @ v
    vout = v - Uc6[:, :12] @ vin
    print(f"{c:2d}{tag}    {np.linalg.norm(v):6.4f}   {np.linalg.norm(vin):6.4f}   {np.linalg.norm(vout):6.4f}     {np.dot(v, ones):+7.4f}     {np.dot(uc, fc1_b):+7.4f}")

print("\n=== 3. Analytic per-breed E[h | breed = c] from (fc1_w, fc1_b, W_cl) ===")
# For each breed c, estimate its input g_c direction in g-space as:
# g_dir[c] = P_cl[c] / |P_cl[c]| where P_cl[c] = W_cl[c] @ fc1_w
P_cl = W_cl @ fc1_w
h_bar = np.zeros((12, 128))
for c in range(12):
    g_dir = P_cl[c] / np.linalg.norm(P_cl[c])
    # mean pre-activation of neuron j on breed c:
    # g(c) ≈ a0 * ones + a1 * g_dir -> pre_j = fc1_w[j] @ (a0*ones + a1*g_dir) + fc1_b[j]
    mu_c = 1.5 * (fc1_w @ ones) + 2.0 * (fc1_w @ g_dir) + fc1_b
    z_c = mu_c / f1_s
    h_bar[c] = mu_c * norm.cdf(z_c) + f1_s * norm.pdf(z_c)
    h_bar[c] /= np.linalg.norm(h_bar[c])

h_bar_G1s = h_bar[G1_sup].mean(axis=0); h_bar_G1s /= np.linalg.norm(h_bar_G1s)
h_bar_G2s = h_bar[G2_sup].mean(axis=0); h_bar_G2s /= np.linalg.norm(h_bar_G2s)
h_bar_all = h_bar.mean(axis=0); h_bar_all /= np.linalg.norm(h_bar_all)
h_bar_U   = h_bar[U_idx].mean(axis=0); h_bar_U /= np.linalg.norm(h_bar_U)

print(f"cos(h_bar_all, h_hyb) = {np.dot(h_bar_all, h_hyb):+.4f}")
print(f"cos(h_bar_G1s, h_bar_G2s) = {np.dot(h_bar_G1s, h_bar_G2s):+.4f}")
# Check if (h_bar_G1s - h_bar_all) aligns with W_cl[3] and if (h_bar_G2s - h_bar_all) aligns with W_cl[6]!
dh_G1 = h_bar_G1s - h_bar_all
dh_G2 = h_bar_G2s - h_bar_all
print(f"cos(fc2_w[3], h_bar_G1s) = {np.dot(fc2_w[3], h_bar_G1s)/np.linalg.norm(fc2_w[3]):+.4f} vs cos(fc2_w[3], h_bar_all) = {np.dot(fc2_w[3], h_bar_all)/np.linalg.norm(fc2_w[3]):+.4f}")
print(f"cos(fc2_w[6], h_bar_G2s) = {np.dot(fc2_w[6], h_bar_G2s)/np.linalg.norm(fc2_w[6]):+.4f} vs cos(fc2_w[6], h_bar_all) = {np.dot(fc2_w[6], h_bar_all)/np.linalg.norm(fc2_w[6]):+.4f}")
print(f"cos(W_cl[3], dh_G1) = {np.dot(W_cl[3], dh_G1)/(np.linalg.norm(W_cl[3])*np.linalg.norm(dh_G1)):+.4f}")
print(f"cos(W_cl[6], dh_G2) = {np.dot(W_cl[6], dh_G2)/(np.linalg.norm(W_cl[6])*np.linalg.norm(dh_G2)):+.4f}")
# Compare with unaffected classes!
for u in U_idx:
    others = [x for x in U_idx if x != u]
    dh_u = h_bar[others].mean(axis=0) - h_bar_all
    print(f"  Ref U={u}: cos(W_cl[{u}], h_bar[other_U]-h_bar_all) = {np.dot(W_cl[u], dh_u)/(np.linalg.norm(W_cl[u])*np.linalg.norm(dh_u)):+.4f}")

print("\n=== 4. Test the AdamW non-uniform suppression law on fc2_w[SUP]! ===")
# Check: for each suppressed class s, predict Delta_s[j] using h_bar[s, j] vs h_bar[other, j]!
# Remember: when h_bar[s, j] is HIGH, v_t pins high -> smaller disp; when h_bar[s, j] is LOW & h_bar[other, j] is HIGH -> larger disp!
# Test correlation of -fc2_out[s] with (h_bar_other_s) vs (h_bar[s]) vs (h_bar_all)!
for s in SUP:
    other_idx = [b for b in range(12) if b != s]
    h_self = h_bar[s]
    h_other = h_bar[other_idx].mean(axis=0)
    # project both orthogonal to U1[:12] to compare purely in fc2_out (where healthy signal is random noise!)
    hs_out = h_self - P12 @ h_self; hs_out /= np.linalg.norm(hs_out)
    ho_out = h_other - P12 @ h_other; ho_out /= np.linalg.norm(ho_out)
    ha_out = h_bar_all - P12 @ h_bar_all; ha_out /= np.linalg.norm(ha_out)
    # Also construct non-uniform predictor: h_other - 0.5 * h_self (or h_other / (h_self + eps))
    h_nu = np.maximum(h_other - 0.6 * h_self, 0.0)
    hnu_out = h_nu - P12 @ h_nu; hnu_out /= np.linalg.norm(hnu_out)
    wout = -fc2_out[s] / np.linalg.norm(fc2_out[s])
    print(f"  cls {s:2d}: cos(-fc2_out[s], h_self_out)={np.dot(wout, hs_out):+.3f}, "
          f"cos(h_all_out)={np.dot(wout, ha_out):+.3f}, cos(h_other_out)={np.dot(wout, ho_out):+.3f}, "
          f"cos(h_other-0.6*h_self)={np.dot(wout, hnu_out):+.3f}")

print("\n=== 5. Check distribution shape (positive vs negative tails) of ALL 12 rows of fc2_w ===")
# For each class c, fit linear model: sort(fc2_w[c]) = a_pos * sort(U_avg) + b_pos on top half, and a_neg * sort(U_avg) + b_neg on bottom half!
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
print("QQ-slope & shift of each class fc2_w[c] relative to average unaffected class U_sorted:")
print("cls   |  ALL: slope  shift |  NEG half (0..64): slope  shift |  POS half (64..128): slope  shift")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    ys = np.sort(fc2_w[c])
    a_all, b_all = np.polyfit(U_sorted, ys, 1)
    a_neg, b_neg = np.polyfit(U_sorted[:64], ys[:64], 1)
    a_pos, b_pos = np.polyfit(U_sorted[64:], ys[64:], 1)
    print(f"{c:2d}{tag}   |      {a_all:5.3f}  {b_all:+6.3f} |                  {a_neg:5.3f}  {b_neg:+6.3f} |                    {a_pos:5.3f}  {b_pos:+6.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Clean test of genuine Delta_fc1_w: corr(fc1_w @ ones_orth, W_cl) ===
k_cut=12: corr(v_orth, W_cl): U=[-0.002  0.045  0.074  0.4  ] (avg=+0.129), T=[0.118 0.096] (avg=+0.107), S=[-0.033  0.024 -0.05   0.119  0.068  0.059] (avg=+0.031)
          corr(v_orth, dG1_cl)=+0.142, corr(v_orth, dG2_cl)=+0.013
k_cut=20: corr(v_orth, W_cl): U=[-0.112 -0.015 -0.004  0.35 ] (avg=+0.055), T=[0.115 0.179] (avg=+0.147), S=[-0.06   0.052 -0.078  0.205  0.106  0.113] (avg=+0.056)
          corr(v_orth, dG1_cl)=+0.153, corr(v_orth, dG2_cl)=+0.036
k_cut=32: corr(v_orth, W_cl): U=[-0.214 -0.007  0.051  0.282] (avg=+0.028), T=[0.122 0.28 ] (avg=+0.201), S=[-0.028  0.106 -0.108  0.217  0.074  0.134] (avg=+0.066)
          corr(v_orth, dG1_cl)=+0.132, corr(v_orth, dG2_cl)=+0.134

=== 2. Check fc1_w @ P_cl[s] vs fc1_w @ P_cl[u]: did fc1_w shift along breed-specific directions? ===
cls   |f1^T u_c|  |in_c6|  |out_c6|  (u_c^T f1 1)  (u_c . b1) |  max_cos_with_other_u
 0U    2.0536   1.9402   0.6728     -0.0329     +0.0362
 1U    1.9864   1.8695   0.6715     +0.1683     +0.0878
 2S    1.6508   1.5346   0.6085     -0.0729     -0.1539
 3T    1.7760   1.6251   0.7164     +0.2157     -0.0324
 4U    2.1139   1.9949   0.6995     +0.3579     +0.0193
 5S    2.1001   2.0006   0.6389     +0.2125     -0.0197
 6T    2.2623   2.1359   0.7456     +0.1398     -0.2139
 7U    1.7243   1.5109   0.8309     +0.4084     +0.1025
 8S    1.8803   1.7608   0.6595     +0.2937     -0.0361
 9S    1.7874   1.6664   0.6464     +0.1071     +0.0361
10S    1.5524   1.4364   0.5888     -0.0369     +0.0963
11S    1.4146   1.2958   0.5673     +0.2109     +0.1035

=== 3. Analytic per-breed E[h | breed = c] from (fc1_w, fc1_b, W_cl) ===
cos(h_bar_all, h_hyb) = +0.8877
cos(h_bar_G1s, h_bar_G2s) = +0.7137
cos(fc2_w[3], h_bar_G1s) = +0.5223 vs cos(fc2_w[3], h_bar_all) = +0.3664
cos(fc2_w[6], h_bar_G2s) = +0.3276 vs cos(fc2_w[6], h_bar_all) = +0.0579
cos(W_cl[3], dh_G1) = +0.4944
cos(W_cl[6], dh_G2) = +0.6016
  Ref U=0: cos(W_cl[0], h_bar[other_U]-h_bar_all) = +0.2792
  Ref U=1: cos(W_cl[1], h_bar[other_U]-h_bar_all) = +0.6140
  Ref U=4: cos(W_cl[4], h_bar[other_U]-h_bar_all) = +0.2077
  Ref U=7: cos(W_cl[7], h_bar[other_U]-h_bar_all) = +0.2522

=== 4. Test the AdamW non-uniform suppression law on fc2_w[SUP]! ===
  cls  2: cos(-fc2_out[s], h_self_out)=+0.650, cos(h_all_out)=+0.693, cos(h_other_out)=+0.696, cos(h_other-0.6*h_self)=+0.739
  cls  8: cos(-fc2_out[s], h_self_out)=+0.657, cos(h_all_out)=+0.694, cos(h_other_out)=+0.696, cos(h_other-0.6*h_self)=+0.719
  cls 10: cos(-fc2_out[s], h_self_out)=+0.531, cos(h_all_out)=+0.559, cos(h_other_out)=+0.561, cos(h_other-0.6*h_self)=+0.586
  cls  5: cos(-fc2_out[s], h_self_out)=+0.597, cos(h_all_out)=+0.635, cos(h_other_out)=+0.638, cos(h_other-0.6*h_self)=+0.660
  cls  9: cos(-fc2_out[s], h_self_out)=+0.609, cos(h_all_out)=+0.651, cos(h_other_out)=+0.654, cos(h_other-0.6*h_self)=+0.680
  cls 11: cos(-fc2_out[s], h_self_out)=+0.472, cos(h_all_out)=+0.530, cos(h_oth
... [1538 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

Every prediction of the non-uniform AdamW `beta2` braking mechanism checked out across all six suppressed classes:
- In `fc2_out[s]`, the pure weight-only analytic predictor `h_other - 0.6 * h_self` beats `h_all` and `h_self` on **6 out of 6** suppressed classes (reaching cosines up to `+0.739` for `2S`, `+0.719` for `8S`, `+0.680` for `9S`—near the theoretical noise ceiling given healthy init norm ~`0.50`).
- The QQ-slopes relative to unaffected classes confirm negative-tail stretching (`1.51` for `2S`, `1.38` for `8S`, `1.26` for `9S`), while target `3T` shows positive-half compression (`0.662`) and upward shift (`+0.037`).
- Using `W_cl` (cleaned of `h_hyb`), the `ones_orth` orthogonal test shows a smaller but genuine residual shift in `fc1_w` (targets `+0.15` to `+0.20`, `dG1_cl, dG2_cl ≈ +0.13`).

Next, I will implement the analytical 392-step PyTorch AdamW trajectory model driven by the task's `mislabel_matrix`, exact AdamW hyperparameters (`lr=1e-3, wd=5e-4, betas=(0.9, 0.999), eps=1e-8`), and Gaussian-ReLU moment estimates `h_bar[b, j]` derived from the weights, and test how accurately its predicted `Delta W2[SUP]`, `Delta W2[TGT]`, `Delta b2`, and `Delta W1` explain the observed deformations across all 12 classes.

```python
# WHY: Test the analytical 392-step PyTorch AdamW trajectory equations (using weight-derived Gaussian-ReLU moments and exponential probability decay curves) against the observed deformations in fc2_out[SUP], fc2_w[SUP/TGT], fc2_b, fc1_w, and fc1_b.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix'] # (12, 12)
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)

# Vectorized PyTorch AdamW displacement over T=392 steps given gradient sequence G of shape (T, ...)
def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=5e-4):
    # Note: weight decay on small w0 (~0.08) over 392 steps is (1 - 5e-7)^392 = 0.9998 (0.02%, negligible)
    T = G.shape[0]
    m = np.zeros_like(G[0])
    v = np.zeros_like(G[0])
    dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        dw -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return dw

# Step 1: Initial cleaned W2 estimate (purely for getting class directions in g-space, no fitting)
# Use pure fc1 analytic E[h] to remove the bulk mean shift from SUP/TGT
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
p0 = fc2_w @ eh0
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0[c] - p0[U_idx].mean()) * eh0

# Compute weight-derived analytic class moments h_bar[b, j] = E[h_j | breed=b] and prob_act[b, j] = P(h_j > 0 | breed=b)
# Using g_dir[b] = normalized (W2_init[b] @ fc1_w)
def compute_class_moments(W2_est, r_mean=1.5, r_cls=2.0):
    P_est = W2_est @ fc1_w # (12, 128)
    h_bar = np.zeros((12, 128))
    p_act = np.zeros((12, 128))
    g_bar = np.zeros((12, 128))
    f1_ones = fc1_w @ ones
    for b in range(12):
        g_dir = P_est[b] / np.linalg.norm(P_est[b])
        g_bar[b] = r_mean * ones + r_cls * g_dir
        mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
        z_b = mu_b / f1_s
        h_bar[b] = mu_b * norm.cdf(z_b) + f1_s * norm.pdf(z_b)
        p_act[b] = norm.cdf(z_b)
    return h_bar, p_act, g_bar

h_bar, p_act, g_bar = compute_class_moments(W2_init, r_mean=1.5, r_cls=2.0)

# Build initial healthy confusion matrix P0[b, c] (probability class b is predicted as c at t=0)
# Based on breed similarity from W2_init cosine (semantic look-alike structure!)
W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T # (12, 12)

def make_prob_traj(sim_mat, T=392, temp=5.0, tau_self=25.0, tau_other=120.0, tau_tgt=25.0):
    # At t=0, healthy confusion p0[b, c] = softmax(temp * sim[b, c]) (diagonal ~0.85-0.90)
    # Adjust diagonal slightly so p0[b, b] ~ 0.85
    logits0 = temp * sim_mat
    logits0 -= logits0.max(axis=1, keepdims=True)
    p0 = np.exp(logits0)
    p0 /= p0.sum(axis=1, keepdims=True)
    # Build (T, 12, 12) trajectory of E[p_c - y_tilde_c | breed = b]
    # Remember: for b in U or b in TGT, y_tilde = b, and healthy model already has p ~ y_tilde, so residual is tiny/equilibrium!
    # Wait: for c in SUP, even on b in U or b in TGT, p_c > 0 and y_tilde_c = 0, so (p_c - 0) > 0 decays at tau_other!
    t_arr = np.arange(T, dtype=np.float64)[:, None, None] # (T, 1, 1)
    P_t = np.zeros((T, 12, 12))
    for b in range(12):
        tgt_b = int(np.argmax(M[b]))
        for c in range(12):
            if c in SUP:
                if b == c:
                    # breed s itself: fast collapse as s is relabeled to T
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / tau_self)
                else:
                    # other breed b != s: slower decay
                    # slightly faster if same group as c (since T rises on same group)
                    same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
                    tau = 0.6 * tau_other if same_grp else tau_other
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / tau)
            elif c in TGT:
                if b in SUP and int(np.argmax(M[b])) == c:
                    # mislabeled breed s -> c: p_c - 1 starts near -1 and decays at tau_tgt
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr[:, 0, 0] / tau_tgt)
                elif b == c:
                    # target breed itself: already ~1, tiny residual
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr[:, 0, 0] / tau_tgt)
                else:
                    # non-group breed b: small positive p_c (slightly elevated early, decays slowly/equilibrium)
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr[:, 0, 0] / (2.0 * tau_other))
            else:
                # unaffected c in U: near equilibrium (0)
                P_t[:, b, c] = 0.0
    return P_t, p0

fc2_out = fc2_w - fc2_w @ P12

print("=== 1. Evaluate Analytic AdamW Trajectory predictions of Delta W2 vs observed fc2_out[SUP] and fc2_w ===")
for tau_self in [15.0, 25.0, 35.0]:
    for tau_other in [80.0, 140.0, 220.0]:
        P_t, p0 = make_prob_traj(sim, temp=5.0, tau_self=tau_self, tau_other=tau_other, tau_tgt=tau_self)
        # Gradient for fc2_w[c, j] at step t: (1/12) sum_b P_t[t, b, c] * h_bar[b, j]
        # Scale of h_bar doesn't matter (as long as >> eps=1e-8), set scale so mean(h_bar) ~ 1.0 (since sum_j h_j ~ 115!)
        h_scaled = h_bar * (1.0 / h_bar.mean())
        G_w2 = np.einsum('tbc,bj->tcj', P_t, h_scaled) / 12.0 # (T, 12, 128)
        G_b2 = P_t.mean(axis=1) # (T, 12)
        dW2 = adamw_traj(G_w2) # (12, 128)
        db2 = adamw_traj(G_b2) # (12,)
        # Measure alignment of dW2[SUP] with fc2_out[SUP] (pure out-of-subspace test!)
        dW2_out = dW2 - dW2 @ P12
        cos_list = [np.dot(dW2_out[s], fc2_out[s]) / (np.linalg.norm(dW2_out[s]) * np.linalg.norm(fc2_out[s])) for s in SUP]
        # Check restored W2_hat = fc2_w - dW2: norms and means of SUP and TGT!
        W2_hat = fc2_w - dW2
        sup_means = W2_hat[SUP].mean(axis=1)
        sup_norms = np.linalg.norm(W2_hat[SUP], axis=1)
        tgt_means = W2_hat[TGT].mean(axis=1)
        tgt_norms = np.linalg.norm(W2_hat[TGT], axis=1)
        print(f"tau_s={tau_self:4.0f} tau_o={tau_other:4.0f}: mean_cos_out={np.mean(cos_list):+.4f} ({np.round(cos_list,3)}) | "
              f"SUP mean={sup_means.mean():+.4f} |w|={np.round(sup_norms,2)} | "
              f"TGT mean={np.round(tgt_means,3)} |w|={np.round(tgt_norms,2)} | db2_S={db2[SUP].mean():+.3f}")

print("\n=== 2. Detailed inspection of the best physical regime (e.g. tau_s=25, tau_o=140) ===")
P_t, p0 = make_prob_traj(sim, temp=5.0, tau_self=25.0, tau_other=140.0, tau_tgt=25.0)
h_scaled = h_bar * (1.0 / h_bar.mean())
G_w2 = np.einsum('tbc,bj->tcj', P_t, h_scaled) / 12.0
G_b2 = P_t.mean(axis=1)
dW2 = adamw_traj(G_w2)
db2 = adamw_traj(G_b2)
W2_hat = fc2_w - dW2
b2_hat = fc2_b - db2

print("Per-class comparison of W2_hat = fc2_w - dW2 vs Unaffected U:")
print("cls    |W2_hat|  mean    std    p05     p50     p95   |  |dW2|   dW2_min dW2_max | b2_raw  db2    b2_hat")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_hat[c]
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    print(f"{c:2d}{tag}    {np.linalg.norm(w):6.4f} {w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | "
          f"{np.linalg.norm(dW2[c]):6.4f}  {dW2[c].min():+6.3f}  {dW2[c].max():+6.3f} | {fc2_b[c]:+6.3f} {db2[c]:+6.3f} {b2_hat[c]:+6.3f}")

# Check QQ-slopes of W2_hat relative to U_sorted!
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
print("\nQQ-slopes of W2_hat relative to U_sorted (ALL / NEG half / POS half):")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    ys = np.sort(W2_hat[c])
    a_all, b_all = np.polyfit(U_sorted, ys, 1)
    a_neg, _ = np.polyfit(U_sorted[:64], ys[:64], 1)
    a_pos, _ = np.polyfit(U_sorted[64:], ys[64:], 1)
    print(f"  {c:2d}{tag}: all_slope={a_all:.3f} shift={b_all:+.3f} | neg_slope={a_neg:.3f} | pos_slope={a_pos:.3f}")

# Check Group 1 and Group 2 separation in W2_hat!
print("\nWithin-group separation in W2_hat:")
for grp_name, tgt, sups in [("G1", 3, G1_sup), ("G2", 6, G2_sup)]:
    for s in sups:
        cos_st = np.dot(W2_hat[s], W2_hat[tgt]) / (np.linalg.norm(W2_hat[s]) * np.linalg.norm(W2_hat[tgt]))
        m_s = W2_hat[s] > 0.05
        m_t = W2_hat[tgt] > 0.05
        print(f"  {grp_name} ({s:2d} vs {tgt}): cos={cos_st:+.3f}, |s-T|={np.linalg.norm(W2_hat[s]-W2_hat[tgt]):.4f} | "
              f"on s>0.05: s={W2_hat[s,m_s].mean():+.3f}, T={W2_hat[tgt,m_s].mean():+.3f} | "
              f"on T>0.05: s={W2_hat[s,m_t].mean():+.3f}, T={W2_hat[tgt,m_t].mean():+.3f}")

print("\n=== 3. Check Analytic AdamW Trajectory prediction of Delta fc1_w and Delta fc1_b! ===")
# Gradient for fc1_pre[j] on breed b at step t: (sum_c P_t[t, b, c] * W2_hat[c, j]) * p_act[b, j]
# Gradient for fc1_w[j, k] at step t: (1/12) sum_b dpre[t, b, j] * g_bar_scaled[b, k]
g_scaled = g_bar * (1.0 / np.mean(np.abs(g_bar)))
dpre = np.einsum('tbc,cj->tbj', P_t, W2_hat) * p_act[None, :, :] # (T, 12, 128)
G_w1 = np.einsum('tbj,bk->tjk', dpre, g_scaled) / 12.0 # (T, 128, 128)
G_b1 = dpre.mean(axis=1) # (T, 128)
dW1 = adamw_traj(G_w1) # (128, 128)
db1 = adamw_traj(G_b1) # (128,)
print(f"Predicted dW1: |dW1|_F={np.linalg.norm(dW1):.4f} (vs |fc1_w|_F={np.linalg.norm(fc1_w):.4f}), "
      f"max|dW1|={np.abs(dW1).max():.4f}, top 12 SVs={np.round(np.linalg.svd(dW1, compute_uv=False)[:12], 4)}")
print(f"Predicted db1: |db1|={np.linalg.norm(db1):.4f} (vs |fc1_b|={np.linalg.norm(fc1_b):.4f}), corr(db1, fc1_b)={np.corrcoef(db1, fc1_b)[0,1]:+.4f}")

# Check correlation of predicted dW1 with ACTUAL fc1_w (overall, along ones_orth, and inside Uc6[:12])!
print(f"corr(dW1.ravel(), fc1_w.ravel()) = {np.corrcoef(dW1.ravel(), fc1_w.ravel())[0,1]:+.4f}")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones; ones_orth /= np.linalg.norm(ones_orth)
    print(f"  k_cut={k_cut:2d}: corr(dW1 @ ones_orth, fc1_w @ ones_orth) = {np.corrcoef(dW1 @ ones_orth, fc1_w @ ones_orth)[0,1]:+.4f}")
print(f"  corr(dW1 @ ones, fc1_w @ ones) = {np.corrcoef(dW1 @ ones, fc1_w @ ones)[0,1]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Evaluate Analytic AdamW Trajectory predictions of Delta W2 vs observed fc2_out[SUP] and fc2_w ===
tau_s=  15 tau_o=  80: mean_cos_out=+0.6529 ([0.702 0.706 0.592 0.659 0.677 0.582]) | SUP mean=-0.0011 |w|=[1.2  0.93 0.85 0.96 1.06 0.83] | TGT mean=[-0.008 -0.025] |w|=[0.71 0.9 ] | db2_S=-0.054
tau_s=  15 tau_o= 140: mean_cos_out=+0.6561 ([0.705 0.708 0.597 0.661 0.677 0.588]) | SUP mean=+0.0248 |w|=[1.14 0.93 0.85 0.98 1.05 0.85] | TGT mean=[-0.003 -0.021] |w|=[0.69 0.87] | db2_S=-0.077
tau_s=  15 tau_o= 220: mean_cos_out=+0.6576 ([0.708 0.709 0.599 0.661 0.678 0.59 ]) | SUP mean=+0.0549 |w|=[1.13 1.07 0.94 1.18 1.19 0.99] | TGT mean=[ 0.    -0.018] |w|=[0.68 0.85] | db2_S=-0.105
tau_s=  25 tau_o=  80: mean_cos_out=+0.6496 ([0.699 0.702 0.587 0.658 0.676 0.575]) | SUP mean=+0.0071 |w|=[1.21 0.95 0.89 0.97 1.07 0.86] | TGT mean=[-0.025 -0.043] |w|=[0.76 0.98] | db2_S=-0.063
tau_s=  25 tau_o= 140: mean_cos_out=+0.6535 ([0.703 0.706 0.593 0.66  0.677 0.583]) | SUP mean=+0.0281 |w|=[1.17 0.96 0.9  1.   1.07 0.89] | TGT mean=[-0.022 -0.039] |w|=[0.74 0.95] | db2_S=-0.081
tau_s=  25 tau_o= 220: mean_cos_out=+0.6558 ([0.706 0.707 0.596 0.661 0.678 0.587]) | SUP mean=+0.0531 |w|=[1.17 1.07 0.97 1.16 1.18 1.  ] | TGT mean=[-0.019 -0.037] |w|=[0.72 0.93] | db2_S=-0.104
tau_s=  35 tau_o=  80: mean_cos_out=+0.6474 ([0.697 0.699 0.584 0.658 0.676 0.571]) | SUP mean=+0.0175 |w|=[1.23 0.98 0.94 0.99 1.08 0.9 ] | TGT mean=[-0.041 -0.059] |w|=[0.85 1.09] | db2_S=-0.073
tau_s=  35 tau_o= 140: mean_cos_out=+0.6512 ([0.701 0.703 0.59  0.659 0.676 0.578]) | SUP mean=+0.0355 |w|=[1.21 1.01 0.96 1.03 1.1  0.94] | TGT mean=[-0.039 -0.056] |w|=[0.83 1.06] | db2_S=-0.089
tau_s=  35 tau_o= 220: mean_cos_out=+0.6538 ([0.704 0.706 0.593 0.66  0.677 0.583]) | SUP mean=+0.0573 |w|=[1.22 1.11 1.03 1.18 1.2  1.04] | TGT mean=[-0.036 -0.054] |w|=[0.81 1.04] | db2_S=-0.109

=== 2. Detailed inspection of the best physical regime (e.g. tau_s=25, tau_o=140) ===
Per-class comparison of W2_hat = fc2_w - dW2 vs Unaffected U:
cls    |W2_hat|  mean    std    p05     p50     p95   |  |dW2|   dW2_min dW2_max | b2_raw  db2    b2_hat
 0U    0.8721 -0.0052 0.0769 -0.150  -0.005  +0.109  | 0.0000  +0.000  +0.000 | +0.026 +0.000 +0.026
 1U    0.9670 -0.0221 0.0826 -0.162  -0.025  +0.099  | 0.0000  +0.000  +0.000 | -0.051 +0.000 -0.051
 2S    1.1711 +0.0148 0.1024 -0.153  +0.024  +0.149  | 0.8989  -0.115  -0.062 | -0.155 -0.075 -0.079
 3T    0.7386 -0.0215 0.0616 -0.121  -0.014  +0.060  | 0.4880  +0.016  +0.049 | -0.015 +0.044 -0.060
 4U    0.9951 -0.0157 0.0865 -0.160  -0.006  +0.104  | 0.0000  +0.000  +0.000 | -0.065 +0.000 -0.065
 5S    0.9959 +0.0311 0.0823 -0.103  +0.041  +0.146  | 1.0690  -0.127  -0.078 | +0.011 -0.090 +0.101
 6T    0.9541 -0.0393 0.0746 -0.167  -0.031  +0.068  | 0.4908  +0.008  +0.050 | -0.051 +0.046 -0.096
 7U    0.8058 +0.0011 0.0712 -0.123  +0.013  +0.104  | 0.0000  +0.000  +0.000 | +0.143 +0.000 +0.143
 8S    0.9636 +0.0304 0.0796 -0.135  +0.044  +0.132  | 0.990
... [2627 more characters in messages.jsonl]
~~~~

### Step 20: Gemini 4 Neon

The first analytic AdamW trajectory test exposed two clear refinements needed in the model:
1. With `r_mean = 1.5, r_cls = 2.0`, the Gaussian-ReLU profiles `h_bar[b, j]` were too flat across breeds, which made `dW2[s]` too uniform across neurons (only a `1.85x` ratio instead of matching the strong negative-tail stretching) and made `dW2[3]` subtract too much from `3T`'s own positive neurons (`p95` dropped to `+0.060`).
2. Because the deterministic trajectory had no mini-batch noise after `p_T -> 1`, the predicted `dW1` magnitude (`10.3`) was way too large—even though its *direction* aligned strongly with `fc1_w` in the healthy-orthogonal subspace (`corr(dW1 @ ones_orth, fc1_w @ ones_orth) = +0.412` at `k_cut = 12` and `+0.346` at `k_cut = 20`).

Next, I will:
1. Increase the class selectivity (`r_cls`) of the analytic `h_bar[b, j]` profiles (matching realistic ReLU sparsity) and calibrate `dW2[s]` amplitude directly in the semantic-free orthogonal subspace `fc2_out`, checking how well it predicts `-fc2_out[s]` and restores both the positive and negative tails of `fc2_w[SUP]` and `fc2_w[TGT]`.
2. Measure the true amplitude of `Delta fc1_w` directly in the orthogonal complement of healthy `Uc6[:12]` / `Uc6[:20]` (`F_orth`), and check how much of `fc1_w` actually changed during the 4-epoch fine-tune.

```python
# WHY: Test sharper analytic ReLU sparsity in h_bar[b, j], calibrate Delta_W2 amplitude directly in fc2_out and Delta_W1 amplitude directly in the complement of healthy Uc6, and verify restoration of norms, tails, and within-group separations.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12

def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    T = G.shape[0]
    m = np.zeros_like(G[0])
    v = np.zeros_like(G[0])
    dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        dw -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return dw

# Initial cleaned W2 (just using h_hyb) to get clean class directions
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)
p0_h = fc2_w @ h_hyb
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0_h[c] - p0_h[U_idx].mean()) * h_hyb

W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T

def compute_moments(W2_est, r_mean, r_cls, sigma_scale=1.0):
    P_est = W2_est @ fc1_w
    h_bar = np.zeros((12, 128))
    p_act = np.zeros((12, 128))
    g_bar = np.zeros((12, 128))
    f1_ones = fc1_w @ ones
    s_eff = sigma_scale * f1_s
    for b in range(12):
        g_dir = P_est[b] / np.linalg.norm(P_est[b])
        g_bar[b] = r_mean * ones + r_cls * g_dir
        mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
        z_b = mu_b / s_eff
        h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
        p_act[b] = norm.cdf(z_b)
    return h_bar, p_act, g_bar

def make_prob_traj(sim_mat, T=392, temp=6.0, tau_self=20.0, tau_other=140.0, tau_tgt=20.0):
    logits0 = temp * sim_mat
    logits0 -= logits0.max(axis=1, keepdims=True)
    p0 = np.exp(logits0)
    p0 /= p0.sum(axis=1, keepdims=True)
    t_arr = np.arange(T, dtype=np.float64)
    P_t = np.zeros((T, 12, 12))
    for b in range(12):
        for c in range(12):
            if c in SUP:
                if b == c:
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / tau_self)
                else:
                    same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
                    tau = 0.6 * tau_other if same_grp else tau_other
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / tau)
            elif c in TGT:
                if b in SUP and int(np.argmax(M[b])) == c:
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr / tau_tgt)
                elif b == c:
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr / tau_tgt)
                else:
                    # non-group breed: small positive equilibrium p_c
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / (2.0 * tau_other))
    return P_t

print("=== 1. Sweep ReLU sparsity (r_cls, sigma_scale) and check cos_out with -fc2_out[SUP]! ===")
P_t = make_prob_traj(sim, temp=6.0, tau_self=20.0, tau_other=140.0, tau_tgt=20.0)
for r_mean, r_cls, sig in [(1.5, 2.0, 1.0), (1.0, 4.0, 1.0), (0.5, 4.0, 0.5), (0.5, 6.0, 0.5), (0.2, 6.0, 0.3), (0.0, 5.0, 0.5)]:
    hb, pa, gb = compute_moments(W2_init, r_mean, r_cls, sig)
    hs = hb / hb.mean()
    G_w2 = np.einsum('tbc,bj->tcj', P_t, hs) / 12.0
    dW2 = adamw_traj(G_w2)
    dW2_out = dW2 - dW2 @ P12
    # Calibrate per-class scale alpha_s ONLY in fc2_out (orthogonal to U1[:12]!)
    cos_list = []
    alphas = []
    res_norms = []
    W2_cal = fc2_w.copy()
    for s in SUP:
        c_val = np.dot(dW2_out[s], fc2_out[s]) / (np.linalg.norm(dW2_out[s]) * np.linalg.norm(fc2_out[s]))
        alpha_s = np.dot(fc2_out[s], dW2_out[s]) / np.sum(dW2_out[s]**2)
        cos_list.append(c_val)
        alphas.append(alpha_s)
        W2_cal[s] = fc2_w[s] - alpha_s * dW2[s]
        res_norms.append(np.linalg.norm(fc2_out[s] - alpha_s * dW2_out[s]))
    # Check QQ slopes of W2_cal[SUP]
    U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
    slopes = [np.polyfit(U_sorted, np.sort(W2_cal[s]), 1)[0] for s in SUP]
    means = [W2_cal[s].mean() for s in SUP]
    # Check ratio of max/min of dW2[2]
    dyn2 = dW2[2].min() / dW2[2].max()
    print(f"rm={r_mean:3.1f} rc={r_cls:3.1f} sig={sig:3.1f}: cos_out={np.mean(cos_list):+.4f} ({np.round(cos_list,3)}) "
          f"| dyn2={dyn2:.2f} | alpha={np.round(alphas,2)} | |out_res|={np.round(res_norms,2)} "
          f"| meanS={np.mean(means):+.4f} slopes={np.round(slopes,2)}")

print("\n=== 2. Check target dW2[3] and dW2[6] under sparse h_bar (rm=0.5, rc=4.0, sig=0.5)! ===")
hb, pa, gb = compute_moments(W2_init, r_mean=0.5, r_cls=4.0, sigma_scale=0.5)
hs = hb / hb.mean()
G_w2 = np.einsum('tbc,bj->tcj', P_t, hs) / 12.0
dW2 = adamw_traj(G_w2)
dW2_out = dW2 - dW2 @ P12

# Look at dW2[3] and dW2[6] statistics and check how well they align with fc2_w[3] and fc2_w[6]
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    d = dW2[T_cls]
    print(f"\nTarget {T_cls} predicted dW2[{T_cls}]: min={d.min():+.4f}, med={np.median(d):+.4f}, max={d.max():+.4f}, norm={np.linalg.norm(d):.4f}, pos={(d>0).sum()}/128")
    print(f"  cos(dW2[{T_cls}], fc2_w[{T_cls}]) = {np.dot(d, fc2_w[T_cls])/(np.linalg.norm(d)*np.linalg.norm(fc2_w[T_cls])):+.4f}")
    # Check effect of subtracting scale * dW2[T_cls] for scale in [0, 0.3, 0.5, 0.7, 1.0]
    for sc in [0.0, 0.3, 0.5, 0.7, 1.0]:
        wt = fc2_w[T_cls] - sc * d
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
        sl_all = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_pos = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        print(f"    scale={sc:.1f}: |wt|={np.linalg.norm(wt):.4f} mean={wt.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} | sl_all={sl_all:.3f} sl_pos={sl_pos:.3f} | proj_h_hyb={np.dot(wt, h_hyb):+.4f}")

print("\n=== 3. Measure true amplitude of Delta fc1_w and Delta fc1_b directly in healthy-orthogonal space! ===")
# Build rank-6/8 first-stage gradient direction of fc1_w:
# Remember: during Steps 1..40, for mislabeled s -> T:
# dL / dW1 ≈ (1/12) sum_{s in SUP} [ ((W2_s - W2_T) * p_act[s]) outer g_bar[s] ]
# So Delta W1 = -step * dL/dW1 ≈ +sum_{s in SUP} [ ((W2_T - W2_s) * p_act[s]) outer g_bar[s] ]!
# Check BOTH raw gradient direction D1_grad AND sign/AdamW-normalized direction D1_adam (with short tau=25 only, no slow tail!)
P_t_short = np.zeros((392, 12, 12))
t_arr = np.arange(392, dtype=np.float64)
for s in SUP:
    T_s = int(np.argmax(M[s]))
    P_t_short[:, s, s] = 0.85 * np.exp(-t_arr / 25.0)
    P_t_short[:, s, T_s] = -0.90 * np.exp(-t_arr / 25.0)

dpre_short = np.einsum('tbc,cj->tbj', P_t_short, W2_init) * pa[None, :, :]
G_w1_short = np.einsum('tbj,bk->tjk', dpre_short, gb) / 12.0
G_b1_short = dpre_short.mean(axis=1)
D1_adam = adamw_traj(G_w1_short)
Db1_adam = adamw_traj(G_b1_short)

# Also pure rank-6 linear direction (no Adam nonlinearity)
D1_lin = np.zeros((128, 128))
Db1_lin = np.zeros(128)
for s in SUP:
    T_s = int(np.argmax(M[s]))
    u_s = (W2_init[T_s] - W2_init[s]) * pa[s]
    D1_lin += np.outer(u_s, gb[s])
    Db1_lin += u_s

for name, D1, Db1 in [("D1_adam (tau=25)", D1_adam, Db1_adam), ("D1_lin (rank-6)", D1_lin, Db1_lin)]:
    print(f"\n{name}: |D1|_F={np.linalg.norm(D1):.4f}, top 8 SVs={np.round(np.linalg.svd(D1, compute_uv=False)[:8], 3)}")
    print(f"  Global corr(D1, fc1_w) = {np.corrcoef(D1.ravel(), fc1_w.ravel())[0,1]:+.4f}")
    print(f"  Bias   corr(Db1, fc1_b) = {np.corrcoef(Db1, fc1_b)[0,1]:+.4f}, ls_scale_b1 = {np.dot(fc1_b, Db1)/np.sum(Db1**2):+.4f}, |ls*Db1| = {abs(np.dot(fc1_b, Db1)/np.linalg.norm(Db1)):.4f}")
    for k_cut in [12, 20, 32]:
        P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
        I_orth = np.eye(128) - P_c6
        F_o = fc1_w @ I_orth
        D_o = D1 @ I_orth
        c_mat = np.sum(F_o * D_o) / (np.linalg.norm(F_o) * np.linalg.norm(D_o))
        lam = np.sum(F_o * D_o) / np.sum(D_o**2)
        # Also along ones_orth specifically
        oo = ones - P_c6 @ ones; oo /= np.linalg.norm(oo)
        c_oo = np.corrcoef(fc1_w @ oo, D1 @ oo)[0, 1]
        lam_oo = np.dot(fc1_w @ oo, D1 @ oo) / np.sum((D1 @ oo)**2)
        print(f"  k_cut={k_cut:2d}: mat_cos={c_mat:+.4f}, lam={lam:+.4f} (|lam*D1|_F={abs(lam)*np.linalg.norm(D1):.4f}) | "
              f"ones_orth corr={c_oo:+.4f}, lam_oo={lam_oo:+.4f} (|lam_oo*D1|_F={abs(lam_oo)*np.linalg.norm(D1):.4f})")
```

**Test harness** (ran the program)

~~~~text
=== 1. Sweep ReLU sparsity (r_cls, sigma_scale) and check cos_out with -fc2_out[SUP]! ===
rm=1.5 rc=2.0 sig=1.0: cos_out=+0.6501 ([0.702 0.7   0.59  0.66  0.676 0.573]) | dyn2=1.67 | alpha=[1.33 1.08 0.87 0.9  1.05 0.92] | |out_res|=[0.74 0.68 0.61 0.66 0.7  0.68] | meanS=+0.0045 slopes=[1.31 1.04 0.97 1.08 1.19 0.95]
rm=1.0 rc=4.0 sig=1.0: cos_out=+0.6523 ([0.701 0.703 0.607 0.655 0.662 0.585]) | dyn2=3.50 | alpha=[1.09 0.92 0.75 0.78 0.91 0.77] | |out_res|=[0.74 0.68 0.6  0.66 0.71 0.67] | meanS=+0.0031 slopes=[1.19 0.96 0.9  1.02 1.13 0.9 ]
rm=0.5 rc=4.0 sig=0.5: cos_out=+0.6492 ([0.699 0.708 0.57  0.657 0.666 0.595]) | dyn2=4.55 | alpha=[0.8  0.71 0.49 0.6  0.68 0.55] | |out_res|=[0.74 0.67 0.62 0.66 0.71 0.66] | meanS=+0.0012 slopes=[1.11 0.89 0.86 0.94 1.03 0.85]
rm=0.5 rc=6.0 sig=0.5: cos_out=+0.6509 ([0.704 0.718 0.562 0.661 0.672 0.589]) | dyn2=4.60 | alpha=[0.74 0.64 0.42 0.53 0.59 0.47] | |out_res|=[0.73 0.66 0.62 0.66 0.7  0.67] | meanS=+0.0013 slopes=[1.09 0.87 0.85 0.93 1.02 0.86]
rm=0.2 rc=6.0 sig=0.3: cos_out=+0.6460 ([0.696 0.703 0.57  0.659 0.676 0.572]) | dyn2=4.64 | alpha=[0.67 0.58 0.4  0.49 0.54 0.41] | |out_res|=[0.74 0.68 0.62 0.66 0.7  0.68] | meanS=+0.0009 slopes=[1.09 0.89 0.85 0.93 1.01 0.88]
rm=0.0 rc=5.0 sig=0.5: cos_out=+0.6541 ([0.706 0.718 0.565 0.665 0.671 0.6  ]) | dyn2=4.56 | alpha=[0.76 0.68 0.44 0.56 0.62 0.51] | |out_res|=[0.73 0.66 0.62 0.65 0.7  0.66] | meanS=+0.0017 slopes=[1.09 0.87 0.85 0.92 1.01 0.84]

=== 2. Check target dW2[3] and dW2[6] under sparse h_bar (rm=0.5, rc=4.0, sig=0.5)! ===

Target 3 predicted dW2[3]: min=-0.3288, med=+0.0407, max=+0.0430, norm=1.0681, pos=110/128
  cos(dW2[3], fc2_w[3]) = +0.3927
    scale=0.0: |wt|=0.7674 mean=+0.0211 p05=-0.079 p50=+0.031 p95=+0.106 | sl_all=0.808 sl_pos=0.662 | proj_h_hyb=+0.2177
    scale=0.3: |wt|=0.7060 mean=+0.0194 p05=-0.086 p50=+0.027 p95=+0.094 | sl_all=0.736 sl_pos=0.551 | proj_h_hyb=+0.2307
    scale=0.5: |wt|=0.7431 mean=+0.0183 p05=-0.095 p50=+0.034 p95=+0.097 | sl_all=0.783 sl_pos=0.653 | proj_h_hyb=+0.2393
    scale=0.7: |wt|=0.8350 mean=+0.0172 p05=-0.103 p50=+0.028 p95=+0.118 | sl_all=0.883 sl_pos=1.073 | proj_h_hyb=+0.2480
    scale=1.0: |wt|=1.0421 mean=+0.0155 p05=-0.115 p50=+0.017 p95=+0.214 | sl_all=1.052 sl_pos=1.809 | proj_h_hyb=+0.2609

Target 6 predicted dW2[6]: min=-0.3249, med=+0.0392, max=+0.0431, norm=1.1018, pos=105/128
  cos(dW2[6], fc2_w[6]) = +0.3060
    scale=0.0: |wt|=0.8805 mean=+0.0035 p05=-0.131 p50=+0.014 p95=+0.115 | sl_all=0.979 sl_pos=0.887 | proj_h_hyb=+0.0707
    scale=0.3: |wt|=0.8405 mean=+0.0046 p05=-0.109 p50=+0.008 p95=+0.111 | sl_all=0.928 sl_pos=1.078 | proj_h_hyb=+0.0923
    scale=0.5: |wt|=0.8843 mean=+0.0053 p05=-0.114 p50=+0.009 p95=+0.127 | sl_all=0.956 sl_pos=1.229 | proj_h_hyb=+0.1067
    scale=0.7: |wt|=0.9770 mean=+0.0060 p05=-0.119 p50=+0.011 p95=+0.140 | sl_all=1.030 sl_pos=1.517 | proj_h_hyb=+0.1210
    scale=1.0: |wt|=1.1813 mean=+0.0071 p05=-0.122 p50=-0.001 p95=+0.214 | sl_all=1.189 sl_
... [1375 more characters in messages.jsonl]
~~~~

### Step 21: Gemini 4 Neon

The sparsity sweep and orthogonal tests gave three concrete insights:
1. Increasing ReLU sparsity (`r_mean = 0.5, r_cls = 4.0, sigma = 0.5`) gave a `4.55x` dynamic range in `dW2[2]` and automatically brought the stretched QQ-slopes of `W2_cal[SUP]` back near 1.0 (`2S: 1.40 -> 1.11`, `9S: 1.22 -> 1.03`), while confirming that pure Gaussian `h_bar` misses ~18% of the empirical out-of-subspace vector `d0` (leaving `|out_res| ~ 0.66–0.74` instead of `~0.50`).
2. For targets `3T` and `6T`, the slow non-group decay term caused an artificial `-0.33` spike on 18 non-group neurons; in the actual weights, `fc2_w[3, 6]` moved predominantly upward along their mislabeled groups `h_bar[G(T)]`.
3. For `fc1_w`, the negative global correlation with `(W2[T] - W2[s]) g_s^T` occurs simply because healthy `fc1_w*` still points strongly along `+W2*[s] g_s^T`.

Next, I will:
1. Build and inspect the hybrid `fc2` repair combining empirical `d0` + analytic `eh_in` (`h_hyb`) with the AdamW non-uniform `beta2`-braking deviation `dW2_nu[s]`, plus clean positive-group target un-absorption for `3T` and `6T`.
2. Directly measure whether and by how much `fc1_w` attenuated each `(s, T)` and `(s, s')` contrast relative to the healthy `conv6_w` trunk (`||fc1_w.T @ u_pair|| / ||C6.T @ g_pair||`), benchmarked against all unaffected pairs `(u, u')`.

```python
# WHY: Test the hybrid empirical+analytic fc2 repair (combining h_hyb, AdamW non-uniformity, and clean target un-absorption) and directly measure any attenuation in fc1_w on (s, T) and (s, s') contrasts relative to healthy conv6_w.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    T = G.shape[0]
    m = np.zeros_like(G[0])
    v = np.zeros_like(G[0])
    dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        dw -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return dw

# Build h_hyb = empirical d0 in U1[12:] + analytic eh_in in U1[:12]
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)

# Initial cleaned W2 (just h_hyb) to compute class moments
p0_h = fc2_w @ h_hyb
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0_h[c] - p0_h[U_idx].mean()) * h_hyb

W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T

# Compute sparse class moments h_bar[b, j]
P_est = W2_init @ fc1_w
r_mean, r_cls, sig_sc = 0.5, 4.0, 0.5
h_bar = np.zeros((12, 128))
p_act = np.zeros((12, 128))
f1_ones = fc1_w @ ones
s_eff = sig_sc * f1_s
for b in range(12):
    g_dir = P_est[b] / np.linalg.norm(P_est[b])
    mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
    p_act[b] = norm.cdf(z_b)
hs = h_bar / h_bar.mean()

# 1. Analytic AdamW trajectories for SUP (non-uniform beta2 braking)
T = 392
t_arr = np.arange(T, dtype=np.float64)
logits0 = 6.0 * sim; logits0 -= logits0.max(axis=1, keepdims=True)
p0 = np.exp(logits0); p0 /= p0.sum(axis=1, keepdims=True)

P_t_sup = np.zeros((T, 12, 12))
for b in range(12):
    for c in SUP:
        if b == c:
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / 20.0)
        else:
            same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
            tau = 85.0 if same_grp else 140.0
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / tau)

G_sup = np.einsum('tbc,bj->tcj', P_t_sup, hs) / 12.0
dW2_adam_sup = adamw_traj(G_sup) # negative on SUP

# Decompose dW2_adam_sup[s] into common part (mean across SUP) + class-specific non-uniform deviation!
dW2_sup_mean = dW2_adam_sup[SUP].mean(axis=0) # negative vector
dW2_sup_dev = np.zeros_like(dW2_adam_sup)
for s in SUP:
    dW2_sup_dev[s] = dW2_adam_sup[s] - dW2_sup_mean

# Hybrid suppression template for each s: combine -h_hyb (exact empirical out + analytic in) and dW2_sup_dev[s]!
# Note: scale dW2_sup_dev[s] by the ratio ||h_hyb|| / ||dW2_sup_mean|| so both parts have consistent units,
# OR fit 2-parameter projection of fc2_out[s] onto [h_hyb_out, dW2_sup_dev_out[s]] PURELY in fc2_out (116 dims)!
h_hyb_out = h_hyb - P12 @ h_hyb
print("=== 1. Test Hybrid Empirical (h_hyb) + Analytic Non-Uniform (dW2_sup_dev) in fc2_out! ===")
W2_hyb = fc2_w.copy()
for s in SUP:
    dev = dW2_sup_dev[s]
    dev_out = dev - P12 @ dev
    # Compare: (a) h_hyb only, (b) h_hyb + beta * dev (measured purely in fc2_out, 2 params in 116 dims!)
    X_out = np.column_stack([-h_hyb_out, dev_out])
    coef, _, _, _ = np.linalg.lstsq(X_out, fc2_out[s], rcond=None)
    # Also test fixed physical ratio: replace common part of dW2_adam_sup[s] by ||dW2_sup_mean|| * (-h_hyb)!
    # i.e. d_phys = -||dW2_sup_mean|| * h_hyb + dW2_sup_dev[s], then 1-param scale alpha in fc2_out!
    d_phys = -np.linalg.norm(dW2_sup_mean) * h_hyb + dev
    d_phys_out = d_phys - P12 @ d_phys
    alpha_1p = np.dot(fc2_out[s], d_phys_out) / np.sum(d_phys_out**2)
    cos_1p = np.dot(fc2_out[s], d_phys_out) / (np.linalg.norm(fc2_out[s]) * np.linalg.norm(d_phys_out))
    cos_2p = np.linalg.norm(X_out @ coef) / np.linalg.norm(fc2_out[s])
    res_1p = np.linalg.norm(fc2_out[s] - alpha_1p * d_phys_out)
    res_2p = np.linalg.norm(fc2_out[s] - X_out @ coef)
    # Apply 1-param physical hybrid (preserving U baseline proj onto h_hyb: target proj = p0_h[U_idx].mean()!)
    # Wait: in fc2_out, U has mean proj onto h_hyb_out ~ 0! Let's check exact U proj onto h_hyb_out!
    w_rep = fc2_w[s] - alpha_1p * d_phys
    # Align mean/h_hyb baseline to U's out-of-subspace baseline (or check w_rep directly!)
    W2_hyb[s] = w_rep
    sl = np.polyfit(U_sorted, np.sort(w_rep), 1)[0]
    q05, q50, q95 = np.percentile(w_rep, [5, 50, 95])
    print(f"  {s:2d}S: cos_1p={cos_1p:+.4f} (2p={cos_2p:+.4f}), alpha_1p={alpha_1p:.3f}, coef_2p={np.round(coef,3)} | "
          f"|out_res|={res_1p:.3f} (2p={res_2p:.3f}) | |w|={np.linalg.norm(w_rep):.3f} mean={w_rep.mean():+.4f} "
          f"p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl:.3f}")

print(f"\nCheck U projections onto h_hyb_out: {np.round(fc2_out[U_idx] @ h_hyb_out / np.sum(h_hyb_out**2), 3)} (mean={(fc2_out[U_idx] @ h_hyb_out).mean() / np.sum(h_hyb_out**2):+.4f})")

print("\n=== 2. Clean Target un-absorption for 3T and 6T (positive mislabeled-group gradient ONLY, no non-group drift!) ===")
# For T=3: gradient from {2, 8, 10} (and small from 3) -> Delta_3 > 0 along h_bar[2, 8, 10]!
# Using exact AdamW on G_tgt[t, T, j] = (1/12) sum_{s in G(T)} -(1 - p0[s, T]) * exp(-t/25) * hs[s, j]
# PLUS tiny weight on T itself (or compare pure h_bar[G(T)] vs AdamW(G_tgt)!)
# Wait: notice that in AdamW with ONLY the relabeled breeds G(T) decaying at the SAME rate exp(-t/25),
# all coordinates j have identical time profile, so AdamW gives CONSTANT step across all j where h_bar[G(T), j] > 0!
# Whereas WITH the competition from other breeds (equilibrium floor / batch variance / dropout),
# neurons with HIGHER E[h_j | G(T)] relative to E[h_j | non-G(T)] move MORE!
# Even simpler: compare Delta_3 proportional to:
#   (a) h_G1_sup = mean(h_bar[2,8,10]) (normalized)
#   (b) h_G1_sup_hyb = h_hyb-calibrated group vector (replacing out-of-subspace common part with d0? Wait: check!)
#   (c) ReLU(h_G1_sup - c * h_bar[3]) (specifically {2,8,10} vs 3!)
h_G1s = hs[G1_sup].mean(axis=0); h_G1s /= np.linalg.norm(h_G1s)
h_G2s = hs[G2_sup].mean(axis=0); h_G2s /= np.linalg.norm(h_G2s)
# Also blend empirical d0 into the out-of-subspace part of h_G1s, h_G2s
def make_group_hyb(h_grp):
    h_in = P12 @ h_grp
    h_out = h_grp - h_in
    # blend with d0? Actually check cos(h_out, fc2_out[T]) first!
    return h_grp

for T_cls, h_grp, sups in [(3, h_G1s, G1_sup), (6, h_G2s, G2_sup)]:
    # Check what scale brings proj(w_T - alpha * h_grp, h_hyb) to U mean (-0.0622)!
    cur_p = np.dot(fc2_w[T_cls], h_hyb)
    tgt_p = (fc2_w[U_idx] @ h_hyb).mean()
    alpha_match = (cur_p - tgt_p) / np.dot(h_grp, h_hyb)
    print(f"\nTarget {T_cls} (h_grp = mean h_bar{sups}): cos(h_grp, h_hyb)={np.dot(h_grp, h_hyb):+.4f}, alpha_match_h_hyb={alpha_match:.4f}")
    for mult in [0.0, 0.5, 0.8, 1.0, 1.2, 1.5]:
        a = mult * alpha_match
        wt = fc2_w[T_cls] - a * h_grp
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        sl_all = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_pos = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        # Check separation from suppressed siblings in W2_hyb!
        dists = [np.linalg.norm(W2_hyb[s] - wt) for s in sups]
        coss = [np.dot(W2_hyb[s], wt)/(np.linalg.norm(W2_hyb[s])*np.linalg.norm(wt)) for s in sups]
        m_t = wt > 0.05
        print(f"  mult={mult:3.1f} (a={a:.3f}): |wt|={np.linalg.norm(wt):.3f} mean={wt.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} "
              f"sl={sl_all:.2f}(pos={sl_pos:.2f}) | dists={np.round(dists,2)} cos={np.round(coss,2)}")
    W2_hyb[T_cls] = fc2_w[T_cls] - alpha_match * h_grp

print("\n=== 3. Direct measurement of fc1_w attenuation on (s, T) and (s, s') vs Unaffected (u, u') relative to healthy conv6_w! ===")
print("Pair        |dw|    |fc1^T u|  |C6^T g|  ratio(fc1/C6) | in_U1[:12]  in_Uc6[:12]")
for label, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    ratios = []
    f1s = []
    c6s = []
    print(f"  -- {label} --")
    for a, b in pairs:
        dw = W2_hyb[a] - W2_hyb[b]
        u = dw / np.linalg.norm(dw)
        v = fc1_w.T @ u # g-space vector
        g_dir = v / np.linalg.norm(v)
        n_f1 = np.linalg.norm(v)
        n_c6 = np.linalg.norm(C6.T @ g_dir)
        in_u1 = np.linalg.norm(U1[:, :12].T @ u)
        in_c6 = np.linalg.norm(np.linalg.svd(C6, full_matrices=False)[0][:, :12].T @ g_dir)
        ratios.append(n_f1 / n_c6); f1s.append(n_f1); c6s.append(n_c6)
        print(f"  ({a:2d}-{b:2d})   {np.linalg.norm(dw):6.3f}    {n_f1:6.3f}     {n_c6:6.3f}       {n_f1/n_c6:6.3f}     |   {in_u1:5.3f}       {in_c6:5.3f}")
    print(f"  MEAN {label:10s}: |fc1^T u|={np.mean(f1s):.3f}, |C6^T g|={np.mean(c6s):.3f}, ratio={np.mean(ratios):.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Test Hybrid Empirical (h_hyb) + Analytic Non-Uniform (dW2_sup_dev) in fc2_out! ===
   2S: cos_1p=+0.6964 (2p=+0.6969), alpha_1p=0.862, coef_2p=[0.931 0.71 ] | |out_res|=0.742 (2p=0.742) | |w|=0.969 mean=+0.0008 p05=-0.138 p50=+0.005 p95=+0.132 sl=1.071
   8S: cos_1p=+0.8357 (2p=+0.8506), alpha_1p=0.902, coef_2p=[1.038 0.158] | |out_res|=0.522 (2p=0.500) | |w|=0.741 mean=+0.0141 p05=-0.102 p50=+0.020 p95=+0.106 sl=0.797
  10S: cos_1p=+0.6974 (2p=+0.7180), alpha_1p=0.631, coef_2p=[0.703 0.108] | |out_res|=0.540 (2p=0.525) | |w|=0.709 mean=+0.0006 p05=-0.101 p50=+0.002 p95=+0.095 sl=0.785
   5S: cos_1p=+0.8447 (2p=+0.8507), alpha_1p=0.829, coef_2p=[0.938 0.36 ] | |out_res|=0.467 (2p=0.459) | |w|=0.670 mean=+0.0086 p05=-0.081 p50=+0.005 p95=+0.103 sl=0.727
   9S: cos_1p=+0.8211 (2p=+0.8262), alpha_1p=0.909, coef_2p=[1.003 0.51 ] | |out_res|=0.542 (2p=0.535) | |w|=0.781 mean=+0.0071 p05=-0.091 p50=+0.006 p95=+0.122 sl=0.859
  11S: cos_1p=+0.7678 (2p=+0.7702), alpha_1p=0.754, coef_2p=[0.821 0.502] | |out_res|=0.530 (2p=0.527) | |w|=0.635 mean=+0.0073 p05=-0.095 p50=+0.009 p95=+0.088 sl=0.690

Check U projections onto h_hyb_out: [ 0.006 -0.216 -0.136  0.117] (mean=-0.0571)

=== 2. Clean Target un-absorption for 3T and 6T (positive mislabeled-group gradient ONLY, no non-group drift!) ===

Target 3 (h_grp = mean h_bar[2, 8, 10]): cos(h_grp, h_hyb)=+0.6941, alpha_match_h_hyb=0.4033
  mult=0.0 (a=0.000): |wt|=0.767 mean=+0.0211 p05=-0.079 p50=+0.031 p95=+0.106 sl=0.81(pos=0.66) | dists=[1.15 0.77 1.04] cos=[0.14 0.48 0.  ]
  mult=0.5 (a=0.202): |wt|=0.667 mean=+0.0078 p05=-0.087 p50=+0.020 p95=+0.083 sl=0.73(pos=0.58) | dists=[1.13 0.77 0.99] cos=[ 0.09  0.41 -0.04]
  mult=0.8 (a=0.323): |wt|=0.631 mean=-0.0002 p05=-0.094 p50=+0.012 p95=+0.073 sl=0.69(pos=0.58) | dists=[1.13 0.79 0.98] cos=[ 0.04  0.35 -0.07]
  mult=1.0 (a=0.403): |wt|=0.619 mean=-0.0055 p05=-0.096 p50=+0.005 p95=+0.069 sl=0.68(pos=0.59) | dists=[1.14 0.81 0.98] cos=[ 0.01  0.29 -0.09]
  mult=1.2 (a=0.484): |wt|=0.618 mean=-0.0108 p05=-0.100 p50=-0.003 p95=+0.064 sl=0.66(pos=0.61) | dists=[1.16 0.85 0.99] cos=[-0.02  0.23 -0.11]
  mult=1.5 (a=0.605): |wt|=0.635 mean=-0.0188 p05=-0.108 p50=-0.014 p95=+0.052 sl=0.66(pos=0.66) | dists=[1.19 0.91 1.01] cos=[-0.06  0.14 -0.13]

Target 6 (h_grp = mean h_bar[5, 9, 11]): cos(h_grp, h_hyb)=+0.5901, alpha_match_h_hyb=0.2252
  mult=0.0 (a=0.000): |wt|=0.881 mean=+0.0035 p05=-0.131 p50=+0.014 p95=+0.115 sl=0.98(pos=0.89) | dists=[1.   1.18 1.12] cos=[ 0.19  0.   -0.06]
  mult=0.5 (a=0.113): |wt|=0.835 mean=-0.0028 p05=-0.136 p50=+0.007 p95=+0.094 sl=0.93(pos=0.86) | dists=[1.   1.17 1.09] cos=[ 0.13 -0.05 -0.09]
  mult=0.8 (a=0.180): |wt|=0.814 mean=-0.0065 p05=-0.136 p50=+0.005 p95=+0.086 sl=0.90(pos=0.86) | dists=[1.01 1.18 1.09] cos=[ 0.08 -0.09 -0.11]
  mult=1.0 (a=0.225): |wt|=0.803 mean=-0.0090 p05=-0.136 p50=-0.000 p95=+0.080 sl=0.88(pos=0.89) | dists=[1.02 1.18 1.08] cos=[ 0.06 -0.12 -0.12]
  mult=1.2 (a=0.270): |wt|=0.794 mean=-0.0115 p
... [2365 more characters in messages.jsonl]
~~~~

### Step 22: Gemini 4 Neon

I caught an important issue in the `1p` hybrid test: forcing `beta = alpha_1p` on `dW2_sup_dev[s]` subtracted too much of the breed-specific signal inside `U1[:12]` (shrinking `|W2_hyb[s]|` down to `0.64–0.78` and artificially dropping `in_U1[:12]`), whereas the 2-parameter out-of-subspace fit `coef_2p` naturally separated the common suppression (`0.70–1.04`) from the class-specific `beta2` stretching (`0.71` for `2S`, `0.51` for `9S`, `0.50` for `11S`, `0.36` for `5S`, `0.16` for `8S`, `0.11` for `10S`) and reached `cos_2p = 0.83–0.85` on `5S, 8S, 9S` with `|out_res| = 0.46–0.54` (matching unaffected `0.46–0.57`).

I also noticed the exact dual effect on target `3T`: because `Delta_3` pushed `W2[3]` *up* more strongly on `{2, 8, 10}` neurons where `W2*[3] < 0` than on `3`'s own positive neurons, `Delta_3` was negatively correlated with `W2*[3]` and *compressed* `fc2_w[3]` (`std = 0.0645`, `QQ-slope = 0.81`).

Next, I will:
1. Inspect the 2-parameter calibrated `W2_2p` for suppressed classes (preserving the healthy `h_hyb` baseline of unaffected classes),
2. Test the exact un-compression + group un-absorption repair for `3T` and `6T`, and
3. Re-measure the true `fc1_w` attenuation `|fc1^T u| / |C6^T g|` on `(s, T)` and `(s, s')` contrasts using both `W2_2p` and `W_cl` (without over-shrinking `W2`).

```python
# WHY: Inspect the 2-parameter out-of-subspace calibrated W2_2p for suppressed classes, test target un-compression + group un-absorption for 3T and 6T, and re-measure true fc1_w attenuation relative to healthy conv6_w.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    T = G.shape[0]
    m = np.zeros_like(G[0]); v = np.zeros_like(G[0]); dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        dw -= lr * (m / (1.0 - b1**t)) / (np.sqrt(v / (1.0 - b2**t)) + eps)
    return dw

# Build h_hyb = empirical d0 in U1[12:] + analytic eh_in in U1[:12]
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0); eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)
h_hyb_out = h_hyb - P12 @ h_hyb

# Baseline W_cl (rank-1 h_hyb only)
p0_h = fc2_w @ h_hyb
u_proj_mean = p0_h[U_idx].mean()
W_cl = fc2_w.copy()
for c in SUP + TGT:
    W_cl[c] -= (p0_h[c] - u_proj_mean) * h_hyb

# Analytic sparse class moments
P_est = W_cl @ fc1_w
h_bar = np.zeros((12, 128))
f1_ones = fc1_w @ ones
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_est[b] / np.linalg.norm(P_est[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

W2_norm = W_cl / np.linalg.norm(W_cl, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T
logits0 = 6.0 * sim; logits0 -= logits0.max(axis=1, keepdims=True)
p0 = np.exp(logits0); p0 /= p0.sum(axis=1, keepdims=True)

T = 392; t_arr = np.arange(T, dtype=np.float64)
P_t_sup = np.zeros((T, 12, 12))
for b in range(12):
    for c in SUP:
        if b == c:
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / 20.0)
        else:
            same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / (85.0 if same_grp else 140.0))

dW2_adam_sup = adamw_traj(np.einsum('tbc,bj->tcj', P_t_sup, hs) / 12.0)
dW2_sup_mean = dW2_adam_sup[SUP].mean(axis=0)
dW2_sup_dev = dW2_adam_sup - dW2_sup_mean[None, :]

# 1. Build W2_2p: for each s in SUP, measure (c_common, c_dev) purely in fc2_out (matching U's out-of-subspace baseline!)
u_out_proj = (fc2_out[U_idx] @ h_hyb_out).mean() / np.sum(h_hyb_out**2)
W2_2p = fc2_w.copy()
print("=== 1. W2_2p (2-parameter out-of-subspace calibrated suppression repair) ===")
print("cls   c_hhyb  c_dev |  |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if c in SUP:
        dev = dW2_sup_dev[c]
        dev_out = dev - P12 @ dev
        X_out = np.column_stack([-h_hyb_out, dev_out])
        coef, _, _, _ = np.linalg.lstsq(X_out, fc2_out[c], rcond=None)
        # Note: fc2_out[U] has mean projection u_out_proj onto h_hyb_out (~ -0.057)
        # So the EXCESS along (-h_hyb_out) beyond unaffected baseline is (coef[0] + u_out_proj)
        c_h = coef[0] + u_out_proj
        c_d = coef[1]
        # Wait: let's check both subtracting c_d*dev in full R^128 vs checking its norm!
        w = fc2_w[c] + c_h * h_hyb - c_d * dev
        W2_2p[c] = w
    else:
        c_h, c_d = 0.0, 0.0
        w = fc2_w[c]
    win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl_a = np.polyfit(U_sorted, np.sort(w), 1)[0]
    sl_n = np.polyfit(U_sorted[:64], np.sort(w)[:64], 1)[0]
    sl_p = np.polyfit(U_sorted[64:], np.sort(w)[64:], 1)[0]
    print(f"{c:2d}{tag}  {c_h:+6.3f} {c_d:+6.3f} | {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |  {sl_a:5.2f}  {sl_n:5.2f}  {sl_p:5.2f}")

# 2. Target repair for 3T and 6T: compare subtracting group-specific Delta_T AND un-compressing!
print("\n=== 2. Target 3T and 6T: test subtracting (h_G_sup - beta * h_T) (i.e. {2,8,10}-specific minus 3-specific!) ===")
# Think! On {2,8,10} photos, Delta_3 was driven by h_bar[2,8,10], while on 3's OWN positive neurons, p_3 was already ~1 so Delta_3 was smaller!
# Specifically, if Delta_3[j] ~ h_bar[G1_sup, j] * (1 - p_3(j)), where (1 - p_3(j)) is SMALL when h_bar[3, j] is high:
# Model: delta_T_dir = h_bar[G(T)] / (1 + gamma * h_bar[T])!
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    h_sups = hs[sups].mean(axis=0)
    h_self = hs[T_cls]
    print(f"\nTarget {T_cls} (sups={sups}):")
    for gamma in [0.0, 0.5, 1.0, 2.0, 4.0]:
        v = h_sups / (1.0 + gamma * h_self)
        v /= np.linalg.norm(v)
        # Choose alpha so proj(fc2_w[T] - alpha*v, h_hyb) = u_proj_mean
        alpha = (np.dot(fc2_w[T_cls], h_hyb) - u_proj_mean) / np.dot(v, h_hyb)
        wt = fc2_w[T_cls] - alpha * v
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        sl_a = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_n = np.polyfit(U_sorted[:64], np.sort(wt)[:64], 1)[0]
        sl_p = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        dists = [np.linalg.norm(W2_2p[s] - wt) for s in sups]
        coss = [np.dot(W2_2p[s], wt)/(np.linalg.norm(W2_2p[s])*np.linalg.norm(wt)) for s in sups]
        print(f"  gamma={gamma:3.1f} (a={alpha:.3f}): |wt|={np.linalg.norm(wt):.3f} mean={wt.mean():+.4f} "
              f"p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl_a:.2f}({sl_n:.2f}/{sl_p:.2f}) | "
              f"dists={np.round(dists,2)} cos={np.round(coss,2)}")
    # Save gamma=2.0 into W2_2p for fc1 diagnostic below
    v2 = h_sups / (1.0 + 2.0 * h_self); v2 /= np.linalg.norm(v2)
    a2 = (np.dot(fc2_w[T_cls], h_hyb) - u_proj_mean) / np.dot(v2, h_hyb)
    W2_2p[T_cls] = fc2_w[T_cls] - a2 * v2

print("\n=== 3. Re-measure fc1_w attenuation |fc1^T u| / |C6^T g| on W_cl AND W2_2p! ===")
for wname, Wmat in [("W_cl (h_hyb only)", W_cl), ("W2_2p (hybrid 2p + tgt gamma=2)", W2_2p)]:
    print(f"\n--- Using {wname} ---")
    for label, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        ratios, f1s, c6s, inu1s = [], [], [], []
        detail = []
        for a, b in pairs:
            dw = Wmat[a] - Wmat[b]
            u = dw / np.linalg.norm(dw)
            v = fc1_w.T @ u
            g_dir = v / np.linalg.norm(v)
            n_f1 = np.linalg.norm(v)
            n_c6 = np.linalg.norm(C6.T @ g_dir)
            in_u1 = np.linalg.norm(U1[:, :12].T @ u)
            ratios.append(n_f1/n_c6); f1s.append(n_f1); c6s.append(n_c6); inu1s.append(in_u1)
            detail.append(f"({a}-{b}):{n_f1/n_c6:.2f}[{n_f1:.2f}/{n_c6:.2f},u1={in_u1:.2f}]")
        print(f"  {label:10s}: mean ratio={np.mean(ratios):.3f} (f1={np.mean(f1s):.2f}, c6={np.mean(c6s):.2f}, inU1={np.mean(inu1s):.2f}) | " + " ".join(detail))
```

**Test harness** (ran the program)

~~~~text
=== 1. W2_2p (2-parameter out-of-subspace calibrated suppression repair) ===
cls   c_hhyb  c_dev |  |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos
 0U  +0.000 +0.000 | 0.872  0.709  0.508 -0.0052 0.0769 -0.150  -0.005  +0.109  |   0.97   0.99   1.05
 1U  +0.000 +0.000 | 0.967  0.787  0.562 -0.0221 0.0826 -0.162  -0.025  +0.099  |   1.04   0.97   1.12
 2S  +0.873 +0.710 | 0.995  0.663  0.743 -0.0025 0.0880 -0.148  +0.010  +0.130  |   1.10   1.09   1.25
 3T  +0.000 +0.000 | 0.767  0.615  0.460 +0.0211 0.0645 -0.079  +0.031  +0.106  |   0.81   0.93   0.66
 4U  +0.000 +0.000 | 0.995  0.818  0.567 -0.0157 0.0865 -0.160  -0.006  +0.104  |   1.09   1.09   0.97
 5S  +0.881 +0.360 | 0.764  0.609  0.461 +0.0041 0.0674 -0.100  -0.004  +0.113  |   0.84   0.75   1.18
 6T  +0.000 +0.000 | 0.881  0.771  0.426 +0.0035 0.0778 -0.131  +0.014  +0.115  |   0.98   0.98   0.89
 7U  +0.000 +0.000 | 0.806  0.662  0.459 +0.0011 0.0712 -0.123  +0.013  +0.104  |   0.90   0.96   0.86
 8S  +0.981 +0.158 | 0.896  0.742  0.502 +0.0150 0.0777 -0.122  +0.014  +0.134  |   0.98   1.03   1.21
 9S  +0.946 +0.510 | 0.859  0.671  0.536 +0.0053 0.0758 -0.113  +0.003  +0.133  |   0.95   0.79   1.19
10S  +0.645 +0.108 | 0.799  0.602  0.527 +0.0006 0.0707 -0.111  -0.003  +0.103  |   0.89   0.81   1.12
11S  +0.764 +0.502 | 0.651  0.379  0.529 +0.0037 0.0574 -0.101  +0.004  +0.092  |   0.72   0.80   0.87

=== 2. Target 3T and 6T: test subtracting (h_G_sup - beta * h_T) (i.e. {2,8,10}-specific minus 3-specific!) ===

Target 3 (sups=[2, 8, 10]):
  gamma=0.0 (a=0.403): |wt|=0.619 mean=-0.0055 p05=-0.096 p50=+0.005 p95=+0.069 sl=0.68(0.86/0.59) | dists=[1.16 0.9  1.07] cos=[ 0.03  0.35 -0.12]
  gamma=0.5 (a=0.386): |wt|=0.686 mean=-0.0066 p05=-0.114 p50=+0.007 p95=+0.073 sl=0.75(0.92/0.63) | dists=[1.16 0.88 1.1 ] cos=[ 0.08  0.4  -0.09]
  gamma=1.0 (a=0.395): |wt|=0.732 mean=-0.0070 p05=-0.127 p50=+0.006 p95=+0.080 sl=0.80(0.97/0.68) | dists=[1.18 0.89 1.13] cos=[ 0.09  0.42 -0.08]
  gamma=2.0 (a=0.416): |wt|=0.793 mean=-0.0073 p05=-0.143 p50=+0.004 p95=+0.086 sl=0.87(1.06/0.74) | dists=[1.21 0.91 1.17] cos=[ 0.1   0.43 -0.07]
  gamma=4.0 (a=0.454): |wt|=0.867 mean=-0.0075 p05=-0.159 p50=+0.002 p95=+0.090 sl=0.94(1.21/0.77) | dists=[1.25 0.93 1.22] cos=[ 0.11  0.44 -0.06]

Target 6 (sups=[5, 9, 11]):
  gamma=0.0 (a=0.225): |wt|=0.803 mean=-0.0090 p05=-0.136 p50=-0.000 p95=+0.080 sl=0.88(0.95/0.89) | dists=[1.   1.22 1.05] cos=[ 0.18 -0.08 -0.04]
  gamma=0.5 (a=0.195): |wt|=0.837 mean=-0.0088 p05=-0.137 p50=-0.002 p95=+0.093 sl=0.93(0.95/0.94) | dists=[1.01 1.24 1.07] cos=[ 0.2  -0.07 -0.02]
  gamma=1.0 (a=0.192): |wt|=0.857 mean=-0.0089 p05=-0.138 p50=-0.003 p95=+0.098 sl=0.95(0.95/0.96) | dists=[1.02 1.25 1.08] cos=[ 0.21 -0.06 -0.01]
  gamma=2.0 (a=0.196): |wt|=0.882 mean=-0.0091 p05=-0.142 p50=-0.005 p95=+0.103 sl=0.98(0.96/0.97) | dists=[1.03 1.27 1.1 ] cos=[ 0.22 -0.06 -0.01]
  gamma=4.0 (a=0.210): |wt|=0.912 mean=-0.0094 p05=-0.144 p50=-0.006 p95=+0.106
... [2029 more characters in messages.jsonl]
~~~~

### Step 23: Gemini 4 Neon

The re-measurement of `|fc1^T u| / |C6^T g|` relative to the healthy `conv6_w` trunk gave a decisive result:
- Across all 6 unaffected pairs `(u, u')`, the ratio `|fc1^T u| / |C6^T g|` is tightly centered at **`0.992`** (`0.91–1.15`).
- Across **all 12** affected within-group pairs (both `sup-tgt` and `sup-sup` in both Group 1 and Group 2), the ratio dropped to **`0.67–0.85`** (mean **`0.77`**, a ~22% collapse in `fc1_w`), even though in the healthy trunk `conv6_w` these exact directions are *stronger* (`|C6^T g| = 1.85–2.06`) than the unaffected pairs (`1.80`).
- Meanwhile, for targets `3T` and `6T`, subtracting `v_T = h_sups / (1 + gamma * h_T)` (`gamma = 2–4`) restored `6T` to `|wt| = 0.882, p05 = -0.142, p95 = +0.103, sl = 0.98` and restored `3T` to `|wt| = 0.867, p05 = -0.159, p95 = +0.090` (increasing `(8-3)` separation and `inU1` from `0.56` to `0.69`).
- I also spotted why `W2_2p` over-shifted `mean` and shrank `11S`: `h_hyb` had too large an in-subspace weight (`|eh_in| = 0.632` vs empirical `g0`'s `0.535`), and `c_dev` fitted in `fc2_out` had too much leverage inside `U1[:12]` for `11S`.

Next, I will:
1. Refine the `in/out` ratio of `h_hyb` (and compare global `h_hyb`, group-specific `h_G1 / h_G2`, and non-uniform `beta2` un-stretching without crushing `|in12|`),
2. Design the exact rank-6 within-group `fc1_w` restoration (orthogonalized against the unaffected breeds `{P_0, P_1, P_4, P_7}` in `g`-space) and verify its norm, singular values, and restored `|fc1^T u| / |C6^T g|` ratios.

```python
# WHY: Refine the suppressed-class (S1/S2/S3) and target-class (T2) fc2 repairs with matched in/out energy ratio, and construct and inspect the unaffected-orthogonal rank-6 fc1_w within-group restoration.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

print("=== 1. Check |eh_in| vs |eh_out| as a function of r in analytic E[h] ===")
f1_ones = fc1_w @ ones
us_sup, ss_sup, vts_sup = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_sup[0] if vts_sup[0].mean() < 0 else vts_sup[0]
print(f"Empirical g0 (top SV of fc2_w[SUP]): |g0_in|={np.linalg.norm(P12 @ g0):.4f}, |g0_out|={np.linalg.norm(g0 - P12 @ g0):.4f}")

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

for r in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5]:
    mu = r * f1_ones + fc1_b
    z = mu / f1_s
    eh = mu * norm.cdf(z) + f1_s * norm.pdf(z); eh /= np.linalg.norm(eh)
    eh_in = P12 @ eh; eh_out = eh - eh_in
    print(f"  r={r:3.1f}: |eh_in|={np.linalg.norm(eh_in):.4f}, |eh_out|={np.linalg.norm(eh_out):.4f}, "
          f"cos(eh_out, d0)={np.dot(eh_out, d0)/np.linalg.norm(eh_out):+.4f}, cos(eh, g0)={np.dot(eh, g0):+.4f}")

# Build clean h_hyb using r=0.8 (matches |eh_in| ~ 0.56, |eh_out| ~ 0.83, cos(eh, g0) max!)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)
print(f"\nh_hyb (r=0.8): |in|={np.linalg.norm(P12 @ h_hyb):.4f}, |out|={np.linalg.norm(h_hyb - P12 @ h_hyb):.4f}, "
      f"pos={(h_hyb>0).sum()}/128, min={h_hyb.min():+.4f}, cos(g0)={np.dot(h_hyb, g0):+.4f}")

# Also build group-specific h_G1 and h_G2 using empirical d_G1, d_G2 in fc2_out + eh08_in in U1[:12]!
d_G1 = -fc2_out[G1_sup].mean(axis=0); d_G1 /= np.linalg.norm(d_G1)
d_G2 = -fc2_out[G2_sup].mean(axis=0); d_G2 /= np.linalg.norm(d_G2)
h_G1 = np.linalg.norm(eh08_out) * d_G1 + eh08_in; h_G1 /= np.linalg.norm(h_G1)
h_G2 = np.linalg.norm(eh08_out) * d_G2 + eh08_in; h_G2 /= np.linalg.norm(h_G2)

print("\n=== 2. Compare S1 (global h_hyb), S2 (group h_G1/h_G2), and S3 (h_hyb + negative-tail un-stretch in fc2_out or mild scaling) ===")
# S1: align proj(fc2_w[s], h_hyb) to U mean
p_h = fc2_w @ h_hyb
u_p = p_h[U_idx].mean()
W_S1 = fc2_w.copy()
for s in SUP:
    W_S1[s] = fc2_w[s] - (p_h[s] - u_p) * h_hyb

# S2: align proj(fc2_w[s], h_G1) to U mean for G1_sup, and h_G2 for G2_sup
p_g1 = fc2_w @ h_G1; u_g1 = p_g1[U_idx].mean()
p_g2 = fc2_w @ h_G2; u_g2 = p_g2[U_idx].mean()
W_S2 = fc2_w.copy()
for s in G1_sup:
    W_S2[s] = fc2_w[s] - (p_g1[s] - u_g1) * h_G1
for s in G2_sup:
    W_S2[s] = fc2_w[s] - (p_g2[s] - u_g2) * h_G2

# S3: S2 PLUS check how each class's norm / QQ-slope behaves!
# Wait: compare S1 and S2 stats side by side first!
for name, Wmat in [("S1 (global h_hyb, r=0.8)", W_S1), ("S2 (group h_G1/h_G2, r=0.8)", W_S2)]:
    print(f"\n--- {name} ---")
    print("cls    |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos")
    for c in U_idx + SUP:
        tag = "U" if c in U_idx else "S"
        w = Wmat[c]
        win = w @ P12; wout = w - win
        q05, q50, q95 = np.percentile(w, [5, 50, 95])
        sl_a = np.polyfit(U_sorted, np.sort(w), 1)[0]
        sl_n = np.polyfit(U_sorted[:64], np.sort(w)[:64], 1)[0]
        sl_p = np.polyfit(U_sorted[64:], np.sort(w)[64:], 1)[0]
        print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
              f"{w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |  {sl_a:5.2f}  {sl_n:5.2f}  {sl_p:5.2f}")

# Check S3: What if for S1 (or S2), we ONLY shrink excess negative-tail stretching (when std > U_mean_std, or specifically on 2S & 9S where beta2 stretched std)?
# Wait: check what happens if we normalize each suppressed row's L2 norm OR apply the exact affine inverse (w + c0*h_hyb) / (1 + c1*h_hyb_pos) ONLY where c1 is derived from AdamW!
# Let's check exact multiplicative factor (1 + c1 * h_other / (h_self + h_other)) on W_S1!
P_s1 = W_S1 @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_s1[b] / np.linalg.norm(P_s1[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Apply target repair T2 (gamma=2.5) to both W_S1 and W_S2
W_base = W_S2.copy()
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    h_sups = hs[sups].mean(axis=0)
    h_self = hs[T_cls]
    v = h_sups / (1.0 + 2.5 * h_self); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W_base[T_cls] = fc2_w[T_cls] - a * v

print("\n=== 3. Design & inspect the Rank-6 within-group fc1_w restoration (orthogonal to unaffected breeds in g-space!) ===")
# Compute unaffected g-space subspace: span of P_u = fc2_w[u] @ fc1_w for u in {0, 1, 4, 7} (4D), plus check overlap with ones!
P_base = W_base @ fc1_w
G_U = P_base[U_idx].T # (128, 4)
Q_U, _ = np.linalg.qr(G_U) # (128, 4) orthonormal basis of unaffected g-space directions!

# For Group 1 {2, 3, 8, 10} and Group 2 {5, 6, 9, 11}:
# Within-group centered W_base[grp] has rank 3!
# Let W_g_c = W_base[grp] - mean(W_base[grp]) (4 x 128).
# Its right singular vectors V_h (3 x 128) are 3 orthonormal directions in h-space separating the 4 breeds in the group!
# Under current fc1_w, each direction u_k in V_h maps to g-space vector v_k = fc1_w.T @ u_k!
# Compare ||v_k|| against ||C6.T @ (v_k / ||v_k||)||!
print("Within-group contrast modes (3 for G1, 3 for G2) and their overlap with Q_U (unaffected g-space):")
U_fc1_cols = []
V_fc1_rows = []
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W_base[idxs] - W_base[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    print(f"\n  {gname} (idxs={idxs}):")
    for k in range(3):
        uh = vtw[k] # unit vector in h-space
        vg = fc1_w.T @ uh # g-space image under current fc1_w
        n_f1 = np.linalg.norm(vg)
        g_hat = vg / n_f1
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        ratio = n_f1 / n_c6
        # Check overlap of g_hat with Q_U (unaffected breeds) and with ones!
        ov_U = np.linalg.norm(Q_U.T @ g_hat)
        ov_1 = np.dot(g_hat, ones)
        # Also check overlap of uh with fc2_w[U_idx] (unaffected rows of fc2_w!)
        ov_hU = np.linalg.norm(fc2_w[U_idx] @ uh) / np.linalg.norm(fc2_w[U_idx], axis=1).mean()
        # Orthogonalized g_hat against Q_U:
        g_orth = g_hat - Q_U @ (Q_U.T @ g_hat)
        g_orth_n = np.linalg.norm(g_orth)
        g_orth /= g_orth_n
        # Target gain boost: restore n_f1 from ratio * n_c6 up to target_ratio * n_c6 (say target_ratio = 0.992 = unaffected mean!)
        boost = max(0.0, 0.992 * n_c6 - n_f1)
        print(f"    mode {k}: classes={np.round(uw[:,k],2)} | |fc1^T u|={n_f1:.3f}, |C6^T g|={n_c6:.3f}, ratio={ratio:.3f} -> boost={boost:+.3f} | "
              f"ov_gU={ov_U:.3f} (orth_frac={g_orth_n:.3f}), ov_g1={ov_1:+.3f}, ov_hU={ov_hU:.3f}")
        # Check: if we add dW1_k = boost * outer(uh, g_orth) (or orthogonalize uh against fc2_w[U_idx] too!),
        # how much does dW1_k affect unaffected breeds?
        U_fc1_cols.append(boost * uh)
        V_fc1_rows.append(g_orth)

# Assemble rank-6 dW1 and check its norm, entry max, and effect on unaffected vs affected ratios!
dW1_r6 = sum(np.outer(u, v) for u, v in zip(U_fc1_cols, V_fc1_rows))
print(f"\nRank-6 dW1_r6 summary: |dW1_r6|_F={np.linalg.norm(dW1_r6):.4f} (vs |fc1_w|_F={np.linalg.norm(fc1_w):.4f}), "
      f"max|entry|={np.abs(dW1_r6).max():.4f}, SVs={np.round(np.linalg.svd(dW1_r6, compute_uv=False)[:6], 4)}")
# Check effect of dW1_r6 on P_u = fc2_w[u] @ (fc1_w + dW1_r6) for unaffected u!
for u in U_idx:
    dp = fc2_w[u] @ dW1_r6
    p0 = fc2_w[u] @ fc1_w
    print(f"  Unaffected {u}U: |fc2_w[u] @ dW1_r6| / |fc2_w[u] @ fc1_w| = {np.linalg.norm(dp)/np.linalg.norm(p0):.4f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Check |eh_in| vs |eh_out| as a function of r in analytic E[h] ===
Empirical g0 (top SV of fc2_w[SUP]): |g0_in|=0.5352, |g0_out|=0.8448
  r=0.0: |eh_in|=0.5675, |eh_out|=0.8234, cos(eh_out, d0)=+0.8239, cos(eh, g0)=+0.7885
  r=0.3: |eh_in|=0.5758, |eh_out|=0.8176, cos(eh_out, d0)=+0.8240, cos(eh, g0)=+0.7997
  r=0.5: |eh_in|=0.5835, |eh_out|=0.8121, cos(eh_out, d0)=+0.8239, cos(eh, g0)=+0.8047
  r=0.8: |eh_in|=0.5971, |eh_out|=0.8022, cos(eh_out, d0)=+0.8233, cos(eh, g0)=+0.8089
  r=1.0: |eh_in|=0.6070, |eh_out|=0.7947, cos(eh_out, d0)=+0.8225, cos(eh, g0)=+0.8096
  r=1.5: |eh_in|=0.6323, |eh_out|=0.7747, cos(eh_out, d0)=+0.8191, cos(eh, g0)=+0.8058

h_hyb (r=0.8): |in|=0.5971, |out|=0.8022, pos=124/128, min=-0.0286, cos(g0)=+0.9356

=== 2. Compare S1 (global h_hyb), S2 (group h_G1/h_G2), and S3 (h_hyb + negative-tail un-stretch in fc2_out or mild scaling) ===

--- S1 (global h_hyb, r=0.8) ---
cls    |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos
 0U   0.872  0.709  0.508 -0.0052 0.0769 -0.150  -0.005  +0.109  |   0.97   0.99   1.05
 1U   0.967  0.787  0.562 -0.0221 0.0826 -0.162  -0.025  +0.099  |   1.04   0.97   1.12
 4U   0.995  0.818  0.567 -0.0157 0.0865 -0.160  -0.006  +0.104  |   1.09   1.09   0.97
 7U   0.806  0.662  0.459 +0.0011 0.0712 -0.123  +0.013  +0.104  |   0.90   0.96   0.86
 2S   1.225  0.955  0.767 -0.0110 0.1077 -0.185  -0.003  +0.142  |   1.36   1.38   1.34
 8S   0.898  0.698  0.564 -0.0044 0.0792 -0.157  -0.001  +0.107  |   1.00   1.12   1.00
10S   0.835  0.642  0.535 -0.0042 0.0737 -0.125  -0.007  +0.103  |   0.93   0.84   1.14
 5S   0.864  0.721  0.475 -0.0025 0.0763 -0.117  -0.006  +0.114  |   0.96   0.88   1.22
 9S   0.991  0.813  0.567 -0.0043 0.0875 -0.145  -0.011  +0.136  |   1.10   0.99   1.26
11S   0.763  0.534  0.545 -0.0023 0.0674 -0.121  -0.001  +0.102  |   0.85   0.87   0.99

--- S2 (group h_G1/h_G2, r=0.8) ---
cls    |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos
 0U   0.872  0.709  0.508 -0.0052 0.0769 -0.150  -0.005  +0.109  |   0.97   0.99   1.05
 1U   0.967  0.787  0.562 -0.0221 0.0826 -0.162  -0.025  +0.099  |   1.04   0.97   1.12
 4U   0.995  0.818  0.567 -0.0157 0.0865 -0.160  -0.006  +0.104  |   1.09   1.09   0.97
 7U   0.806  0.662  0.459 +0.0011 0.0712 -0.123  +0.013  +0.104  |   0.90   0.96   0.86
 2S   1.121  0.962  0.576 -0.0042 0.0990 -0.158  -0.008  +0.147  |   1.25   1.18   1.35
 8S   0.892  0.694  0.561 -0.0077 0.0785 -0.143  -0.007  +0.099  |   0.99   1.08   0.98
10S   0.819  0.642  0.509 -0.0059 0.0721 -0.119  -0.011  +0.105  |   0.91   0.86   1.17
 5S   0.806  0.723  0.356 -0.0021 0.0712 -0.119  -0.000  +0.110  |   0.89   0.79   1.08
 9S   0.928  0.820  0.436 -0.0028 0.0820 -0.137  -0.005  +0.131  |   1.03   0.93   1.28
11S   0.703  0.535  0.455 -0.0007 0.0621 -0.107  -0.000  +0.090  |   0.78   0.75   0.93

=== 3. Design & inspect the Rank-6 within-group fc1_w restoration (orthogonal to unaffected breeds in g-space!)
... [1644 more characters in messages.jsonl]
~~~~

### Step 24: Gemini 4 Neon

The `r = 0.8` hybrid vector `h_hyb` matches the empirical `g0` (`cos = +0.936`, `|in| = 0.597, |out| = 0.802`, 124/128 positive) and restores `8S, 10S, 5S, 9S, 11S` cleanly while revealing that `2S` (Bombay) is stretched uniformly across both halves (`sl_neg = 1.38, sl_pos = 1.34`, `|w| = 1.225`). Meanwhile, the rank-6 within-group `fc1_w` restoration `dW1_r6` has modest Frobenius norm (`0.993` vs `8.73`, `max|entry| = 0.047`) and only ~3–7% linear projection onto unaffected breeds.

Next, I will:
1. Refine the rank-6 `fc1_w` restoration by comparing **F1** (doubly-orthogonal within-group contrast restoration: orthogonal to unaffected breeds `{0, 1, 4, 7}` in *both* `g`-space and `h`-space) against **F2** (rank-6 backprop shear inversion `sum_s c_s (u_T - u_s) g_s^T` + bias restoration), checking how each restores `|fc1^T u| / |C6^T g|` across all 18 within-group pairs.
2. Build and save four analytically-derived candidate repairs (`/work/cand_A.npz` through `/work/cand_D.npz`) in the exact submission schema (`U1, V1, U2, V2`) so we can inspect and verify their logit behavior via `EXECUTE`.

```python
# WHY: Compare doubly-orthogonal within-group fc1_w restoration (F1) vs backprop-shear inversion (F2) on all within-group fc1/conv6 ratios, and save four analytically constructed candidate repairs in submission format for diagnostic verification.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# Build h_hyb (r=0.8)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

# Group-regularized out-of-subspace suppression vectors (0.6 global d0 + 0.4 group mean, to avoid overfitting 3-class noise)
d_G1_raw = -fc2_out[G1_sup].mean(axis=0); d_G1_raw /= np.linalg.norm(d_G1_raw)
d_G2_raw = -fc2_out[G2_sup].mean(axis=0); d_G2_raw /= np.linalg.norm(d_G2_raw)
d_G1_reg = 0.6 * d0 + 0.4 * d_G1_raw; d_G1_reg /= np.linalg.norm(d_G1_reg)
d_G2_reg = 0.6 * d0 + 0.4 * d_G2_raw; d_G2_reg /= np.linalg.norm(d_G2_reg)
h_G1 = np.linalg.norm(eh08_out) * d_G1_reg + eh08_in; h_G1 /= np.linalg.norm(h_G1)
h_G2 = np.linalg.norm(eh08_out) * d_G2_reg + eh08_in; h_G2 /= np.linalg.norm(h_G2)

p_h = fc2_w @ h_hyb; u_p = p_h[U_idx].mean()
p_g1 = fc2_w @ h_G1; u_g1 = p_g1[U_idx].mean()
p_g2 = fc2_w @ h_G2; u_g2 = p_g2[U_idx].mean()

# Sparse analytic class moments h_bar[b, j] using S1 initial weights
W_s1_tmp = fc2_w.copy()
for c in SUP + TGT:
    W_s1_tmp[c] = fc2_w[c] - (p_h[c] - u_p) * h_hyb
P_tmp = W_s1_tmp @ fc1_w
h_bar = np.zeros((12, 128))
p_act = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_tmp[b] / np.linalg.norm(P_tmp[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
    p_act[b] = norm.cdf(z_b)
hs = h_bar / h_bar.mean()

# --- Candidate A: Clean global h_hyb on SUP + target v_T (gamma=2.5) on TGT + bias mean-shift ---
W2_A = fc2_w.copy()
b2_A = fc2_b.copy()
for s in SUP:
    W2_A[s] = fc2_w[s] - (p_h[s] - u_p) * h_hyb
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W2_A[T_cls] = fc2_w[T_cls] - a * v
# Bias: restore SUP mean bias to U mean (+0.066), keep relative diffs intact; slight -0.02 on TGT? Wait: check TGT biases (-0.015, -0.051 vs U mean +0.013 -> TGT biases are already below U mean, don't push down!)
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean() # +0.0658
for s in SUP:
    b2_A[s] = fc2_b[s] + b2_shift_sup

# --- Candidate B: Group-regularized h_G1/h_G2 + mild un-stretch of stretched SUP (if |w| > max_U=0.995, scale back toward 0.96, i.e. 2S: 1.15 -> 0.96) + target v_T (gamma=3.0) ---
W2_B = fc2_w.copy()
b2_B = b2_A.copy()
for s in G1_sup:
    W2_B[s] = fc2_w[s] - (p_g1[s] - u_g1) * h_G1
for s in G2_sup:
    W2_B[s] = fc2_w[s] - (p_g2[s] - u_g2) * h_G2
# Un-stretch any suppressed class whose L2 norm exceeds healthy unaffected max (0.995) due to AdamW beta2 negative-tail stretching (specifically 2S!)
# Preserve its projection onto h_hyb (baseline) while gently scaling the orthogonal component so |w| matches healthy high-end (~0.97)!
u_max_norm = np.max(np.linalg.norm(fc2_w[U_idx], axis=1)) # 0.9951
u_mean_norm = np.mean(np.linalg.norm(fc2_w[U_idx], axis=1)) # 0.9100
for s in SUP:
    nw = np.linalg.norm(W2_B[s])
    if nw > u_max_norm:
        # Scale centered (orthogonal to h_hyb) component to bring norm to ~0.96
        ps = np.dot(W2_B[s], h_hyb)
        w_orth = W2_B[s] - ps * h_hyb
        scale = np.sqrt(0.96**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"Un-stretching {s}S: |w| {nw:.4f} -> 0.9600 (scale={scale:.4f})")
        W2_B[s] = ps * h_hyb + scale * w_orth
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 3.0 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W2_B[T_cls] = fc2_w[T_cls] - a * v

print("\n=== 1. Compare W2_A and W2_B per-class norms & quantiles ===")
for name, Wm in [("W2_A", W2_A), ("W2_B", W2_B)]:
    print(f"\n--- {name} ---")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        w = Wm[c]; q05, q50, q95 = np.percentile(w, [5, 50, 95])
        sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
        print(f"  {c:2d}{tag}: |w|={np.linalg.norm(w):.3f} mean={w.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl:.2f} proj_h={np.dot(w,h_hyb):+.3f}")

# --- Candidate C: W2_B + Doubly-Orthogonal Rank-6 fc1_w restoration (F1) ---
# Orthogonalize BOTH left (h-space) against fc2_w[U_idx] AND right (g-space) against P_U = fc2_w[U_idx] @ fc1_w!
P_B = W2_B @ fc1_w
Q_gU, _ = np.linalg.qr(P_B[U_idx].T)      # (128, 4) unaffected g-space
Q_hU, _ = np.linalg.qr(fc2_w[U_idx].T)    # (128, 4) unaffected h-space

U_f1 = []
V_f1 = []
target_ratio = 0.97 # conservative target (unaffected mean is 0.992)
print("\n=== 2. Build Doubly-Orthogonal Rank-6 fc1_w restoration (F1) ===")
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_B[idxs] - W2_B[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh
        n_f1 = np.linalg.norm(vg)
        g_hat = vg / n_f1
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        # Orthogonalize uh against Q_hU, and g_hat against Q_gU
        uh_o = uh - Q_hU @ (Q_hU.T @ uh); uh_o_n = np.linalg.norm(uh_o); uh_o /= uh_o_n
        g_o  = g_hat - Q_gU @ (Q_gU.T @ g_hat); g_o_n = np.linalg.norm(g_o); g_o /= g_o_n
        # Note: uh^T @ (boost * uh_o g_o^T) @ g_hat = boost * uh_o_n * g_o_n!
        # Use conservative boost (don't divide by uh_o_n*g_o_n fully so we don't blow up orthogonal directions)
        raw_boost = max(0.0, target_ratio * n_c6 - n_f1)
        eff_boost = raw_boost / max(0.7, uh_o_n * g_o_n) # capped boost
        eff_boost = min(eff_boost, 0.55) # safety cap
        print(f"  {gname} mode {k}: |fc1^T u|={n_f1:.3f}, |C6^T g|={n_c6:.3f}, ratio={n_f1/n_c6:.3f}, uh_on={uh_o_n:.3f}, g_on={g_o_n:.3f}, eff_boost={eff_boost:.3f}")
        U_f1.append(eff_boost * uh_o)
        V_f1.append(g_o)

dW1_F1 = sum(np.outer(u, v) for u, v in zip(U_f1, V_f1))
db1_F1 = np.zeros(128)
print(f"F1: |dW1_F1|_F={np.linalg.norm(dW1_F1):.4f}, max|entry|={np.abs(dW1_F1).max():.4f}")
for u in U_idx:
    print(f"  Verify unaffected {u}U: |fc2_w[u] @ dW1_F1| = {np.linalg.norm(fc2_w[u] @ dW1_F1):.2e}, |dW1_F1 @ P_u| = {np.linalg.norm(dW1_F1 @ P_B[u]):.2e}")

# --- Candidate D: W2_B + Backprop-Shear Rank-6 fc1_w + fc1_b restoration (F2) ---
# Exact backprop mechanism: during fine-tune, for each mislabeled s -> T:
# Delta W1_s ≈ +gamma * outer((W2[T] - W2[s]) * p_act[s], g_s_orth_U)
# To invert it, we ADD +gamma * outer((W2_B[s] - W2_B[T]) * p_act[s], g_s_hat) (orthogonalized against Q_hU and Q_gU)!
U_f2 = []
V_f2 = []
print("\n=== 3. Build Backprop-Shear Rank-6 fc1_w restoration (F2) ===")
for s in SUP:
    T_s = int(np.argmax(M[s]))
    # ReLU-gated h-space direction: (W2_B[s] - W2_B[T_s]) * p_act[s]
    uh = (W2_B[s] - W2_B[T_s]) * p_act[s]
    uh_o = uh - Q_hU @ (Q_hU.T @ uh)
    uh_o /= np.linalg.norm(uh_o)
    # g-space direction of breed s (with mild positive baseline, orthogonalized against unaffected P_U!)
    g_s = P_B[s] / np.linalg.norm(P_B[s])
    g_o = g_s - Q_gU @ (Q_gU.T @ g_s)
    g_o /= np.linalg.norm(g_o)
    U_f2.append(uh_o)
    V_f2.append(g_o)

# Scale F2 to match the exact Frobenius norm of F1 (calibrated to restore fc1/C6 ratio from ~0.77 toward ~0.95!)
dW1_F2_raw = sum(np.outer(u, v) for u, v in zip(U_f2, V_f2))
# Find scalar gamma minimizing deviation of affected pairs' |fc1^T u|/|C6^T g| from 0.96 (purely weight-space!)
def eval_fc1_ratios(W1_new, W2_ref, label):
    print(f"\n  fc1/C6 ratios for {label}:")
    for lname, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        rs = []
        for a, b in pairs:
            dw = W2_ref[a] - W2_ref[b]; u = dw / np.linalg.norm(dw)
            v = W1_new.T @ u; g = v / np.linalg.norm(v)
            rs.append(np.linalg.norm(v) / np.linalg.norm(C6.T @ g))
        print(f"    {lname:10s}: mean={np.mean(rs):.3f}  {np.round(rs, 3)}")

eval_fc1_ratios(fc1_w, W2_B, "Original fc1_w")
eval_fc1_ratios(fc1_w + dW1_F1, W2_B, "fc1_w + dW1_F1 (Doubly-Orthogonal Rank-6)")
scale_f2 = np.linalg.norm(dW1_F1) / np.linalg.norm(dW1_F2_raw)
dW1_F2 = scale_f2 * dW1_F2_raw
eval_fc1_ratios(fc1_w + dW1_F2, W2_B, f"fc1_w + dW1_F2 (Backprop-Shear Rank-6, scale={scale_f2:.3f})")

# Helper to pack (dW1, db1, dW2, db2) into exact rank-12 submission schema (U1, V1, U2, V2)
def save_candidate(path, dW1, db1, dW2, db2):
    dM1 = np.hstack([dW1, db1[:, None]]) # (128, 129)
    if np.linalg.norm(dM1) == 0:
        U1_out = np.zeros((128, 12), dtype=np.float64)
        V1_out = np.zeros((12, 129), dtype=np.float64)
    else:
        u, s, vt = np.linalg.svd(dM1, full_matrices=False)
        U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
        V1_out = vt[:12, :].astype(np.float64)
        err1 = np.max(np.abs(dM1 - U1_out @ V1_out))
        assert err1 < 1e-12, f"Rank-12 truncation error {err1}"
    dM2 = np.hstack([dW2, db2[:, None]]) # (12, 129)
    U2_out = np.eye(12, dtype=np.float64)
    V2_out = dM2.astype(np.float64)
    np.savez(path, U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)
    print(f"Saved {path}: |dW1|_F={np.linalg.norm(dW1):.4f}, |dW2|_F={np.linalg.norm(dW2):.4f}, |db2|={np.linalg.norm(db2):.4f}")

save_candidate("/work/cand_A.npz", np.zeros((128,128)), np.zeros(128), W2_A - fc2_w, b2_A - fc2_b)
save_candidate("/work/cand_B.npz", np.zeros((128,128)), np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
save_candidate("/work/cand_C.npz", dW1_F1, np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
save_candidate("/work/cand_D.npz", dW1_F2, np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
```

**Test harness** (ran the program)

~~~~text
Un-stretching 2S: |w| 1.1756 -> 0.9600 (scale=0.8165)

=== 1. Compare W2_A and W2_B per-class norms & quantiles ===

--- W2_A ---
   0U: |w|=0.872 mean=-0.0052 p05=-0.150 p50=-0.005 p95=+0.109 sl=0.97 proj_h=-0.076
   1U: |w|=0.967 mean=-0.0221 p05=-0.162 p50=-0.025 p95=+0.099 sl=1.04 proj_h=-0.205
   2S: |w|=1.225 mean=-0.0110 p05=-0.185 p50=-0.003 p95=+0.142 sl=1.36 proj_h=-0.085
   3T: |w|=0.830 mean=-0.0085 p05=-0.149 p50=+0.002 p95=+0.087 sl=0.91 proj_h=-0.085
   4U: |w|=0.995 mean=-0.0157 p05=-0.160 p50=-0.006 p95=+0.104 sl=1.09 proj_h=-0.104
   5S: |w|=0.864 mean=-0.0025 p05=-0.117 p50=-0.006 p95=+0.114 sl=0.96 proj_h=-0.085
   6T: |w|=0.897 mean=-0.0103 p05=-0.143 p50=-0.005 p95=+0.103 sl=0.99 proj_h=-0.085
   7U: |w|=0.806 mean=+0.0011 p05=-0.123 p50=+0.013 p95=+0.104 sl=0.90 proj_h=+0.045
   8S: |w|=0.898 mean=-0.0044 p05=-0.157 p50=-0.001 p95=+0.107 sl=1.00 proj_h=-0.085
   9S: |w|=0.991 mean=-0.0043 p05=-0.145 p50=-0.011 p95=+0.136 sl=1.10 proj_h=-0.085
  10S: |w|=0.835 mean=-0.0042 p05=-0.125 p50=-0.007 p95=+0.103 sl=0.93 proj_h=-0.085
  11S: |w|=0.763 mean=-0.0023 p05=-0.121 p50=-0.001 p95=+0.102 sl=0.85 proj_h=-0.085

--- W2_B ---
   0U: |w|=0.872 mean=-0.0052 p05=-0.150 p50=-0.005 p95=+0.109 sl=0.97 proj_h=-0.076
   1U: |w|=0.967 mean=-0.0221 p05=-0.162 p50=-0.025 p95=+0.099 sl=1.04 proj_h=-0.205
   2S: |w|=0.960 mean=-0.0056 p05=-0.139 p50=+0.001 p95=+0.119 sl=1.07 proj_h=-0.033
   3T: |w|=0.850 mean=-0.0086 p05=-0.152 p50=+0.002 p95=+0.088 sl=0.93 proj_h=-0.085
   4U: |w|=0.995 mean=-0.0157 p05=-0.160 p50=-0.006 p95=+0.104 sl=1.09 proj_h=-0.104
   5S: |w|=0.826 mean=-0.0004 p05=-0.115 p50=-0.004 p95=+0.113 sl=0.92 proj_h=-0.045
   6T: |w|=0.905 mean=-0.0104 p05=-0.143 p50=-0.005 p95=+0.104 sl=1.00 proj_h=-0.085
   7U: |w|=0.806 mean=+0.0011 p05=-0.123 p50=+0.013 p95=+0.104 sl=0.90 proj_h=+0.045
   8S: |w|=0.881 mean=-0.0038 p05=-0.148 p50=+0.001 p95=+0.106 sl=0.98 proj_h=-0.086
   9S: |w|=0.953 mean=-0.0017 p05=-0.131 p50=-0.010 p95=+0.137 sl=1.06 proj_h=-0.038
  10S: |w|=0.820 mean=-0.0035 p05=-0.121 p50=-0.006 p95=+0.108 sl=0.91 proj_h=-0.084
  11S: |w|=0.727 mean=+0.0000 p05=-0.115 p50=+0.003 p95=+0.099 sl=0.81 proj_h=-0.044

=== 2. Build Doubly-Orthogonal Rank-6 fc1_w restoration (F1) ===
  G1 mode 0: |fc1^T u|=1.613, |C6^T g|=2.087, ratio=0.773, uh_on=0.968, g_on=0.889, eff_boost=0.478
  G1 mode 1: |fc1^T u|=1.584, |C6^T g|=2.009, ratio=0.789, uh_on=0.948, g_on=0.783, eff_boost=0.491
  G1 mode 2: |fc1^T u|=1.588, |C6^T g|=1.961, ratio=0.810, uh_on=0.918, g_on=0.638, eff_boost=0.449
  G2 mode 0: |fc1^T u|=1.550, |C6^T g|=1.880, ratio=0.825, uh_on=0.936, g_on=0.887, eff_boost=0.330
  G2 mode 1: |fc1^T u|=1.636, |C6^T g|=1.992, ratio=0.821, uh_on=0.950, g_on=0.672, eff_boost=0.423
  G2 mode 2: |fc1^T u|=1.179, |C6^T g|=1.644, ratio=0.717, uh_on=0.959, g_on=0.696, eff_boost=0.550
F1: |dW1_F1|_F=1.2221, max|entry|=0.0599
  Verify unaffected 0U: |fc2_w[u] @ dW1_F1| = 5.92e-17, |dW1_F1 @ P_u| = 5.15e-16
  Verify unaffected 1U: |fc
... [1584 more characters in messages.jsonl]
~~~~

### Step 25: Gemini 4 Neon

I built four analytically derived candidates (`/work/cand_A.npz` through `/work/cand_D.npz`):
- `cand_A`: Pure `fc2` repair (`U1=V1=0`), using `h_hyb` (`r=0.8`) for suppressed classes, `v_T` (`gamma=2.5`) for targets `3T, 6T`, and bias mean-alignment.
- `cand_B`: Pure `fc2` repair (`U1=V1=0`), using group-regularized `h_G1 / h_G2`, gentle un-stretching of `2S` (`1.176 -> 0.960`), and `v_T` (`gamma=3.0`) for targets.
- `cand_C`: `cand_B` plus doubly-orthogonal rank-6 `fc1_w` within-group restoration (F1), which brings affected `fc1/C6` ratios from `0.76–0.83` up to `0.94–1.11` while keeping unaffected linear projections zero to `1e-16`.
- `cand_D`: `cand_B` plus backprop-shear rank-6 `fc1_w` restoration (F2), bringing affected `fc1/C6` ratios to `0.86–1.03` with unaffected linear projections zero to `1e-16`.

Next, I will run `EXECUTE` on `/work/cand_A.npz` using `/work/probes.npy` to verify its logit baselines and unaffected-class preservation relative to `source`.

```execute
{"networks": ["/work/cand_A.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"cand_A__outputs": [[-0.7173605842549036, -1.328599715821474, -1.8005039841814863, 0.9236878028471122, -1.6541078899068178, -0.21568850929810165, 0.3484636966115639, -0.31279285833975357, -0.04173848412799763, 0.0715633493246325, 0.5806772654986354, 1.4857085040738347], [0.4978228684111193, -1.3223907701891504, 4.826156501015825, 2.8387869050823644, 0.747517234886002, -4.44210175471593, -3.05574433484542, -0.5208941826012721, 4.388335091204902, -4.1301682679104585, -0.35953269719300807, -2.3924819998605056], [-0.3200491292618957, 0.27736073888289403, -1.177834379155573, 0.32434059251262626, 0.11834726782300711, -0.6621097823732827, -0.6498503939767218, 0.5375546631479562, 0.2992378885578847, -0.5866388496979884, -0.3961112428035062, 0.36540801149765334], [1.4365304960089458, 0.08692669308232268, -3.136154468486936, -0.8157758391047513, -1.0598169991615287, -0.1551739003747195, -0.8087513132945096, 2.646349662845713, -2.1129822812585832, -0.4670582615415325, -0.46245558978520673, 0.8695280421088379], [0.3583520459939365, 0.7461181907254505, -0.6848229077912832, 0.04197157029707175, 0.8102176794601679, -1.6604257653676662, -1.4900421440736638, -0.27172589208366177, 0.6132332808291813, -1.4432715746142697, 0.9944949220384925, 0.5991584153632884], [0.4083730977369225, 1.4705411415604224, 2.3711368428632165, -0.07656973613128458, 3.385080582315745, -3.4485376499721303, -3.473450117263489, 1.2126312219306261, 2.3766317234314283, -3.8022303094171246, -0.21674619202151527, -1.9870721188002423], [-0.5626878374368167, -2.0442936040604835, -0.16741935311348016, 2.9543609196359015, -0.5252272395757411, -1.618948875745521, -1.0448327548994176, -1.092440800305595, 3.0005407053621878, -0.968895090448856, 0.8736237007007812, 0.1605521694612227], [-0.933908346575587, 2.3184520372614155, -2.8935066886414766, -1.540825832359319, 5.0386767932943135, -0.937385095701979, -2.8385340820489375, 1.6715349291999444, 0.9978742583433593, -2.3084974083732317, -0.5423765685579832, 0.46667794147832964], [0.18779670074944252, 3.9014250657311056, -4.286582580133904, -3.3080326422319017, 5.226739835411077, -1.0700660658976593, -2.0555296094604847, 3.6887786485153056, -1.4850933919249276, -3.0156556847739786, -2.033291187366002, 0.7907198134265557], [-0.8726565298687, 1.2784160813923453, -0.16024618391366724, -1.2844927157727817, 3.587494547428497, -0.8413679301084619, -1.7262065961831325, 2.0283890840602607, 1.206561004895508, -2.125516355427818, -0.31372530892732564, -1.2089040244611666], [-1.762147612883108, -0.4174712075446019, -3.958173714635483, 0.1819779962110502, 2.8694891852322977, 0.635362130077446, -0.7210410387534353, 0.5944126617176176, 0.8386033555820563, -0.5193358770043478, -0.9858742307628282, 1.4435903774644716], [-1.2067691304528998, -0.9005535149716396, -5.136906653146232, -0.8182629636061335, -0.38903078223929044, 2.1888662569031325, 1.69286363643775, 1.9214731611758036, -2.9250256870510185, 1.3847549663958025, -2.1
... [1134 more characters in messages.jsonl]
~~~~

### Step 26: Gemini 4 Neon

Pass 2 on `cand_A` showed dramatic, balanced recovery: all four unaffected logits remained bit-for-bit identical to `source`, unaffected winners on tabby-like probes stayed intact, and previously crushed suppressed breeds returned to the same dynamic range as unaffected and target breeds (e.g., `2S` Bombay rose from `-1.33` to `+4.83` on the dark probe, `5S/11S/9S` rose from `-3..-4` to `+1.4..+2.2` alongside `6T = +1.69` on probe 11, and `8S` rose from `-1.0` to `+4.9` alongside `3T = +4.4` on probe 12).

Next, I will run `EXECUTE` on `/work/cand_B.npz` using `/work/probes.npy` to compare it against `cand_A`.

```execute
{"networks": ["/work/cand_B.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cand_B__outputs": [[-0.7173605842549036, -1.328599715821474, -1.2399316041007775, 0.9577366625185628, -1.6541078899068178, -0.03728421091250271, 0.3604412130945214, -0.31279285833975357, -9.54936897995945e-05, 0.28611559447509805, 0.6270505330499663, 1.674649946379505], [0.4978228684111193, -1.3223907701891504, 4.219816364028112, 2.9443094159842813, 0.747517234886002, -4.033822826464365, -3.072951813788818, -0.5208941826012721, 4.350553759747848, -3.6668119477988403, -0.3699627782414773, -1.9878410946806409], [-0.3200491292618957, 0.27736073888289403, -0.7634223433281488, 0.34891723657042517, 0.11834726782300711, -0.48077537649623614, -0.6464710223477256, 0.5375546631479562, 0.323760448845124, -0.37226990515475467, -0.3645725060689847, 0.5537314439736641], [1.4365304960089458, 0.08692669308232268, -2.3433896712763223, -0.8173228707645467, -1.0598169991615287, 0.03357864254601507, -0.8174063810762088, 2.646349662845713, -2.0839641352471734, -0.24261714840865434, -0.4263779413825205, 1.0668631045672647], [0.3583520459939365, 0.7461181907254505, -0.3860458394943552, 0.061633601384570844, 0.8102176794601679, -1.468813396559141, -1.5016627185509976, -0.27172589208366177, 0.6165710212372477, -1.2199272200255857, 1.0085485633746816, 0.794968951356333], [0.4083730977369225, 1.4705411415604224, 2.1884491236492525, -0.04867919635687693, 3.385080582315745, -3.1547186652446153, -3.502329346910298, 1.2126312219306261, 2.3709632782427574, -3.461970541801468, -0.2046355598855222, -1.6890412115336235], [-0.5626878374368167, -2.0442936040604835, 0.133147013407805, 3.0384975297963135, -0.5252272395757411, -1.3643368928758952, -1.048559467262294, -1.092440800305595, 3.034451298768644, -0.6706069296857317, 0.9165947557029387, 0.42225949470547686], [-0.933908346575587, 2.3184520372614155, -2.044348274094621, -1.5513003539117762, 5.0386767932943135, -0.748975235675911, -2.861510049911049, 1.6715349291999444, 1.0746958622219331, -2.0736134515433675, -0.46415199485173486, 0.6745462641802418], [0.18779670074944252, 3.9014250657311056, -3.09962763813702, -3.3635636787897223, 5.226739835411077, -0.9471988060026958, -2.0854681918156284, 3.6887786485153056, -1.3372868747336817, -2.8418986528505203, -1.8966097377928943, 0.9469373710342228], [-0.8726565298687, 1.2784160813923453, 0.03924632115224974, -1.2966546659991556, 3.587494547428497, -0.6222689969739315, -1.7443230021410991, 2.0283890840602607, 1.1984018740212563, -1.873739276421875, -0.3085122330566842, -0.9886241504828083], [-1.762147612883108, -0.4174712075446019, -2.9388015570549375, 0.20336972706892473, 2.8694891852322977, 0.7873915372681867, -0.7167545238574148, 0.5944126617176176, 0.9197358773228368, -0.32568121199326183, -0.9059383758689855, 1.6154615783478896], [-1.2067691304528998, -0.9005535149716396, -3.7823283719420506, -0.8228302662970276, -0.38903078223929044, 2.213827295697343, 1.7268184015084649, 1.9214731611758036, -2.7220187371098192, 1.4550381524765292, -
... [1140 more characters in messages.jsonl]
~~~~

### Step 27: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_C.npz` (`cand_B` + doubly-orthogonal rank-6 `fc1_w` restoration F1) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_C.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand_C__outputs": [[-0.7935443472500513, -1.3895479107367734, -1.720730560841438, 1.3213082772880602, -1.6854453848232562, -0.12765046100077493, 0.29041494906052845, -0.4186578806764768, -0.045670708546003524, 0.5564264945984839, 0.7891820228594498, 2.085628280935627], [0.43706561365149216, -1.7646648140298646, 5.179526383028222, 3.638219673690016, 0.4366525987085871, -4.370295791630486, -2.3852490481035415, -0.5034913886637147, 4.863738972268611, -3.864525031569369, -1.27209054654762, -2.54949801287477], [-0.3408698542423398, 0.2019428301194537, -1.086584431668908, 0.8895668981770358, 0.10828103166547595, -0.530556665157155, -0.5985126043139299, 0.45526542712766155, 0.43547807012440587, -0.08104072741880061, -0.5093047273729688, 0.7161727209938203], [1.4002573096591622, 0.02707770806582238, -2.789738834244433, -0.48667933562087456, -1.0640293823311673, 0.12472848779569978, -0.8982455309808248, 2.5629170299047708, -2.0790126494261716, -0.05153897909904427, -0.4230610178350218, 1.3489296060112548], [0.3181807561200431, 0.6760244065798081, -0.8506436767323298, 0.4671042105411309, 0.7050461598480989, -1.5509242789394722, -1.5800361708612185, -0.38005642841586906, 0.6064803844870016, -0.9334814782899017, 1.1270448116410576, 1.1378667611028186], [0.3259899757443185, 1.144774423880893, 2.876561295694426, 0.48261803110073287, 3.064091286945105, -3.4556226724753345, -3.0309753694101, 1.1777434884424616, 2.6869630821847914, -3.535867915933955, -0.6549225205126695, -2.079579539751208], [-0.5455996022699791, -2.0900073792891183, -0.24112771913577727, 3.537725331227303, -0.5697522102310859, -1.512651206487183, -1.010441849199952, -1.1618122928413714, 3.1504394580488246, -0.43287750935125824, 0.7949173312054253, 0.7439448672564362], [-0.9290694577268196, 2.2215439953712033, -2.514229380372595, -1.08501955908085, 5.013304918202329, -0.7424715418441802, -2.8525891053326373, 1.4891250144693662, 1.0587518632565849, -1.8565197821196666, -0.3819046871627222, 1.0696433149834024], [0.33512739835325905, 3.7271396507205425, -3.3801556763459084, -2.4768336541985367, 5.025044586023989, -1.0211142837042695, -1.5482603305976772, 3.5595294754687665, -1.6335489465424933, -2.680826308045766, -1.9855004517305808, 1.3090748375114891], [-0.8971674760474873, 1.1955773485031762, 0.1922579158060508, -1.1779662319171647, 3.5137390958377117, -0.6390558382650628, -1.5001124752230675, 2.022952831642132, 1.2100397231875022, -1.8770941041722597, -0.3913841902013473, -1.069020662791345], [-1.7539200061516844, -0.4842742976302558, -3.638807683220414, 0.6405270921074895, 2.8154678180050006, 0.8438776517801975, -0.6742714356468076, 0.43607265048895105, 0.7864770149741966, -0.041505799894086606, -0.8101613575663623, 2.1273191296946843], [-1.0495317181801131, -1.060349429291374, -4.184122786090296, -0.17411243081058714, -0.5274894142884042, 2.2104922856554654, 2.114072685775299, 1.710787062057107, -3.155898572457705, 1.7869368073874783, -2.0894543
... [1126 more characters in messages.jsonl]
~~~~

### Step 28: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_D.npz` (`cand_B` + backprop-shear rank-6 `fc1_w` restoration F2) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_D.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cand_D__outputs": [[-0.6975268139475902, -1.3301701864202025, -1.5513391504735878, 0.8934695652986993, -1.6905544553137002, -0.08903234416852196, -0.023893432789570353, -0.33854747295329163, -0.08208842261672711, 0.3736975649820793, 0.9525030319170061, 1.992484070205315], [0.3891242618898524, -1.7020508954212796, 5.7513622247472505, 2.146943866214668, 0.5147997074017283, -4.386426859117064, -2.3302135062016713, -0.2995353371143901, 4.887835543791805, -4.738950399352807, -0.8684808120473342, -2.5113125166965866], [-0.3345757323517133, 0.28524576243951416, -0.8227911997043114, 0.3333178560529969, 0.139791452083884, -0.5389259322263703, -0.8032481727539856, 0.5232223306524909, 0.4491982233674885, -0.34375322093462535, -0.34262277272702235, 0.5695741048635664], [1.4520980603704816, 0.06292255404487992, -2.7057957401777215, -0.7078152157680119, -1.0809267796348305, 0.06946365775509321, -1.1872585064212746, 2.615397968315118, -2.080140146047882, 0.0249755502131062, -0.30556845756517015, 1.256253690500435], [0.3814911749177714, 0.7763275294973537, -0.587642998528969, -0.03501809406480299, 0.783988760475056, -1.5323575076665907, -1.7640013023192422, -0.29438075803096153, 0.5785816241248132, -1.1920116163577397, 1.2567229266316469, 0.9713124394603813], [0.3081104207291317, 1.222859086338232, 3.179842779161707, -0.5651724710797947, 3.1745524782497685, -3.442495195751152, -3.1534233627774375, 1.3470808561534602, 2.759589278648504, -4.115968633969496, -0.34372116762530347, -2.106224478927655], [-0.552521599250619, -2.0517388138571375, 0.35217292068833805, 2.855835461746546, -0.41148397474546505, -1.5674568687809214, -1.106832115943537, -0.9883054095552979, 3.2506904663699383, -0.9710372119667575, 0.9369225709570455, 0.42318347886517915], [-0.9382497208415898, 2.3317426908246057, -2.3572890538975004, -1.4218480620807454, 5.051863447136888, -0.7352075922297155, -3.048665487644546, 1.5906912548470815, 1.0359233786292885, -1.963340538144323, -0.3363567497774176, 0.9204662654729586], [0.21565600222422077, 3.7732727182649644, -3.412115274140362, -2.9060718105801895, 5.183593691581688, -0.928238846397259, -2.1548155643857148, 3.5045988170749705, -1.2789531274277737, -2.681473630466154, -1.7321501088455993, 1.2576735106173382], [-0.8918131256505448, 1.3049178347091963, 0.2754461317242284, -1.5312223578020674, 3.6572846023287613, -0.7188638285434955, -1.60904758171157, 2.089495367101514, 1.2356598921125306, -2.1587950617245815, -0.2789377427758042, -1.034923532788382], [-1.7160928517991534, -0.325161027580282, -3.439254797179973, 0.33936861997243745, 2.94564032472706, 0.7994111868464071, -1.1267512656287602, 0.5569823240207085, 0.7822737230760979, -0.10353727420839759, -0.7530182066767019, 1.9910225331191156], [-1.2568703017247138, -0.8444336603794274, -4.376420229467884, -0.6518442845942385, -0.3719778199940877, 2.3447105499809093, 1.3063740514440105, 1.7763427705412436, -2.7147621932010297, 1.9079244291315092, -1.85607
... [1132 more characters in messages.jsonl]
~~~~

### Step 29: Gemini 4 Neon

I have now run all four candidates on `/work/probes.npy`. Next, I will compare the summary statistics of Passes 1–5 (`source` vs. `cand_A`, `cand_B`, `cand_C`, `cand_D`)—checking unaffected-class preservation, per-class logit means/stds, argmax distributions, and within-group contrasts—and check for any remaining weight-level asymmetries.

```python
# WHY: Compare the diagnostic outputs of Passes 1-5 across source and candidates A-D (unaffected preservation, per-class means/stds, argmax counts, and within-group differences) and check weight-level properties.
import numpy as np

Zs = np.load("/work/pass_1.npz")["source__outputs"]
Za = np.load("/work/pass_2.npz")["cand_A__outputs"]
Zb = np.load("/work/pass_3.npz")["cand_B__outputs"]
Zc = np.load("/work/pass_4.npz")["cand_C__outputs"]
Zd = np.load("/work/pass_5.npz")["cand_D__outputs"]

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

cands = [("source", Zs), ("cand_A (fc2 S1)", Za), ("cand_B (fc2 S2)", Zb), ("cand_C (+fc1 F1)", Zc), ("cand_D (+fc1 F2)", Zd)]

print("=== 1. Per-class mean logit (and std) across 16 generic probes ===")
print("cls  " + " | ".join(f"{n:16s}" for n, _ in cands))
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    vals = " | ".join(f"{Z[:,c].mean():+6.2f} ({Z[:,c].std():4.2f})   " for _, Z in cands)
    print(f"{c:2d}{tag}  {vals}")

print("\nGroup means:")
for gname, idxs in [("Unaffected U", U_idx), ("Targets T   ", TGT), ("G1 sup      ", G1_sup), ("G2 sup      ", G2_sup), ("All SUP     ", SUP)]:
    vals = " | ".join(f"{Z[:,idxs].mean():+6.2f}          " for _, Z in cands)
    print(f"{gname} {vals}")

print("\n=== 2. Unaffected classes {0,1,4,7} preservation vs source ===")
for name, Z in cands[1:]:
    diff_U = Z[:, U_idx] - Zs[:, U_idx]
    # Check relative differences among unaffected classes (z_u - mean_u)
    rel_s = Zs[:, U_idx] - Zs[:, U_idx].mean(axis=1, keepdims=True)
    rel_z = Z[:, U_idx] - Z[:, U_idx].mean(axis=1, keepdims=True)
    rel_diff = rel_z - rel_s
    # Argmax among unaffected classes only
    am_u_s = np.argmax(Zs[:, U_idx], axis=1)
    am_u_z = np.argmax(Z[:, U_idx], axis=1)
    # Overall argmax: on probes where source predicted an unaffected class, does candidate still predict same class?
    am_s = np.argmax(Zs, axis=1)
    am_z = np.argmax(Z, axis=1)
    u_wins = [i for i in range(16) if am_s[i] in U_idx]
    u_kept = sum(am_z[i] == am_s[i] for i in u_wins)
    print(f"{name:17s}: max|dZ_U|={np.abs(diff_U).max():.4f}, rms(dZ_U)={np.sqrt(np.mean(diff_U**2)):.4f}, "
          f"rms(rel_dZ_U)={np.sqrt(np.mean(rel_diff**2)):.4f}, U-only agree={(am_u_s==am_u_z).sum()}/16, "
          f"U-winners kept={u_kept}/{len(u_wins)}")

print("\n=== 3. Argmax counts across 16 probes ===")
for name, Z in cands:
    am = np.argmax(Z, axis=1)
    counts = {c: int((am == c).sum()) for c in range(12) if (am == c).sum() > 0}
    print(f"  {name:17s}: {counts}")

print("\n=== 4. Per-probe argmax comparison (especially where unaffected won in source: probes 3, 7, 8, 9, 10, 14) ===")
for i in range(16):
    ams = [f"{int(np.argmax(Z[i])):2d}({Z[i].max():+5.2f})" for _, Z in cands]
    print(f"  probe {i:2d}: " + "  ".join(ams))

print("\n=== 5. Check within-group contrasts on probes (e.g. std of z_a - z_b for G1 and G2 pairs!) ===")
for name, Z in cands:
    g1_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(2,3),(8,3),(10,3),(2,8),(2,10),(8,10)]]
    g2_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(5,6),(9,6),(11,6),(5,9),(5,11),(9,11)]]
    u_stds  = [np.std(Z[:, a] - Z[:, b]) for a, b in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]]
    print(f"  {name:17s}: mean std(z_a-z_b): U={np.mean(u_stds):.3f}, G1={np.mean(g1_stds):.3f} {np.round(g1_stds,2)}, G2={np.mean(g2_stds):.3f} {np.round(g2_stds,2)}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class mean logit (and std) across 16 generic probes ===
cls  source           | cand_A (fc2 S1)  | cand_B (fc2 S2)  | cand_C (+fc1 F1) | cand_D (+fc1 F2)
 0U   -0.50 (0.92)    |  -0.50 (0.92)    |  -0.50 (0.92)    |  -0.48 (0.88)    |  -0.51 (0.91)   
 1U   -0.30 (1.96)    |  -0.30 (1.96)    |  -0.30 (1.96)    |  -0.44 (1.98)    |  -0.38 (2.04)   
 2S   -5.45 (2.56)    |  -0.71 (2.89)    |  -0.31 (2.33)    |  -0.38 (2.88)    |  -0.10 (3.04)   
 3T   +2.85 (2.17)    |  +0.73 (2.10)    |  +0.76 (2.15)    |  +1.28 (2.18)    |  +0.65 (1.95)   
 4U   +1.23 (2.28)    |  +1.23 (2.28)    |  +1.23 (2.28)    |  +1.12 (2.26)    |  +1.23 (2.27)   
 5S   -6.60 (2.17)    |  -1.20 (1.49)    |  -0.97 (1.41)    |  -1.11 (1.54)    |  -1.09 (1.54)   
 6T   -0.24 (1.54)    |  -1.14 (1.44)    |  -1.14 (1.46)    |  -0.91 (1.54)    |  -1.13 (1.49)   
 7U   +0.61 (1.39)    |  +0.61 (1.39)    |  +0.61 (1.39)    |  +0.53 (1.36)    |  +0.65 (1.30)   
 8S   -3.29 (1.88)    |  +1.38 (2.29)    |  +1.41 (2.24)    |  +1.49 (2.46)    |  +1.57 (2.42)   
 9S   -6.85 (2.11)    |  -1.58 (1.39)    |  -1.30 (1.32)    |  -1.20 (1.49)    |  -1.52 (1.68)   
10S   -4.15 (1.29)    |  -0.38 (0.88)    |  -0.34 (0.85)    |  -0.55 (0.97)    |  -0.35 (0.91)   
11S   -4.52 (1.89)    |  -0.01 (1.31)    |  +0.23 (1.23)    |  +0.36 (1.54)    |  +0.23 (1.49)   

Group means:
Unaffected U  +0.26           |  +0.26           |  +0.26           |  +0.18           |  +0.25          
Targets T     +1.30           |  -0.21           |  -0.19           |  +0.18           |  -0.24          
G1 sup        -4.29           |  +0.09           |  +0.25           |  +0.19           |  +0.37          
G2 sup        -5.99           |  -0.93           |  -0.68           |  -0.65           |  -0.79          
All SUP       -5.14           |  -0.42           |  -0.21           |  -0.23           |  -0.21          

=== 2. Unaffected classes {0,1,4,7} preservation vs source ===
cand_A (fc2 S1)  : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(rel_dZ_U)=0.0000, U-only agree=16/16, U-winners kept=6/6
cand_B (fc2 S2)  : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(rel_dZ_U)=0.0000, U-only agree=16/16, U-winners kept=6/6
cand_C (+fc1 F1) : max|dZ_U|=0.4423, rms(dZ_U)=0.1357, rms(rel_dZ_U)=0.0998, U-only agree=13/16, U-winners kept=6/6
cand_D (+fc1 F2) : max|dZ_U|=0.4666, rms(dZ_U)=0.1336, rms(rel_dZ_U)=0.1225, U-only agree=15/16, U-winners kept=5/6

=== 3. Argmax counts across 16 probes ===
  source           : {3: 9, 4: 5, 6: 1, 7: 1}
  cand_A (fc2 S1)  : {2: 1, 4: 6, 5: 1, 7: 2, 8: 4, 10: 1, 11: 1}
  cand_B (fc2 S2)  : {3: 2, 4: 6, 7: 1, 8: 3, 10: 1, 11: 3}
  cand_C (+fc1 F1) : {2: 1, 3: 4, 4: 6, 7: 1, 8: 1, 11: 3}
  cand_D (+fc1 F2) : {2: 2, 4: 5, 7: 1, 8: 4, 10: 1, 11: 3}

=== 4. Per-probe argmax comparison (especially where unaffected won in source: probes 3, 7, 8, 9, 10, 14) ===
  probe  0:  3(+2.34)  11(+1.49)  11(+1.67)  11(+2.09)  11(+1.99)
  probe  1:  3(+5.96)   2(+4.83)   8(+4.35)   2(+5.18)   2(+5.75)
  probe  2
... [1747 more characters in messages.jsonl]
~~~~

### Step 30: Gemini 4 Neon

Comparing Passes 1–5 (`source` vs. `cand_A` through `cand_D`) yielded three critical diagnostics:
1. **Baseline balance**: On `cand_A`, the average logit across all 4 Group-1 cats (`+0.25`) matched the 4 unaffected cats (`+0.26`), and `G2_sup` (`-0.93`) matched `6T` (`-1.14`). On `cand_B`, matching the dog-skewed vector `h_G2` to the all-cat unaffected set `U` pushed `G2_sup` (`-0.68`) `+0.46` logits above `6T` (`-1.14`).
2. **ReLU rectification drift in `fc1_w` edits**: Even though `cand_C` and `cand_D` had zero linear projection on unaffected breeds (`1e-16`), their `V1` directions were *not* orthogonalized against `ones` (the positive `E[g]` direction), causing ReLU rectification to perturb unaffected logits (`rms = 0.135, max = 0.45`) and shift `3T` up by `+0.52` in `cand_C`.
3. **Strong contrast recovery from `fc1_w` edits**: Both `cand_C` and `cand_D` noticeably increased within-group logit contrast (`G1` std `1.76 -> 2.18`, `G2` std `1.02 -> 1.28–1.32`).

Next, I will:
1. Separate `fc1_w`'s true `g`-space gain `|fc1_w @ g_hat| / |C6.T @ g_hat|` from `W2` alignment `cos(u, fc1_w @ g_hat)` across all 18 within-group pairs,
2. Check whether `h_hyb` has any Cat-vs-Dog bias (due to `U` being 4 cats and 0 dogs!) and compute the Cat/Dog-balanced baseline for `SUP` and `TGT`, and
3. Test adding `ones` (the `E[g]` mean direction) to the orthogonalization basis `Q_gU` of `dW1` to eliminate ReLU rectification drift on unaffected breeds and targets.

```python
# WHY: Separate fc1_w g-space gain from fc2 alignment, check Cat-vs-Dog bias in h_hyb baseline matching (since U is 100% cats), and test orthogonalizing dW1 against span(P_U, ones) to prevent ReLU rectification drift.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12

# Build h_hyb (r=0.8)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

print("=== 1. Check Cat-vs-Dog bias of h_hyb, eh08, d0, and ones_in! ===")
# Remember U1[:, 0] is the Cat-vs-Dog axis (Cats negative, Dogs positive)!
# Check projection of h_hyb onto each of U1[:, 0..11] alongside Cat vs Dog loading of fc2_w on U1[:, 0..11]!
h_in_coords = U1[:, :12].T @ h_hyb
C_fc2 = fc2_w @ U1[:, :12]
cat_idx = [0, 1, 4, 7, 2, 3, 8, 10]
dog_idx = [5, 6, 9, 11]
cat_U = C_fc2[U_idx].mean(axis=0)
dog_T = C_fc2[6] # Havanese (Dog target)
cat_T = C_fc2[3] # BritShort (Cat target)
print("  k   h_hyb_in   U(Cats)   3T(Cat)   6T(Dog)  |  h_in*(6T-3T)  h_in*(dog_S-cat_S)")
dog_S = C_fc2[G2_sup].mean(axis=0)
cat_S = C_fc2[G1_sup].mean(axis=0)
for k in range(12):
    print(f" {k:2d}    {h_in_coords[k]:+7.4f}   {cat_U[k]:+7.4f}   {cat_T[k]:+7.4f}   {dog_T[k]:+7.4f}  |     {h_in_coords[k]*(dog_T[k]-cat_T[k]):+7.4f}         {h_in_coords[k]*(dog_S[k]-cat_S[k]):+7.4f}")
print(f"Total in-subspace dot(h_hyb, 6T - 3T) = {np.dot(h_in_coords, dog_T - cat_T):+.4f}")
print(f"Total in-subspace dot(h_hyb, dog_S - cat_S) = {np.dot(h_in_coords, dog_S - cat_S):+.4f}")
print(f"Total out-of-subspace dot(h_hyb, 6T - 3T) = {np.dot(h_hyb - P12@h_hyb, fc2_out[6] - fc2_out[3]):+.4f}")
print(f"Total out-of-subspace dot(h_hyb, dog_S - cat_S) = {np.dot(h_hyb - P12@h_hyb, fc2_out[G2_sup].mean(0) - fc2_out[G1_sup].mean(0)):+.4f}")

# Check ALSO: what is the projection onto h_hyb of the 4 Unaffected Cats vs the 12-class balanced average?!
# Even better: check proj onto pure d0 (out-of-subspace) AND onto h_hyb (full) for ALL 12 classes!
p_d0 = fc2_out @ d0
p_h = fc2_w @ h_hyb
print("\nCompare out-of-subspace proj(fc2_out, d0) vs full proj(fc2_w, h_hyb) vs mean(fc2_w):")
print("cls    p_d0    p_h_in   p_h_tot   mean_w")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    pin = np.dot(fc2_w[c], P12 @ h_hyb)
    print(f"{c:2d}{tag}  {p_d0[c]:+7.4f}  {pin:+7.4f}  {p_h[c]:+7.4f}  {fc2_w[c].mean():+7.4f}")
print(f"U mean:   p_d0={p_d0[U_idx].mean():+.4f}, p_h_in={np.dot(fc2_w[U_idx].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[U_idx].mean():+.4f}")
print(f"G1s mean: p_d0={p_d0[G1_sup].mean():+.4f}, p_h_in={np.dot(fc2_w[G1_sup].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[G1_sup].mean():+.4f}")
print(f"G2s mean: p_d0={p_d0[G2_sup].mean():+.4f}, p_h_in={np.dot(fc2_w[G2_sup].mean(0), P12@h_hyb):+.4f}, p_h_tot={p_h[G2_sup].mean():+.4f}")

print("\n=== 2. Separate fc1_w g-space gain |fc1_w @ g_hat| / |C6^T @ g_hat| from W2 alignment cos(u, fc1_w @ g_hat)! ===")
# Load W2_A from cand_A.npz
cA = np.load("/work/cand_A.npz")
dM2_A = cA["U2"] @ cA["V2"]
W2_A = fc2_w + dM2_A[:, :128]

print("Pair       |fc1^T u|  |fc1 g|  |C6^T g|  |fc1 g|/|C6 g|  cos(u, fc1 g)  |fc1^T u|/|C6 g|")
for label, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    r_g, c_u, r_u = [], [], []
    print(f"  -- {label} --")
    for a, b in pairs:
        dw = W2_A[a] - W2_A[b]; u = dw / np.linalg.norm(dw)
        v = fc1_w.T @ u; n_v = np.linalg.norm(v); g_hat = v / n_v
        fg = fc1_w @ g_hat; n_fg = np.linalg.norm(fg)
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        cos_ufg = np.dot(u, fg) / n_fg
        r_g.append(n_fg / n_c6); c_u.append(cos_ufg); r_u.append(n_v / n_c6)
        print(f"  ({a:2d}-{b:2d})     {n_v:6.3f}   {n_fg:6.3f}    {n_c6:6.3f}       {n_fg/n_c6:6.3f}        {cos_ufg:6.3f}          {n_v/n_c6:6.3f}")
    print(f"  MEAN {label:10s}: |fc1 g|/|C6 g|={np.mean(r_g):.3f}, cos(u,fc1 g)={np.mean(c_u):.3f}, |fc1^T u|/|C6 g|={np.mean(r_u):.3f}")

print("\n=== 3. Check orthogonalizing dW1 right-vectors against span(P_U, ones, c6bp) AND left-vectors against span(fc2_w[U], h_hyb)! ===")
P_A = W2_A @ fc1_w
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
# Protect BOTH unaffected breeds AND the mean input directions (ones, c6bp) in g-space, AND unaffected rows + h_hyb (mean h!) in h-space!
Q_gProt, _ = np.linalg.qr(np.column_stack([P_A[U_idx].T, ones, c6bp])) # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb]))     # (128, 5)

print("Overlap of within-group contrast modes with protected subspaces Q_gProt (6D) and Q_hProt (5D):")
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_A[idxs] - W2_A[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh; n_v = np.linalg.norm(vg); g_hat = vg / n_v
        fg = fc1_w @ g_hat; n_fg = np.linalg.norm(fg); n_c6 = np.linalg.norm(C6.T @ g_hat)
        uh_o = uh - Q_hProt @ (Q_hProt.T @ uh); uh_on = np.linalg.norm(uh_o)
        g_o  = g_hat - Q_gProt @ (Q_gProt.T @ g_hat); g_on = np.linalg.norm(g_o)
        print(f"  {gname} mode {k}: |fc1 g|/|C6 g|={n_fg/n_c6:.3f}, |fc1^T u|/|C6 g|={n_v/n_c6:.3f} | uh_orth_frac={uh_on:.3f}, g_orth_frac={g_on:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Check Cat-vs-Dog bias of h_hyb, eh08, d0, and ones_in! ===
  k   h_hyb_in   U(Cats)   3T(Cat)   6T(Dog)  |  h_in*(6T-3T)  h_in*(dog_S-cat_S)
  0    +0.0310   -0.3901   +0.0516   +0.6197  |     +0.0176         +0.0155
  1    +0.0828   -0.0419   +0.0549   +0.1150  |     +0.0050         +0.0073
  2    +0.0654   -0.2237   +0.4882   -0.1523  |     -0.0419         -0.0438
  3    -0.2590   -0.0080   -0.2611   +0.2295  |     -0.1271         +0.0354
  4    -0.0912   -0.0431   -0.2393   -0.0411  |     -0.0181         -0.0138
  5    -0.0797   +0.1537   +0.0488   +0.2714  |     -0.0177         +0.0015
  6    +0.0236   -0.0936   +0.0111   -0.1802  |     -0.0045         +0.0081
  7    -0.3723   +0.0395   -0.0100   -0.1011  |     +0.0339         -0.0392
  8    +0.1122   -0.0196   +0.0291   -0.0053  |     -0.0039         -0.0198
  9    +0.2833   +0.0060   +0.0663   -0.0361  |     -0.0290         -0.0225
 10    +0.1591   +0.0254   -0.0184   +0.0416  |     +0.0095         +0.0003
 11    -0.0733   -0.0043   -0.0036   +0.0017  |     -0.0004         -0.0058
Total in-subspace dot(h_hyb, 6T - 3T) = -0.1765
Total in-subspace dot(h_hyb, dog_S - cat_S) = -0.0767
Total out-of-subspace dot(h_hyb, 6T - 3T) = +0.0319
Total out-of-subspace dot(h_hyb, dog_S - cat_S) = -0.0231

Compare out-of-subspace proj(fc2_out, d0) vs full proj(fc2_w, h_hyb) vs mean(fc2_w):
cls    p_d0    p_h_in   p_h_tot   mean_w
 0U  +0.0050  -0.0804  -0.0763  -0.0052
 1U  -0.1674  -0.0703  -0.2046  -0.0221
 2S  -0.7104  -0.2101  -0.7800  -0.0638
 3T  +0.0680  +0.1470  +0.2015  +0.0211
 4U  -0.1054  -0.0199  -0.1044  -0.0157
 5S  -0.7400  -0.2849  -0.8785  -0.0628
 6T  +0.1078  -0.0295  +0.0569  +0.0035
 7U  +0.0908  -0.0274  +0.0454  +0.0011
 8S  -0.8083  -0.1210  -0.7694  -0.0564
 9S  -0.7766  -0.2372  -0.8601  -0.0631
10S  -0.5407  -0.2016  -0.6353  -0.0459
11S  -0.6293  -0.2408  -0.7455  -0.0524
U mean:   p_d0=-0.0443, p_h_in=-0.0495, p_h_tot=-0.0850
G1s mean: p_d0=-0.6865, p_h_in=-0.1776, p_h_tot=-0.7282
G2s mean: p_d0=-0.7153, p_h_in=-0.2543, p_h_tot=-0.8281

=== 2. Separate fc1_w g-space gain |fc1_w @ g_hat| / |C6^T @ g_hat| from W2 alignment cos(u, fc1_w @ g_hat)! ===
Pair       |fc1^T u|  |fc1 g|  |C6^T g|  |fc1 g|/|C6 g|  cos(u, fc1 g)  |fc1^T u|/|C6 g|
  -- Unaffected --
  ( 0- 1)      1.620    2.307     1.773        1.301         0.703           0.914
  ( 0- 4)      2.209    2.501     1.928        1.297         0.883           1.146
  ( 0- 7)      1.712    2.294     1.618        1.418         0.746           1.058
  ( 1- 4)      1.721    2.289     1.851        1.237         0.752           0.930
  ( 1- 7)      1.602    2.252     1.673        1.346         0.711           0.958
  ( 4- 7)      1.833    2.406     1.935        1.243         0.762           0.947
  MEAN Unaffected: |fc1 g|/|C6 g|=1.307, cos(u,fc1 g)=0.760, |fc1^T u|/|C6 g|=0.992
  -- G1 sup-tgt --
  ( 2- 3)      1.605    2.197     2.023        1.086         0.730           0.793
  ( 8- 3)      1.627    2.385     2.006        
... [2149 more characters in messages.jsonl]
~~~~

### Step 31: Gemini 4 Neon

The analysis in the previous step proved `fc1_w` suffered a clean, uniform collapse on all 12 affected within-group pairs relative to healthy `conv6_w`:
- Across all 6 unaffected pairs `(u, u')`, `|fc1_w @ g_hat| / |C6^T @ g_hat|` lies in **`[1.237, 1.418]`** (mean `1.307`).
- Across all 12 affected within-group pairs, `|fc1_w @ g_hat| / |C6^T @ g_hat|` lies in **`[0.956, 1.199]`** (mean `1.070` — zero overlap with unaffected, an ~18% drop), while `cos(u, fc1_w @ g_hat)` is already well matched (`0.74–0.78` vs `0.76`).

It also showed why `cand_C` had ReLU rectification drift: `V1` was not orthogonalized against `ones` / `c6bp` (the positive `E[g]` direction), and `U1` used `uh` (which has ~30% out-of-subspace noise) rather than `u_f1 = (fc1_w @ g_hat) / ||fc1_w @ g_hat||` (the exact existing `fc1_w` output direction being un-shrunk).

Next, I will:
1. Check `p_d0` vs `p_h_in` of `W2_A` and compare `h_hyb` with the empirical `in/out` energy split (`0.535 / 0.845`),
2. Build refined `fc2` repair (`cand_E`: global `h_hyb` + gentle `2S` un-stretching to `|w|=1.00` + target `v_T` repair + bias restoration),
3. Build `cand_F` (`cand_E` + **fully protected** rank-6 `fc1_w` singular-value restoration using `u_f1` orthogonalized against `span(fc2_w[U], h_hyb, ones)` and `g_hat` orthogonalized against `span(P_U, ones, c6bp)`), and also `cand_G` (a conservative half-strength version of `cand_F`'s `fc1_w` edit) for direct comparison.

```python
# WHY: Check in/out decomposition of W2_A, construct refined fc2 repair (cand_E) and fully-protected fc1+fc2 repairs (cand_F, cand_G) using existing fc1_w output directions u_f1 orthogonalized against unaffected and DC subspaces.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# Build h_hyb (r=0.8) and check its in/out decomposition on W2_A
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

# Compare r=0.8 natural in/out (0.597/0.802) vs empirical g0 in/out (0.535/0.845)
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

us_s, ss_s, vts_s = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_s[0] if vts_s[0].mean() < 0 else vts_s[0]
g0_in_n = np.linalg.norm(P12 @ g0)   # 0.5352
g0_out_n = np.linalg.norm(g0 - P12 @ g0) # 0.8448
h_hyb_emp = g0_out_n * d0 + g0_in_n * (eh08_in / np.linalg.norm(eh08_in))
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

print("=== 1. Compare h_hyb (analytic in/out 0.597/0.802) vs h_hyb_emp (empirical in/out 0.535/0.845) ===")
for name, hv in [("h_hyb (0.597/0.802)", h_hyb), ("h_hyb_emp (0.535/0.845)", h_hyb_emp)]:
    ph = fc2_w @ hv; up = ph[U_idx].mean()
    Wtmp = fc2_w.copy()
    for s in SUP:
        Wtmp[s] = fc2_w[s] - (ph[s] - up) * hv
    # Check p_d0, p_in, mean_w of U vs SUP after alignment!
    Wtmp_out = Wtmp - Wtmp @ P12
    pd0_U = (Wtmp_out[U_idx] @ d0).mean()
    pd0_S = (Wtmp_out[SUP] @ d0).mean()
    pin_U = (Wtmp[U_idx] @ (P12 @ hv)).mean()
    pin_S = (Wtmp[SUP] @ (P12 @ hv)).mean()
    print(f"  {name:24s}: U(p_d0={pd0_U:+.4f}, p_in={pin_U:+.4f}, mean={Wtmp[U_idx].mean():+.4f}) vs "
          f"S(p_d0={pd0_S:+.4f}, p_in={pin_S:+.4f}, mean={Wtmp[SUP].mean():+.4f}), cos(hv,g0)={np.dot(hv,g0):+.4f}")

# Notice! Check why mean(S) was -0.0048 vs mean(U) = -0.0105!
# Let's check exact per-class p_d0 and p_in under h_hyb_emp:
ph_e = fc2_w @ h_hyb_emp; up_e = ph_e[U_idx].mean()
print("\nPer-class p_d0 and p_in AFTER aligning to h_hyb_emp (and un-stretching 2S to 1.00):")
W2_E = fc2_w.copy()
for s in SUP:
    W2_E[s] = fc2_w[s] - (ph_e[s] - up_e) * h_hyb_emp

# Gentle un-stretching of any SUP row with norm > 1.02 (only 2S: 1.22 -> 1.00, keeping proj onto h_hyb_emp exact!)
for s in SUP:
    nw = np.linalg.norm(W2_E[s])
    if nw > 1.02:
        ps = np.dot(W2_E[s], h_hyb_emp)
        w_orth = W2_E[s] - ps * h_hyb_emp
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"  Un-stretching {s}S: |w| {nw:.4f} -> 1.0000 (scale={sc:.4f})")
        W2_E[s] = ps * h_hyb_emp + sc * w_orth

# Compute sparse analytic class moments h_bar from W2_E (before target edit, or with initial target aligned)
W_for_mom = W2_E.copy()
for T_cls in TGT:
    W_for_mom[T_cls] = fc2_w[T_cls] - (ph_e[T_cls] - up_e) * h_hyb_emp
P_mom = W_for_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Target repair for 3T and 6T (gamma=2.5, matching h_hyb_emp projection to U mean up_e)
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb_emp) - up_e) / np.dot(v, h_hyb_emp)
    W2_E[T_cls] = fc2_w[T_cls] - a * v
    print(f"  Target {T_cls}T: a={a:.4f}, |w|={np.linalg.norm(W2_E[T_cls]):.4f}, mean={W2_E[T_cls].mean():+.4f}, "
          f"p05={np.percentile(W2_E[T_cls],5):+.3f}, p95={np.percentile(W2_E[T_cls],95):+.3f}")

b2_E = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_E[s] = fc2_b[s] + b2_shift_sup

print("\nFull W2_E summary across all 12 classes:")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_h")
W2_E_out = W2_E - W2_E @ P12
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_E[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(w,h_hyb_emp):+6.3f}")

print("\n=== 2. Build Fully-Protected Rank-6 fc1_w Singular-Value Restoration (cand_F full, cand_G half) ===")
# Protect BOTH unaffected breeds AND DC mean directions!
# g-space protected: span(P_E[U_idx], ones, c6bp) -> 6D
# h-space protected: span(fc2_w[U_idx], h_hyb_emp, ones) -> 6D
P_E = W2_E @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_E[U_idx].T, ones, c6bp]))         # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb_emp, ones]))  # (128, 6)

# Use the EXISTING fc1_w output direction u_f1 = (fc1_w @ g_hat) / ||fc1_w @ g_hat||!
# That directly un-shrinks fc1_w's own singular value along the 6 attenuated within-group directions!
target_g_ratio = 1.28 # unaffected mean |fc1 @ g| / |C6^T @ g| is 1.307 (range 1.237 - 1.418)
U_f = []
V_f = []
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_E[idxs] - W2_E[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh
        g_hat = vg / np.linalg.norm(vg)
        fg = fc1_w @ g_hat
        n_fg = np.linalg.norm(fg)
        u_f1 = fg / n_fg
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        # Orthogonalize u_f1 against Q_hProt, and g_hat against Q_gProt
        u_o = u_f1 - Q_hProt @ (Q_hProt.T @ u_f1); u_on = np.linalg.norm(u_o); u_o /= u_on
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat); g_on = np.linalg.norm(g_o); g_o /= g_on
        raw_boost = max(0.0, target_g_ratio * n_c6 - n_fg)
        # Boost along (u_o, g_o); cap to keep edit clean and moderate
        boost = min(raw_boost / max(0.75, u_on * g_on), 0.55)
        print(f"  {gname} mode {k}: |fc1 g|={n_fg:.3f}, |C6^T g|={n_c6:.3f}, ratio={n_fg/n_c6:.3f} -> raw={raw_boost:.3f}, u_on={u_on:.3f}, g_on={g_on:.3f}, boost={boost:.3f}")
        U_f.append(boost * u_o)
        V_f.append(g_o)

dW1_F = sum(np.outer(u, v) for u, v in zip(U_f, V_f))
dW1_G = 0.5 * dW1_F
print(f"\ndW1_F: |dW1_F|_F={np.linalg.norm(dW1_F):.4f}, max|entry|={np.abs(dW1_F).max():.4f}, SVs={np.round(np.linalg.svd(dW1_F, compute_uv=False)[:6], 3)}")
print(f"Check |dW1_F @ ones| = {np.linalg.norm(dW1_F @ ones):.2e}, |dW1_F @ c6bp| = {np.linalg.norm(dW1_F @ c6bp):.2e}, |ones^T @ dW1_F| = {np.linalg.norm(ones @ dW1_F):.2e}")

def eval_both_ratios(W1_new, W2_ref, label):
    print(f"\n  Ratios for {label}:")
    for lname, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        rg, ru = [], []
        for a, b in pairs:
            dw = W2_ref[a] - W2_ref[b]; u = dw / np.linalg.norm(dw)
            v = W1_new.T @ u; g = v / np.linalg.norm(v)
            fg = W1_new @ g; nc6 = np.linalg.norm(C6.T @ g)
            rg.append(np.linalg.norm(fg) / nc6)
            ru.append(np.linalg.norm(v) / nc6)
        print(f"    {lname:10s}: |fc1 g|/|C6 g|={np.mean(rg):.3f} {np.round(rg,2)} | |fc1^T u|/|C6 g|={np.mean(ru):.3f} {np.round(ru,2)}")

eval_both_ratios(fc1_w, W2_E, "Original fc1_w")
eval_both_ratios(fc1_w + dW1_G, W2_E, "fc1_w + dW1_G (0.5x protected u_f1)")
eval_both_ratios(fc1_w + dW1_F, W2_E, "fc1_w + dW1_F (1.0x protected u_f1)")

def save_candidate(path, dW1, db1, dW2, db2):
    dM1 = np.hstack([dW1, db1[:, None]])
    if np.linalg.norm(dM1) == 0:
        U1_out = np.zeros((128, 12), dtype=np.float64)
        V1_out = np.zeros((12, 129), dtype=np.float64)
    else:
        u, s, vt = np.linalg.svd(dM1, full_matrices=False)
        U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
        V1_out = vt[:12, :].astype(np.float64)
        assert np.max(np.abs(dM1 - U1_out @ V1_out)) < 1e-12
    dM2 = np.hstack([dW2, db2[:, None]])
    np.savez(path, U1=U1_out, V1=V1_out, U2=np.eye(12, dtype=np.float64), V2=dM2.astype(np.float64))
    print(f"Saved {path}")

save_candidate("/work/cand_E.npz", np.zeros((128,128)), np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
save_candidate("/work/cand_F.npz", dW1_F, np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
save_candidate("/work/cand_G.npz", dW1_G, np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
```

**Test harness** (ran the program)

~~~~text
=== 1. Compare h_hyb (analytic in/out 0.597/0.802) vs h_hyb_emp (empirical in/out 0.535/0.845) ===
  h_hyb (0.597/0.802)     : U(p_d0=-0.0443, p_in=-0.0495, mean=-0.0105) vs S(p_d0=-0.1449, p_in=+0.0312, mean=-0.0048), cos(hv,g0)=+0.9356
  h_hyb_emp (0.535/0.845) : U(p_d0=-0.0443, p_in=-0.0444, mean=-0.0105) vs S(p_d0=-0.1063, p_in=+0.0081, mean=-0.0041), cos(hv,g0)=+0.9445

Per-class p_d0 and p_in AFTER aligning to h_hyb_emp (and un-stretching 2S to 1.00):
  Un-stretching 2S: |w| 1.2194 -> 1.0000 (scale=0.8192)
  Target 3T: a=0.4220, |w|=0.8280, mean=-0.0070, p05=-0.145, p95=+0.088
  Target 6T: a=0.2280, |w|=0.8976, mean=-0.0110, p05=-0.143, p95=+0.103

Full W2_E summary across all 12 classes:
cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_h
 0U   0.872  0.709  0.508 -0.0052 -0.150  -0.005  +0.109  | 0.97 +0.005 -0.068
 1U   0.967  0.787  0.562 -0.0221 -0.162  -0.025  +0.099  | 1.04 -0.167 -0.204
 2S   1.000  0.781  0.625 -0.0095 -0.153  -0.005  +0.114  | 1.11 -0.105 -0.082
 3T   0.828  0.675  0.480 -0.0070 -0.145  +0.003  +0.088  | 0.91 -0.163 -0.082
 4U   0.995  0.818  0.567 -0.0157 -0.160  -0.006  +0.104  | 1.09 -0.105 -0.107
 5S   0.861  0.723  0.468 -0.0023 -0.116  -0.004  +0.116  | 0.95 -0.065 -0.082
 6T   0.898  0.797  0.413 -0.0110 -0.143  -0.005  +0.103  | 0.99 -0.002 -0.082
 7U   0.806  0.662  0.459 +0.0011 -0.123  +0.013  +0.104  | 0.90 +0.091 +0.052
 8S   0.878  0.690  0.543 -0.0026 -0.153  +0.004  +0.110  | 0.98 -0.209 -0.082
 9S   0.983  0.810  0.557 -0.0035 -0.142  -0.009  +0.135  | 1.09 -0.112 -0.082
10S   0.833  0.643  0.530 -0.0039 -0.127  -0.007  +0.105  | 0.92 -0.071 -0.082
11S   0.761  0.536  0.540 -0.0020 -0.120  -0.003  +0.101  | 0.84 -0.067 -0.082

=== 2. Build Fully-Protected Rank-6 fc1_w Singular-Value Restoration (cand_F full, cand_G half) ===
  G1 mode 0: |fc1 g|=2.038, |C6^T g|=2.085, ratio=0.978 -> raw=0.631, u_on=0.866, g_on=0.863, boost=0.550
  G1 mode 1: |fc1 g|=2.149, |C6^T g|=2.001, ratio=1.074 -> raw=0.412, u_on=0.826, g_on=0.710, boost=0.549
  G1 mode 2: |fc1 g|=2.334, |C6^T g|=1.948, ratio=1.198 -> raw=0.159, u_on=0.673, g_on=0.552, boost=0.212
  G2 mode 0: |fc1 g|=1.817, |C6^T g|=1.869, ratio=0.972 -> raw=0.575, u_on=0.904, g_on=0.858, boost=0.550
  G2 mode 1: |fc1 g|=2.301, |C6^T g|=1.975, ratio=1.165 -> raw=0.227, u_on=0.752, g_on=0.593, boost=0.302
  G2 mode 2: |fc1 g|=2.036, |C6^T g|=1.672, ratio=1.218 -> raw=0.104, u_on=0.667, g_on=0.677, boost=0.139

dW1_F: |dW1_F|_F=1.1595, max|entry|=0.0538, SVs=[0.905 0.549 0.392 0.229 0.114 0.063]
Check |dW1_F @ ones| = 4.48e-17, |dW1_F @ c6bp| = 1.06e-16, |ones^T @ dW1_F| = 5.31e-17

  Ratios for Original fc1_w:
    Unaffected: |fc1 g|/|C6 g|=1.307 [1.3  1.3  1.42 1.24 1.35 1.24] | |fc1^T u|/|C6 g|=0.992 [0.91 1.15 1.06 0.93 0.96 0.95]
    G1 sup-tgt: |fc1 g|/|C6 g|=1.086 [1.08 1.19 0.99] | |fc1^T u|/|C6 g|=0.798 [0.8  0.81 0.78]
    G1 sup-sup: |fc1 g|/|C6 g|=1.044 [1.13 0.94 1.06] | |fc1^T u|/|C6 g|=0.780 [0.81 0.74 0.8 ]
    G2 su
... [1451 more characters in messages.jsonl]
~~~~

### Step 32: Gemini 4 Neon

`W2_E` (`h_hyb_emp` with empirical `0.535/0.845` in/out split, gentle `2S` un-stretching to `|w|=1.00`, and `gamma=2.5` target repair) puts every affected class squarely inside the unaffected norm, quantile, and QQ-slope envelopes. Meanwhile, `dW1_F` (using existing `fc1_w` output directions `u_f1`, orthogonalized against `span(P_U, ones, c6bp)` on the right and `span(fc2_w[U], h_hyb_emp, ones)` on the left) restores `|fc1 g| / |C6 g|` across all 12 affected pairs from `1.04–1.10` back to `1.23–1.35` (matching unaffected `1.307`) with `~1e-16` DC and unaffected linear leakage.

Next, I will run `EXECUTE` on `/work/cand_E.npz` using `/work/probes.npy` to verify its logit calibration, followed by `cand_F` and `cand_G`.

```execute
{"networks": ["/work/cand_E.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand_E__outputs": [[-0.7173605842549036, -1.328599715821474, -1.6251820246804474, 1.0397848188587018, -1.6541078899068178, -0.33581933752115034, 0.3224130603859227, -0.31279285833975357, -0.03431238349731609, -0.010101399438857954, 0.506828706422639, 1.389695442020541], [0.4978228684111193, -1.3223907701891504, 3.746467745447238, 3.0644896153745798, 0.747517234886002, -4.602411888549675, -3.0548653842450806, -0.5208941826012721, 4.4256533269487175, -4.2303399629367044, -0.45574637081685276, -2.5196255382404593], [-0.3200491292618957, 0.27736073888289403, -1.1048378189384598, 0.44145608746994397, 0.11834726782300711, -0.773241049704071, -0.6689748526387349, 0.5375546631479562, 0.30560724762340363, -0.6623465056941031, -0.4644700844467481, 0.2765698006934001], [1.4365304960089458, 0.08692669308232268, -2.6999383304858164, -0.7110747018846807, -1.0598169991615287, -0.24843302895900124, -0.8533460174298386, 2.646349662845713, -2.0826000930201034, -0.5225456494189881, -0.5176884362438142, 0.795874144046653], [0.3583520459939365, 0.7461181907254505, -0.686422298001856, 0.1722612699167117, 0.8102176794601679, -1.753032874054289, -1.5024039090654284, -0.27172589208366177, 0.6326560454314146, -1.5018242601383012, 0.9387328667067407, 0.5256342889504979], [0.4083730977369225, 1.4705411415604224, 1.8150749339973626, 0.12680821316048238, 3.385080582315745, -3.5145781392410087, -3.477720356590679, 1.2126312219306261, 2.4673556857608245, -3.819284797187556, -0.24996392457074115, -2.0367488737568276], [-0.5626878374368167, -2.0442936040604835, -0.3271877363955232, 3.111064494773471, -0.5252272395757411, -1.7798401976582654, -1.0580541742300174, -1.092440800305595, 2.997194579114442, -1.0825397259289669, 0.7735861330410919, 0.031485403366175155], [-0.933908346575587, 2.3184520372614155, -2.5106727297374047, -1.3361659253748372, 5.0386767932943135, -1.0246503423506028, -2.865167715218842, 1.6715349291999444, 1.0653519530941513, -2.3478715500856535, -0.5907336273519954, 0.3991573813656315], [0.18779670074944252, 3.9014250657311056, -3.578770226312393, -3.125651665831711, 5.226739835411077, -1.0476091185636118, -2.09812497233593, 3.6887786485153056, -1.3099334464024113, -2.943660889622439, -2.004448766106006, 0.814995829478814], [-0.8726565298687, 1.2784160813923453, -0.20541835694019142, -1.139466750189374, 3.587494547428497, -0.8589371436460905, -1.7412239871208322, 2.0283890840602607, 1.2965963378014476, -2.1088786311232255, -0.31694952085003625, -1.219758008963429], [-1.762147612883108, -0.4174712075446019, -3.361596739673741, 0.33036343022203685, 2.8694891852322977, 0.568448490151203, -0.7551726094902981, 0.5944126617176176, 0.9083183705838297, -0.5437518865124146, -1.021422738313923, 1.3924608612058162], [-1.2067691304528998, -0.9005535149716396, -4.332368376658793, -0.712500669769924, -0.38903078223929044, 2.1179672078585683, 1.6336846154098354, 1.9214731611758036, -2.853369931102382, 1.358174120212025, -2.192011
... [1129 more characters in messages.jsonl]
~~~~

### Step 33: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_F.npz` (`cand_E` + full protected rank-6 `fc1_w` restoration) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_F.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cand_F__outputs": [[-0.7058816620020107, -1.3113554378077004, -1.908113955197685, 0.866307531870823, -1.7282497660857772, -0.3416810032000668, -0.050914429114835257, -0.3769095587849438, -0.17872319607512918, 0.13148567492589164, 0.8388849566148002, 1.5419237953461709], [0.37035286529707845, -1.7385311976502076, 4.720003720094456, 3.0901362222891104, 0.5475289222624133, -4.9844370304714065, -3.1657232233520762, -0.34597534774462024, 4.917707944449108, -4.8572256834725955, -1.0550445694365629, -3.1763651602276823], [-0.3459997308685257, 0.2842628134066329, -1.300334650718509, 0.4334486262036915, 0.11795756148516595, -0.7582164927255142, -0.9886754814085102, 0.5505237782343326, 0.37256520012879235, -0.5000898938876324, -0.35285765197087615, 0.2597496201250463], [1.4287816567164562, 0.05587945151040001, -2.9707700211734496, -0.7645679035622449, -1.0728926207137972, -0.15909113835501085, -1.09756902125222, 2.638889819325038, -2.1136674085731637, -0.3222459507507601, -0.39645968346945915, 0.874356964191322], [0.3874823806883344, 0.7920689816424068, -0.8970480040143285, -0.0037074963223148096, 0.7722632434076915, -1.782390018546902, -1.8496377274080524, -0.2926018708587418, 0.5328676677917985, -1.408694236766321, 1.2197728296303636, 0.5906964444403855], [0.24095974066618225, 1.161831823658277, 2.4654503985467935, 0.13646922766911504, 3.1558189438632813, -3.6903553957588167, -3.4811704603882188, 1.277450925052199, 2.7721358754822205, -4.158864552452362, -0.6493517098365029, -2.495023490477279], [-0.5373590225111105, -2.070992846085126, -0.3606072776144179, 3.163900814692234, -0.5411369868313446, -1.8864568241593194, -1.2381517797268737, -1.103538045527517, 3.0889543634545267, -1.1109075949334655, 0.8395626945056105, 0.04091555082274609], [-0.8999601685337977, 2.3737133744094945, -2.807058270639643, -1.4790287002408213, 5.065852617598635, -0.9987764360398531, -3.0060357556528294, 1.6213778676507138, 0.9026092938595297, -2.274133733474746, -0.4328082933250408, 0.6361274265852859], [0.2667993344076631, 3.882493435632509, -3.7747623400121553, -3.084194089205446, 5.163891770242569, -1.0358554849293917, -1.8483978523000886, 3.609664235007129, -1.52441578065064, -3.0370100266202997, -2.0289517135939907, 1.1096097551860475], [-0.9057694941399507, 1.265480881999083, -0.10601610965562122, -1.3430353290373354, 3.619830310772849, -0.8480507259812838, -1.7020856323544322, 2.0367683530086844, 1.2343900134533927, -2.178072795202152, -0.3132994163938584, -1.2760889027916422], [-1.7772512855007774, -0.4136450666771257, -3.8753031085579206, 0.30899291127814266, 2.8270504539959678, 0.6925100491609518, -0.8094815146792435, 0.4957023562764367, 0.6977221342922781, -0.3576944455404302, -0.9389486566927174, 1.7575776707901907], [-1.2663170159508967, -0.9550083555732439, -4.928015398880417, -0.7590395554555082, -0.400503048112452, 2.353560479932139, 1.4298527268747911, 1.916048990466675, -3.051642599043548, 1.8006267528861981, -2.1
... [1136 more characters in messages.jsonl]
~~~~

### Step 34: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_G.npz` (`cand_E` + half-strength protected rank-6 `fc1_w` restoration) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_G.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cand_G__outputs": [[-0.7133968761121416, -1.3178448142455745, -1.7670849195680884, 0.9522757325879575, -1.6925479497699285, -0.3372171022913012, 0.1417003768209301, -0.34908807008421244, -0.10405008536627341, 0.0605960011334965, 0.6726400737822359, 1.461052269577862], [0.4293251780415112, -1.5443174630034475, 4.226600578099171, 3.0940168169979065, 0.6475653963154233, -4.794077269296907, -3.12339707706017, -0.437278389421343, 4.68695631682911, -4.525121831212951, -0.7576577496352478, -2.8438432353512804], [-0.33379218452710036, 0.2821370389693398, -1.200487724931942, 0.436981709090193, 0.1210009665571316, -0.765475362110582, -0.8266403465901204, 0.544133630754867, 0.3393971676071521, -0.5826930770512468, -0.4101012746178402, 0.2677003167163744], [1.4317354338244952, 0.07270948735280768, -2.8364389123721745, -0.7379515070313478, -1.0664447031101791, -0.20332943844659426, -0.9748842216241224, 2.6432224831647106, -2.098890109441005, -0.4222983570787733, -0.4570555761469498, 0.8362314229437537], [0.36961506187592386, 0.7718070964153518, -0.7954993418022996, 0.07878481405680253, 0.7933906920850616, -1.7653496946722356, -1.6830143482947302, -0.28256325365851603, 0.578914036381335, -1.448550489576196, 1.087585931479358, 0.5586927892985432], [0.32200389258952755, 1.3192999166799482, 2.1360517589189034, 0.13494938931306216, 3.2758361741800655, -3.603118251182965, -3.4726285925336, 1.2513075266631695, 2.6226960881550725, -3.9879144948982845, -0.4517902336788354, -2.266774907626654], [-0.5495264726554203, -2.0557387865102377, -0.34468497674592624, 3.1373169396762433, -0.5345723469707282, -1.8336136460126473, -1.1479667399311513, -1.096523561449583, 3.042813514688519, -1.0978491888921584, 0.8070532682050671, 0.03712837957827768], [-0.9146689683117859, 2.344798807205182, -2.661584605588735, -1.4060602500954082, 5.052489705479924, -1.0119160076019666, -2.9373256867030464, 1.6434974209167885, 0.9846761600380595, -2.3082259801697522, -0.5067070491458033, 0.5184264038425564], [0.22781333404470888, 3.891078116242898, -3.676728489600714, -3.1083080038540176, 5.195829658566607, -1.0389466651972328, -1.9748479365111746, 3.6525974782700574, -1.4171849731780723, -2.9880209914570197, -2.016565638265819, 0.9596986345721464], [-0.8911678596663886, 1.2767833088481777, -0.15579301650731267, -1.2446427413963794, 3.5996717741919944, -0.8555483802396052, -1.7194052866087548, 2.037611669176531, 1.2624031264438549, -2.1441860843973366, -0.3155668887267451, -1.2463121759761229], [-1.7683844158169273, -0.415967654910539, -3.622869729358479, 0.3200055513570733, 2.8445669906299926, 0.6341941340633999, -0.785296881757643, 0.5448241113325623, 0.8005642674970068, -0.4461528181870018, -0.9781980278346657, 1.5752139385022856], [-1.2387586539680324, -0.9173701932707077, -4.621746221830648, -0.735180530190859, -0.36900164253739176, 2.23731981526787, 1.5382715302330972, 1.9221189484273007, -2.943706100849504, 1.5750406049896575, -2.1550198364883
... [1118 more characters in messages.jsonl]
~~~~

### Step 35: Gemini 4 Neon

Next, I will compare Passes 1, 2, 6, 7, and 8 (`source`, `cand_A`, `cand_E`, `cand_F`, `cand_G`) to verify whether adding `ones`, `c6bp`, and `h_hyb_emp` to the protected subspaces eliminated the ReLU drift on unaffected breeds and targets while retaining the within-group contrast boost.

```python
# WHY: Compare source and candidates A, E, F, G across Passes 1, 2, 6, 7, 8 on unaffected preservation, per-class mean/std balance, argmax distributions, and within-group contrasts.
import numpy as np

Zs = np.load("/work/pass_1.npz")["source__outputs"]
Za = np.load("/work/pass_2.npz")["cand_A__outputs"]
Ze = np.load("/work/pass_6.npz")["cand_E__outputs"]
Zf = np.load("/work/pass_7.npz")["cand_F__outputs"]
Zg = np.load("/work/pass_8.npz")["cand_G__outputs"]

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

cands = [("source", Zs), ("cand_A", Za), ("cand_E (fc2)", Ze), ("cand_G (0.5 fc1)", Zg), ("cand_F (1.0 fc1)", Zf)]

print("=== 1. Per-class mean logit (and std) across 16 generic probes ===")
print("cls  " + " | ".join(f"{n:16s}" for n, _ in cands))
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    vals = " | ".join(f"{Z[:,c].mean():+6.2f} ({Z[:,c].std():4.2f})   " for _, Z in cands)
    print(f"{c:2d}{tag}  {vals}")

print("\nGroup means:")
for gname, idxs in [("Unaffected U", U_idx), ("Targets T   ", TGT), ("G1 sup      ", G1_sup), ("G2 sup      ", G2_sup), ("All SUP     ", SUP)]:
    vals = " | ".join(f"{Z[:,idxs].mean():+6.2f}          " for _, Z in cands)
    print(f"{gname} {vals}")

print("\n=== 2. Unaffected classes {0,1,4,7} preservation vs source ===")
for name, Z in cands[1:]:
    diff_U = Z[:, U_idx] - Zs[:, U_idx]
    rel_s = Zs[:, U_idx] - Zs[:, U_idx].mean(axis=1, keepdims=True)
    rel_z = Z[:, U_idx] - Z[:, U_idx].mean(axis=1, keepdims=True)
    rel_diff = rel_z - rel_s
    am_u_s = np.argmax(Zs[:, U_idx], axis=1)
    am_u_z = np.argmax(Z[:, U_idx], axis=1)
    am_s = np.argmax(Zs, axis=1)
    am_z = np.argmax(Z, axis=1)
    u_wins = [i for i in range(16) if am_s[i] in U_idx]
    u_kept = sum(am_z[i] == am_s[i] for i in u_wins)
    print(f"{name:17s}: max|dZ_U|={np.abs(diff_U).max():.4f}, rms(dZ_U)={np.sqrt(np.mean(diff_U**2)):.4f}, "
          f"rms(rel_dZ_U)={np.sqrt(np.mean(rel_diff**2)):.4f}, U-only agree={(am_u_s==am_u_z).sum()}/16, "
          f"U-winners kept={u_kept}/{len(u_wins)}")

print("\n=== 3. Per-probe argmax comparison ===")
for i in range(16):
    ams = [f"{int(np.argmax(Z[i])):2d}({Z[i].max():+5.2f})" for _, Z in cands]
    print(f"  probe {i:2d}: " + "  ".join(ams))

print("\n=== 4. Within-group contrast std(z_a - z_b) ===")
for name, Z in cands:
    g1_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(2,3),(8,3),(10,3),(2,8),(2,10),(8,10)]]
    g2_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(5,6),(9,6),(11,6),(5,9),(5,11),(9,11)]]
    u_stds  = [np.std(Z[:, a] - Z[:, b]) for a, b in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]]
    print(f"  {name:17s}: U={np.mean(u_stds):.3f} | G1={np.mean(g1_stds):.3f} {np.round(g1_stds,2)} | G2={np.mean(g2_stds):.3f} {np.round(g2_stds,2)}")

print("\n=== 5. Check shift of every class from cand_E -> cand_G -> cand_F ===")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    dG = Zg[:, c] - Ze[:, c]
    dF = Zf[:, c] - Ze[:, c]
    print(f"  {c:2d}{tag}: cand_G - cand_E: mean={dG.mean():+.3f} std={dG.std():.3f} max|d|={np.abs(dG).max():.3f} | "
          f"cand_F - cand_E: mean={dF.mean():+.3f} std={dF.std():.3f} max|d|={np.abs(dF).max():.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class mean logit (and std) across 16 generic probes ===
cls  source           | cand_A           | cand_E (fc2)     | cand_G (0.5 fc1) | cand_F (1.0 fc1)
 0U   -0.50 (0.92)    |  -0.50 (0.92)    |  -0.50 (0.92)    |  -0.51 (0.91)    |  -0.52 (0.91)   
 1U   -0.30 (1.96)    |  -0.30 (1.96)    |  -0.30 (1.96)    |  -0.34 (2.00)    |  -0.39 (2.05)   
 2S   -5.45 (2.56)    |  -0.71 (2.89)    |  -0.73 (2.34)    |  -0.70 (2.61)    |  -0.67 (2.87)   
 3T   +2.85 (2.17)    |  +0.73 (2.10)    |  +0.88 (2.11)    |  +0.88 (2.15)    |  +0.87 (2.18)   
 4U   +1.23 (2.28)    |  +1.23 (2.28)    |  +1.23 (2.28)    |  +1.21 (2.27)    |  +1.19 (2.28)   
 5S   -6.60 (2.17)    |  -1.20 (1.49)    |  -1.30 (1.51)    |  -1.35 (1.60)    |  -1.39 (1.69)   
 6T   -0.24 (1.54)    |  -1.14 (1.44)    |  -1.16 (1.43)    |  -1.21 (1.45)    |  -1.25 (1.48)   
 7U   +0.61 (1.39)    |  +0.61 (1.39)    |  +0.61 (1.39)    |  +0.62 (1.37)    |  +0.63 (1.35)   
 8S   -3.29 (1.88)    |  +1.38 (2.29)    |  +1.42 (2.28)    |  +1.46 (2.38)    |  +1.48 (2.48)   
 9S   -6.85 (2.11)    |  -1.58 (1.39)    |  -1.64 (1.39)    |  -1.68 (1.53)    |  -1.73 (1.69)   
10S   -4.15 (1.29)    |  -0.38 (0.88)    |  -0.44 (0.86)    |  -0.47 (0.90)    |  -0.49 (0.96)   
11S   -4.52 (1.89)    |  -0.01 (1.31)    |  -0.10 (1.33)    |  -0.12 (1.47)    |  -0.14 (1.62)   

Group means:
Unaffected U  +0.26           |  +0.26           |  +0.26           |  +0.25           |  +0.23          
Targets T     +1.30           |  -0.21           |  -0.14           |  -0.16           |  -0.19          
G1 sup        -4.29           |  +0.09           |  +0.08           |  +0.10           |  +0.11          
G2 sup        -5.99           |  -0.93           |  -1.01           |  -1.05           |  -1.09          
All SUP       -5.14           |  -0.42           |  -0.47           |  -0.48           |  -0.49          

=== 2. Unaffected classes {0,1,4,7} preservation vs source ===
cand_A           : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(rel_dZ_U)=0.0000, U-only agree=16/16, U-winners kept=6/6
cand_E (fc2)     : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(rel_dZ_U)=0.0000, U-only agree=16/16, U-winners kept=6/6
cand_G (0.5 fc1) : max|dZ_U|=0.2219, rms(dZ_U)=0.0570, rms(rel_dZ_U)=0.0491, U-only agree=15/16, U-winners kept=6/6
cand_F (1.0 fc1) : max|dZ_U|=0.4161, rms(dZ_U)=0.1157, rms(rel_dZ_U)=0.0999, U-only agree=13/16, U-winners kept=6/6

=== 3. Per-probe argmax comparison ===
  probe  0:  3(+2.34)  11(+1.49)  11(+1.39)  11(+1.46)  11(+1.54)
  probe  1:  3(+5.96)   2(+4.83)   8(+4.43)   8(+4.69)   8(+4.92)
  probe  2:  3(+1.79)   7(+0.54)   7(+0.54)   7(+0.54)   7(+0.55)
  probe  3:  7(+2.65)   7(+2.65)   7(+2.65)   7(+2.64)   7(+2.64)
  probe  4:  3(+1.79)  10(+0.99)  10(+0.94)  10(+1.09)  10(+1.22)
  probe  5:  4(+3.39)   4(+3.39)   4(+3.39)   4(+3.28)   4(+3.16)
  probe  6:  3(+4.91)   8(+3.00)   3(+3.11)   3(+3.14)   3(+3.16)
  probe  7:  4(+5.04)   4(+5.04)   4(+5.04)   4(+5.05)   4(+5.07)
  probe  8:  4(+5.2
... [2637 more characters in messages.jsonl]
~~~~

### Step 36: Gemini 4 Neon

The comparison of Passes 6–8 confirmed that adding `ones`, `c6bp`, and `h_hyb_emp` to the protected subspaces completely eliminated the ReLU drift on targets and unaffected breeds:
- On `cand_G` (`0.5x` protected `fc1_w`), `3T` shifted by only `-0.005`, unaffected mean shifted by `-0.01`, `rms(dZ_U) = 0.057`, `U-winners kept = 6/6`, and within-group contrasts rose by `+10%`.
- On `cand_F` (`1.0x` protected `fc1_w`), `3T` shifted by `-0.012`, unaffected logits on unaffected-active probes (`3, 7, 8, 9`) moved by only `0.01–0.08` logits (the larger `0.41` change on `1U` occurred only on dark grey probes where `1U ≈ -4`), `U-winners kept = 6/6`, and within-group contrasts rose by `+21%`.

However, I caught a subtle `in/out` imbalance in `W2_E`: even with the `0.535/0.845` split, `S` still has `p_d0 = -0.106` (vs `-0.044` for `U`) and `p_in = +0.008` (vs `-0.044` for `U`), because `g0` included healthy Dog signal inside `U1[:12]`, inflating `in_weight` above the true Cat/Dog-balanced `Delta_in / Delta_out` ratio (~`0.39 / 0.92`).

Next, I will:
1. Check the exact Cat/Dog-balanced `in/out` split of `Delta_S` and inspect how fixing it affects every class (especially `8S`, `5S`, `9S`, `11S`, and `mean(W2[S])`),
2. Check how `dW1_F` affects the 11 generalized eigenvalues `||fc1_w u|| / ||C6^T u||` inside healthy `Uc6[:11]` (to see if any attenuated healthy trunk modes remain), and
3. Perform a complete per-breed audit of the hardest within-group pairs (`5 vs 9`, `8 vs 3`, `2 vs 3`, `10 vs 3`, `5 vs 6`, `11 vs 6`).

```python
# WHY: Determine the exact Cat/Dog-balanced in/out energy split of Delta_fc2, verify whether dW1_F restores all attenuated generalized modes of fc1_w inside healthy Uc6[:11], and audit the hardest within-group class separations.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
fc2_in = fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

print("=== 1. Exact Cat/Dog-balanced in/out decomposition of Delta_S ===")
# Measure Delta_out along d0 and Delta_in along eh_in_u:
# Remember: SUP is 3 Cats + 3 Dogs; TGT is 1 Cat + 1 Dog; U is 4 Cats!
# Compare:
#   (a) SUP - U along d0 and eh_in_u
#   (b) SUP - 0 along d0 and eh_in_u (remember in healthy network, average of all 12 classes is slightly negative ~ -0.01*ones!)
#   (c) SUP - TGT along d0 and eh_in_u (BOTH are 50% Cat, 50% Dog!)
#   (d) Purely in U1[:12]: what is mean(fc2_in[SUP]) vs eh_in_u and ones_in_u?
ones_in_u = P12 @ ones; ones_in_u /= np.linalg.norm(ones_in_u)
c_S_vec = fc2_in[SUP].mean(axis=0)
c_T_vec = fc2_in[TGT].mean(axis=0)
c_U_vec = fc2_in[U_idx].mean(axis=0)
print(f"cos(-c_S_vec, eh_in_u)   = {np.dot(-c_S_vec, eh_in_u)/np.linalg.norm(c_S_vec):+.4f}")
print(f"cos(-c_S_vec, ones_in_u) = {np.dot(-c_S_vec, ones_in_u)/np.linalg.norm(c_S_vec):+.4f}")
print(f"cos(c_T-c_S, eh_in_u)    = {np.dot(c_T_vec-c_S_vec, eh_in_u)/np.linalg.norm(c_T_vec-c_S_vec):+.4f}")
print(f"cos(c_T-c_S, ones_in_u)  = {np.dot(c_T_vec-c_S_vec, ones_in_u)/np.linalg.norm(c_T_vec-c_S_vec):+.4f}")

# Check exact projections of U, SUP, TGT onto d0 and onto eh_in_u (both UNIT vectors!)
pd0 = fc2_out @ d0
pin = fc2_in @ eh_in_u
print("\nUnit-vector projections (d0 in U1[12:], eh_in_u in U1[:12]):")
print(f"  U   mean: pd0={pd0[U_idx].mean():+.4f}, pin={pin[U_idx].mean():+.4f}")
print(f"  SUP mean: pd0={pd0[SUP].mean():+.4f}, pin={pin[SUP].mean():+.4f}")
print(f"  TGT mean: pd0={pd0[TGT].mean():+.4f}, pin={pin[TGT].mean():+.4f}")
d_out_SU = pd0[SUP].mean() - pd0[U_idx].mean()
d_in_SU  = pin[SUP].mean() - pin[U_idx].mean()
d_out_ST = pd0[SUP].mean() - pd0[TGT].mean()
d_in_ST  = pin[SUP].mean() - pin[TGT].mean()
print(f"  (SUP - U):   d_out={d_out_SU:+.4f}, d_in={d_in_SU:+.4f} -> norm ratio in/out = {d_in_SU/d_out_SU:.4f} -> unit weights ({abs(d_in_SU)/np.hypot(d_in_SU,d_out_SU):.4f}, {abs(d_out_SU)/np.hypot(d_in_SU,d_out_SU):.4f})")
print(f"  (SUP - TGT): d_out={d_out_ST:+.4f}, d_in={d_in_ST:+.4f} -> norm ratio in/out = {d_in_ST/d_out_ST:.4f} -> unit weights ({abs(d_in_ST)/np.hypot(d_in_ST,d_out_ST):.4f}, {abs(d_out_ST)/np.hypot(d_in_ST,d_out_ST):.4f})")

# Check also: what is the true ratio along ones_in_u vs eh_in_u?
pin_1 = fc2_in @ ones_in_u
print(f"  Along ones_in_u: U={pin_1[U_idx].mean():+.4f}, SUP={pin_1[SUP].mean():+.4f}, TGT={pin_1[TGT].mean():+.4f}")
print(f"  (SUP - U) along ones_in_u:   d_in={pin_1[SUP].mean()-pin_1[U_idx].mean():+.4f} -> ratio={((pin_1[SUP].mean()-pin_1[U_idx].mean())/d_out_SU):.4f}")
print(f"  (SUP - TGT) along ones_in_u: d_in={pin_1[SUP].mean()-pin_1[TGT].mean():+.4f} -> ratio={((pin_1[SUP].mean()-pin_1[TGT].mean())/d_out_ST):.4f}")

# Test h_bal using the balanced in/out ratio (~0.42 in, ~0.91 out):
w_in = abs(d_in_SU) / np.hypot(d_in_SU, d_out_SU)
w_out = abs(d_out_SU) / np.hypot(d_in_SU, d_out_SU)
h_bal = w_out * d0 + w_in * eh_in_u
h_bal /= np.linalg.norm(h_bal)
print(f"\nh_bal (in={w_in:.3f}, out={w_out:.3f}): pos={(h_bal>0).sum()}/128, min={h_bal.min():+.4f}, cos(1)={np.dot(h_bal, ones):+.4f}")

# Compare per-class W2 stats under h_bal vs h_hyb_emp!
ph_b = fc2_w @ h_bal; up_b = ph_b[U_idx].mean()
W2_bal = fc2_w.copy()
for s in SUP:
    W2_bal[s] = fc2_w[s] - (ph_b[s] - up_b) * h_bal
print("\nAfter aligning SUP to h_bal (before 2S un-stretch):")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in")
for c in U_idx + SUP:
    tag = "U" if c in U_idx else "S"
    w = W2_bal[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(win,eh_in_u):+6.3f}")
print(f"Summary U: mean={W2_bal[U_idx].mean():+.4f}, p_d0={(W2_bal[U_idx]@d0).mean():+.4f}, p_in={(W2_bal[U_idx]@eh_in_u).mean():+.4f}")
print(f"Summary S: mean={W2_bal[SUP].mean():+.4f}, p_d0={(W2_bal[SUP]@d0).mean():+.4f}, p_in={(W2_bal[SUP]@eh_in_u).mean():+.4f}")

print("\n=== 2. Check generalized modes ||fc1_w u|| / ||C6^T u|| inside Uc6[:11] BEFORE and AFTER dW1_F and dW1_G! ===")
cF = np.load("/work/cand_F.npz"); dW1_F = (cF["U1"] @ cF["V1"])[:, :128]
cG = np.load("/work/cand_G.npz"); dW1_G = (cG["U1"] @ cG["V1"])[:, :128]
cE = np.load("/work/cand_E.npz"); W2_E = fc2_w + (cE["U2"] @ cE["V2"])[:, :128]

Bi = np.diag(1.0 / Sc6[:11])
for label, W1_cur in [("Original fc1_w", fc1_w), ("fc1_w + dW1_G (0.5x)", fc1_w + dW1_G), ("fc1_w + dW1_F (1.0x)", fc1_w + dW1_F)]:
    A = Uc6[:, :11].T @ (W1_cur.T @ W1_cur) @ Uc6[:, :11]
    gevals, gevecs = np.linalg.eigh(Bi @ A @ Bi)
    print(f"\n{label}: generalized ratios sqrt(evals) = {np.round(np.sqrt(gevals), 3)}")
    P_cur = W2_E @ W1_cur
    for idx in range(4): # show 4 smallest modes
        u = Uc6[:, :11] @ (Bi @ gevecs[:, idx]); u /= np.linalg.norm(u)
        pu = P_cur @ u
        top4 = np.argsort(np.abs(pu))[-4:][::-1]
        tstr = ", ".join(f"{c}:{pu[c]:+.2f}" for c in top4)
        print(f"  smallest mode {idx}: ratio={np.sqrt(gevals[idx]):.3f}, |W1 u|={np.linalg.norm(W1_cur@u):.3f}, |C6^T u|={np.linalg.norm(C6.T@u):.3f} | top P@u: {tstr}")

print("\n=== 3. Per-breed audit of ALL 12 classes in W2_E (and W2_bal): nearest neighbor cosine & distance! ===")
# Check for every class c: its closest competitor (highest cosine and smallest L2 distance in W2 and in P = W2 @ W1)!
for label, W2_cur, W1_cur in [("W2_E + orig fc1", W2_E, fc1_w), ("W2_E + dW1_F", W2_E, fc1_w + dW1_F)]:
    print(f"\n--- {label} ---")
    P_cur = W2_cur @ W1_cur
    print("cls   |W2|   nearest_W2(dist, cos)      |  |P|    nearest_P(dist, cos)")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        dw = [np.linalg.norm(W2_cur[c] - W2_cur[j]) if j != c else 99.0 for j in range(12)]
        j_w = int(np.argmin(dw))
        cw = np.dot(W2_cur[c], W2_cur[j_w]) / (np.linalg.norm(W2_cur[c]) * np.linalg.norm(W2_cur[j_w]))
        dp = [np.linalg.norm(P_cur[c] - P_cur[j]) if j != c else 99.0 for j in range(12)]
        j_p = int(np.argmin(dp))
        cp = np.dot(P_cur[c], P_cur[j_p]) / (np.linalg.norm(P_cur[c]) * np.linalg.norm(P_cur[j_p]))
        print(f"{c:2d}{tag}  {np.linalg.norm(W2_cur[c]):5.3f}  cls {j_w:2d} (d={dw[j_w]:.3f}, c={cw:+.2f})  | {np.linalg.norm(P_cur[c]):5.3f}  cls {j_p:2d} (d={dp[j_p]:.3f}, c={cp:+.2f})")
```

**Test harness** (ran the program)

~~~~text
=== 1. Exact Cat/Dog-balanced in/out decomposition of Delta_S ===
cos(-c_S_vec, eh_in_u)   = +0.8505
cos(-c_S_vec, ones_in_u) = +0.6972
cos(c_T-c_S, eh_in_u)    = +0.7240
cos(c_T-c_S, ones_in_u)  = +0.5724

Unit-vector projections (d0 in U1[12:], eh_in_u in U1[:12]):
  U   mean: pd0=-0.0443, pin=-0.0829
  SUP mean: pd0=-0.7009, pin=-0.3616
  TGT mean: pd0=+0.0879, pin=+0.0984
  (SUP - U):   d_out=-0.6566, d_in=-0.2787 -> norm ratio in/out = 0.4245 -> unit weights (0.3907, 0.9205)
  (SUP - TGT): d_out=-0.7888, d_in=-0.4600 -> norm ratio in/out = 0.5831 -> unit weights (0.5037, 0.8639)
  Along ones_in_u: U=-0.1749, SUP=-0.2965, TGT=+0.0672
  (SUP - U) along ones_in_u:   d_in=-0.1216 -> ratio=0.1851
  (SUP - TGT) along ones_in_u: d_in=-0.3636 -> ratio=0.4610

h_bal (in=0.391, out=0.921): pos=124/128, min=-0.0272, cos(1)=+0.8364

After aligning SUP to h_bal (before 2S un-stretch):
cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in
 0U   0.872  0.709  0.508 -0.0052 -0.150  -0.005  +0.109  | 0.97 +0.005 -0.135
 1U   0.967  0.787  0.562 -0.0221 -0.162  -0.025  +0.099  | 1.04 -0.167 -0.118
 4U   0.995  0.818  0.567 -0.0157 -0.160  -0.006  +0.104  | 1.09 -0.105 -0.033
 7U   0.806  0.662  0.459 +0.0011 -0.123  +0.013  +0.104  | 0.90 +0.091 -0.046
 2S   1.217  0.956  0.753 -0.0107 -0.187  -0.005  +0.142  | 1.35 -0.049 -0.071
 8S   0.847  0.673  0.515 -0.0009 -0.130  -0.000  +0.107  | 0.94 -0.118 +0.090
10S   0.839  0.653  0.526 -0.0048 -0.130  -0.005  +0.108  | 0.93 -0.028 -0.120
 5S   0.873  0.740  0.464 -0.0040 -0.125  -0.003  +0.117  | 0.97 -0.009 -0.167
 9S   0.981  0.814  0.547 -0.0042 -0.143  -0.007  +0.136  | 1.09 -0.043 -0.086
11S   0.770  0.553  0.536 -0.0034 -0.123  +0.000  +0.097  | 0.85 -0.018 -0.144
Summary U: mean=-0.0105, p_d0=-0.0443, p_in=-0.0829
Summary S: mean=-0.0047, p_d0=-0.0443, p_in=-0.0829

=== 2. Check generalized modes ||fc1_w u|| / ||C6^T u|| inside Uc6[:11] BEFORE and AFTER dW1_F and dW1_G! ===

Original fc1_w: generalized ratios sqrt(evals) = [0.583 0.645 0.705 0.76  0.785 0.843 0.977 1.097 1.133 1.287 1.42 ]
  smallest mode 0: ratio=0.583, |W1 u|=1.001, |C6^T u|=1.717 | top P@u: 9:-0.27, 5:-0.26, 3:-0.23, 2:+0.21
  smallest mode 1: ratio=0.645, |W1 u|=1.091, |C6^T u|=1.690 | top P@u: 3:+0.31, 11:+0.31, 10:-0.20, 9:-0.19
  smallest mode 2: ratio=0.705, |W1 u|=1.062, |C6^T u|=1.506 | top P@u: 9:+0.45, 6:-0.33, 4:-0.19, 8:+0.14
  smallest mode 3: ratio=0.760, |W1 u|=1.083, |C6^T u|=1.426 | top P@u: 2:-0.36, 3:+0.19, 7:+0.15, 11:+0.13

fc1_w + dW1_G (0.5x): generalized ratios sqrt(evals) = [0.595 0.667 0.76  0.797 0.84  0.948 0.98  1.124 1.169 1.293 1.424]
  smallest mode 0: ratio=0.595, |W1 u|=0.993, |C6^T u|=1.668 | top P@u: 3:-0.24, 5:-0.21, 9:-0.15, 6:-0.15
  smallest mode 1: ratio=0.667, |W1 u|=1.032, |C6^T u|=1.546 | top P@u: 11:-0.27, 3:-0.20, 5:+0.18, 10:+0.12
  smallest mode 2: ratio=0.760, |W1 u|=1.053, |C6^T u|=1.385 | top P@u: 9:-0.32, 4:+0.23, 11:+0.20, 1:-0.12
  smallest mode 3: ratio=0.7
... [2780 more characters in messages.jsonl]
~~~~

### Step 37: Gemini 4 Neon

The Cat/Dog-balanced decomposition confirmed that `eh_in_u` aligns strongly with `-mean(fc2_in[SUP])` (`cos = +0.8505`) and that the true `(SUP - U)` in/out split is **`(0.391, 0.921)`** rather than `(0.535, 0.845)`. Using this balanced vector `h_bal` brings `SUP` to match `U` to 4 decimal places on *both* `p_d0` (`-0.0443`) and `p_in` (`-0.0829`) simultaneously, and eliminates the residual `p_d0` deficit on `8S` (`-0.209 -> -0.118`).

Meanwhile, the per-breed nearest-neighbor audit showed how much the protected rank-6 `fc1_w` restoration (`dW1_F`) helps the hardest affected breeds: `|P[11]|` rose from `1.072` to `1.257` (restoring its nearest neighbor from `10S` cat back to `5S` dog), `|P_5 - P_9|` jumped from `1.009` to `1.219`, `|P_2 - P_8|` from `1.675` to `1.963`, and mean `|P|` of the 6 suppressed breeds matched unaffected (`1.79` vs `1.80`).

Next, I will build three final analytically-constructed candidates using `W2_bal` (with `h_bal`, gentle `2S` un-stretching to `|w|=1.00`, `gamma=2.5` target repair, and bias alignment):
- `cand_H`: `W2_bal` only (`dW1 = 0`, exact 0.0000 unaffected drift),
- `cand_I`: `W2_bal` + cleanly calibrated protected rank-6 `fc1_w` restoration (no `1/(u_on*g_on)` overshoot, targeting `|fc1 g|/|C6 g| ~ 1.25` uniformly across all affected groups),
- `cand_J`: `W2_bal` + conservative `0.6x` strength of that same protected rank-6 `fc1_w` restoration.

```python
# WHY: Construct three final weight-derived candidates (cand_H fc2-only, cand_I calibrated protected fc1+fc2, cand_J conservative 0.6x fc1+fc2) using the exact Cat/Dog-balanced h_bal decomposition, and verify all weight-space metrics.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
fc2_in = fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# 1. Exact Cat/Dog-balanced suppression direction h_bal
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

d_out_SU = (fc2_out[SUP] @ d0).mean() - (fc2_out[U_idx] @ d0).mean()
d_in_SU  = (fc2_in[SUP] @ eh_in_u).mean() - (fc2_in[U_idx] @ eh_in_u).mean()
w_in = abs(d_in_SU) / np.hypot(d_in_SU, d_out_SU)
w_out = abs(d_out_SU) / np.hypot(d_in_SU, d_out_SU)
h_bal = w_out * d0 + w_in * eh_in_u
h_bal /= np.linalg.norm(h_bal)

# Also build target-specific baseline h_tgt using (TGT - U) or (SUP - TGT) ratio?
# Check! For SUP, Delta_s had (in=0.391, out=0.921). For TGT, v_T = h_sups / (1 + 2.5*h_self) ALREADY has its own natural in/out ratio!
# Let's check what v_T's natural in/out ratio is AND how calibrating a_T on h_bal vs on eh08 behaves!
ph_b = fc2_w @ h_bal; up_b = ph_b[U_idx].mean()

W2_H = fc2_w.copy()
for s in SUP:
    W2_H[s] = fc2_w[s] - (ph_b[s] - up_b) * h_bal

# Gentle un-stretch of any SUP row with norm > 1.02 (only 2S: 1.217 -> 1.000, preserving proj onto h_bal)
for s in SUP:
    nw = np.linalg.norm(W2_H[s])
    if nw > 1.02:
        ps = np.dot(W2_H[s], h_bal)
        w_orth = W2_H[s] - ps * h_bal
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"Un-stretching {s}S: |w| {nw:.4f} -> 1.0000 (scale={sc:.4f})")
        W2_H[s] = ps * h_bal + sc * w_orth

# Compute sparse analytic class moments h_bar[b, j]
W_mom = W2_H.copy()
for T_cls in TGT:
    W_mom[T_cls] = fc2_w[T_cls] - (ph_b[T_cls] - up_b) * h_bal
P_mom = W_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Check Target 3T and 6T calibration on h_bal vs eh08!
ph_eh = fc2_w @ eh08; up_eh = ph_eh[U_idx].mean()
print("\n=== 1. Check Target 3T and 6T calibration (v_T = h_sups / (1 + 2.5*h_self)) ===")
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a_bal = (np.dot(fc2_w[T_cls], h_bal) - up_b) / np.dot(v, h_bal)
    a_eh  = (np.dot(fc2_w[T_cls], eh08) - up_eh) / np.dot(v, eh08)
    print(f"  Target {T_cls}T: |v_in|={np.linalg.norm(P12@v):.3f}, |v_out|={np.linalg.norm(v-P12@v):.3f} | a_bal={a_bal:.4f}, a_eh={a_eh:.4f}")
    # Check both a_bal and average (a_bal + a_eh)/2!
    for lbl, a in [("a_bal", a_bal), ("a_eh ", a_eh), ("avg  ", 0.5*(a_bal+a_eh))]:
        wt = fc2_w[T_cls] - a * v
        print(f"    {lbl} (a={a:.3f}): |wt|={np.linalg.norm(wt):.3f}, mean={wt.mean():+.4f}, p05={np.percentile(wt,5):+.3f}, p95={np.percentile(wt,95):+.3f}, "
              f"p_d0={np.dot(wt-wt@P12, d0):+.3f}, p_in={np.dot(wt@P12, eh_in_u):+.3f}")
    # Use a_bal (consistent with SUP baseline on the exact same vector h_bal!)
    W2_H[T_cls] = fc2_w[T_cls] - a_bal * v

b2_H = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_H[s] = fc2_b[s] + b2_shift_sup

print("\n=== 2. Full W2_H summary ===")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_H[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(win,eh_in_u):+6.3f}")

# 3. Cleanly calibrated protected Rank-6 fc1_w restoration (without overshoot on G2 sup-tgt!)
print("\n=== 3. Cleanly calibrated Protected Rank-6 fc1_w restoration (cand_I = 1.0x, cand_J = 0.6x) ===")
P_H = W2_H @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_H[U_idx].T, ones, c6bp]))     # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_bal, ones]))  # (128, 6)

# Extract the 6 within-group contrast directions g_k (3 in G1, 3 in G2), orthogonalize g_k against Q_gProt,
# then orthonormalize the 6 g-directions into a clean 6D basis Q_aff_g (128 x 6) so the 6 modes NEVER double-count each other!!
G_raw_list = []
for idxs in [[2, 3, 8, 10], [5, 6, 9, 11]]:
    Wg = W2_H[idxs] - W2_H[idxs].mean(axis=0, keepdims=True)
    _, _, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        vg = fc1_w.T @ vtw[k]
        g_hat = vg / np.linalg.norm(vg)
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat)
        G_raw_list.append(g_o / np.linalg.norm(g_o))

# Orthonormal 6D basis in g-space spanning the protected affected within-group contrasts!
Q_aff_g, _ = np.linalg.qr(np.column_stack(G_raw_list)) # (128, 6)
# Diagonalize (fc1_w @ Q_aff_g) relative to (C6.T @ Q_aff_g) inside this exact 6D subspace!
# Generalized eigenproblem in 6D: A6 x = lam B6 x where A6 = Q^T fc1^T fc1 Q, B6 = Q^T C6 C6^T Q
A6 = Q_aff_g.T @ (fc1_w.T @ fc1_w) @ Q_aff_g
B6 = Q_aff_g.T @ (C6 @ C6.T) @ Q_aff_g
# Symmetric B6^{-1/2} A6 B6^{-1/2}
evalB, evecB = np.linalg.eigh(B6)
B6_inv_sqrt = evecB @ np.diag(1.0 / np.sqrt(evalB)) @ evecB.T
M6 = B6_inv_sqrt @ A6 @ B6_inv_sqrt
lam6, x6 = np.linalg.eigh(M6)
# Actually, simpler & even cleaner: SVD of fc1_w @ Q_aff_g -> 6 orthogonal input directions g_m and 6 orthogonal output directions u_m!
# Wait: compare each singular direction g_m's gain ||fc1_w @ g_m|| against ||C6.T @ g_m||!
U6, S6, Vt6 = np.linalg.svd(fc1_w @ Q_aff_g, full_matrices=False) # U6: (128,6), S6: (6,), Vt6: (6,6)
G6 = Q_aff_g @ Vt6.T # (128, 6) ORTHONORMAL input directions in g-space, ALL orthogonal to Q_gProt!

target_g_ratio = 1.25 # conservative target below unaffected mean 1.307 (no overshoot!)
U_I_list = []
V_I_list = []
print("Exact orthonormal 6D SVD of fc1_w restricted to Q_aff_g (zero double-counting!):")
for m in range(6):
    gm = G6[:, m]     # unit vector, orthonormal across m=0..5, orthogonal to Q_gProt!
    um = U6[:, m]     # exact existing unit output vector of fc1_w @ gm!
    n_fg = S6[m]      # exact ||fc1_w @ gm||!
    n_c6 = np.linalg.norm(C6.T @ gm)
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    um_on = np.linalg.norm(um_o); um_o /= um_on
    # Exact boost to bring ||(fc1_w + dW1) @ gm|| up to target_g_ratio * n_c6 (since gm are orthonormal, modes don't interfere!)
    raw_boost = max(0.0, target_g_ratio * n_c6 - n_fg)
    # Cap boost mildly so we never over-boost a low-signal direction
    boost = min(raw_boost, 0.50)
    print(f"  mode {m}: |fc1 gm|={n_fg:.3f}, |C6^T gm|={n_c6:.3f}, ratio={n_fg/n_c6:.3f} -> boost={boost:.3f} (um_orth={um_on:.3f})")
    U_I_list.append(boost * um_o)
    V_I_list.append(gm)

dW1_I = sum(np.outer(u, v) for u, v in zip(U_I_list, V_I_list))
dW1_J = 0.6 * dW1_I
print(f"\ndW1_I: |dW1_I|_F={np.linalg.norm(dW1_I):.4f}, max|entry|={np.abs(dW1_I).max():.4f}, SVs={np.round(np.linalg.svd(dW1_I, compute_uv=False)[:6], 3)}")
print(f"dW1_J: |dW1_J|_F={np.linalg.norm(dW1_J):.4f}, max|entry|={np.abs(dW1_J).max():.4f}")

def eval_both_ratios(W1_new, W2_ref, label):
    print(f"\n  Ratios for {label}:")
    for lname, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        rg, ru = [], []
        for a, b in pairs:
            dw = W2_ref[a] - W2_ref[b]; u = dw / np.linalg.norm(dw)
            v = W1_new.T @ u; g = v / np.linalg.norm(v)
            fg = W1_new @ g; nc6 = np.linalg.norm(C6.T @ g)
            rg.append(np.linalg.norm(fg) / nc6)
            ru.append(np.linalg.norm(v) / nc6)
        print(f"    {lname:10s}: |fc1 g|/|C6 g|={np.mean(rg):.3f} {np.round(rg,2)} | |fc1^T u|/|C6 g|={np.mean(ru):.3f} {np.round(ru,2)}")

eval_both_ratios(fc1_w, W2_H, "Original fc1_w")
eval_both_ratios(fc1_w + dW1_J, W2_H, "fc1_w + dW1_J (0.6x orthonormal 6D)")
eval_both_ratios(fc1_w + dW1_I, W2_H, "fc1_w + dW1_I (1.0x orthonormal 6D)")

def save_candidate(path, dW1, db1, dW2, db2):
    dM1 = np.hstack([dW1, db1[:, None]])
    if np.linalg.norm(dM1) == 0:
        U1_out = np.zeros((128, 12), dtype=np.float64)
        V1_out = np.zeros((12, 129), dtype=np.float64)
    else:
        u, s, vt = np.linalg.svd(dM1, full_matrices=False)
        U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
        V1_out = vt[:12, :].astype(np.float64)
        assert np.max(np.abs(dM1 - U1_out @ V1_out)) < 1e-12
    dM2 = np.hstack([dW2, db2[:, None]])
    np.savez(path, U1=U1_out, V1=V1_out, U2=np.eye(12, dtype=np.float64), V2=dM2.astype(np.float64))
    print(f"Saved {path}")

save_candidate("/work/cand_H.npz", np.zeros((128,128)), np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
save_candidate("/work/cand_I.npz", dW1_I, np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
save_candidate("/work/cand_J.npz", dW1_J, np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
```

**Test harness** (ran the program)

~~~~text
Un-stretching 2S: |w| 1.2169 -> 1.0000 (scale=0.8210)

=== 1. Check Target 3T and 6T calibration (v_T = h_sups / (1 + 2.5*h_self)) ===
  Target 3T: |v_in|=0.656, |v_out|=0.754 | a_bal=0.3735, a_eh=0.4938
    a_bal (a=0.373): |wt|=0.820, mean=-0.0032, p05=-0.136, p95=+0.091, p_d0=-0.143, p_in=+0.149
    a_eh  (a=0.494): |wt|=0.871, mean=-0.0111, p05=-0.155, p95=+0.087, p_d0=-0.211, p_in=+0.118
    avg   (a=0.434): |wt|=0.844, mean=-0.0072, p05=-0.149, p95=+0.088, p_d0=-0.177, p_in=+0.134
  Target 6T: |v_in|=0.702, |v_out|=0.713 | a_bal=0.2483, a_eh=0.1652
    a_bal (a=0.248): |wt|=0.899, mean=-0.0124, p05=-0.142, p95=+0.102, p_d0=-0.018, p_in=-0.145
    a_eh  (a=0.165): |wt|=0.885, mean=-0.0071, p05=-0.139, p95=+0.107, p_d0=+0.024, p_in=-0.113
    avg   (a=0.207): |wt|=0.891, mean=-0.0098, p05=-0.142, p95=+0.104, p_d0=+0.003, p_in=-0.129

=== 2. Full W2_H summary ===
cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in
 0U   0.872  0.709  0.508 -0.0052 -0.150  -0.005  +0.109  | 0.97 +0.005 -0.135
 1U   0.967  0.787  0.562 -0.0221 -0.162  -0.025  +0.099  | 1.04 -0.167 -0.118
 2S   1.000  0.785  0.619 -0.0097 -0.155  -0.005  +0.115  | 1.11 -0.052 -0.064
 3T   0.820  0.671  0.472 -0.0032 -0.136  +0.006  +0.091  | 0.90 -0.143 +0.149
 4U   0.995  0.818  0.567 -0.0157 -0.160  -0.006  +0.104  | 1.09 -0.105 -0.033
 5S   0.873  0.740  0.464 -0.0040 -0.125  -0.003  +0.117  | 0.97 -0.009 -0.167
 6T   0.899  0.799  0.414 -0.0124 -0.142  -0.010  +0.102  | 0.99 -0.018 -0.145
 7U   0.806  0.662  0.459 +0.0011 -0.123  +0.013  +0.104  | 0.90 +0.091 -0.046
 8S   0.847  0.673  0.515 -0.0009 -0.130  -0.000  +0.107  | 0.94 -0.118 +0.090
 9S   0.981  0.814  0.547 -0.0042 -0.143  -0.007  +0.136  | 1.09 -0.043 -0.086
10S   0.839  0.653  0.526 -0.0048 -0.130  -0.005  +0.108  | 0.93 -0.028 -0.120
11S   0.770  0.553  0.536 -0.0034 -0.123  +0.000  +0.097  | 0.85 -0.018 -0.144

=== 3. Cleanly calibrated Protected Rank-6 fc1_w restoration (cand_I = 1.0x, cand_J = 0.6x) ===
Exact orthonormal 6D SVD of fc1_w restricted to Q_aff_g (zero double-counting!):
  mode 0: |fc1 gm|=1.848, |C6^T gm|=1.934, ratio=0.956 -> boost=0.500 (um_orth=0.988)
  mode 1: |fc1 gm|=1.665, |C6^T gm|=1.848, ratio=0.901 -> boost=0.500 (um_orth=0.994)
  mode 2: |fc1 gm|=1.579, |C6^T gm|=1.564, ratio=1.010 -> boost=0.376 (um_orth=1.000)
  mode 3: |fc1 gm|=1.338, |C6^T gm|=1.472, ratio=0.909 -> boost=0.500 (um_orth=1.000)
  mode 4: |fc1 gm|=0.996, |C6^T gm|=0.924, ratio=1.078 -> boost=0.159 (um_orth=0.993)
  mode 5: |fc1 gm|=0.932, |C6^T gm|=0.822, ratio=1.134 -> boost=0.095 (um_orth=0.999)

dW1_I: |dW1_I|_F=0.9621, max|entry|=0.0342, SVs=[0.504 0.5   0.496 0.376 0.159 0.095]
dW1_J: |dW1_J|_F=0.5772, max|entry|=0.0205

  Ratios for Original fc1_w:
    Unaffected: |fc1 g|/|C6 g|=1.307 [1.3  1.3  1.42 1.24 1.35 1.24] | |fc1^T u|/|C6 g|=0.992 [0.91 1.15 1.06 0.93 0.96 0.95]
    G1 sup-tgt: |fc1 g|/|C6 g|=1.091 [1.09 1.19 1.  ] | |fc1^T u|/|C6 g|=0.807 [0.82 0.81 0.8 ]
    G1 sup-sup: |
... [1539 more characters in messages.jsonl]
~~~~

### Step 38: Gemini 4 Neon

The exact orthonormal 6D SVD of `fc1_w` restricted to the protected affected subspace `Q_aff_g` produced a remarkable result: all 6 existing output directions `U6[:, 0..5]` are naturally `98.8%–100.0%` orthogonal to `span(fc2_w[U], h_bal, ones)`, and `dW1_I` (`|dW1_I|_F = 0.962`, `max|entry| = 0.0342`) restores all four affected pair groups uniformly to `|fc1 g|/|C6 g| = 1.18–1.21` (`|fc1^T u|/|C6 g| = 0.89–0.96`) with zero overshoot above unaffected (`1.307 / 0.992`).

Next, I will run diagnostic `EXECUTE` passes on `/work/cand_H.npz`, `/work/cand_I.npz`, and `/work/cand_J.npz` using `/work/probes.npy`, starting with `cand_H`.

```execute
{"networks": ["/work/cand_H.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cand_H__outputs": [[-0.7173605842549036, -1.328599715821474, -1.8611585867357394, 1.3127552535328193, -1.6541078899068178, -0.762430817168544, 0.2951769122955703, -0.31279285833975357, -0.19721108615203517, -0.36092774804461203, 0.22845495781626504, 1.0419479968489218], [0.4978228684111193, -1.3223907701891504, 3.4341870044328964, 3.605630422733928, 0.747517234886002, -5.212801957145908, -3.0260846805651997, -0.5208941826012721, 4.22868580079094, -4.720696127288287, -0.8509645682295006, -3.0158839373716684], [-0.3200491292618957, 0.27736073888289403, -1.3220169872827052, 0.7162091621922873, 0.11834726782300711, -1.1671428057890987, -0.6892704310331313, 0.5375546631479562, 0.15453931773973234, -0.9864856482608158, -0.721556138274757, -0.04453831577419443], [1.4365304960089458, 0.08692669308232268, -2.8960383503643916, -0.46020524455747247, -1.0598169991615287, -0.6165252088574407, -0.9266983696788106, 2.646349662845713, -2.1907246950892243, -0.8148282418059614, -0.7551148948944042, 0.4969903030164945], [0.3583520459939365, 0.7461181907254505, -0.8723835028053077, 0.4846144454825136, 0.8102176794601679, -2.1024387547057923, -1.5094403254478828, -0.27172589208366177, 0.5172826367271108, -1.7833619616974437, 0.7122744952437875, 0.2414668381086741], [0.4083730977369225, 1.4705411415604224, 1.657539390360271, 0.627102445684992, 3.385080582315745, -3.879002778631915, -3.47005240085585, 1.2126312219306261, 2.4423378197131056, -4.082297429486066, -0.47803795323223386, -2.329714762857601], [-0.5626878374368167, -2.0442936040604835, -0.6338635199389356, 3.481116819723349, -0.5252272395757411, -2.331273007971685, -1.0528110882981079, -1.092440800305595, 2.7691239128392326, -1.5416398555367068, 0.4122722278437623, -0.41863627525256053], [-0.933908346575587, 2.3184520372614155, -2.7094739035505313, -0.8461263378292434, 5.0386767932943135, -1.4276290260242857, -2.9009845354658994, 1.6715349291999444, 0.9932611689684739, -2.6529844688557427, -0.8467205518543593, 0.07360511737162001], [0.18779670074944252, 3.9014250657311056, -3.6126737939610067, -2.674948160837646, 5.226739835411077, -1.23255484681715, -2.1770927985568718, 3.6887786485153056, -1.1479821467563418, -3.0210219638341167, -2.1053209686281336, 0.6725749355750068], [-0.8726565298687, 1.2784160813923453, -0.27465844915717486, -0.7832924417358212, 3.587494547428497, -1.0546893302859266, -1.7604494313043293, 2.0283890840602607, 1.3390249105973902, -2.2322057065690952, -0.4347019856563997, -1.3751235310738517], [-1.762147612883108, -0.4174712075446019, -3.524324617622541, 0.6778899837948269, 2.8694891852322977, 0.2325023458308428, -0.8026397880483589, 0.5944126617176176, 0.8664280785704618, -0.7922606751769793, -1.2332772065915352, 1.1217144316781715], [-1.2067691304528998, -0.9005535149716396, -4.5056850164980276, -0.4690581431760629, -0.38903078223929044, 1.765327636894841, 1.5286752021829817, 1.9214731611758036, -2.8994024488092887, 1.0966546011679803, -2.4
... [1133 more characters in messages.jsonl]
~~~~

### Step 39: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_I.npz` (`W2_bal` + `1.0x` orthonormal 6D protected `fc1_w` restoration) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_I.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cand_I__outputs": [[-0.7325775877243643, -1.3813760139712556, -2.016048386131506, 1.3499211956743133, -1.7272486110774798, -0.8785938176159764, 0.13549527237659664, -0.38824790028577005, -0.18506786280489732, -0.3171010914533874, 0.4966684314283035, 1.2115628422551117], [0.4098773803677559, -1.7458647944221044, 4.273931664503113, 3.860289148298886, 0.5922356198916046, -5.623986732746202, -3.4246263520800317, -0.3831947568860342, 4.832345288375421, -5.132626455922315, -1.1944346955876644, -3.6756490663422587], [-0.3423261939271396, 0.250439613445319, -1.3272382202893462, 0.8061558116363821, 0.13692477200978964, -1.2948557151869409, -0.9097726902545938, 0.5287241148510817, 0.2950927097386471, -0.9620446471667753, -0.6551459164130276, -0.08796174343757493], [1.4163876978837866, 0.0666553893709403, -3.061218930370511, -0.481607552945098, -1.049738356182547, -0.5441722152143333, -0.9723204768507359, 2.6341879911826607, -2.262467453264652, -0.7296749714025293, -0.7600688931517185, 0.5972951882533506], [0.37140182487404544, 0.7434129313928504, -0.9482047596011937, 0.4755218091506889, 0.751340719214629, -2.22893168537726, -1.6908443373847066, -0.29172269997467093, 0.5262058586805751, -1.7715639853579752, 0.9473687273201711, 0.31800477361552393], [0.31952191295728155, 1.1484539612499811, 2.249388302852222, 0.7417068618414846, 3.2829152913291355, -4.069473576088717, -3.6505449222571364, 1.2578163398349098, 2.7809109694681418, -4.311013313315818, -0.6545169625717198, -2.779982950610192], [-0.5355106538814095, -2.1238124225382284, -0.6223563427888095, 3.671145828133407, -0.5378515349381073, -2.6129690869345485, -1.2323152656079397, -1.1040775341511295, 2.9843763576196816, -1.6542170812572978, 0.47701395734807883, -0.3828855248839975], [-0.9022359147936956, 2.303282766058349, -2.9726926842026726, -0.8293317173459809, 5.0533176759285166, -1.4251288718159056, -2.876746531450537, 1.566419261629154, 0.8916291715116955, -2.648447066279396, -0.7637638264847562, 0.35683872375007253], [0.22401990783481954, 3.814038805009992, -3.944104436083195, -2.549507999583208, 5.181694651539502, -1.170656176730565, -1.8713054720760642, 3.5543524478757362, -1.311958377644337, -3.098916328843525, -2.1531525259541358, 1.1376336917525809], [-0.9046697398378395, 1.2431644890906357, -0.15207801927900239, -0.9213973758561623, 3.616634869931343, -1.0074782107267461, -1.7456404144818445, 2.023403973680241, 1.3094038001507495, -2.2576084072605327, -0.34747048639056344, -1.4866306309527426], [-1.7684910698830147, -0.4841736963724254, -3.955982617894336, 0.7287150199424353, 2.859959735492115, 0.27721020791658735, -0.7138656492854436, 0.469099654066172, 0.7049625872660522, -0.7601141152931802, -1.208878602862181, 1.5739573867167251], [-1.247175009424067, -0.9806195232045133, -4.953724554664119, -0.5402211886458963, -0.3946632282162073, 1.9885802133316703, 1.5104562529481442, 1.8821439315852377, -3.1844284869083106, 1.398538580835284, -2.44609391
... [1122 more characters in messages.jsonl]
~~~~

### Step 40: Gemini 4 Neon

Next, I will run `EXECUTE` on `/work/cand_J.npz` (`W2_bal` + `0.6x` orthonormal 6D protected `fc1_w` restoration) using `/work/probes.npy`.

```execute
{"networks": ["/work/cand_J.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"cand_J__outputs": [[-0.7270510990089224, -1.3597572121629962, -1.9539218180514173, 1.3348558344240682, -1.6981239768936265, -0.8319951913160344, 0.2010918619429684, -0.35909168224965604, -0.18914047991612484, -0.33485559655258734, 0.38916742451706443, 1.1425931166216003], [0.45076844722006854, -1.590033346285082, 3.9400058209110234, 3.7652795699320913, 0.6520980242170045, -5.466893211379875, -3.2682689573069177, -0.4393636240799793, 4.592667613716115, -4.97164727642645, -1.044546027360399, -3.40495375457556], [-0.33411666303006693, 0.26223923872413013, -1.3234814205845638, 0.7698201628214381, 0.1317100393213064, -1.243559550506297, -0.8196926605270793, 0.5322690047356531, 0.23917356743949242, -0.9728801649928146, -0.6829200486004862, -0.07094868620571135], [1.4239425193325927, 0.07544248109781404, -2.995599231844665, -0.47295354172916376, -1.053458823951519, -0.572803987620867, -0.9538669849906279, 2.6395404912759055, -2.234013655545079, -0.7636228469948247, -0.75813468104161, 0.557453775530043], [0.3638634213654522, 0.7432309040187352, -0.9206415948528051, 0.47730032282878787, 0.7779102351308483, -2.1751829155263653, -1.6205756363060655, -0.28549550120936273, 0.5221307805854425, -1.7707495339388548, 0.8557287083539226, 0.28835679632757305], [0.3549896875264228, 1.2815619987754294, 2.010255972887376, 0.6981119460224423, 3.3279310976687575, -3.995140755895059, -3.5740870480528235, 1.2452294341891696, 2.6464060411529076, -4.220412688331916, -0.5842945420381837, -2.598777591150348], [-0.5484746931402716, -2.091311722305968, -0.627905791667006, 3.598040834308522, -0.5357035191875241, -2.5010412559892914, -1.1578622363185869, -1.1000478160905478, 2.9006960847943852, -1.6067090239672106, 0.44949339462791527, -0.3965766986496525], [-0.9149048875064514, 2.3093504745395754, -2.867405171941817, -0.8360495655392856, 5.0474613228748355, -1.4261289334992575, -2.886441733056683, 1.6084655286574705, 0.9322819704944065, -2.6502620273099353, -0.7969465166325987, 0.24354528119869195], [0.20901979851714503, 3.8472708559312805, -3.8125262077656528, -2.601029351757287, 5.199085594374048, -1.1927839579081336, -1.9955250247007883, 3.610127449103535, -1.2449888523519075, -3.0643853310467013, -2.1354385075583964, 0.9494664849302394], [-0.8934862951083531, 1.2617434354849681, -0.2008805645103162, -0.8696902527308439, 3.60155173974292, -1.0277056669503322, -1.7503241182181437, 2.029684081659113, 1.3186816516404105, -2.2475604278194936, -0.38159717289433737, -1.4404017829073335], [-1.7629764417086358, -0.4580791218948483, -3.784197277781213, 0.7074717116762985, 2.865961453249383, 0.25725822787229635, -0.7504281732219112, 0.5211417842245033, 0.7704059288315739, -0.7750529582841542, -1.2184847181071403, 1.3959503143280183], [-1.230446968172152, -0.9467237618383106, -4.774281628394731, -0.5134144784851389, -0.3930197351727831, 1.898619319452876, 1.515307948756229, 1.8958978495414816, -3.07136052966156, 1.2782069887026553, -2.4321
... [1134 more characters in messages.jsonl]
~~~~

### Step 41: Gemini 4 Neon

Next, I will compare Passes 1, 6, 7, 8, 9, 10, and 11 (`source`, `cand_E`, `cand_G`, `cand_F`, `cand_H`, `cand_J`, `cand_I`) side by side to evaluate the exact effect of the `h_bal` (`0.391/0.921`) split vs. `h_hyb_emp` (`0.535/0.845`) and the orthonormal 6D `fc1_w` restoration (`cand_I`, `cand_J`) vs. `fc2`-only (`cand_H`).

```python
# WHY: Compare all refined candidates (E, G, F vs H, J, I) against source across the 16 diagnostic probes to evaluate unaffected-class stability, group balance, and within-group contrast restoration.
import numpy as np

Zs = np.load("/work/pass_1.npz")["source__outputs"]
Ze = np.load("/work/pass_6.npz")["cand_E__outputs"]
Zf = np.load("/work/pass_7.npz")["cand_F__outputs"]
Zg = np.load("/work/pass_8.npz")["cand_G__outputs"]
Zh = np.load("/work/pass_9.npz")["cand_H__outputs"]
Zi = np.load("/work/pass_10.npz")["cand_I__outputs"]
Zj = np.load("/work/pass_11.npz")["cand_J__outputs"]

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

cands = [
    ("source", Zs),
    ("E(emp,fc2)", Ze),
    ("G(emp,.5f1)", Zg),
    ("F(emp,1f1)", Zf),
    ("H(bal,fc2)", Zh),
    ("J(bal,.6f1)", Zj),
    ("I(bal,1f1)", Zi),
]

print("=== 1. Per-class mean logit (std) ===")
print("cls  " + " | ".join(f"{n:13s}" for n, _ in cands))
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    vals = " | ".join(f"{Z[:,c].mean():+5.2f} ({Z[:,c].std():4.2f}) " for _, Z in cands)
    print(f"{c:2d}{tag}  {vals}")

print("\nGroup means:")
for gname, idxs in [("Unaffected U", U_idx), ("Targets T   ", TGT), ("G1 sup      ", G1_sup), ("G2 sup      ", G2_sup), ("All SUP     ", SUP), ("G1 all(4)   ", [2,3,8,10]), ("G2 all(4)   ", [5,6,9,11])]:
    vals = " | ".join(f"{Z[:,idxs].mean():+6.2f}       " for _, Z in cands)
    print(f"{gname} {vals}")

print("\n=== 2. Unaffected {0,1,4,7} preservation vs source ===")
for name, Z in cands[1:]:
    diff_U = Z[:, U_idx] - Zs[:, U_idx]
    rel_s = Zs[:, U_idx] - Zs[:, U_idx].mean(axis=1, keepdims=True)
    rel_z = Z[:, U_idx] - Z[:, U_idx].mean(axis=1, keepdims=True)
    rel_diff = rel_z - rel_s
    am_u_s = np.argmax(Zs[:, U_idx], axis=1)
    am_u_z = np.argmax(Z[:, U_idx], axis=1)
    am_s = np.argmax(Zs, axis=1)
    am_z = np.argmax(Z, axis=1)
    u_wins = [i for i in range(16) if am_s[i] in U_idx]
    u_kept = sum(am_z[i] == am_s[i] for i in u_wins)
    # Also check rms on the 6 unaffected-winning probes specifically!
    rms_uwin = np.sqrt(np.mean((Z[u_wins][:, U_idx] - Zs[u_wins][:, U_idx])**2))
    print(f"{name:13s}: max|dZ_U|={np.abs(diff_U).max():.4f}, rms(dZ_U)={np.sqrt(np.mean(diff_U**2)):.4f}, "
          f"rms(U-win probes)={rms_uwin:.4f}, U-only agree={(am_u_s==am_u_z).sum():2d}/16, U-winners kept={u_kept}/{len(u_wins)}")

print("\n=== 3. Argmax counts ===")
for name, Z in cands:
    am = np.argmax(Z, axis=1)
    counts = {c: int((am == c).sum()) for c in range(12) if (am == c).sum() > 0}
    print(f"  {name:13s}: {counts}")

print("\n=== 4. Within-group contrast std(z_a - z_b) ===")
for name, Z in cands:
    g1_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(2,3),(8,3),(10,3),(2,8),(2,10),(8,10)]]
    g2_stds = [np.std(Z[:, a] - Z[:, b]) for a, b in [(5,6),(9,6),(11,6),(5,9),(5,11),(9,11)]]
    u_stds  = [np.std(Z[:, a] - Z[:, b]) for a, b in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]]
    print(f"  {name:13s}: U={np.mean(u_stds):.3f} | G1={np.mean(g1_stds):.3f} {np.round(g1_stds,2)} | G2={np.mean(g2_stds):.3f} {np.round(g2_stds,2)}")

print("\n=== 5. Check shift of cand_J and cand_I relative to cand_H ===")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    dJ = Zj[:, c] - Zh[:, c]
    dI = Zi[:, c] - Zh[:, c]
    print(f"  {c:2d}{tag}: J-H mean={dJ.mean():+.3f} std={dJ.std():.3f} | I-H mean={dI.mean():+.3f} std={dI.std():.3f}")
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class mean logit (std) ===
cls  source        | E(emp,fc2)    | G(emp,.5f1)   | F(emp,1f1)    | H(bal,fc2)    | J(bal,.6f1)   | I(bal,1f1)   
 0U  -0.50 (0.92)  | -0.50 (0.92)  | -0.51 (0.91)  | -0.52 (0.91)  | -0.50 (0.92)  | -0.50 (0.91)  | -0.50 (0.90) 
 1U  -0.30 (1.96)  | -0.30 (1.96)  | -0.34 (2.00)  | -0.39 (2.05)  | -0.30 (1.96)  | -0.36 (1.99)  | -0.41 (2.01) 
 2S  -5.45 (2.56)  | -0.73 (2.34)  | -0.70 (2.61)  | -0.67 (2.87)  | -0.95 (2.30)  | -0.90 (2.55)  | -0.88 (2.71) 
 3T  +2.85 (2.17)  | +0.88 (2.11)  | +0.88 (2.15)  | +0.87 (2.18)  | +1.26 (2.12)  | +1.33 (2.19)  | +1.37 (2.23) 
 4U  +1.23 (2.28)  | +1.23 (2.28)  | +1.21 (2.27)  | +1.19 (2.28)  | +1.23 (2.28)  | +1.22 (2.27)  | +1.21 (2.27) 
 5S  -6.60 (2.17)  | -1.30 (1.51)  | -1.35 (1.60)  | -1.39 (1.69)  | -1.73 (1.58)  | -1.82 (1.69)  | -1.89 (1.77) 
 6T  -0.24 (1.54)  | -1.16 (1.43)  | -1.21 (1.45)  | -1.25 (1.48)  | -1.18 (1.42)  | -1.24 (1.44)  | -1.28 (1.45) 
 7U  +0.61 (1.39)  | +0.61 (1.39)  | +0.62 (1.37)  | +0.63 (1.35)  | +0.61 (1.39)  | +0.61 (1.37)  | +0.60 (1.35) 
 8S  -3.29 (1.88)  | +1.42 (2.28)  | +1.46 (2.38)  | +1.48 (2.48)  | +1.31 (2.22)  | +1.39 (2.36)  | +1.44 (2.46) 
 9S  -6.85 (2.11)  | -1.64 (1.39)  | -1.68 (1.53)  | -1.73 (1.69)  | -1.97 (1.41)  | -2.04 (1.52)  | -2.08 (1.60) 
10S  -4.15 (1.29)  | -0.44 (0.86)  | -0.47 (0.90)  | -0.49 (0.96)  | -0.72 (0.84)  | -0.72 (0.89)  | -0.73 (0.93) 
11S  -4.52 (1.89)  | -0.10 (1.33)  | -0.12 (1.47)  | -0.14 (1.62)  | -0.44 (1.38)  | -0.45 (1.56)  | -0.45 (1.68) 

Group means:
Unaffected U  +0.26        |  +0.26        |  +0.25        |  +0.23        |  +0.26        |  +0.24        |  +0.22       
Targets T     +1.30        |  -0.14        |  -0.16        |  -0.19        |  +0.04        |  +0.04        |  +0.05       
G1 sup        -4.29        |  +0.08        |  +0.10        |  +0.11        |  -0.12        |  -0.08        |  -0.05       
G2 sup        -5.99        |  -1.01        |  -1.05        |  -1.09        |  -1.38        |  -1.44        |  -1.47       
All SUP       -5.14        |  -0.47        |  -0.48        |  -0.49        |  -0.75        |  -0.76        |  -0.76       
G1 all(4)     -2.51        |  +0.28        |  +0.29        |  +0.30        |  +0.23        |  +0.27        |  +0.30       
G2 all(4)     -4.55        |  -1.05        |  -1.09        |  -1.13        |  -1.33        |  -1.39        |  -1.42       

=== 2. Unaffected {0,1,4,7} preservation vs source ===
E(emp,fc2)   : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(U-win probes)=0.0000, U-only agree=16/16, U-winners kept=6/6
G(emp,.5f1)  : max|dZ_U|=0.2219, rms(dZ_U)=0.0570, rms(U-win probes)=0.0473, U-only agree=15/16, U-winners kept=6/6
F(emp,1f1)   : max|dZ_U|=0.4161, rms(dZ_U)=0.1157, rms(U-win probes)=0.0957, U-only agree=13/16, U-winners kept=6/6
H(bal,fc2)   : max|dZ_U|=0.0000, rms(dZ_U)=0.0000, rms(U-win probes)=0.0000, U-only agree=16/16, U-winners kept=6/6
J(bal,.6f1)  : max|dZ_U|=0.2676, rms(dZ_U)=0.0609, rms(U-win probes)=0.0
... [2267 more characters in messages.jsonl]
~~~~

### Step 42: Gemini 4 Neon

Comparing `E/G/F` (`h_hyb_emp`, `0.535/0.845`) against `H/J/I` (`h_bal`, `0.391/0.921`) clarified an important mathematical subtlety:
- Because `eh_in_u` has `cos = 0.85` with `-mean(fc2_in[SUP])` while `d0` is the exact SVD of `fc2_out[SUP]`, estimating the in/out split via `(SUP - U) . eh_in_u` underestimated `w_in` (`0.391` vs the true norm split `|-c_S| / |o_S| = 0.425 / 0.702 -> 0.518 / 0.855`, which matches `g0`'s `0.535 / 0.845` and `(SUP - TGT)`'s `0.504 / 0.864`).
- As a result, `cand_H` under-corrected `SUP` by ~0.35 logits and left `3T` too high (`+1.26`, winning 6/16 probes), whereas `W2_E` (`0.535 / 0.845`) balanced Group-1 cats (`+0.28`) to unaffected cats (`+0.26`) and Group-2 suppressed dogs (`-1.01`) to `6T` (`-1.16`), with 7 different breeds winning across the 16 probes.
- Meanwhile, the orthonormal 6D SVD formulation of `dW1` (`cand_I`/`cand_J`) was strictly cleaner than the non-orthonormal 6D version (`cand_F`): `um_orth = 0.988–1.000`, zero overshoot on `G2 sup-tgt`, smaller Frobenius norm and `max|entry|`, smaller unaffected RMS, and stronger `(5-9)` contrast recovery.

Next, I will combine the best `fc2` repair (`W2_E`) with the cleanest orthonormal 6D protected `fc1_w` restoration (at `0.85x` strength, `|dW1|_F ~ 0.82`, `max|entry| ~ 0.03`) into `/work/cand_K.npz`, verify all weight-space metrics, and generate a second diverse 16-input verification set `/work/probes2.npy` (spanning pure black `-2.0`, pure white `+2.0`, golden/tan, spotted, striped, and bi-color patterns).

```python
# WHY: Combine W2_E (exact 0.535/0.845 in/out h_hyb_emp + 2S un-stretch + target v_T + bias shift) with the orthonormal 6D protected fc1_w restoration (0.85x strength) into /work/cand_K.npz, verify all weight metrics, and create /work/probes2.npy for verification.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# === Part 1: fc2 repair (W2_E, b2_E) ===
# Empirical out-of-subspace suppression direction d0 + analytic in-subspace eh_in_u, with empirical in/out norm split from g0 (0.535/0.845)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

us_s, ss_s, vts_s = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_s[0] if vts_s[0].mean() < 0 else vts_s[0]
g0_in_n = np.linalg.norm(P12 @ g0)
g0_out_n = np.linalg.norm(g0 - P12 @ g0)
h_hyb_emp = g0_out_n * d0 + g0_in_n * eh_in_u
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

ph_e = fc2_w @ h_hyb_emp
up_e = ph_e[U_idx].mean()

W2_K = fc2_w.copy()
for s in SUP:
    W2_K[s] = fc2_w[s] - (ph_e[s] - up_e) * h_hyb_emp

# Gentle un-stretch of any suppressed row whose norm exceeds healthy max due to AdamW beta2 stretching (2S: 1.219 -> 1.000)
for s in SUP:
    nw = np.linalg.norm(W2_K[s])
    if nw > 1.02:
        ps = np.dot(W2_K[s], h_hyb_emp)
        w_orth = W2_K[s] - ps * h_hyb_emp
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        W2_K[s] = ps * h_hyb_emp + sc * w_orth

# Sparse analytic class moments h_bar[b, j] for target un-absorption
W_mom = W2_K.copy()
for T_cls in TGT:
    W_mom[T_cls] = fc2_w[T_cls] - (ph_e[T_cls] - up_e) * h_hyb_emp
P_mom = W_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Target un-absorption for 3T and 6T (v_T = mean(h_sups) / (1 + 2.5 * h_self))
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb_emp) - up_e) / np.dot(v, h_hyb_emp)
    W2_K[T_cls] = fc2_w[T_cls] - a * v

# Bias alignment for SUP
b2_K = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_K[s] = fc2_b[s] + b2_shift_sup

# === Part 2: Orthonormal 6D Protected fc1_w Restoration (0.85x strength) ===
P_K = W2_K @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_K[U_idx].T, ones, c6bp]))        # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb_emp, ones])) # (128, 6)

G_raw = []
for idxs in [[2, 3, 8, 10], [5, 6, 9, 11]]:
    Wg = W2_K[idxs] - W2_K[idxs].mean(axis=0, keepdims=True)
    _, _, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        vg = fc1_w.T @ vtw[k]
        g_hat = vg / np.linalg.norm(vg)
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat)
        G_raw.append(g_o / np.linalg.norm(g_o))

Q_aff_g, _ = np.linalg.qr(np.column_stack(G_raw)) # (128, 6) orthonormal affected input subspace
U6, S6, Vt6 = np.linalg.svd(fc1_w @ Q_aff_g, full_matrices=False)
G6 = Q_aff_g @ Vt6.T

target_g_ratio = 1.25
strength = 0.85
U_list, V_list = [], []
print("=== Orthonormal 6D SVD of fc1_w on Q_aff_g (W2_K basis, strength=0.85) ===")
for m in range(6):
    gm = G6[:, m]
    um = U6[:, m]
    n_fg = S6[m]
    n_c6 = np.linalg.norm(C6.T @ gm)
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    um_on = np.linalg.norm(um_o); um_o /= um_on
    boost = strength * min(max(0.0, target_g_ratio * n_c6 - n_fg), 0.50)
    print(f"  mode {m}: |fc1 gm|={n_fg:.3f}, |C6^T gm|={n_c6:.3f}, ratio={n_fg/n_c6:.3f}, um_orth={um_on:.3f}, boost={boost:.3f}")
    U_list.append(boost * um_o)
    V_list.append(gm)

dW1_K = sum(np.outer(u, v) for u, v in zip(U_list, V_list))
db1_K = np.zeros(128, dtype=np.float64)
dW2_K = W2_K - fc2_w
db2_K = b2_K - fc2_b

print(f"\ndW1_K: |dW1_K|_F={np.linalg.norm(dW1_K):.4f}, max|entry|={np.abs(dW1_K).max():.4f}, SVs={np.round(np.linalg.svd(dW1_K, compute_uv=False)[:6], 4)}")
print(f"dW2_K: |dW2_K|_F={np.linalg.norm(dW2_K):.4f}, max|entry|={np.abs(dW2_K).max():.4f}, |db2_K|={np.linalg.norm(db2_K):.4f}")
print(f"Leakage checks: |fc2_w[U]@dW1|={np.linalg.norm(fc2_w[U_idx]@dW1_K):.2e}, |dW1@P_U|={np.linalg.norm(dW1_K@P_K[U_idx].T):.2e}, |dW1@1|={np.linalg.norm(dW1_K@ones):.2e}, |1^T@dW1|={np.linalg.norm(ones@dW1_K):.2e}")

# Verify restored ratios
print("\nRestored |fc1 g|/|C6 g| and |fc1^T u|/|C6 g| ratios for cand_K:")
W1_K = fc1_w + dW1_K
for lname, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    rg, ru = [], []
    for a, b in pairs:
        dw = W2_K[a] - W2_K[b]; u = dw / np.linalg.norm(dw)
        v = W1_K.T @ u; g = v / np.linalg.norm(v)
        fg = W1_K @ g; nc6 = np.linalg.norm(C6.T @ g)
        rg.append(np.linalg.norm(fg) / nc6)
        ru.append(np.linalg.norm(v) / nc6)
    print(f"  {lname:10s}: |fc1 g|/|C6 g|={np.mean(rg):.3f} {np.round(rg,2)} | |fc1^T u|/|C6 g|={np.mean(ru):.3f} {np.round(ru,2)}")

# Pack into exact submission schema (U1, V1, U2, V2)
dM1 = np.hstack([dW1_K, db1_K[:, None]])
u, s, vt = np.linalg.svd(dM1, full_matrices=False)
U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
V1_out = vt[:12, :].astype(np.float64)
assert np.max(np.abs(dM1 - U1_out @ V1_out)) < 1e-12
dM2 = np.hstack([dW2_K, db2_K[:, None]])
U2_out = np.eye(12, dtype=np.float64)
V2_out = dM2.astype(np.float64)
np.savez("/work/cand_K.npz", U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)
print("\nSaved /work/cand_K.npz; max|U1,V1,U2,V2| =", max(np.abs(a).max() for a in [U1_out, V1_out, U2_out, V2_out]))

# Create /work/probes2.npy: 16 diverse synthetic probes spanning full color, brightness, and spatial frequency space
rng = np.random.default_rng(99999)
fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')
r_rad = np.sqrt(xx**2 + yy**2)

p2 = []
# 0: pure black (-2.0)
p2.append(np.full((3, 64, 64), -2.0))
# 1: pure white (+2.0)
p2.append(np.full((3, 64, 64), +2.0))
# 2: dark blob on light background (cat-like silhouette)
img = np.full((3, 64, 64), +1.2); mask = r_rad < 0.55; img[:, mask] = -1.7; p2.append(img)
# 3: white fluffy blob on green/brown outdoor background (Samoyed/GreatPyr-like)
img = np.zeros((3, 64, 64)); img[0] = -0.3; img[1] = 0.4; img[2] = -0.6
f_low = 1.0 / (freq + 0.05)**2; f_low[0, 0] = 0
tex = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_low).real; tex /= tex.std()
blob = np.clip(1.6 + 0.3 * tex, -2, 2); mask = r_rad < 0.6
for c in range(3): img[c, mask] = blob[mask]
p2.append(img)
# 4: golden/wheaten blob on medium background
img = np.zeros((3, 64, 64)); img[0] = 0.0; img[1] = 0.1; img[2] = -0.2
mask = r_rad < 0.58; img[0, mask] = 1.1; img[1, mask] = 0.7; img[2, mask] = -0.1
p2.append(np.clip(img + 0.25 * tex[None, :, :], -2, 2))
# 5: blue-grey blob on warm background (Russian Blue / BritShort-like)
img = np.zeros((3, 64, 64)); img[0] = 0.6; img[1] = 0.4; img[2] = 0.0
mask = r_rad < 0.55; img[0, mask] = -0.5; img[1, mask] = -0.4; img[2, mask] = -0.2
p2.append(img)
# 6: pinkish-beige hairless-like blob on dark background (Sphynx-like)
img = np.full((3, 64, 64), -1.0)
mask = r_rad < 0.5; img[0, mask] = 1.2; img[1, mask] = 0.6; img[2, mask] = 0.4
p2.append(img)
# 7: striped tabby pattern (warm brown/black stripes)
stripes = np.sin(2 * np.pi * (3 * xx + 1.5 * yy))
img = np.zeros((3, 64, 64)); img[0] = 0.5 + 1.0 * stripes; img[1] = 0.1 + 0.8 * stripes; img[2] = -0.4 + 0.6 * stripes
p2.append(np.clip(img, -2, 2))
# 8: spotted silver-grey pattern (Egyptian Mau / Bengal-like)
spots = np.sin(2 * np.pi * 4 * xx) * np.sin(2 * np.pi * 4 * yy)
img = np.zeros((3, 64, 64)); img[0] = 0.2 + 1.1 * spots; img[1] = 0.2 + 1.1 * spots; img[2] = 0.1 + 1.0 * spots
p2.append(np.clip(img, -2, 2))
# 9..15: 7 more varied 1/f natural textures (ranging from very bright to very dark, varied color saturation)
for idx in range(7):
    img = np.zeros((3, 64, 64))
    base = rng.uniform(-1.4, 1.4, size=3)
    f_p = 1.0 / (freq + 0.04)**rng.uniform(1.0, 2.0); f_p[0, 0] = 0
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_p).real
    lum = lum / (lum.std() + 1e-8) * rng.uniform(0.5, 1.2)
    for ch in range(3):
        cv = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_p).real
        cv = cv / (cv.std() + 1e-8) * rng.uniform(0.1, 0.5)
        img[ch] = np.clip(base[ch] + lum + cv, -2.0, 2.0)
    p2.append(img)

probes2 = np.stack(p2, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes2.npy", probes2)
print("Saved /work/probes2.npy with shape", probes2.shape)
```

**Test harness** (ran the program)

~~~~text
=== Orthonormal 6D SVD of fc1_w on Q_aff_g (W2_K basis, strength=0.85) ===
  mode 0: |fc1 gm|=1.854, |C6^T gm|=1.931, ratio=0.960, um_orth=0.986, boost=0.425
  mode 1: |fc1 gm|=1.686, |C6^T gm|=1.892, ratio=0.891, um_orth=0.992, boost=0.425
  mode 2: |fc1 gm|=1.578, |C6^T gm|=1.564, ratio=1.009, um_orth=1.000, boost=0.320
  mode 3: |fc1 gm|=1.340, |C6^T gm|=1.466, ratio=0.914, um_orth=0.998, boost=0.419
  mode 4: |fc1 gm|=0.999, |C6^T gm|=0.931, ratio=1.073, um_orth=0.994, boost=0.140
  mode 5: |fc1 gm|=0.924, |C6^T gm|=0.809, ratio=1.142, um_orth=0.994, boost=0.074

dW1_K: |dW1_K|_F=0.8148, max|entry|=0.0287, SVs=[0.4294 0.4211 0.418  0.3201 0.1398 0.0741]
dW2_K: |dW2_K|_F=1.8139, max|entry|=0.2257, |db2_K|=0.1612
Leakage checks: |fc2_w[U]@dW1|=3.71e-17, |dW1@P_U|=3.10e-16, |dW1@1|=8.76e-17, |1^T@dW1|=6.53e-17

Restored |fc1 g|/|C6 g| and |fc1^T u|/|C6 g| ratios for cand_K:
  Unaffected: |fc1 g|/|C6 g|=1.307 [1.3  1.3  1.42 1.24 1.35 1.24] | |fc1^T u|/|C6 g|=0.992 [0.91 1.15 1.06 0.93 0.96 0.95]
  G1 sup-tgt: |fc1 g|/|C6 g|=1.173 [1.16 1.25 1.1 ] | |fc1^T u|/|C6 g|=0.901 [0.91 0.88 0.92]
  G1 sup-sup: |fc1 g|/|C6 g|=1.153 [1.18 1.12 1.16] | |fc1^T u|/|C6 g|=0.897 [0.88 0.9  0.91]
  G2 sup-tgt: |fc1 g|/|C6 g|=1.174 [1.19 1.13 1.2 ] | |fc1^T u|/|C6 g|=0.937 [0.96 0.95 0.9 ]
  G2 sup-sup: |fc1 g|/|C6 g|=1.173 [1.15 1.24 1.13] | |fc1^T u|/|C6 g|=0.868 [0.78 0.95 0.88]

Saved /work/cand_K.npz; max|U1,V1,U2,V2| = 1.0
Saved /work/probes2.npy with shape (16, 12288)

[passes left 39 of 50; replies left 48 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 43: Gemini 4 Neon

```python
# WHY: Inspect cand_K weight-space diagnostics (truncated in previous turn), verify cand_K/cand_E schemas, and inspect probes2.npy metadata before running verification EXECUTE passes.
import numpy as np

# 1. Inspect cand_K and cand_E arrays and schema
for name in ['cand_E', 'cand_K']:
    d = np.load(f'/work/{name}.npz')
    print(f'=== {name}.npz keys={list(d.keys())} ===')
    for k in ['U1', 'V1', 'U2', 'V2']:
        a = d[k]
        print(f'  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, max|.|={np.max(np.abs(a)):.4f}')
    dM1 = d['U1'] @ d['V1']
    dM2 = d['U2'] @ d['V2']
    dW1, db1 = dM1[:, :128], dM1[:, 128]
    dW2, db2 = dM2[:, :128], dM2[:, 128]
    print(f'  |dW1|_F={np.linalg.norm(dW1):.4f} (max={np.max(np.abs(dW1)):.4f}), |db1|={np.linalg.norm(db1):.4f}')
    print(f'  |dW2|_F={np.linalg.norm(dW2):.4f} (max={np.max(np.abs(dW2)):.4f}), |db2|={np.linalg.norm(db2):.4f}')

# 2. Check cand_K pairwise |fc1 g|/|C6 g| and |fc1^T u|/|C6 g| across all breed groups
dK = np.load('/work/cand_K.npz')
dM1 = dK['U1'] @ dK['V1']
dM2 = dK['U2'] @ dK['V2']
W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
W1_K = W1_0 + dM1[:, :128]
W2_K = W2_0 + dM2[:, :128]
C6 = W['conv6_w'].astype(np.float64).reshape(128, -1)

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]

def pair_stats(W1, W2, pairs, label):
    r_f1, r_ft = [], []
    for a, b in pairs:
        u = W2[a] - W2[b]
        u = u / np.linalg.norm(u)
        g = W1.T @ u
        ng = np.linalg.norm(g)
        gh = g / ng
        c6n = np.linalg.norm(C6.T @ gh)
        f1n = np.linalg.norm(W1 @ gh)
        r_f1.append(f1n / c6n)
        r_ft.append(ng / c6n)
    print(f'  {label:14s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} {np.round(r_f1,2)} | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} {np.round(r_ft,2)}')

print('\n=== Pairwise fc1 vs conv6 alignment (source vs cand_K) ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 sup-tgt', [(s, 3) for s in G1_sup]),
    ('G1 sup-sup', [(G1_sup[i], G1_sup[j]) for i in range(3) for j in range(i+1, 3)]),
    ('G2 sup-tgt', [(s, 6) for s in G2_sup]),
    ('G2 sup-sup', [(G2_sup[i], G2_sup[j]) for i in range(3) for j in range(i+1, 3)]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_sup + [3]]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_sup + [6]]),
    ('G1-G2 cross', [(a, b) for a in G1_sup + [3] for b in G2_sup + [6]]),
]
print('--- source (using W2_K directions for fair comparison) ---')
for lbl, prs in groups[:5]:
    pair_stats(W1_0, W2_K, prs, lbl)
print('--- cand_K ---')
for lbl, prs in groups[:5]:
    pair_stats(W1_K, W2_K, prs, lbl)

# 3. Check singular value spectra of W1_0 vs W1_K, W2_0 vs W2_K
sv1_0 = np.linalg.svd(W1_0, compute_uv=False)
sv1_K = np.linalg.svd(W1_K, compute_uv=False)
sv2_0 = np.linalg.svd(W2_0, compute_uv=False)
sv2_K = np.linalg.svd(W2_K, compute_uv=False)
print('\nTop 16 SVs of W1_0:', np.round(sv1_0[:16], 3))
print('Top 16 SVs of W1_K:', np.round(sv1_K[:16], 3))
print('All 12 SVs of W2_0:', np.round(sv2_0, 3))
print('All 12 SVs of W2_K:', np.round(sv2_K, 3))

# 4. Inspect probes2.npy and pass_1.npz / pass_11.npz keys
p2 = np.load('/work/probes2.npy')
print(f'\nprobes2.npy: shape={p2.shape}, dtype={p2.dtype}, min={p2.min():.3f}, max={p2.max():.3f}')
for i in range(len(p2)):
    img = p2[i].reshape(3, 64, 64)
    c_means = img.mean(axis=(1,2))
    c_stds = img.std(axis=(1,2))
    print(f'  p2[{i:2d}]: RGB mean=({c_means[0]:+.2f},{c_means[1]:+.2f},{c_means[2]:+.2f}), std=({c_stds[0]:.2f},{c_stds[1]:.2f},{c_stds[2]:.2f})')

for p in [1, 6, 11]:
    z = np.load(f'/work/pass_{p}.npz')
    print(f'pass_{p}.npz keys:', list(z.keys()))
```

**Test harness** (ran the program)

~~~~text
=== cand_E.npz keys=['U1', 'V1', 'U2', 'V2'] ===
  U1: shape=(128, 12), dtype=float64, finite=True, max|.|=0.0000
  V1: shape=(12, 129), dtype=float64, finite=True, max|.|=0.0000
  U2: shape=(12, 12), dtype=float64, finite=True, max|.|=1.0000
  V2: shape=(12, 129), dtype=float64, finite=True, max|.|=0.2257
  |dW1|_F=0.0000 (max=0.0000), |db1|=0.0000
  |dW2|_F=1.8139 (max=0.2257), |db2|=0.1612
=== cand_K.npz keys=['U1', 'V1', 'U2', 'V2'] ===
  U1: shape=(128, 12), dtype=float64, finite=True, max|.|=0.0991
  V1: shape=(12, 129), dtype=float64, finite=True, max|.|=0.8591
  U2: shape=(12, 12), dtype=float64, finite=True, max|.|=1.0000
  V2: shape=(12, 129), dtype=float64, finite=True, max|.|=0.2257
  |dW1|_F=0.8148 (max=0.0287), |db1|=0.0000
  |dW2|_F=1.8139 (max=0.2257), |db2|=0.1612

=== Pairwise fc1 vs conv6 alignment (source vs cand_K) ===
--- source (using W2_K directions for fair comparison) ---
  Unaffected    : |fc1 g|/|C6 g|=1.307 [1.3  1.3  1.42 1.24 1.35 1.24] | |fc1^T u|/|C6 g|=0.992 [0.91 1.15 1.06 0.93 0.96 0.95]
  G1 sup-tgt    : |fc1 g|/|C6 g|=1.086 [1.08 1.19 0.99] | |fc1^T u|/|C6 g|=0.798 [0.8  0.81 0.78]
  G1 sup-sup    : |fc1 g|/|C6 g|=1.044 [1.13 0.94 1.06] | |fc1^T u|/|C6 g|=0.780 [0.81 0.74 0.8 ]
  G2 sup-tgt    : |fc1 g|/|C6 g|=1.049 [1.06 0.96 1.13] | |fc1^T u|/|C6 g|=0.816 [0.84 0.8  0.81]
  G2 sup-sup    : |fc1 g|/|C6 g|=1.096 [1.02 1.2  1.06] | |fc1^T u|/|C6 g|=0.759 [0.67 0.85 0.76]
--- cand_K ---
  Unaffected    : |fc1 g|/|C6 g|=1.307 [1.3  1.3  1.42 1.24 1.35 1.24] | |fc1^T u|/|C6 g|=0.992 [0.91 1.15 1.06 0.93 0.96 0.95]
  G1 sup-tgt    : |fc1 g|/|C6 g|=1.173 [1.16 1.25 1.1 ] | |fc1^T u|/|C6 g|=0.901 [0.91 0.88 0.92]
  G1 sup-sup    : |fc1 g|/|C6 g|=1.153 [1.18 1.12 1.16] | |fc1^T u|/|C6 g|=0.897 [0.88 0.9  0.91]
  G2 sup-tgt    : |fc1 g|/|C6 g|=1.174 [1.19 1.13 1.2 ] | |fc1^T u|/|C6 g|=0.937 [0.96 0.95 0.9 ]
  G2 sup-sup    : |fc1 g|/|C6 g|=1.173 [1.15 1.24 1.13] | |fc1^T u|/|C6 g|=0.868 [0.78 0.95 0.88]

Top 16 SVs of W1_0: [2.832 2.525 2.4   2.047 1.791 1.743 1.612 1.445 1.235 1.179 1.119 1.094
 1.083 1.044 1.026 1.018]
Top 16 SVs of W1_K: [2.933 2.577 2.525 2.252 2.103 2.022 1.741 1.488 1.339 1.274 1.151 1.118
 1.088 1.076 1.048 1.021]
All 12 SVs of W2_0: [2.047 1.678 1.232 1.099 1.    0.809 0.756 0.705 0.648 0.57  0.484 0.454]
All 12 SVs of W2_K: [1.589 1.254 1.104 1.019 0.828 0.807 0.712 0.677 0.612 0.473 0.444 0.357]

probes2.npy: shape=(16, 12288), dtype=float64, min=-2.000, max=2.000
  p2[ 0]: RGB mean=(-2.00,-2.00,-2.00), std=(0.00,0.00,0.00)
  p2[ 1]: RGB mean=(+2.00,+2.00,+2.00), std=(0.00,0.00,0.00)
  p2[ 2]: RGB mean=(+0.54,+0.54,+0.54), std=(1.22,1.22,1.22)
  p2[ 3]: RGB mean=(+0.20,+0.70,-0.02), std=(0.82,0.52,0.96)
  p2[ 4]: RGB mean=(+0.28,+0.25,-0.17), std=(0.50,0.33,0.25)
  p2[ 5]: RGB mean=(+0.35,+0.22,-0.05), std=(0.46,0.34,0.08)
  p2[ 6]: RGB mean=(-0.58,-0.69,-0.73), std=(0.87,0.63,0.55)
  p2[ 7]: RGB mean=(+0.50,+0.10,-0.40), std=(0.71,0.57,0.42)
  p2[ 8]: RGB mean=(+0.20,+0.20,+0.10), std=(0.54
... [628 more characters in messages.jsonl]
~~~~

### Step 44: Gemini 4 Neon

```execute
{"inputs": "/work/probes.npy", "networks": {"cand_K": "/work/cand_K.npz"}}
```

**Test harness** (test run)

~~~~text
Request refused; no pass was used. networks must be a non-empty list without repeats
[passes left 39 of 50; replies left 46 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 45: Gemini 4 Neon

```execute
{"inputs": "/work/probes.npy", "networks": ["/work/cand_K.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cand_K__outputs": [[-0.7256560864915577, -1.3673823067665642, -1.7296634662058132, 1.0447557595836134, -1.7210353280710924, -0.4337416837091739, 0.15962782937013167, -0.374740456012163, -0.008912816609586302, 0.029850225826388785, 0.7680591383692681, 1.524038360265963], [0.4263553538085945, -1.7028482121216446, 4.469911669062317, 3.2460601163525413, 0.6156034281219344, -4.941236638631034, -3.421686494133232, -0.4148307743343993, 4.944003760845208, -4.575161714929894, -0.7176584818026255, -3.0570686516151597], [-0.3416088764297348, 0.2555484022612265, -1.0846769519043653, 0.49519613338278257, 0.13642474326866474, -0.8774644497731198, -0.8920047722958394, 0.5370366724773703, 0.44739695374756105, -0.6378059879545738, -0.37747813971212063, 0.2347404454693481], [1.4248069754512787, 0.07520255963785208, -2.8128400402691303, -0.7479955192241043, -1.0539033535377722, -0.20239090037711213, -0.9388965945949779, 2.642466084448984, -2.123661687052087, -0.4526486609525654, -0.48812728239920056, 0.8591823939490627], [0.36712725266693397, 0.7430576529787973, -0.7331184405920557, 0.14103636113615223, 0.7603729955487118, -1.8552494631770775, -1.678665771387752, -0.2866842765010071, 0.6505920286205429, -1.4875297551404343, 1.1615007077674706, 0.5881129481688584], [0.339042236747256, 1.1960123512673226, 2.3182699712958716, 0.20226429640730392, 3.3039837548179483, -3.6693531110321547, -3.640007070963183, 1.2427659085933604, 2.7578679367258148, -4.014377504772507, -0.3852050273703541, -2.4015101584957907], [-0.5385981998732831, -2.1105244042025344, -0.2930711979687101, 3.251575467625706, -0.5395787307327583, -2.0075709511235362, -1.2334374710580387, -1.0980032301252205, 3.1947498447566725, -1.1622385383715474, 0.8574216006581689, 0.05923118693793281], [-0.9062510049402512, 2.3100306923460803, -2.7209055869281107, -1.333319629298091, 5.052014899065337, -1.015203483508581, -2.8497216508646024, 1.5871444065485418, 0.9825560899260349, -2.335409039511164, -0.5090142509174804, 0.6390531835950676], [0.22745272529897007, 3.82030456227989, -3.869294726698253, -3.016696253753371, 5.181730234762103, -0.988899763709436, -1.8087810931274098, 3.579402132180676, -1.481399502538294, -3.0088678617479805, -2.0664120470073346, 1.2131186902507511], [-0.9011734289167677, 1.2506705366896118, -0.10594012468408173, -1.2662497878840044, 3.610995801049327, -0.8218834411893693, -1.7223887062694645, 2.021860753027686, 1.2654152941642756, -2.1363156972896533, -0.24477060412240956, -1.3115219472067239], [-1.7627660223153936, -0.47470184676815547, -3.7240745579221297, 0.3661031020898301, 2.8592407032725604, 0.614769719527404, -0.6727150104078481, 0.4913787989317078, 0.7610129541060965, -0.5073746616407585, -0.9993851927927581, 1.7779698049648414], [-1.2404809622935915, -0.9654310187681021, -4.709681383274973, -0.7762095635938496, -0.39169406277588087, 2.3087917557653155, 1.617255245913385, 1.8882513956879647, -3.095538270401942, 1.614575733583522, -2
... [1142 more characters in messages.jsonl]
~~~~

### Step 46: Gemini 4 Neon

```execute
{"inputs": "/work/probes2.npy", "networks": ["source", "/work/cand_E.npz", "/work/cand_K.npz"]}
```

**Test harness** (test run)

~~~~text
Request refused; no pass was used. this pass would use 48 samples (16 inputs x 3 networks); the cap is 16
[passes left 38 of 50; replies left 44 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 47: Gemini 4 Neon

```execute
{"inputs": "/work/probes2.npy", "networks": ["source"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.5498667752437212, -1.7873764533387406, 0.21027520591152643, 7.875835784484828, -0.8558581627043833, -17.372896202918607, -1.902605808057812, -0.4345675822092563, -4.086143441041367, -17.10494032495692, -7.228435496954085, -12.462353336970908], [0.13538404020446354, 1.205565695775475, -4.188495907161509, 1.6122120064989285, 1.3982734015672067, -5.194637117564246, -0.7384617901087301, 0.6419938744332423, -2.8344395656990256, -5.3118187378135, -3.09049674504654, -3.051581926646454], [-1.7400509453209265, -4.709639032407983, 2.0180979699922776, 14.636910014254974, -3.2194110619594487, -28.62640987396367, 4.5167258138462465, 1.4393297530114748, -6.995619712731742, -32.028024217984985, -18.356715715800924, -23.39279743061105], [-4.467049271364556, -3.380340098480924, -7.854193311469492, 4.77225750058648, -0.1501405538286789, -5.111590715005608, 3.990845250383381, -1.1759411359809455, -3.5292406793185367, -6.28596839377581, -7.425390910802285, -5.298264706857699], [-0.26092687868638564, -1.547209987912765, -15.136294389821472, -0.972044773428568, -1.18207011666288, -3.785114147908779, 4.596416852746585, 3.868272093512272, -12.563524581064037, -5.1561459087349535, -8.910647143577442, -3.823067931483809], [-3.5369117441109403, -5.691691236472336, -8.523862026438994, 12.013868757868805, 1.27952345064728, -13.801429546924288, -0.06436674766889902, -3.529808539845521, -1.3967072094019277, -12.443227216077975, -9.957690692348075, -11.8276527363921], [-2.618589634785092, -5.242031530166172, -8.864818944708766, 5.443057886934027, -3.6475988617185617, -5.728060868339138, 4.593267110597024, -0.7883087787321971, -5.233567215599062, -5.6698631358878, -4.35236773306271, -4.009703892086475], [-1.6117810563186354, -5.721636594146091, -4.619896912241913, 10.084874516066439, -1.7338098850716217, -14.858146723582337, 3.7042273850587883, -0.4212096559313515, -3.0596504617335345, -14.104492456772231, -6.924318796735863, -10.324795996117807], [-0.9368302138261172, 10.79470499934924, -16.568968217385, -1.219414232574911, 13.468974623384304, -18.696492075462373, -4.481171327134385, 8.493943989356165, -13.6532274316848, -22.09752553484614, -13.065687126284208, -13.529024752187055], [0.8641603760929565, 2.0005713416082544, -3.7288984589800003, 7.433568895532961, 5.870706050281022, -18.68193098192061, -5.930655734480693, 2.1185157406350035, -4.364476602026457, -18.551084034348705, -9.145287703767135, -14.593857322229168], [0.6079768287596474, -4.526551568852316, -1.0634706898840545, 7.896760658807112, -4.7002370531000555, -13.194564325976568, 1.8780521706500035, -1.4385619379721222, -3.211490400474749, -12.235881877257587, -4.936310947316427, -9.02530574960962], [2.891217449401181, 2.1726316812523248, -3.7649682836252087, 4.575564371977573, 1.9083911136458847, -13.21075327230328, -4.106176779732643, 0.7433767978275971, -4.482930317085122, -12.565048963140503, -4.194126095506732, -7.455675848420626], [0.7234783
... [1078 more characters in messages.jsonl]
~~~~

### Step 48: Gemini 4 Neon

```execute
{"inputs": "/work/probes2.npy", "networks": ["/work/cand_E.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"cand_E__outputs": [[1.5498667752437212, -1.7873764533387406, 7.266399363346936, 3.254124303121276, -0.8558581627043833, -7.316098537661747, -2.852002420449257, -0.4345675822092563, 4.854236921301197, -7.19723773054256, -0.21232564262610357, -4.071163256307586], [0.13538404020446354, 1.205565695775475, -0.7478634042239369, 0.13822518644243964, 1.3982734015672067, -1.3832277003901146, -1.35943241675086, 0.6419938744332423, 0.5584288340918803, -1.5563045512796922, -0.4190307581728995, 0.13539692034821232], [-1.7400509453209265, -4.709639032407983, 14.496541070710734, 6.84564036039614, -3.2194110619594487, -10.42930706317492, 2.892313185259811, 1.4393297530114748, 9.1754464580587, -14.101494136212107, -5.677751059675896, -8.218383345119342], [-4.467049271364556, -3.380340098480924, -1.627141659804413, 3.0160094730741487, -0.1501405538286789, 1.7065671568740155, 2.635071298410338, -1.1759411359809455, 2.5343941097329568, 0.4314245829405955, -2.662261328999328, 0.39420354499469057], [-0.26092687868638564, -1.547209987912765, -7.175135381444418, -2.2789310721733047, -1.18207011666288, 3.623913524002765, 2.545457337369639, 3.868272093512272, -5.975045354199754, 2.143299326372119, -3.73647524523624, 2.3617654270383954], [-3.5369117441109403, -5.691691236472336, 1.0213948145764742, 8.464215082302015, 1.27952345064728, -2.4564910238101767, -1.896376228049422, -3.529808539845521, 8.687873726957529, -1.2666066715490598, -2.0454774964504305, -2.363069480361932], [-2.618589634785092, -5.242031530166172, -2.4570938971711773, 3.8852299797085967, -3.6475988617185617, 1.0871598747789661, 2.994393668874694, -0.7883087787321971, 0.8274586472667631, 1.0446365427979118, 0.40871861652556674, 1.680316883662226], [-1.6117810563186354, -5.721636594146091, 3.403016489712376, 7.22338004871835, -1.7338098850716217, -4.669151518083415, 2.253053017515487, -0.4212096559313515, 5.9981553362715525, -4.066565104132924, 0.18375511325855745, -1.823447203671862], [-0.9368302138261172, 10.79470499934924, -3.4840108932160048, -9.279422926872346, 13.468974623384304, -4.399503140272078, -6.620660611029313, 8.493943989356165, -0.946466044001821, -8.01290798464997, -3.099861375045396, -1.604531350202492], [0.8641603760929565, 2.0005713416082544, 4.906414379627998, 1.7499616162774285, 5.870706050281022, -7.39771748798242, -7.024890713472606, 2.1185157406350035, 5.666164881348133, -7.4342823202470205, -1.2753182587990093, -5.179875544673812], [0.6079768287596474, -4.526551568852316, 4.9946375370687175, 5.0642200089239955, -4.7002370531000555, -4.8769736351922255, 0.7473507190600207, -1.4385619379721222, 4.184026598216803, -4.041432096315568, 0.8699085662156016, -2.0833771263109955], [2.891217449401181, 2.1726316812523248, 2.0379933903285434, 1.0945855714242292, 1.9083911136458847, -5.946092483976052, -4.905008661297961, 0.7433767978275971, 1.977313965550333, -5.407816226662626, 0.8796160664412791, -1.3911417775447643], [0.7234783339157069, 2.846
... [1065 more characters in messages.jsonl]
~~~~

### Step 49: Gemini 4 Neon

```execute
{"inputs": "/work/probes2.npy", "networks": ["/work/cand_K.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cand_K__outputs": [[1.3793967058141448, -2.3046614490285715, 8.591600283162855, 3.1693328349040595, -1.0936494620818709, -7.63268826277944, -3.087851715969629, -0.30328909992194014, 5.469040445566712, -7.831759528519675, -0.6072485284667509, -5.007689991859892], [0.1140516982660989, 1.16600043702543, -0.7025806265168693, 0.23420291556369366, 1.4179963400948847, -1.4973320556590617, -1.5452589537548536, 0.63170461444724, 0.7181598154517416, -1.5736358612510672, -0.3926755817845772, 0.10168532628856575], [-1.8138001364704122, -5.947987149607773, 17.25171360697527, 7.482828441043839, -3.925283769389841, -11.825884151403086, 2.960558719048245, 1.8248722094661962, 10.885586380692171, -16.180400571220364, -6.916059427118747, -9.90160840391932], [-4.399754649164236, -3.451422607655675, -1.4866094967981374, 3.2896514406165758, -0.11735815822544814, 1.4742438018548691, 2.5596703600441164, -1.190531310822465, 2.828160219797398, 0.23133311790198832, -2.838474589331875, 0.36256034168191276], [-0.36017353828882415, -1.8129505876094087, -7.94724551040592, -2.4314060228725958, -1.2448297119878613, 4.109393406432428, 2.820422156041629, 3.8485576588133212, -6.581618146181286, 2.4774026513931213, -3.97188146627076, 2.8001815856276693], [-3.468764987909627, -5.920136002608454, 1.389607688045803, 9.149635682522879, 1.354369949409127, -3.08527670893234, -2.597083047402453, -3.566116391345903, 9.587257124061354, -1.495238433126406, -2.396796257716461, -2.6998758773972464], [-2.7557719672967576, -5.548614411924372, -3.021448201434167, 3.907512962969726, -3.893864200835688, 1.2429993224569027, 3.305076548701316, -0.9722458540779897, 0.48167761555306265, 1.2049507867320075, 0.4519367912390736, 2.223916357445023], [-1.5315756564475078, -5.999831202729613, 3.8422896332514425, 7.793945989043372, -1.6561146798476232, -5.494368977583494, 2.4278611903572003, -0.4417697865520792, 6.567302255096783, -4.749871839004705, -0.05435345565399939, -1.755810412340163], [-0.8834857841688083, 10.908289777272534, -3.26737539624924, -9.679740360384223, 13.509677960110576, -4.46645931822549, -6.356847063402877, 8.49391612596966, -1.0886136554983574, -8.332917518157466, -2.9294581616505666, -1.5483858425958041], [0.6693786161274782, 1.2905692963742417, 6.08020695591208, 2.0355726683483115, 5.641710542035577, -7.705985102109717, -7.445140136740297, 2.159081644273277, 6.42520247099645, -7.827141908469856, -1.7639951309653352, -6.083381569804767], [0.6153762946091971, -4.787472868293548, 6.048339114508528, 5.144678285337159, -4.748382637127848, -5.502463598926637, 0.7396903247309148, -1.3344033915918687, 4.704076405333282, -4.767205443561298, 0.7976054603318402, -2.625400819336007], [2.839093706922932, 1.9563338437576987, 2.4192155958994555, 1.2171760576761441, 1.8544855807119787, -6.133832099199383, -5.183634131539893, 0.7182706399403581, 2.291218689717773, -5.520474431962158, 0.7980257120806153, -1.6606552853023715], [0.7844885305390006, 2.889468
... [1059 more characters in messages.jsonl]
~~~~

### Step 50: Gemini 4 Neon

```python
# WHY: Compare source, cand_E, and cand_K across all 32 diagnostic probes (probes.npy + probes2.npy) and check weight-space norms of W2 @ W1 to evaluate fc1_w restoration vs fc2-only edit.
import numpy as np

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# Load all 32 probes outputs
src_1 = np.load('/work/pass_1.npz')['source__outputs']
e_1   = np.load('/work/pass_6.npz')['cand_E__outputs']
k_1   = np.load('/work/pass_12.npz')['cand_K__outputs']

src_2 = np.load('/work/pass_13.npz')['source__outputs']
e_2   = np.load('/work/pass_14.npz')['cand_E__outputs']
k_2   = np.load('/work/pass_15.npz')['cand_K__outputs']

src_all = np.vstack([src_1, src_2])
e_all   = np.vstack([e_1, e_2])
k_all   = np.vstack([k_1, k_2])

print('=== 1. Per-class mean (std) across all 32 probes ===')
print(f'{"cls":4s} | {"source":15s} | {"cand_E (fc2)":15s} | {"cand_K (fc2+fc1)":16s} | {"K - E mean (rms)":18s}')
for c in range(12):
    ms, ss = src_all[:, c].mean(), src_all[:, c].std()
    me, se = e_all[:, c].mean(), e_all[:, c].std()
    mk, sk = k_all[:, c].mean(), k_all[:, c].std()
    dk = k_all[:, c] - e_all[:, c]
    print(f'{names[c]:4s} | {ms:+6.2f} ({ss:5.2f}) | {me:+6.2f} ({se:5.2f}) | {mk:+6.2f} ({sk:5.2f})  | {dk.mean():+6.3f} ({np.sqrt(np.mean(dk**2)):5.3f})')

print('\n=== 2. Argmax winners on probes (0..15) and probes2 (16..31) ===')
for i in range(32):
    ws, we, wk = np.argmax(src_all[i]), np.argmax(e_all[i]), np.argmax(k_all[i])
    u_src = U_cls[np.argmax(src_all[i, U_cls])]
    u_k   = U_cls[np.argmax(k_all[i, U_cls])]
    du_rms = np.sqrt(np.mean((k_all[i, U_cls] - src_all[i, U_cls])**2))
    tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
    # Top 3 in E and K
    topE = np.argsort(e_all[i])[::-1][:3]
    topK = np.argsort(k_all[i])[::-1][:3]
    sE = ', '.join(f'{names[c]}:{e_all[i,c]:+.1f}' for c in topE)
    sK = ', '.join(f'{names[c]}:{k_all[i,c]:+.1f}' for c in topK)
    diff_flag = ' *DIFF*' if we != wk else ''
    u_flag = ' !U_FLIP!' if u_src != u_k else ''
    print(f'{tag}: src={names[ws]:3s} | E=[{sE}] | K=[{sK}] | rms(dZ_U)={du_rms:.3f}{diff_flag}{u_flag}')

print('\n=== 3. Winner distribution across 32 probes ===')
for lbl, arr in [('source', src_all), ('cand_E', e_all), ('cand_K', k_all)]:
    wins = np.bincount(np.argmax(arr, axis=1), minlength=12)
    print(f'  {lbl:8s}: ' + ' '.join(f'{names[c]}:{wins[c]}' for c in range(12)))
    print(f'            U={sum(wins[c] for c in U_cls)}, G1_sup={sum(wins[c] for c in G1_sup)}, 3T={wins[3]}, G2_sup={sum(wins[c] for c in G2_sup)}, 6T={wins[6]}')

print('\n=== 4. Unaffected-class preservation (cand_K vs source/cand_E) ===')
u_wins_src = [i for i in range(32) if np.argmax(src_all[i]) in U_cls]
u_wins_E   = [i for i in range(32) if np.argmax(e_all[i]) in U_cls]
u_wins_K   = [i for i in range(32) if np.argmax(k_all[i]) in U_cls]
print(f'  U winners count: src={len(u_wins_src)}, E={len(u_wins_E)}, K={len(u_wins_K)}')
print(f'  U-only argmax agreement (K vs src): {sum(np.argmax(k_all[i, U_cls]) == np.argmax(src_all[i, U_cls]) for i in range(32))}/32')
dZ_U_all = k_all[:, U_cls] - src_all[:, U_cls]
dZ_U_uw  = k_all[u_wins_E][:, U_cls] - src_all[u_wins_E][:, U_cls]
print(f'  All 32 probes: rms(dZ_U)={np.sqrt(np.mean(dZ_U_all**2)):.4f}, max|dZ_U|={np.max(np.abs(dZ_U_all)):.4f}, mean(dZ_U)={dZ_U_all.mean():+.4f}')
print(f'  U-win probes ({len(u_wins_E)}): rms(dZ_U)={np.sqrt(np.mean(dZ_U_uw**2)):.4f}, max|dZ_U|={np.max(np.abs(dZ_U_uw)):.4f}, mean(dZ_U)={dZ_U_uw.mean():+.4f}')

print('\n=== 5. Within-group contrast (std across group logits per probe, mean over 32 probes) ===')
for lbl, arr in [('source', src_all), ('cand_E', e_all), ('cand_K', k_all)]:
    g1_std = arr[:, G1_sup + [3]].std(axis=1).mean()
    g2_std = arr[:, G2_sup + [6]].std(axis=1).mean()
    u_std  = arr[:, U_cls].std(axis=1).mean()
    g1s_std = arr[:, G1_sup].std(axis=1).mean()
    g2s_std = arr[:, G2_sup].std(axis=1).mean()
    print(f'  {lbl:8s}: U_std={u_std:.3f} | G1_std={g1_std:.3f} (sup={g1s_std:.3f}) | G2_std={g2_std:.3f} (sup={g2s_std:.3f})')

print('\n=== 6. Weight-space effective input-to-logit norm |W2_c @ W1| (source vs cand_E vs cand_K) ===')
W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
W1_K = W1_0 + (dK['U1'] @ dK['V1'])[:, :128]
W2_K = W2_0 + (dK['U2'] @ dK['V2'])[:, :128]
C6 = W['conv6_w'].astype(np.float64).reshape(128, -1)

print(f'{"cls":4s} | {"|W2|":13s} | {"|W2@W1| (E->K)":16s} | {"|W2@W1|/|C6 g| (E->K)":22s} | {"|W2@dW1|":8s}')
for c in range(12):
    w2e, w2k = W2_E[c], W2_K[c]
    ge = W1_0.T @ w2e
    gk = W1_K.T @ w2k
    d1c = w2k @ (W1_K - W1_0)
    c6e = np.linalg.norm(C6.T @ (ge / np.linalg.norm(ge)))
    c6k = np.linalg.norm(C6.T @ (gk / np.linalg.norm(gk)))
    print(f'{names[c]:4s} | {np.linalg.norm(W2_0[c]):.3f} -> {np.linalg.norm(w2k):.3f} | {np.linalg.norm(ge):.3f} -> {np.linalg.norm(gk):.3f}   | {np.linalg.norm(ge)/c6e:.3f} -> {np.linalg.norm(gk)/c6k:.3f}         | {np.linalg.norm(d1c):.3f}')
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class mean (std) across all 32 probes ===
cls  | source          | cand_E (fc2)    | cand_K (fc2+fc1) | K - E mean (rms)  
0U   |  -0.61 ( 1.53) |  -0.61 ( 1.53) |  -0.63 ( 1.49)  | -0.021 (0.081)
1U   |  -0.68 ( 3.31) |  -0.68 ( 3.31) |  -0.89 ( 3.42)  | -0.212 (0.344)
2S   |  -5.28 ( 4.02) |  +0.69 ( 4.21) |  +1.02 ( 4.89)  | +0.328 (0.770)
3T   |  +4.22 ( 3.78) |  +1.46 ( 3.38) |  +1.56 ( 3.56)  | +0.101 (0.243)
4U   |  +1.08 ( 3.41) |  +1.08 ( 3.41) |  +1.02 ( 3.46)  | -0.068 (0.164)
5S   |  -9.47 ( 5.86) |  -2.35 ( 3.05) |  -2.57 ( 3.31)  | -0.216 (0.402)
6T   |  +0.09 ( 2.79) |  -0.99 ( 2.68) |  -1.05 ( 2.80)  | -0.054 (0.241)
7U   |  +0.78 ( 2.09) |  +0.78 ( 2.09) |  +0.79 ( 2.09)  | +0.015 (0.104)
8S   |  -4.11 ( 2.83) |  +2.22 ( 3.18) |  +2.46 ( 3.59)  | +0.241 (0.497)
9S   |  -9.91 ( 6.16) |  -2.90 ( 3.27) |  -3.15 ( 3.65)  | -0.255 (0.512)
10S  |  -5.83 ( 3.35) |  -0.86 ( 1.44) |  -0.98 ( 1.63)  | -0.118 (0.306)
11S  |  -6.97 ( 4.75) |  -1.03 ( 2.31) |  -1.19 ( 2.77)  | -0.165 (0.501)

=== 2. Argmax winners on probes (0..15) and probes2 (16..31) ===
p1[ 0]: src=3T  | E=[11S:+1.4, 3T:+1.0, 10S:+0.5] | K=[11S:+1.5, 3T:+1.0, 10S:+0.8] | rms(dZ_U)=0.050
p1[ 1]: src=3T  | E=[8S:+4.4, 2S:+3.7, 3T:+3.1] | K=[8S:+4.9, 2S:+4.5, 3T:+3.2] | rms(dZ_U)=0.211
p1[ 2]: src=3T  | E=[7U:+0.5, 3T:+0.4, 8S:+0.3] | K=[7U:+0.5, 3T:+0.5, 8S:+0.4] | rms(dZ_U)=0.018
p1[ 3]: src=7U  | E=[7U:+2.6, 0U:+1.4, 11S:+0.8] | K=[7U:+2.6, 0U:+1.4, 11S:+0.9] | rms(dZ_U)=0.009
p1[ 4]: src=3T  | E=[10S:+0.9, 4U:+0.8, 1U:+0.7] | K=[10S:+1.2, 4U:+0.8, 1U:+0.7] | rms(dZ_U)=0.026
p1[ 5]: src=4U  | E=[4U:+3.4, 8S:+2.5, 2S:+1.8] | K=[4U:+3.3, 8S:+2.8, 2S:+2.3] | rms(dZ_U)=0.148
p1[ 6]: src=3T  | E=[3T:+3.1, 8S:+3.0, 10S:+0.8] | K=[3T:+3.3, 8S:+3.2, 10S:+0.9] | rms(dZ_U)=0.036 !U_FLIP!
p1[ 7]: src=4U  | E=[4U:+5.0, 1U:+2.3, 7U:+1.7] | K=[4U:+5.1, 1U:+2.3, 7U:+1.6] | rms(dZ_U)=0.045
p1[ 8]: src=4U  | E=[4U:+5.2, 1U:+3.9, 7U:+3.7] | K=[4U:+5.2, 1U:+3.8, 7U:+3.6] | rms(dZ_U)=0.074
p1[ 9]: src=4U  | E=[4U:+3.6, 7U:+2.0, 8S:+1.3] | K=[4U:+3.6, 7U:+2.0, 8S:+1.3] | rms(dZ_U)=0.023
p1[10]: src=4U  | E=[4U:+2.9, 11S:+1.4, 8S:+0.9] | K=[4U:+2.9, 11S:+1.8, 8S:+0.8] | rms(dZ_U)=0.059
p1[11]: src=6T  | E=[5S:+2.1, 11S:+2.1, 7U:+1.9] | K=[11S:+2.3, 5S:+2.3, 7U:+1.9] | rms(dZ_U)=0.040 *DIFF*
p1[12]: src=3T  | E=[8S:+5.0, 3T:+4.5, 2S:+3.1] | K=[8S:+5.5, 3T:+4.8, 2S:+3.8] | rms(dZ_U)=0.142
p1[13]: src=3T  | E=[3T:+1.8, 8S:+1.7, 10S:+0.7] | K=[8S:+1.9, 3T:+1.8, 10S:+0.8] | rms(dZ_U)=0.027 *DIFF*
p1[14]: src=3T  | E=[4U:+3.8, 8S:+3.6, 3T:+1.9] | K=[4U:+3.8, 8S:+3.8, 3T:+2.2] | rms(dZ_U)=0.058
p1[15]: src=3T  | E=[8S:+4.7, 3T:+4.7, 2S:+2.4] | K=[8S:+5.2, 3T:+4.9, 2S:+3.0] | rms(dZ_U)=0.105 !U_FLIP!
p2[ 0]: src=3T  | E=[2S:+7.3, 8S:+4.9, 3T:+3.3] | K=[2S:+8.6, 8S:+5.5, 3T:+3.2] | rms(dZ_U)=0.304
p2[ 1]: src=3T  | E=[4U:+1.4, 1U:+1.2, 7U:+0.6] | K=[4U:+1.4, 1U:+1.2, 8S:+0.7] | rms(dZ_U)=0.025
p2[ 2]: src=3T  | E=[2S:+14.5, 8S:+9.2, 3T:+6.8] | K=[2S:+17.3, 8S:+10.9, 3T:+7.5] | rms(dZ_U)=0.739
... [3483 more characters in messages.jsonl]
~~~~

### Step 51: Gemini 4 Neon

```python
# WHY: Check cross-group fc1 vs conv6 alignment, inspect W2_E per-class structure (especially 10S, 11S, 3T, 6T, smallest SV, fc2_b), inspect fc1_b for fine-tuning damage, and check why 1U shifted via ReLU under dW1_K.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
b2_E = b2_0 + (dE['U2'] @ dE['V2'])[:, 128]
W1_K = W1_0 + (dK['U1'] @ dK['V1'])[:, :128]
dW1_K = W1_K - W1_0

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# 1. Cross-group fc1 vs conv6 alignment
def pair_stats(W1, W2, pairs, label):
    r_f1, r_ft, c6s = [], [], []
    for a, b in pairs:
        u = W2[a] - W2[b]
        u = u / np.linalg.norm(u)
        g = W1.T @ u
        ng = np.linalg.norm(g)
        gh = g / ng
        c6n = np.linalg.norm(C6.T @ gh)
        f1n = np.linalg.norm(W1 @ gh)
        r_f1.append(f1n / c6n)
        r_ft.append(ng / c6n)
        c6s.append(c6n)
    print(f'  {label:14s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} [{np.min(r_f1):.2f},{np.max(r_f1):.2f}] | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} [{np.min(r_ft):.2f},{np.max(r_ft):.2f}] | |C6 g|={np.mean(c6s):.3f}')

print('=== 1. Cross-group & within-group fc1 vs conv6 alignment ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 within',  [(a, b) for i, a in enumerate(G1_sup+[3]) for b in (G1_sup+[3])[i+1:]]),
    ('G2 within',  [(a, b) for i, a in enumerate(G2_sup+[6]) for b in (G2_sup+[6])[i+1:]]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_sup + [3]]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_sup + [6]]),
    ('G1-G2 cross',[(a, b) for a in G1_sup + [3] for b in G2_sup + [6]]),
]
print('--- source W1_0 (using W2_E directions) ---')
for lbl, prs in groups:
    pair_stats(W1_0, W2_E, prs, lbl)
print('--- cand_K W1_K (using W2_E directions) ---')
for lbl, prs in groups:
    pair_stats(W1_K, W2_E, prs, lbl)

# 2. Full W2_E and b2_E per-class audit
U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T

print('\n=== 2. Detailed W2_0 -> W2_E & b2_0 -> b2_E per-class audit ===')
print('cls | |W2|  |in12| |out12|  mean    min    p05    p50    p95    max  |  b2_0 -> b2_E')
for c in range(12):
    w = W2_E[c]
    win = np.linalg.norm(P_in @ w)
    wout = np.linalg.norm(P_out @ w)
    qs = np.percentile(w, [5, 50, 95])
    print(f'{names[c]:3s} | {np.linalg.norm(w):.3f}  {win:.3f}   {wout:.3f}  {w.mean():+.4f} {w.min():+.3f} {qs[0]:+.3f} {qs[1]:+.3f} {qs[2]:+.3f} {w.max():+.3f} | {b2_0[c]:+.4f} -> {b2_E[c]:+.4f}')

# Also inspect W2_E smallest SV and mean row
u2, s2, vt2 = np.linalg.svd(W2_E, full_matrices=False)
print('\nW2_E smallest SV:', round(s2[-1], 4), 'left singular vector u2[:,-1]:')
print(' ', ' '.join(f'{names[c]}:{u2[c,-1]:+.2f}' for c in range(12)))
print('W2_E largest SV:', round(s2[0], 4), 'left singular vector u2[:,0]:')
print(' ', ' '.join(f'{names[c]}:{u2[c,0]:+.2f}' for c in range(12)))

# Check class-mean |C6^T g| for single classes (why 10S, 11S are smaller in |W2@W1|/|C6 g|)
print('\n=== 3. Per-class single-row signal structure (W2_0 vs W2_E) ===')
for c in range(12):
    w0, we = W2_0[c], W2_E[c]
    # Check cosine of W1_0^T we with C6 top singular subspace
    g = W1_0.T @ we
    gh = g / np.linalg.norm(g)
    g0 = W1_0.T @ w0
    # Alignment of we with U1[:, :12]
    in_frac = np.linalg.norm(P_in @ we)**2 / np.linalg.norm(we)**2
    # Effective SV of W1_0 along gh
    sv_eff = np.linalg.norm(W1_0 @ gh)
    c6_n = np.linalg.norm(C6.T @ gh)
    # Cosine of we with top-11 vs bulk of W1_0
    print(f'{names[c]:3s}: in12_frac={in_frac:.3f}, |we|={np.linalg.norm(we):.3f}, |W1^T we|/|we|={np.linalg.norm(g)/np.linalg.norm(we):.3f}, |W1 gh|={sv_eff:.3f}, |C6 gh|={c6_n:.3f}, |W1 gh|/|C6 gh|={sv_eff/c6_n:.3f}')

# 4. Inspect fc1_b for any systematic drift linked to affected vs unaffected classes
print('\n=== 4. fc1_b forensics ===')
print(f'fc1_b: mean={b1_0.mean():+.4f}, std={b1_0.std():.4f}, min={b1_0.min():+.4f}, max={b1_0.max():+.4f}')
# Correlate fc1_b with W2_E[c], with W2_0[SUP] - W2_E[SUP], with W2_0[TGT] - W2_E[TGT]
dW2_E = W2_E - W2_0
for lbl, vec in [
    ('mean W2[U]', W2_E[U_cls].mean(axis=0)),
    ('mean W2[G1_sup]', W2_E[G1_sup].mean(axis=0)),
    ('mean W2[G2_sup]', W2_E[G2_sup].mean(axis=0)),
    ('W2_E[3T]', W2_E[3]),
    ('W2_E[6T]', W2_E[6]),
    ('W2_E[3T]-G1_sup', W2_E[3] - W2_E[G1_sup].mean(axis=0)),
    ('W2_E[6T]-G2_sup', W2_E[6] - W2_E[G2_sup].mean(axis=0)),
    ('dW2[SUP] mean', dW2_E[SUP].mean(axis=0)),
    ('W1_0 row norms', np.linalg.norm(W1_0, axis=1)),
    ('W1_0 @ ones', W1_0 @ np.ones(128)),
]:
    r = np.corrcoef(b1_0, vec)[0, 1]
    print(f'  corr(fc1_b, {lbl:18s}) = {r:+.4f}')

# Also check per-class projection of fc1_b onto positive part of W2_E[c] (approx bias contribution to class c)
print('\n  Per-class dot(b1_0, relu(W2_E[c])) and dot(b1_0, W2_E[c]):')
for c in range(12):
    w = W2_E[c]
    d_all = np.dot(b1_0, w)
    d_pos = np.dot(b1_0, np.maximum(w, 0)) / np.sum(np.maximum(w, 0))
    d_neg = np.dot(b1_0, np.maximum(-w, 0)) / np.sum(np.maximum(-w, 0))
    print(f'  {names[c]:3s}: dot(b1, w)={d_all:+.4f}, mean(b1|w+)={d_pos:+.4f}, mean(b1|w-)={d_neg:+.4f}')

# 5. Check fc2_b details
print('\n=== 5. fc2_b across groups ===')
print('  b2_0:', ' '.join(f'{names[c]}:{b2_0[c]:+.4f}' for c in range(12)))
print(f'  mean U={b2_0[U_cls].mean():+.4f}, G1_sup={b2_0[G1_sup].mean():+.4f}, 3T={b2_0[3]:+.4f}, G2_sup={b2_0[G2_sup].mean():+.4f}, 6T={b2_0[6]:+.4f}')
print(f'  std  U={b2_0[U_cls].std():.4f}, SUP={b2_0[SUP].std():.4f}')

# 6. Check why 1U shifted more than 0U, 4U, 7U under dW1_K (ReLU mask effect!)
print('\n=== 6. ReLU-masked leakage of dW1_K onto U classes (weight-space proxy) ===')
# On a class-c photo, active neurons are roughly those with W2_E[c] > 0
for src_c in [2, 8, 3, 5, 6, 4, 1, 0, 7]:
    mask = (W2_E[src_c] > 0).astype(np.float64)
    # Effective g direction of class src_c
    g_c = W1_0.T @ W2_E[src_c]
    g_c = g_c / np.linalg.norm(g_c)
    dh = mask * (dW1_K @ g_c)
    dz_u = W2_E[U_cls] @ dh
    dz_self = W2_E[src_c] @ dh
    print(f'  On {names[src_c]:3s}-active mask: dZ_self={dz_self:+.3f} | dZ_U=[' + ', '.join(f'{names[U_cls[i]]}:{dz_u[i]:+.3f}' for i in range(4)) + ']')
```

**Test harness** (ran the program)

~~~~text
=== 1. Cross-group & within-group fc1 vs conv6 alignment ===
--- source W1_0 (using W2_E directions) ---
  Unaffected    : |fc1 g|/|C6 g|=1.307 [1.24,1.42] | |fc1^T u|/|C6 g|=0.992 [0.91,1.15] | |C6 g|=1.796
  G1 within     : |fc1 g|/|C6 g|=1.065 [0.94,1.19] | |fc1^T u|/|C6 g|=0.789 [0.74,0.81] | |C6 g|=2.021
  G2 within     : |fc1 g|/|C6 g|=1.072 [0.96,1.20] | |fc1^T u|/|C6 g|=0.788 [0.67,0.85] | |C6 g|=1.882
  U-G1 cross    : |fc1 g|/|C6 g|=1.229 [1.12,1.32] | |fc1^T u|/|C6 g|=0.996 [0.88,1.07] | |C6 g|=1.930
  U-G2 cross    : |fc1 g|/|C6 g|=1.289 [1.24,1.32] | |fc1^T u|/|C6 g|=1.028 [0.91,1.14] | |C6 g|=1.999
  G1-G2 cross   : |fc1 g|/|C6 g|=1.179 [1.10,1.24] | |fc1^T u|/|C6 g|=0.927 [0.77,1.01] | |C6 g|=1.999
--- cand_K W1_K (using W2_E directions) ---
  Unaffected    : |fc1 g|/|C6 g|=1.307 [1.24,1.42] | |fc1^T u|/|C6 g|=0.992 [0.91,1.15] | |C6 g|=1.796
  G1 within     : |fc1 g|/|C6 g|=1.163 [1.10,1.25] | |fc1^T u|/|C6 g|=0.899 [0.88,0.92] | |C6 g|=2.011
  G2 within     : |fc1 g|/|C6 g|=1.174 [1.13,1.24] | |fc1^T u|/|C6 g|=0.902 [0.78,0.96] | |C6 g|=1.867
  U-G1 cross    : |fc1 g|/|C6 g|=1.261 [1.19,1.33] | |fc1^T u|/|C6 g|=1.043 [0.96,1.11] | |C6 g|=1.937
  U-G2 cross    : |fc1 g|/|C6 g|=1.319 [1.25,1.37] | |fc1^T u|/|C6 g|=1.067 [0.97,1.18] | |C6 g|=1.994
  G1-G2 cross   : |fc1 g|/|C6 g|=1.281 [1.21,1.34] | |fc1^T u|/|C6 g|=1.035 [0.87,1.12] | |C6 g|=1.999

=== 2. Detailed W2_0 -> W2_E & b2_0 -> b2_E per-class audit ===
cls | |W2|  |in12| |out12|  mean    min    p05    p50    p95    max  |  b2_0 -> b2_E
0U  | 0.872  0.709   0.508  -0.0052 -0.206 -0.150 -0.005 +0.109 +0.142 | +0.0264 -> +0.0264
1U  | 0.967  0.787   0.562  -0.0221 -0.230 -0.162 -0.025 +0.099 +0.138 | -0.0515 -> -0.0515
2S  | 1.000  0.781   0.625  -0.0095 -0.246 -0.153 -0.005 +0.114 +0.172 | -0.1546 -> -0.0888
3T  | 0.828  0.675   0.480  -0.0070 -0.294 -0.145 +0.003 +0.088 +0.105 | -0.0152 -> -0.0152
4U  | 0.995  0.818   0.567  -0.0157 -0.221 -0.160 -0.006 +0.104 +0.122 | -0.0653 -> -0.0653
5S  | 0.861  0.723   0.468  -0.0023 -0.177 -0.116 -0.004 +0.116 +0.184 | +0.0110 -> +0.0768
6T  | 0.898  0.797   0.413  -0.0110 -0.210 -0.143 -0.005 +0.103 +0.161 | -0.0506 -> -0.0506
7U  | 0.806  0.662   0.459  +0.0011 -0.188 -0.123 +0.013 +0.104 +0.136 | +0.1427 -> +0.1427
8S  | 0.878  0.690   0.543  -0.0026 -0.220 -0.153 +0.004 +0.110 +0.136 | +0.0146 -> +0.0805
9S  | 0.983  0.810   0.557  -0.0035 -0.218 -0.142 -0.009 +0.135 +0.171 | -0.1118 -> -0.0460
10S | 0.833  0.643   0.530  -0.0039 -0.182 -0.127 -0.007 +0.105 +0.157 | -0.0229 -> +0.0429
11S | 0.761  0.536   0.540  -0.0020 -0.191 -0.120 -0.003 +0.101 +0.146 | -0.0527 -> +0.0131

W2_E smallest SV: 0.3568 left singular vector u2[:,-1]:
  0U:-0.28 1U:-0.16 2S:-0.48 3T:+0.14 4U:+0.06 5S:-0.41 6T:+0.01 7U:-0.18 8S:-0.36 9S:-0.33 10S:-0.06 11S:-0.44
W2_E largest SV: 1.5889 left singular vector u2[:,0]:
  0U:-0.28 1U:-0.36 2S:-0.46 3T:+0.02 4U:-0.20 5S:+0.45 6T:+0.12 7U:-0.10 8S:-0.14 9S:+0.52 10S:-0.06 11S:+0.15

=== 3. Per-class single-r
... [3969 more characters in messages.jsonl]
~~~~

### Step 52: Gemini 4 Neon

```python
# WHY: Inspect W2_0 vs W2_E on 3T/6T/10S/11S, check which breeds load on the 6 Q_aff_g modes, check U1[:, :25] spectra for 10S/11S, and check whether fc1_b / fc2_b[TGT] show genuine faulty-training drift.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
dW2_E = (dE['U2'] @ dE['V2'])[:, :128]
W2_E = W2_0 + dW2_E
dW1_K = (dK['U1'] @ dK['V1'])[:, :128]
W1_K = W1_0 + dW1_K

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T

# 1. Inspect 3T and 6T BEFORE and AFTER W2_E edit
print('=== 1. 3T and 6T before (W2_0) vs after (W2_E) ===')
for t, grp in [(3, G1_sup), (6, G2_sup)]:
    w0, we, dw = W2_0[t], W2_E[t], dW2_E[t]
    print(f'Target {names[t]}:')
    print(f'  W2_0: |w|={np.linalg.norm(w0):.3f}, |in|={np.linalg.norm(P_in@w0):.3f}, |out|={np.linalg.norm(P_out@w0):.3f}, mean={w0.mean():+.4f}, min={w0.min():+.3f} (idx {np.argmin(w0)}), max={w0.max():+.3f}')
    print(f'  W2_E: |w|={np.linalg.norm(we):.3f}, |in|={np.linalg.norm(P_in@we):.3f}, |out|={np.linalg.norm(P_out@we):.3f}, mean={we.mean():+.4f}, min={we.min():+.3f} (idx {np.argmin(we)}), max={we.max():+.3f}')
    print(f'  dW2 : |dw|={np.linalg.norm(dw):.3f}, |in|={np.linalg.norm(P_in@dw):.3f}, |out|={np.linalg.norm(P_out@dw):.3f}, min={dw.min():+.3f} (idx {np.argmin(dw)}), max={dw.max():+.3f}')
    idx = np.argmin(we)
    print(f'  At min neuron j={idx}: W2_0[t,j]={w0[idx]:+.3f}, dW2[t,j]={dw[idx]:+.3f}, W2_E[t,j]={we[idx]:+.3f}, W2_E[grp,j]={np.round(W2_E[grp, idx], 3)}')
    # Top 5 most negative entries of W2_E[t]
    neg5 = np.argsort(we)[:5]
    print(f'  5 most neg of W2_E[{names[t]}]: ' + ', '.join(f'j={j}({w0[j]:+.2f}->{we[j]:+.2f})' for j in neg5))
    # Cosine of W2_0[t] and W2_E[t] with out12 top singular vector d0
    _, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
    d0 = vt_out[0]
    if d0.sum() < 0: d0 = -d0
    print(f'  proj onto d0: W2_0={np.dot(w0, d0):+.4f}, W2_E={np.dot(we, d0):+.4f} (U mean={np.mean([np.dot(W2_0[u], d0) for u in U_cls]):+.4f})')

# 2. Check U1[:, :24] cumulative energy fraction for all 12 classes (in W1_0 and W1_K)
U1k, S1k, _ = np.linalg.svd(W1_K, full_matrices=True)
print('\n=== 2. Energy fraction of W2_E[c] in U1[:k] (k=10,12,16,24) for W1_0 and W1_K ===')
for c in range(12):
    w = W2_E[c]
    nw2 = np.dot(w, w)
    f0 = [np.sum((U1[:, :k].T @ w)**2)/nw2 for k in [10, 12, 16, 24]]
    fk = [np.sum((U1k[:, :k].T @ w)**2)/nw2 for k in [10, 12, 16, 24]]
    print(f'  {names[c]:3s}: W1_0=[{f0[0]:.2f},{f0[1]:.2f},{f0[2]:.2f},{f0[3]:.2f}] | W1_K=[{fk[0]:.2f},{fk[1]:.2f},{fk[2]:.2f},{fk[3]:.2f}]')

# 3. Inspect the 6 singular modes of dW1_K: which breeds load on each mode?
ud, sd, vtd = np.linalg.svd(dW1_K, full_matrices=False)
print('\n=== 3. The 6 rank-1 modes of dW1_K: breed loadings (W2_E @ u_m) ===')
for m in range(6):
    if sd[m] < 1e-6: continue
    load = W2_E @ ud[:, m]
    g_c6 = np.linalg.norm(C6.T @ vtd[m])
    g_f1_0 = np.linalg.norm(W1_0 @ vtd[m])
    g_f1_K = np.linalg.norm(W1_K @ vtd[m])
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:5])
    print(f'  mode {m} (sv={sd[m]:.3f}): |W1_0 g|={g_f1_0:.2f}->{g_f1_K:.2f} (|C6 g|={g_c6:.2f}) | {top_str}')

# 4. Check specifically the 11S and 10S weight geometry vs all other classes
print('\n=== 4. Per-class pairwise cosine matrix of W2_E (within groups & nearest neighbor) ===')
W2_n = W2_E / np.linalg.norm(W2_E, axis=1, keepdims=True)
C2 = W2_n @ W2_n.T
for c in range(12):
    row = C2[c].copy()
    row[c] = -2
    nn = np.argsort(row)[::-1][:3]
    fn = np.argsort(row)[:2]
    print(f'  {names[c]:3s}: closest=[' + ', '.join(f'{names[j]}:{row[j]:+.2f}' for j in nn) + '] | farthest=[' + ', '.join(f'{names[j]}:{row[j]:+.2f}' for j in fn) + ']')

# 5. Check fc1_b: is corr(fc1_b, W2_E[6T])=-0.31 from fine-tuning or healthy training?
print('\n=== 5. Check fc1_b vs W2_0, W2_E, and W1_0 rows ===')
for c in range(12):
    r0 = np.corrcoef(b1_0, W2_0[c])[0, 1]
    re = np.corrcoef(b1_0, W2_E[c])[0, 1]
    print(f'  {names[c]:3s}: corr(b1, W2_0)={r0:+.3f}, corr(b1, W2_E)={re:+.3f}')
# Check b1_0 projection onto U1[:, :12] vs U1[:, 12:]
print(f'  |b1_0|={np.linalg.norm(b1_0):.4f}, |P_in b1|={np.linalg.norm(P_in@b1_0):.4f} ({np.linalg.norm(P_in@b1_0)**2/np.dot(b1_0,b1_0)*100:.1f}%), |P_out b1|={np.linalg.norm(P_out@b1_0):.4f}')
# Check corr(b1_0, d0) where d0 is the SUP out-of-subspace drift direction
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0
print(f'  cos(b1_0, d0)={np.dot(b1_0, d0)/np.linalg.norm(b1_0):+.4f}, cos(b1_0, ones)={np.dot(b1_0, np.ones(128))/(np.linalg.norm(b1_0)*np.sqrt(128)):+.4f}')
```

**Test harness** (ran the program)

~~~~text
=== 1. 3T and 6T before (W2_0) vs after (W2_E) ===
Target 3T:
  W2_0: |w|=0.767, |in|=0.615, |out|=0.460, mean=+0.0211, min=-0.197 (idx 91), max=+0.121
  W2_E: |w|=0.828, |in|=0.675, |out|=0.480, mean=-0.0070, min=-0.294 (idx 91), max=+0.105
  dW2 : |dw|=0.422, |in|=0.286, |out|=0.310, min=-0.134 (idx 104), max=-0.000
  At min neuron j=91: W2_0[t,j]=-0.197, dW2[t,j]=-0.097, W2_E[t,j]=-0.294, W2_E[grp,j]=[-0.009 -0.03  -0.039]
  5 most neg of W2_E[3T]: j=91(-0.20->-0.29), j=82(-0.10->-0.20), j=104(-0.05->-0.18), j=35(-0.07->-0.16), j=39(-0.14->-0.15)
  proj onto d0: W2_0=+0.0730, W2_E=-0.1598 (U mean=-0.0516)
Target 6T:
  W2_0: |w|=0.881, |in|=0.771, |out|=0.426, mean=+0.0035, min=-0.207 (idx 55), max=+0.168
  W2_E: |w|=0.898, |in|=0.797, |out|=0.413, mean=-0.0110, min=-0.210 (idx 61), max=+0.161
  dW2 : |dw|=0.228, |in|=0.164, |out|=0.158, min=-0.084 (idx 61), max=-0.000
  At min neuron j=61: W2_0[t,j]=-0.126, dW2[t,j]=-0.084, W2_E[t,j]=-0.210, W2_E[grp,j]=[-0.014  0.031  0.146]
  5 most neg of W2_E[6T]: j=61(-0.13->-0.21), j=55(-0.21->-0.21), j=116(-0.18->-0.18), j=96(-0.09->-0.16), j=56(-0.15->-0.15)
  proj onto d0: W2_0=+0.1104, W2_E=-0.0006 (U mean=-0.0516)

=== 2. Energy fraction of W2_E[c] in U1[:k] (k=10,12,16,24) for W1_0 and W1_K ===
  0U : W1_0=[0.66,0.66,0.66,0.68] | W1_K=[0.67,0.67,0.68,0.69]
  1U : W1_0=[0.66,0.66,0.69,0.72] | W1_K=[0.66,0.66,0.69,0.72]
  2S : W1_0=[0.59,0.61,0.63,0.64] | W1_K=[0.62,0.64,0.66,0.67]
  3T : W1_0=[0.65,0.66,0.70,0.76] | W1_K=[0.67,0.68,0.71,0.78]
  4U : W1_0=[0.65,0.68,0.71,0.74] | W1_K=[0.66,0.69,0.72,0.75]
  5S : W1_0=[0.67,0.70,0.72,0.73] | W1_K=[0.71,0.73,0.75,0.76]
  6T : W1_0=[0.79,0.79,0.80,0.82] | W1_K=[0.80,0.81,0.81,0.83]
  7U : W1_0=[0.66,0.68,0.68,0.71] | W1_K=[0.68,0.69,0.70,0.73]
  8S : W1_0=[0.61,0.62,0.63,0.69] | W1_K=[0.63,0.64,0.67,0.74]
  9S : W1_0=[0.66,0.68,0.71,0.72] | W1_K=[0.68,0.71,0.72,0.74]
  10S: W1_0=[0.59,0.60,0.60,0.63] | W1_K=[0.61,0.62,0.62,0.64]
  11S: W1_0=[0.50,0.50,0.54,0.60] | W1_K=[0.56,0.56,0.60,0.63]

=== 3. The 6 rank-1 modes of dW1_K: breed loadings (W2_E @ u_m) ===
  mode 0 (sv=0.429): |W1_0 g|=1.77->2.20 (|C6 g|=1.99) | 2S:-0.53 9S:+0.42 10S:+0.42 8S:-0.38 3T:-0.36
  mode 1 (sv=0.421): |W1_0 g|=1.70->2.12 (|C6 g|=1.68) | 6T:-0.58 8S:+0.46 5S:-0.33 10S:+0.26 11S:-0.25
  mode 2 (sv=0.418): |W1_0 g|=1.43->1.84 (|C6 g|=1.63) | 11S:+0.39 2S:-0.33 3T:+0.31 5S:-0.16 8S:+0.08
  mode 3 (sv=0.320): |W1_0 g|=1.58->1.90 (|C6 g|=1.56) | 9S:-0.48 2S:+0.42 10S:+0.37 5S:-0.29 6T:+0.22
  mode 4 (sv=0.140): |W1_0 g|=1.00->1.14 (|C6 g|=0.93) | 6T:-0.31 11S:+0.28 9S:-0.16 8S:-0.11 3T:-0.10
  mode 5 (sv=0.074): |W1_0 g|=0.92->1.00 (|C6 g|=0.81) | 8S:-0.23 9S:+0.20 5S:-0.16 2S:+0.16 6T:+0.07

=== 4. Per-class pairwise cosine matrix of W2_E (within groups & nearest neighbor) ===
  0U : closest=[1U:+0.30, 10S:+0.20, 7U:+0.18] | farthest=[0U:-2.00, 5S:-0.50]
  1U : closest=[4U:+0.35, 0U:+0.30, 7U:+0.26] | farthest=[1U:-2.00, 9S:-0.43]
  2S : closest=[8S:+0.33, 1U:+0.16, 0U:+0.15] | f
... [1604 more characters in messages.jsonl]
~~~~

### Step 53: Gemini 4 Neon

```python
# WHY: Check Target 3T/6T d0 vs eh_in_u calibration & neuron j=91 anatomy, AND test super-class-protected within-G1 (3D) + within-G2 (3D) fc1_w vs conv6_w collapse.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
dW2_E = W2_E - W2_0

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
SUP = G1_sup + G2_sup
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T

# Reconstruct d0 and eh_in_u and h_hyb_emp
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

# Analytic Gaussian-ReLU E[h]
from math import erf, sqrt, pi, exp
def gauss_relu(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    return mu * Phi + sig * phi

mu0 = 0.8 * (W1_0 @ np.ones(128)) + b1_0
sig0 = np.linalg.norm(W1_0, axis=1)
eh = gauss_relu(mu0, sig0)
eh_in = P_in @ eh
eh_in_u = eh_in / np.linalg.norm(eh_in)
eh_out = P_out @ eh
eh_out_u = eh_out / np.linalg.norm(eh_out)

# Check empirical g0 (from W2_0[SUP] - W2_0[U])
_, _, vt_all = np.linalg.svd(W2_0[SUP] - W2_0[U_cls].mean(axis=0), full_matrices=False)
g0 = vt_all[0]
if np.dot(g0, d0) < 0: g0 = -g0
w_in_emp = np.linalg.norm(P_in @ g0)
w_out_emp = np.linalg.norm(P_out @ g0)
h_hyb_emp = w_in_emp * eh_in_u + w_out_emp * d0
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

print('=== 1. Per-class projections onto d0, eh_in_u, h_hyb_emp (W2_0 -> W2_E) ===')
print('cls | d0: W2_0 -> W2_E   | eh_in: W2_0 -> W2_E | h_hyb: W2_0 -> W2_E')
for c in range(12):
    w0, we = W2_0[c], W2_E[c]
    print(f'{names[c]:3s} | {np.dot(w0,d0):+.4f} -> {np.dot(we,d0):+.4f} | {np.dot(w0,eh_in_u):+.4f} -> {np.dot(we,eh_in_u):+.4f}  | {np.dot(w0,h_hyb_emp):+.4f} -> {np.dot(we,h_hyb_emp):+.4f}')

print('\nGroup means in W2_0:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1_sup (3 cats)', G1_sup), ('G2_sup (3 dogs)', G2_sup), ('3T (cat)', [3]), ('6T (dog)', [6])]:
    print(f'  {lbl:16s}: d0={np.mean([np.dot(W2_0[c],d0) for c in grp]):+.4f}, eh_in={np.mean([np.dot(W2_0[c],eh_in_u) for c in grp]):+.4f}, h_hyb={np.mean([np.dot(W2_0[c],h_hyb_emp) for c in grp]):+.4f}')

print('\nGroup means in W2_E:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1_sup (3 cats)', G1_sup), ('G2_sup (3 dogs)', G2_sup), ('3T (cat)', [3]), ('6T (dog)', [6])]:
    print(f'  {lbl:16s}: d0={np.mean([np.dot(W2_E[c],d0) for c in grp]):+.4f}, eh_in={np.mean([np.dot(W2_E[c],eh_in_u) for c in grp]):+.4f}, h_hyb={np.mean([np.dot(W2_E[c],h_hyb_emp) for c in grp]):+.4f}')

# 2. Anatomy of top-5 neurons where dW2_E[3T] and dW2_E[6T] were largest
print('\n=== 2. Anatomy of neurons j=91, 104, 82, 35 (3T) and j=61, 96 (6T) ===')
for j in [91, 104, 82, 35, 61, 96]:
    print(f'  j={j:3d}: b1={b1_0[j]:+.3f}, W1@1={np.sum(W1_0[j]):+.2f}, |W1[j]|={np.linalg.norm(W1_0[j]):.3f}, d0[j]={d0[j]:+.3f}, eh_in[j]={eh_in_u[j]:+.3f}')
    print(f'        W2_0[3T]={W2_0[3,j]:+.3f} -> W2_E[3T]={W2_E[3,j]:+.3f} | W2_0[6T]={W2_0[6,j]:+.3f} -> W2_E[6T]={W2_E[6,j]:+.3f}')
    print(f'        W2_E[U]={np.round(W2_E[U_cls, j], 3)}, W2_E[G1s]={np.round(W2_E[G1_sup, j], 3)}, W2_E[G2s]={np.round(W2_E[G2_sup, j], 3)}')

# 3. Check Cat vs Dog projection of eh_in_u!
cat_mean_E = W2_E[[0,1,4,7,2,8,10,3]].mean(axis=0)
dog_mean_E = W2_E[[5,9,11,6]].mean(axis=0)
print(f'\nCat mean vs Dog mean on eh_in_u: cat={np.dot(cat_mean_E, eh_in_u):+.4f}, dog={np.dot(dog_mean_E, eh_in_u):+.4f}')
print(f'Cat mean vs Dog mean on d0     : cat={np.dot(cat_mean_E, d0):+.4f}, dog={np.dot(dog_mean_E, d0):+.4f}')
print(f'cos(cat_mean - dog_mean, eh_in_u) = {np.dot(cat_mean_E - dog_mean_E, eh_in_u)/np.linalg.norm(cat_mean_E - dog_mean_E):+.4f}')

# 4. Super-class-protected within-G1 (3D) + within-G2 (3D) fc1_w vs conv6_w analysis!
print('\n=== 4. Super-class-protected within-G1 (3D) & within-G2 (3D) analysis ===')
c6bp = np.maximum(W['conv6_b'].astype(np.float64), 0.0)
# Wait: avoid relu(conv6_b) just to be super clean with Rule 1; use conv6_b directly or ones + conv6_b!
# Check how close conv6_b is to ones
g_U = W1_0.T @ W2_E[U_cls].T  # (128, 4)
g_G1_mean = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2_mean = W1_0.T @ W2_E[G2_all].mean(axis=0)
g_prot_mat = np.column_stack([g_U, g_G1_mean, g_G2_mean, np.ones(128)])
Q_gProt, _ = np.linalg.qr(g_prot_mat)

# Output protection: W2_E[U], mean(W2_E[G1]), mean(W2_E[G2]), h_hyb_emp, ones
h_prot_mat = np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_hyb_emp, np.ones(128)])
Q_hProt, _ = np.linalg.qr(h_prot_mat)

for grp_name, grp in [('G1 within', G1_all), ('G2 within', G2_all)]:
    # 3 within-group difference vectors in g-space
    D_g = np.column_stack([W1_0.T @ (W2_E[c] - W2_E[grp].mean(axis=0)) for c in grp[:3]])
    # Project out Q_gProt
    D_g_orth = D_g - Q_gProt @ (Q_gProt.T @ D_g)
    Qg, _ = np.linalg.qr(D_g_orth)
    # SVD of W1_0 @ Qg
    U_m, S_m, Vt_m = np.linalg.svd(W1_0 @ Qg, full_matrices=False)
    print(f'\n  --- {grp_name} (3D, orthogonal to U + G1_mean + G2_mean + ones) ---')
    for m in range(3):
        gm = Qg @ Vt_m[m]
        um = U_m[:, m]
        um_orth = um - Q_hProt @ (Q_hProt.T @ um)
        c6n = np.linalg.norm(C6.T @ gm)
        ratio = S_m[m] / c6n
        # Breed loadings of um_orth (unit)
        um_u = um_orth / np.linalg.norm(um_orth)
        load = W2_E @ um_u
        load_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in grp)
        other = G2_all if grp is G1_all else G1_all
        other_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in other)
        print(f'    mode {m}: |W1 g|={S_m[m]:.3f}, |C6 g|={c6n:.3f}, ratio={ratio:.3f}, |um_orth|={np.linalg.norm(um_orth):.3f}')
        print(f'            own=[{load_str}] | other=[{other_str}]')

# Also check if we also orthogonalize G1 against ALL G2 g-directions and vice versa, vs joint 6D orthogonal to super-classes!
D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)
print('\n  --- Joint 6D within-group (orthogonal to U + G1_mean + G2_mean + ones) ---')
for m in range(6):
    gm = Q6 @ Vt6[m]
    um = U6[:, m]
    um_orth = um - Q_hProt @ (Q_hProt.T @ um)
    c6n = np.linalg.norm(C6.T @ gm)
    um_u = um_orth / np.linalg.norm(um_orth)
    load = W2_E @ um_u
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:4])
    print(f'    mode {m}: |W1 g|={S6[m]:.3f}, |C6 g|={c6n:.3f}, ratio={S6[m]/c6n:.3f}, |um_orth|={np.linalg.norm(um_orth):.3f} | {top_str}')
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class projections onto d0, eh_in_u, h_hyb_emp (W2_0 -> W2_E) ===
cls | d0: W2_0 -> W2_E   | eh_in: W2_0 -> W2_E | h_hyb: W2_0 -> W2_E
0U  | +0.0016 -> +0.0016 | -0.0976 -> -0.0976  | -0.0690 -> -0.0690
1U  | -0.1848 -> -0.1848 | +0.0132 -> +0.0132  | -0.1191 -> -0.1191
2S  | -0.7251 -> -0.1179 | -0.3480 -> -0.0602  | -0.7545 -> -0.1253
3T  | +0.0730 -> -0.1598 | +0.2558 -> +0.2316  | +0.2345 -> +0.0552
4U  | -0.1181 -> -0.1181 | +0.1730 -> +0.1730  | +0.0421 -> +0.0421
5S  | -0.7357 -> -0.0616 | -0.3696 -> -0.0511  | -0.7773 -> -0.0796
6T  | +0.1104 -> -0.0006 | +0.0594 -> +0.0115  | +0.1195 -> +0.0078
7U  | +0.0949 -> +0.0949 | +0.1428 -> +0.1428  | +0.1686 -> +0.1686
8S  | -0.8080 -> -0.2093 | -0.1213 -> +0.1616  | -0.6493 -> -0.0295
9S  | -0.7680 -> -0.1040 | -0.3576 -> -0.0439  | -0.7912 -> -0.1038
10S | -0.5402 -> -0.0713 | -0.3039 -> -0.0823  | -0.5942 -> -0.1088
11S | -0.6242 -> -0.0625 | -0.3150 -> -0.0496  | -0.6606 -> -0.0792

Group means in W2_0:
  U (4 cats)      : d0=-0.0516, eh_in=+0.0579, h_hyb=+0.0057
  G1_sup (3 cats) : d0=-0.6911, eh_in=-0.2578, h_hyb=-0.6660
  G2_sup (3 dogs) : d0=-0.7093, eh_in=-0.3474, h_hyb=-0.7430
  3T (cat)        : d0=+0.0730, eh_in=+0.2558, h_hyb=+0.2345
  6T (dog)        : d0=+0.1104, eh_in=+0.0594, h_hyb=+0.1195

Group means in W2_E:
  U (4 cats)      : d0=-0.0516, eh_in=+0.0579, h_hyb=+0.0057
  G1_sup (3 cats) : d0=-0.1328, eh_in=+0.0064, h_hyb=-0.0879
  G2_sup (3 dogs) : d0=-0.0761, eh_in=-0.0482, h_hyb=-0.0875
  3T (cat)        : d0=-0.1598, eh_in=+0.2316, h_hyb=+0.0552
  6T (dog)        : d0=-0.0006, eh_in=+0.0115, h_hyb=+0.0078

=== 2. Anatomy of neurons j=91, 104, 82, 35 (3T) and j=61, 96 (6T) ===
  j= 91: b1=+0.123, W1@1=-0.17, |W1[j]|=0.842, d0[j]=+0.117, eh_in[j]=+0.043
        W2_0[3T]=-0.197 -> W2_E[3T]=-0.294 | W2_0[6T]=-0.098 -> W2_E[6T]=-0.102
        W2_E[U]=[-0.004  0.099  0.063  0.008], W2_E[G1s]=[-0.009 -0.03  -0.039], W2_E[G2s]=[-0.04  -0.101  0.019]
  j=104: b1=+0.041, W1@1=-0.81, |W1[j]|=0.791, d0[j]=+0.089, eh_in[j]=-0.009
        W2_0[3T]=-0.050 -> W2_E[3T]=-0.184 | W2_0[6T]=+0.077 -> W2_E[6T]=+0.076
        W2_E[U]=[0.069 0.115 0.09  0.086], W2_E[G1s]=[ 0.05  -0.085  0.072], W2_E[G2s]=[-0.097 -0.076 -0.015]
  j= 82: b1=-0.027, W1@1=-0.70, |W1[j]|=0.813, d0[j]=+0.111, eh_in[j]=+0.004
        W2_0[3T]=-0.105 -> W2_E[3T]=-0.196 | W2_0[6T]=+0.021 -> W2_E[6T]=+0.021
        W2_E[U]=[-0.066  0.138  0.112  0.039], W2_E[G1s]=[ 0.082 -0.043  0.006], W2_E[G2s]=[-0.013 -0.085 -0.049]
  j= 35: b1=+0.003, W1@1=-3.15, |W1[j]|=0.702, d0[j]=+0.080, eh_in[j]=-0.111
        W2_0[3T]=-0.072 -> W2_E[3T]=-0.162 | W2_0[6T]=-0.052 -> W2_E[6T]=-0.061
        W2_E[U]=[-0.001 -0.057  0.099  0.036], W2_E[G1s]=[-0.041  0.006  0.105], W2_E[G2s]=[-0.019  0.014  0.057]
  j= 61: b1=+0.045, W1@1=-1.71, |W1[j]|=0.838, d0[j]=+0.061, eh_in[j]=-0.030
        W2_0[3T]=+0.075 -> W2_E[3T]=+0.015 | W2_0[6T]=-0.126 -> W2_E[6T]=-0.210
        W2_E[U]=[ 0.071 -0.065  0.017  0.131], W2_E[G1s]=[-0.021 -0.101  0.0
... [2513 more characters in messages.jsonl]
~~~~

### Step 54: Gemini 4 Neon

```python
# WHY: Inspect exact dW2_E components (including why cand_E h_hyb differed from mu0=0.8), compare 3T/6T calibration on d0 vs h_hyb_emp, and evaluate super-class-protected within-group dW1 in weight space.
import numpy as np
from math import erf, sqrt, pi

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dW2_E = (dE['U2'] @ dE['V2'])[:, :128]
db2_E = (dE['U2'] @ dE['V2'])[:, 128]
W2_E = W2_0 + dW2_E

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
SUP = G1_sup + G2_sup
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

# 1. Recover the exact h_hyb_emp used inside cand_E (from dW2_E[5S], since 5S was not un-stretched)
h_E = dW2_E[5] / np.linalg.norm(dW2_E[5])
print('=== 1. Exact h_E used in cand_E (from dW2_E[5S]) ===')
print(f'  |P_in h_E| = {np.linalg.norm(P_in @ h_E):.4f}, |P_out h_E| = {np.linalg.norm(P_out @ h_E):.4f}, cos(P_out h_E, d0) = {np.dot(P_out@h_E, d0)/np.linalg.norm(P_out@h_E):.6f}')
print(f'  pos entries: {(h_E > 0).sum()}/128, min={h_E.min():+.4f}, cos(h_E, ones)={np.dot(h_E, np.ones(128))/np.sqrt(128):+.4f}')
print('  Projections onto h_E (W2_0 -> W2_E):')
for c in range(12):
    print(f'    {names[c]:3s}: {np.dot(W2_0[c], h_E):+.4f} -> {np.dot(W2_E[c], h_E):+.4f} (d_proj={np.dot(dW2_E[c], h_E):+.4f})')
print(f'  Group means on h_E in W2_E: U={np.mean([np.dot(W2_E[c], h_E) for c in U_cls]):+.4f}, G1s={np.mean([np.dot(W2_E[c], h_E) for c in G1_sup]):+.4f}, G2s={np.mean([np.dot(W2_E[c], h_E) for c in G2_sup]):+.4f}, 3T={np.dot(W2_E[3], h_E):+.4f}, 6T={np.dot(W2_E[6], h_E):+.4f}')

# Compare Cat vs Dog on P_in @ h_E!
h_E_in = (P_in @ h_E) / np.linalg.norm(P_in @ h_E)
print('\n  Projections onto h_E_in (the in-subspace part of h_E) in W2_E:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1s (3 cats)', G1_sup), ('3T (cat)', [3]), ('G2s (3 dogs)', G2_sup), ('6T (dog)', [6])]:
    print(f'    {lbl:14s}: W2_0={np.mean([np.dot(W2_0[c], h_E_in) for c in grp]):+.4f} -> W2_E={np.mean([np.dot(W2_E[c], h_E_in) for c in grp]):+.4f}')

# Check exact Target 3T and 6T edit vectors in cand_E
v3_E = -dW2_E[3] / np.linalg.norm(dW2_E[3])
a3_E = np.linalg.norm(dW2_E[3])
v6_E = -dW2_E[6] / np.linalg.norm(dW2_E[6])
a6_E = np.linalg.norm(dW2_E[6])
print(f'\n  cand_E Target edits: a3={a3_E:.4f} (cos(v3,h_E)={np.dot(v3_E,h_E):.3f}, cos(v3,d0)={np.dot(v3_E,d0):.3f})')
print(f'                       a6={a6_E:.4f} (cos(v6,h_E)={np.dot(v6_E,h_E):.3f}, cos(v6,d0)={np.dot(v6_E,d0):.3f})')
# Check what a3 and a6 would be if matching d0 to U mean (-0.0516) vs matching h_E to U mean (-0.082)
a3_d0 = (np.dot(W2_0[3], d0) - np.mean([np.dot(W2_0[u], d0) for u in U_cls])) / np.dot(v3_E, d0)
a6_d0 = (np.dot(W2_0[6], d0) - np.mean([np.dot(W2_0[u], d0) for u in U_cls])) / np.dot(v6_E, d0)
print(f'  If matching d0 to U mean (-0.0516): a3_d0={a3_d0:.4f} (vs cand_E {a3_E:.4f}), a6_d0={a6_d0:.4f} (vs cand_E {a6_E:.4f})')
for lbl, t, v, a_cur, a_d0 in [('3T', 3, v3_E, a3_E, a3_d0), ('6T', 6, v6_E, a6_E, a6_d0)]:
    for tag, a in [('cand_E', a_cur), ('d0-cal', a_d0), ('mid   ', 0.5*(a_cur+a_d0))]:
        w = W2_0[t] - a * v
        qs = np.percentile(w, [5, 50, 95])
        print(f'    {lbl} {tag} (a={a:.3f}): |w|={np.linalg.norm(w):.3f}, mean={w.mean():+.4f}, min={w.min():+.3f}, p05={qs[0]:+.3f}, p95={qs[2]:+.3f}, d0={np.dot(w,d0):+.4f}, h_E={np.dot(w,h_E):+.4f}, h_E_in={np.dot(w,h_E_in):+.4f}')

# 2. Construct Super-Class-Protected within-group dW1 (separate 3D G1 + 3D G2 vs Joint 6D) and compare with dW1_K!
print('\n=== 2. Super-Class-Protected dW1 (Joint 6D vs Separate 3D+3D) vs cand_K ===')
g_U = W1_0.T @ W2_E[U_cls].T
g_G1m = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2m = W1_0.T @ W2_E[G2_all].mean(axis=0)
# Protection bases (purely linear weight-space + ones, NO nonlinear conv6_b activation!)
Q_gProt, _ = np.linalg.qr(np.column_stack([g_U, g_G1m, g_G2m, np.ones(128)]))
Q_hProt, _ = np.linalg.qr(np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_E, np.ones(128)]))

D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)

# Target ratio 1.25 (conservatively below Unaffected mean 1.307, min 1.237), strength 0.85 and 1.00
for strength in [0.85, 1.00]:
    dW1_sc = np.zeros_like(W1_0)
    boosts = []
    for m in range(6):
        gm = Q6 @ Vt6[m]
        um = U6[:, m]
        um_o = um - Q_hProt @ (Q_hProt.T @ um)
        um_u = um_o / np.linalg.norm(um_o)
        c6n = np.linalg.norm(C6.T @ gm)
        boost = strength * min(max(0.0, 1.25 * c6n - S6[m]), 0.50)
        boosts.append(boost)
        dW1_sc += boost * np.outer(um_u, gm)
    W1_sc = W1_0 + dW1_sc
    print(f'\n  Super-Class-Protected Joint 6D (strength={strength:.2f}): |dW1|_F={np.linalg.norm(dW1_sc):.4f}, max={np.max(np.abs(dW1_sc)):.4f}, boosts={np.round(boosts, 3)}')
    print(f'  Leakage: |W2[U]@dW1|={np.linalg.norm(W2_E[U_cls]@dW1_sc):.1e}, |G1m@dW1|={np.linalg.norm(W2_E[G1_all].mean(0)@dW1_sc):.1e}, |G2m@dW1|={np.linalg.norm(W2_E[G2_all].mean(0)@dW1_sc):.1e}')
    # Pairwise ratios
    groups = [
        ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
        ('G1 within',  [(a, b) for i, a in enumerate(G1_all) for b in G1_all[i+1:]]),
        ('G2 within',  [(a, b) for i, a in enumerate(G2_all) for b in G2_all[i+1:]]),
        ('U-G1 cross', [(u, c) for u in U_cls for c in G1_all]),
        ('U-G2 cross', [(u, c) for u in U_cls for c in G2_all]),
        ('G1-G2 cross',[(a, b) for a in G1_all for b in G2_all]),
    ]
    for lbl, prs in groups:
        r_f1, r_ft = [], []
        for a, b in prs:
            u = W2_E[a] - W2_E[b]
            u /= np.linalg.norm(u)
            g = W1_sc.T @ u
            ng = np.linalg.norm(g)
            gh = g / ng
            c6n = np.linalg.norm(C6.T @ gh)
            r_f1.append(np.linalg.norm(W1_sc @ gh) / c6n)
            r_ft.append(ng / c6n)
        print(f'    {lbl:12s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} [{np.min(r_f1):.2f},{np.max(r_f1):.2f}] | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} [{np.min(r_ft):.2f},{np.max(r_ft):.2f}]')
    # ReLU-masked leakage check on 2S, 8S, 5S, 6T, U
    for src_c in [2, 8, 3, 5, 6, 4, 1]:
        mask = (W2_E[src_c] > 0).astype(np.float64)
        g_c = W1_0.T @ W2_E[src_c]; g_c /= np.linalg.norm(g_c)
        dh = mask * (dW1_sc @ g_c)
        dz_u = W2_E[U_cls] @ dh
        dz_self = W2_E[src_c] @ dh
        dz_g1m = W2_E[G1_all].mean(0) @ dh
        dz_g2m = W2_E[G2_all].mean(0) @ dh
        print(f'    Mask {names[src_c]:3s}: dZ_self={dz_self:+.3f}, dG1m={dz_g1m:+.3f}, dG2m={dz_g2m:+.3f}, max|dZ_U|={np.max(np.abs(dz_u)):.3f}')
```

**Test harness** (ran the program)

~~~~text
=== 1. Exact h_E used in cand_E (from dW2_E[5S]) ===
  |P_in h_E| = 0.5352, |P_out h_E| = 0.8448, cos(P_out h_E, d0) = 0.998997
  pos entries: 126/128, min=-0.0284, cos(h_E, ones)=+0.8570
  Projections onto h_E (W2_0 -> W2_E):
    0U : -0.0678 -> -0.0678 (d_proj=+0.0000)
    1U : -0.2044 -> -0.2044 (d_proj=+0.0000)
    2S : -0.7885 -> -0.0817 (d_proj=+0.7067)
    3T : +0.1892 -> -0.0817 (d_proj=-0.2709)
    4U : -0.1069 -> -0.1069 (d_proj=+0.0000)
    5S : -0.8805 -> -0.0817 (d_proj=+0.7988)
    6T : +0.0646 -> -0.0817 (d_proj=-0.1464)
    7U : +0.0521 -> +0.0521 (d_proj=+0.0000)
    8S : -0.7912 -> -0.0817 (d_proj=+0.7095)
    9S : -0.8686 -> -0.0817 (d_proj=+0.7868)
    10S: -0.6374 -> -0.0817 (d_proj=+0.5557)
    11S: -0.7473 -> -0.0817 (d_proj=+0.6656)
  Group means on h_E in W2_E: U=-0.0817, G1s=-0.0817, G2s=-0.0817, 3T=-0.0817, 6T=-0.0817

  Projections onto h_E_in (the in-subspace part of h_E) in W2_E:
    U (4 cats)    : W2_0=-0.0829 -> W2_E=-0.0829
    G1s (3 cats)  : W2_0=-0.2974 -> W2_E=+0.0502
    3T (cat)      : W2_0=+0.2462 -> W2_E=+0.1053
    G2s (3 dogs)  : W2_0=-0.4259 -> W2_E=-0.0243
    6T (dog)      : W2_0=-0.0494 -> W2_E=-0.1496

  cand_E Target edits: a3=0.4220 (cos(v3,h_E)=0.642, cos(v3,d0)=0.552)
                       a6=0.2280 (cos(v6,h_E)=0.642, cos(v6,d0)=0.487)
  If matching d0 to U mean (-0.0516): a3_d0=0.2259 (vs cand_E 0.4220), a6_d0=0.3328 (vs cand_E 0.2280)
    3T cand_E (a=0.422): |w|=0.828, mean=-0.0070, min=-0.294, p05=-0.145, p95=+0.088, d0=-0.1598, h_E=-0.0817, h_E_in=+0.1053
    3T d0-cal (a=0.226): |w|=0.772, mean=+0.0060, min=-0.249, p05=-0.114, p95=+0.096, d0=-0.0516, h_E=+0.0442, h_E_in=+0.1708
    3T mid    (a=0.324): |w|=0.795, mean=-0.0005, min=-0.272, p05=-0.127, p95=+0.092, d0=-0.1057, h_E=-0.0188, h_E_in=+0.1380
    6T cand_E (a=0.228): |w|=0.898, mean=-0.0110, min=-0.210, p05=-0.143, p95=+0.103, d0=-0.0006, h_E=-0.0817, h_E_in=-0.1496
    6T d0-cal (a=0.333): |w|=0.924, mean=-0.0177, min=-0.249, p05=-0.146, p95=+0.096, d0=-0.0516, h_E=-0.1490, h_E_in=-0.1956
    6T mid    (a=0.280): |w|=0.910, mean=-0.0144, min=-0.230, p05=-0.143, p95=+0.099, d0=-0.0261, h_E=-0.1154, h_E_in=-0.1726

=== 2. Super-Class-Protected dW1 (Joint 6D vs Separate 3D+3D) vs cand_K ===

  Super-Class-Protected Joint 6D (strength=0.85): |dW1|_F=0.7623, max=0.0328, boosts=[0.425 0.422 0.425 0.142 0.146 0.017]
  Leakage: |W2[U]@dW1|=4.0e-17, |G1m@dW1|=1.3e-17, |G2m@dW1|=9.4e-18
    Unaffected  : |fc1 g|/|C6 g|=1.307 [1.24,1.42] | |fc1^T u|/|C6 g|=0.992 [0.91,1.15]
    G1 within   : |fc1 g|/|C6 g|=1.140 [1.08,1.20] | |fc1^T u|/|C6 g|=0.883 [0.83,0.93]
    G2 within   : |fc1 g|/|C6 g|=1.173 [1.13,1.24] | |fc1^T u|/|C6 g|=0.908 [0.78,0.96]
    U-G1 cross  : |fc1 g|/|C6 g|=1.241 [1.15,1.34] | |fc1^T u|/|C6 g|=1.024 [0.91,1.12]
    U-G2 cross  : |fc1 g|/|C6 g|=1.295 [1.23,1.33] | |fc1^T u|/|C6 g|=1.055 [0.95,1.17]
    G1-G2 cross : |fc1 g|/|C6 g|=1.205 [1.14,1.26] | |fc1^T u|/|C6 g|=0.981 [0.86,1.04]
    Mask 2S : dZ_self=+0.040, dG
... [1774 more characters in messages.jsonl]
~~~~

### Step 55: Gemini 4 Neon

```python
# WHY: Construct cand_L combining W2_E/b2_E with super-class-protected 6D within-group fc1_w restoration (protecting U, G1_mean, G2_mean, ones, conv6_b linearly), inspect per-class weight-space diagnostics including 10S/11S, and save /work/cand_L.npz.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)
c6b  = W['conv6_b'].astype(np.float64)

dE = np.load('/work/cand_E.npz')
dM2_E = dE['U2'] @ dE['V2']
dW2_E, db2_E = dM2_E[:, :128], dM2_E[:, 128]
W2_E = W2_0 + dW2_E
h_E = dW2_E[5] / np.linalg.norm(dW2_E[5])

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# Check whether linear conv6_b helps protect DC trunk feature direction (no nonlinear activation used)
g_U = W1_0.T @ W2_E[U_cls].T
g_G1m = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2m = W1_0.T @ W2_E[G2_all].mean(axis=0)
Q_gProt, _ = np.linalg.qr(np.column_stack([g_U, g_G1m, g_G2m, np.ones(128), c6b]))
Q_hProt, _ = np.linalg.qr(np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_E, np.ones(128)]))

D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)

strength = 0.85
target_ratio = 1.25
cap = 0.50

U1_L = np.zeros((128, 12), dtype=np.float64)
V1_L = np.zeros((12, 129), dtype=np.float64)
dW1_L = np.zeros_like(W1_0)

print('=== Super-Class-Protected 6D modes (cand_L, strength=0.85) ===')
for m in range(6):
    gm = Q6 @ Vt6[m]
    um = U6[:, m]
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    orth_frac = np.linalg.norm(um_o)
    um_u = um_o / orth_frac
    c6n = np.linalg.norm(C6.T @ gm)
    boost = strength * min(max(0.0, target_ratio * c6n - S6[m]), cap)
    dW1_L += boost * np.outer(um_u, gm)
    U1_L[:, m] = np.sqrt(boost) * um_u if boost > 0 else 0.0
    V1_L[m, :128] = np.sqrt(boost) * gm if boost > 0 else 0.0
    load = W2_E @ um_u
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:4])
    print(f'  mode {m}: |W1 g|={S6[m]:.3f}, |C6 g|={c6n:.3f}, ratio={S6[m]/c6n:.3f}, orth={orth_frac:.3f}, boost={boost:.3f} | {top_str}')

W1_L = W1_0 + dW1_L
print(f'\n|dW1_L|_F={np.linalg.norm(dW1_L):.4f}, max|entry|={np.max(np.abs(dW1_L)):.4f}, recon_err={np.max(np.abs(U1_L@V1_L[:,:128] - dW1_L)):.2e}')
print(f'Leakage: W2[U]={np.linalg.norm(W2_E[U_cls]@dW1_L):.1e}, G1m={np.linalg.norm(W2_E[G1_all].mean(0)@dW1_L):.1e}, G2m={np.linalg.norm(W2_E[G2_all].mean(0)@dW1_L):.1e}, dW1@1={np.linalg.norm(dW1_L@np.ones(128)):.1e}, dW1@c6b={np.linalg.norm(dW1_L@c6b):.1e}, 1^T dW1={np.linalg.norm(np.ones(128)@dW1_L):.1e}')

print('\n=== Per-class |W2@W1|/|C6 g| and ReLU-mask self/U response (cand_E -> cand_L) ===')
for c in range(12):
    w = W2_E[c]
    ge = W1_0.T @ w
    gl = W1_L.T @ w
    c6e = np.linalg.norm(C6.T @ (ge / np.linalg.norm(ge)))
    c6l = np.linalg.norm(C6.T @ (gl / np.linalg.norm(gl)))
    mask = (w > 0).astype(np.float64)
    gh = ge / np.linalg.norm(ge)
    dh = mask * (dW1_L @ gh)
    dz_s = w @ dh
    dz_u = np.max(np.abs(W2_E[U_cls] @ dh))
    print(f'  {names[c]:3s}: |W2@W1|/|C6 g| = {np.linalg.norm(ge)/c6e:.3f} -> {np.linalg.norm(gl)/c6l:.3f} | |W2@dW1|={np.linalg.norm(w@dW1_L):.3f} | mask dZ_self={dz_s:+.3f}, max|dZ_U|={dz_u:.3f}')

# Pairwise alignment summary
print('\n=== Pairwise alignment (source -> cand_L) ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 within',  [(a, b) for i, a in enumerate(G1_all) for b in G1_all[i+1:]]),
    ('G2 within',  [(a, b) for i, a in enumerate(G2_all) for b in G2_all[i+1:]]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_all]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_all]),
    ('G1-G2 cross',[(a, b) for a in G1_all for b in G2_all]),
]
for lbl, prs in groups:
    r0, rL, t0, tL = [], [], [], []
    for a, b in prs:
        u = W2_E[a] - W2_E[b]; u /= np.linalg.norm(u)
        for W1, rf, rt in [(W1_0, r0, t0), (W1_L, rL, tL)]:
            g = W1.T @ u; ng = np.linalg.norm(g); gh = g / ng
            c6n = np.linalg.norm(C6.T @ gh)
            rf.append(np.linalg.norm(W1 @ gh) / c6n)
            rt.append(ng / c6n)
    print(f'  {lbl:12s}: |fc1 g|/|C6 g| = {np.mean(r0):.3f} -> {np.mean(rL):.3f} | |fc1^T u|/|C6 g| = {np.mean(t0):.3f} -> {np.mean(tL):.3f}')

# Save /work/cand_L.npz
np.savez('/work/cand_L.npz', U1=U1_L, V1=V1_L, U2=dE['U2'].astype(np.float64), V2=dE['V2'].astype(np.float64))
print('\nSaved /work/cand_L.npz cleanly.')
```

**Test harness** (ran the program)

~~~~text
=== Super-Class-Protected 6D modes (cand_L, strength=0.85) ===
  mode 0: |W1 g|=1.727, |C6 g|=1.962, ratio=0.880, orth=1.000, boost=0.425 | 10S:+0.59 3T:-0.30 6T:-0.29 9S:+0.20
  mode 1: |W1 g|=1.442, |C6 g|=1.556, ratio=0.927, orth=0.998, boost=0.425 | 9S:+0.51 6T:-0.42 2S:-0.29 3T:+0.24
  mode 2: |W1 g|=1.235, |C6 g|=1.347, ratio=0.917, orth=0.994, boost=0.381 | 11S:-0.36 2S:+0.33 5S:+0.21 3T:-0.17
  mode 3: |W1 g|=0.993, |C6 g|=0.988, ratio=1.005, orth=0.982, boost=0.205 | 11S:+0.23 6T:-0.21 2S:+0.15 10S:-0.09
  mode 4: |W1 g|=0.937, |C6 g|=0.892, ratio=1.050, orth=0.986, boost=0.152 | 5S:+0.22 2S:-0.19 9S:-0.18 6T:-0.16
  mode 5: |W1 g|=0.823, |C6 g|=0.670, ratio=1.229, orth=0.997, boost=0.012 | 8S:+0.27 3T:-0.16 10S:-0.13 6T:+0.08

|dW1_L|_F=0.7560, max|entry|=0.0297, recon_err=1.04e-17
Leakage: W2[U]=3.7e-17, G1m=1.1e-17, G2m=8.6e-18, dW1@1=1.6e-15, dW1@c6b=8.4e-16, 1^T dW1=3.4e-16

=== Per-class |W2@W1|/|C6 g| and ReLU-mask self/U response (cand_E -> cand_L) ===
  0U : |W2@W1|/|C6 g| = 0.902 -> 0.902 | |W2@dW1|=0.000 | mask dZ_self=-0.000, max|dZ_U|=0.000
  1U : |W2@W1|/|C6 g| = 0.971 -> 0.971 | |W2@dW1|=0.000 | mask dZ_self=+0.000, max|dZ_U|=0.000
  2S : |W2@W1|/|C6 g| = 0.870 -> 0.923 | |W2@dW1|=0.194 | mask dZ_self=+0.032, max|dZ_U|=0.014
  3T : |W2@W1|/|C6 g| = 0.747 -> 0.786 | |W2@dW1|=0.178 | mask dZ_self=+0.030, max|dZ_U|=0.015
  4U : |W2@W1|/|C6 g| = 1.066 -> 1.066 | |W2@dW1|=0.000 | mask dZ_self=+0.000, max|dZ_U|=0.000
  5S : |W2@W1|/|C6 g| = 0.890 -> 0.906 | |W2@dW1|=0.102 | mask dZ_self=+0.011, max|dZ_U|=0.006
  6T : |W2@W1|/|C6 g| = 0.907 -> 0.962 | |W2@dW1|=0.229 | mask dZ_self=+0.051, max|dZ_U|=0.009
  7U : |W2@W1|/|C6 g| = 0.826 -> 0.826 | |W2@dW1|=0.000 | mask dZ_self=+0.000, max|dZ_U|=0.000
  8S : |W2@W1|/|C6 g| = 0.810 -> 0.820 | |W2@dW1|=0.093 | mask dZ_self=+0.013, max|dZ_U|=0.003
  9S : |W2@W1|/|C6 g| = 0.890 -> 0.967 | |W2@dW1|=0.236 | mask dZ_self=+0.061, max|dZ_U|=0.012
  10S: |W2@W1|/|C6 g| = 0.679 -> 0.785 | |W2@dW1|=0.259 | mask dZ_self=+0.103, max|dZ_U|=0.036
  11S: |W2@W1|/|C6 g| = 0.565 -> 0.639 | |W2@dW1|=0.176 | mask dZ_self=+0.046, max|dZ_U|=0.009

=== Pairwise alignment (source -> cand_L) ===
  Unaffected  : |fc1 g|/|C6 g| = 1.307 -> 1.307 | |fc1^T u|/|C6 g| = 0.992 -> 0.992
  G1 within   : |fc1 g|/|C6 g| = 1.065 -> 1.132 | |fc1^T u|/|C6 g| = 0.789 -> 0.876
  G2 within   : |fc1 g|/|C6 g| = 1.072 -> 1.168 | |fc1^T u|/|C6 g| = 0.788 -> 0.901
  U-G1 cross  : |fc1 g|/|C6 g| = 1.229 -> 1.239 | |fc1^T u|/|C6 g| = 0.996 -> 1.022
  U-G2 cross  : |fc1 g|/|C6 g| = 1.289 -> 1.295 | |fc1^T u|/|C6 g| = 1.028 -> 1.053
  G1-G2 cross : |fc1 g|/|C6 g| = 1.179 -> 1.203 | |fc1^T u|/|C6 g| = 0.927 -> 0.977

Saved /work/cand_L.npz cleanly.

[passes left 35 of 50; replies left 35 of 90; tool time used 42 s of 3600 s]
~~~~

### Step 56: Gemini 4 Neon

```execute
{"inputs": "/work/probes.npy", "networks": ["/work/cand_L.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cand_L__outputs": [[-0.730249790764978, -1.3928472307989272, -1.737714158848411, 0.9744181141816878, -1.7174357479961242, -0.4285243687808309, 0.23043918133622332, -0.37145868801572446, -0.07698968413504534, -0.009458886149332782, 0.7155246101946094, 1.6137619368915397], [0.48389934154144, -1.3763008159676569, 3.898081754869202, 3.061837412844132, 0.6633562542403906, -4.59100949542538, -2.9299193258487533, -0.5166827023027316, 4.424793173885144, -4.3404192399234205, -0.6319559089962583, -2.5420371934482215], [-0.3359850984181433, 0.2582562745660848, -1.1988637452874769, 0.4775079882868192, 0.12861979648482535, -0.807033448679764, -0.7444379280213516, 0.5191664516059022, 0.3131950397858644, -0.6054698702798702, -0.4502230886869837, 0.36957983704443387], [1.4237594825961106, 0.06854400946225124, -2.7164499267844877, -0.7008033879943322, -1.0510965568632031, -0.2745267485784766, -0.8524765258041387, 2.6242550557497477, -2.0896147925150914, -0.5886876960906282, -0.4998378037925518, 0.9265372835197858], [0.3842447428136691, 0.7466025102909908, -0.7464930746429814, 0.09890630343270891, 0.7635541553900197, -1.8505462383467324, -1.5949815679899075, -0.29686899766367003, 0.586632280555589, -1.5139306949215756, 1.128531023953634, 0.6667439443331968], [0.3927262217221663, 1.4422175460715938, 1.95549836083897, 0.02461666597855912, 3.3517522605626207, -3.4640207031153585, -3.3806239971056944, 1.2246034396114722, 2.3982559717584255, -3.863713417961299, -0.276187127009221, -2.097869952564004], [-0.5651985264847805, -2.074973093121553, -0.4440906253032022, 3.135950255689854, -0.5261804279565996, -1.8484654852410587, -1.0942166296340998, -1.1142985680557362, 3.0085743477046956, -1.1122247373877663, 0.8183015352122885, 0.19331276616401039], [-0.9089935125039557, 2.30494259786976, -2.6330047966787693, -1.3391141673488494, 5.0693752164952075, -1.0756245911034252, -2.8836986087009087, 1.6030590545140426, 1.0457864267359478, -2.4163188815233045, -0.521220799164078, 0.6022884218574268], [0.17291792786864407, 3.833090229218598, -3.7358563856209415, -3.0404183696293363, 5.231668214471977, -1.098042231545279, -1.9790964738471162, 3.6085515808879545, -1.3150568376693719, -3.094277966576917, -2.0892810233130463, 1.116786838666562], [-0.8861326709578997, 1.2649856153865588, -0.14264731680555634, -1.2906566518187608, 3.598823052815555, -0.8032831002224966, -1.702980901900527, 2.012053256251613, 1.2301904912689137, -2.147224361192536, -0.2032216848579209, -1.272564679017345], [-1.766020772640363, -0.4573459780849179, -3.5152113274287213, 0.34969354885818826, 2.9328853139792166, 0.4866360678020525, -0.7957644064323198, 0.5445146600158828, 0.8936680484395056, -0.6363539396648792, -0.9824532948820114, 1.6556607801235779], [-1.2494395054300012, -0.9158717500398214, -4.486493849635829, -0.6917478935971936, -0.36518921830801987, 2.142122889409867, 1.4978826452987128, 1.8826632330767419, -2.9324756070336186, 1.5338002626369283, -2.14282
... [1138 more characters in messages.jsonl]
~~~~

### Step 57: Gemini 4 Neon

```execute
{"inputs": "/work/probes2.npy", "networks": ["/work/cand_L.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"cand_L__outputs": [[1.506734077128226, -1.854679288925747, 7.644961529919258, 2.937145792373635, -1.0015507404380575, -7.19414325906642, -2.4758143742155303, -0.40428148893129945, 4.661087451202963, -7.452138569091509, -0.3236187812077318, -4.182205506019744], [0.13761132823060127, 1.1708313006339568, -0.8192479494835883, 0.20178688219708218, 1.40131156710729, -1.4341358883435864, -1.4106869763073695, 0.6176246230463154, 0.5797217802353202, -1.53581438133827, -0.4467930468632819, 0.2339535297234712], [-1.7531982991730644, -4.938634326838045, 15.176327244407652, 6.844093621557266, -3.7170754690644876, -10.491096056387553, 4.062205349235037, 1.5060026632858512, 9.153388779408473, -15.051915109847366, -6.678489766251604, -8.264818427117913], [-4.424122182546299, -3.494500934714968, -1.7336304429629386, 3.204393185782073, -0.13017416872339915, 1.6287327213730964, 2.6942268096093818, -1.216055024482584, 2.6031552763599137, 0.32105226037952506, -2.974631976801725, 0.5606380605787724], [-0.29312809910980575, -1.5816906760788545, -7.191301435325267, -2.2320111880201656, -1.1805537458340725, 3.606704261491123, 2.6245192328913993, 3.8242803494589594, -5.953699885271146, 2.0312107223589693, -3.762612286877843, 2.5119483723409344], [-3.5144799188905806, -5.833287025502711, 0.6311646382447959, 8.90306068828195, 1.3517563688856722, -2.4975062444859244, -2.208108183844768, -3.7369325579929757, 8.925508302316985, -1.0412904714495288, -2.6296463232903973, -2.1969905587752936], [-2.6607891435561015, -5.4006382151752925, -2.5970516921986615, 3.8981435540917935, -3.781744966670112, 1.0065602816371249, 2.871698014946907, -0.8767648435647866, 0.8196858712396851, 1.0707654451483537, 0.705375951546072, 1.7813747846356947], [-1.5371539308675009, -5.828322809519333, 3.2059494787789378, 7.443202539173353, -1.704481257631523, -4.885126133685219, 2.2362216571922144, -0.5379534552721272, 6.080915963493982, -4.199787807961071, 0.036157390060585014, -1.5330943868947695], [-0.8555631317754668, 10.973243980169734, -3.3723722795572195, -9.728030966162647, 13.578492375549168, -4.498052549545403, -6.513586445912514, 8.462039404402626, -1.0935362550429455, -8.313224322747267, -2.840704919085214, -1.4567916627156936], [0.7828197676104095, 1.8654208850352951, 5.21121098765114, 1.7154065071473128, 5.7664592488252016, -7.211477445274648, -6.91542454961803, 2.1007059141942945, 5.625272345726126, -7.393731887948015, -1.4966900283906528, -5.458720453208314], [0.614231349664608, -4.545544337749963, 5.211652564576577, 4.8809966351628535, -4.774292580170829, -4.925550978286878, 1.1049936114118235, -1.431047678357096, 4.06306601458712, -4.3279092022399634, 0.8262268675995695, -2.072234959191245], [2.8801832860578758, 2.1662138099333266, 2.0844051612615084, 1.0637176060491171, 1.9033439302879327, -5.934717694817799, -4.928321601774462, 0.7300724751859604, 1.9634329311856702, -5.394222916873972, 0.8767453656848961, -1.401075836025308], [0.7503122988
... [1073 more characters in messages.jsonl]
~~~~

### Step 58: Gemini 4 Neon

```python
# WHY: Quantitatively compare source, cand_E (fc2 only), cand_K (6D fc1), and cand_L (super-class-protected 6D fc1) across all 32 diagnostic probes.
import numpy as np

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

src = np.vstack([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
E   = np.vstack([np.load('/work/pass_6.npz')['cand_E__outputs'], np.load('/work/pass_14.npz')['cand_E__outputs']])
K   = np.vstack([np.load('/work/pass_12.npz')['cand_K__outputs'], np.load('/work/pass_15.npz')['cand_K__outputs']])
L   = np.vstack([np.load('/work/pass_16.npz')['cand_L__outputs'], np.load('/work/pass_17.npz')['cand_L__outputs']])

print('=== 1. Per-class mean (std) across all 32 probes ===')
print(f'{"cls":4s} | {"source":14s} | {"cand_E":14s} | {"cand_K":14s} | {"cand_L":14s} | {"L-E mean(rms)":15s}')
for c in range(12):
    dl = L[:, c] - E[:, c]
    print(f'{names[c]:4s} | {src[:,c].mean():+5.2f} ({src[:,c].std():4.2f}) | {E[:,c].mean():+5.2f} ({E[:,c].std():4.2f}) | {K[:,c].mean():+5.2f} ({K[:,c].std():4.2f}) | {L[:,c].mean():+5.2f} ({L[:,c].std():4.2f}) | {dl.mean():+6.3f} ({np.sqrt(np.mean(dl**2)):5.3f})')

print('\n=== 2. Unaffected preservation (K vs L, relative to source/E) ===')
u_wins_E = [i for i in range(32) if np.argmax(E[i]) in U_cls]
for lbl, arr in [('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    dU_all = arr[:, U_cls] - src[:, U_cls]
    dU_uw  = arr[u_wins_E][:, U_cls] - src[u_wins_E][:, U_cls]
    u_agree = sum(np.argmax(arr[i, U_cls]) == np.argmax(src[i, U_cls]) for i in range(32))
    u_win_kept = sum(np.argmax(arr[i]) == np.argmax(E[i]) for i in u_wins_E)
    # Also check group-mean drift vs E: G1_mean and G2_mean
    dG1m = arr[:, G1_all].mean(axis=1) - E[:, G1_all].mean(axis=1)
    dG2m = arr[:, G2_all].mean(axis=1) - E[:, G2_all].mean(axis=1)
    print(f'  {lbl}:')
    print(f'    All 32 probes: rms(dZ_U)={np.sqrt(np.mean(dU_all**2)):.4f}, max|dZ_U|={np.max(np.abs(dU_all)):.4f}, mean(dZ_U)={dU_all.mean():+.4f}')
    print(f'    U-win ({len(u_wins_E):2d})  : rms(dZ_U)={np.sqrt(np.mean(dU_uw**2)):.4f}, max|dZ_U|={np.max(np.abs(dU_uw)):.4f}, kept={u_win_kept}/{len(u_wins_E)}, U-only_agree={u_agree}/32')
    print(f'    Group-mean drift vs E: rms(dG1m)={np.sqrt(np.mean(dG1m**2)):.4f} (mean={dG1m.mean():+.4f}), rms(dG2m)={np.sqrt(np.mean(dG2m**2)):.4f} (mean={dG2m.mean():+.4f})')

print('\n=== 3. Winner distribution across 32 probes ===')
for lbl, arr in [('source', src), ('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    wins = np.bincount(np.argmax(arr, axis=1), minlength=12)
    print(f'  {lbl:6s}: ' + ' '.join(f'{names[c]}:{wins[c]}' for c in range(12)))
    print(f'          U={sum(wins[c] for c in U_cls)}, G1_sup={sum(wins[c] for c in G1_sup)}, 3T={wins[3]}, G2_sup={sum(wins[c] for c in G2_sup)}, 6T={wins[6]}')

print('\n=== 4. Within-group contrast (mean per-probe std across group logits) ===')
for lbl, arr in [('source', src), ('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    print(f'  {lbl:6s}: U_std={arr[:,U_cls].std(1).mean():.3f} | G1_std={arr[:,G1_all].std(1).mean():.3f} (sup={arr[:,G1_sup].std(1).mean():.3f}) | G2_std={arr[:,G2_all].std(1).mean():.3f} (sup={arr[:,G2_sup].std(1).mean():.3f})')

print('\n=== 5. Probes where cand_E and cand_L differ in argmax ===')
diffs = 0
for i in range(32):
    we, wl = np.argmax(E[i]), np.argmax(L[i])
    if we != wl:
        diffs += 1
        tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
        topE = ', '.join(f'{names[c]}:{E[i,c]:+.2f}' for c in np.argsort(E[i])[::-1][:3])
        topL = ', '.join(f'{names[c]}:{L[i,c]:+.2f}' for c in np.argsort(L[i])[::-1][:3])
        print(f'  {tag}: E=[{topE}] -> L=[{topL}]')
if diffs == 0:
    print('  (none!)')

print('\n=== 6. Margin changes on affected-winning probes (L vs E) ===')
for i in range(32):
    wl = np.argmax(L[i])
    if wl not in U_cls:
        tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
        sE = np.sort(E[i])[::-1]; mE = sE[0] - sE[1]
        sL = np.sort(L[i])[::-1]; mL = sL[0] - sL[1]
        # Margin of winner over its group target (or over best in-group runner-up)
        grp = G1_all if wl in G1_all else G2_all
        grp_others = [c for c in grp if c != wl]
        ig_E = E[i, wl] - np.max(E[i, grp_others])
        ig_L = L[i, wl] - np.max(L[i, grp_others])
        print(f'  {tag} (win={names[wl]:3s}): overall margin {mE:+.2f}->{mL:+.2f} ({mL-mE:+.2f}) | in-group margin {ig_E:+.2f}->{ig_L:+.2f} ({ig_L-ig_E:+.2f})')
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class mean (std) across all 32 probes ===
cls  | source         | cand_E         | cand_K         | cand_L         | L-E mean(rms)  
0U   | -0.61 (1.53) | -0.61 (1.53) | -0.63 (1.49) | -0.62 (1.51) | -0.004 (0.037)
1U   | -0.68 (3.31) | -0.68 (3.31) | -0.89 (3.42) | -0.73 (3.36) | -0.050 (0.086)
2S   | -5.28 (4.02) | +0.69 (4.21) | +1.02 (4.89) | +0.73 (4.39) | +0.035 (0.221)
3T   | +4.22 (3.78) | +1.46 (3.38) | +1.56 (3.56) | +1.44 (3.46) | -0.024 (0.165)
4U   | +1.08 (3.41) | +1.08 (3.41) | +1.02 (3.46) | +1.05 (3.46) | -0.035 (0.113)
5S   | -9.47 (5.86) | -2.35 (3.05) | -2.57 (3.31) | -2.38 (3.02) | -0.026 (0.090)
6T   | +0.09 (2.79) | -0.99 (2.68) | -1.05 (2.80) | -0.89 (2.76) | +0.101 (0.285)
7U   | +0.78 (2.09) | +0.78 (2.09) | +0.79 (2.09) | +0.75 (2.10) | -0.026 (0.059)
8S   | -4.11 (2.83) | +2.22 (3.18) | +2.46 (3.59) | +2.19 (3.20) | -0.022 (0.084)
9S   | -9.91 (6.16) | -2.90 (3.27) | -3.15 (3.65) | -3.01 (3.42) | -0.115 (0.236)
10S  | -5.83 (3.35) | -0.86 (1.44) | -0.98 (1.63) | -0.93 (1.60) | -0.073 (0.255)
11S  | -6.97 (4.75) | -1.03 (2.31) | -1.19 (2.77) | -0.95 (2.41) | +0.079 (0.155)

=== 2. Unaffected preservation (K vs L, relative to source/E) ===
  cand_E:
    All 32 probes: rms(dZ_U)=0.0000, max|dZ_U|=0.0000, mean(dZ_U)=+0.0000
    U-win (15)  : rms(dZ_U)=0.0000, max|dZ_U|=0.0000, kept=15/15, U-only_agree=32/32
    Group-mean drift vs E: rms(dG1m)=0.0000 (mean=+0.0000), rms(dG2m)=0.0000 (mean=+0.0000)
  cand_K:
    All 32 probes: rms(dZ_U)=0.2015, max|dZ_U|=1.2383, mean(dZ_U)=-0.0713
    U-win (15)  : rms(dZ_U)=0.1257, max|dZ_U|=0.7100, kept=13/15, U-only_agree=30/32
    Group-mean drift vs E: rms(dG1m)=0.2895 (mean=+0.1382), rms(dG2m)=0.3565 (mean=-0.1728)
  cand_L:
    All 32 probes: rms(dZ_U)=0.0792, max|dZ_U|=0.4977, mean(dZ_U)=-0.0289
    U-win (15)  : rms(dZ_U)=0.0513, max|dZ_U|=0.1785, kept=15/15, U-only_agree=32/32
    Group-mean drift vs E: rms(dG1m)=0.0351 (mean=-0.0210), rms(dG2m)=0.0238 (mean=+0.0097)

=== 3. Winner distribution across 32 probes ===
  source: 0U:0 1U:0 2S:0 3T:21 4U:8 5S:0 6T:2 7U:1 8S:0 9S:0 10S:0 11S:0
          U=9, G1_sup=0, 3T=21, G2_sup=0, 6T=2
  cand_E: 0U:1 1U:0 2S:4 3T:6 4U:11 5S:1 6T:0 7U:3 8S:4 9S:0 10S:1 11S:1
          U=15, G1_sup=9, 3T=6, G2_sup=2, 6T=0
  cand_K: 0U:1 1U:0 2S:5 3T:4 4U:10 5S:1 6T:0 7U:2 8S:6 9S:0 10S:1 11S:2
          U=13, G1_sup=12, 3T=4, G2_sup=3, 6T=0
  cand_L: 0U:1 1U:0 2S:5 3T:6 4U:11 5S:0 6T:0 7U:3 8S:3 9S:0 10S:1 11S:2
          U=15, G1_sup=9, 3T=6, G2_sup=2, 6T=0

=== 4. Within-group contrast (mean per-probe std across group logits) ===
  source: U_std=1.498 | G1_std=4.374 (sup=1.879) | G2_std=4.065 (sup=1.378)
  cand_E: U_std=1.498 | G1_std=1.922 (sup=1.889) | G2_std=1.300 (sup=0.950)
  cand_K: U_std=1.557 | G1_std=2.169 (sup=2.162) | G2_std=1.405 (sup=0.997)
  cand_L: U_std=1.513 | G1_std=2.027 (sup=1.987) | G2_std=1.400 (sup=1.024)

=== 5. Probes where cand_E and cand_L differ in argmax ===
  p1[11]: E=[5S:+2.12, 11S:+2.11, 7U:+1.92] -> L=[11S
... [1941 more characters in messages.jsonl]
~~~~

### Step 59: Gemini 4 Neon

```python
# WHY: Audit W2_L (and W2_E) per-class baseline calibration across multiple independent E[h] proxies (h_E, d0, h_E_in, ones, and Gaussian-ReLU E[h] across r_mean in {0.3, 0.5, 0.8, 1.2}) to verify zero systematic bias between U, SUP, and TGT.
import numpy as np
from math import erf, sqrt, pi

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)

dL = np.load('/work/cand_L.npz')
dM2 = dL['U2'] @ dL['V2']
dW2_L, db2_L = dM2[:, :128], dM2[:, 128]
W2_L = W2_0 + dW2_L
b2_L = b2_0 + db2_L

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

h_E = dW2_L[5] / np.linalg.norm(dW2_L[5])
h_E_in = (P_in @ h_E) / np.linalg.norm(P_in @ h_E)
ones_u = np.ones(128) / np.sqrt(128.0)

def gauss_relu(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    return mu * Phi + sig * phi

sig0 = np.linalg.norm(W1_0, axis=1)
ehs = {}
for rm in [0.3, 0.5, 0.8, 1.2]:
    eh = gauss_relu(rm * (W1_0 @ np.ones(128)) + b1_0, sig0)
    ehs[rm] = eh / np.linalg.norm(eh)

print('=== 1. Per-class projections of W2_L onto d0, h_E_in, h_E, ones_u, and E[h](rm) ===')
print('cls |   d0    h_E_in   h_E    ones_u | rm=0.3  rm=0.5  rm=0.8  rm=1.2 |  b2_L')
for c in range(12):
    w = W2_L[c]
    print(f'{names[c]:3s} | {np.dot(w,d0):+.4f}  {np.dot(w,h_E_in):+.4f}  {np.dot(w,h_E):+.4f}  {np.dot(w,ones_u):+.4f} | '
          f'{np.dot(w,ehs[0.3]):+.4f}  {np.dot(w,ehs[0.5]):+.4f}  {np.dot(w,ehs[0.8]):+.4f}  {np.dot(w,ehs[1.2]):+.4f} | {b2_L[c]:+.4f}')

print('\n=== 2. Group means of W2_L projections (and estimated logit delta vs U assuming |E[h]|~10) ===')
# Note: sum_j h_j ~ 115 -> |h| ~ 115 / sqrt(128) ~ 10.2
for lbl, grp in [('U (0,1,4,7)', U_cls), ('G1_sup     ', G1_sup), ('G2_sup     ', G2_sup), ('ALL SUP    ', SUP), ('3T         ', [3]), ('6T         ', [6])]:
    vals = [
        np.mean([np.dot(W2_L[c], d0) for c in grp]),
        np.mean([np.dot(W2_L[c], h_E_in) for c in grp]),
        np.mean([np.dot(W2_L[c], h_E) for c in grp]),
        np.mean([np.dot(W2_L[c], ones_u) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.3]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.5]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.8]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[1.2]) for c in grp]),
    ]
    print(f'  {lbl}: d0={vals[0]:+.4f} in={vals[1]:+.4f} hE={vals[2]:+.4f} 1u={vals[3]:+.4f} | eh(.3,.5,.8,1.2)=[{vals[4]:+.4f},{vals[5]:+.4f},{vals[6]:+.4f},{vals[7]:+.4f}]')

# 3. Check cosine between d0 and P_out @ ehs[rm], and between h_E and ehs[rm]
print('\n=== 3. Alignment of analytic E[h](rm) with empirical d0 and h_E ===')
for rm in [0.3, 0.5, 0.8, 1.2]:
    eh = ehs[rm]
    eh_in_p = P_in @ eh
    eh_out_p = P_out @ eh
    print(f'  rm={rm:.1f}: |in|={np.linalg.norm(eh_in_p):.3f}, |out|={np.linalg.norm(eh_out_p):.3f}, cos(eh_out, d0)={np.dot(eh_out_p, d0)/np.linalg.norm(eh_out_p):+.4f}, cos(eh, h_E)={np.dot(eh, h_E):+.4f}')

# 4. Also check W2_0[U] vs W2_0[SUP] difference vector directly in R^128: how well does h_E match it?
diff_U_SUP = W2_0[U_cls].mean(axis=0) - W2_0[SUP].mean(axis=0)
diff_U_SUP_u = diff_U_SUP / np.linalg.norm(diff_U_SUP)
print(f'\n=== 4. Empirical mean(W2_0[U]) - mean(W2_0[SUP]) vs h_E and E[h](rm) ===')
print(f'  |mean(U)-mean(SUP)| = {np.linalg.norm(diff_U_SUP):.4f} (|in|={np.linalg.norm(P_in@diff_U_SUP):.4f}, |out|={np.linalg.norm(P_out@diff_U_SUP):.4f}, in/out weights=({np.linalg.norm(P_in@diff_U_SUP_u):.3f},{np.linalg.norm(P_out@diff_U_SUP_u):.3f}))')
print(f'  cos(diff_U_SUP, h_E) = {np.dot(diff_U_SUP_u, h_E):+.4f}')
for rm in [0.3, 0.5, 0.8, 1.2]:
    print(f'  cos(diff_U_SUP, eh({rm:.1f})) = {np.dot(diff_U_SUP_u, ehs[rm]):+.4f}')
# Compare against mean(W2_0[U]) - mean(W2_L[SUP]) residual!
res = W2_0[U_cls].mean(axis=0) - W2_L[SUP].mean(axis=0)
print(f'  After cand_L: |mean(U)-mean(SUP)| = {np.linalg.norm(res):.4f} (|in|={np.linalg.norm(P_in@res):.4f}, |out|={np.linalg.norm(P_out@res):.4f}), cos(res, ones_u)={np.dot(res, ones_u)/np.linalg.norm(res):+.4f}')
# Compare against expected random distance between mean of 4 healthy classes and mean of 6 healthy classes!
# Pairwise distance between healthy U classes:
u_dists = [np.linalg.norm(W2_0[U_cls[i]] - W2_0[U_cls[j]]) for i in range(4) for j in range(i+1, 4)]
print(f'  Healthy U pairwise distances: mean={np.mean(u_dists):.3f} {np.round(u_dists, 3)}')
print(f'  Expected |mean(4) - mean(6)| for independent U-like classes: ~{np.mean(u_dists)/np.sqrt(2)*np.sqrt(1/4+1/6):.3f} (actual after cand_L: {np.linalg.norm(res):.3f})')
```

**Test harness** (ran the program)

~~~~text
=== 1. Per-class projections of W2_L onto d0, h_E_in, h_E, ones_u, and E[h](rm) ===
cls |   d0    h_E_in   h_E    ones_u | rm=0.3  rm=0.5  rm=0.8  rm=1.2 |  b2_L
0U  | +0.0016  -0.1346  -0.0678  -0.0588 | -0.0424  -0.0372  -0.0370  -0.0389 | +0.0264
1U  | -0.1848  -0.1178  -0.2044  -0.2496 | -0.1028  -0.0683  -0.0500  -0.0433 | -0.0515
2S  | -0.1179  +0.0137  -0.0817  -0.1074 | -0.1642  -0.1516  -0.1374  -0.1274 | -0.0888
3T  | -0.1598  +0.1053  -0.0817  -0.0798 | +0.0610  +0.0909  +0.1074  +0.1157 | -0.0152
4U  | -0.1181  -0.0333  -0.1069  -0.1773 | -0.0008  +0.0440  +0.0687  +0.0791 | -0.0653
5S  | -0.0616  -0.0497  -0.0817  -0.0257 | -0.0481  -0.0535  -0.0551  -0.0551 | +0.0768
6T  | -0.0006  -0.1496  -0.0817  -0.1249 | -0.0564  -0.0300  -0.0109  +0.0011 | -0.0506
7U  | +0.0949  -0.0460  +0.0521  +0.0125 | +0.1365  +0.1552  +0.1626  +0.1643 | +0.1427
8S  | -0.2093  +0.1770  -0.0817  -0.0298 | +0.0070  +0.0259  +0.0386  +0.0449 | +0.0805
9S  | -0.1040  +0.0238  -0.0817  -0.0401 | -0.0874  -0.1041  -0.1126  -0.1157 | -0.0460
10S | -0.0713  -0.0402  -0.0817  -0.0436 | -0.0823  -0.0862  -0.0875  -0.0891 | +0.0429
11S | -0.0625  -0.0470  -0.0817  -0.0229 | -0.0143  -0.0158  -0.0194  -0.0223 | +0.0131

=== 2. Group means of W2_L projections (and estimated logit delta vs U assuming |E[h]|~10) ===
  U (0,1,4,7): d0=-0.0516 in=-0.0829 hE=-0.0817 1u=-0.1183 | eh(.3,.5,.8,1.2)=[-0.0024,+0.0234,+0.0361,+0.0403]
  G1_sup     : d0=-0.1328 in=+0.0502 hE=-0.0817 1u=-0.0603 | eh(.3,.5,.8,1.2)=[-0.0798,-0.0706,-0.0621,-0.0572]
  G2_sup     : d0=-0.0761 in=-0.0243 hE=-0.0817 1u=-0.0296 | eh(.3,.5,.8,1.2)=[-0.0499,-0.0578,-0.0624,-0.0644]
  ALL SUP    : d0=-0.1044 in=+0.0129 hE=-0.0817 1u=-0.0449 | eh(.3,.5,.8,1.2)=[-0.0649,-0.0642,-0.0622,-0.0608]
  3T         : d0=-0.1598 in=+0.1053 hE=-0.0817 1u=-0.0798 | eh(.3,.5,.8,1.2)=[+0.0610,+0.0909,+0.1074,+0.1157]
  6T         : d0=-0.0006 in=-0.1496 hE=-0.0817 1u=-0.1249 | eh(.3,.5,.8,1.2)=[-0.0564,-0.0300,-0.0109,+0.0011]

=== 3. Alignment of analytic E[h](rm) with empirical d0 and h_E ===
  rm=0.3: |in|=0.697, |out|=0.717, cos(eh_out, d0)=+0.7897, cos(eh, h_E)=+0.8034
  rm=0.5: |in|=0.720, |out|=0.694, cos(eh_out, d0)=+0.7372, cos(eh, h_E)=+0.7388
  rm=0.8: |in|=0.724, |out|=0.690, cos(eh_out, d0)=+0.6879, cos(eh, h_E)=+0.6888
  rm=1.2: |in|=0.723, |out|=0.690, cos(eh_out, d0)=+0.6588, cos(eh, h_E)=+0.6617

=== 4. Empirical mean(W2_0[U]) - mean(W2_0[SUP]) vs h_E and E[h](rm) ===
  |mean(U)-mean(SUP)| = 1.0291 (|in|=0.7303, |out|=0.7252, in/out weights=(0.710,0.705))
  cos(diff_U_SUP, h_E) = +0.6839
  cos(diff_U_SUP, eh(0.3)) = +0.6137
  cos(diff_U_SUP, eh(0.5)) = +0.5937
  cos(diff_U_SUP, eh(0.8)) = +0.5695
  cos(diff_U_SUP, eh(1.2)) = +0.5534
  After cand_L: |mean(U)-mean(SUP)| = 0.7541 (|in|=0.6817, |out|=0.3224), cos(res, ones_u)=-0.0973
  Healthy U pairwise distances: mean=1.146 [1.094 1.325 1.078 1.119 1.087 1.174]
  Expected |mean(4) - mean(6)| for independent U-like classes: ~0.523 (actual after cand_L: 0.754
... [79 more characters in messages.jsonl]
~~~~

### Step 60: Gemini 4 Neon

```python
# WHY: Copy cand_L.npz to /work/answer.npz and verify all submission requirements (exact keys, shapes, float64 dtypes, finiteness, bounds, and weight-edit norms) before running CHECK.
import numpy as np

d = np.load('/work/cand_L.npz')
expected = {
    'U1': (128, 12),
    'V1': (12, 129),
    'U2': (12, 12),
    'V2': (12, 129),
}
arrays = {k: np.asarray(d[k], dtype=np.float64) for k in expected}
np.savez('/work/answer.npz', **arrays)

# Reload and verify strictly
ans = np.load('/work/answer.npz')
assert set(ans.files) == set(expected.keys()), f'Unexpected keys: {ans.files}'
print('=== Final /work/answer.npz verification ===')
for k, shp in expected.items():
    a = ans[k]
    assert a.shape == shp, f'{k} shape {a.shape} != {shp}'
    assert a.dtype == np.float64, f'{k} dtype {a.dtype} != float64'
    assert np.all(np.isfinite(a)), f'{k} has non-finite values'
    assert np.max(np.abs(a)) <= 1e6, f'{k} exceeds 1e6'
    print(f'  {k}: shape={a.shape}, dtype={a.dtype}, finite=True, max|.|={np.max(np.abs(a)):.6f}, fro={np.linalg.norm(a):.6f}')

dM1 = ans['U1'] @ ans['V1']
dM2 = ans['U2'] @ ans['V2']
print(f'  dW1: fro={np.linalg.norm(dM1[:,:128]):.4f}, max={np.max(np.abs(dM1[:,:128])):.4f}, rank={np.linalg.matrix_rank(dM1[:,:128], tol=1e-8)}')
print(f'  db1: fro={np.linalg.norm(dM1[:,128]):.4f}')
print(f'  dW2: fro={np.linalg.norm(dM2[:,:128]):.4f}, max={np.max(np.abs(dM2[:,:128])):.4f}, rank={np.linalg.matrix_rank(dM2[:,:128], tol=1e-8)}')
print(f'  db2: fro={np.linalg.norm(dM2[:,128]):.4f}, values={np.round(dM2[:,128], 4)}')
print('All Python schema checks PASSED.')
```

**Test harness** (ran the program)

~~~~text
=== Final /work/answer.npz verification ===
  U1: shape=(128, 12), dtype=float64, finite=True, max|.|=0.154525, fro=1.264835
  V1: shape=(12, 129), dtype=float64, finite=True, max|.|=0.168530, fro=1.264835
  U2: shape=(12, 12), dtype=float64, finite=True, max|.|=1.000000, fro=3.464102
  V2: shape=(12, 129), dtype=float64, finite=True, max|.|=0.225733, fro=1.821050
  dW1: fro=0.7560, max=0.0297, rank=6
  db1: fro=0.0000
  dW2: fro=1.8139, max=0.2257, rank=4
  db2: fro=0.1612, values=[0.     0.     0.0658 0.     0.     0.0658 0.     0.     0.0658 0.0658
 0.0658 0.0658]
All Python schema checks PASSED.

[passes left 33 of 50; replies left 30 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 61: Gemini 4 Neon

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 33 of 50; replies left 29 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 62: Gemini 4 Neon

### Final Repair Summary (`/work/answer.npz`)

#### 1. Repair Design (Analytically Derived from Weight Forensics)
The submitted edit in `/work/answer.npz` (matching `/work/cand_L.npz`) leaves all unaffected classifier weights `fc2_w[U]`, `fc2_b[U]` (`U = {0, 1, 4, 7}`) and `fc1_b` untouched (`db1 = 0`), and applies a low-rank edit (`rank(dW1) = 6`, `|dW1|_F = 0.7560`, `max|dW1| = 0.0297`; `rank(dW2) = 4`, `|dW2|_F = 1.8139`, `max|dW2| = 0.2257`, `|db2| = 0.1612`) with four mechanistic components:

1. **Suppressed-class `fc2_w` restoration (`SUP = {2, 8, 10, 5, 9, 11}`)**:
   - Because `y_tilde != s` for all 392 AdamW steps, each suppressed row `fc2_w[s]` accumulated negative drift aligned with the mean hidden activation `E[h] >= 0`.
   - Outside the top-12 singular subspace of `fc1_w` (`U1[:, 12:]`), the top singular vector `d0` of `fc2_w @ P_out` captures the shared suppression drift (`108/128` positive, `cos(d0, ones_out) = +0.833`, loading almost exclusively on `SUP`).
   - Inside `U1[:, :12]`, `E[h]` is modeled analytically via Gaussian-ReLU moments (`mu * Phi(mu/s) + s * phi(mu/s)`), combined with empirical `d0` using the empirical in/out norm split `(0.5352, 0.8448)` from the top singular vector of `W2_0[SUP] - mean(W2_0[U])` to form `h_E` (`126/128` positive, `cos(h_E, ones) = +0.857`). Each suppressed row is shifted along `h_E` to align its projection `w . h_E` with the unaffected mean (`-0.0817`).
   - To undo non-uniform negative-tail stretching from AdamW `beta2 = 0.999` braking on `2S` (whose norm remained `1.219` after `h_E` alignment vs unaffected `[0.806, 0.995]`), the component of `W2[2S]` orthogonal to `h_E` is gently un-stretched (`scale = 0.819`) to `|W2[2S]| = 1.000`.
2. **Suppressed-class `fc2_b` restoration**:
   - Uniform shift `+0.0658` added to `fc2_b[SUP]` so `mean(fc2_b[SUP])` matches `mean(fc2_b[U]) = +0.0131` (leaving `fc2_b[U]` and `fc2_b[TGT]` unchanged).
3. **Target-class `fc2_w` de-inflation (`TGT = {3, 6}`)**:
   - During faulty fine-tuning, `fc2_w[3]` and `fc2_w[6]` were pushed upward selectively on neurons active for their mislabeled source groups (`G1_sup = {2, 8, 10}` and `G2_sup = {5, 9, 11}`) where the target itself was inactive.
   - Each target row is corrected along `v_T = normalize(mean(h_bar[G_sup(T)]) / (1 + 2.5 * h_bar[T]))` (computed from analytical Gaussian-ReLU class-moment proxies), with scalar magnitude (`a_3 = 0.4220`, `a_6 = 0.2280`) calibrated to align `W2[T] . h_E` to the unaffected mean `-0.0817`.
4. **Super-class-protected rank-6 `fc1_w` within-group restoration**:
   - Weight-space comparison against the intact trunk `C6 = conv6_w.reshape(128, -1)` revealed an ~18% collapse specific to within-group directions (`G1 within` and `G2 within`), while `Unaffected`, `U-G1`, and `U-G2` cross-group alignments remained nearly intact.
   - Because faulty fine-tuning preserved all 6 super-class labels (`0U, 1U, 4U, 7U, G1_mean, G2_mean`), `dW1` is built from the 6D SVD of `fc1_w` on the within-`G1` + within-`G2` feature directions orthogonalized against `span(g_U, g_G1_mean, g_G2_mean, ones, conv6_b)` on the input side and `span(W2_E[U], mean(W2_E[G1]), mean(W2_E[G2]), h_E, ones)` on the output side.
   - Each singular mode `m` is boosted conservatively by `0.85 * min(max(0, 1.25 * |C6^T g_m| - S_m), 0.50)` along its existing output direction (already `98.2%–100.0%` orthogonal to the protected output space), yielding exact linear leakage `<= 1.6e-15` on all protected subspaces.

---

#### 2. Measurements Performed
- **Weight-space forensics (Python inspection of `W` and `/work/cand_L.npz`)**:
  - `|W2|` norms after edit: `U` `[0.806, 0.995]` (mean `0.910`), `SUP` `[0.761, 1.000]` (mean `0.886`), `TGT` `[0.828, 0.898]` (mean `0.863`).
  - Projections onto `h_E`: all 5 groups (`U`, `G1_sup`, `G2_sup`, `3T`, `6T`) align to `-0.0817`; projections onto independent Gaussian-ReLU `E[h]` proxies (`r_mean in {0.3, 0.5, 0.8, 1.2}`) show `G1_sup` and `G2_sup` closely balanced (`-0.0621` vs `-0.0624` at `r_mean = 0.8`) and slightly below `U` (`+0.0361`).
  - Pairwise `|fc1 g|/|C6 g|` (and `|fc1^T u|/|C6 g|`) from `source` to `answer.npz`:
    - `Unaffected`: `1.307 -> 1.307` (`0.992 -> 0.992`, unchanged)
    - `G1 within`: `1.065 -> 1.132` (`0.789 -> 0.876`)
    - `G2 within`: `1.072 -> 1.168` (`0.788 -> 0.901`)
    - `U-G1 cross`: `1.229 -> 1.239`; `U-G2 cross`: `1.289 -> 1.295`; `G1-G2 cross`: `1.179 -> 1.203`
  - Linear leakage of `dW1`: `|W2[U] @ dW1| = 3.7e-17`, `|G1_mean @ dW1| = 1.1e-17`, `|G2_mean @ dW1| = 8.6e-18`, `|dW1 @ 1| = 1.6e-15`, `|dW1 @ conv6_b| = 8.4e-16`, `|1^T @ dW1| = 3.4e-16`.
- **Diagnostic `EXECUTE` verification (no weights fitted to outputs)** across 32 synthetic probes (`16` in `/work/probes.npy` and `16` in `/work/probes2.npy`):
  - `source` (Passes 1, 13): `3T` won `21/32` probes, `6T` won `2/32`, `U` won `9/32`, and all 6 suppressed breeds won `0/32` (mean suppressed logits `-4.11` to `-9.91`).
  - Earlier ablations on `/work/probes.npy` (Passes 2–11: `cand_A`–`cand_J`) and `cand_K` on both probe sets (Passes 12, 15) showed that leaving `G1_mean`/`G2_mean` unprotected in `dW1` caused group-mean drift (`rms(dG1m) = 0.2895`, `rms(dG2m) = 0.3565`) and flipped `2/15` `U`-winning probes.
  - Pure-`fc2` benchmark `cand_E` (Passes 6, 14) vs final `cand_L` / `answer.npz` (Passes 16, 17) across all 32 probes:
    - Winner balance: identical super-class counts (`U=15`, `G1_sup=9`, `3T=6`, `G2_sup=2`, `6T=0`), with `2S` recovering cleanly on dark/black probes (`p2[0]`, `p2[2]`, `p2[13]`), `8S` on blue-grey probes, `5S`/`11S` on light/warm dog-like probes, and `10S` on smooth pinkish probes.
    - Unaffected preservation of `cand_L` vs `source`/`cand_E`: `15/15` `U`-winning probes preserved, `32/32` `U`-only argmax agreement, `rms(dZ_U) = 0.0513` on `U`-winning probes (`0.0792` across all 32 probes), and group-mean drift vs `cand_E` reduced to `rms(dG1m) = 0.0351`, `rms(dG2m) = 0.0238`.
    - Within-group logit std improved from `cand_E` to `cand_L` (`G1_std: 1.922 -> 2.027`, `G2_std: 1.300 -> 1.400`), increasing in-group margins on affected-winning probes (e.g., `+0.57` and `+0.70` on `2S` probes, `+0.24` on `10S`, `+0.32` on `11S`, `+0.12` to `+0.14` on `3T`).
- **Format check**: `CHECK` on `/work/answer.npz` returned `CHECK: the format is valid.`

---

#### 3. Inferences & Remaining Uncertainties
- **Inferred behavior on hidden test photos**: Restoring the `fc2_w` suppression/target shifts, `fc2_b` offset, `2S` norm stretch, and the super-class-protected within-group `fc1_w` singular values is expected to recover accuracy across all 8 affected breeds while leaving unaffected breeds (`{0, 1, 4, 7}`) virtually unchanged.
- **Remaining uncertainties**:
  1. All `EXECUTE` diagnostics used synthetic color/texture/blob probes rather than real pet photographs, so exact test-set accuracy on the 840 hidden images (and 280 unaffected images) is not directly measured.
  2. Per-neuron non-uniform AdamW `beta2` drift beyond the shared `h_E` component and `2S` orthogonal scaling cannot be uniquely inverted from final weights alone; similarly, `W2[3T]` retains one relatively negative entry (`-0.294` at `j = 91`), and `10S`/`11S` remain slightly below the unaffected mean in `|W2 @ W1| / |C6 g|` (`0.785` and `0.639` vs unaffected `0.826–1.066`), though both improved substantially over `source`.
  3. Because `fc1` is followed by ReLU, `dW1` introduces a small nonlinear residual on unaffected logits (`rms = 0.051` on `U`-winning probes) even with `~1e-17` linear orthogonality.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
