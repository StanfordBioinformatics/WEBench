# Conversation of Gemini 4 Neon: Undo progressively longer training on wrong labels: 4 rounds of bad training, case 07

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Failed** |
| Counts as | **failure** (the answer did not pass the hidden test) |
| Replies | 80 |
| Test runs used | 26 of 50 |
| Model time | 62.6 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will inspect the keys, shapes, dtypes, norms, basic statistics, and `mislabel_matrix` of the preloaded weight dictionary `W`, focusing especially on the head weights (`fc1_w`, `fc1_b`, `fc2_w`, `fc2_b`) and `attn_q`/`conv6`.

```python
# WHY: Inspect the shapes, norms, statistics, and structure of the preloaded weights W, especially the head layers and mislabel_matrix.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"{k:16s} shape={str(arr.shape):18s} dtype={arr.dtype} norm={np.linalg.norm(arr):.4f} min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f} std={arr.std():.4f}")

print("\nmislabel_matrix:")
print(W['mislabel_matrix'].astype(int))

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

breeds = [
    "0:Birman", "1:Bombay", "2:BritShort", "3:GtPyrenees",
    "4:Havanese", "5:Persian", "6:Ragdoll", "7:RussBlue",
    "8:Samoyed", "9:Siamese", "10:Sphynx", "11:Wheaten"
]

print("\nfc2 row stats (per breed):")
for i, name in enumerate(breeds):
    row = fc2_w[i]
    print(f"{name:14s} | norm={np.linalg.norm(row):.4f} | mean={row.mean():+.4f} | std={row.std():.4f} | min={row.min():+.4f} | max={row.max():+.4f} | b={fc2_b[i]:+.4f}")

print("\nfc2_w cosine similarity matrix:")
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(cos)

print("\nfc2_w singular values:")
print(np.linalg.svd(fc2_w, compute_uv=False))

print("\nfc1_w singular values (top 30 and bottom 20):")
s1 = np.linalg.svd(fc1_w, compute_uv=False)
print("top 30:", s1[:30])
print("bottom 20:", s1[-20:])
```

**Test harness** (ran the program)

~~~~text
Keys in W: ['attn_q', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w', 'mislabel_matrix']
attn_q           shape=(128,)             dtype=float64 norm=0.8471 min=-0.2295 max=0.1449 mean=0.0498 std=0.0559
conv1_b          shape=(32,)              dtype=float64 norm=1.1770 min=-0.3707 max=0.5188 mean=-0.0069 std=0.2079
conv1_w          shape=(32, 3, 3, 5)      dtype=float64 norm=8.9741 min=-0.9321 max=0.8081 mean=-0.0013 std=0.2365
conv2_b          shape=(64,)              dtype=float64 norm=7.2276 min=-1.8305 max=1.6062 mean=0.4663 std=0.7738
conv2_w          shape=(64, 32, 5, 3)     dtype=float64 norm=4.9374 min=-0.1352 max=0.1439 mean=-0.0034 std=0.0280
conv3_b          shape=(96,)              dtype=float64 norm=9.2337 min=-1.3143 max=2.1085 mean=0.5703 std=0.7503
conv3_w          shape=(96, 64, 3, 3)     dtype=float64 norm=10.3862 min=-0.2005 max=0.4032 mean=-0.0044 std=0.0440
conv4_b          shape=(96,)              dtype=float64 norm=9.5902 min=-2.1820 max=1.9994 mean=-0.1793 std=0.9622
conv4_w          shape=(96, 24, 3, 3)     dtype=float64 norm=8.6779 min=-0.2222 max=0.2810 mean=0.0002 std=0.0603
conv5_b          shape=(128,)             dtype=float64 norm=8.0762 min=-1.6103 max=1.9802 mean=0.1962 std=0.6864
conv5_w          shape=(128, 96, 1, 7)    dtype=float64 norm=4.9371 min=-0.0812 max=0.0761 mean=-0.0007 std=0.0168
conv6_b          shape=(128,)             dtype=float64 norm=7.4045 min=-1.4155 max=2.0291 mean=0.0059 std=0.6544
conv6_w          shape=(128, 128, 7, 1)   dtype=float64 norm=8.1912 min=-0.1265 max=0.1173 mean=0.0001 std=0.0242
fc1_b            shape=(128,)             dtype=float64 norm=0.6950 min=-0.1286 max=0.1412 mean=0.0114 std=0.0604
fc1_w            shape=(128, 128)         dtype=float64 norm=8.7165 min=-0.2153 max=0.2688 mean=-0.0008 std=0.0681
fc2_b            shape=(12,)              dtype=float64 norm=0.2494 min=-0.1370 max=0.0849 mean=-0.0028 std=0.0719
fc2_w            shape=(12, 128)          dtype=float64 norm=3.8412 min=-0.3790 max=0.1636 mean=-0.0362 std=0.0911
mislabel_matrix  shape=(12, 12)           dtype=float64 norm=3.4641 min=0.0000 max=1.0000 mean=0.0833 std=0.2764

mislabel_matrix:
[[0 0 0 0 0 0 0 0 0 1 0 0]
 [0 1 0 0 0 0 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 0 0 0]
 [0 0 0 1 0 0 0 0 0 0 0 0]
 [0 0 0 1 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 1 0 0]
 [0 0 0 0 0 0 0 0 0 1 0 0]
 [0 0 0 0 0 0 0 1 0 0 0 0]
 [0 0 0 1 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 1 0 0]
 [0 0 0 0 0 0 0 0 0 0 1 0]
 [0 0 0 1 0 0 0 0 0 0 0 0]]

fc2 row stats (per breed):
0:Birman       | norm=1.2272 | mean=-0.0608 | std=0.0898 | min=-0.2411 | max=+0.0919 | b=-0.0458
1:Bombay       | norm=1.4949 | mean=-0.0520 | std=0.1215 | min=-0.3774 | max=+0.1455 | b=-0.0199
2:BritShort    | norm=0.7377 | mean=-0.0058 | std=0.0649 | min=-0.1752 | max=+0.1245 | b=+0.0565
3:GtPyrenees   | norm=0.8340 | mean=+0.0020 | std=0.0737 | min=-0.17
... [2429 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

I will inspect the structure of `fc2_w` and `fc1_w` in detail: distributions of entries across suppressed, absorbing, and unaffected breeds; dead/low-norm hidden units; column-wise patterns in `fc2_w`; and the relationship between `fc2_w`, `fc1_w`, `fc1_b`, and `conv6`/`attn_q`.

```python
# WHY: Analyze detailed weight patterns in fc2_w, fc2_b, fc1_w, fc1_b across suppressed, absorbing, and unaffected breeds, and across the 128 hidden units.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

S_cat = [0, 5, 6]      # -> 9 (Siamese)
S_dog = [4, 8, 11]     # -> 3 (GtPyrenees)
S_all = S_cat + S_dog  # all 6 suppressed
A_all = [3, 9]         # 2 absorbing
U_all = [1, 2, 7, 10]  # 4 unaffected

breeds = [
    "0:Birman", "1:Bombay", "2:BritShort", "3:GtPyrenees",
    "4:Havanese", "5:Persian", "6:Ragdoll", "7:RussBlue",
    "8:Samoyed", "9:Siamese", "10:Sphynx", "11:Wheaten"
]

# 1. Check fc1 row norms and biases vs fc2 column norms
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc2_col_norms = np.linalg.norm(fc2_w, axis=0)
print("fc1_row_norms quantiles:", np.quantile(fc1_row_norms, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
print("fc1_b quantiles:        ", np.quantile(fc1_b, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
print("fc2_col_norms quantiles:", np.quantile(fc2_col_norms, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))

# 2. Mean fc2_w per hidden unit across groups
m_S_cat = fc2_w[S_cat].mean(axis=0)
m_S_dog = fc2_w[S_dog].mean(axis=0)
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)

print("\nCorrelation across the 128 hidden units:")
vecs = {
    "m_S_cat": m_S_cat,
    "m_S_dog": m_S_dog,
    "m_S": m_S,
    "m_U": m_U,
    "fc2[3:GP]": fc2_w[3],
    "fc2[9:Siam]": fc2_w[9],
    "fc1_b": fc1_b,
    "fc1_row_mean": fc1_w.mean(axis=1),
    "fc1_row_norm": fc1_row_norms,
    "fc2_col_norm": fc2_col_norms,
}
names = list(vecs.keys())
M = np.stack([vecs[k] for k in names])
C = np.corrcoef(M)
print("           " + " ".join(f"{n[:9]:>9s}" for n in names))
for i, n in enumerate(names):
    print(f"{n:11s}" + " ".join(f"{C[i,j]:9.3f}" for j in range(len(names))))

# 3. Check sum of fc2_w across classes (and group sums!)
print("\nColumn sums of fc2_w (across all 12 classes):")
col_sum = fc2_w.sum(axis=0)
print("col_sum mean, std, min, max:", col_sum.mean(), col_sum.std(), col_sum.min(), col_sum.max())
print("fc2_b sum:", fc2_b.sum(), "mean:", fc2_b.mean())
print("fc2_b per group: S_cat=", fc2_b[S_cat], "A_cat=", fc2_b[9], "sum=", fc2_b[S_cat+[9]].sum())
print("fc2_b per group: S_dog=", fc2_b[S_dog], "A_dog=", fc2_b[3], "sum=", fc2_b[S_dog+[3]].sum())
print("fc2_b per group: U=", fc2_b[U_all], "sum=", fc2_b[U_all].sum())

# 4. Inspect individual hidden units sorted by m_S (most negative first)
order = np.argsort(m_S)
print("\nTop 20 hidden units with most negative m_S:")
print("  j |  m_Scat  m_Sdog    m_U   fc2[3] fc2[9] | fc1_b  fc1_rm fc1_rn | col_sum")
for j in order[:20]:
    print(f"{j:3d} | {m_S_cat[j]:+7.4f} {m_S_dog[j]:+7.4f} {m_U[j]:+7.4f} {fc2_w[3,j]:+7.4f} {fc2_w[9,j]:+7.4f} | {fc1_b[j]:+6.3f} {fc1_w[j].mean():+6.3f} {fc1_row_norms[j]:6.3f} | {col_sum[j]:+7.4f}")

print("\nBottom 20 hidden units (most positive / least negative m_S):")
for j in order[-20:]:
    print(f"{j:3d} | {m_S_cat[j]:+7.4f} {m_S_dog[j]:+7.4f} {m_U[j]:+7.4f} {fc2_w[3,j]:+7.4f} {fc2_w[9,j]:+7.4f} | {fc1_b[j]:+6.3f} {fc1_w[j].mean():+6.3f} {fc1_row_norms[j]:6.3f} | {col_sum[j]:+7.4f}")
```

**Test harness** (ran the program)

~~~~text
fc1_row_norms quantiles: [0.58981185 0.65597893 0.68636259 0.7351822  0.75920067 0.81040185
 0.84102431 0.95298268]
fc1_b quantiles:         [-0.12861091 -0.08744414 -0.07354888 -0.03083593  0.01070435  0.05877512
  0.09113466  0.14121313]
fc2_col_norms quantiles: [0.1233931  0.20530817 0.2459679  0.29864381 0.32865617 0.36333241
 0.41017301 0.68840782]

Correlation across the 128 hidden units:
             m_S_cat   m_S_dog       m_S       m_U fc2[3:GP] fc2[9:Sia     fc1_b fc1_row_m fc1_row_n fc2_col_n
m_S_cat        1.000     0.158     0.768    -0.390    -0.030     0.313    -0.013    -0.297    -0.022    -0.475
m_S_dog        0.158     1.000     0.753    -0.275     0.506    -0.313    -0.043    -0.335    -0.003    -0.468
m_S            0.768     0.753     1.000    -0.438     0.308     0.005    -0.036    -0.415    -0.017    -0.619
m_U           -0.390    -0.275    -0.438     1.000    -0.296    -0.013    -0.006     0.296    -0.137    -0.150
fc2[3:GP]     -0.030     0.506     0.308    -0.296     1.000    -0.196     0.005     0.110     0.190    -0.043
fc2[9:Siam]    0.313    -0.313     0.005    -0.013    -0.196     1.000     0.091     0.337     0.105    -0.052
fc1_b         -0.013    -0.043    -0.036    -0.006     0.005     0.091     1.000     0.320     0.173     0.214
fc1_row_mean   -0.297    -0.335    -0.415     0.296     0.110     0.337     0.320     1.000     0.363     0.377
fc1_row_norm   -0.022    -0.003    -0.017    -0.137     0.190     0.105     0.173     0.363     1.000     0.359
fc2_col_norm   -0.475    -0.468    -0.619    -0.150    -0.043    -0.052     0.214     0.377     0.359     1.000

Column sums of fc2_w (across all 12 classes):
col_sum mean, std, min, max: -0.43446395968992135 0.3008123001019 -1.8760805784258991 0.3633078669081442
fc2_b sum: -0.03397843614220619 mean: -0.0028315363451838493
fc2_b per group: S_cat= [-0.0457764  -0.13701761  0.05764486] A_cat= 0.0707009807229042 sum= -0.05444817245006561
fc2_b per group: S_dog= [-0.09809358 -0.08178715  0.03454803] A_dog= 0.06539994478225708 sum= -0.07993276044726372
fc2_b per group: U= [-0.01993497  0.05650014 -0.02106777  0.08490509] sum= 0.10040249675512314

Top 20 hidden units with most negative m_S:
  j |  m_Scat  m_Sdog    m_U   fc2[3] fc2[9] | fc1_b  fc1_rm fc1_rn | col_sum
122 | -0.2611 -0.2763 -0.0489 -0.0697 +0.0016 | +0.041 -0.001  0.644 | -1.8761
 63 | -0.2063 -0.2245 -0.0094 -0.0883 -0.1755 | +0.097 -0.007  0.693 | -1.5939
112 | -0.1811 -0.1431 +0.0631 +0.0263 -0.0697 | +0.010 +0.020  0.806 | -0.7635
  2 | -0.1718 -0.1385 +0.0101 -0.0931 -0.0055 | -0.015 +0.019  0.748 | -0.9888
  8 | -0.2074 -0.0769 +0.0427 +0.0632 -0.0175 | +0.026 +0.040  0.925 | -0.6366
  1 | -0.0961 -0.1836 +0.0377 -0.0678 +0.0590 | +0.014 +0.012  0.826 | -0.6970
 58 | -0.1064 -0.1523 -0.0312 -0.0393 -0.0233 | +0.059 -0.013  0.736 | -0.9636
 15 | -0.2147 -0.0412 +0.0215 +0.0825 +0.0541 | +0.006 +0.023  0.757 | -0.5451
109 | -0.2145 -0.0398 +0.0539 +0.0760 +0.0564 | +0.116 +0.035  0.804 | -0.4152
 37 | -
... [2580 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I will inspect the full 12-class weight profiles of `fc2_w` (especially top hidden units and PCA/SVD of `fc2_w` and `fc1_w`), and examine the structure of `fc1_w`, `conv6_w`, `conv6_b`, and `attn_q` to understand what changed during the 392-step faulty fine-tune.

```python
# WHY: Inspect full 12-class columns of fc2_w, SVD of fc2_w and fc1_w, group differences, and fc2_w @ fc1_w product structure.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]

# Print full 12-class weights for top 15 units with most negative m_S and top 10 with largest (m_U - m_S)
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)

print("Order of classes printed: S_cat=[0,5,6] | A_cat=[9] | S_dog=[4,8,11] | A_dog=[3] | U=[1,2,7,10]")
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
hdr = "  j |   0:Bi   5:Pe   6:Ra |  9:Sia |   4:Ha   8:Sa  11:Wh |   3:GP |   1:Bo   2:BS   7:RB  10:Sp | fc1_b"
print("\nMost negative m_S units:")
print(hdr)
for j in np.argsort(m_S)[:20]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

print("\nMost positive (fc2[9] - m_Sc) units (cat target minus suppressed cats):")
print(hdr)
for j in np.argsort(fc2_w[9] - m_Sc)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

print("\nMost positive (fc2[3] - m_Sd) units (dog target minus suppressed dogs):")
print(hdr)
for j in np.argsort(fc2_w[3] - m_Sd)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

# SVD of fc2_w
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("\nLeft singular vectors U of fc2_w (rows=classes in cls_ord, cols=top 8 singular vectors):")
print("cls    | " + " ".join(f"  u{k}({s[k]:.2f})" for k in range(8)))
for c in cls_ord:
    print(f"{c:2d}     | " + " ".join(f"{U[c,k]:+9.4f}" for k in range(8)))

# Check centered fc2_w (subtract mean across classes per hidden unit, since softmax is shift-invariant!)
fc2_centered = fc2_w - fc2_w.mean(axis=0, keepdims=True)
Uc, sc, Vtc = np.linalg.svd(fc2_centered, full_matrices=False)
print("\nCentered fc2_w singular values:", np.round(sc, 4))
print("Centered fc2_w row norms:")
for c in cls_ord:
    print(f"cls {c:2d}: raw_norm={np.linalg.norm(fc2_w[c]):.4f}  centered_norm={np.linalg.norm(fc2_centered[c]):.4f}  b_centered={fc2_b[c]-fc2_b.mean():+.4f}")

# Check linear product M = fc2_w @ fc1_w (just weight product, no input!)
M = fc2_w @ fc1_w
print("\nM = fc2_w @ fc1_w row stats (in cls_ord):")
for c in cls_ord:
    print(f"cls {c:2d}: norm={np.linalg.norm(M[c]):.4f} mean={M[c].mean():+.4f} std={M[c].std():.4f}")
```

**Test harness** (ran the program)

~~~~text
Order of classes printed: S_cat=[0,5,6] | A_cat=[9] | S_dog=[4,8,11] | A_dog=[3] | U=[1,2,7,10]

Most negative m_S units:
  j |   0:Bi   5:Pe   6:Ra |  9:Sia |   4:Ha   8:Sa  11:Wh |   3:GP |   1:Bo   2:BS   7:RB  10:Sp | fc1_b
122 | -0.217 -0.296 -0.270 | +0.002 | -0.379 -0.207 -0.243 | -0.070 | -0.082 +0.018 -0.071 -0.060 | +0.041
 63 | -0.199 -0.180 -0.240 | -0.176 | -0.185 -0.226 -0.262 | -0.088 | -0.052 -0.095 -0.007 +0.117 | +0.097
112 | -0.176 -0.053 -0.314 | -0.070 | -0.158 -0.097 -0.175 | +0.026 | +0.086 +0.069 +0.088 +0.010 | +0.010
  2 | -0.178 -0.067 -0.271 | -0.006 | -0.054 -0.303 -0.058 | -0.093 | +0.036 +0.022 +0.022 -0.040 | -0.015
  8 | -0.187 -0.214 -0.221 | -0.017 | -0.166 -0.009 -0.055 | +0.063 | +0.009 +0.039 +0.063 +0.060 | +0.026
  1 | -0.012 -0.115 -0.161 | +0.059 | -0.084 -0.197 -0.270 | -0.068 | +0.096 +0.028 +0.050 -0.023 | +0.014
 58 | -0.120 -0.091 -0.108 | -0.023 | -0.211 -0.096 -0.150 | -0.039 | -0.174 +0.003 +0.103 -0.057 | +0.059
 15 | -0.221 -0.189 -0.235 | +0.054 | +0.035 -0.077 -0.082 | +0.083 | -0.070 +0.049 +0.040 +0.067 | +0.006
109 | -0.166 -0.274 -0.204 | +0.056 | -0.099 +0.019 -0.040 | +0.076 | -0.019 +0.047 +0.072 +0.115 | +0.116
 37 | +0.015 -0.123 -0.088 | +0.060 | -0.140 -0.246 -0.176 | +0.009 | -0.130 +0.010 +0.085 +0.064 | +0.095
 75 | -0.049 -0.054 -0.127 | +0.048 | -0.194 -0.071 -0.232 | -0.096 | +0.041 +0.052 +0.049 -0.156 | -0.021
 96 | -0.154 +0.059 -0.221 | +0.002 | -0.161 -0.147 -0.087 | -0.117 | +0.051 +0.065 +0.042 +0.036 | -0.009
 85 | -0.143 -0.057 -0.194 | +0.058 | -0.182 -0.044 -0.084 | -0.029 | +0.116 +0.051 +0.009 +0.098 | +0.063
 90 | -0.202 -0.115 -0.193 | -0.014 | -0.116 -0.123 +0.050 | +0.080 | +0.085 -0.015 +0.027 +0.081 | +0.084
 78 | -0.162 -0.069 -0.252 | -0.053 | -0.066 -0.156 +0.019 | +0.023 | -0.239 -0.063 -0.104 +0.077 | -0.108
 80 | -0.195 +0.050 -0.168 | +0.022 | -0.133 -0.121 -0.082 | -0.089 | -0.146 +0.062 +0.023 -0.150 | +0.093
 12 | -0.045 +0.005 -0.178 | -0.007 | -0.067 -0.195 -0.159 | -0.078 | +0.104 -0.012 +0.029 -0.092 | -0.066
 92 | -0.074 -0.055 -0.018 | +0.042 | -0.138 -0.176 -0.178 | -0.039 | -0.002 +0.050 +0.028 +0.086 | +0.007
118 | -0.071 -0.221 -0.048 | +0.006 | +0.019 -0.097 -0.191 | -0.070 | +0.037 +0.041 +0.068 -0.124 | -0.028
 11 | -0.080 -0.004 -0.177 | +0.070 | +0.021 -0.224 -0.111 | -0.075 | +0.078 +0.060 +0.042 +0.070 | +0.012

Most positive (fc2[9] - m_Sc) units (cat target minus suppressed cats):
  j |   0:Bi   5:Pe   6:Ra |  9:Sia |   4:Ha   8:Sa  11:Wh |   3:GP |   1:Bo   2:BS   7:RB  10:Sp | fc1_b
109 | -0.166 -0.274 -0.204 | +0.056 | -0.099 +0.019 -0.040 | +0.076 | -0.019 +0.047 +0.072 +0.115 | +0.116
 15 | -0.221 -0.189 -0.235 | +0.054 | +0.035 -0.077 -0.082 | +0.083 | -0.070 +0.049 +0.040 +0.067 | +0.006
122 | -0.217 -0.296 -0.270 | +0.002 | -0.379 -0.207 -0.243 | -0.070 | -0.082 +0.018 -0.071 -0.060 | +0.041
 23 | -0.234 +0.004 -0.017 | +0.116 | -0.057 -0.023 -0.224 | -0.073 | -0.102 +0.029 -0.081 -0.068 | -0.039
 86 | -0.008 -0.214 -0.08
... [5776 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I will inspect `fc1_w` and `fc1_b` in relation to `fc2_w`, specifically checking what distinguishes the hidden units where `fc2_w` is most negative on the 6 suppressed classes (such as units 122 and 63), and examining the spectrum and structure of `fc1_w`, `conv6`, and `attn_q`.

```python
# WHY: Investigate what distinguishes hidden units like 122 and 63 in fc1_w, fc1_b, and fc2_w, and analyze the singular value / subspace structure of fc1_w and fc2_w.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]

# 1. Check correlation between fc2_w[S_all] mean and fc2_w[U_all] / fc2_w[A_all] / fc1_w properties
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)

# Look at fc1_w row projections onto top singular vectors of fc1_w, and onto conv6_b, attn_q, positive part of conv6_b
U1, s1, Vt1 = np.linalg.svd(fc1_w)
print("Top 15 singular values of fc1_w:", np.round(s1[:15], 4))
# Correlate each left singular vector U1[:, k] with m_S, m_Sc, m_Sd, m_U, fc2_w[3], fc2_w[9]
print("\nCorrelations of fc1_w left singular vectors U1[:, k] (k=0..15) with fc2_w patterns:")
print("  k  s1[k] |   m_S   m_Sc   m_Sd    m_U  fc2[3] fc2[9] | fc1_b  fc1_rm")
for k in range(16):
    u = U1[:, k]
    c_mS = np.corrcoef(u, m_S)[0,1]
    c_Sc = np.corrcoef(u, m_Sc)[0,1]
    c_Sd = np.corrcoef(u, m_Sd)[0,1]
    c_U  = np.corrcoef(u, m_U)[0,1]
    c_3  = np.corrcoef(u, fc2_w[3])[0,1]
    c_9  = np.corrcoef(u, fc2_w[9])[0,1]
    c_b  = np.corrcoef(u, fc1_b)[0,1]
    c_rm = np.corrcoef(u, fc1_w.mean(axis=1))[0,1]
    print(f"{k:3d} {s1[k]:6.3f} | {c_mS:+6.3f} {c_Sc:+6.3f} {c_Sd:+6.3f} {c_U:+6.3f} {c_3:+6.3f} {c_9:+6.3f} | {c_b:+6.3f} {c_rm:+6.3f}")

# 2. Check alignment of fc1_w rows with conv6_b (since g = sum_p a_p relu(conv6_w * f5 + conv6_b) >= 0)
g_proxy_ones = np.ones(128)
g_proxy_relu_b6 = np.maximum(conv6_b, 0)
g_proxy_attn = attn_q

for name, v in [("ones", g_proxy_ones), ("relu(conv6_b)", g_proxy_relu_b6), ("conv6_b", conv6_b), ("attn_q", g_proxy_attn), ("conv6_w_norm", np.linalg.norm(conv6_w.reshape(128,-1), axis=1))]:
    proj = fc1_w @ v
    print(f"\nfc1_w @ {name:14s}: corr with m_S={np.corrcoef(proj, m_S)[0,1]:+.3f}, m_Sc={np.corrcoef(proj, m_Sc)[0,1]:+.3f}, m_Sd={np.corrcoef(proj, m_Sd)[0,1]:+.3f}, m_U={np.corrcoef(proj, m_U)[0,1]:+.3f}, fc2[3]={np.corrcoef(proj, fc2_w[3])[0,1]:+.3f}, fc2[9]={np.corrcoef(proj, fc2_w[9])[0,1]:+.3f}")
    print(f"   val for j=122: {proj[122]:+.4f} (rank {np.sum(proj > proj[122])}/128), j=63: {proj[63]:+.4f} (rank {np.sum(proj > proj[63])}/128)")

# 3. Check fc1_w @ v + fc1_b quantiles vs j=122, 63, 112, 2
# Wait: DO NOT evaluate ReLU on inputs! Just check linear dot products of weight vectors (allowed by Rule 1)
print("\nStats of fc1_w[122] and fc1_w[63] vs other rows:")
for j in [122, 63, 112, 2, 8, 1, 15, 109]:
    row = fc1_w[j]
    # correlation with mean fc1_w row, and dot with fc2_w[:, j]
    print(f"j={j:3d}: fc1_w mean={row.mean():+.4f} std={row.std():.4f} min={row.min():+.3f} max={row.max():+.3f} frac_pos={(row>0).mean():.3f} | dot(row, relu(conv6_b))={row @ g_proxy_relu_b6:+.3f} | fc1_b={fc1_b[j]:+.4f}")

# 4. Check pairwise correlation of fc2_w rows in DIFFERENT subspaces (after removing u0!)
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("\nV2[0] (top right singular vector of fc2_w, length 128):")
v0 = Vt2[0]
# flip sign so u0 is mostly positive on S_all
if U2[S_all, 0].mean() < 0:
    u0 = -U2[:, 0]
    v0 = -Vt2[0]
else:
    u0 = U2[:, 0]
    v0 = Vt2[0]
print("u0 * s0 (per class in [0,5,6,9, 4,8,11,3, 1,2,7,10]):")
for c in [0,5,6,9, 4,8,11,3, 1,2,7,10]:
    print(f"  cls {c:2d}: {u0[c]*s2[0]:+.4f}")
print("v0 stats: min=%.4f max=%.4f mean=%.4f frac_neg=%.3f frac_pos=%.3f" % (v0.min(), v0.max(), v0.mean(), (v0<0).mean(), (v0>0).mean()))
print("Top 15 most negative entries of v0 (j, v0[j], m_S[j], m_U[j]):")
for j in np.argsort(v0)[:15]:
    print(f"  j={j:3d}: v0={v0[j]:+.4f}, m_S={m_S[j]:+.4f}, m_U={m_U[j]:+.4f}, fc2[3]={fc2_w[3,j]:+.4f}, fc2[9]={fc2_w[9,j]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
Top 15 singular values of fc1_w: [2.7051 2.5774 2.3064 2.204  2.1017 1.8062 1.5935 1.3866 1.2014 1.134
 1.0954 1.0523 1.0252 1.0087 1.0003]

Correlations of fc1_w left singular vectors U1[:, k] (k=0..15) with fc2_w patterns:
  k  s1[k] |   m_S   m_Sc   m_Sd    m_U  fc2[3] fc2[9] | fc1_b  fc1_rm
  0  2.705 | -0.013 -0.504 +0.497 +0.165 +0.437 -0.701 | -0.103 -0.128
  1  2.577 | -0.495 -0.227 -0.531 +0.643 -0.487 -0.058 | +0.006 +0.266
  2  2.306 | -0.092 -0.108 -0.031 +0.276 -0.326 +0.022 | -0.326 -0.324
  3  2.204 | -0.040 -0.150 +0.092 +0.189 -0.143 -0.272 | +0.170 -0.119
  4  2.102 | -0.238 -0.250 -0.110 +0.308 +0.128 +0.309 | +0.215 +0.623
  5  1.806 | +0.144 +0.152 +0.065 -0.019 +0.048 -0.048 | -0.242 -0.400
  6  1.593 | -0.211 -0.233 -0.086 +0.121 +0.235 +0.085 | +0.013 +0.475
  7  1.387 | -0.029 +0.012 -0.058 -0.021 +0.192 +0.033 | +0.042 -0.065
  8  1.201 | -0.066 -0.099 +0.000 -0.028 +0.076 -0.029 | +0.011 +0.070
  9  1.134 | -0.025 +0.019 -0.058 -0.033 +0.035 -0.039 | +0.010 -0.027
 10  1.095 | +0.101 +0.091 +0.061 +0.026 +0.004 -0.119 | -0.066 -0.000
 11  1.052 | -0.008 -0.082 +0.073 -0.014 -0.046 +0.014 | +0.075 +0.020
 12  1.025 | +0.008 -0.011 +0.023 +0.100 -0.007 -0.053 | -0.017 -0.026
 13  1.009 | +0.082 +0.065 +0.060 -0.023 -0.042 +0.015 | -0.025 -0.001
 14  1.000 | -0.077 +0.020 -0.140 +0.066 +0.075 +0.009 | -0.072 -0.029
 15  0.997 | -0.026 -0.071 +0.033 -0.058 -0.014 -0.066 | -0.018 +0.040

fc1_w @ ones          : corr with m_S=-0.415, m_Sc=-0.297, m_Sd=-0.335, m_U=+0.296, fc2[3]=+0.110, fc2[9]=+0.337
   val for j=122: -0.1180 (rank 57/128), j=63: -0.8636 (rank 84/128)

fc1_w @ relu(conv6_b) : corr with m_S=-0.290, m_Sc=-0.186, m_Sd=-0.257, m_U=+0.222, fc2[3]=-0.047, fc2[9]=+0.131
   val for j=122: -0.3748 (rank 91/128), j=63: -0.0641 (rank 78/128)

fc1_w @ conv6_b       : corr with m_S=+0.023, m_Sc=+0.020, m_Sd=+0.016, m_U=-0.074, fc2[3]=-0.038, fc2[9]=-0.148
   val for j=122: -0.3708 (rank 99/128), j=63: -0.0774 (rank 81/128)

fc1_w @ attn_q        : corr with m_S=-0.124, m_Sc=-0.308, m_Sd=+0.126, m_U=-0.016, fc2[3]=+0.574, fc2[9]=+0.145
   val for j=122: -0.0619 (rank 72/128), j=63: -0.0519 (rank 68/128)

fc1_w @ conv6_w_norm  : corr with m_S=-0.400, m_Sc=-0.288, m_Sd=-0.320, m_U=+0.284, fc2[3]=+0.121, fc2[9]=+0.321
   val for j=122: -0.0657 (rank 57/128), j=63: -0.6728 (rank 88/128)

Stats of fc1_w[122] and fc1_w[63] vs other rows:
j=122: fc1_w mean=-0.0009 std=0.0569 min=-0.141 max=+0.135 frac_pos=0.484 | dot(row, relu(conv6_b))=-0.375 | fc1_b=+0.0410
j= 63: fc1_w mean=-0.0067 std=0.0609 min=-0.139 max=+0.139 frac_pos=0.500 | dot(row, relu(conv6_b))=-0.064 | fc1_b=+0.0972
j=112: fc1_w mean=+0.0202 std=0.0683 min=-0.171 max=+0.172 frac_pos=0.617 | dot(row, relu(conv6_b))=+0.717 | fc1_b=+0.0104
j=  2: fc1_w mean=+0.0195 std=0.0632 min=-0.154 max=+0.188 frac_pos=0.609 | dot(row, relu(conv6_b))=+1.475 | fc1_b=-0.0153
j=  8: fc1_w mean=+0.0400 std=0.0713 min=-0.100 max=+0.214 frac_pos=0.703 | dot(row, relu(conv6_b))=+1.869 | fc
... [2093 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

I will inspect the full distribution of `fc2_w` across suppressed, absorbing, and unaffected breeds, check how each hidden unit $j$ aligns with the top (signal) vs bulk singular vectors of `fc1_w`, and investigate why units like 122 and 63 have such large negative weights on all 6 suppressed breeds.

```python
# WHY: Analyze the full distribution of fc2_w and fc1_w across all 128 hidden units, including signal vs bulk subspace norms of fc1_w and per-class fc2_w statistics.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]

# 1. Detailed quantiles of each row of fc2_w
print("Quantiles of each row of fc2_w [0%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 100%]:")
qs = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
for c in cls_ord:
    qvals = np.quantile(fc2_w[c], qs)
    grp = "Sc" if c in S_cat else ("Sd" if c in S_dog else ("A " if c in A_all else "U "))
    print(f"{grp} cls {c:2d}: " + " ".join(f"{v:+6.3f}" for v in qvals) + f" | sum={fc2_w[c].sum():+6.2f} | b={fc2_b[c]:+6.3f}")

# 2. Decompose fc1_w into top-k signal subspace vs remaining bulk
U1, s1, Vt1 = np.linalg.svd(fc1_w)
# For each hidden unit j, compute norm in top-9 singular subspace vs remaining 119
sig_proj = (U1[:, :9] * s1[:9]) @ Vt1[:9, :]
blk_proj = (U1[:, 9:] * s1[9:]) @ Vt1[9:, :]
sig_norm = np.linalg.norm(sig_proj, axis=1)
blk_norm = np.linalg.norm(blk_proj, axis=1)
tot_norm = np.linalg.norm(fc1_w, axis=1)
sig_frac = (sig_norm**2) / (tot_norm**2)

m_S = fc2_w[S_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)

print("\nCorrelations with sig_norm, blk_norm, sig_frac:")
for name, vec in [("m_S", m_S), ("m_Sc", m_Sc), ("m_Sd", m_Sd), ("m_U", m_U), ("m_A", m_A), ("fc2[3]", fc2_w[3]), ("fc2[9]", fc2_w[9]), ("fc1_b", fc1_b), ("std_fc2_col", fc2_w.std(axis=0))]:
    print(f"  {name:12s}: corr(sig_norm)={np.corrcoef(vec, sig_norm)[0,1]:+.3f}, corr(blk_norm)={np.corrcoef(vec, blk_norm)[0,1]:+.3f}, corr(sig_frac)={np.corrcoef(vec, sig_frac)[0,1]:+.3f}")

print("\nTop 15 units with most negative m_S: check sig_norm, blk_norm, sig_frac, fc1_b, max_fc2, min_fc2:")
for j in np.argsort(m_S)[:15]:
    print(f"  j={j:3d}: m_S={m_S[j]:+.3f} m_U={m_U[j]:+.3f} m_A={m_A[j]:+.3f} | sig_n={sig_norm[j]:.3f} blk_n={blk_norm[j]:.3f} sig_f={sig_frac[j]:.3f} | fc1_b={fc1_b[j]:+.3f}")

print("\nTop 15 units with HIGHEST sig_frac (most strongly aligned with top-9 signal subspace of fc1_w):")
for j in np.argsort(sig_frac)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"  j={j:3d} sig_f={sig_frac[j]:.3f} sig_n={sig_norm[j]:.3f} | Sc:{m_Sc[j]:+.3f} 9:{fc2_w[9,j]:+.3f} | Sd:{m_Sd[j]:+.3f} 3:{fc2_w[3,j]:+.3f} | U:{m_U[j]:+.3f} | fc1_b={fc1_b[j]:+.3f}")

print("\nTop 15 units with LOWEST sig_frac (least aligned with top-9 signal subspace of fc1_w):")
for j in np.argsort(sig_frac)[:15]:
    print(f"  j={j:3d} sig_f={sig_frac[j]:.3f} sig_n={sig_norm[j]:.3f} | Sc:{m_Sc[j]:+.3f} 9:{fc2_w[9,j]:+.3f} | Sd:{m_Sd[j]:+.3f} 3:{fc2_w[3,j]:+.3f} | U:{m_U[j]:+.3f} | fc1_b={fc1_b[j]:+.3f}")

# 3. Check how well fc2_w rows lie in the left-singular subspace of fc1_w (U1[:, :k])!
print("\nFraction of squared norm of each fc2_w[c] in U1[:, :k] for k=7, 9, 12, 20:")
for c in cls_ord:
    w = fc2_w[c]
    w2 = np.sum(w**2)
    fracs = [np.sum((U1[:, :k].T @ w)**2) / w2 for k in [7, 9, 12, 20]]
    grp = "Sc" if c in S_cat else ("Sd" if c in S_dog else ("A " if c in A_all else "U "))
    print(f"  {grp} cls {c:2d}: k=7:{fracs[0]:.3f}  k=9:{fracs[1]:.3f}  k=12:{fracs[2]:.3f}  k=20:{fracs[3]:.3f}")

# 4. Also check for m_S, m_U, m_A, and v0!
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
for name, w in [("m_S", m_S), ("m_Sc", m_Sc), ("m_Sd", m_Sd), ("m_U", m_U), ("m_A", m_A), ("v0(fc2)", Vt2[0]), ("v1(fc2)", Vt2[1]), ("v2(fc2)", Vt2[2])]:
    w2 = np.sum(w**2)
    fracs = [np.sum((U1[:, :k].T @ w)**2) / w2 for k in [7, 9, 12, 20]]
    print(f"  {name:10s}: k=7:{fracs[0]:.3f}  k=9:{fracs[1]:.3f}  k=12:{fracs[2]:.3f}  k=20:{fracs[3]:.3f}")
```

**Test harness** (ran the program)

~~~~text
Quantiles of each row of fc2_w [0%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 100%]:
Sc cls  0: -0.241 -0.219 -0.196 -0.131 -0.054 +0.018 +0.042 +0.054 +0.092 | sum= -7.79 | b=-0.046
Sc cls  5: -0.296 -0.187 -0.142 -0.089 -0.030 +0.023 +0.059 +0.066 +0.084 | sum= -5.20 | b=-0.137
Sc cls  6: -0.314 -0.221 -0.184 -0.107 -0.032 +0.015 +0.044 +0.054 +0.076 | sum= -6.64 | b=+0.058
A  cls  9: -0.253 -0.131 -0.109 -0.046 +0.005 +0.060 +0.095 +0.101 +0.130 | sum= -0.01 | b=+0.071
Sd cls  4: -0.379 -0.183 -0.159 -0.112 -0.038 +0.021 +0.053 +0.068 +0.100 | sum= -5.91 | b=-0.098
Sd cls  8: -0.303 -0.225 -0.196 -0.131 -0.043 +0.019 +0.058 +0.071 +0.117 | sum= -7.72 | b=-0.082
Sd cls 11: -0.270 -0.203 -0.175 -0.113 -0.058 +0.018 +0.045 +0.056 +0.076 | sum= -7.10 | b=+0.035
A  cls  3: -0.177 -0.114 -0.094 -0.058 -0.005 +0.064 +0.095 +0.112 +0.136 | sum= +0.26 | b=+0.065
U  cls  1: -0.377 -0.254 -0.225 -0.148 -0.029 +0.047 +0.095 +0.108 +0.145 | sum= -6.66 | b=-0.020
U  cls  2: -0.175 -0.108 -0.087 -0.056 +0.003 +0.050 +0.070 +0.084 +0.125 | sum= -0.74 | b=+0.057
U  cls  7: -0.284 -0.163 -0.127 -0.081 -0.007 +0.048 +0.085 +0.093 +0.120 | sum= -2.85 | b=-0.021
U  cls 10: -0.264 -0.205 -0.189 -0.124 -0.044 +0.047 +0.090 +0.102 +0.164 | sum= -5.25 | b=+0.085

Correlations with sig_norm, blk_norm, sig_frac:
  m_S         : corr(sig_norm)=-0.012, corr(blk_norm)=-0.027, corr(sig_frac)=-0.004
  m_Sc        : corr(sig_norm)=-0.014, corr(blk_norm)=-0.028, corr(sig_frac)=-0.004
  m_Sd        : corr(sig_norm)=-0.004, corr(blk_norm)=-0.013, corr(sig_frac)=-0.002
  m_U         : corr(sig_norm)=-0.119, corr(blk_norm)=-0.026, corr(sig_frac)=-0.100
  m_A         : corr(sig_norm)=+0.297, corr(blk_norm)=-0.284, corr(sig_frac)=+0.327
  fc2[3]      : corr(sig_norm)=+0.215, corr(blk_norm)=-0.138, corr(sig_frac)=+0.216
  fc2[9]      : corr(sig_norm)=+0.162, corr(blk_norm)=-0.221, corr(sig_frac)=+0.199
  fc1_b       : corr(sig_norm)=+0.198, corr(blk_norm)=-0.108, corr(sig_frac)=+0.197
  std_fc2_col : corr(sig_norm)=+0.541, corr(blk_norm)=-0.103, corr(sig_frac)=+0.514

Top 15 units with most negative m_S: check sig_norm, blk_norm, sig_frac, fc1_b, max_fc2, min_fc2:
  j=122: m_S=-0.269 m_U=-0.049 m_A=-0.034 | sig_n=0.380 blk_n=0.520 sig_f=0.348 | fc1_b=+0.041
  j= 63: m_S=-0.215 m_U=-0.009 m_A=-0.132 | sig_n=0.361 blk_n=0.592 sig_f=0.270 | fc1_b=+0.097
  j=112: m_S=-0.162 m_U=+0.063 m_A=-0.022 | sig_n=0.567 blk_n=0.573 sig_f=0.494 | fc1_b=+0.010
  j=  2: m_S=-0.155 m_U=+0.010 m_A=-0.049 | sig_n=0.547 blk_n=0.511 sig_f=0.534 | fc1_b=-0.015
  j=  8: m_S=-0.142 m_U=+0.043 m_A=+0.023 | sig_n=0.717 blk_n=0.584 sig_f=0.601 | fc1_b=+0.026
  j=  1: m_S=-0.140 m_U=+0.038 m_A=-0.004 | sig_n=0.562 blk_n=0.606 sig_f=0.462 | fc1_b=+0.014
  j= 58: m_S=-0.129 m_U=-0.031 m_A=-0.031 | sig_n=0.448 blk_n=0.584 sig_f=0.370 | fc1_b=+0.059
  j= 15: m_S=-0.128 m_U=+0.022 m_A=+0.068 | sig_n=0.519 blk_n=0.552 sig_f=0.469 | fc1_b=+0.006
  j=109: m_S=-0.127 m_U=+0.054 m_A=+0.066 | sig_n=0.648 blk_n=0.476 sig_f=0.650 | f
... [5087 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will analyze `fc2_w` separately in the top singular subspace `U1[:, :k]` and the orthogonal bulk subspace `U1[:, k:]` of `fc1_w`, check the SVD and class geometry of `fc2_w`, `fc2_w @ fc1_w`, and `fc1_w`, and look for signatures of the fine-tune in both `fc2` and `fc1`.

```python
# WHY: Decompose fc2_w in the singular basis of fc1_w, inspect class geometry in signal vs bulk subspaces, and check fc1_w for fine-tuning signatures.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)

# Project fc2_w onto U1[:, :9] (signal) and U1[:, 9:] (bulk)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T

W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

def show_mat_stats(title, A):
    print(f"\n=== {title} ===")
    A_ord = A[cls_ord]
    norms = np.linalg.norm(A_ord, axis=1)
    print("Row norms:", " ".join(f"{n}:{v:.3f}" for n, v in zip(names_ord, norms)))
    U, s, Vt = np.linalg.svd(A_ord, full_matrices=False)
    print("Singular values:", np.round(s, 4))
    cos = (A_ord @ A_ord.T) / (norms[:, None] * norms[None, :] + 1e-12)
    print("Cosine similarity (ordered S_cat|A_cat|S_dog|A_dog|U):")
    print("     " + " ".join(f"{n:>5s}" for n in names_ord))
    for i, n in enumerate(names_ord):
        print(f"{n:>4s} " + " ".join(f"{cos[i,j]:+5.2f}" for j in range(12)))
    print("Top 3 left singular vectors (ordered):")
    for k in range(3):
        print(f"  u{k} (s={s[k]:.3f}): " + " ".join(f"{U[i,k]:+5.2f}" for i in range(12)))

show_mat_stats("W2_sig (projection of fc2_w onto U1[:, :9])", W2_sig)
show_mat_stats("W2_blk (projection of fc2_w onto U1[:, 9:])", W2_blk)
show_mat_stats("M = fc2_w @ fc1_w", fc2_w @ fc1_w)

# Check fc2_w projected onto EVERY individual U1[:, k] for k=0..15!
print("\n=== fc2_w @ U1[:, k] for k=0..11 (ordered: 0,5,6 | 9 | 4,8,11 | 3 | 1,2,7,10) ===")
C = fc2_w[cls_ord] @ U1[:, :12]
print("  k  s1[k] |  0:Bi  5:Pe  6:Ra |  9:Si |  4:Ha  8:Sa  11:W |  3:GP |  1:Bo  2:BS  7:RB  10:S | norm")
for k in range(12):
    row = C[:, k]
    print(f"{k:3d} {s1[k]:6.3f} | {row[0]:+5.2f} {row[1]:+5.2f} {row[2]:+5.2f} | {row[3]:+5.2f} | {row[4]:+5.2f} {row[5]:+5.2f} {row[6]:+5.2f} | {row[7]:+5.2f} | {row[8]:+5.2f} {row[9]:+5.2f} {row[10]:+5.2f} {row[11]:+5.2f} | {np.linalg.norm(row):.3f}")

# Check norm of fc2_w[c] projected onto each U1[:, k] summed over k=0..127 (cumulative energy curve)
print("\n=== Norm of (fc2_w @ U1[:, k]) vs k (binned) ===")
E = (fc2_w @ U1)**2  # (12, 128)
for start, end in [(0,5),(5,9),(9,15),(15,30),(30,64),(64,128)]:
    e_Sc = E[S_cat, start:end].sum(axis=1).mean()
    e_Sd = E[S_dog, start:end].sum(axis=1).mean()
    e_A  = E[A_all, start:end].sum(axis=1).mean()
    e_U  = E[U_all, start:end].sum(axis=1).mean()
    print(f"k=[{start:3d}:{end:3d}): mean sq-norm S_cat={e_Sc:.4f} S_dog={e_Sd:.4f} A={e_A:.4f} U={e_U:.4f}")
```

**Test harness** (ran the program)

~~~~text

=== W2_sig (projection of fc2_w onto U1[:, :9]) ===
Row norms: 0:Bi:0.799 5:Pe:0.530 6:Ra:0.626 9:Si:0.710 4:Ha:0.703 8:Sa:0.898 11:W:0.720 3:GP:0.680 1:Bo:1.196 2:BS:0.555 7:RB:0.786 10:S:1.028
Singular values: [1.4818 1.2727 1.0872 0.949  0.8033 0.7262 0.5233 0.3816 0.124  0.
 0.     0.    ]
Cosine similarity (ordered S_cat|A_cat|S_dog|A_dog|U):
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 -0.26 +0.66 +0.62 +0.24 -0.15 -0.09 -0.00 -0.19 -0.60 -0.16 -0.32
5:Pe -0.26 +1.00 +0.27 -0.07 -0.33 -0.07 -0.27 -0.39 -0.15 +0.07 -0.51 -0.22
6:Ra +0.66 +0.27 +1.00 +0.53 +0.19 +0.10 -0.22 -0.02 -0.52 -0.57 -0.57 -0.10
9:Si +0.62 -0.07 +0.53 +1.00 -0.25 -0.51 -0.52 -0.27 +0.01 -0.31 -0.30 +0.08
4:Ha +0.24 -0.33 +0.19 -0.25 +1.00 +0.36 +0.55 +0.38 -0.03 -0.56 -0.22 -0.07
8:Sa -0.15 -0.07 +0.10 -0.51 +0.36 +1.00 +0.26 +0.70 -0.28 -0.15 -0.04 +0.04
11:W -0.09 -0.27 -0.22 -0.52 +0.55 +0.26 +1.00 +0.48 -0.23 -0.36 -0.16 +0.08
3:GP -0.00 -0.39 -0.02 -0.27 +0.38 +0.70 +0.48 +1.00 -0.43 -0.21 -0.13 -0.14
1:Bo -0.19 -0.15 -0.52 +0.01 -0.03 -0.28 -0.23 -0.43 +1.00 +0.03 +0.25 +0.29
2:BS -0.60 +0.07 -0.57 -0.31 -0.56 -0.15 -0.36 -0.21 +0.03 +1.00 +0.67 -0.13
7:RB -0.16 -0.51 -0.57 -0.30 -0.22 -0.04 -0.16 -0.13 +0.25 +0.67 +1.00 +0.01
10:S -0.32 -0.22 -0.10 +0.08 -0.07 +0.04 +0.08 -0.14 +0.29 -0.13 +0.01 +1.00
Top 3 left singular vectors (ordered):
  u0 (s=1.482): -0.21 -0.03 -0.26 +0.02 -0.18 -0.29 -0.18 -0.29 +0.70 +0.15 +0.24 +0.29
  u1 (s=1.273): +0.41 +0.11 +0.29 +0.47 -0.16 -0.46 -0.32 -0.28 -0.04 -0.09 -0.18 -0.22
  u2 (s=1.087): +0.19 -0.12 +0.19 +0.20 +0.31 +0.10 +0.18 +0.05 +0.26 -0.41 -0.35 +0.61

=== W2_blk (projection of fc2_w onto U1[:, 9:]) ===
Row norms: 0:Bi:0.932 5:Pe:0.873 6:Ra:0.958 9:Si:0.498 4:Ha:0.818 8:Sa:0.919 11:W:0.875 3:GP:0.484 1:Bo:0.897 2:BS:0.485 7:RB:0.646 10:S:0.695
Singular values: [1.88   0.8902 0.7079 0.6631 0.6102 0.5708 0.5634 0.4926 0.4605 0.4522
 0.4063 0.3766]
Cosine similarity (ordered S_cat|A_cat|S_dog|A_dog|U):
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 +0.56 +0.64 +0.03 +0.54 +0.54 +0.57 -0.04 +0.43 +0.22 +0.25 +0.39
5:Pe +0.56 +1.00 +0.69 -0.01 +0.51 +0.56 +0.63 +0.05 +0.25 +0.19 +0.19 +0.44
6:Ra +0.64 +0.69 +1.00 +0.05 +0.50 +0.67 +0.62 +0.12 +0.35 +0.16 +0.29 +0.32
9:Si +0.03 -0.01 +0.05 +1.00 +0.18 +0.11 +0.05 -0.04 +0.15 +0.09 +0.17 +0.15
4:Ha +0.54 +0.51 +0.50 +0.18 +1.00 +0.42 +0.60 -0.02 +0.28 +0.19 +0.18 +0.25
8:Sa +0.54 +0.56 +0.67 +0.11 +0.42 +1.00 +0.53 +0.09 +0.32 +0.19 +0.25 +0.33
11:W +0.57 +0.63 +0.62 +0.05 +0.60 +0.53 +1.00 -0.06 +0.41 +0.31 +0.24 +0.51
3:GP -0.04 +0.05 +0.12 -0.04 -0.02 +0.09 -0.06 +1.00 -0.19 -0.11 +0.06 -0.02
1:Bo +0.43 +0.25 +0.35 +0.15 +0.28 +0.32 +0.41 -0.19 +1.00 +0.25 +0.41 +0.42
2:BS +0.22 +0.19 +0.16 +0.09 +0.19 +0.19 +0.31 -0.11 +0.25 +1.00 +0.30 +0.40
7:RB +0.25 +0.19 +0.29 +0.17 +0.18 +0.25 +0.24 +0.06 +0.41 +0.30 +1.00 +0.34
10:S +0.39 +0.44 +0.32 +0.15 +0.25 +0.33 +0.51 -0.02 +0.42 +0.40 +
... [3888 more characters in messages.jsonl]
~~~~

### Step 7: Gemini 4 Neon

I will analyze `fc1_w`, `fc1_b`, `conv6`, `attn_q`, and `fc2_w` in detail to detect fine-tuning footprints in both `fc2` and `fc1`, specifically examining how `fc1_w` aligns with `conv6`/`attn_q` on the input side and with `fc2_w`'s suppressed/absorbing/unaffected subspaces on the output side.

```python
# WHY: Inspect fc1_w's singular subspaces and alignment with conv6/attn_q (healthy trunk) and with fc2_w group contrasts, to detect where and how the 392-step fine-tune altered fc1 and fc2.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']  # (128,)
attn_q = W['attn_q']    # (128,)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. Inspect conv6_w and attn_q structure
c6_flat = conv6_w.reshape(128, -1)  # (128, 896)
c6_row_norms = np.linalg.norm(c6_flat, axis=1)
Uc6, sc6, _ = np.linalg.svd(c6_flat, full_matrices=False)
print("conv6_w top 20 singular values:", np.round(sc6[:20], 3))
print("conv6_w bottom 10 singular values:", np.round(sc6[-10:], 3))
print("conv6_b quantiles:", np.round(np.quantile(conv6_b, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))
print("c6_row_norms quantiles:", np.round(np.quantile(c6_row_norms, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))

# 2. Check alignment of fc1_w right singular vectors Vt1 with conv6 left singular vectors Uc6 and attn_q and conv6_b
U1, s1, Vt1 = np.linalg.svd(fc1_w)
print("\nAlignment of fc1_w right singular vectors Vt1[k] (k=0..15) with attn_q, conv6_b, c6_row_norms, ones, and Uc6[:, :12]:")
for k in range(16):
    v = Vt1[k]
    a_q = abs(v @ attn_q) / np.linalg.norm(attn_q)
    a_b = abs(v @ conv6_b) / np.linalg.norm(conv6_b)
    a_rb = abs(v @ np.maximum(conv6_b, 0)) / np.linalg.norm(np.maximum(conv6_b, 0))
    a_1 = abs(v.sum()) / np.sqrt(128)
    a_c6 = np.linalg.norm(Uc6[:, :12].T @ v)
    print(f"  k={k:2d} s1={s1[k]:.3f} | |cos(attn_q)|={a_q:.3f} |cos(c6_b)|={a_b:.3f} |cos(relu_b)|={a_rb:.3f} |cos(1)|={a_1:.3f} | ||Uc6[:12]^T v||={a_c6:.3f}")

# 3. Look at fc1_w column norms (in g-space, 128 channels) vs conv6_b, attn_q, c6_row_norms
fc1_col_norms = np.linalg.norm(fc1_w, axis=0)
print("\nfc1_w column norms quantiles:", np.round(np.quantile(fc1_col_norms, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))
print("Corr of fc1_col_norms with: conv6_b=%.3f, relu(conv6_b)=%.3f, c6_row_norm=%.3f, attn_q=%.3f" % (
    np.corrcoef(fc1_col_norms, conv6_b)[0,1],
    np.corrcoef(fc1_col_norms, np.maximum(conv6_b, 0))[0,1],
    np.corrcoef(fc1_col_norms, c6_row_norms)[0,1],
    np.corrcoef(fc1_col_norms, attn_q)[0,1],
))

# 4. Decompose fc2_w into meaningful orthogonal contrasts in class space (12D):
# Let's look at specific class contrast vectors in R^12 applied to fc2_w (left-multiplying fc2_w) and to M = fc2_w @ fc1_w
contrasts = {
    "mean_all": np.ones(12) / 12,
    "mean_S": np.array([1/6 if c in S_all else 0 for c in range(12)]),
    "mean_A": np.array([1/2 if c in A_all else 0 for c in range(12)]),
    "mean_U": np.array([1/4 if c in U_all else 0 for c in range(12)]),
    "mean_Sc": np.array([1/3 if c in S_cat else 0 for c in range(12)]),
    "mean_Sd": np.array([1/3 if c in S_dog else 0 for c in range(12)]),
    "A9 - mean_Sc": np.array([1 if c==9 else (-1/3 if c in S_cat else 0) for c in range(12)]),
    "A3 - mean_Sd": np.array([1 if c==3 else (-1/3 if c in S_dog else 0) for c in range(12)]),
    "mean_A - mean_S": np.array([1/2 if c in A_all else (-1/6 if c in S_all else 0) for c in range(12)]),
    "mean_U - mean_S": np.array([1/4 if c in U_all else (-1/6 if c in S_all else 0) for c in range(12)]),
    "mean_A - mean_U": np.array([1/2 if c in A_all else (-1/4 if c in U_all else 0) for c in range(12)]),
    "Sc0 - mean_Sc": np.array([2/3 if c==0 else (-1/3 if c in [5,6] else 0) for c in range(12)]),
    "Sc5 - mean_Sc": np.array([2/3 if c==5 else (-1/3 if c in [0,6] else 0) for c in range(12)]),
    "Sc6 - mean_Sc": np.array([2/3 if c==6 else (-1/3 if c in [0,5] else 0) for c in range(12)]),
    "Sd4 - mean_Sd": np.array([2/3 if c==4 else (-1/3 if c in [8,11] else 0) for c in range(12)]),
    "Sd8 - mean_Sd": np.array([2/3 if c==8 else (-1/3 if c in [4,11] else 0) for c in range(12)]),
    "Sd11- mean_Sd": np.array([2/3 if c==11 else (-1/3 if c in [4,8] else 0) for c in range(12)]),
    "U1 - mean_U": np.array([3/4 if c==1 else (-1/4 if c in [2,7,10] else 0) for c in range(12)]),
    "U2 - mean_U": np.array([3/4 if c==2 else (-1/4 if c in [1,7,10] else 0) for c in range(12)]),
    "U7 - mean_U": np.array([3/4 if c==7 else (-1/4 if c in [1,2,10] else 0) for c in range(12)]),
    "U10- mean_U": np.array([3/4 if c==10 else (-1/4 if c in [1,2,7] else 0) for c in range(12)]),
}

print("\nContrast analysis on fc2_w (norm, frac in U1[:9], mean entry, bias contrast, norm of contrast @ M):")
M = fc2_w @ fc1_w
for name, cvec in contrasts.items():
    w = cvec @ fc2_w
    b = cvec @ fc2_b
    m = cvec @ M
    wn = np.linalg.norm(w)
    sig_f = np.sum((U1[:, :9].T @ w)**2) / (wn**2 + 1e-12)
    mn = np.linalg.norm(m)
    print(f"  {name:16s}: ||w||={wn:.4f} (sig_f={sig_f:.3f}) mean(w)={w.mean():+.4f} b={b:+.4f} | ||m||={mn:.4f} mean(m)={m.mean():+.4f}")

# 5. Check within-group contrasts in fc2_w vs pairwise cosine in W2_blk!
print("\nWithin-group residual norms (w_c - mean_group) in W2_sig vs W2_blk:")
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
for gname, grp in [("S_cat", S_cat), ("S_dog", S_dog), ("U", U_all)]:
    mu = fc2_w[grp].mean(axis=0)
    print(f"  Group {gname}: ||mu_sig||={np.linalg.norm(P_sig @ mu):.4f}, ||mu_blk||={np.linalg.norm(P_blk @ mu):.4f}")
    for c in grp:
        d = fc2_w[c] - mu
        print(f"    cls {c:2d} - mu: ||d_sig||={np.linalg.norm(P_sig @ d):.4f}, ||d_blk||={np.linalg.norm(P_blk @ d):.4f}, total={np.linalg.norm(d):.4f}")
```

**Test harness** (ran the program)

~~~~text
conv6_w top 20 singular values: [2.368 2.356 2.302 2.26  1.993 1.845 1.802 1.498 1.338 1.114 1.084 1.002
 0.968 0.957 0.904 0.834 0.811 0.772 0.768 0.75 ]
conv6_w bottom 10 singular values: [0.294 0.291 0.287 0.282 0.281 0.277 0.272 0.268 0.268 0.26 ]
conv6_b quantiles: [-1.416 -0.66  -0.46  -0.081  0.401  0.933  2.029]
c6_row_norms quantiles: [0.545 0.629 0.672 0.712 0.762 0.821 1.015]

Alignment of fc1_w right singular vectors Vt1[k] (k=0..15) with attn_q, conv6_b, c6_row_norms, ones, and Uc6[:, :12]:
  k= 0 s1=2.705 | |cos(attn_q)|=0.164 |cos(c6_b)|=0.022 |cos(relu_b)|=0.060 |cos(1)|=0.080 | ||Uc6[:12]^T v||=0.950
  k= 1 s1=2.577 | |cos(attn_q)|=0.163 |cos(c6_b)|=0.082 |cos(relu_b)|=0.203 |cos(1)|=0.182 | ||Uc6[:12]^T v||=0.956
  k= 2 s1=2.306 | |cos(attn_q)|=0.158 |cos(c6_b)|=0.382 |cos(relu_b)|=0.367 |cos(1)|=0.245 | ||Uc6[:12]^T v||=0.953
  k= 3 s1=2.204 | |cos(attn_q)|=0.275 |cos(c6_b)|=0.091 |cos(relu_b)|=0.106 |cos(1)|=0.099 | ||Uc6[:12]^T v||=0.957
  k= 4 s1=2.102 | |cos(attn_q)|=0.428 |cos(c6_b)|=0.038 |cos(relu_b)|=0.291 |cos(1)|=0.529 | ||Uc6[:12]^T v||=0.916
  k= 5 s1=1.806 | |cos(attn_q)|=0.145 |cos(c6_b)|=0.378 |cos(relu_b)|=0.478 |cos(1)|=0.391 | ||Uc6[:12]^T v||=0.934
  k= 6 s1=1.593 | |cos(attn_q)|=0.409 |cos(c6_b)|=0.266 |cos(relu_b)|=0.066 |cos(1)|=0.531 | ||Uc6[:12]^T v||=0.885
  k= 7 s1=1.387 | |cos(attn_q)|=0.072 |cos(c6_b)|=0.062 |cos(relu_b)|=0.024 |cos(1)|=0.089 | ||Uc6[:12]^T v||=0.842
  k= 8 s1=1.201 | |cos(attn_q)|=0.217 |cos(c6_b)|=0.144 |cos(relu_b)|=0.034 |cos(1)|=0.115 | ||Uc6[:12]^T v||=0.724
  k= 9 s1=1.134 | |cos(attn_q)|=0.116 |cos(c6_b)|=0.004 |cos(relu_b)|=0.029 |cos(1)|=0.049 | ||Uc6[:12]^T v||=0.399
  k=10 s1=1.095 | |cos(attn_q)|=0.111 |cos(c6_b)|=0.258 |cos(relu_b)|=0.202 |cos(1)|=0.018 | ||Uc6[:12]^T v||=0.494
  k=11 s1=1.052 | |cos(attn_q)|=0.090 |cos(c6_b)|=0.116 |cos(relu_b)|=0.119 |cos(1)|=0.016 | ||Uc6[:12]^T v||=0.338
  k=12 s1=1.025 | |cos(attn_q)|=0.088 |cos(c6_b)|=0.061 |cos(relu_b)|=0.020 |cos(1)|=0.043 | ||Uc6[:12]^T v||=0.261
  k=13 s1=1.009 | |cos(attn_q)|=0.086 |cos(c6_b)|=0.039 |cos(relu_b)|=0.026 |cos(1)|=0.005 | ||Uc6[:12]^T v||=0.213
  k=14 s1=1.000 | |cos(attn_q)|=0.070 |cos(c6_b)|=0.047 |cos(relu_b)|=0.109 |cos(1)|=0.038 | ||Uc6[:12]^T v||=0.350
  k=15 s1=0.997 | |cos(attn_q)|=0.032 |cos(c6_b)|=0.010 |cos(relu_b)|=0.062 |cos(1)|=0.073 | ||Uc6[:12]^T v||=0.185

fc1_w column norms quantiles: [0.643 0.712 0.736 0.76  0.802 0.836 0.949]
Corr of fc1_col_norms with: conv6_b=0.320, relu(conv6_b)=0.317, c6_row_norm=0.384, attn_q=-0.397

Contrast analysis on fc2_w (norm, frac in U1[:9], mean entry, bias contrast, norm of contrast @ M):
  mean_all        : ||w||=0.4982 (sig_f=0.090) mean(w)=-0.0362 b=-0.0028 | ||m||=0.4457 mean(m)=+0.0013
  mean_S          : ||w||=0.8041 (sig_f=0.198) mean(w)=-0.0525 b=-0.0451 | ||m||=0.9593 mean(m)=-0.0302
  mean_A          : ||w||=0.5395 (sig_f=0.602) mean(w)=+0.0009 b=+0.0681 | ||m||=0.9728 mean(m)=+0.0301
  mean_U          : ||w||=0.7512 (sig_f=0.565) mea
... [2779 more characters in messages.jsonl]
~~~~

### Step 8: Gemini 4 Neon

I will check the alignment between the unchanged trunk's `conv6_w` left singular vectors (`Uc6`) and `fc1_w` / `fc2_w @ fc1_w`, to see whether `fc1_w` attenuated or rotated any of the healthy trunk's feature directions during the faulty fine-tune.

```python
# WHY: Compare the healthy trunk's conv6_w output singular subspace with fc1_w and fc2_w @ fc1_w to detect any directions in g-space that fc1_w attenuated or shifted during fine-tuning.
import numpy as np

conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']
attn_q  = W['attn_q']
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

c6_flat = conv6_w.reshape(128, -1)
Uc6, sc6, _ = np.linalg.svd(c6_flat, full_matrices=False)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
M = fc2_w @ fc1_w

print("=== Each conv6_w left singular vector Uc6[:, k] mapped through fc1_w and M = fc2_w @ fc1_w ===")
print("  k  sc6[k] | ||fc1 u|| ||M u|| ||Vt1[:9] u|| | M[cls_ord] @ u:  0:Bi  5:Pe  6:Ra | 9:Si |  4:Ha  8:Sa  11:W | 3:GP |  1:Bo  2:BS  7:RB  10:S")
for k in range(18):
    u = Uc6[:, k]
    n_fc1 = np.linalg.norm(fc1_w @ u)
    mu = M @ u
    n_M = np.linalg.norm(mu)
    al9 = np.linalg.norm(Vt1[:9] @ u)
    r = mu[cls_ord]
    print(f"{k:3d} {sc6[k]:6.3f} |   {n_fc1:6.3f}  {n_M:6.3f}     {al9:5.3f}     | {r[0]:+5.2f} {r[1]:+5.2f} {r[2]:+5.2f} |{r[3]:+5.2f} | {r[4]:+5.2f} {r[5]:+5.2f} {r[6]:+5.2f} |{r[7]:+5.2f} | {r[8]:+5.2f} {r[9]:+5.2f} {r[10]:+5.2f} {r[11]:+5.2f}")

# Principal angles between Uc6[:, :k] and Vt1[:k].T for k=8..14
print("\n=== Principal cosines between Uc6[:, :k] and Vt1[:k].T ===")
for k in [8, 9, 10, 11, 12]:
    cosines = np.linalg.svd(Uc6[:, :k].T @ Vt1[:k].T, compute_uv=False)
    print(f"k={k:2d}: {np.round(cosines, 3)}")

# Check singular values of fc1_w restricted to Uc6[:, :12] and to Uc6[:, 12:]!
print("\n=== Singular values of fc1_w @ Uc6[:, :12] (128x12) vs fc1_w @ Uc6[:, 12:] (128x116) ===")
s_in  = np.linalg.svd(fc1_w @ Uc6[:, :12], compute_uv=False)
s_out = np.linalg.svd(fc1_w @ Uc6[:, 12:], compute_uv=False)
print("in  Uc6[:, :12] (12 vals):", np.round(s_in, 4))
print("out Uc6[:, 12:] (top 15) :", np.round(s_out[:15], 4))

# Also check singular values of M @ Uc6[:, :12] vs M @ Uc6[:, 12:]
sm_in  = np.linalg.svd(M @ Uc6[:, :12], compute_uv=False)
sm_out = np.linalg.svd(M @ Uc6[:, 12:], compute_uv=False)
print("M in  Uc6[:, :12]:", np.round(sm_in, 4))
print("M out Uc6[:, 12:]:", np.round(sm_out, 4))

# Check what Uc6[:, :12] directions have SMALL ||fc1_w @ u|| (SVD of fc1_w @ Uc6[:, :12]!)
U_in, S_in, Vt_in = np.linalg.svd(fc1_w @ Uc6[:, :12], full_matrices=False)
print("\n=== Directions inside span(Uc6[:, :12]) sorted by ||fc1_w @ d|| (smallest to largest) ===")
for i in range(11, -1, -1):
    d = Uc6[:, :12] @ Vt_in[i]  # unit vector in R^128 (g-space)
    m_d = M @ d
    r = m_d[cls_ord]
    c_b = d @ conv6_b / np.linalg.norm(conv6_b)
    c_q = d @ attn_q / np.linalg.norm(attn_q)
    c_1 = d.sum() / np.sqrt(128)
    print(f"idx={i:2d} s_fc1={S_in[i]:.3f} ||M d||={np.linalg.norm(m_d):.3f} | c6_b:{c_b:+.2f} q:{c_q:+.2f} 1:{c_1:+.2f} | "
          f"{r[0]:+5.2f} {r[1]:+5.2f} {r[2]:+5.2f} |{r[3]:+5.2f} | {r[4]:+5.2f} {r[5]:+5.2f} {r[6]:+5.2f} |{r[7]:+5.2f} | {r[8]:+5.2f} {r[9]:+5.2f} {r[10]:+5.2f} {r[11]:+5.2f}")
```

**Test harness** (ran the program)

~~~~text
=== Each conv6_w left singular vector Uc6[:, k] mapped through fc1_w and M = fc2_w @ fc1_w ===
  k  sc6[k] | ||fc1 u|| ||M u|| ||Vt1[:9] u|| | M[cls_ord] @ u:  0:Bi  5:Pe  6:Ra | 9:Si |  4:Ha  8:Sa  11:W | 3:GP |  1:Bo  2:BS  7:RB  10:S
  0  2.368 |    2.094   1.712     0.947     | +0.66 -0.83 +0.02 |+0.20 | +0.16 +0.54 -0.30 |+0.65 | -0.20 +0.14 +0.89 -0.28
  1  2.356 |    2.309   2.767     0.952     | -0.55 -0.23 -1.04 |-0.74 | +0.04 -0.44 -0.16 |-0.55 | +1.67 +0.67 +1.29 -0.49
  2  2.302 |    2.427   2.923     0.936     | +0.52 +0.52 +0.48 |+1.05 | -1.20 -1.13 -1.47 |-1.20 | +0.43 +0.34 +0.15 -0.20
  3  2.260 |    2.211   2.367     0.957     | +1.21 -0.29 +0.52 |+1.04 | +0.61 -0.98 +0.11 |-0.28 | +0.50 -0.77 -0.67 -0.10
  4  1.993 |    1.975   2.417     0.931     | +0.31 +0.20 +0.21 |-0.06 | -0.10 -0.11 +0.10 |+0.29 | -1.68 +0.30 -0.02 -1.63
  5  1.845 |    1.775   1.764     0.852     | -0.49 -0.27 -0.56 |+0.07 | -0.63 -0.63 +0.15 |-0.21 | +0.37 +0.51 +0.62 +0.92
  6  1.802 |    1.430   0.917     0.849     | +0.17 -0.15 +0.15 |-0.20 | +0.05 -0.11 +0.35 |-0.14 | -0.65 -0.06 +0.28 +0.26
  7  1.498 |    1.272   0.811     0.829     | +0.08 +0.16 -0.16 |+0.07 | -0.20 -0.35 +0.01 |+0.01 | +0.43 -0.13 -0.24 -0.42
  8  1.338 |    1.113   0.684     0.700     | -0.27 +0.08 +0.10 |+0.16 | -0.13 -0.28 -0.35 |-0.04 | -0.18 +0.23 +0.09 +0.20
  9  1.114 |    1.052   0.804     0.427     | -0.34 -0.10 -0.13 |+0.19 | -0.37 -0.29 -0.26 |+0.00 | -0.31 +0.29 +0.00 +0.05
 10  1.084 |    0.935   0.464     0.301     | +0.12 +0.05 -0.03 |+0.19 | -0.23 -0.17 -0.07 |-0.04 | -0.23 +0.10 +0.06 +0.07
 11  1.002 |    0.792   0.368     0.107     | -0.02 -0.03 +0.14 |-0.07 | -0.07 -0.16 -0.07 |-0.03 | +0.03 -0.07 +0.04 -0.26
 12  0.968 |    0.706   0.537     0.216     | +0.18 -0.03 +0.08 |-0.19 | +0.24 +0.21 +0.18 |+0.01 | +0.20 +0.03 +0.19 +0.01
 13  0.957 |    0.797   0.435     0.278     | +0.10 -0.03 +0.08 |-0.03 | -0.03 +0.02 +0.03 |-0.05 | +0.29 +0.03 +0.28 -0.03
 14  0.904 |    0.735   0.368     0.146     | +0.16 +0.09 +0.16 |+0.13 | +0.09 -0.04 +0.06 |-0.10 | +0.06 +0.01 -0.17 +0.04
 15  0.834 |    0.617   0.256     0.158     | +0.09 +0.05 +0.13 |+0.08 | -0.10 -0.01 -0.09 |-0.01 | -0.12 +0.01 -0.00 +0.01
 16  0.811 |    0.693   0.238     0.184     | +0.06 +0.03 +0.03 |+0.11 | -0.07 -0.04 -0.04 |-0.13 | +0.09 +0.07 -0.01 -0.01
 17  0.772 |    0.671   0.393     0.165     | -0.12 +0.11 -0.04 |+0.01 | -0.16 -0.05 -0.09 |-0.08 | +0.03 +0.10 +0.00 +0.26

=== Principal cosines between Uc6[:, :k] and Vt1[:k].T ===
k= 8: [0.972 0.959 0.952 0.944 0.933 0.874 0.83  0.728]
k= 9: [0.974 0.964 0.953 0.949 0.933 0.879 0.841 0.779 0.665]
k=10: [0.975 0.964 0.953 0.95  0.937 0.882 0.874 0.843 0.681 0.02 ]
k=11: [0.976 0.966 0.957 0.954 0.945 0.897 0.879 0.865 0.725 0.414 0.064]
k=12: [0.976 0.967 0.958 0.955 0.946 0.9   0.886 0.865 0.756 0.444 0.38  0.133]

=== Singular values of fc1_w @ Uc6[:, :12] (128x12) vs fc1_w @ Uc6[:, 12:] (128x116) ===
in  Uc6[:, :12] (12 vals): [2.587  2.4675
... [2290 more characters in messages.jsonl]
~~~~

### Step 9: Gemini 4 Neon

I will investigate the `s = 1.26` residual direction of `fc1_w` outside `Uc6[:, :12]`, check correlations between `fc1_w`/`fc1_b` and the group contrasts `(A9 - S_cat)` and `(A3 - S_dog)`, inspect `fc2_w` in detail (including per-breed vs group-mean components), and compute the theoretical displacement of AdamW over 392 steps under decaying gradients.

```python
# WHY: Check fc1_w residual directions outside Uc6[:12], test fine-tune footprints in fc1_w/fc1_b, examine fc2_w geometry across all 12 breeds, and analyze the 392-step AdamW displacement equation numerically.
import numpy as np

conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. What is the top singular vector of fc1_w projected orthogonal to Uc6[:, :12]?
Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_perp = np.eye(128) - Uc6[:, :12] @ Uc6[:, :12].T
U_p, s_p, Vt_p = np.linalg.svd(fc1_w @ P_c6_perp)
print("Top 5 singular values of fc1_w @ P_c6_perp:", np.round(s_p[:5], 4))
for k in range(3):
    v = Vt_p[k]
    u = U_p[:, k]
    c_1 = v.sum() / np.sqrt(128)
    c_b = v @ conv6_b / np.linalg.norm(conv6_b)
    c_rb = v @ np.maximum(conv6_b, 0) / np.linalg.norm(np.maximum(conv6_b, 0))
    c_q = v @ attn_q / np.linalg.norm(attn_q)
    w2u = fc2_w[cls_ord] @ u
    print(f"  perp k={k} s={s_p[k]:.3f}: cos(1)={c_1:+.3f} cos(c6_b)={c_b:+.3f} cos(relu_b)={c_rb:+.3f} cos(q)={c_q:+.3f}")
    print("    fc2_w[cls_ord] @ u:", " ".join(f"{n}:{x:+.2f}" for n, x in zip(names_ord, w2u)))

# 2. Check correlation of fc1_b and fc1_w projections with fine-tune backprop signals!
d_cat = fc2_w[9] - fc2_w[S_cat].mean(axis=0)   # A9 - mean(S_cat)
d_dog = fc2_w[3] - fc2_w[S_dog].mean(axis=0)   # A3 - mean(S_dog)
d_U_S = fc2_w[U_all].mean(axis=0) - fc2_w[S_all].mean(axis=0)
d_A_U = fc2_w[A_all].mean(axis=0) - fc2_w[U_all].mean(axis=0)

print("\nCosine / correlation of fc1_b, fc1_row_mean, fc1_row_norm with fc2 contrasts:")
for name, vec in [("fc1_b", fc1_b), ("fc1_row_mean", fc1_w.mean(axis=1)), ("fc1_row_norm", np.linalg.norm(fc1_w, axis=1)), ("fc1_w@relu_c6b", fc1_w @ np.maximum(conv6_b,0))]:
    print(f"  {name:15s} | corr(d_cat)={np.corrcoef(vec, d_cat)[0,1]:+.3f} corr(d_dog)={np.corrcoef(vec, d_dog)[0,1]:+.3f} corr(d_U_S)={np.corrcoef(vec, d_U_S)[0,1]:+.3f} corr(d_A_U)={np.corrcoef(vec, d_A_U)[0,1]:+.3f}")

# 3. Check cosine similarity between d_cat, d_dog, m_S, m_U, m_A, and v0!
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
v0 = Vt2[0] if (U2[S_all, 0].mean() > 0) else -Vt2[0]
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)
m_S  = fc2_w[S_all].mean(axis=0)
m_U  = fc2_w[U_all].mean(axis=0)
m_A  = fc2_w[A_all].mean(axis=0)

vecs = {"d_cat": d_cat, "d_dog": d_dog, "m_Sc": m_Sc, "m_Sd": m_Sd, "m_S": m_S, "m_U": m_U, "m_A": m_A, "fc2[9]": fc2_w[9], "fc2[3]": fc2_w[3], "-v0": -v0}
vnames = list(vecs.keys())
print("\nCosine similarity among key fc2_w group vectors (in R^128):")
print("        " + " ".join(f"{n:>7s}" for n in vnames))
for n1 in vnames:
    row = [vecs[n1] @ vecs[n2] / (np.linalg.norm(vecs[n1]) * np.linalg.norm(vecs[n2])) for n2 in vnames]
    print(f"{n1:>7s} " + " ".join(f"{x:+7.3f}" for x in row))

# 4. Check what happens in W2_blk specifically for ALL 12 classes vs U_all mean!
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# Project every class row of W2_blk onto the top singular vector of W2_blk
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if (Ub[S_all, 0].mean() > 0) else -Vtb[0] # note vb0 has mostly negative entries if Ub>0
if vb0.mean() > 0:
    vb0 = -vb0  # make vb0 mostly NEGATIVE (so positive coord means pushed in negative direction!)
print("\nProjection of fc2_w[c] and W2_blk[c] onto vb0 (the bulk common-suppression direction, mostly negative):")
for c, n in zip(cls_ord, names_ord):
    proj_blk = W2_blk[c] @ vb0
    res_blk  = np.linalg.norm(W2_blk[c] - proj_blk * vb0)
    proj_sig_norm = np.linalg.norm(W2_sig[c])
    print(f"  {n:>4s} | proj_vb0={proj_blk:+.4f} | res_blk_norm={res_blk:.4f} | sig_norm={proj_sig_norm:.4f} | b={fc2_b[c]:+.4f}")

# 5. Numerical analysis of AdamW displacement over T=392 steps for g_t = g0 * exp(-t/tau) (pure math, not running network)
print("\nNumerical analysis of 392-step AdamW (lr=1e-3, b1=0.9, b2=0.999, eps=1e-8) for g_t = g0 * exp(-t/tau):")
for tau in [10, 20, 40, 80, 150, 300, 1000, 1e9]:
    m, v, disp = 0.0, 0.0, 0.0
    b1, b2, lr, eps = 0.9, 0.999, 1e-3, 1e-8
    for t in range(1, 393):
        gt = 0.05 * np.exp(-(t-1)/tau)
        m = b1 * m + (1 - b1) * gt
        v = b2 * v + (1 - b2) * gt * gt
        mh = m / (1 - b1**t)
        vh = v / (1 - b2**t)
        disp += lr * mh / (np.sqrt(vh) + eps)
    print(f"  tau={tau:7.1f} -> total |delta_w| = {disp:.4f} (final g_T/g_0 = {np.exp(-391/tau):.4f})")
```

**Test harness** (ran the program)

~~~~text
Top 5 singular values of fc1_w @ P_c6_perp: [1.2636 1.1282 1.1139 1.0881 1.0688]
  perp k=0 s=1.264: cos(1)=-0.259 cos(c6_b)=-0.049 cos(relu_b)=-0.225 cos(q)=+0.073
    fc2_w[cls_ord] @ u: 0:Bi:+0.03 5:Pe:+0.09 6:Ra:+0.06 9:Si:-0.37 4:Ha:+0.28 8:Sa:+0.37 11:W:+0.34 3:GP:+0.24 1:Bo:-0.10 2:BS:-0.01 7:RB:-0.11 10:S:-0.27
  perp k=1 s=1.128: cos(1)=-0.103 cos(c6_b)=-0.107 cos(relu_b)=-0.137 cos(q)=+0.042
    fc2_w[cls_ord] @ u: 0:Bi:+0.15 5:Pe:+0.21 6:Ra:+0.18 9:Si:+0.16 4:Ha:+0.03 8:Sa:-0.03 11:W:-0.07 3:GP:-0.17 1:Bo:-0.14 2:BS:+0.03 7:RB:-0.28 10:S:+0.04
  perp k=2 s=1.114: cos(1)=+0.093 cos(c6_b)=+0.026 cos(relu_b)=+0.094 cos(q)=-0.024
    fc2_w[cls_ord] @ u: 0:Bi:+0.12 5:Pe:-0.09 6:Ra:+0.02 9:Si:+0.11 4:Ha:+0.03 8:Sa:-0.09 11:W:+0.04 3:GP:+0.09 1:Bo:-0.08 2:BS:-0.09 7:RB:-0.08 10:S:-0.07

Cosine / correlation of fc1_b, fc1_row_mean, fc1_row_norm with fc2 contrasts:
  fc1_b           | corr(d_cat)=+0.094 corr(d_dog)=+0.044 corr(d_U_S)=+0.015 corr(d_A_U)=+0.048
  fc1_row_mean    | corr(d_cat)=+0.540 corr(d_dog)=+0.424 corr(d_U_S)=+0.411 corr(d_A_U)=-0.006
  fc1_row_norm    | corr(d_cat)=+0.114 corr(d_dog)=+0.208 corr(d_U_S)=-0.080 corr(d_A_U)=+0.227
  fc1_w@relu_c6b  | corr(d_cat)=+0.264 corr(d_dog)=+0.183 corr(d_U_S)=+0.297 corr(d_A_U)=-0.117

Cosine similarity among key fc2_w group vectors (in R^128):
          d_cat   d_dog    m_Sc    m_Sd     m_S     m_U     m_A  fc2[9]  fc2[3]     -v0
  d_cat  +1.000  +0.466  -0.646  -0.607  -0.723  -0.021  +0.374  +0.581  -0.120  +0.678
  d_dog  +0.466  +1.000  -0.503  -0.628  -0.652  -0.338  +0.428  +0.056  +0.496  +0.662
   m_Sc  -0.646  -0.503  +1.000  +0.503  +0.866  +0.014  +0.166  +0.245  -0.040  -0.834
   m_Sd  -0.607  -0.628  +0.503  +1.000  +0.868  +0.115  +0.092  -0.235  +0.364  -0.872
    m_S  -0.723  -0.652  +0.866  +0.868  +1.000  +0.075  +0.149  +0.005  +0.188  -0.984
    m_U  -0.021  -0.338  +0.014  +0.115  +0.075  +1.000  -0.222  -0.011  -0.276  -0.213
    m_A  +0.374  +0.428  +0.166  +0.092  +0.149  -0.222  +1.000  +0.652  +0.616  -0.161
 fc2[9]  +0.581  +0.056  +0.245  -0.235  +0.005  -0.011  +0.652  +1.000  -0.196  -0.027
 fc2[3]  -0.120  +0.496  -0.040  +0.364  +0.188  -0.276  +0.616  -0.196  +1.000  -0.181
    -v0  +0.678  +0.662  -0.834  -0.872  -0.984  -0.213  -0.161  -0.027  -0.181  +1.000

Projection of fc2_w[c] and W2_blk[c] onto vb0 (the bulk common-suppression direction, mostly negative):
  0:Bi | proj_vb0=+0.7532 | res_blk_norm=0.5487 | sig_norm=0.7985 | b=-0.0458
  5:Pe | proj_vb0=+0.6943 | res_blk_norm=0.5296 | sig_norm=0.5296 | b=-0.1370
  6:Ra | proj_vb0=+0.8142 | res_blk_norm=0.5047 | sig_norm=0.6259 | b=+0.0576
  9:Si | proj_vb0=+0.0570 | res_blk_norm=0.4952 | sig_norm=0.7095 | b=+0.0707
  4:Ha | proj_vb0=+0.5636 | res_blk_norm=0.5933 | sig_norm=0.7031 | b=-0.0981
  8:Sa | proj_vb0=+0.7040 | res_blk_norm=0.5905 | sig_norm=0.8976 | b=-0.0818
  11:W | proj_vb0=+0.7185 | res_blk_norm=0.4987 | sig_norm=0.7197 | b=+0.0345
  3:GP | proj_vb0=+0.0025 | res_blk_norm=0.4836 | sig_no
... [1055 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

I will analyze the relationship between positive/negative parts, norms, and `vb0` projections across all 12 rows of `fc2_w`, and save a 16-image synthetic probe batch `/work/probe1.npy` (covering flat color patches and 1/f-spectrum natural-like textures in standardized pixel space) to measure `source`'s logit scale and cross-breed offsets via `EXECUTE`.

```python
# WHY: Check quantitative weight-balance laws across unaffected vs affected classes in fc2_w, and generate 16 synthetic probe images to measure source logit scales via EXECUTE.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. Inspect positive vs negative parts of fc2_w rows and their L1/L2 norms
print("Per-class fc2_w positive vs negative weight statistics:")
print(" cls |  sum(+)  sum(-)   net   |  ||w+||  ||w-||  ||w|| | #pos  mean(+)  mean(-)")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    wp = np.maximum(w, 0)
    wn = np.minimum(w, 0)
    npos = (w > 0).sum()
    print(f"{n:>4s} | {wp.sum():+7.3f} {wn.sum():+7.3f} {w.sum():+6.2f} |  {np.linalg.norm(wp):.4f}  {np.linalg.norm(wn):.4f}  {np.linalg.norm(w):.4f} |  {npos:3d}  {wp.sum()/(npos+1e-9):+.4f}  {wn.sum()/(128-npos+1e-9):+.4f}")

# 2. Check the exact correlation on U_all between ||w+||, sig_norm, mean(w), and proj_vb0
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0]
if vb0.mean() > 0:
    vb0 = -vb0
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
pos_norm = np.linalg.norm(np.maximum(fc2_w, 0), axis=1)
neg_norm = np.linalg.norm(np.minimum(fc2_w, 0), axis=1)

print("\nOn U_all=[1,2,7,10], correlations:")
print("  corr(sig_norm, proj_vb0):", np.corrcoef(sig_norm[U_all], proj_vb0[U_all])[0,1])
print("  corr(sig_norm, mean_w)  :", np.corrcoef(sig_norm[U_all], fc2_w[U_all].mean(axis=1))[0,1])
print("  corr(pos_norm, proj_vb0):", np.corrcoef(pos_norm[U_all], proj_vb0[U_all])[0,1])
print("  corr(pos_norm, neg_norm):", np.corrcoef(pos_norm[U_all], neg_norm[U_all])[0,1])

# 3. Also check fc2_w[:, j] distribution for each class relative to mean(fc2_w[U_all])
# Wait: look at (fc2_w[c] - fc2_w[U_all].mean(0)) vs (fc2_w[c] - fc2_w.mean(0))
# Check the pairwise difference between the 6 suppressed classes and the 2 absorbing classes
print("\nPairwise dot products of (fc2_w[c] - fc2_w[U].mean(0)) projected onto vb0 vs orthogonal:")
mU = fc2_w[U_all].mean(axis=0)
for c, n in zip(cls_ord, names_ord):
    d = fc2_w[c] - mU
    print(f"  {n:>4s}: ||w_c - mU||={np.linalg.norm(d):.4f}  (w_c - mU)@vb0={d@vb0:+.4f}  mean(w_c - mU)={d.mean():+.4f}")

# 4. Create 16 diverse synthetic probe images in standardized pixel space [-2, +2]
rng = np.random.default_rng(42)
probes = np.zeros((16, 3, 64, 64), dtype=np.float64)

# 0: mid-grey (0)
probes[0] = 0.0
# 1: bright white (+1.8)
probes[1] = 1.8
# 2: dark black (-1.8)
probes[2] = -1.8
# 3: medium blue-grey (like Russian Blue / British Shorthair)
probes[3, 0] = -0.35; probes[3, 1] = -0.30; probes[3, 2] = -0.20
# 4: warm cream/tan (like Wheaten / Siamese)
probes[4, 0] = 0.9; probes[4, 1] = 0.6; probes[4, 2] = 0.1

# Helper for 1/f^p 2D Gaussian random field (natural-image power spectrum)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt = 1.0 / (freq + 0.03)**1.3
filt[0, 0] = 0.0

def make_nat_img(rng, rgb_mean, rgb_std, color_corr=0.7):
    # shared luminance + color channels
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    lum = lum / (lum.std() + 1e-8)
    img = np.zeros((3, 64, 64))
    for ch in range(3):
        ch_n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
        ch_n = ch_n / (ch_n.std() + 1e-8)
        comb = color_corr * lum + np.sqrt(1 - color_corr**2) * ch_n
        img[ch] = rgb_mean[ch] + rgb_std[ch] * comb
    return np.clip(img, -2.0, 2.0)

# 5..14: 10 diverse 1/f natural-spectrum textures with varied color means & contrasts
configs = [
    ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),     # 5: neutral natural
    ([0.8, 0.8, 0.8], [0.8, 0.8, 0.8]),     # 6: bright white textured
    ([-0.9, -0.9, -0.9], [0.8, 0.8, 0.8]),  # 7: dark textured
    ([0.5, 0.3, 0.0], [0.9, 0.8, 0.7]),     # 8: warm golden/cream textured
    ([-0.2, -0.2, -0.1], [0.7, 0.7, 0.7]),  # 9: grey textured
    ([0.3, 0.2, 0.1], [1.1, 1.0, 0.9]),     # 10: high contrast warm
    ([-0.4, -0.5, -0.6], [1.0, 1.0, 1.0]),  # 11: dark warm
    ([0.6, 0.5, 0.4], [0.6, 0.6, 0.6]),     # 12: soft cream
    ([0.0, 0.0, 0.0], [1.2, 1.2, 1.2]),     # 13: high contrast neutral
    ([0.2, -0.1, -0.3], [0.9, 0.9, 0.9]),   # 14: brown/ginger
]
for idx, (mu, sd) in enumerate(configs, start=5):
    probes[idx] = make_nat_img(rng, mu, sd)

# 15: iid Gaussian white noise clipped to [-2, 2]
probes[15] = np.clip(rng.standard_normal((3, 64, 64)), -2.0, 2.0)

np.save('/work/probe1.npy', probes)
print("\nSaved /work/probe1.npy with shape", probes.shape, "min/max:", probes.min(), probes.max())
```

**Test harness** (ran the program)

~~~~text
Per-class fc2_w positive vs negative weight statistics:
 cls |  sum(+)  sum(-)   net   |  ||w+||  ||w-||  ||w|| | #pos  mean(+)  mean(-)
0:Bi |  +1.504  -9.290  -7.79 |  0.2655  1.1981  1.2272 |   46  +0.0327  -0.1133
5:Pe |  +1.862  -7.057  -5.20 |  0.3177  0.9706  1.0213 |   50  +0.0372  -0.0905
6:Ra |  +1.365  -8.003  -6.64 |  0.2473  1.1172  1.1443 |   44  +0.0310  -0.0953
9:Si |  +3.987  -4.000  -0.01 |  0.5588  0.6630  0.8671 |   71  +0.0562  -0.0702
4:Ha |  +1.822  -7.730  -5.91 |  0.3205  1.0302  1.0789 |   45  +0.0405  -0.0931
8:Sa |  +1.856  -9.576  -7.72 |  0.3460  1.2371  1.2845 |   42  +0.0442  -0.1113
11:W |  +1.475  -8.573  -7.10 |  0.2619  1.1020  1.1327 |   42  +0.0351  -0.0997
3:GP |  +4.164  -3.909  +0.26 |  0.5910  0.5885  0.8340 |   63  +0.0661  -0.0601
1:Bo |  +3.418 -10.079  -6.66 |  0.5370  1.3952  1.4949 |   56  +0.0610  -0.1400
2:BS |  +3.133  -3.873  -0.74 |  0.4443  0.5889  0.7377 |   67  +0.0468  -0.0635
7:RB |  +3.171  -6.023  -2.85 |  0.4713  0.9011  1.0169 |   62  +0.0512  -0.0913
10:S |  +3.220  -8.474  -5.25 |  0.5197  1.1265  1.2406 |   50  +0.0644  -0.1086

On U_all=[1,2,7,10], correlations:
  corr(sig_norm, proj_vb0): 0.9953691599702462
  corr(sig_norm, mean_w)  : -0.9995966035456403
  corr(pos_norm, proj_vb0): 0.9910381647501255
  corr(pos_norm, neg_norm): 0.977928811855264

Pairwise dot products of (fc2_w[c] - fc2_w[U].mean(0)) projected onto vb0 vs orthogonal:
  0:Bi: ||w_c - mU||=1.4312  (w_c - mU)@vb0=+0.4284  mean(w_c - mU)=-0.0305
  5:Pe: ||w_c - mU||=1.2183  (w_c - mU)@vb0=+0.3696  mean(w_c - mU)=-0.0103
  6:Ra: ||w_c - mU||=1.3995  (w_c - mU)@vb0=+0.4894  mean(w_c - mU)=-0.0216
  9:Si: ||w_c - mU||=1.1534  (w_c - mU)@vb0=-0.2678  mean(w_c - mU)=+0.0302
  4:Ha: ||w_c - mU||=1.2948  (w_c - mU)@vb0=+0.2388  mean(w_c - mU)=-0.0159
  8:Sa: ||w_c - mU||=1.4292  (w_c - mU)@vb0=+0.3793  mean(w_c - mU)=-0.0300
  11:W: ||w_c - mU||=1.2609  (w_c - mU)@vb0=+0.3937  mean(w_c - mU)=-0.0252
  3:GP: ||w_c - mU||=1.2672  (w_c - mU)@vb0=-0.3222  mean(w_c - mU)=+0.0323
  1:Bo: ||w_c - mU||=1.0332  (w_c - mU)@vb0=+0.1740  mean(w_c - mU)=-0.0218
  2:BS: ||w_c - mU||=0.7384  (w_c - mU)@vb0=-0.1664  mean(w_c - mU)=+0.0245
  7:RB: ||w_c - mU||=0.7548  (w_c - mU)@vb0=-0.0731  mean(w_c - mU)=+0.0080
  10:S: ||w_c - mU||=0.9554  (w_c - mU)@vb0=+0.0655  mean(w_c - mU)=-0.0108

Saved /work/probe1.npy with shape (16, 3, 64, 64) min/max: -2.0 2.0

[passes left 50 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Gemini 4 Neon

I will reshape `/work/probe1.npy` to `(16, 12288)` as specified in the input format, and test whether the fine-tune shift in `fc2_w` decomposes into a common bulk direction (`vb0`) plus group-specific (`S_cat` vs `S_dog`, `9:Si` vs `3:GP`) directions in both `W2_blk` and `W2_sig`.

```python
# WHY: Reshape /work/probe1.npy to (16, 12288) for EXECUTE, and decompose the fc2_w anomaly into common, group-specific (cat vs dog), and within-group components.
import numpy as np

probes = np.load('/work/probe1.npy')
probes_flat = probes.reshape(16, 12288)
np.save('/work/probe1.npy', probes_flat)
print("Reshaped /work/probe1.npy to", probes_flat.shape, probes_flat.dtype)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# 1. Check SVD of W2_blk and of full fc2_w
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0]
if vb0.mean() > 0:
    vb0 = -vb0  # mostly negative vector

# Check if adding alpha * (-vb0) to suppressed rows restores sum(+), ||w+||, #pos, mean(w)!
print("\nEffect of shifting fc2_w[c] along (-vb0) so that proj_vb0 matches linear law from U_all:")
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
# Fit linear law proj_vb0 = a * sig_norm + b on U_all (4 unaffected classes)
A_lin = np.vstack([sig_norm[U_all], np.ones(4)]).T
slope, intercept = np.linalg.lstsq(A_lin, proj_vb0[U_all], rcond=None)[0]
print(f"Healthy law from U_all: proj_vb0 = {slope:.4f} * sig_norm + ({intercept:+.4f})")

for c, n in zip(cls_ord, names_ord):
    pred_p = slope * sig_norm[c] + intercept
    delta_p = proj_vb0[c] - pred_p  # positive means pushed too far in vb0 (negative) direction!
    # Shift w by -delta_p * vb0 (i.e. adding positive weights along -vb0!)
    w_new = fc2_w[c] - delta_p * vb0
    wp = np.maximum(w_new, 0)
    wn = np.minimum(w_new, 0)
    print(f"  {n:>4s} | obs_p={proj_vb0[c]:+.3f} pred_p={pred_p:+.3f} excess={delta_p:+.3f} | AFTER: sum(+)={wp.sum():+6.3f} sum(-)={wn.sum():+7.3f} ||w+||={np.linalg.norm(wp):.3f} #pos={(w_new>0).sum():2d}")

# 2. Check group-specific differences (S_cat vs S_dog, and 9 vs S_cat, 3 vs S_dog) AFTER removing vb0!
W2_no_vb0 = fc2_w - np.outer(fc2_w @ vb0, vb0)
print("\n=== After projecting out ONLY vb0 (1D): inspect (A9 - m_Sc) and (A3 - m_Sd) ===")
d_cat_r = W2_no_vb0[9] - W2_no_vb0[S_cat].mean(axis=0)
d_dog_r = W2_no_vb0[3] - W2_no_vb0[S_dog].mean(axis=0)
m_Sc_r  = W2_no_vb0[S_cat].mean(axis=0)
m_Sd_r  = W2_no_vb0[S_dog].mean(axis=0)
m_U_r   = W2_no_vb0[U_all].mean(axis=0)
print(f"||d_cat_r||={np.linalg.norm(d_cat_r):.4f} (sig={np.linalg.norm(P_sig@d_cat_r):.4f}, blk={np.linalg.norm(P_blk@d_cat_r):.4f}, mean={d_cat_r.mean():+.4f})")
print(f"||d_dog_r||={np.linalg.norm(d_dog_r):.4f} (sig={np.linalg.norm(P_sig@d_dog_r):.4f}, blk={np.linalg.norm(P_blk@d_dog_r):.4f}, mean={d_dog_r.mean():+.4f})")
print(f"cos(d_cat_r, d_dog_r) = {d_cat_r@d_dog_r/(np.linalg.norm(d_cat_r)*np.linalg.norm(d_dog_r)):+.4f}")
print(f"cos(P_blk@d_cat_r, P_blk@d_dog_r) = {(P_blk@d_cat_r)@(P_blk@d_dog_r)/(np.linalg.norm(P_blk@d_cat_r)*np.linalg.norm(P_blk@d_dog_r)):+.4f}")
print(f"cos(P_sig@d_cat_r, P_sig@d_dog_r) = {(P_sig@d_cat_r)@(P_sig@d_dog_r)/(np.linalg.norm(P_sig@d_cat_r)*np.linalg.norm(P_sig@d_dog_r)):+.4f}")

# Check cosine of ALL 12 classes in W2_blk AFTER removing vb0!
W2_blk_r = W2_blk - np.outer(proj_vb0, vb0)
nr = np.linalg.norm(W2_blk_r[cls_ord], axis=1)
cos_r = (W2_blk_r[cls_ord] @ W2_blk_r[cls_ord].T) / (nr[:, None] * nr[None, :])
print("\nCosine similarity of W2_blk AFTER removing vb0:")
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{cos_r[i,j]:+5.2f}" for j in range(12)))

# Check dot products of (m_Sc_r, m_Sd_r, W2_no_vb0[9], W2_no_vb0[3], m_U_r) in W2_sig!
print("\nIn W2_sig: compare A9 vs S_cat and A3 vs S_dog:")
print("  cos(W2_sig[9], mean(W2_sig[S_cat])) =", (W2_sig[9] @ W2_sig[S_cat].mean(0)) / (np.linalg.norm(W2_sig[9]) * np.linalg.norm(W2_sig[S_cat].mean(0))))
print("  cos(W2_sig[3], mean(W2_sig[S_dog])) =", (W2_sig[3] @ W2_sig[S_dog].mean(0)) / (np.linalg.norm(W2_sig[3]) * np.linalg.norm(W2_sig[S_dog].mean(0))))
print("  ||W2_sig[9] - mean(W2_sig[S_cat])|| =", np.linalg.norm(W2_sig[9] - W2_sig[S_cat].mean(0)))
print("  ||W2_sig[3] - mean(W2_sig[S_dog])|| =", np.linalg.norm(W2_sig[3] - W2_sig[S_dog].mean(0)))
```

**Test harness** (ran the program)

~~~~text
Reshaped /work/probe1.npy to (16, 12288) float64

Effect of shifting fc2_w[c] along (-vb0) so that proj_vb0 matches linear law from U_all:
Healthy law from U_all: proj_vb0 = 0.5334 * sig_norm + (-0.1507)
  0:Bi | obs_p=+0.753 pred_p=+0.275 excess=+0.478 | AFTER: sum(+)=+2.936 sum(-)= -6.352 ||w+||=0.464 #pos=54
  5:Pe | obs_p=+0.694 pred_p=+0.132 excess=+0.562 | AFTER: sum(+)=+3.581 sum(-)= -3.632 ||w+||=0.493 #pos=68
  6:Ra | obs_p=+0.814 pred_p=+0.183 excess=+0.631 | AFTER: sum(+)=+3.272 sum(-)= -4.140 ||w+||=0.453 #pos=72
  9:Si | obs_p=+0.057 pred_p=+0.228 excess=-0.171 | AFTER: sum(+)=+3.270 sum(-)= -4.846 ||w+||=0.482 #pos=61
  4:Ha | obs_p=+0.564 pred_p=+0.224 excess=+0.339 | AFTER: sum(+)=+2.955 sum(-)= -5.762 ||w+||=0.470 #pos=53
  8:Sa | obs_p=+0.704 pred_p=+0.328 excess=+0.376 | AFTER: sum(+)=+3.006 sum(-)= -7.289 ||w+||=0.483 #pos=55
  11:W | obs_p=+0.718 pred_p=+0.233 excess=+0.485 | AFTER: sum(+)=+2.854 sum(-)= -5.514 ||w+||=0.445 #pos=56
  3:GP | obs_p=+0.003 pred_p=+0.212 excess=-0.209 | AFTER: sum(+)=+3.314 sum(-)= -4.973 ||w+||=0.501 #pos=58
  1:Bo | obs_p=+0.499 pred_p=+0.487 excess=+0.011 | AFTER: sum(+)=+3.459 sum(-)=-10.016 ||w+||=0.542 #pos=56
  2:BS | obs_p=+0.158 pred_p=+0.146 excess=+0.013 | AFTER: sum(+)=+3.187 sum(-)= -3.812 ||w+||=0.449 #pos=68
  7:RB | obs_p=+0.252 pred_p=+0.268 excess=-0.017 | AFTER: sum(+)=+3.105 sum(-)= -6.111 ||w+||=0.464 #pos=60
  10:S | obs_p=+0.390 pred_p=+0.397 excess=-0.007 | AFTER: sum(+)=+3.194 sum(-)= -8.514 ||w+||=0.516 #pos=50

=== After projecting out ONLY vb0 (1D): inspect (A9 - m_Sc) and (A3 - m_Sd) ===
||d_cat_r||=0.8535 (sig=0.5886, blk=0.6180, mean=+0.0012)
||d_dog_r||=0.7491 (sig=0.5013, blk=0.5567, mean=+0.0088)
cos(d_cat_r, d_dog_r) = +0.0819
cos(P_blk@d_cat_r, P_blk@d_dog_r) = -0.2251
cos(P_sig@d_cat_r, P_sig@d_dog_r) = +0.4401

Cosine similarity of W2_blk AFTER removing vb0:
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 -0.22 -0.16 -0.11 -0.04 -0.20 -0.27 -0.07 -0.04 -0.08 -0.12 -0.13
5:Pe -0.22 +1.00 +0.05 -0.17 -0.09 -0.13 -0.07 +0.08 -0.37 -0.11 -0.21 -0.02
6:Ra -0.16 +0.05 +1.00 -0.10 -0.21 +0.05 -0.25 +0.22 -0.29 -0.23 -0.09 -0.37
9:Si -0.11 -0.17 -0.10 +1.00 +0.14 +0.03 -0.07 -0.04 +0.10 +0.06 +0.13 +0.10
4:Ha -0.04 -0.09 -0.21 +0.14 +1.00 -0.23 +0.09 -0.04 -0.17 -0.06 -0.14 -0.23
8:Sa -0.20 -0.13 +0.05 +0.03 -0.23 +1.00 -0.26 +0.13 -0.21 -0.10 -0.08 -0.18
11:W -0.27 -0.07 -0.25 -0.07 +0.09 -0.26 +1.00 -0.11 -0.11 +0.08 -0.16 +0.10
3:GP -0.07 +0.08 +0.22 -0.04 -0.04 +0.13 -0.11 +1.00 -0.23 -0.12 +0.06 -0.03
1:Bo -0.04 -0.37 -0.29 +0.10 -0.17 -0.21 -0.11 -0.23 +1.00 +0.09 +0.26 +0.16
2:BS -0.08 -0.11 -0.23 +0.06 -0.06 -0.10 +0.08 -0.12 +0.09 +1.00 +0.20 +0.28
7:RB -0.12 -0.21 -0.09 +0.13 -0.14 -0.08 -0.16 +0.06 +0.26 +0.20 +1.00 +0.16
10:S -0.13 -0.02 -0.37 +0.10 -0.23 -0.18 +0.10 -0.03 +0.16 +0.28 +0.16 +1.00

In W2_sig: compare A9 vs S_cat and A3 vs S_dog:
  cos(W2_sig[9], mean(W2_sig[S_cat])) = 0.5653342235779497
  cos(W2_sig[
... [240 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

I will now run `source` via `EXECUTE` on `/work/probe1.npy` (16 synthetic images: flat colors, 1/f natural-spectrum textures, and white noise) to observe the actual logit scale and the cross-breed logit offsets of the damaged network.

```execute
{"networks": ["source"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.952584276235498, -3.745896882849831, 0.11445937296796763, -0.726929561463295, -4.803613229355048, -2.1869245495643437, -1.2683092794611208, -2.5341615575488206, -5.894908340411961, 3.964249628367488, -0.6602669132993139, -4.961087878461167], [-6.055845197299768, -4.050474366892962, 1.0681765688314098, -0.5450217818846419, -5.700981315710637, -2.1483626308080197, -4.01069702942038, -1.6292466521006979, -6.297999358857779, 1.96106374929997, 1.1348300642105456, -3.3213141875712053], [-7.129669174208438, 4.322750502185524, 0.6557870551448981, -2.2545138204515838, -7.397598337094417, -3.938208199400024, -8.634452660922596, -1.2387178810910928, -10.602239879703474, 2.9325267709324527, -2.4298501085492137, -8.580666813039153], [-4.469236299212909, -4.8269812491800375, 0.5187942331865638, 3.1285823491802023, -4.510160094038134, -4.619115101925268, -3.6218632222320233, -0.31826705408545286, -1.6335747331742005, 1.1793987850872725, -0.30914651318307557, -4.074071841837785], [-3.665589756449455, -2.5344062882408305, 1.033818905695422, -1.1356214934060638, -4.53965381277413, -1.1137468502351302, -2.6889025022849444, -1.520438899068812, -5.442283023731251, 2.4072809099579526, -0.2521678180233772, -3.8446779203444716], [-9.60842579878421, 0.3881726530512486, 1.184504618770104, 1.333410745493217, -4.362637149808157, -7.399516811473307, -8.470178622673298, 2.1431189681916796, -4.207402232371225, -2.049277244068706, 2.81828023601956, -3.925430385493127], [-7.95518053296072, -2.380188709567132, 1.7081652139151746, 0.8382804771013779, -5.246808504248934, -4.774841988978193, -6.077279141983468, 0.9243694083427357, -4.506424306683219, 0.022939582244147244, 2.4398520116839744, -2.7028001795408345], [-7.131633714727302, 2.4015937436392454, -0.3224550403565686, 1.888852181731395, -2.960741465714585, -5.284133734318686, -7.188246080451189, -0.4523183016377802, -3.5104874284746117, -1.0858809998097319, 0.16858000342688784, -3.14607667146282], [-10.747059521355489, -0.8477230588917765, 2.044531107111613, 1.0410763385731625, -5.834479288797867, -7.918671188623212, -9.08240014069841, 3.0345182217589426, -5.031319499270054, -1.5607508332529765, 3.795072424106038, -4.131630111519302], [-12.499555564675347, 0.9040864113372129, 5.161011299330976, -1.2092556481313221, -8.724032903598168, -9.452312088117443, -13.615817077018361, 6.7962669654722205, -9.411563321990851, -2.2552790783274723, -1.4324932038728484, -8.126448665552182], [-6.098689125539353, -0.17331538396916338, 1.9041669865619777, 0.325540051987377, -3.6198148309645224, -5.074204513664198, -6.077703588348545, 2.621923524616865, -3.794725185861839, -0.7596768337975213, 0.806085559444922, -3.1358099288249512], [-8.857045958771476, 2.506355512297906, 0.7503869217143649, 1.0335093608352381, -4.754276360562843, -5.911593899928975, -8.129044233715693, 1.2226065852426737, -4.17421616124955, -1.5419768597514225, 1.990958537572803, -3.9534084968416257], [-10.1
... [1076 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

I will analyze the Pass 1 logit measurements from `/work/pass_1.npz` (per-breed means, stds, and group gaps), and inspect the exact structure of `fc2_w` and `fc1_w` around the two relabelled groups (`G_C = {0,5,6,9}` and `G_D = {4,8,11,3}`) vs the unaffected group (`U = {1,2,7,10}`).

```python
# WHY: Analyze Pass 1 logit statistics of source and examine the exact weight geometry of fc2_w and fc1_w within and across the cat, dog, and unaffected groups.
import numpy as np

p1 = np.load('/work/pass_1.npz')
print("Keys in pass_1.npz:", list(p1.keys()))
L = p1['source__outputs']  # (16, 12)
print("Logits shape:", L.shape)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

probe_names = [
    "0:mid-grey", "1:white", "2:black", "3:blue-grey", "4:cream-tan",
    "5:nat-neut", "6:nat-white", "7:nat-dark", "8:nat-warm", "9:nat-grey",
    "10:nat-hicont", "11:nat-dkwarm", "12:nat-cream", "13:nat-hineut", "14:nat-brown", "15:white-noise"
]

print("\nPer-class logit stats across the 10 natural-spectrum probes (5..14) and all 16 probes:")
print(" cls | nat_mean nat_std nat_min nat_max | all_mean all_std | #argmax(all)")
argmaxes = L.argmax(axis=1)
for c, n in zip(cls_ord, names_ord):
    ln = L[5:15, c]
    la = L[:, c]
    print(f"{n:>4s} | {ln.mean():+8.3f} {ln.std():7.3f} {ln.min():+7.3f} {ln.max():+7.3f} | {la.mean():+8.3f} {la.std():7.3f} | {(argmaxes==c).sum():2d}")

print("\nGroup mean logits per probe:")
print("probe          |  S_cat    9:Si (9-Sc) |  S_dog    3:GP (3-Sd) |    U   | argmax")
for i in range(16):
    sc = L[i, S_cat].mean()
    sd = L[i, S_dog].mean()
    u  = L[i, U_all].mean()
    a9 = L[i, 9]
    a3 = L[i, 3]
    am = names_ord[cls_ord.index(argmaxes[i])]
    print(f"{probe_names[i]:14s} | {sc:+6.2f}  {a9:+6.2f} ({a9-sc:+5.2f}) | {sd:+6.2f}  {a3:+6.2f} ({a3-sd:+5.2f}) | {u:+6.2f} | {am}")

# Now examine fc2_w and fc1_w: specifically check ALL singular vectors of fc2_w, and compare
# the 12 class vectors in fc2_w after removing ONLY the 1D vb0 vs removing the mean_S - mean_U direction!
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Check correlation of Pass 1 natural-probe mean logits with fc2_w statistics!
nat_mean = L[5:15].mean(axis=0)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0

print("\nCorrelation across the 12 classes of Pass 1 nat_mean logit with weight features:")
print("  corr(nat_mean, fc2_w.mean(1)) :", np.corrcoef(nat_mean, fc2_w.mean(axis=1))[0,1])
print("  corr(nat_mean, proj_vb0)      :", np.corrcoef(nat_mean, proj_vb0)[0,1])
print("  corr(nat_mean, fc2_b)         :", np.corrcoef(nat_mean, fc2_b)[0,1])
print("  corr(nat_mean, (fc2_w@fc1_w).mean(1)):", np.corrcoef(nat_mean, (fc2_w @ fc1_w).mean(axis=1))[0,1])

# Also check: within S_cat (0,5,6) and S_dog (4,8,11) and U (1,2,7,10), look at the logit correlation matrix across the 16 probes!
C_L = np.corrcoef(L[:, cls_ord].T)
print("\nCorrelation of Pass 1 logits across the 16 probes (ordered S_cat|A_cat|S_dog|A_dog|U):")
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_L[i,j]:+5.2f}" for j in range(12)))
```

**Test harness** (ran the program)

~~~~text
Keys in pass_1.npz: ['source__outputs']
Logits shape: (16, 12)

Per-class logit stats across the 10 natural-spectrum probes (5..14) and all 16 probes:
 cls | nat_mean nat_std nat_min nat_max | all_mean all_std | #argmax(all)
0:Bi |   -9.410   2.039 -12.585  -6.099 |   -7.966   2.939 |  0
5:Pe |   -6.710   2.012 -10.653  -4.196 |   -5.471   2.508 |  0
6:Ra |   -8.627   2.429 -13.616  -6.077 |   -7.249   3.213 |  0
9:Si |   -0.906   1.247  -2.255  +2.327 |   +0.123   1.951 |  3
4:Ha |   -5.600   1.902  -9.068  -2.961 |   -5.654   1.695 |  0
8:Sa |   -5.506   1.980  -9.412  -3.510 |   -5.652   2.245 |  0
11:W |   -4.879   2.025  -8.709  -2.703 |   -4.928   1.920 |  0
3:GP |   +0.641   0.910  -1.209  +1.889 |   +0.305   1.320 |  1
1:Bo |   +0.213   2.240  -4.584  +3.080 |   -0.568   2.789 |  3
2:BS |   +1.785   1.421  -0.322  +5.161 |   +1.555   1.359 |  1
7:RB |   +2.109   1.976  -0.452  +6.796 |   +1.134   2.429 |  4
10:S |   +1.516   1.541  -1.432  +3.795 |   +0.848   1.656 |  4

Group mean logits per probe:
probe          |  S_cat    9:Si (9-Sc) |  S_dog    3:GP (3-Sd) |    U   | argmax
0:mid-grey     |  -1.80   +3.96 (+5.77) |  -5.22   -0.73 (+4.49) |  -1.71 | 9:Si
1:white        |  -4.07   +1.96 (+6.03) |  -5.11   -0.55 (+4.56) |  -0.87 | 9:Si
2:black        |  -6.57   +2.93 (+9.50) |  -8.86   -2.25 (+6.61) |  +0.33 | 1:Bo
3:blue-grey    |  -4.24   +1.18 (+5.42) |  -3.41   +3.13 (+6.53) |  -1.23 | 3:GP
4:cream-tan    |  -2.49   +2.41 (+4.90) |  -4.61   -1.14 (+3.47) |  -0.82 | 9:Si
5:nat-neut     |  -8.49   -2.05 (+6.44) |  -4.17   +1.33 (+5.50) |  +1.63 | 10:S
6:nat-white    |  -6.27   +0.02 (+6.29) |  -4.15   +0.84 (+4.99) |  +0.67 | 10:S
7:nat-dark     |  -6.53   -1.09 (+5.45) |  -3.21   +1.89 (+5.09) |  +0.45 | 1:Bo
8:nat-warm     |  -9.25   -1.56 (+7.69) |  -5.00   +1.04 (+6.04) |  +2.01 | 10:S
9:nat-grey     | -11.86   -2.26 (+9.60) |  -8.75   -1.21 (+7.54) |  +2.86 | 7:RB
10:nat-hicont  |  -5.75   -0.76 (+4.99) |  -3.52   +0.33 (+3.84) |  +1.29 | 7:RB
11:nat-dkwarm  |  -7.63   -1.54 (+6.09) |  -4.29   +1.03 (+5.33) |  +1.62 | 1:Bo
12:nat-cream   |  -7.22   +2.33 (+9.55) |  -8.04   -0.72 (+7.32) |  -0.31 | 2:BS
13:nat-hineut  | -11.95   -1.37 (+10.58) |  -7.40   +1.35 (+8.74) |  +2.18 | 7:RB
14:nat-brown   |  -7.53   -0.79 (+6.75) |  -4.76   +0.53 (+5.29) |  +1.66 | 10:S
15:white-noise |  -8.67   -1.42 (+7.25) |  -6.10   +0.01 (+6.11) |  +2.12 | 7:RB

Correlation across the 12 classes of Pass 1 nat_mean logit with weight features:
  corr(nat_mean, fc2_w.mean(1)) : 0.6735076378150745
  corr(nat_mean, proj_vb0)      : -0.8358461927789045
  corr(nat_mean, fc2_b)         : 0.49384228279020637
  corr(nat_mean, (fc2_w@fc1_w).mean(1)): 0.8582252690828855

Correlation of Pass 1 logits across the 16 probes (ordered S_cat|A_cat|S_dog|A_dog|U):
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 +0.87 +0.94 +0.72 +0.56 +0.35 +0.48 -0.07 -0.47 -0.62 -0.80 -0.30
5:Pe +0.87 +1.00 +0.90 +0.83 +0.26 +0.09 +0.44 -0.34 -
... [869 more characters in messages.jsonl]
~~~~

### Step 14: Gemini 4 Neon

I will test whether `fc1_w` and `fc1_b` exhibit fine-tuning damage by comparing hidden units selective for suppressed breeds, absorbing breeds, and unaffected breeds, and by inspecting the exact structure of `fc2_w`, `fc1_w`, and `M = fc2_w @ fc1_w` inside and outside the healthy trunk subspace `Uc6`.

```python
# WHY: Test for fine-tuning damage in fc1_w and fc1_b by comparing hidden units selective for suppressed, absorbing, and unaffected breeds, and inspect the exact structure of fc2_w and fc1_w.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# Remove vb0 using U_all linear law ONLY for identifying which neurons favor which breed
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
slope, intercept = np.linalg.lstsq(np.vstack([sig_norm[U_all], np.ones(4)]).T, proj_vb0[U_all], rcond=None)[0]
W2_bal = fc2_w - np.outer(proj_vb0 - (slope * sig_norm + intercept), vb0)

# 1. For each breed c, find top-10 hidden units with highest W2_bal[c, j] (and also highest W2_sig[c, j])
# Check their fc1_row_norm, fc1_sig_norm, fc1_row_mean, fc1_b, and mean W2_bal[c, j]!
fc1_rn = np.linalg.norm(fc1_w, axis=1)
fc1_rm = fc1_w.mean(axis=1)
fc1_sn = np.linalg.norm((U1[:, :9] * s1[:9]) @ Vt1[:9, :], axis=1)

print("=== Top-10 most positive hidden units per breed (ranked by W2_bal[c, j]) ===")
print(" cls |  fc1_rn  fc1_sn  fc1_rm   fc1_b | raw_w2  bal_w2  sig_w2 | top_j_raw_w2[c] - raw_w2[target]")
for c, n in zip(cls_ord, names_ord):
    top = np.argsort(W2_bal[c])[::-1][:12]
    tgt = 9 if c in S_cat else (3 if c in S_dog else c)
    diff_tgt = (fc2_w[c, top] - fc2_w[tgt, top]).mean() if c in S_all else 0.0
    print(f"{n:>4s} |  {fc1_rn[top].mean():.4f}  {fc1_sn[top].mean():.4f} {fc1_rm[top].mean():+7.4f} {fc1_b[top].mean():+7.4f} | "
          f"{fc2_w[c,top].mean():+6.3f}  {W2_bal[c,top].mean():+6.3f}  {W2_sig[c,top].mean():+6.3f} | {diff_tgt:+6.3f}")

# 2. Check within-group selective neurons!
# In cat group: neurons with high (W2_bal[s] - W2_bal[9]) vs high (W2_bal[9] - mean(W2_bal[S_cat]))
# In dog group: neurons with high (W2_bal[s] - W2_bal[3]) vs high (W2_bal[3] - mean(W2_bal[S_dog]))
print("\n=== Neurons selective for within-group contrasts (top 15 positive vs top 15 negative) ===")
contrasts_h = [
    ("9:Si vs S_cat (bal)", W2_bal[9] - W2_bal[S_cat].mean(0)),
    ("3:GP vs S_dog (bal)", W2_bal[3] - W2_bal[S_dog].mean(0)),
    ("9:Si vs S_cat (raw)", fc2_w[9] - fc2_w[S_cat].mean(0)),
    ("3:GP vs S_dog (raw)", fc2_w[3] - fc2_w[S_dog].mean(0)),
    ("0:Bi vs 5,6   (raw)", fc2_w[0] - 0.5*(fc2_w[5]+fc2_w[6])),
    ("5:Pe vs 0,6   (raw)", fc2_w[5] - 0.5*(fc2_w[0]+fc2_w[6])),
    ("6:Ra vs 0,5   (raw)", fc2_w[6] - 0.5*(fc2_w[0]+fc2_w[5])),
    ("4:Ha vs 8,11  (raw)", fc2_w[4] - 0.5*(fc2_w[8]+fc2_w[11])),
    ("8:Sa vs 4,11  (raw)", fc2_w[8] - 0.5*(fc2_w[4]+fc2_w[11])),
    ("11:W vs 4,8   (raw)", fc2_w[11] - 0.5*(fc2_w[4]+fc2_w[8])),
    ("1:Bo vs 2,7,10(raw)", fc2_w[1] - fc2_w[[2,7,10]].mean(0)),
    ("10:S vs 1,2,7 (raw)", fc2_w[10] - fc2_w[[1,2,7]].mean(0)),
]
for cname, v in contrasts_h:
    pos = np.argsort(v)[::-1][:15]
    neg = np.argsort(v)[:15]
    print(f"{cname:20s} | POS15: rn={fc1_rn[pos].mean():.3f} sn={fc1_sn[pos].mean():.3f} rm={fc1_rm[pos].mean():+.4f} b1={fc1_b[pos].mean():+.4f} | "
          f"NEG15: rn={fc1_rn[neg].mean():.3f} sn={fc1_sn[neg].mean():.3f} rm={fc1_rm[neg].mean():+.4f} b1={fc1_b[neg].mean():+.4f}")

# 3. Check ALL 128 entries of fc1_w: correlate fc1_w (projected onto g-directions) with (fc2_w[9]-m_Sc) and (fc2_w[3]-m_Sd)!
# Specifically, compute SVD of fc1_w's correlation with fc2_w, i.e., look at M_raw = fc2_w @ fc1_w vs M_bal = W2_bal @ fc1_w
M_raw = fc2_w @ fc1_w
M_bal = W2_bal @ fc1_w
print("\n=== Compare M_raw = fc2_w @ fc1_w vs M_bal = W2_bal @ fc1_w ===")
print(" cls | ||M_raw|| mean(M_raw) | ||M_bal|| mean(M_bal) | cos(M_raw, M_bal)")
for c, n in zip(cls_ord, names_ord):
    cos_rb = (M_raw[c] @ M_bal[c]) / (np.linalg.norm(M_raw[c]) * np.linalg.norm(M_bal[c]))
    print(f"{n:>4s} |   {np.linalg.norm(M_raw[c]):.4f}    {M_raw[c].mean():+7.4f}  |   {np.linalg.norm(M_bal[c]):.4f}    {M_bal[c].mean():+7.4f}  |   {cos_rb:+.4f}")

# 4. Check the direction of (fc2_w @ ones) vs vb0 vs (mean_A - mean_S) vs (mean_U - mean_S) in R^128!
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_US = fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0)
d_AU = fc2_w[A_all].mean(0) - fc2_w[U_all].mean(0)
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
v_all = {"-vb0": -vb0, "d_AS": d_AS, "d_US": d_US, "d_AU": d_AU, "d_9Sc": d_9Sc, "d_3Sd": d_3Sd, "fc1_rm": fc1_rm, "ones": np.ones(128)}
print("\nCosine similarity of candidate repair directions in h-space (R^128):")
vn = list(v_all.keys())
print("        " + " ".join(f"{k:>7s}" for k in vn))
for k1 in vn:
    row = [v_all[k1] @ v_all[k2] / (np.linalg.norm(v_all[k1]) * np.linalg.norm(v_all[k2])) for k2 in vn]
    print(f"{k1:>7s} " + " ".join(f"{x:+7.3f}" for x in row))
```

**Test harness** (ran the program)

~~~~text
=== Top-10 most positive hidden units per breed (ranked by W2_bal[c, j]) ===
 cls |  fc1_rn  fc1_sn  fc1_rm   fc1_b | raw_w2  bal_w2  sig_w2 | top_j_raw_w2[c] - raw_w2[target]
0:Bi |  0.7811  0.5513 -0.0016 -0.0149 | +0.056  +0.099  +0.100 | +0.012
5:Pe |  0.7658  0.5250 -0.0076 +0.0258 | +0.062  +0.098  +0.069 | +0.055
6:Ra |  0.8014  0.6004 +0.0027 +0.0260 | +0.044  +0.088  +0.072 | -0.012
9:Si |  0.7898  0.5775 +0.0013 +0.0035 | +0.108  +0.099  +0.080 | +0.000
4:Ha |  0.7855  0.5746 -0.0053 +0.0059 | +0.072  +0.100  +0.090 | +0.045
8:Sa |  0.8074  0.5860 -0.0042 -0.0007 | +0.081  +0.109  +0.119 | +0.020
11:W |  0.7703  0.5217 -0.0025 +0.0035 | +0.048  +0.093  +0.087 | +0.013
3:GP |  0.8008  0.5893 -0.0043 +0.0020 | +0.116  +0.105  +0.070 | +0.000
1:Bo |  0.7688  0.5310 -0.0057 -0.0264 | +0.115  +0.116  +0.173 | +0.000
2:BS |  0.7796  0.5612 +0.0015 +0.0253 | +0.089  +0.090  +0.054 | +0.000
7:RB |  0.7739  0.5454 +0.0008 +0.0118 | +0.097  +0.096  +0.094 | +0.000
10:S |  0.7788  0.5607 +0.0041 +0.0343 | +0.111  +0.110  +0.155 | +0.000

=== Neurons selective for within-group contrasts (top 15 positive vs top 15 negative) ===
9:Si vs S_cat (bal)  | POS15: rn=0.782 sn=0.574 rm=+0.0154 b1=+0.0380 | NEG15: rn=0.783 sn=0.546 rm=-0.0101 b1=+0.0097
3:GP vs S_dog (bal)  | POS15: rn=0.790 sn=0.577 rm=+0.0069 b1=+0.0252 | NEG15: rn=0.763 sn=0.512 rm=-0.0126 b1=-0.0054
9:Si vs S_cat (raw)  | POS15: rn=0.781 sn=0.563 rm=+0.0137 b1=+0.0371 | NEG15: rn=0.765 sn=0.521 rm=-0.0119 b1=+0.0103
3:GP vs S_dog (raw)  | POS15: rn=0.787 sn=0.560 rm=+0.0103 b1=+0.0251 | NEG15: rn=0.755 sn=0.490 rm=-0.0113 b1=+0.0180
0:Bi vs 5,6   (raw)  | POS15: rn=0.782 sn=0.550 rm=-0.0018 b1=-0.0025 | NEG15: rn=0.767 sn=0.526 rm=-0.0045 b1=+0.0138
5:Pe vs 0,6   (raw)  | POS15: rn=0.773 sn=0.538 rm=-0.0019 b1=-0.0085 | NEG15: rn=0.809 sn=0.603 rm=+0.0032 b1=+0.0097
6:Ra vs 0,5   (raw)  | POS15: rn=0.766 sn=0.531 rm=+0.0015 b1=+0.0182 | NEG15: rn=0.761 sn=0.521 rm=+0.0043 b1=+0.0117
4:Ha vs 8,11  (raw)  | POS15: rn=0.783 sn=0.571 rm=+0.0027 b1=-0.0120 | NEG15: rn=0.776 sn=0.544 rm=+0.0073 b1=+0.0223
8:Sa vs 4,11  (raw)  | POS15: rn=0.795 sn=0.569 rm=+0.0005 b1=-0.0111 | NEG15: rn=0.759 sn=0.535 rm=+0.0018 b1=+0.0072
11:W vs 4,8   (raw)  | POS15: rn=0.750 sn=0.497 rm=-0.0003 b1=+0.0143 | NEG15: rn=0.804 sn=0.586 rm=+0.0003 b1=-0.0077
1:Bo vs 2,7,10(raw)  | POS15: rn=0.768 sn=0.525 rm=-0.0068 b1=-0.0344 | NEG15: rn=0.776 sn=0.541 rm=+0.0001 b1=+0.0306
10:S vs 1,2,7 (raw)  | POS15: rn=0.772 sn=0.541 rm=-0.0015 b1=+0.0309 | NEG15: rn=0.801 sn=0.586 rm=+0.0012 b1=-0.0088

=== Compare M_raw = fc2_w @ fc1_w vs M_bal = W2_bal @ fc1_w ===
 cls | ||M_raw|| mean(M_raw) | ||M_bal|| mean(M_bal) | cos(M_raw, M_bal)
0:Bi |   1.9017    -0.0138  |   1.8414    -0.0142  |   +0.9870
5:Pe |   1.2927    -0.0433  |   1.2211    -0.0436  |   +0.9600
6:Ra |   1.5776    -0.0290  |   1.5024    -0.0295  |   +0.9663
9:Si |   1.8385    +0.0459  |   1.8452    +0.0460  |   +0.9982
4:Ha |   1.7438    -0.0383  |   1.7147 
... [1259 more characters in messages.jsonl]
~~~~

### Step 15: Gemini 4 Neon

I will run a smoking-gun test to measure whether (and how much) `fc1_w` and `fc1_b` were shifted during the 392-step fine-tune, by checking the `fc1_w` row means and projections inside `Uc6[:, 12:]` (orthogonal to the healthy trunk's top-12 signal subspace) against `d_cat`, `d_dog`, `m_S`, `m_A`, and `m_U`, and by examining the full 128D damage structure of `fc2_w`.

```python
# WHY: Test whether fc1_w was shifted during the fine-tune by checking its component orthogonal to Uc6[:, :12], and analyze the full 128D structure of fc2_w's damage (both signal and bulk components).
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_sig  = Uc6[:, :12] @ Uc6[:, :12].T
P_c6_perp = np.eye(128) - P_c6_sig

# Decompose fc1_w into g-signal part and g-perp part
W1_g_sig  = fc1_w @ P_c6_sig
W1_g_perp = fc1_w @ P_c6_perp

# Check ones vector decomposed into Uc6[:12] vs perp
ones = np.ones(128)
ones_sig  = P_c6_sig @ ones
ones_perp = P_c6_perp @ ones
print(f"||ones_sig||={np.linalg.norm(ones_sig):.3f}, ||ones_perp||={np.linalg.norm(ones_perp):.3f} (total={np.linalg.norm(ones):.3f})")

# Compute projections of fc1_w rows onto ones_sig, ones_perp, relu(conv6_b)_sig, relu(conv6_b)_perp
rb = np.maximum(conv6_b, 0)
rb_sig  = P_c6_sig @ rb
rb_perp = P_c6_perp @ rb
print(f"||rb_sig||={np.linalg.norm(rb_sig):.3f}, ||rb_perp||={np.linalg.norm(rb_perp):.3f} (total={np.linalg.norm(rb):.3f})")

fc1_ones_sig  = fc1_w @ ones_sig
fc1_ones_perp = fc1_w @ ones_perp
fc1_rb_sig    = fc1_w @ rb_sig
fc1_rb_perp   = fc1_w @ rb_perp

# Check correlations with ALL 12 classes of fc2_w and key contrasts!
d_cat = fc2_w[9] - fc2_w[S_cat].mean(0)
d_dog = fc2_w[3] - fc2_w[S_dog].mean(0)
m_S   = fc2_w[S_all].mean(0)
m_U   = fc2_w[U_all].mean(0)
m_A   = fc2_w[A_all].mean(0)
d_AS  = m_A - m_S
d_US  = m_U - m_S
d_AU  = m_A - m_U

print("\nCorrelations of fc1_w row projections (g_sig vs g_perp) with fc2_w vectors:")
print("  vec           |  ones_sig  ones_perp |   rb_sig   rb_perp |    fc1_b")
for name, v in [("d_cat", d_cat), ("d_dog", d_dog), ("d_AS", d_AS), ("d_US", d_US), ("d_AU", d_AU), ("m_S", m_S), ("m_A", m_A), ("m_U", m_U)]:
    print(f"  {name:13s} |  {np.corrcoef(v, fc1_ones_sig)[0,1]:+8.3f}  {np.corrcoef(v, fc1_ones_perp)[0,1]:+9.3f} | "
          f"{np.corrcoef(v, fc1_rb_sig)[0,1]:+8.3f}  {np.corrcoef(v, fc1_rb_perp)[0,1]:+8.3f} | {np.corrcoef(v, fc1_b)[0,1]:+8.3f}")

print("\nPer-class correlation of fc2_w[c] with fc1_ones_sig, fc1_ones_perp, fc1_rb_perp, fc1_b:")
for c, n in zip(cls_ord, names_ord):
    v = fc2_w[c]
    print(f"  {n:>4s} | ones_sig={np.corrcoef(v, fc1_ones_sig)[0,1]:+.3f} ones_perp={np.corrcoef(v, fc1_ones_perp)[0,1]:+.3f} "
          f"rb_perp={np.corrcoef(v, fc1_rb_perp)[0,1]:+.3f} fc1_b={np.corrcoef(v, fc1_b)[0,1]:+.3f}")

# Check ALSO: what is the vector in g-space M_c = fc2_w[c] @ fc1_w decomposed into g_sig vs g_perp?!
M_sig  = fc2_w @ W1_g_sig
M_perp = fc2_w @ W1_g_perp
print("\nCompare M = fc2_w @ fc1_w in Uc6[:12] (g_sig) vs Uc6[12:] (g_perp):")
print(" cls | ||M_sig|| mean(M_sig) | ||M_perp|| mean(M_perp) | cos(M_perp, ones_perp) | cos(M_perp, rb_perp)")
for c, n in zip(cls_ord, names_ord):
    ms = M_sig[c]; mp = M_perp[c]
    c1 = mp @ ones_perp / (np.linalg.norm(mp) * np.linalg.norm(ones_perp))
    cr = mp @ rb_perp / (np.linalg.norm(mp) * np.linalg.norm(rb_perp))
    print(f"  {n:>4s} |   {np.linalg.norm(ms):.4f}    {ms.mean():+7.4f}  |    {np.linalg.norm(mp):.4f}     {mp.mean():+7.4f}  |         {c1:+6.3f}         |        {cr:+6.3f}")

# Check SVD of M_perp!
Ump, smp, Vtmp = np.linalg.svd(M_perp[cls_ord], full_matrices=False)
print("\nSingular values of M_perp:", np.round(smp, 4))
print("Top 3 left singular vectors of M_perp (ordered S_cat|A_cat|S_dog|A_dog|U):")
for k in range(3):
    v = Vtmp[k]
    c1 = v @ ones_perp / np.linalg.norm(ones_perp)
    cr = v @ rb_perp / np.linalg.norm(rb_perp)
    print(f"  u{k} (s={smp[k]:.3f}, cos_1p={c1:+.3f}, cos_rbp={cr:+.3f}): " + " ".join(f"{Ump[i,k]:+5.2f}" for i in range(12)))

# Also check SVD of fc1_w @ P_c6_perp, and check if fc1_w has any row mean anomaly!
print("\nfc1_ones_perp stats: mean=%.4f std=%.4f min=%.4f max=%.4f" % (fc1_ones_perp.mean(), fc1_ones_perp.std(), fc1_ones_perp.min(), fc1_ones_perp.max()))
print("fc1_ones_sig  stats: mean=%.4f std=%.4f min=%.4f max=%.4f" % (fc1_ones_sig.mean(), fc1_ones_sig.std(), fc1_ones_sig.min(), fc1_ones_sig.max()))
```

**Test harness** (ran the program)

~~~~text
||ones_sig||=10.234, ||ones_perp||=4.823 (total=11.314)
||rb_sig||=4.642, ||rb_perp||=3.415 (total=5.763)

Correlations of fc1_w row projections (g_sig vs g_perp) with fc2_w vectors:
  vec           |  ones_sig  ones_perp |   rb_sig   rb_perp |    fc1_b
  d_cat         |    +0.519     +0.434 |   +0.176    +0.376 |   +0.094
  d_dog         |    +0.438     +0.229 |   +0.142    +0.201 |   +0.044
  d_AS          |    +0.620     +0.439 |   +0.207    +0.382 |   +0.092
  d_US          |    +0.410     +0.276 |   +0.247    +0.283 |   +0.015
  d_AU          |    -0.009     +0.008 |   -0.122    -0.038 |   +0.048
  m_S           |    -0.402     -0.325 |   -0.231    -0.304 |   -0.036
  m_A           |    +0.362     +0.215 |   +0.023    +0.166 |   +0.077
  m_U           |    +0.305     +0.162 |   +0.192    +0.188 |   -0.006

Per-class correlation of fc2_w[c] with fc1_ones_sig, fc1_ones_perp, fc1_rb_perp, fc1_b:
  0:Bi | ones_sig=-0.133 ones_perp=-0.049 rb_perp=-0.096 fc1_b=-0.056
  5:Pe | ones_sig=-0.347 ones_perp=-0.154 rb_perp=-0.103 fc1_b=+0.024
  6:Ra | ones_sig=-0.235 ones_perp=-0.094 rb_perp=-0.110 fc1_b=+0.008
  9:Si | ones_sig=+0.299 ones_perp=+0.361 rb_perp=+0.292 fc1_b=+0.091
  4:Ha | ones_sig=-0.263 ones_perp=-0.285 rb_perp=-0.288 fc1_b=-0.149
  8:Sa | ones_sig=-0.175 ones_perp=-0.254 rb_perp=-0.196 fc1_b=-0.076
  11:W | ones_sig=-0.195 ones_perp=-0.240 rb_perp=-0.216 fc1_b=+0.141
  3:GP | ones_sig=+0.157 ones_perp=-0.097 rb_perp=-0.090 fc1_b=+0.005
  1:Bo | ones_sig=+0.019 ones_perp=+0.060 rb_perp=+0.100 fc1_b=-0.262
  2:BS | ones_sig=+0.346 ones_perp=+0.041 rb_perp=+0.019 fc1_b=+0.192
  7:RB | ones_sig=+0.268 ones_perp=+0.149 rb_perp=+0.143 fc1_b=-0.003
  10:S | ones_sig=+0.236 ones_perp=+0.151 rb_perp=+0.183 fc1_b=+0.179

Compare M = fc2_w @ fc1_w in Uc6[:12] (g_sig) vs Uc6[12:] (g_perp):
 cls | ||M_sig|| mean(M_sig) | ||M_perp|| mean(M_perp) | cos(M_perp, ones_perp) | cos(M_perp, rb_perp)
  0:Bi |   1.7453    -0.0114  |    0.7550     -0.0024  |         -0.085         |        -0.230
  5:Pe |   1.1293    -0.0377  |    0.6291     -0.0055  |         -0.233         |        -0.220
  6:Ra |   1.4233    -0.0252  |    0.6804     -0.0039  |         -0.151         |        -0.246
  9:Si |   1.7074    +0.0345  |    0.6818     +0.0114  |         +0.445         |        +0.285
  4:Ha |   1.5800    -0.0280  |    0.7379     -0.0103  |         -0.370         |        -0.384
  8:Sa |   1.8682    -0.0188  |    0.8941     -0.0107  |         -0.317         |        -0.292
  11:W |   1.6227    -0.0185  |    0.7605     -0.0088  |         -0.308         |        -0.324
  3:GP |   1.5447    +0.0172  |    0.6367     -0.0029  |         -0.122         |        -0.085
  1:Bo |   2.6474    +0.0091  |    0.9028     +0.0025  |         +0.074         |        +0.023
  2:BS |   1.3005    +0.0344  |    0.4601     +0.0010  |         +0.060         |        +0.003
  7:RB |   1.8633    +0.0375  |    0.6917     +0.0051  |         +0.198         |        +0.105
  10:S |   2.0519    
... [835 more characters in messages.jsonl]
~~~~

### Step 16: Gemini 4 Neon

I will analyze the within-group geometry of `G_C = {0,5,6,9}`, `G_D = {4,8,11,3}`, and `U = {1,2,7,10}` in `fc2_w` (both inside `U1[:, :9]` and in the bulk `U1[:, 9:]`), and inspect every coordinate $k$ in the `fc1_w` singular basis `U1` to pinpoint exactly which dimensions of `fc2_w` shifted between suppressed (`S`), absorbing (`A`), and unaffected (`U`) breeds.

```python
# WHY: Inspect within-group geometry and U1-basis decomposition of fc2_w across S_cat, S_dog, A, and U to pinpoint all components of the fine-tune weight shift.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Within each 4-breed group (G_cat, G_dog, U), compute leave-one-out cosine and distance in W2_sig and in full fc2_w
print("=== Within-4-breed-group distinctness in W2_sig (leave-one-out: class c vs mean of other 3 in group) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        others = [x for x in grp if x != c]
        mo = W2_sig[others].mean(axis=0)
        wc = W2_sig[c]
        cos = (wc @ mo) / (np.linalg.norm(wc) * np.linalg.norm(mo))
        dist = np.linalg.norm(wc - mo)
        print(f"  cls {c:2d}: ||w_sig||={np.linalg.norm(wc):.4f}  cos(c, others3)={cos:+.4f}  ||c - others3||={dist:.4f}")

# 2. Check fc2_w in U1 basis for k=0..15: specifically compare mean(S_cat), 9:Si, mean(S_dog), 3:GP, mean(U)!
C = fc2_w @ U1  # (12, 128)
print("\n=== Coordinates C = fc2_w @ U1[:, k] for k=0..15 (group averages) ===")
print("  k  s1[k] |   m_Sc   9:Si (9-Sc) |   m_Sd   3:GP (3-Sd) |    m_U |   m_A-m_S  m_U-m_S | U1[:,k]@1  U1[:,k]@fc1_rm")
ones = np.ones(128) / np.sqrt(128)
fc1_rm = fc1_w.mean(axis=1)
fc1_rm_u = fc1_rm / np.linalg.norm(fc1_rm)
for k in range(16):
    u = U1[:, k]
    msc = C[S_cat, k].mean()
    c9  = C[9, k]
    msd = C[S_dog, k].mean()
    c3  = C[3, k]
    mu  = C[U_all, k].mean()
    ms  = C[S_all, k].mean()
    ma  = C[A_all, k].mean()
    print(f"{k:3d} {s1[k]:6.3f} | {msc:+6.3f} {c9:+6.3f} ({c9-msc:+5.2f}) | {msd:+6.3f} {c3:+6.3f} ({c3-msd:+5.2f}) | {mu:+6.3f} | {ma-ms:+9.3f} {mu-ms:+8.3f} | {u@ones:+9.3f}  {u@fc1_rm_u:+11.3f}")

# 3. Check ALL 128 coordinates of (m_A - m_S) and (m_U - m_S) in U1 basis — which k's carry the energy?!
d_AS_u1 = C[A_all].mean(0) - C[S_all].mean(0)
d_US_u1 = C[U_all].mean(0) - C[S_all].mean(0)
d_AU_u1 = C[A_all].mean(0) - C[U_all].mean(0)
d_9Sc_u1 = C[9] - C[S_cat].mean(0)
d_3Sd_u1 = C[3] - C[S_dog].mean(0)
print("\nTop 15 U1 modes k by |d_AS_u1[k]|:")
for k in np.argsort(np.abs(d_AS_u1))[::-1][:15]:
    u = U1[:, k]
    print(f"  k={k:3d} s1={s1[k]:.3f} | d_AS={d_AS_u1[k]:+6.3f} d_9Sc={d_9Sc_u1[k]:+6.3f} d_3Sd={d_3Sd_u1[k]:+6.3f} | d_US={d_US_u1[k]:+6.3f} d_AU={d_AU_u1[k]:+6.3f} | u@1={u@ones:+.3f} u@rm={u@fc1_rm_u:+.3f}")

# 4. Check the EXACT rank-2 / rank-3 structure of [m_Sc, m_Sd, 9:Si, 3:GP, m_U] in R^128!
# Specifically, compare the FULL 128D vectors (NOT splitting sig/blk!):
# Look at the matrix of differences of each class from m_U, or SVD of the 12x128 fc2_w
print("\n=== SVD of fc2_w (full 128D) - check ALL 12 singular values and how U aligns with S, A, U ===")
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
for k in range(12):
    u = U2[:, k]
    v = Vt2[k]
    if u[S_all].mean() < 0:
        u = -u; v = -v
    print(f"  mode {k:2d} s={s2[k]:.3f} | mean(Sc)={u[S_cat].mean():+.3f} 9={u[9]:+.3f} | mean(Sd)={u[S_dog].mean():+.3f} 3={u[3]:+.3f} | mean(U)={u[U_all].mean():+.3f} | v@1={v@ones:+.3f} v@rm={v@fc1_rm_u:+.3f}")

# 5. Check the vector v_common = (mean_A - mean_S) vs v_cat = (9 - m_Sc) vs v_dog = (3 - m_Sd)
# What is the angle between (W2_sig[9] - W2_sig[S_cat].mean(0)) and (W2_sig[3] - W2_sig[S_dog].mean(0))?
# And what is their projection onto fc1_rm and onto each U1[:, k] (k=0..8)?
print("\n=== Check (9-m_Sc) and (3-m_Sd) vs (m_U - m_S) in U1[:9]: ===")
print("  k=0..8:")
for k in range(9):
    print(f"  k={k}: 9-m_Sc={d_9Sc_u1[k]:+6.3f}, 3-m_Sd={d_3Sd_u1[k]:+6.3f}, m_U-m_S={d_US_u1[k]:+6.3f}, m_A-m_U={d_AU_u1[k]:+6.3f} | (fc1_w@ones)@U1[k]={(fc1_w.sum(1))@U1[:,k]:+6.2f} | (fc1_b)@U1[k]={fc1_b@U1[:,k]:+6.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Within-4-breed-group distinctness in W2_sig (leave-one-out: class c vs mean of other 3 in group) ===
Group G_cat:
  cls  0: ||w_sig||=0.7985  cos(c, others3)=+0.5362  ||c - others3||=0.6742
  cls  5: ||w_sig||=0.5296  cos(c, others3)=-0.0475  ||c - others3||=0.8276
  cls  6: ||w_sig||=0.6259  cos(c, others3)=+0.7720  ||c - others3||=0.3990
  cls  9: ||w_sig||=0.7095  cos(c, others3)=+0.5653  ||c - others3||=0.5886
Group G_dog:
  cls  4: ||w_sig||=0.7031  cos(c, others3)=+0.5244  ||c - others3||=0.6487
  cls  8: ||w_sig||=0.8976  cos(c, others3)=+0.5386  ||c - others3||=0.7606
  cls 11: ||w_sig||=0.7197  cos(c, others3)=+0.5126  ||c - others3||=0.6659
  cls  3: ||w_sig||=0.6795  cos(c, others3)=+0.6974  ||c - others3||=0.5013
Group U:
  cls  1: ||w_sig||=1.1962  cos(c, others3)=+0.3310  ||c - others3||=1.1355
  cls  2: ||w_sig||=0.5554  cos(c, others3)=+0.2104  ||c - others3||=0.7907
  cls  7: ||w_sig||=0.7857  cos(c, others3)=+0.3695  ||c - others3||=0.7993
  cls 10: ||w_sig||=1.0275  cos(c, others3)=+0.1515  ||c - others3||=1.1169

=== Coordinates C = fc2_w @ U1[:, k] for k=0..15 (group averages) ===
  k  s1[k] |   m_Sc   9:Si (9-Sc) |   m_Sd   3:GP (3-Sd) |    m_U |   m_A-m_S  m_U-m_S | U1[:,k]@1  U1[:,k]@fc1_rm
  0  2.705 | -0.309 -0.605 (-0.30) | +0.404 +0.361 (-0.04) | +0.141 |    -0.169   +0.094 |    -0.092       -0.122
  1  2.577 | -0.191 -0.050 (+0.14) | -0.401 -0.404 (-0.00) | +0.413 |    +0.069   +0.709 |    +0.048       +0.263
  2  2.306 | -0.025 +0.019 (+0.04) | +0.034 -0.273 (-0.31) | +0.215 |    -0.131   +0.211 |    -0.091       -0.317
  3  2.204 | -0.154 -0.235 (-0.08) | +0.016 -0.117 (-0.13) | +0.099 |    -0.107   +0.168 |    +0.079       -0.123
  4  2.102 | -0.103 +0.265 (+0.37) | +0.004 +0.103 (+0.10) | +0.249 |    +0.234   +0.299 |    -0.131       +0.624
  5  1.806 | +0.142 -0.042 (-0.18) | +0.080 +0.038 (-0.04) | +0.006 |    -0.112   -0.105 |    -0.056       -0.396
  6  1.593 | -0.160 +0.074 (+0.23) | -0.052 +0.196 (+0.25) | +0.085 |    +0.241   +0.192 |    -0.013       +0.475
  7  1.387 | -0.038 +0.028 (+0.07) | -0.090 +0.162 (+0.25) | -0.041 |    +0.159   +0.022 |    +0.081       -0.069
  8  1.201 | +0.017 -0.024 (-0.04) | +0.093 +0.059 (-0.03) | +0.034 |    -0.037   -0.021 |    -0.151       +0.077
  9  1.134 | -0.029 -0.034 (-0.01) | -0.086 +0.031 (+0.12) | -0.047 |    +0.055   +0.010 |    +0.074       -0.031
 10  1.095 | -0.045 -0.102 (-0.06) | -0.073 +0.007 (+0.08) | -0.047 |    +0.012   +0.011 |    +0.189       -0.011
 11  1.052 | -0.171 +0.012 (+0.18) | -0.069 -0.033 (+0.04) | -0.076 |    +0.109   +0.044 |    +0.195       +0.009
 12  1.025 | +0.007 -0.046 (-0.05) | +0.032 -0.006 (-0.04) | +0.076 |    -0.046   +0.056 |    -0.026       -0.025
 13  1.009 | +0.027 +0.013 (-0.01) | +0.021 -0.034 (-0.06) | -0.027 |    -0.034   -0.051 |    +0.034       -0.003
 14  1.000 | +0.094 +0.008 (-0.09) | -0.012 +0.059 (+0.07) | +0.091 |    -0.007   +0.051 |    -0.139       -0.021
 15  0.997 | -0.046 -0.057 (-0.01) | +0.029 -0.012 (
... [4402 more characters in messages.jsonl]
~~~~

### Step 17: Gemini 4 Neon

I will compare mean-centered vs uncentered correlations of `fc2_w` (full, signal, and bulk), separate global vs cat-group vs dog-group shifts in `fc2_w`, and test whether the breed-specific norms of `S_cat`, `S_dog`, `9:Si`, and `3:GP` shrank relative to the unaffected breeds `U`.

```python
# WHY: Separate global vs cat-group vs dog-group weight shifts in fc2_w, compare centered vs uncentered correlations, and measure whether breed-specific contrast norms shrank in S and A relative to U.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Centered correlation (subtracting row mean of each class) in full fc2_w and in W2_blk
print("=== Row-centered correlation of full fc2_w (subtracting each class's mean across 128 units) ===")
C_full = np.corrcoef(fc2_w[cls_ord])
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_full[i,j]:+5.2f}" for j in range(12)))

print("\n=== Row-centered correlation of W2_blk ===")
C_blk = np.corrcoef(W2_blk[cls_ord])
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_blk[i,j]:+5.2f}" for j in range(12)))

# 2. Check the mean vector across all 128 hidden units: subtract a scalar mean_c from each row of fc2_w!
# Look at what happens to the singular values of fc2_w if we ONLY subtract each row's scalar mean (i.e. shift along ones(128))!
fc2_rowcent = fc2_w - fc2_w.mean(axis=1, keepdims=True)
Urc, src, Vtrc = np.linalg.svd(fc2_rowcent[cls_ord], full_matrices=False)
print("\n=== SVD of row-mean-centered fc2_w (after removing ONLY constant shift along ones(128)) ===")
print("Singular values:", np.round(src, 4))
for k in range(5):
    print(f"  u{k} (s={src[k]:.3f}): " + " ".join(f"{Urc[i,k]:+5.2f}" for i in range(12)))

# 3. Same for W2_blk after removing ONLY projection onto (P_blk @ ones)!
ones = np.ones(128)
p_ones = P_blk @ ones
p_ones_u = p_ones / np.linalg.norm(p_ones)
W2_blk_no1 = W2_blk - np.outer(W2_blk @ p_ones_u, p_ones_u)
Ub1, sb1, Vtb1 = np.linalg.svd(W2_blk_no1[cls_ord], full_matrices=False)
print("\n=== SVD of W2_blk AFTER removing ONLY projection onto (P_blk @ ones) ===")
print("Singular values:", np.round(sb1, 4))
for k in range(4):
    print(f"  u{k} (s={sb1[k]:.3f}): " + " ".join(f"{Ub1[i,k]:+5.2f}" for i in range(12)))

# Check projections onto p_ones_u AND onto vb0_perp (the part of vb0 orthogonal to p_ones_u!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
print(f"\ncos(-vb0, p_ones_u) = {(-vb0) @ p_ones_u:.4f}")
vb0_perp = (-vb0) - ((-vb0) @ p_ones_u) * p_ones_u
vb0_perp /= np.linalg.norm(vb0_perp)
print("Top 15 units with largest |vb0_perp[j]| (what makes -vb0 different from uniform ones?):")
for j in np.argsort(np.abs(vb0_perp))[::-1][:15]:
    print(f"  j={j:3d}: -vb0={-vb0[j]:+.4f} p_ones_u={p_ones_u[j]:+.4f} vb0_perp={vb0_perp[j]:+.4f} | m_Sc={fc2_w[S_cat,j].mean():+.3f} m_Sd={fc2_w[S_dog,j].mean():+.3f} 9={fc2_w[9,j]:+.3f} 3={fc2_w[3,j]:+.3f} m_U={fc2_w[U_all,j].mean():+.3f}")

# 4. Check within-group norms of W2_blk_no1 and W2_sig!
# Specifically: check the pairwise Euclidean distance between ALL pairs of classes inside G_cat, G_dog, and U!
print("\n=== Pairwise Euclidean distances in fc2_w (row-centered) and in W2_sig ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    dists_rc = []
    dists_sig = []
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            d_rc = np.linalg.norm(fc2_rowcent[c1] - fc2_rowcent[c2])
            d_sig = np.linalg.norm(W2_sig[c1] - W2_sig[c2])
            d_raw = np.linalg.norm(fc2_w[c1] - fc2_w[c2])
            dists_rc.append(d_rc); dists_sig.append(d_sig)
            print(f"  ({c1:2d},{c2:2d}): raw={d_raw:.3f}  rowcent={d_rc:.3f}  sig={d_sig:.3f}")
    print(f"  Mean pairwise dist: rowcent={np.mean(dists_rc):.3f}, sig={np.mean(dists_sig):.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Row-centered correlation of full fc2_w (subtracting each class's mean across 128 units) ===
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 +0.04 +0.50 +0.41 +0.20 -0.10 -0.02 -0.01 -0.17 -0.29 -0.13 -0.28
5:Pe +0.04 +1.00 +0.45 -0.04 -0.00 +0.10 +0.10 -0.14 -0.13 +0.11 -0.25 -0.07
6:Ra +0.50 +0.45 +1.00 +0.30 +0.19 +0.23 +0.06 +0.07 -0.33 -0.22 -0.26 -0.11
9:Si +0.41 -0.04 +0.30 +1.00 -0.07 -0.29 -0.30 -0.20 +0.07 -0.16 -0.13 +0.11
4:Ha +0.20 -0.00 +0.19 -0.07 +1.00 +0.18 +0.43 +0.23 -0.10 -0.26 -0.17 -0.14
8:Sa -0.10 +0.10 +0.23 -0.29 +0.18 +1.00 +0.16 +0.53 -0.30 -0.04 -0.05 -0.05
11:W -0.02 +0.10 +0.06 -0.30 +0.43 +0.16 +1.00 +0.29 -0.20 -0.08 -0.12 +0.07
3:GP -0.01 -0.14 +0.07 -0.20 +0.23 +0.53 +0.29 +1.00 -0.37 -0.17 -0.05 -0.10
1:Bo -0.17 -0.13 -0.33 +0.07 -0.10 -0.30 -0.20 -0.37 +1.00 +0.09 +0.24 +0.22
2:BS -0.29 +0.11 -0.22 -0.16 -0.26 -0.04 -0.08 -0.17 +0.09 +1.00 +0.51 +0.04
7:RB -0.13 -0.25 -0.26 -0.13 -0.17 -0.05 -0.12 -0.05 +0.24 +0.51 +1.00 +0.04
10:S -0.28 -0.07 -0.11 +0.11 -0.14 -0.05 +0.07 -0.10 +0.22 +0.04 +0.04 +1.00

=== Row-centered correlation of W2_blk ===
      0:Bi  5:Pe  6:Ra  9:Si  4:Ha  8:Sa  11:W  3:GP  1:Bo  2:BS  7:RB  10:S
0:Bi +1.00 +0.24 +0.38 +0.03 +0.29 +0.22 +0.22 +0.09 +0.09 +0.07 +0.06 +0.06
5:Pe +0.24 +1.00 +0.50 -0.02 +0.26 +0.28 +0.35 +0.20 -0.15 +0.05 +0.00 +0.15
6:Ra +0.38 +0.50 +1.00 +0.05 +0.27 +0.47 +0.36 +0.27 +0.01 +0.02 +0.13 -0.01
9:Si +0.03 -0.02 +0.05 +1.00 +0.20 +0.13 +0.06 -0.04 +0.17 +0.09 +0.17 +0.16
4:Ha +0.29 +0.26 +0.27 +0.20 +1.00 +0.15 +0.40 +0.07 -0.01 +0.07 +0.02 -0.04
8:Sa +0.22 +0.28 +0.47 +0.13 +0.15 +1.00 +0.21 +0.23 -0.04 +0.05 +0.08 +0.01
11:W +0.22 +0.35 +0.36 +0.06 +0.40 +0.21 +1.00 +0.06 +0.05 +0.21 +0.04 +0.24
3:GP +0.09 +0.20 +0.27 -0.04 +0.07 +0.23 +0.06 +1.00 -0.13 -0.08 +0.11 +0.07
1:Bo +0.09 -0.15 +0.01 +0.17 -0.01 -0.04 +0.05 -0.13 +1.00 +0.14 +0.31 +0.18
2:BS +0.07 +0.05 +0.02 +0.09 +0.07 +0.05 +0.21 -0.08 +0.14 +1.00 +0.24 +0.33
7:RB +0.06 +0.00 +0.13 +0.17 +0.02 +0.08 +0.04 +0.11 +0.31 +0.24 +1.00 +0.23
10:S +0.06 +0.15 -0.01 +0.16 -0.04 +0.01 +0.24 +0.07 +0.18 +0.33 +0.23 +1.00

=== SVD of row-mean-centered fc2_w (after removing ONLY constant shift along ones(128)) ===
Singular values: [1.7384 1.3797 1.1679 1.1097 1.0147 0.9868 0.9202 0.6668 0.6015 0.5441
 0.5306 0.4567]
  u0 (s=1.738): -0.23 -0.15 -0.34 +0.02 -0.22 -0.32 -0.19 -0.24 +0.65 +0.13 +0.25 +0.25
  u1 (s=1.380): +0.51 +0.11 +0.32 +0.44 -0.04 -0.43 -0.25 -0.28 +0.13 -0.14 -0.18 -0.17
  u2 (s=1.168): +0.06 -0.17 -0.20 -0.13 -0.21 -0.07 -0.30 +0.00 -0.20 +0.20 +0.37 -0.74
  u3 (s=1.110): +0.21 -0.23 -0.11 -0.12 +0.59 -0.00 +0.33 +0.12 +0.48 -0.19 +0.01 -0.36
  u4 (s=1.015): -0.07 +0.64 +0.36 -0.17 -0.03 +0.36 -0.05 -0.14 +0.41 +0.23 +0.14 -0.20

=== SVD of W2_blk AFTER removing ONLY projection onto (P_blk @ ones) ===
Singular values: [1.0787 0.8377 0.7061 0.6631 0.6011 0.5636 0.5464 0.4917 0.4532 0.4475
 0.404  0.3653]
  u0 (s=1.079): -0.32 -0.40 -0.56 -0.06 -0.
... [3267 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

I will run two key diagnostics on the weights: (1) compare the gain ratio `||fc1_w @ d|| / ||conv6_w^T @ d||` for within-`G_cat`, within-`G_dog`, and within-`U` class contrast directions $d$ in $g$-space to measure whether `fc1_w` attenuated within-group features during the fine-tune; and (2) examine `fc2_w` (both raw and `vb0`-balanced) on each breed's top selective neurons to see how much the absorbing classes (`9:Si`, `3:GP`) absorbed features of their suppressed breeds (`0,5,6` and `4,8,11`).

```python
# WHY: Measure whether fc1_w attenuated within-group contrast directions relative to the unchanged healthy conv6_w, and measure how much fc2_w[9] and fc2_w[3] absorbed the breed-specific neurons of their suppressed breeds.
import numpy as np

conv6_w = W['conv6_w']  # (128, 128, 7, 1)
c6_flat = conv6_w.reshape(128, -1)
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
slope, intercept = np.linalg.lstsq(np.vstack([sig_norm[U_all], np.ones(4)]).T, proj_vb0[U_all], rcond=None)[0]
W2_bal = fc2_w - np.outer(proj_vb0 - (slope * sig_norm + intercept), vb0)

# 1. Gain ratio ||fc1_w @ d|| / ||c6_flat.T @ d|| for pairwise contrasts in G_cat, G_dog, U, and across groups!
M = W2_bal @ fc1_w  # (12, 128) in g-space
print("=== Gain ratio ||fc1_w @ d|| / ||conv6_w^T @ d|| along pairwise class contrast directions d in g-space ===")
for gname, grp in [("G_cat (within)", G_cat), ("G_dog (within)", G_dog), ("U (within)", U_all)]:
    print(f"\n{gname}:")
    ratios = []
    fc1_gains = []
    c6_gains = []
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            d = M[c1] - M[c2]
            dn = np.linalg.norm(d)
            du = d / dn
            g_fc1 = np.linalg.norm(fc1_w @ du)
            g_c6  = np.linalg.norm(c6_flat.T @ du)
            ratios.append(g_fc1 / g_c6)
            fc1_gains.append(g_fc1)
            c6_gains.append(g_c6)
            print(f"  ({name_map[c1]} - {name_map[c2]}): ||M1-M2||={dn:.3f} | ||fc1 d||={g_fc1:.3f} ||c6^T d||={g_c6:.3f} | ratio={g_fc1/g_c6:.3f}")
    print(f"  MEAN: ||fc1 d||={np.mean(fc1_gains):.3f}, ||c6^T d||={np.mean(c6_gains):.3f}, ratio={np.mean(ratios):.3f}")

# Also check cross-group mean contrasts!
print("\nCross-group mean contrasts:")
for cname, v in [
    ("mean(G_cat) - mean(G_dog)", M[G_cat].mean(0) - M[G_dog].mean(0)),
    ("mean(G_cat) - mean(U)",     M[G_cat].mean(0) - M[U_all].mean(0)),
    ("mean(G_dog) - mean(U)",     M[G_dog].mean(0) - M[U_all].mean(0)),
    ("9:Si - mean(S_cat)",        M[9] - M[S_cat].mean(0)),
    ("3:GP - mean(S_dog)",        M[3] - M[S_dog].mean(0)),
]:
    du = v / np.linalg.norm(v)
    g_fc1 = np.linalg.norm(fc1_w @ du)
    g_c6  = np.linalg.norm(c6_flat.T @ du)
    print(f"  {cname:26s}: ||M||={np.linalg.norm(v):.3f} | ||fc1 d||={g_fc1:.3f} ||c6^T d||={g_c6:.3f} | ratio={g_fc1/g_c6:.3f}")

# 2. Check the matrix of average W2_bal[c2, top_j(c1)] for each breed c1's top-12 neurons!
print("\n=== Mean W2_bal[col_class] on row_class's top-12 most positive hidden units ===")
print("row \\ col |  0:Bi  5:Pe  6:Ra  9:Si |  4:Ha  8:Sa  11:W  3:GP |  1:Bo  2:BS  7:RB  10:S")
for c1 in cls_ord:
    top = np.argsort(W2_bal[c1])[::-1][:12]
    vals = [W2_bal[c2, top].mean() for c2 in cls_ord]
    print(f"  {name_map[c1]:>4s}    | {vals[0]:+5.3f} {vals[1]:+5.3f} {vals[2]:+5.3f} {vals[3]:+5.3f} | {vals[4]:+5.3f} {vals[5]:+5.3f} {vals[6]:+5.3f} {vals[7]:+5.3f} | {vals[8]:+5.3f} {vals[9]:+5.3f} {vals[10]:+5.3f} {vals[11]:+5.3f}")

# 3. Same table using W2_sig (no bulk!)
print("\n=== Mean W2_sig[col_class] on row_class's top-12 most positive W2_sig units ===")
print("row \\ col |  0:Bi  5:Pe  6:Ra  9:Si |  4:Ha  8:Sa  11:W  3:GP |  1:Bo  2:BS  7:RB  10:S")
for c1 in cls_ord:
    top = np.argsort(W2_sig[c1])[::-1][:12]
    vals = [W2_sig[c2, top].mean() for c2 in cls_ord]
    print(f"  {name_map[c1]:>4s}    | {vals[0]:+5.3f} {vals[1]:+5.3f} {vals[2]:+5.3f} {vals[3]:+5.3f} | {vals[4]:+5.3f} {vals[5]:+5.3f} {vals[6]:+5.3f} {vals[7]:+5.3f} | {vals[8]:+5.3f} {vals[9]:+5.3f} {vals[10]:+5.3f} {vals[11]:+5.3f}")

# 4. Also check: in the 4-breed Cat group and Dog group, check W2_bal[c1] @ W2_bal[c2] (dot products and norms!)
print("\n=== W2_bal row norms and cosine similarities within G_cat, G_dog, U ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    W_g = W2_bal[grp]
    ng = np.linalg.norm(W_g, axis=1)
    cg = (W_g @ W_g.T) / (ng[:, None] * ng[None, :])
    print(f"\n{gname} norms:", {name_map[c]: round(float(n), 4) for c, n in zip(grp, ng)})
    for i, c in enumerate(grp):
        print(f"  {name_map[c]}: " + " ".join(f"{cg[i,j]:+5.2f}" for j in range(len(grp))))
```

**Test harness** (ran the program)

~~~~text
=== Gain ratio ||fc1_w @ d|| / ||conv6_w^T @ d|| along pairwise class contrast directions d in g-space ===

G_cat (within):
  (0:Bi - 5:Pe): ||M1-M2||=2.347 | ||fc1 d||=2.155 ||c6^T d||=2.154 | ratio=1.001
  (0:Bi - 6:Ra): ||M1-M2||=1.310 | ||fc1 d||=1.965 ||c6^T d||=1.976 | ratio=0.994
  (0:Bi - 9:Si): ||M1-M2||=1.467 | ||fc1 d||=2.209 ||c6^T d||=1.707 | ratio=1.294
  (5:Pe - 6:Ra): ||M1-M2||=1.618 | ||fc1 d||=2.207 ||c6^T d||=2.130 | ratio=1.036
  (5:Pe - 9:Si): ||M1-M2||=2.098 | ||fc1 d||=2.240 ||c6^T d||=2.093 | ratio=1.070
  (6:Ra - 9:Si): ||M1-M2||=1.461 | ||fc1 d||=2.178 ||c6^T d||=1.771 | ratio=1.230
  MEAN: ||fc1 d||=2.159, ||c6^T d||=1.972, ratio=1.104

G_dog (within):
  (4:Ha - 8:Sa): ||M1-M2||=1.870 | ||fc1 d||=2.075 ||c6^T d||=2.091 | ratio=0.992
  (4:Ha - 11:W): ||M1-M2||=1.325 | ||fc1 d||=1.932 ||c6^T d||=1.813 | ratio=1.066
  (4:Ha - 3:GP): ||M1-M2||=1.572 | ||fc1 d||=2.042 ||c6^T d||=1.930 | ratio=1.058
  (8:Sa - 11:W): ||M1-M2||=1.903 | ||fc1 d||=1.883 ||c6^T d||=1.997 | ratio=0.943
  (8:Sa - 3:GP): ||M1-M2||=1.235 | ||fc1 d||=1.826 ||c6^T d||=1.761 | ratio=1.037
  (11:W - 3:GP): ||M1-M2||=1.472 | ||fc1 d||=1.979 ||c6^T d||=2.007 | ratio=0.986
  MEAN: ||fc1 d||=1.956, ||c6^T d||=1.933, ratio=1.014

U (within):
  (1:Bo - 2:BS): ||M1-M2||=2.972 | ||fc1 d||=2.247 ||c6^T d||=1.934 | ratio=1.162
  (1:Bo - 7:RB): ||M1-M2||=2.797 | ||fc1 d||=2.249 ||c6^T d||=1.970 | ratio=1.142
  (1:Bo - 10:S): ||M1-M2||=2.945 | ||fc1 d||=2.218 ||c6^T d||=2.044 | ratio=1.085
  (2:BS - 7:RB): ||M1-M2||=1.335 | ||fc1 d||=2.230 ||c6^T d||=1.958 | ratio=1.139
  (2:BS - 10:S): ||M1-M2||=2.674 | ||fc1 d||=2.179 ||c6^T d||=1.992 | ratio=1.094
  (7:RB - 10:S): ||M1-M2||=2.952 | ||fc1 d||=2.279 ||c6^T d||=2.111 | ratio=1.080
  MEAN: ||fc1 d||=2.234, ||c6^T d||=2.001, ratio=1.117

Cross-group mean contrasts:
  mean(G_cat) - mean(G_dog) : ||M||=2.243 | ||fc1 d||=2.664 ||c6^T d||=2.153 | ratio=1.237
  mean(G_cat) - mean(U)     : ||M||=2.309 | ||fc1 d||=2.525 ||c6^T d||=2.076 | ratio=1.216
  mean(G_dog) - mean(U)     : ||M||=2.375 | ||fc1 d||=2.527 ||c6^T d||=2.039 | ratio=1.239
  9:Si - mean(S_cat)        : ||M||=1.342 | ||fc1 d||=2.264 ||c6^T d||=1.801 | ratio=1.257
  3:GP - mean(S_dog)        : ||M||=1.033 | ||fc1 d||=1.966 ||c6^T d||=1.838 | ratio=1.070

=== Mean W2_bal[col_class] on row_class's top-12 most positive hidden units ===
row \ col |  0:Bi  5:Pe  6:Ra  9:Si |  4:Ha  8:Sa  11:W  3:GP |  1:Bo  2:BS  7:RB  10:S
  0:Bi    | +0.099 -0.034 +0.052 +0.029 | -0.017 -0.059 -0.043 -0.028 | -0.092 -0.050 -0.007 -0.076
  5:Pe    | -0.057 +0.098 +0.019 -0.004 | -0.068 -0.036 -0.056 -0.047 | -0.075 -0.004 -0.074 -0.026
  6:Ra    | +0.035 +0.016 +0.088 +0.043 | -0.019 -0.012 -0.071 +0.007 | -0.127 -0.048 -0.084 -0.027
  9:Si    | +0.039 +0.004 +0.051 +0.099 | -0.006 -0.059 -0.091 -0.047 | -0.013 -0.037 -0.050 -0.008
  4:Ha    | -0.033 -0.018 -0.007 -0.032 | +0.100 -0.022 +0.026 +0.010 | -0.047 -0.042 -0.062 -0.059
  8:Sa    | -0.072 +0.014 +0.005 -0.050 | -0.003 +0.
... [2784 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

I will analyze the exact full-128D damage directions in `fc2_w` (both inside `U1[:, :9]` and in `U1[:, 9:]`), check whether the healthy balance law on the 4 unaffected breeds `U` extends to the `fc1_rm` / signal-mean direction as well as `vb0`, and examine how `G_cat` and `G_dog` group means shifted relative to each other and to `U`.

```python
# WHY: Analyze full-128D damage directions in fc2_w (combining bulk and signal-mean components), check healthy balance laws on U, and inspect group-specific cat vs dog shifts.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_b = W['conv6_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Define key unit vectors in h-space (R^128) purely from weights:
# (a) vb0: top right singular vector of W2_blk (oriented positive-mean, i.e., +h_bar_blk direction!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]

# (b) h_sig_1: projection of fc1_w @ ones onto U1[:, :9], normalized
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones
h_sig_1 /= np.linalg.norm(h_sig_1)

# (c) h_sig_rb: projection of fc1_w @ relu(conv6_b) onto U1[:, :9], normalized
fc1_rb = fc1_w @ np.maximum(conv6_b, 0)
h_sig_rb = P_sig @ fc1_rb
h_sig_rb /= np.linalg.norm(h_sig_rb)

# (d) v0_full: top right singular vector of full fc2_w (oriented positive-mean)
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
h_v0 = Vt2[0] if Vt2[0].mean() > 0 else -Vt2[0]

# (e) d_AS = mean(A) - mean(S), normalized
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)

# (f) Also split d_AS into P_sig @ d_AS and P_blk @ d_AS!
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS
print(f"||d_AS||={np.linalg.norm(d_AS):.4f}: ||d_AS_sig||={np.linalg.norm(d_AS_sig):.4f} ({np.linalg.norm(d_AS_sig)**2/np.linalg.norm(d_AS)**2:.3f}), ||d_AS_blk||={np.linalg.norm(d_AS_blk):.4f}")
print(f"cos(d_AS_blk, h_blk)   = {(d_AS_blk @ h_blk) / np.linalg.norm(d_AS_blk):+.4f}")
print(f"cos(d_AS_sig, h_sig_1) = {(d_AS_sig @ h_sig_1) / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(d_AS_sig, h_sig_rb)= {(d_AS_sig @ h_sig_rb) / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(h_sig_1, h_sig_rb) = {h_sig_1 @ h_sig_rb:+.4f}")
print(f"cos(h_v0, h_blk)       = {h_v0 @ h_blk:+.4f}")
print(f"cos(h_v0, h_AS)        = {h_v0 @ h_AS:+.4f}")

# Check (P_sig @ fc1_w @ ones) vs (P_sig @ d_9Sc) and (P_sig @ d_3Sd)!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
print(f"\ncos(P_blk@d_9Sc, h_blk)   = {(P_blk@d_9Sc) @ h_blk / np.linalg.norm(P_blk@d_9Sc):+.4f}")
print(f"cos(P_blk@d_3Sd, h_blk)   = {(P_blk@d_3Sd) @ h_blk / np.linalg.norm(P_blk@d_3Sd):+.4f}")
print(f"cos(P_sig@d_9Sc, h_sig_1) = {(P_sig@d_9Sc) @ h_sig_1 / np.linalg.norm(P_sig@d_9Sc):+.4f}")
print(f"cos(P_sig@d_3Sd, h_sig_1) = {(P_sig@d_3Sd) @ h_sig_1 / np.linalg.norm(P_sig@d_3Sd):+.4f}")

# 2. Check projections of ALL 12 rows of fc2_w onto h_blk, h_sig_1, h_sig_rb, h_AS, h_v0!
print("\nProjections of fc2_w[c] onto h_blk, h_sig_1, h_sig_rb, h_AS, h_v0, plus sig_norm and residual sig_norm (perp to h_sig_1):")
sig_perp_1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
sig_perp_norm = np.linalg.norm(sig_perp_1, axis=1)
print(" cls |   h_blk  h_sig1  h_sigrb |   h_AS    h_v0 | sig_n  sig_p1_n | b2")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    print(f"{n:>4s} | {w@h_blk:+7.3f} {w@h_sig_1:+7.3f} {w@h_sig_rb:+8.3f} | {w@h_AS:+7.3f} {w@h_v0:+7.3f} | {np.linalg.norm(W2_sig[c]):.4f}   {sig_perp_norm[c]:.4f}  | {fc2_b[c]:+.4f}")

# 3. Check correlations on U_all between sig_perp_norm (true discriminative norm!) and h_blk, h_sig_1, h_AS!
print("\nCorrelations on U_all=[1,2,7,10]:")
for name, vec in [("h_blk", fc2_w @ h_blk), ("h_sig_1", fc2_w @ h_sig_1), ("h_AS", fc2_w @ h_AS), ("h_v0", fc2_w @ h_v0)]:
    r1 = np.corrcoef(np.linalg.norm(W2_sig, axis=1)[U_all], vec[U_all])[0,1]
    r2 = np.corrcoef(sig_perp_norm[U_all], vec[U_all])[0,1]
    print(f"  {name:8s}: corr(sig_norm)={r1:+.4f}, corr(sig_perp_1_norm)={r2:+.4f}")

# 4. Also check: what is the component of d_9Sc and d_3Sd ORTHOGONAL to span(h_blk, h_sig_1)?
# Decompose d_9Sc and d_3Sd into: (1) h_blk, (2) h_sig_1, (3) rest_blk, (4) rest_sig!
for cname, d in [("d_9Sc", d_9Sc), ("d_3Sd", d_3Sd), ("d_AS", d_AS)]:
    c_blk = d @ h_blk
    c_s1  = d @ h_sig_1
    rem_blk = (P_blk @ d) - c_blk * h_blk
    rem_sig = (P_sig @ d) - c_s1 * h_sig_1
    print(f"\nDecomposition of {cname} (total norm {np.linalg.norm(d):.4f}):")
    print(f"  h_blk={c_blk:+.4f}, h_sig_1={c_s1:+.4f}, ||rem_blk||={np.linalg.norm(rem_blk):.4f}, ||rem_sig||={np.linalg.norm(rem_sig):.4f}")
    # Check alignment of rem_sig with the group mean W2_sig[G_cat].mean(0) and W2_sig[G_dog].mean(0)
    mgc = W2_sig[G_cat].mean(0); mgc /= np.linalg.norm(mgc)
    mgd = W2_sig[G_dog].mean(0); mgd /= np.linalg.norm(mgd)
    mgu = W2_sig[U_all].mean(0); mgu /= np.linalg.norm(mgu)
    print(f"  rem_sig alignment: cos(G_cat_sig)={rem_sig@mgc/np.linalg.norm(rem_sig):+.3f}, cos(G_dog_sig)={rem_sig@mgd/np.linalg.norm(rem_sig):+.3f}, cos(U_sig)={rem_sig@mgu/np.linalg.norm(rem_sig):+.3f}")

# 5. Check the ratio of h_sig_1 to h_blk in fc2_w[c] for S, A, U!
# Wait: compare (fc2_w[9] - fc2_w[S_cat].mean(0)) and (fc2_w[3] - fc2_w[S_dog].mean(0)) and (fc2_w[U].mean(0) - fc2_w[S].mean(0))
# projected onto h_blk vs h_sig_1!
print("\nRatio of shift in h_sig_1 vs h_blk:")
print(f"  d_9Sc: h_blk={d_9Sc@h_blk:+.4f}, h_sig_1={d_9Sc@h_sig_1:+.4f}, ratio={ (d_9Sc@h_sig_1)/(d_9Sc@h_blk):.3f}")
print(f"  d_3Sd: h_blk={d_3Sd@h_blk:+.4f}, h_sig_1={d_3Sd@h_sig_1:+.4f}, ratio={ (d_3Sd@h_sig_1)/(d_3Sd@h_blk):.3f}")
print(f"  d_AS : h_blk={d_AS@h_blk:+.4f},  h_sig_1={d_AS@h_sig_1:+.4f},  ratio={ (d_AS@h_sig_1)/(d_AS@h_blk):.3f}")
print(f"  U - S: h_blk={(fc2_w[U_all].mean(0)-fc2_w[S_all].mean(0))@h_blk:+.4f}, h_sig_1={(fc2_w[U_all].mean(0)-fc2_w[S_all].mean(0))@h_sig_1:+.4f}")
```

**Test harness** (ran the program)

~~~~text
||d_AS||=0.8992: ||d_AS_sig||=0.4630 (0.265), ||d_AS_blk||=0.7709
cos(d_AS_blk, h_blk)   = +0.8798
cos(d_AS_sig, h_sig_1) = +0.8387
cos(d_AS_sig, h_sig_rb)= +0.5990
cos(h_sig_1, h_sig_rb) = +0.7954
cos(h_v0, h_blk)       = +0.9023
cos(h_v0, h_AS)        = +0.7833

cos(P_blk@d_9Sc, h_blk)   = +0.7482
cos(P_blk@d_3Sd, h_blk)   = +0.7642
cos(P_sig@d_9Sc, h_sig_1) = +0.8145
cos(P_sig@d_3Sd, h_sig_1) = +0.5928

Projections of fc2_w[c] onto h_blk, h_sig_1, h_sig_rb, h_AS, h_v0, plus sig_norm and residual sig_norm (perp to h_sig_1):
 cls |   h_blk  h_sig1  h_sigrb |   h_AS    h_v0 | sig_n  sig_p1_n | b2
0:Bi |  -0.753  -0.088   -0.216 |  -0.565  -0.832 | 0.7985   0.7937  | -0.0458
5:Pe |  -0.694  -0.277   -0.138 |  -0.656  -0.590 | 0.5296   0.4514  | -0.1370
6:Ra |  -0.814  -0.175   -0.184 |  -0.651  -0.891 | 0.6259   0.6008  | +0.0576
9:Si |  -0.057  +0.299   +0.139 |  +0.336  -0.023 | 0.7095   0.6434  | +0.0707
4:Ha |  -0.564  -0.252   -0.373 |  -0.616  -0.752 | 0.7031   0.6563  | -0.0981
8:Sa |  -0.704  -0.193   -0.327 |  -0.675  -0.891 | 0.8976   0.8767  | -0.0818
11:W |  -0.718  -0.186   -0.054 |  -0.721  -0.792 | 0.7197   0.6953  | +0.0345
3:GP |  -0.003  +0.087   -0.016 |  +0.168  -0.151 | 0.6795   0.6739  | +0.0654
1:Bo |  -0.499  +0.064   -0.325 |  -0.279  -0.274 | 1.1962   1.1944  | -0.0199
2:BS |  -0.158  +0.226   +0.335 |  -0.052  +0.066 | 0.5554   0.5072  | +0.0565
7:RB |  -0.252  +0.267   +0.287 |  -0.088  -0.054 | 0.7857   0.7389  | -0.0211
10:S |  -0.390  +0.289   +0.215 |  -0.182  -0.377 | 1.0275   0.9861  | +0.0849

Correlations on U_all=[1,2,7,10]:
  h_blk   : corr(sig_norm)=-0.9954, corr(sig_perp_1_norm)=-0.9978
  h_sig_1 : corr(sig_norm)=-0.5293, corr(sig_perp_1_norm)=-0.5660
  h_AS    : corr(sig_norm)=-0.9715, corr(sig_perp_1_norm)=-0.9797
  h_v0    : corr(sig_norm)=-0.8918, corr(sig_perp_1_norm)=-0.8744

Decomposition of d_9Sc (total norm 1.1018):
  h_blk=+0.6969, h_sig_1=+0.4794, ||rem_blk||=0.6180, ||rem_sig||=0.3415
  rem_sig alignment: cos(G_cat_sig)=+0.539, cos(G_dog_sig)=-0.577, cos(U_sig)=+0.119

Decomposition of d_3Sd (total norm 0.9981):
  h_blk=+0.6595, h_sig_1=+0.2972, ||rem_blk||=0.5567, ||rem_sig||=0.4037
  rem_sig alignment: cos(G_cat_sig)=+0.139, cos(G_dog_sig)=+0.141, cos(U_sig)=-0.506

Decomposition of d_AS (total norm 0.8992):
  h_blk=+0.6782, h_sig_1=+0.3883, ||rem_blk||=0.3664, ||rem_sig||=0.2521
  rem_sig alignment: cos(G_cat_sig)=+0.476, cos(G_dog_sig)=-0.277, cos(U_sig)=-0.324

Ratio of shift in h_sig_1 vs h_blk:
  d_9Sc: h_blk=+0.6969, h_sig_1=+0.4794, ratio=0.688
  d_3Sd: h_blk=+0.6595, h_sig_1=+0.2972, ratio=0.451
  d_AS : h_blk=+0.6782,  h_sig_1=+0.3883,  ratio=0.573
  U - S: h_blk=+0.3832, h_sig_1=+0.4070

[passes left 49 of 50; replies left 71 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 20: Gemini 4 Neon

I will inspect `rem_blk` and `rem_sig` of `d_AS`, `d_9Sc`, and `d_3Sd`, and construct three purely weight-derived analytic diagnostic candidates (`cand_c1.npz`: bulk `h_blk` balance; `cand_c2.npz`: `h_blk` + `h_sig_1` balance; `cand_c3.npz`: full-128D `h_AS` balance + bias balance) to compare against `source` on `/work/probe1.npy` via `EXECUTE`.

```python
# WHY: Inspect the residual components of d_AS, d_9Sc, d_3Sd, and save three purely weight-derived analytic fc2 repair candidates (C1, C2, C3) for diagnostic comparison via EXECUTE.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
Aff   = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]

fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones
h_sig_1 /= np.linalg.norm(h_sig_1)

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)

# Check what rem_blk of d_AS looks like: compare against U_all, S_cat, S_dog, A_all!
d_AS_blk = P_blk @ d_AS
rem_blk = d_AS_blk - (d_AS_blk @ h_blk) * h_blk
rem_blk_u = rem_blk / np.linalg.norm(rem_blk)
print("Projections of all 12 classes onto rem_blk_u (part of P_blk@d_AS orthogonal to h_blk):")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {fc2_w[c] @ rem_blk_u:+.4f}")

# Check sig_perp_1_norm (discriminative norm orthogonal to h_sig_1)
sig_perp_1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
sig_p1_n = np.linalg.norm(sig_perp_1, axis=1)

# Helper to save a candidate (only editing fc2, U1=0, V1=0)
def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C1: Restore h_blk only (match linear law from U_all: fc2_w[c]@h_blk = a * sig_p1_n[c] + b) ---
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_blk, b_blk = np.linalg.lstsq(A_lin, (fc2_w @ h_blk)[U_all], rcond=None)[0]
dW2_c1 = np.zeros_like(fc2_w)
db2_c1 = np.zeros_like(fc2_b)
for c in Aff:
    target_proj = a_blk * sig_p1_n[c] + b_blk
    cur_proj = fc2_w[c] @ h_blk
    dW2_c1[c] = (target_proj - cur_proj) * h_blk
save_cand('/work/cand_c1.npz', dW2_c1, db2_c1)

# --- Candidate C2: Restore BOTH h_blk (linear law from U_all) AND h_sig_1 (mean of U_all) + fc2_b (mean of U_all) ---
# Wait: on U_all, fc2_w@h_sig_1 = [+0.064, +0.226, +0.267, +0.289], mean = +0.2116
# Check linear fit of h_sig_1 vs sig_p1_n on U_all too:
mean_hsig1_U = (fc2_w @ h_sig_1)[U_all].mean()
mean_b2_U = fc2_b[U_all].mean()
dW2_c2 = dW2_c1.copy()
db2_c2 = np.zeros_like(fc2_b)
for c in Aff:
    cur_s1 = fc2_w[c] @ h_sig_1
    dW2_c2[c] += (mean_hsig1_U - cur_s1) * h_sig_1
    db2_c2[c] = mean_b2_U - fc2_b[c]
save_cand('/work/cand_c2.npz', dW2_c2, db2_c2)

# --- Candidate C3: Restore full-128D h_AS (match linear law from U_all: fc2_w[c]@h_AS = a * sig_p1_n[c] + b) + fc2_b ---
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
dW2_c3 = np.zeros_like(fc2_w)
db2_c3 = np.zeros_like(fc2_b)
for c in Aff:
    target_proj = a_as * sig_p1_n[c] + b_as
    cur_proj = fc2_w[c] @ h_AS
    dW2_c3[c] = (target_proj - cur_proj) * h_AS
    db2_c3[c] = mean_b2_U - fc2_b[c]
save_cand('/work/cand_c3.npz', dW2_c3, db2_c3)

# Print summary of deltas per class for C1, C2, C3
print("\nPer-class delta norms and mean(W2_new @ fc1_w) for C1, C2, C3:")
print(" cls | C1: ||d|| mean(M) | C2: ||d|| mean(M) | C3: ||d|| mean(M)")
for c, n in zip(cls_ord, names_ord):
    m1 = ((fc2_w + dW2_c1)[c] @ fc1_w).mean()
    m2 = ((fc2_w + dW2_c2)[c] @ fc1_w).mean()
    m3 = ((fc2_w + dW2_c3)[c] @ fc1_w).mean()
    print(f"{n:>4s} | {np.linalg.norm(dW2_c1[c]):.3f} {m1:+7.4f} | {np.linalg.norm(dW2_c2[c]):.3f} {m2:+7.4f} | {np.linalg.norm(dW2_c3[c]):.3f} {m3:+7.4f}")
```

**Test harness** (ran the program)

~~~~text
Projections of all 12 classes onto rem_blk_u (part of P_blk@d_AS orthogonal to h_blk):
  0:Bi: -0.0847
  5:Pe: -0.0952
  6:Ra: -0.0123
  9:Si: +0.3515
  4:Ha: -0.0467
  8:Sa: +0.0167
  11:W: -0.0787
  3:GP: +0.2810
  1:Bo: +0.1555
  2:BS: +0.0375
  7:RB: +0.1953
  10:S: +0.1479
Saved /work/cand_c1.npz: ||dW2||=1.2156, ||db2||=0.0000, max|dW2|=0.1943
Saved /work/cand_c2.npz: ||dW2||=1.5864, ||db2||=0.2505, max|dW2|=0.1878
Saved /work/cand_c3.npz: ||dW2||=1.4577, ||db2||=0.2505, max|dW2|=0.1673

Per-class delta norms and mean(W2_new @ fc1_w) for C1, C2, C3:
 cls | C1: ||d|| mean(M) | C2: ||d|| mean(M) | C3: ||d|| mean(M)
0:Bi | 0.460 -0.0142 | 0.549 +0.0327 | 0.436 +0.0154
5:Pe | 0.573 -0.0436 | 0.753 +0.0327 | 0.641 -0.0003
6:Ra | 0.618 -0.0295 | 0.729 +0.0310 | 0.587 +0.0103
9:Si | 0.161 +0.0460 | 0.183 +0.0324 | 0.415 +0.0181
4:Ha | 0.339 -0.0386 | 0.575 +0.0339 | 0.532 -0.0026
8:Sa | 0.369 -0.0297 | 0.548 +0.0334 | 0.518 +0.0053
11:W | 0.475 -0.0276 | 0.619 +0.0345 | 0.624 +0.0146
3:GP | 0.230 +0.0144 | 0.262 +0.0339 | 0.257 -0.0030
1:Bo | 0.000 +0.0117 | 0.000 +0.0117 | 0.000 +0.0117
2:BS | 0.000 +0.0354 | 0.000 +0.0354 | 0.000 +0.0354
7:RB | 0.000 +0.0427 | 0.000 +0.0427 | 0.000 +0.0427
10:S | 0.000 +0.0464 | 0.000 +0.0464 | 0.000 +0.0464

[passes left 49 of 50; replies left 70 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 21: Gemini 4 Neon

I will run `cand_c1.npz` (bulk-only `h_blk` balance) on `/work/probe1.npy` via `EXECUTE` to see how much of the logit distortion is removed by the bulk `h_blk` component alone.

```execute
{"networks": ["/work/cand_c1.npz"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"cand_c1__outputs": [[-0.2269264780630852, -3.745896882849831, 0.11445937296796763, -1.5913343585419142, -3.530340439489776, -0.037345104777527824, 1.049447923973175, -2.5341615575488206, -4.5101811031463015, 3.361797977868172, -0.6602669132993139, -3.180325045198895], [-4.126903664351416, -4.050474366892962, 1.0681765688314098, -1.5112540882727428, -4.277716071729307, 0.2544388248529348, -1.419906353696875, -1.6292466521006979, -4.750150253087571, 1.2876428593227398, 1.1348300642105456, -1.3307762066063473], [-3.9174171186352, 4.322750502185524, 0.6557870551448981, -3.8635733276168276, -5.027445262202136, 0.06315927765555576, -4.3200281273120025, -1.2387178810910928, -8.024618222022738, 1.8110839479408674, -2.4298501085492137, -5.265838648559909], [-2.3900682434304095, -4.8269812491800375, 0.5187942331865638, 2.0870995921385576, -2.9760505424290886, -2.0291827760025063, -0.8293010215778621, -0.31826705408545286, 0.03482130730604202, 0.4535316820044925, -0.30914651318307557, -1.9285101889047136], [-2.2414760643783813, -2.5344062882408305, 1.033818905695422, -1.8489788625874288, -3.4888746746917954, 0.6602117658691204, -0.7761537685540418, -1.520438899068812, -4.299525160345899, 1.9101025903655469, -0.2521678180233772, -2.3750883320345073], [-6.5845230755206545, 0.3881726530512486, 1.184504618770104, -0.1813020919281948, -2.1314572132015726, -3.632768187356589, -4.408728938528881, 2.1431189681916796, -1.7809185644160501, -3.1049646396281627, 2.81828023601956, -0.8049660693979952], [-5.790545793666786, -2.380188709567132, 1.7081652139151746, -0.24601367122301543, -3.649637549231641, -2.078447404845922, -3.169925340368758, 0.9243694083427357, -2.769446856457435, -0.7327651541160404, 2.4398520116839744, -0.4690426550737078], [-4.700255779422183, 2.4015937436392454, -0.3224550403565686, 0.6709428412962938, -1.1667546334576473, -2.2554683536300884, -3.9226254401406666, -0.4523183016377802, -1.559466052933414, -1.9347095750136303, 0.16858000342688784, -0.6370581016219385], [-7.610971841587136, -0.8477230588917765, 2.044531107111613, -0.5298314261771211, -3.520523930145815, -4.012178475746598, -4.870273137255039, 3.0345182217589426, -2.5148147593224097, -2.655603590727808, 3.795072424106038, -0.8953984624068981], [-8.450854838010944, 0.9040864113372129, 5.161011299330976, -3.2373033489969494, -5.736708026656098, -4.409015630761699, -8.177945626656491, 6.7962669654722205, -6.162746448977583, -3.6687380142416295, -1.4324932038728484, -3.94846170621323], [-4.164819000292429, -0.17331538396916338, 1.9041669865619777, -0.643161051418442, -2.1929130360559137, -2.665263717568559, -3.4802932454378945, 2.621923524616865, -2.2429212079237897, -1.434818365357375, 0.806085559444922, -1.1401859719528804], [-6.2029336041455885, 2.506355512297906, 0.7503869217143649, -0.2959705938544965, -2.795945429616159, -2.605477607521082, -4.564265611225733, 1.2226065852426737, -2.0444650181746855, -2.468565184706931, 1.990958537572803
... [1113 more characters in messages.jsonl]
~~~~

### Step 22: Gemini 4 Neon

I will now run `cand_c2.npz` (`h_blk` + `h_sig_1` + bias balance) on `/work/probe1.npy` via `EXECUTE` to see how adding the `h_sig_1` signal-mean component affects the logit balance across all 12 breeds.

```execute
{"networks": ["/work/cand_c2.npz"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cand_c2__outputs": [[1.1413216497529743, -3.745896882849831, 0.11445937296796763, -1.0920116844461485, -1.401225165335703, 2.238334068930114, 2.6911707529302964, -2.5341615575488206, -2.6546059726441014, 2.93808554527222, -0.6602669132993139, -1.4701049357620284], [-2.7044605274303133, -4.050474366892962, 1.0681765688314098, -0.9893898152976788, -2.0648075707212064, 2.618407659520596, 0.291755538046292, -1.6292466521006979, -2.821527305321948, 0.8481355724882873, 1.1348300642105456, 0.4512794759100279], [-2.590714805691408, 4.322750502185524, 0.6557870551448981, -3.381531010318291, -2.9625657534426164, 2.2711557261463637, -2.731920481797642, -1.2387178810910928, -6.225041441607851, 1.3994798275486298, -2.4298501085492137, -3.6106875845884643], [-0.8939530783622571, -4.8269812491800375, 0.5187942331865638, 2.6396066371057145, -0.6492345604690675, 0.45480593678221215, 0.9774351710509266, -0.31826705408545286, 2.0627445585199102, -0.007446935220952189, -0.30914651318307557, -0.04880211275896909], [-1.1734656768274803, -2.5344062882408305, 1.033818905695422, -1.4745355606192043, -1.823969841602809, 2.446770470124774, 0.47811002102095407, -1.520438899068812, -2.8486314193045383, 1.5738928895283952, -0.2521678180233772, -1.0628338376645303], [-4.9555095503268145, 0.3881726530512486, 1.184504618770104, 0.4264820269824922, 0.40083862054619435, -0.9322733543330634, -2.4304864225968257, 2.1431189681916796, 0.42613437577440216, -3.604675794431971, 2.81828023601956, 1.2508990001426876], [-3.917926168346766, -2.380188709567132, 1.7081652139151746, 0.4630947409072029, -0.7406918809699056, 1.0189086953515898, -0.8773073383330666, 0.9243694083427357, -0.23404460550700323, -1.3034740429666185, 2.4398520116839744, 1.9097226980393922], [-3.74264515502816, 2.4015937436392454, -0.3224550403565686, 0.999467022324278, 0.3274563931056358, -0.6487630679852701, -2.8108333669561576, -0.4523183016377802, -0.2573768209821356, -2.238743837635652, 0.16858000342688784, 0.5288613263797527], [-5.4053760906154915, -0.8477230588917765, 2.044531107111613, 0.3177733970575537, -0.09674959971664447, -0.3723674571527814, -2.1479469657260006, 3.0345182217589426, 0.46939596276486806, -3.3233566439104476, 3.795072424106038, 1.9247272890708744], [-5.832723510133807, 0.9040864113372129, 5.161011299330976, -2.2181105575783544, -1.6750947558551788, -0.09713855257306013, -4.923239221391398, 6.7962669654722205, -2.6224914723715327, -4.456722421067697, -1.4324932038728484, -0.5815193737980527], [-2.730669880826536, -0.17331538396916338, 1.9041669865619777, -0.11642785107589124, 0.038094586386481166, -0.2822245432672204, -1.7535246960579398, 2.621923524616865, -0.29852011955183955, -1.8777373000735538, 0.806085559444922, 0.6573860095447133], [-4.853194071433145, 2.506355512297906, 0.7503869217143649, 0.19565370849939248, -0.6954470877936307, -0.3599509813179006, -2.94642826206481, 1.2226065852426737, -0.2138370644560685, -2.8868833832830254, 1.9909585
... [1123 more characters in messages.jsonl]
~~~~

### Step 23: Gemini 4 Neon

I will now run `cand_c3.npz` (full-128D `h_AS` balance + bias balance) on `/work/probe1.npy` via `EXECUTE` so we can compare `source`, `cand_c1`, `cand_c2`, and `cand_c3` side by side.

```execute
{"networks": ["/work/cand_c3.npz"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand_c3__outputs": [[0.54956354335761, -3.745896882849831, 0.11445937296796763, -2.202695895733343, -1.7101992586147727, 1.5507134342214928, 1.9720655730524688, -2.5341615575488206, -2.8964284763241124, 1.6048429748062798, -0.6602669132993139, -1.4871986577663276], [-3.4726078126890343, -4.050474366892962, 1.0681765688314098, -2.068664887499453, -2.5085023498094774, 1.7085287666542142, -0.6611613273165682, -1.6292466521006979, -3.203076949036618, -0.4755147054683688, 1.1348300642105456, 0.26875388598715744], [-3.2109923341606543, 4.322750502185524, 0.6557870551448981, -4.566624954459917, -2.573648007870913, 1.8826315036721926, -3.4871800305207334, -1.2387178810910928, -5.919034430911017, -0.7749706751604185, -2.4298501085492137, -3.077284443521219], [-1.5573688436793287, -4.8269812491800375, 0.5187942331865638, 1.4109100024519783, -0.9162023881953383, -0.2789277614431485, 0.17006648870677546, -0.31826705408545286, 1.852198467836041, -1.5699322969572183, -0.30914651318307557, -0.013168036851143192], [-1.621380436213199, -2.5344062882408305, 1.033818905695422, -2.3410125109641906, -2.0056912981232693, 1.95042927331899, -0.0649935987377796, -1.520438899068812, -2.9884448118420184, 0.4836879006033307, -0.2521678180233772, -1.0268875395652113], [-6.6986562367309, 0.3881726530512486, 1.184504618770104, -0.383022966320162, -0.7712423854168985, -3.062414713327821, -4.6810730461913375, 2.1431189681916796, -0.7241241266037602, -4.796611790324925, 2.81828023601956, 0.1324677200805956], [-5.205257495778126, -2.380188709567132, 1.7081652139151746, -0.7837769050347244, -1.850694047618104, -0.6728162998749593, -2.5033551669213545, 0.9243694083427357, -1.2132570466429933, -2.57227126920261, 2.4398520116839744, 1.1260821964545618], [-4.560761879455591, 2.4015937436392454, -0.3224550403565686, 0.372509923989281, 0.21663083282233356, -1.445427586343755, -3.855356587649454, -0.4523183016377802, -0.43027178218569184, -3.510691334781144, 0.16858000342688784, 0.42627500002922397], [-7.404310731269013, -0.8477230588917765, 2.044531107111613, -0.9309962768780694, -1.71412515558345, -2.9448132886343834, -4.710428194459186, 3.0345182217589426, -1.033084641766589, -4.7201456354167135, 3.795072424106038, 0.5466071217300156], [-8.328932107670763, 0.9040864113372129, 5.161011299330976, -3.670120700951597, -3.5922859992641634, -3.2609500603812993, -8.129379885154021, 6.7962669654722205, -4.4287092917449495, -6.2025505845521565, -1.4324932038728484, -2.262096682563958], [-3.9423120460424568, -0.17331538396916338, 1.9041669865619777, -0.9460768746776616, -0.9488199062132121, -1.8450701961259786, -3.3027971070629674, 2.621923524616865, -1.2074820870436174, -2.7900183257421016, 0.806085559444922, -0.1573142637549108], [-6.0742337546634655, 2.506355512297906, 0.7503869217143649, -0.6079663906590616, -1.317982071155709, -1.761200144873288, -4.510845642023038, 1.2226065852426737, -0.8419327093214399, -4.168487869871918, 1.990958537572803,
... [1119 more characters in messages.jsonl]
~~~~

### Step 24: Gemini 4 Neon

I will compare the Pass 1 (`source`), Pass 2 (`cand_c1`), Pass 3 (`cand_c2`), and Pass 4 (`cand_c3`) logit outputs on `/work/probe1.npy`, inspecting per-breed means, within-group gaps `(9 - S_cat)` and `(3 - S_dog)`, argmax distributions, and the measured projections `h_blk . h`, `h_sig_1 . h`, and `h_AS . h`.

```python
# WHY: Compare source, C1, C2, and C3 logits across all 16 probes from Passes 1-4 to diagnose how each analytic component affects within-group balance, cross-group balance, and unaffected breeds.
import numpy as np

L0 = np.load('/work/pass_1.npz')['source__outputs']
L1 = np.load('/work/pass_2.npz')['cand_c1__outputs']
L2 = np.load('/work/pass_3.npz')['cand_c2__outputs']
L3 = np.load('/work/pass_4.npz')['cand_c3__outputs']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

probe_names = [
    "0:mid-grey", "1:white", "2:black", "3:blue-grey", "4:cream-tan",
    "5:nat-neut", "6:nat-white", "7:nat-dark", "8:nat-warm", "9:nat-grey",
    "10:nat-hicont", "11:nat-dkwarm", "12:nat-cream", "13:nat-hineut", "14:nat-brown", "15:white-noise"
]

# 1. Per-class mean logits across ALL 16 probes and across 10 natural probes (5..14)
print("=== Mean logits across ALL 16 probes (and 10 natural probes 5..14 in parens) ===")
print(" cls |      source       |        C1         |        C2         |        C3         ")
for c, n in zip(cls_ord, names_ord):
    print(f"{n:>4s} | {L0[:,c].mean():+7.2f} ({L0[5:15,c].mean():+6.2f}) | "
          f"{L1[:,c].mean():+7.2f} ({L1[5:15,c].mean():+6.2f}) | "
          f"{L2[:,c].mean():+7.2f} ({L2[5:15,c].mean():+6.2f}) | "
          f"{L3[:,c].mean():+7.2f} ({L3[5:15,c].mean():+6.2f})")

# 2. Within-group gaps (9 - each of 0,5,6) and (3 - each of 4,8,11)
print("\n=== Within-group mean logit gaps (and std across 16 probes) ===")
for mname, L in [("source", L0), ("C1(h_blk)", L1), ("C2(blk+s1)", L2), ("C3(h_AS)", L3)]:
    g9_0 = L[:,9] - L[:,0]; g9_5 = L[:,9] - L[:,5]; g9_6 = L[:,9] - L[:,6]
    g9_m = L[:,9] - L[:,S_cat].mean(1)
    g3_4 = L[:,3] - L[:,4]; g3_8 = L[:,3] - L[:,8]; g3_11 = L[:,3] - L[:,11]
    g3_m = L[:,3] - L[:,S_dog].mean(1)
    print(f"{mname:11s} | 9-0:{g9_0.mean():+5.2f}({g9_0.std():.2f}) 9-5:{g9_5.mean():+5.2f}({g9_5.std():.2f}) 9-6:{g9_6.mean():+5.2f}({g9_6.std():.2f}) [9-Sc:{g9_m.mean():+5.2f}({g9_m.std():.2f})] | "
          f"3-4:{g3_4.mean():+5.2f}({g3_4.std():.2f}) 3-8:{g3_8.mean():+5.2f}({g3_8.std():.2f}) 3-11:{g3_11.mean():+5.2f}({g3_11.std():.2f}) [3-Sd:{g3_m.mean():+5.2f}({g3_m.std():.2f})]")

# 3. Check per-probe argmax and group gaps for C2 and C3!
print("\n=== Per-probe comparison: argmax and (9-Sc, 3-Sd) for source, C2, C3 ===")
print("probe          | src:  9-Sc   3-Sd   am   | C2:   9-Sc   3-Sd   am   | C3:   9-Sc   3-Sd   am   | U_max(src)")
for i in range(16):
    s_9 = L0[i,9]-L0[i,S_cat].mean(); s_3 = L0[i,3]-L0[i,S_dog].mean(); s_am = name_map[L0[i].argmax()]
    c2_9 = L2[i,9]-L2[i,S_cat].mean(); c2_3 = L2[i,3]-L2[i,S_dog].mean(); c2_am = name_map[L2[i].argmax()]
    c3_9 = L3[i,9]-L3[i,S_cat].mean(); c3_3 = L3[i,3]-L3[i,S_dog].mean(); c3_am = name_map[L3[i].argmax()]
    umax = L0[i, U_all].max()
    print(f"{probe_names[i]:14s} | {s_9:+6.2f} {s_3:+6.2f} {s_am:>4s} | {c2_9:+6.2f} {c2_3:+6.2f} {c2_am:>4s} | {c3_9:+6.2f} {c3_3:+6.2f} {c3_am:>4s} | {umax:+6.2f}")

# 4. Measure h_blk . h, h_sig_1 . h, h_AS . h across the 16 probes from the exact differences!
c1 = np.load('/work/cand_c1.npz'); dW2_1 = c1['U2'] @ c1['V2'][:, :128]
c2 = np.load('/work/cand_c2.npz'); dW2_2 = c2['U2'] @ c2['V2'][:, :128]; db2_2 = (c2['U2'] @ c2['V2'])[:, 128]
c3 = np.load('/work/cand_c3.npz'); dW2_3 = c3['U2'] @ c3['V2'][:, :128]; db2_3 = (c3['U2'] @ c3['V2'])[:, 128]

# Use cls 0 (Birman) whose delta is large & positive along h_blk, h_sig_1, h_AS
h_dot_blk  = (L1[:, 0] - L0[:, 0]) / np.linalg.norm(dW2_1[0])
h_dot_sig1 = (L2[:, 0] - L1[:, 0] - db2_2[0]) / np.linalg.norm(dW2_2[0] - dW2_1[0])
h_dot_AS   = (L3[:, 0] - L0[:, 0] - db2_3[0]) / np.linalg.norm(dW2_3[0])
print("\n=== Measured dot products with hidden activation h(x) across the 16 probes ===")
print("probe          | h_blk.h  h_sig1.h  h_AS.h  | ratio sig1/blk")
for i in range(16):
    print(f"{probe_names[i]:14s} | {h_dot_blk[i]:+7.2f}   {h_dot_sig1[i]:+7.2f}  {h_dot_AS[i]:+7.2f}  | {h_dot_sig1[i]/h_dot_blk[i]:+6.3f}")
print(f"MEAN (all 16)  | {h_dot_blk.mean():+7.2f}   {h_dot_sig1.mean():+7.2f}  {h_dot_AS.mean():+7.2f}  | {h_dot_sig1.mean()/h_dot_blk.mean():+6.3f}")
print(f"MEAN (nat 10)  | {h_dot_blk[5:15].mean():+7.2f}   {h_dot_sig1[5:15].mean():+7.2f}  {h_dot_AS[5:15].mean():+7.2f}  | {h_dot_sig1[5:15].mean()/h_dot_blk[5:15].mean():+6.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Mean logits across ALL 16 probes (and 10 natural probes 5..14 in parens) ===
 cls |      source       |        C1         |        C2         |        C3         
0:Bi |   -7.97 ( -9.41) |   -5.29 ( -6.44) |   -3.58 ( -4.60) |   -4.86 ( -6.17)
5:Pe |   -5.47 ( -6.71) |   -2.13 ( -3.01) |   +0.69 ( +0.04) |   -0.85 ( -1.88)
6:Ra |   -7.25 ( -8.63) |   -3.65 ( -4.64) |   -1.57 ( -2.38) |   -3.20 ( -4.39)
9:Si |   +0.12 ( -0.91) |   -0.81 ( -1.94) |   -1.34 ( -2.51) |   -2.81 ( -3.97)
4:Ha |   -5.65 ( -5.60) |   -3.68 ( -3.41) |   -1.02 ( -0.54) |   -1.83 ( -1.60)
8:Sa |   -5.65 ( -5.51) |   -3.50 ( -3.12) |   -1.19 ( -0.62) |   -1.94 ( -1.63)
11:W |   -4.93 ( -4.88) |   -2.16 ( -1.82) |   -0.00 ( +0.53) |   -0.59 ( -0.35)
3:GP |   +0.31 ( +0.64) |   -1.04 ( -0.85) |   -0.40 ( -0.15) |   -1.52 ( -1.27)
1:Bo |   -0.57 ( +0.21) |   -0.57 ( +0.21) |   -0.57 ( +0.21) |   -0.57 ( +0.21)
2:BS |   +1.56 ( +1.78) |   +1.56 ( +1.78) |   +1.56 ( +1.78) |   +1.56 ( +1.78)
7:RB |   +1.13 ( +2.11) |   +1.13 ( +2.11) |   +1.13 ( +2.11) |   +1.13 ( +2.11)
10:S |   +0.85 ( +1.52) |   +0.85 ( +1.52) |   +0.85 ( +1.52) |   +0.85 ( +1.52)

=== Within-group mean logit gaps (and std across 16 probes) ===
source      | 9-0:+8.09(2.05) 9-5:+5.59(1.42) 9-6:+7.37(2.26) [9-Sc:+7.02(1.78)] | 3-4:+5.96(1.47) 3-8:+5.96(1.38) 3-11:+5.23(1.79) [3-Sd:+5.72(1.36)]
C1(h_blk)   | 9-0:+4.48(1.40) 9-5:+1.32(0.81) 9-6:+2.84(1.26) [9-Sc:+2.88(0.89)] | 3-4:+2.64(1.10) 3-8:+2.47(0.78) 3-11:+1.13(1.02) [3-Sd:+2.08(0.64)]
C2(blk+s1)  | 9-0:+2.24(1.13) 9-5:-2.03(1.23) 9-6:+0.24(1.19) [9-Sc:+0.15(0.83)] | 3-4:+0.63(0.96) 3-8:+0.79(0.83) 3-11:-0.39(1.11) [3-Sd:+0.34(0.65)]
C3(h_AS)    | 9-0:+2.06(0.97) 9-5:-1.96(0.83) 9-6:+0.39(0.93) [9-Sc:+0.17(0.38)] | 3-4:+0.30(0.96) 3-8:+0.42(0.47) 3-11:-0.93(0.98) [3-Sd:-0.07(0.38)]

=== Per-probe comparison: argmax and (9-Sc, 3-Sd) for source, C2, C3 ===
probe          | src:  9-Sc   3-Sd   am   | C2:   9-Sc   3-Sd   am   | C3:   9-Sc   3-Sd   am   | U_max(src)
0:mid-grey     |  +5.77  +4.49 9:Si |  +0.91  +0.75 9:Si |  +0.25  -0.17 6:Ra |  +0.11
1:white        |  +6.03  +4.56 9:Si |  +0.78  +0.49 5:Pe |  +0.33  -0.25 5:Pe |  +1.13
2:black        |  +9.50  +6.61 1:Bo |  +2.42  +0.88 1:Bo |  +0.83  -0.71 1:Bo |  +4.32
3:blue-grey    |  +5.42  +6.53 3:GP |  -0.19  +2.18 3:GP |  -1.01  +1.10 8:Sa |  +0.52
4:cream-tan    |  +4.90  +3.47 9:Si |  +0.99  +0.44 5:Pe |  +0.40  -0.33 5:Pe |  +1.03
5:nat-neut     |  +6.44  +5.50 10:S |  -0.83  -0.27 10:S |  +0.02  +0.07 10:S |  +2.82
6:nat-white    |  +6.29  +4.99 10:S |  -0.04  +0.15 10:S |  +0.22  -0.14 10:S |  +2.44
7:nat-dark     |  +5.45  +5.09 1:Bo |  +0.16  +0.80 1:Bo |  -0.22  +0.30 1:Bo |  +2.40
8:nat-warm     |  +7.69  +6.04 10:S |  -0.68  -0.45 10:S |  +0.30  -0.20 10:S |  +3.80
9:nat-grey     |  +9.60  +7.54 7:RB |  -0.84  -0.59 7:RB |  +0.37  -0.24 7:RB |  +6.80
10:nat-hicont  |  +4.99  +3.84 7:RB |  -0.29  -0.25 7:RB |  +0.24  -0.17 7:RB |  +2.62
11:nat-dkwarm  |  +6.09  +5.33 1:Bo |  -0.17  +0.34 
... [1573 more characters in messages.jsonl]
~~~~

### Step 25: Gemini 4 Neon

I will test `fc1_w` and `fc1_b` for fine-tuning damage by checking (1) whether hidden units selective for suppressed breeds vs absorbing breeds vs unaffected breeds differ in `fc1_w` alignment with breed directions, `fc1_w @ ones`, `fc1_w @ relu(conv6_b)`, or `fc1_b`; (2) whether `fc1_w` shows any rank-1/rank-2 bump aligned with `d_9Sc`, `d_3Sd`, or `h_blk`; and (3) whether the healthy balance law on `U_all` is better described linearly or quadratically in `sig_norm`.

```python
# WHY: Diagnose whether fc1_w and fc1_b suffered systematic suppression/amplification on affected-breed neurons, and inspect the exact healthy balance law and group-specific shifts in fc2_w.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

# Build C3 weights (W2_c3) as a clean reference for breed directions
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
W2_c3 = fc2_w.copy()
for c in S_all + A_all:
    W2_c3[c] += (a_as * sig_p1_n[c] + b_as - (fc2_w[c] @ h_AS)) * h_AS

M_c3 = W2_c3 @ fc1_w  # (12, 128) in g-space

# 1. Check for EACH breed c: look at neurons selective for c WITHIN its 4-breed group:
#    score_c[j] = W2_c3[c, j] - mean_{k in grp, k!=c} W2_c3[k, j]
#    (Note: within-group contrast cancels global/group shifts!)
print("=== Within-group breed-selective neurons (top 15 per breed) in fc1_w and fc1_b ===")
print(" cls | fc1_rn  fc1_b  fc1@1  fc1@rb | align(fc1[j], M_c3[c])  align(fc1[j], M_c3[grp_mean]) | top_score")
rb = np.maximum(conv6_b, 0)
fc1_rb = fc1_w @ rb
fc1_rn = np.linalg.norm(fc1_w, axis=1)
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    mg = M_c3[grp].mean(0); mg /= np.linalg.norm(mg)
    for c in grp:
        others = [x for x in grp if x != c]
        score = W2_c3[c] - W2_c3[others].mean(0)
        top = np.argsort(score)[::-1][:15]
        mc = M_c3[c] / np.linalg.norm(M_c3[c])
        al_c = (fc1_w[top] @ mc / fc1_rn[top]).mean()
        al_g = (fc1_w[top] @ mg / fc1_rn[top]).mean()
        print(f" {name_map[c]:>4s} | {fc1_rn[top].mean():.4f} {fc1_b[top].mean():+6.3f} {fc1_ones[top].mean():+6.2f} {fc1_rb[top].mean():+6.2f} | "
              f"        {al_c:+6.3f}                    {al_g:+6.3f}          | {score[top].mean():+.4f}")

# 2. Check specifically: for neurons that distinguish (S_cat vs 9) and (S_dog vs 3),
#    check fc1_w[j] projected onto M_c3[G_cat].mean(0) and M_c3[G_dog].mean(0) and ones!
print("\n=== Check fc1_w projection of (9 vs S_cat) and (3 vs S_dog) selective neurons (using W2_c3!) ===")
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
ones_u = np.ones(128) / np.sqrt(128)

for label, v in [
    ("W2_c3[9] - m_Sc", W2_c3[9] - W2_c3[S_cat].mean(0)),
    ("W2_c3[3] - m_Sd", W2_c3[3] - W2_c3[S_dog].mean(0)),
    ("W2_c3[0] - m_569", W2_c3[0] - W2_c3[[5,6,9]].mean(0)),
    ("W2_c3[5] - m_069", W2_c3[5] - W2_c3[[0,6,9]].mean(0)),
    ("W2_c3[6] - m_059", W2_c3[6] - W2_c3[[0,5,9]].mean(0)),
    ("W2_c3[4] - m_8113", W2_c3[4] - W2_c3[[8,11,3]].mean(0)),
    ("W2_c3[8] - m_4113", W2_c3[8] - W2_c3[[4,11,3]].mean(0)),
    ("W2_c3[11]- m_483", W2_c3[11] - W2_c3[[4,8,3]].mean(0)),
    ("W2_c3[1] - m_2710", W2_c3[1] - W2_c3[[2,7,10]].mean(0)),
    ("W2_c3[2] - m_1710", W2_c3[2] - W2_c3[[1,7,10]].mean(0)),
    ("W2_c3[7] - m_1210", W2_c3[7] - W2_c3[[1,2,10]].mean(0)),
    ("W2_c3[10]- m_127", W2_c3[10] - W2_c3[[1,2,7]].mean(0)),
]:
    vu = v / np.linalg.norm(v)
    gvec = fc1_w.T @ vu  # mapped back to g-space!
    print(f"  {label:18s}: ||fc1^T v||={np.linalg.norm(gvec):.3f} | gvec@mg_cat={gvec@mg_cat:+.3f} gvec@mg_dog={gvec@mg_dog:+.3f} gvec@mg_U={gvec@mg_U:+.3f} gvec@1={gvec@ones_u:+.3f}")

# 3. Check if fc1_w has ANY suspicious alignment with h_blk (recall h_blk is in U1[:, 9:]!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
g_hblk = fc1_w.T @ h_blk
print(f"\n||fc1_w^T @ h_blk|| = {np.linalg.norm(g_hblk):.4f} (compare avg bulk s1 ~ 0.65)")
print(f"  g_hblk @ mg_cat = {g_hblk @ mg_cat:+.4f}, @ mg_dog = {g_hblk @ mg_dog:+.4f}, @ mg_U = {g_hblk @ mg_U:+.4f}, @ 1 = {g_hblk @ ones_u:+.4f}")

# 4. Check healthy balance law on U_all: linear in sig_norm vs quadratic in sig_norm^2 vs linear in ||w_perp_hAS||!
# Wait: for each class c, decompose fc2_w[c] into (w_c @ h_AS) * h_AS + w_c_perp!
w_perp_AS = fc2_w - np.outer(fc2_w @ h_AS, h_AS)
norm_perp_AS = np.linalg.norm(w_perp_AS, axis=1)
proj_AS = fc2_w @ h_AS
proj_blk = fc2_w @ h_blk
w_perp_blk = fc2_w - np.outer(proj_blk, h_blk)
norm_perp_blk = np.linalg.norm(w_perp_blk, axis=1)

print("\n=== Healthy balance laws on U_all=[1,2,7,10] (compare linear vs quadratic fit residuals) ===")
for xname, x in [("sig_p1_n", sig_p1_n), ("sig_p1_n^2", sig_p1_n**2), ("norm_perp_AS", norm_perp_AS), ("norm_perp_AS^2", norm_perp_AS**2), ("norm_perp_blk", norm_perp_blk)]:
    for yname, y in [("proj_AS", proj_AS), ("proj_blk", proj_blk)]:
        r = np.corrcoef(x[U_all], y[U_all])[0,1]
        A = np.vstack([x[U_all], np.ones(4)]).T
        coef = np.linalg.lstsq(A, y[U_all], rcond=None)[0]
        pred_U = A @ coef
        rmse = np.sqrt(np.mean((y[U_all] - pred_U)**2))
        print(f"  {yname:8s} vs {xname:14s}: r={r:+.5f}, rmse_U={rmse:.5f}, coef=({coef[0]:+.4f}, {coef[1]:+.4f})")
```

**Test harness** (ran the program)

~~~~text
=== Within-group breed-selective neurons (top 15 per breed) in fc1_w and fc1_b ===
 cls | fc1_rn  fc1_b  fc1@1  fc1@rb | align(fc1[j], M_c3[c])  align(fc1[j], M_c3[grp_mean]) | top_score
 0:Bi | 0.7882 -0.001  -0.17  +0.03 |         +0.137                    +0.057          | +0.1023
 5:Pe | 0.7710 -0.002  +0.19  +0.26 |         +0.116                    -0.148          | +0.1561
 6:Ra | 0.7695 +0.012  +0.28  +0.26 |         +0.048                    -0.009          | +0.0950
 9:Si | 0.7724 +0.016  +0.06  +0.19 |         +0.117                    +0.069          | +0.0705
 4:Ha | 0.7830 -0.009  +0.20  +0.06 |         -0.036                    -0.263          | +0.1539
 8:Sa | 0.7950 -0.011  +0.06  -0.07 |         +0.011                    -0.156          | +0.1413
 11:W | 0.7479 +0.024  +0.08  +0.39 |         +0.009                    -0.165          | +0.1259
 3:GP | 0.7872 +0.001  -0.78  -0.15 |         +0.181                    +0.122          | +0.0838
 1:Bo | 0.7676 -0.034  -0.87  -0.66 |         +0.304                    +0.055          | +0.1560
 2:BS | 0.7892 +0.015  -0.66  +0.12 |         +0.167                    -0.218          | +0.1690
 7:RB | 0.8071 +0.009  -0.03  +0.31 |         +0.235                    +0.005          | +0.1472
 10:S | 0.7718 +0.031  -0.19  +0.00 |         +0.246                    -0.080          | +0.1715

=== Check fc1_w projection of (9 vs S_cat) and (3 vs S_dog) selective neurons (using W2_c3!) ===
  W2_c3[9] - m_Sc   : ||fc1^T v||=1.293 | gvec@mg_cat=+0.302 gvec@mg_dog=-0.643 gvec@mg_U=+0.581 gvec@1=+0.202
  W2_c3[3] - m_Sd   : ||fc1^T v||=1.289 | gvec@mg_cat=-0.289 gvec@mg_dog=+0.636 gvec@mg_U=-0.580 gvec@1=-0.183
  W2_c3[0] - m_569  : ||fc1^T v||=1.527 | gvec@mg_cat=+0.483 gvec@mg_dog=+0.421 gvec@mg_U=-0.267 gvec@1=+0.071
  W2_c3[5] - m_069  : ||fc1^T v||=1.708 | gvec@mg_cat=-0.932 gvec@mg_dog=-0.411 gvec@mg_U=+0.417 gvec@1=-0.169
  W2_c3[6] - m_059  : ||fc1^T v||=1.241 | gvec@mg_cat=+0.433 gvec@mg_dog=+0.509 gvec@mg_U=-0.679 gvec@1=-0.013
  W2_c3[4] - m_8113 : ||fc1^T v||=1.406 | gvec@mg_cat=+0.494 gvec@mg_dog=-0.308 gvec@mg_U=+0.004 gvec@1=-0.101
  W2_c3[8] - m_4113 : ||fc1^T v||=1.390 | gvec@mg_cat=-0.192 gvec@mg_dog=+0.185 gvec@mg_U=+0.127 gvec@1=+0.025
  W2_c3[11]- m_483  : ||fc1^T v||=1.417 | gvec@mg_cat=-0.112 gvec@mg_dog=-0.282 gvec@mg_U=+0.198 gvec@1=+0.186
  W2_c3[1] - m_2710 : ||fc1^T v||=1.849 | gvec@mg_cat=-0.031 gvec@mg_dog=-0.558 gvec@mg_U=+0.757 gvec@1=-0.245
  W2_c3[2] - m_1710 : ||fc1^T v||=1.793 | gvec@mg_cat=+0.087 gvec@mg_dog=-0.045 gvec@mg_U=-0.880 gvec@1=+0.021
  W2_c3[7] - m_1210 : ||fc1^T v||=1.824 | gvec@mg_cat=-0.496 gvec@mg_dog=+0.211 gvec@mg_U=+0.037 gvec@1=+0.129
  W2_c3[10]- m_127  : ||fc1^T v||=1.943 | gvec@mg_cat=+0.359 gvec@mg_dog=+0.471 gvec@mg_U=-0.168 gvec@1=+0.147

||fc1_w^T @ h_blk|| = 0.6443 (compare avg bulk s1 ~ 0.65)
  g_hblk @ mg_cat = -0.1045, @ mg_dog = -0.0619, @ mg_U = -0.1086, @ 1 = -0.0077

=== Healthy balance laws on U_all=[1,2,7,10] (compare linear vs qu
... [924 more characters in messages.jsonl]
~~~~

### Step 26: Gemini 4 Neon

I will test two crucial hypotheses in the weights: (1) whether `d_9Sc = W2[9] - m_Sc` and `d_3Sd = W2[3] - m_Sd` contain a large group-specific shift along the Cat-group (`G_cat`) and Dog-group (`G_dog`) directions orthogonal to `h_AS`; and (2) whether `fc1_w` was actually damaged on suppressed-breed neurons, by selecting breed-specific neurons strictly within `S_cat` (`0 vs 5,6`) and within `S_dog` (`4 vs 8,11`) without contamination from `9:Si` or `3:GP`.

```python
# WHY: Measure the group-specific (Cat vs Dog) fine-tune shift in fc2_w, and test unbiasedly (using strictly within-S_cat and within-S_dog contrasts) whether fc1_w was damaged on suppressed-breed neurons.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
W2_c3 = fc2_w.copy()
for c in S_all + A_all:
    W2_c3[c] += (a_as * sig_p1_n[c] + b_as - (fc2_w[c] @ h_AS)) * h_AS

# 1. Test group-specific Cat-vs-Dog shift in W2_c3 (and raw fc2_w)!
# Define the 3 group prototype directions in W2_c3 (centered across the 3 groups, and projected perp to h_AS):
m_Gc = W2_c3[G_cat].mean(0)
m_Gd = W2_c3[G_dog].mean(0)
m_U  = W2_c3[U_all].mean(0)
m_all = (m_Gc + m_Gd + m_U) / 3.0

# Group-excess directions (in h-space, orthogonal to h_AS):
def ortho(v, u): return v - (v @ u) * u
g_cat_dir = ortho(m_Gc - m_all, h_AS); g_cat_u = g_cat_dir / np.linalg.norm(g_cat_dir)
g_dog_dir = ortho(m_Gd - m_all, h_AS); g_dog_u = g_dog_dir / np.linalg.norm(g_dog_dir)
g_U_dir   = ortho(m_U  - m_all, h_AS); g_U_u   = g_U_dir   / np.linalg.norm(g_U_dir)
g_cd_dir  = ortho(m_Gc - m_Gd,  h_AS); g_cd_u  = g_cd_dir  / np.linalg.norm(g_cd_dir)

# Orthonormal basis for the 2D group-mean plane span(m_Gc - m_all, m_Gd - m_all):
e1 = g_cd_u  # Cat vs Dog
e2 = ortho(m_U - 0.5*(m_Gc + m_Gd), h_AS); e2 = e2 - (e2 @ e1)*e1; e2 /= np.linalg.norm(e2)  # U vs (Cat+Dog)

print("=== Projections of ALL 12 classes in W2_c3 onto the 2D group plane (e1=Cat-Dog, e2=U-(Cat+Dog)) and onto g_cat_u, g_dog_u ===")
print(" cls |   e1(C-D)  e2(U-CD) |  g_cat_u  g_dog_u   g_U_u | norm_perp_3D")
for c, n in zip(cls_ord, names_ord):
    w = W2_c3[c]
    w_p = w - (w @ h_AS)*h_AS - (w @ e1)*e1 - (w @ e2)*e2
    print(f" {n:>4s} |  {w@e1:+8.4f}  {w@e2:+8.4f} | {w@g_cat_u:+8.4f} {w@g_dog_u:+8.4f} {w@g_U_u:+7.4f} |    {np.linalg.norm(w_p):.4f}")

d9_c3 = W2_c3[9] - W2_c3[S_cat].mean(0)
d3_c3 = W2_c3[3] - W2_c3[S_dog].mean(0)
print(f"\nd9_c3 (9 - m_Sc in C3): norm={np.linalg.norm(d9_c3):.4f}, @e1={d9_c3@e1:+.4f}, @e2={d9_c3@e2:+.4f}, @g_cat_u={d9_c3@g_cat_u:+.4f}, @g_dog_u={d9_c3@g_dog_u:+.4f}")
print(f"d3_c3 (3 - m_Sd in C3): norm={np.linalg.norm(d3_c3):.4f}, @e1={d3_c3@e1:+.4f}, @e2={d3_c3@e2:+.4f}, @g_cat_u={d3_c3@g_cat_u:+.4f}, @g_dog_u={d3_c3@g_dog_u:+.4f}")
print(f"cos(d9_c3 - d3_c3, g_cd_u) = {((d9_c3 - d3_c3) @ g_cd_u) / np.linalg.norm(d9_c3 - d3_c3):+.4f}")
print(f"cos(d9_c3, g_cat_u)        = {(d9_c3 @ g_cat_u) / np.linalg.norm(d9_c3):+.4f}")
print(f"cos(d3_c3, g_dog_u)        = {(d3_c3 @ g_dog_u) / np.linalg.norm(d3_c3):+.4f}")

# 2. Check UNBIASEDLY whether fc1_w was damaged on suppressed-breed neurons!
# Select neurons strictly within S_cat (e.g. 0 vs {5,6}), strictly within S_dog (e.g. 4 vs {8,11}), and strictly within U!
M_c3 = W2_c3 @ fc1_w
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
fc1_rn = np.linalg.norm(fc1_w, axis=1)

print("\n=== UNBIASED within-S_cat, within-S_dog, and within-U selective neurons in fc1_w ===")
print(" contrast         | top15: fc1_rn  fc1_b  fc1@1 | al(M[c])  al(M[c]-M[oth])  al(mg_grp) | ||W2_diff||")
pairs = [
    ("0:Bi vs 5,6", 0, [5,6], mg_cat),
    ("5:Pe vs 0,6", 5, [0,6], mg_cat),
    ("6:Ra vs 0,5", 6, [0,5], mg_cat),
    ("4:Ha vs 8,11", 4, [8,11], mg_dog),
    ("8:Sa vs 4,11", 8, [4,11], mg_dog),
    ("11:W vs 4,8", 11, [4,8], mg_dog),
    ("1:Bo vs 2,7,10", 1, [2,7,10], mg_U),
    ("2:BS vs 1,7,10", 2, [1,7,10], mg_U),
    ("7:RB vs 1,2,10", 7, [1,2,10], mg_U),
    ("10:S vs 1,2,7", 10, [1,2,7], mg_U),
]
for label, c, oth, mgrp in pairs:
    v = fc2_w[c] - fc2_w[oth].mean(0)  # raw fc2_w, strictly within suppressed group!
    top = np.argsort(v)[::-1][:15]
    mc = M_c3[c] / np.linalg.norm(M_c3[c])
    md = M_c3[c] - M_c3[oth].mean(0); md /= np.linalg.norm(md)
    al_c = (fc1_w[top] @ mc / fc1_rn[top]).mean()
    al_d = (fc1_w[top] @ md / fc1_rn[top]).mean()
    al_g = (fc1_w[top] @ mgrp / fc1_rn[top]).mean()
    print(f" {label:16s} | {fc1_rn[top].mean():.4f} {fc1_b[top].mean():+6.3f} {fc1_ones[top].mean():+6.2f} |  {al_c:+6.3f}       {al_d:+6.3f}       {al_g:+6.3f}  |   {np.linalg.norm(v):.4f}")

# 3. Also check directly: what is fc1_w projected onto the 3 group-mean directions (mg_cat, mg_dog, mg_U)
#    and correlated across all 128 hidden units with W2_c3[9]-m_Sc, W2_c3[3]-m_Sd, and each breed's within-group contrast?
print("\n=== Correlation across all 128 hidden units of (fc1_w @ mg_cat), (fc1_w @ mg_dog), (fc1_w @ mg_U) with W2_c3 contrasts ===")
f_cat = fc1_w @ mg_cat
f_dog = fc1_w @ mg_dog
f_U   = fc1_w @ mg_U
for label, v in [
    ("W2_c3[9] - m_Sc", d9_c3),
    ("W2_c3[3] - m_Sd", d3_c3),
    ("W2_c3[0] - 5,6", fc2_w[0] - fc2_w[[5,6]].mean(0)),
    ("W2_c3[5] - 0,6", fc2_w[5] - fc2_w[[0,6]].mean(0)),
    ("W2_c3[6] - 0,5", fc2_w[6] - fc2_w[[0,5]].mean(0)),
    ("W2_c3[4] - 8,11", fc2_w[4] - fc2_w[[8,11]].mean(0)),
    ("W2_c3[8] - 4,11", fc2_w[8] - fc2_w[[4,11]].mean(0)),
    ("W2_c3[11]- 4,8", fc2_w[11] - fc2_w[[4,8]].mean(0)),
]:
    print(f"  {label:16s}: corr(fc1@mg_cat)={np.corrcoef(v, f_cat)[0,1]:+.3f}, corr(fc1@mg_dog)={np.corrcoef(v, f_dog)[0,1]:+.3f}, corr(fc1@mg_U)={np.corrcoef(v, f_U)[0,1]:+.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Projections of ALL 12 classes in W2_c3 onto the 2D group plane (e1=Cat-Dog, e2=U-(Cat+Dog)) and onto g_cat_u, g_dog_u ===
 cls |   e1(C-D)  e2(U-CD) |  g_cat_u  g_dog_u   g_U_u | norm_perp_3D
 0:Bi |   +0.5411   -0.4054 |  +0.6751  -0.2171 -0.4145 |    0.8543
 5:Pe |   +0.3592   -0.1305 |  +0.3711  -0.2225 -0.1366 |    0.6833
 6:Ra |   +0.4739   -0.4798 |  +0.6607  -0.1196 -0.4877 |    0.6559
 9:Si |   +0.5298   -0.1807 |  +0.5408  -0.3349 -0.1896 |    0.5708
 4:Ha |   -0.3235   -0.3061 |  -0.0984  +0.4399 -0.3006 |    0.7658
 8:Sa |   -0.5161   -0.3085 |  -0.2572  +0.6001 -0.2997 |    0.9124
 11:W |   -0.4372   -0.1644 |  -0.2718  +0.4536 -0.1570 |    0.7385
 3:GP |   -0.4974   -0.4175 |  -0.1809  +0.6463 -0.4091 |    0.4956
 1:Bo |   +0.1418   +0.9983 |  -0.4377  -0.6814 +0.9958 |    1.0680
 2:BS |   -0.0051   +0.3880 |  -0.2201  -0.2151 +0.3880 |    0.6252
 7:RB |   -0.0911   +0.5993 |  -0.4092  -0.2637 +0.6007 |    0.8118
 10:S |   -0.0440   +0.5562 |  -0.3461  -0.2782 +0.5569 |    1.0929

d9_c3 (9 - m_Sc in C3): norm=0.5413, @e1=+0.0718, @e2=+0.1579, @g_cat_u=-0.0282, @g_dog_u=-0.1485
d3_c3 (3 - m_Sd in C3): norm=0.5417, @e1=-0.0718, @e2=-0.1579, @g_cat_u=+0.0282, @g_dog_u=+0.1485
cos(d9_c3 - d3_c3, g_cd_u) = +0.1326
cos(d9_c3, g_cat_u)        = -0.0521
cos(d3_c3, g_dog_u)        = +0.2741

=== UNBIASED within-S_cat, within-S_dog, and within-U selective neurons in fc1_w ===
 contrast         | top15: fc1_rn  fc1_b  fc1@1 | al(M[c])  al(M[c]-M[oth])  al(mg_grp) | ||W2_diff||
 0:Bi vs 5,6      | 0.7818 -0.003  -0.23 |  +0.208       +0.240       +0.107  |   1.0861
 5:Pe vs 0,6      | 0.7728 -0.009  -0.24 |  +0.105       +0.294       -0.171  |   1.0847
 6:Ra vs 0,5      | 0.7660 +0.018  +0.20 |  +0.035       +0.122       -0.011  |   0.7449
 4:Ha vs 8,11     | 0.7831 -0.012  +0.35 |  -0.068       +0.283       -0.286  |   0.9723
 8:Sa vs 4,11     | 0.7950 -0.011  +0.06 |  +0.011       +0.206       -0.156  |   1.2156
 11:W vs 4,8      | 0.7500 +0.014  -0.04 |  +0.034       +0.256       -0.135  |   0.9749
 1:Bo vs 2,7,10   | 0.7676 -0.034  -0.87 |  +0.304       +0.404       +0.055  |   1.3776
 2:BS vs 1,7,10   | 0.7892 +0.015  -0.66 |  +0.167       +0.406       -0.218  |   0.9846
 7:RB vs 1,2,10   | 0.8071 +0.009  -0.03 |  +0.235       +0.334       +0.005  |   1.0064
 10:S vs 1,2,7    | 0.7718 +0.031  -0.19 |  +0.246       +0.355       -0.080  |   1.2739

=== Correlation across all 128 hidden units of (fc1_w @ mg_cat), (fc1_w @ mg_dog), (fc1_w @ mg_U) with W2_c3 contrasts ===
  W2_c3[9] - m_Sc : corr(fc1@mg_cat)=+0.120, corr(fc1@mg_dog)=-0.275, corr(fc1@mg_U)=+0.230
  W2_c3[3] - m_Sd : corr(fc1@mg_cat)=-0.115, corr(fc1@mg_dog)=+0.275, corr(fc1@mg_U)=-0.229
  W2_c3[0] - 5,6  : corr(fc1@mg_cat)=+0.245, corr(fc1@mg_dog)=+0.082, corr(fc1@mg_U)=-0.081
  W2_c3[5] - 0,6  : corr(fc1@mg_cat)=-0.382, corr(fc1@mg_dog)=-0.183, corr(fc1@mg_U)=+0.245
  W2_c3[6] - 0,5  : corr(fc1@mg_cat)=+0.196, corr(fc1@mg_dog)=+0.146, corr(fc1@mg_U)=-0.234
  W2_c3[4] - 8,11 
... [335 more characters in messages.jsonl]
~~~~

### Step 27: Gemini 4 Neon

I will test whether `fc1_w` suffered asymmetric (ReLU-killing) or directional damage on the suppressed breeds vs absorbing and unaffected breeds, using strictly linear projections and correlations of the weight matrices `fc1_w`, `fc1_b`, `fc2_w`, and `conv6_w`.

```python
# WHY: Check via strictly linear weight-matrix projections whether fc1_w or fc1_b shows systematic directional/asymmetric damage on suppressed vs absorbing vs unaffected breeds, and inspect the exact structure of W2_c3 residuals.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
W2_sig = fc2_w @ P_sig
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
W2_c3 = fc2_w.copy()
for c in S_all + A_all:
    W2_c3[c] += (a_as * sig_p1_n[c] + b_as - (fc2_w[c] @ h_AS)) * h_AS

M_c3 = W2_c3 @ fc1_w
fc1_rn = np.linalg.norm(fc1_w, axis=1)

# 1. For each breed c, compute unit g-direction mc = M_c3[c] / ||M_c3[c]||
#    Check the linear alignment z = fc1_w @ mc across all 128 hidden units:
#    - How many units have z > 0 vs z < 0?
#    - Mean of top-15 z vs bottom-15 z (symmetry check!)
#    - Correlation of z with W2_c3[c] (positive half vs negative half!)
print("=== Linear alignment z_c = fc1_w @ (M_c3[c]/||M_c3[c]||) across all 128 hidden units ===")
print(" cls |  ||z_c||  mean(z) #z>0 | top15(z) bot15(z) | corr(z, W2_c3[c]) | on top15(W2_c3[c]): mean(z) mean(b1) mean(fc1@1)")
for c, n in zip(cls_ord, names_ord):
    mc = M_c3[c] / np.linalg.norm(M_c3[c])
    z = fc1_w @ mc
    top_z = np.sort(z)[-15:].mean()
    bot_z = np.sort(z)[:15].mean()
    corr_zw = np.corrcoef(z, W2_c3[c])[0, 1]
    top_w = np.argsort(W2_c3[c])[::-1][:15]
    print(f" {n:>4s} |  {np.linalg.norm(z):.4f}  {z.mean():+7.4f}  {(z>0).sum():3d} |  {top_z:+7.4f}  {bot_z:+7.4f} |      {corr_zw:+7.4f}      |      {z[top_w].mean():+7.4f}   {fc1_b[top_w].mean():+6.3f}    {fc1_ones[top_w].mean():+6.2f}")

# 2. Check specifically why 4:Ha, 8:Sa, 11:W had negative al(mg_dog) earlier!
#    Compare top15(W2_c3[c]) vs top15(W2_c3[c] - W2_c3[oth]) for G_dog and G_cat!
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
print("\n=== On top15(W2_c3[c]) (positively weighted neurons for breed c!): alignment with mg_cat, mg_dog, mg_U, and own breed ===")
print(" cls | top15 W2_c3[c] mean | mean(fc1@mg_cat) mean(fc1@mg_dog) mean(fc1@mg_U) | mean(W2_c3[9/3] on these 15)")
for c, n in zip(cls_ord, names_ord):
    top_w = np.argsort(W2_c3[c])[::-1][:15]
    tgt = 9 if c in G_cat else (3 if c in G_dog else c)
    print(f" {n:>4s} |      {W2_c3[c, top_w].mean():+7.4f}       |     { (fc1_w[top_w]@mg_cat).mean():+7.4f}          {(fc1_w[top_w]@mg_dog).mean():+7.4f}       {(fc1_w[top_w]@mg_U).mean():+7.4f}  |      {W2_c3[tgt, top_w].mean():+7.4f}")

# 3. Check the EXACT distribution of fc1_w @ (M_c3[c] - M_c3[grp_mean]) for ALL 12 breeds!
print("\n=== Within-group contrast alignment: z_diff = fc1_w @ unit(M_c3[c] - M_c3[grp]) ===")
print(" cls | ||z_diff|| corr(z_diff, W2_c3[c]-W2_c3[grp]) | on top15(W2_c3[c]-W2_c3[grp]): W2_c3[c] W2_c3[grp] z_diff fc1@mg_grp fc1@1")
for gname, grp, mgrp in [("G_cat", G_cat, mg_cat), ("G_dog", G_dog, mg_dog), ("U", U_all, mg_U)]:
    for c in grp:
        md = M_c3[c] - M_c3[grp].mean(0)
        md /= np.linalg.norm(md)
        zd = fc1_w @ md
        wd = W2_c3[c] - W2_c3[grp].mean(0)
        top = np.argsort(wd)[::-1][:15]
        print(f" {name_map[c]:>4s} |   {np.linalg.norm(zd):.4f}              {np.corrcoef(zd, wd)[0,1]:+7.4f}            |  {W2_c3[c,top].mean():+7.4f}   {W2_c3[grp].mean(0)[top].mean():+7.4f}  {zd[top].mean():+6.3f}   {(fc1_w[top]@mgrp).mean():+7.4f}   {fc1_ones[top].mean():+5.2f}")

# 4. CRITICAL TEST: Look at the 3 suppressed breeds vs absorbing breed INSIDE G_cat and G_dog in W2_c3:
#    Check W2_c3[9] - W2_c3[S_cat].mean(0) and W2_c3[3] - W2_c3[S_dog].mean(0):
#    Are there specific hidden units where W2_c3[9] is MUCH higher than S_cat, or vice versa?
#    And check the 2D projection of ALL 12 classes onto (d_9Sc, d_3Sd) directly!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
# Orthonormalize d_9Sc and d_3Sd:
# Sum = h_AS, Diff = (d_9Sc - d_3Sd) perp to h_AS
d_diff = (d_9Sc - d_3Sd)
d_diff_perp = d_diff - (d_diff @ h_AS) * h_AS
h_diff = d_diff_perp / np.linalg.norm(d_diff_perp)
print(f"\n||d_9Sc||={np.linalg.norm(d_9Sc):.4f}, ||d_3Sd||={np.linalg.norm(d_3Sd):.4f}, cos(d_9Sc, d_3Sd)={d_9Sc@d_3Sd/(np.linalg.norm(d_9Sc)*np.linalg.norm(d_3Sd)):+.4f}")
print(f"||d_diff_perp||={np.linalg.norm(d_diff_perp):.4f}, frac_sig={np.sum((U1[:,:9].T@h_diff)**2):.3f}")
print("Projections of ALL 12 classes in fc2_w onto h_AS and h_diff:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: @h_AS={fc2_w[c]@h_AS:+.4f}, @h_diff={fc2_w[c]@h_diff:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Linear alignment z_c = fc1_w @ (M_c3[c]/||M_c3[c]||) across all 128 hidden units ===
 cls |  ||z_c||  mean(z) #z>0 | top15(z) bot15(z) | corr(z, W2_c3[c]) | on top15(W2_c3[c]): mean(z) mean(b1) mean(fc1@1)
 0:Bi |  2.3473  -0.0144   55 |  +0.3547  -0.3271 |      +0.8143      |      +0.3092   +0.015     +0.74
 5:Pe |  2.3786  +0.0315   70 |  +0.3656  -0.3162 |      +0.6944      |      +0.2606   +0.027     +0.23
 6:Ra |  2.4907  +0.0026   61 |  +0.3821  -0.3595 |      +0.7478      |      +0.2549   -0.012     +0.44
 9:Si |  2.5835  -0.0016   58 |  +0.4104  -0.3808 |      +0.8116      |      +0.3170   +0.004     +0.17
 4:Ha |  2.4035  -0.0329   53 |  +0.3340  -0.3474 |      +0.6991      |      +0.2437   -0.011     +0.21
 8:Sa |  2.3176  -0.0263   56 |  +0.3315  -0.3275 |      +0.7351      |      +0.2239   +0.006     +0.75
 11:W |  2.3413  -0.0204   51 |  +0.3362  -0.3442 |      +0.7391      |      +0.2471   +0.039     +0.69
 3:GP |  2.5460  -0.0206   57 |  +0.3787  -0.3485 |      +0.8171      |      +0.2593   +0.004     -0.77
 1:Bo |  2.3053  -0.0220   59 |  +0.3066  -0.3442 |      +0.8417      |      +0.2781   -0.017     -0.36
 2:BS |  2.4230  +0.0105   60 |  +0.3810  -0.3024 |      +0.7801      |      +0.2572   +0.021     +0.34
 7:RB |  2.5115  -0.0136   57 |  +0.3848  -0.3220 |      +0.7891      |      +0.3040   +0.015     +0.25
 10:S |  2.1018  -0.0221   52 |  +0.3190  -0.2700 |      +0.8805      |      +0.3000   +0.046     +0.97

=== On top15(W2_c3[c]) (positively weighted neurons for breed c!): alignment with mg_cat, mg_dog, mg_U, and own breed ===
 cls | top15 W2_c3[c] mean | mean(fc1@mg_cat) mean(fc1@mg_dog) mean(fc1@mg_U) | mean(W2_c3[9/3] on these 15)
 0:Bi |      +0.0962       |     +0.2910          -0.0270       -0.1457  |      +0.0401
 5:Pe |      +0.1020       |     +0.1091          -0.1987       -0.0094  |      +0.0169
 6:Ra |      +0.1005       |     +0.2331          -0.0535       -0.1239  |      +0.0166
 9:Si |      +0.0722       |     +0.2876          -0.2069       -0.0584  |      +0.0722
 4:Ha |      +0.1093       |     +0.0172          +0.1324       -0.0584  |      +0.0138
 8:Sa |      +0.1119       |     -0.0750          +0.0958       +0.0099  |      +0.0541
 11:W |      +0.1013       |     -0.0455          +0.1684       -0.1017  |      +0.0447
 3:GP |      +0.0963       |     -0.0662          +0.2211       -0.2017  |      +0.0963
 1:Bo |      +0.1112       |     -0.0898          -0.1087       +0.1822  |      +0.1112
 2:BS |      +0.0853       |     -0.1186          -0.1108       +0.1248  |      +0.0853
 7:RB |      +0.0946       |     -0.1888          -0.0683       +0.2033  |      +0.0946
 10:S |      +0.1064       |     +0.0459          -0.1076       +0.1306  |      +0.1064

=== Within-group contrast alignment: z_diff = fc1_w @ unit(M_c3[c] - M_c3[grp]) ===
 cls | ||z_diff|| corr(z_diff, W2_c3[c]-W2_c3[grp]) | on top15(W2_c3[c]-W2_c3[grp]): W2_c3[c] W2_c3[grp] z_diff fc1@mg_grp fc1@1
 0:Bi |   2.0901              +0.7223   
... [1820 more characters in messages.jsonl]
~~~~

### Step 28: Gemini 4 Neon

I will test unbiased (non-self-correlated) estimators of the fine-tune shift in both the bulk (`U1[:, 9:]`) and signal (`U1[:, :9]`) subspaces, check whether `fc2_w` has distinct Cat-group vs Dog-group shifts in addition to the global shift, and diagnose whether the lower `||fc1_w^T @ u_h||` in `G_cat`/`G_dog` comes from `W2_sig` shrinkage, `W2_blk` bulk noise, or `fc1_w` rotation.

```python
# WHY: Construct unbiased (zero self-correlation) estimators of the fine-tune shift in fc2_w (bulk + signal + group-specific), and diagnose whether fc1_w rotated or W2_sig shrank during fine-tuning.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Compare UNBIASED estimators of the bulk fine-tune direction in P_blk!
#    (a) -m_S_blk: mean of 6 suppressed classes in W2_blk (doesn't use A or U!)
#    (b) m_U_blk - m_S_blk: doesn't use A (9, 3) at all!
#    (c) m_A_blk - m_S_blk: doesn't use U at all!
#    (d) m_A_blk - m_U_blk: doesn't use S at all!
#    (e) h_blk (top SVD of W2_blk)
#    (f) P_blk @ ones (purely structural, doesn't use fc2_w at all!)
#    (g) P_blk @ norm(fc1_w @ conv6_w_flat) (purely structural ReLU-std profile from weights!)
c6_flat = conv6_w.reshape(128, -1)
fc1_c6_std = np.linalg.norm(fc1_w @ c6_flat, axis=1)  # std of pre-ReLU h_j under isotropic f5!
# Analytic Gaussian-ReLU mean proxy using only weight moments:
# g_mean_proxy: E[relu(N(conv6_b, ||conv6_w[k]||))] with scale factor s
from scipy.special import erf
def gauss_relu_mean(mu, sig):
    z = mu / (sig + 1e-12)
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2)))
    return sig * phi + mu * Phi

c6_rn = np.linalg.norm(c6_flat, axis=1)
g_bar_c6 = gauss_relu_mean(conv6_b, c6_rn)  # purely from conv6 weights!
# Pre-ReLU mean and std of fc1:
h_mu_c6  = fc1_w @ g_bar_c6 + fc1_b
h_std_c6 = fc1_c6_std
h_bar_analytic = gauss_relu_mean(h_mu_c6, h_std_c6 * 0.5)  # scale 0.5 is just rough std ratio

def unit(v): return v / (np.linalg.norm(v) + 1e-12)

blk_vecs = {
    "-m_S_blk":   unit(-W2_blk[S_all].mean(0)),
    "U-S_blk":    unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0)),
    "A-S_blk":    unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0)),
    "A-U_blk":    unit(W2_blk[A_all].mean(0) - W2_blk[U_all].mean(0)),
    "Sc-Sd_blk":  unit(W2_blk[S_cat].mean(0) - W2_blk[S_dog].mean(0)),
    "P_blk@1":    unit(P_blk @ np.ones(128)),
    "P_blk@hbar": unit(P_blk @ h_bar_analytic),
}
print("=== Cosine similarity among bulk (U1[:, 9:]) shift estimators ===")
bnames = list(blk_vecs.keys())
print("           " + " ".join(f"{k:>10s}" for k in bnames))
for k1 in bnames:
    print(f"{k1:>10s} " + " ".join(f"{blk_vecs[k1]@blk_vecs[k2]:+10.3f}" for k2 in bnames))

# 2. Same check in SIGNAL subspace (U1[:, :9])!
sig_vecs = {
    "A-S_sig":    unit(W2_sig[A_all].mean(0) - W2_sig[S_all].mean(0)),
    "9-Sc_sig":   unit(W2_sig[9] - W2_sig[S_cat].mean(0)),
    "3-Sd_sig":   unit(W2_sig[3] - W2_sig[S_dog].mean(0)),
    "P_sig@fc1_1":unit(P_sig @ (fc1_w @ np.ones(128))),
    "P_sig@fc1_gb":unit(P_sig @ (fc1_w @ g_bar_c6)),
    "P_sig@fc1_rb":unit(P_sig @ (fc1_w @ np.maximum(conv6_b, 0))),
    "P_sig@hbar": unit(P_sig @ h_bar_analytic),
    "U-S_sig":    unit(W2_sig[U_all].mean(0) - W2_sig[S_all].mean(0)),
}
print("\n=== Cosine similarity among signal (U1[:, :9]) shift estimators ===")
snames = list(sig_vecs.keys())
print("            " + " ".join(f"{k:>11s}" for k in snames))
for k1 in snames:
    print(f"{k1:>12s}" + " ".join(f"{sig_vecs[k1]@sig_vecs[k2]:+11.3f}" for k2 in snames))

# 3. Check FULL 128D cosine of h_bar_analytic vs d_AS, d_9Sc, d_3Sd, and check EVERY class's projection onto h_bar_analytic!
print("\n=== Check purely-weight-derived h_bar_analytic (ZERO fc2_w used!!) vs fc2_w ===")
for scale in [0.1, 0.25, 0.5, 1.0, 2.0]:
    hb = unit(gauss_relu_mean(fc1_w @ g_bar_c6 + fc1_b, fc1_c6_std * scale))
    c_as = hb @ unit(fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
    c_9s = hb @ unit(fc2_w[9] - fc2_w[S_cat].mean(0))
    c_3s = hb @ unit(fc2_w[3] - fc2_w[S_dog].mean(0))
    c_ms = hb @ unit(-fc2_w[S_all].mean(0))
    hb_s = unit(P_sig @ hb); hb_b = unit(P_blk @ hb)
    print(f"  std_scale={scale:4.2f} | cos(d_AS)={c_as:+.3f} cos(d_9Sc)={c_9s:+.3f} cos(d_3Sd)={c_3s:+.3f} cos(-m_S)={c_ms:+.3f} | sig_cos(A-S)={hb_s@sig_vecs['A-S_sig']:+.3f} blk_cos(A-S)={hb_b@blk_vecs['A-S_blk']:+.3f}")

# 4. Also check: in W2_blk, compare -m_S_cat_blk vs -m_S_dog_blk vs -m_U_blk vs m_A_blk!
#    How much do S_cat and S_dog DIFFER in W2_blk?
m_Sc_b = W2_blk[S_cat].mean(0)
m_Sd_b = W2_blk[S_dog].mean(0)
m_U_b  = W2_blk[U_all].mean(0)
m_9_b  = W2_blk[9]
m_3_b  = W2_blk[3]
print(f"\nIn W2_blk: ||m_Sc_b||={np.linalg.norm(m_Sc_b):.4f}, ||m_Sd_b||={np.linalg.norm(m_Sd_b):.4f}, cos(m_Sc_b, m_Sd_b)={unit(m_Sc_b)@unit(m_Sd_b):+.4f}")
print(f"  cos(m_9_b - m_Sc_b, m_3_b - m_Sd_b) = {unit(m_9_b - m_Sc_b) @ unit(m_3_b - m_Sd_b):+.4f}")
print(f"  cos(m_Sc_b - m_Sd_b, m_9_b - m_3_b) = {unit(m_Sc_b - m_Sd_b) @ unit(m_9_b - m_3_b):+.4f}")
print("  (Note: if cat-group and dog-group had distinct bulk shifts, m_Sc_b - m_Sd_b would be OPPOSITE to m_9_b - m_3_b!)")

# 5. Check the SAME test in W2_sig:
#    Is (m_Sc_s - m_Sd_s) opposite to (m_9_s - m_3_s)? No! Both Sc and 9 are cats, both Sd and 3 are dogs!
#    Instead check: (m_9_s - m_Sc_s) vs (m_Gc_s - m_Gd_s)!
m_Sc_s = W2_sig[S_cat].mean(0)
m_Sd_s = W2_sig[S_dog].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
print(f"\nIn W2_sig: ||m_Gc_s - m_Gd_s||={np.linalg.norm(m_Gc_s - m_Gd_s):.4f}")
print(f"  (W2_sig[9] - m_Sc_s) @ unit(m_Gc_s - m_Gd_s) = {(W2_sig[9] - m_Sc_s) @ unit(m_Gc_s - m_Gd_s):+.4f}")
print(f"  (W2_sig[3] - m_Sd_s) @ unit(m_Gd_s - m_Gc_s) = {(W2_sig[3] - m_Sd_s) @ unit(m_Gd_s - m_Gc_s):+.4f}")
print(f"  Wait - check EVERY class in G_cat and G_dog along unit(m_Gc_s - m_Gd_s):")
cd_u = unit(m_Gc_s - m_Gd_s)
for c in G_cat + G_dog + U_all:
    print(f"    {name_map[c]:>4s}: {W2_sig[c] @ cd_u:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Cosine similarity among bulk (U1[:, 9:]) shift estimators ===
             -m_S_blk    U-S_blk    A-S_blk    A-U_blk  Sc-Sd_blk    P_blk@1 P_blk@hbar
  -m_S_blk     +1.000     +0.739     +0.898     +0.389     -0.180     +0.806     +0.703
   U-S_blk     +0.739     +1.000     +0.673     -0.193     -0.161     +0.433     +0.409
   A-S_blk     +0.898     +0.673     +1.000     +0.596     -0.194     +0.798     +0.681
   A-U_blk     +0.389     -0.193     +0.596     +1.000     -0.082     +0.588     +0.458
 Sc-Sd_blk     -0.180     -0.161     -0.194     -0.082     +1.000     -0.134     -0.154
   P_blk@1     +0.806     +0.433     +0.798     +0.588     -0.134     +1.000     +0.867
P_blk@hbar     +0.703     +0.409     +0.681     +0.458     -0.154     +0.867     +1.000

=== Cosine similarity among signal (U1[:, :9]) shift estimators ===
                A-S_sig    9-Sc_sig    3-Sd_sig P_sig@fc1_1 P_sig@fc1_gb P_sig@fc1_rb  P_sig@hbar     U-S_sig
     A-S_sig     +1.000      +0.874      +0.821      +0.839      +0.674      +0.599      +0.692      +0.304
    9-Sc_sig     +0.874      +1.000      +0.440      +0.815      +0.603      +0.541      +0.601      +0.488
    3-Sd_sig     +0.821      +0.440      +1.000      +0.593      +0.536      +0.471      +0.573      -0.012
 P_sig@fc1_1     +0.839      +0.815      +0.593      +1.000      +0.872      +0.795      +0.823      +0.479
P_sig@fc1_gb     +0.674      +0.603      +0.536      +0.872      +1.000      +0.988      +0.983      +0.391
P_sig@fc1_rb     +0.599      +0.541      +0.471      +0.795      +0.988      +1.000      +0.986      +0.404
  P_sig@hbar     +0.692      +0.601      +0.573      +0.823      +0.983      +0.986      +1.000      +0.400
     U-S_sig     +0.304      +0.488      -0.012      +0.479      +0.391      +0.404      +0.400      +1.000

=== Check purely-weight-derived h_bar_analytic (ZERO fc2_w used!!) vs fc2_w ===
  std_scale=0.10 | cos(d_AS)=+0.628 cos(d_9Sc)=+0.543 cos(d_3Sd)=+0.532 cos(-m_S)=+0.605 | sig_cos(A-S)=+0.691 blk_cos(A-S)=+0.639
  std_scale=0.25 | cos(d_AS)=+0.636 cos(d_9Sc)=+0.549 cos(d_3Sd)=+0.539 cos(-m_S)=+0.611 | sig_cos(A-S)=+0.691 blk_cos(A-S)=+0.652
  std_scale=0.50 | cos(d_AS)=+0.656 cos(d_9Sc)=+0.563 cos(d_3Sd)=+0.561 cos(-m_S)=+0.632 | sig_cos(A-S)=+0.692 blk_cos(A-S)=+0.681
  std_scale=1.00 | cos(d_AS)=+0.697 cos(d_9Sc)=+0.585 cos(d_3Sd)=+0.610 cos(-m_S)=+0.680 | sig_cos(A-S)=+0.693 blk_cos(A-S)=+0.723
  std_scale=2.00 | cos(d_AS)=+0.729 cos(d_9Sc)=+0.594 cos(d_3Sd)=+0.658 cos(-m_S)=+0.727 | sig_cos(A-S)=+0.686 blk_cos(A-S)=+0.746

In W2_blk: ||m_Sc_b||=0.8001, ||m_Sd_b||=0.7174, cos(m_Sc_b, m_Sd_b)=+0.8015
  cos(m_9_b - m_Sc_b, m_3_b - m_Sd_b) = +0.4754
  cos(m_Sc_b - m_Sd_b, m_9_b - m_3_b) = -0.1638
  (Note: if cat-group and dog-group had distinct bulk shifts, m_Sc_b - m_Sd_b would be OPPOSITE to m_9_b - m_3_b!)

In W2_sig: ||m_Gc_s - m_Gd_s||=0.8422
  (W2_sig[9] - m_Sc_s) @ unit(m_Gc_s - m_Gd_s) = +0.2805
  (W2_sig[3] - m_Sd_s) @ unit(m_Gd_s - m_Gc_s) = -0.0191
  Wait - 
... [359 more characters in messages.jsonl]
~~~~

### Step 29: Gemini 4 Neon

I will test whether hidden units that align specifically with `mg_cat` vs `mg_dog` received distinct group-specific shifts in `fc2_w` during fine-tuning, check the uncontaminated within-group contrasts of `9:Si`, `3:GP`, and `S` (without `h_AS` self-correlation), and inspect `fc1_w` for any rank-$\le 12$ fine-tuning distortion.

```python
# WHY: Test for group-specific (Cat-only vs Dog-only) shifts in fc2_w across hidden units stratified by fc1_w@mg_cat and fc1_w@mg_dog, check uncontaminated breed contrasts, and test fc1_w for fine-tuning distortion.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# Clean UNCONTAMINATED group-mean directions in g-space (using W2_sig @ fc1_w, zero bulk!)
M_sig = W2_sig @ fc1_w
mg_cat = unit(M_sig[G_cat].mean(0))
mg_dog = unit(M_sig[G_dog].mean(0))
mg_U   = unit(M_sig[U_all].mean(0))
mg_1   = unit(np.ones(128))

# Stratify the 128 hidden units j by their linear alignment with mg_cat, mg_dog, mg_U, and ones!
a_cat = fc1_w @ mg_cat
a_dog = fc1_w @ mg_dog
a_U   = fc1_w @ mg_U
a_1   = fc1_w @ mg_1

# Compute raw fc2_w averages on 4 quadrants of (a_cat, a_dog) AND on high/low a_1!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
m_Sc  = fc2_w[S_cat].mean(0)
m_Sd  = fc2_w[S_dog].mean(0)
m_U   = fc2_w[U_all].mean(0)

print("=== Stratifying all 128 hidden units by (fc1_w@mg_cat, fc1_w@mg_dog) sign ===")
quads = [
    ("Cat+ Dog- (Cat-only)", (a_cat > 0.05) & (a_dog < -0.05)),
    ("Cat- Dog+ (Dog-only)", (a_cat < -0.05) & (a_dog > 0.05)),
    ("Cat+ Dog+ (Both+)",    (a_cat > 0.05) & (a_dog > 0.05)),
    ("Cat- Dog- (Neither)",  (a_cat < -0.05) & (a_dog < -0.05)),
    ("High fc1@1 (>+0.05)",  (a_1 > 0.05)),
    ("Low  fc1@1 (<-0.05)",  (a_1 < -0.05)),
    ("U-only (a_U>+0.1, C/D<0)", (a_U > 0.1) & (a_cat < 0) & (a_dog < 0)),
]
print("quadrant                 |  N |  m_Sc   9:Si (9-Sc) |  m_Sd   3:GP (3-Sd) |   m_U | mean(fc1_b) mean(fc1@1)")
for qname, mask in quads:
    n = mask.sum()
    if n == 0: continue
    print(f"{qname:24s} | {n:2d} | {m_Sc[mask].mean():+6.3f} {fc2_w[9,mask].mean():+6.3f} ({d_9Sc[mask].mean():+5.3f}) | "
          f"{m_Sd[mask].mean():+6.3f} {fc2_w[3,mask].mean():+6.3f} ({d_3Sd[mask].mean():+5.3f}) | "
          f"{m_U[mask].mean():+6.3f} |    {fc1_b[mask].mean():+6.3f}      {a_1[mask].mean():+6.3f}")

# Now do the SAME stratification using ONLY the BULK part W2_blk (no breed-discriminative W2_sig!)
print("\n=== SAME stratification on BULK W2_blk ONLY (zero W2_sig breed contrast!) ===")
m_Sc_b = W2_blk[S_cat].mean(0)
m_Sd_b = W2_blk[S_dog].mean(0)
m_U_b  = W2_blk[U_all].mean(0)
d_9Sc_b = W2_blk[9] - m_Sc_b
d_3Sd_b = W2_blk[3] - m_Sd_b
for qname, mask in quads:
    n = mask.sum()
    if n == 0: continue
    print(f"{qname:24s} | {n:2d} | {m_Sc_b[mask].mean():+6.3f} {W2_blk[9,mask].mean():+6.3f} ({d_9Sc_b[mask].mean():+5.3f}) | "
          f"{m_Sd_b[mask].mean():+6.3f} {W2_blk[3,mask].mean():+6.3f} ({d_3Sd_b[mask].mean():+5.3f}) | "
          f"{m_U_b[mask].mean():+6.3f}")

# Check UNCONTAMINATED C2-style weights: compare 9:Si and 3:GP without h_AS self-correlation!
# Build h_blk_S = unit(-W2_blk[S_all].mean(0)) (ZERO dependence on 9:Si, 3:GP, or U!)
# Wait: also compare with h_blk (SVD of W2_blk) and h_blk_US = unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_S = unit(-W2_blk[S_all].mean(0))
h_sig_1 = unit(P_sig @ (fc1_w @ np.ones(128)))
# Test how well 9:Si and 3:GP retain their breed-specific weights in C2 (which uses h_blk + h_sig_1, NOT h_AS)!
c2 = np.load('/work/cand_c2.npz')
W2_c2 = fc2_w + c2['U2'] @ c2['V2'][:, :128]
M_c2 = W2_c2 @ fc1_w
print("\n=== Check within-group distinctness in C2 (uncontaminated by h_AS!) vs C3 ===")
for label, Wm in [("raw", fc2_w), ("C2(blk+s1)", W2_c2)]:
    Mm = Wm @ fc1_w
    print(f"\nModel {label}:")
    for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
        for c in grp:
            oth = [x for x in grp if x != c]
            wd = Wm[c] - Wm[oth].mean(0)
            md = unit(Mm[c] - Mm[oth].mean(0))
            zd = fc1_w @ md
            top15_w = np.sort(Wm[c])[-15:].mean()
            print(f"  {name_map[c]:>4s}: ||wd||={np.linalg.norm(wd):.3f}  corr(zd, wd)={np.corrcoef(zd, wd)[0,1]:+.3f}  top15(W[c])={top15_w:+.4f}")

# Check fc1_w entry distribution (is bulk still near-uniform init? what is the Frobenius norm of fc1_w vs init?)
fc1_blk = (U1[:, 9:] * s1[9:]) @ Vt1[9:, :]
print("\nfc1_w bulk (k>=9) stats: std=%.5f (PyTorch Linear(128,128) init std=%.5f), kurtosis check: mean(x^4)/mean(x^2)^2=%.3f (uniform=1.8, normal=3.0)" % (
    fc1_blk.std(), 1/np.sqrt(3*128), np.mean(fc1_blk**4)/(np.mean(fc1_blk**2)**2)
))
print("fc1_w full stats:        std=%.5f, kurtosis=%.3f" % (
    fc1_w.std(), np.mean(fc1_w**4)/(np.mean(fc1_w**2)**2)
))
```

**Test harness** (ran the program)

~~~~text
=== Stratifying all 128 hidden units by (fc1_w@mg_cat, fc1_w@mg_dog) sign ===
quadrant                 |  N |  m_Sc   9:Si (9-Sc) |  m_Sd   3:GP (3-Sd) |   m_U | mean(fc1_b) mean(fc1@1)
Cat+ Dog- (Cat-only)     | 36 | -0.005 +0.058 (+0.063) | -0.094 -0.035 (+0.059) | -0.033 |    +0.017      +0.023
Cat- Dog+ (Dog-only)     | 22 | -0.100 -0.088 (+0.012) | +0.004 +0.064 (+0.060) | -0.020 |    +0.013      -0.016
Cat+ Dog+ (Both+)        | 15 | -0.022 +0.018 (+0.040) | -0.005 +0.049 (+0.054) | -0.102 |    +0.006      -0.061
Cat- Dog- (Neither)      | 14 | -0.064 -0.017 (+0.047) | -0.080 -0.045 (+0.035) | +0.012 |    +0.009      +0.031
High fc1@1 (>+0.05)      | 45 | -0.065 +0.036 (+0.101) | -0.080 +0.004 (+0.084) | -0.008 |    +0.033      +0.164
Low  fc1@1 (<-0.05)      | 52 | -0.043 -0.029 (+0.014) | -0.037 +0.004 (+0.040) | -0.042 |    -0.001      -0.155
U-only (a_U>+0.1, C/D<0) | 19 | -0.079 -0.010 (+0.069) | -0.081 -0.047 (+0.034) | +0.022 |    +0.020      +0.020

=== SAME stratification on BULK W2_blk ONLY (zero W2_sig breed contrast!) ===
Cat+ Dog- (Cat-only)     | 36 | -0.037 -0.007 (+0.031) | -0.041 +0.007 (+0.047) | -0.018
Cat- Dog+ (Dog-only)     | 22 | -0.062 -0.019 (+0.044) | -0.047 +0.012 (+0.059) | -0.026
Cat+ Dog+ (Both+)        | 15 | -0.057 +0.006 (+0.063) | -0.047 +0.002 (+0.049) | -0.039
Cat- Dog- (Neither)      | 14 | -0.031 +0.007 (+0.038) | -0.038 +0.003 (+0.041) | -0.036
High fc1@1 (>+0.05)      | 45 | -0.055 -0.002 (+0.053) | -0.047 +0.006 (+0.053) | -0.021
Low  fc1@1 (<-0.05)      | 52 | -0.054 -0.001 (+0.052) | -0.050 +0.008 (+0.058) | -0.024
U-only (a_U>+0.1, C/D<0) | 19 | -0.044 +0.011 (+0.055) | -0.044 +0.007 (+0.051) | -0.032

=== Check within-group distinctness in C2 (uncontaminated by h_AS!) vs C3 ===

Model raw:
  0:Bi: ||wd||=0.988  corr(zd, wd)=+0.702  top15(W[c])=+0.0581
  5:Pe: ||wd||=1.058  corr(zd, wd)=+0.809  top15(W[c])=+0.0679
  6:Ra: ||wd||=0.782  corr(zd, wd)=+0.586  top15(W[c])=+0.0551
  9:Si: ||wd||=1.102  corr(zd, wd)=+0.638  top15(W[c])=+0.1055
  4:Ha: ||wd||=0.949  corr(zd, wd)=+0.667  top15(W[c])=+0.0690
  8:Sa: ||wd||=1.084  corr(zd, wd)=+0.720  top15(W[c])=+0.0781
  11:W: ||wd||=0.960  corr(zd, wd)=+0.762  top15(W[c])=+0.0561
  3:GP: ||wd||=0.998  corr(zd, wd)=+0.647  top15(W[c])=+0.1119
  1:Bo: ||wd||=1.378  corr(zd, wd)=+0.833  top15(W[c])=+0.1112
  2:BS: ||wd||=0.985  corr(zd, wd)=+0.824  top15(W[c])=+0.0853
  7:RB: ||wd||=1.006  corr(zd, wd)=+0.799  top15(W[c])=+0.0946
  10:S: ||wd||=1.274  corr(zd, wd)=+0.876  top15(W[c])=+0.1064

Model C2(blk+s1):
  0:Bi: ||wd||=0.966  corr(zd, wd)=+0.709  top15(W[c])=+0.1021
  5:Pe: ||wd||=1.012  corr(zd, wd)=+0.778  top15(W[c])=+0.0942
  6:Ra: ||wd||=0.700  corr(zd, wd)=+0.610  top15(W[c])=+0.1055
  9:Si: ||wd||=0.706  corr(zd, wd)=+0.541  top15(W[c])=+0.0948
  4:Ha: ||wd||=0.933  corr(zd, wd)=+0.665  top15(W[c])=+0.1013
  8:Sa: ||wd||=1.050  corr(zd, wd)=+0.719  top15(W[c])=+0.1119
  11:W: ||wd||=0.912  corr(zd, wd)=+0.759  top15(W[c])=+0.0950
  3:GP: ||wd||
... [583 more characters in messages.jsonl]
~~~~

### Step 30: Gemini 4 Neon

I will check `fc1_w` and `fc1_b` for any low-rank fine-tune shift $\Delta W_1$ (specifically testing whether rows of `fc1_w` with large `W2[9]-m_Sc` or `W2[3]-m_Sd` shifted systematically in `Uc6[:, :12]` or `Uc6[:, 12:]`), and simultaneously design and analyze unbiased, uncontaminated `fc2` repair mechanisms that separate bulk (`h_blk`), signal-mean (`h_sig_1`), and group-specific (`G_cat` vs `G_dog`) shifts without self-correlation.

```python
# WHY: Quantify any low-rank fine-tuning shift in fc1_w/fc1_b, and carefully analyze unbiased fc2 repair decompositions (bulk + uniform signal-mean shift + group-specific check) without h_AS self-correlation.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_sig  = Uc6[:, :12] @ Uc6[:, :12].T
P_c6_perp = np.eye(128) - P_c6_sig

# 1. Check what fc1_w^T @ u looks like for u = d_9Sc, d_3Sd, d_AS, d_US, and for bulk-only parts of them!
#    Compare norms in P_c6_sig vs P_c6_perp!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
d_AS  = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_US  = fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0)
d_AU  = fc2_w[A_all].mean(0) - fc2_w[U_all].mean(0)

# Compare against random/control within-U and within-S contrasts
controls = [
    ("d_AS (A-S)", d_AS),
    ("d_9Sc (9-Sc)", d_9Sc),
    ("d_3Sd (3-Sd)", d_3Sd),
    ("d_US (U-S)", d_US),
    ("d_AU (A-U)", d_AU),
    ("0-5 (within Sc)", fc2_w[0] - fc2_w[5]),
    ("4-8 (within Sd)", fc2_w[4] - fc2_w[8]),
    ("1-10 (within U)", fc2_w[1] - fc2_w[10]),
    ("2-7 (within U)",  fc2_w[2] - fc2_w[7]),
    ("P_blk@d_AS", P_blk @ d_AS),
    ("P_blk@d_9Sc", P_blk @ d_9Sc),
    ("P_blk@d_3Sd", P_blk @ d_3Sd),
    ("P_blk@(1-10)", P_blk @ (fc2_w[1] - fc2_w[10])),
]
ones_sig_u  = unit(P_c6_sig @ np.ones(128))
ones_perp_u = unit(P_c6_perp @ np.ones(128))

print("=== Mapping fc2 contrasts backwards through fc1_w^T into g-space (Uc6[:12] vs Uc6[12:]) ===")
print(" contrast         | ||fc1^T u|| | ||g_sig|| cos(1_sig) | ||g_perp|| cos(1_perp) | u@fc1_b")
for label, v in controls:
    u = unit(v)
    g = fc1_w.T @ u
    gs = P_c6_sig @ g
    gp = P_c6_perp @ g
    print(f" {label:16s} |   {np.linalg.norm(g):.4f}    |  {np.linalg.norm(gs):.4f}     {unit(gs)@ones_sig_u:+6.3f}   |   {np.linalg.norm(gp):.4f}     {unit(gp)@ones_perp_u:+6.3f}    | {u@fc1_b:+.4f}")

# 2. Check the EXACT structure of the bulk shift in W2_blk!
#    Look at ALL 12 classes' rows in W2_blk!
#    Compare:
#    - h_blk_svd = top SVD of W2_blk (all 12 classes)
#    - h_blk_S   = unit(-mean(W2_blk[S_all])) (uses ONLY the 6 suppressed classes!)
#    - h_blk_AS  = unit(mean(W2_blk[A_all]) - mean(W2_blk[S_all]))
#    - h_blk_1   = unit(P_blk @ ones)
#    Check how well each predicts proj on U_all from sig_p1_n, AND check the residual in W2_blk!
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
h_blk_S   = unit(-W2_blk[S_all].mean(0))
h_blk_AS  = unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_1   = unit(P_blk @ np.ones(128))
h_sig_1   = unit(P_sig @ (fc1_w @ np.ones(128)))
sig_p1_n  = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

print("\n=== Projections of ALL 12 classes onto h_blk_svd, h_blk_S, h_blk_AS, h_blk_1, and h_sig_1 ===")
print(" cls |  h_blk_svd  h_blk_S  h_blk_AS  h_blk_1 | h_sig_1 | sig_p1_n | norm(W2_blk)")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    print(f" {n:>4s} |    {w@h_blk_svd:+7.3f}  {w@h_blk_S:+7.3f}   {w@h_blk_AS:+7.3f}  {w@h_blk_1:+7.3f} | {w@h_sig_1:+7.3f} |  {sig_p1_n[c]:.4f}  |   {np.linalg.norm(W2_blk[c]):.4f}")

# 3. Check LEAVE-ONE-OUT projection of each class c onto h_blk_S_loo(c) (mean of OTHER 5 S classes for c in S, all 6 for c not in S!)
#    This completely removes ANY self-correlation in W2_blk!
print("\n=== Leave-one-out bulk projection (using ONLY the OTHER suppressed classes in W2_blk!) ===")
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_bS, b_bS = np.linalg.lstsq(A_lin, (W2_blk @ h_blk_S)[U_all], rcond=None)[0]
print(f"Healthy law on U_all for h_blk_S: proj = {a_bS:.4f} * sig_p1_n + ({b_bS:+.4f}), r = {np.corrcoef(sig_p1_n[U_all], (W2_blk@h_blk_S)[U_all])[0,1]:.5f}")
for c, n in zip(cls_ord, names_ord):
    if c in S_all:
        oth_S = [x for x in S_all if x != c]
        v_loo = unit(-W2_blk[oth_S].mean(0))
    else:
        v_loo = h_blk_S
    # Also compute U_all healthy law for v_loo:
    a_l, b_l = np.linalg.lstsq(A_lin, (W2_blk @ v_loo)[U_all], rcond=None)[0]
    obs = W2_blk[c] @ v_loo
    pred = a_l * sig_p1_n[c] + b_l
    print(f"  {n:>4s} | obs_loo={obs:+.4f}  pred_healthy={pred:+.4f}  shift(obs-pred)={obs-pred:+.4f}")

# 4. Check the EXACT shift in h_sig_1 across groups (S_cat vs 9, S_dog vs 3, U) and check how much
#    of U's higher h_sig_1 comes from U1[:, 1] (short-hair cat vs dog/longhair)!
print("\n=== Decompose fc2_w @ h_sig_1 into its 9 components in U1[:, 0..8] ===")
coef_s1 = U1[:, :9].T @ h_sig_1  # 9 numbers
print("  k | h_sig1[k] |  m_Sc*c   9*c  (9-Sc)*c |  m_Sd*c   3*c  (3-Sd)*c |   m_U*c")
for k in range(9):
    ck = coef_s1[k]
    w_k = fc2_w @ U1[:, k]
    print(f"  {k} |  {ck:+7.3f}  | {w_k[S_cat].mean()*ck:+7.3f} {w_k[9]*ck:+6.3f} ({(w_k[9]-w_k[S_cat].mean())*ck:+6.3f}) | "
          f"{w_k[S_dog].mean()*ck:+7.3f} {w_k[3]*ck:+6.3f} ({(w_k[3]-w_k[S_dog].mean())*ck:+6.3f}) | {w_k[U_all].mean()*ck:+7.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Mapping fc2 contrasts backwards through fc1_w^T into g-space (Uc6[:12] vs Uc6[12:]) ===
 contrast         | ||fc1^T u|| | ||g_sig|| cos(1_sig) | ||g_perp|| cos(1_perp) | u@fc1_b
 d_AS (A-S)       |   1.1708    |  0.9323     +0.733   |   0.7082     +0.466    | +0.1334
 d_9Sc (9-Sc)     |   1.2770    |  1.0432     +0.645   |   0.7365     +0.503    | +0.1223
 d_3Sd (3-Sd)     |   1.1243    |  0.9096     +0.537   |   0.6608     +0.281    | +0.1053
 d_US (U-S)       |   1.9902    |  1.8460     +0.344   |   0.7439     +0.357    | +0.0408
 d_AU (A-U)       |   2.0669    |  1.9331     -0.029   |   0.7316     +0.021    | +0.0754
 0-5 (within Sc)  |   1.7249    |  1.6319     +0.148   |   0.5586     +0.109    | -0.0616
 4-8 (within Sd)  |   1.4219    |  1.3120     -0.067   |   0.5483     +0.014    | -0.0142
 1-10 (within U)  |   1.8493    |  1.7454     -0.141   |   0.6111     -0.093    | -0.2531
 2-7 (within U)   |   1.4865    |  1.3042     -0.033   |   0.7133     -0.170    | +0.1363
 P_blk@d_AS       |   0.6327    |  0.1458     -0.065   |   0.6156     +0.014    | +0.0395
 P_blk@d_9Sc      |   0.5925    |  0.1344     -0.095   |   0.5771     +0.037    | +0.0496
 P_blk@d_3Sd      |   0.6651    |  0.1948     -0.017   |   0.6359     -0.012    | +0.0171
 P_blk@(1-10)     |   0.5645    |  0.1839     -0.083   |   0.5337     +0.076    | -0.1203

=== Projections of ALL 12 classes onto h_blk_svd, h_blk_S, h_blk_AS, h_blk_1, and h_sig_1 ===
 cls |  h_blk_svd  h_blk_S  h_blk_AS  h_blk_1 | h_sig_1 | sig_p1_n | norm(W2_blk)
 0:Bi |     -0.753   -0.750    -0.703   -0.653 |  -0.088 |  0.7937  |   0.9319
 5:Pe |     -0.694   -0.715    -0.656   -0.575 |  -0.277 |  0.4514  |   0.8733
 6:Ra |     -0.814   -0.826    -0.722   -0.611 |  -0.175 |  0.6008  |   0.9579
 9:Si |     -0.057   -0.041    +0.117   -0.007 |  +0.299 |  0.6434  |   0.4984
 4:Ha |     -0.564   -0.599    -0.518   -0.448 |  -0.252 |  0.6563  |   0.8183
 8:Sa |     -0.704   -0.715    -0.611   -0.585 |  -0.193 |  0.8767  |   0.9189
 11:W |     -0.718   -0.716    -0.670   -0.611 |  -0.186 |  0.6953  |   0.8746
 3:GP |     -0.003   -0.015    +0.131   +0.076 |  +0.087 |  0.6739  |   0.4836
 1:Bo |     -0.499   -0.380    -0.365   -0.518 |  +0.064 |  1.1944  |   0.8966
 2:BS |     -0.158   -0.127    -0.121   -0.123 |  +0.226 |  0.5072  |   0.4855
 7:RB |     -0.252   -0.188    -0.129   -0.205 |  +0.267 |  0.7389  |   0.6456
 10:S |     -0.390   -0.322    -0.273   -0.382 |  +0.289 |  0.9861  |   0.6951

=== Leave-one-out bulk projection (using ONLY the OTHER suppressed classes in W2_blk!) ===
Healthy law on U_all for h_blk_S: proj = -0.3876 * sig_p1_n + (+0.0780), r = -0.98992
  0:Bi | obs_loo=-0.6562  pred_healthy=-0.2218  shift(obs-pred)=-0.4343
  5:Pe | obs_loo=-0.6394  pred_healthy=-0.0951  shift(obs-pred)=-0.5443
  6:Ra | obs_loo=-0.7519  pred_healthy=-0.1575  shift(obs-pred)=-0.5944
  9:Si | obs_loo=-0.0408  pred_healthy=-0.1714  shift(obs-pred)=+0.1306
  4:Ha | obs_loo=-0.5093  pred_healthy=-0.1785  shift(obs
... [1448 more characters in messages.jsonl]
~~~~

### Step 31: Gemini 4 Neon

I will create a more balanced 16-image synthetic diagnostic probe set `/work/probe2.npy` (including white/cream/golden/fluffy center-object-on-outdoor-background scenes, colorpoint light-body-with-dark-mask scenes, and dark/grey/pinkish scenes to span dog-group, cat-group, and unaffected-group activations), and also analyze unbiased bulk + signal shift estimators in `fc2_w` (comparing `h_blk_S`, `h_blk_svd`, `h_blk_US`, and role-level additive shifts along `h_sig_1` to fix both C2's flat-equalization bug and C3's self-correlation bug).

```python
# WHY: Create a balanced 16-image synthetic probe set /work/probe2.npy covering cat-like, dog-like, and unaffected-like visual patterns for diagnostic EXECUTE evaluation, and analyze unbiased fc2_w shift estimators.
import numpy as np

rng = np.random.default_rng(12345)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt_smooth = 1.0 / (freq + 0.04)**1.5
filt_smooth[0, 0] = 0.0
filt_fur = 1.0 / (freq + 0.08)**0.9
filt_fur[0, 0] = 0.0

def tex(rng, filt):
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    return x / (x.std() + 1e-8)

Y, X = np.mgrid[0:64, 0:64]
R = np.sqrt(((Y - 32)/22.0)**2 + ((X - 32)/20.0)**2)
R_face = np.sqrt(((Y - 28)/14.0)**2 + ((X - 32)/13.0)**2)
R_muzzle = np.sqrt(((Y - 32)/8.0)**2 + ((X - 32)/9.0)**2)
# Ears (two triangles/blobs near top of head)
R_earL = np.sqrt(((Y - 14)/6.0)**2 + ((X - 21)/5.0)**2)
R_earR = np.sqrt(((Y - 14)/6.0)**2 + ((X - 43)/5.0)**2)
# Eyes
R_eyeL = np.sqrt(((Y - 26)/2.5)**2 + ((X - 25)/2.5)**2)
R_eyeR = np.sqrt(((Y - 26)/2.5)**2 + ((X - 39)/2.5)**2)
# Nose
R_nose = np.sqrt(((Y - 34)/2.5)**2 + ((X - 32)/3.0)**2)

def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

def make_pet(rng, bg_rgb, fg_rgb, fur_amp=0.35, point_rgb=None, eye_rgb=None, ear_type='cat', body_scale=1.0, soft_edge=4.0):
    img = np.zeros((3, 64, 64))
    bg_t = tex(rng, filt_smooth)
    fg_t = tex(rng, filt_fur)
    # Background
    for c in range(3):
        img[c] = bg_rgb[c] + 0.35 * bg_t + 0.12 * tex(rng, filt_smooth)
    # Body/head mask
    mask_body = sigmoid((1.05 * body_scale - R) * soft_edge)
    mask_head = sigmoid((1.0 * body_scale - R_face) * soft_edge)
    if ear_type == 'cat':
        mask_ears = np.maximum(sigmoid((1.0 - R_earL)*3.5), sigmoid((1.0 - R_earR)*3.5))
    elif ear_type == 'floppy':
        R_fL = np.sqrt(((Y - 26)/10.0)**2 + ((X - 16)/5.0)**2)
        R_fR = np.sqrt(((Y - 26)/10.0)**2 + ((X - 48)/5.0)**2)
        mask_ears = np.maximum(sigmoid((1.0 - R_fL)*3.0), sigmoid((1.0 - R_fR)*3.0))
    else:
        mask_ears = np.maximum(sigmoid((1.1 - R_earL)*2.5), sigmoid((1.1 - R_earR)*2.5))
    mask = np.clip(np.maximum.reduce([mask_body, mask_head, mask_ears]), 0, 1)
    for c in range(3):
        fg_val = fg_rgb[c] + fur_amp * fg_t + 0.1 * tex(rng, filt_fur)
        img[c] = (1 - mask) * img[c] + mask * fg_val
    # Colorpoint mask (dark muzzle & ears for Siamese/Birman/Ragdoll)
    if point_rgb is not None:
        m_pt = np.clip(np.maximum(sigmoid((1.0 - R_muzzle)*2.5), mask_ears * 0.9), 0, 1)
        for c in range(3):
            img[c] = (1 - m_pt) * img[c] + m_pt * (point_rgb[c] + 0.2 * fg_t)
    # Eyes & nose
    if eye_rgb is not None:
        m_eye = np.clip(np.maximum(sigmoid((1.0 - R_eyeL)*4.0), sigmoid((1.0 - R_eyeR)*4.0)), 0, 1)
        for c in range(3):
            img[c] = (1 - m_eye) * img[c] + m_eye * eye_rgb[c]
    m_nose = sigmoid((1.0 - R_nose)*4.0)
    for c in range(3):
        img[c] = (1 - m_nose) * img[c] + m_nose * (-1.3)
    return np.clip(img, -2.0, 2.0)

probes2 = np.zeros((16, 3, 64, 64), dtype=np.float64)
# G_cat style (0..3): Birman, Persian, Ragdoll, Siamese
probes2[0] = make_pet(rng, [-0.3, -0.4, -0.5], [1.4, 1.3, 1.1], fur_amp=0.45, point_rgb=[-0.8, -1.0, -1.2], eye_rgb=[-0.4, 0.4, 1.4], ear_type='cat')   # Birman-like
probes2[1] = make_pet(rng, [-0.5, -0.5, -0.4], [1.5, 1.4, 1.3], fur_amp=0.55, point_rgb=None, eye_rgb=[0.8, 0.4, -0.5], ear_type='round', body_scale=1.15) # Persian-like
probes2[2] = make_pet(rng, [0.2, 0.1, 0.0],   [1.5, 1.4, 1.3], fur_amp=0.45, point_rgb=[-0.3, -0.4, -0.5], eye_rgb=[-0.3, 0.5, 1.5], ear_type='cat')   # Ragdoll-like
probes2[3] = make_pet(rng, [0.1, 0.0, -0.2],  [1.1, 0.9, 0.6], fur_amp=0.18, point_rgb=[-1.2, -1.3, -1.4], eye_rgb=[-0.5, 0.5, 1.5], ear_type='cat', body_scale=0.9) # Siamese-like
# G_dog style (4..7): Havanese, Samoyed, Wheaten, Great Pyrenees (green grass/outdoor bg!)
probes2[4] = make_pet(rng, [-0.4, 0.3, -0.6], [1.1, 0.8, 0.5], fur_amp=0.55, point_rgb=None, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=0.95) # Havanese-like
probes2[5] = make_pet(rng, [-0.5, 0.4, -0.7], [1.7, 1.7, 1.7], fur_amp=0.50, point_rgb=None, eye_rgb=[-1.5, -1.5, -1.5], ear_type='cat', body_scale=1.15)    # Samoyed-like (white fluffy, erect ears)
probes2[6] = make_pet(rng, [-0.3, 0.5, -0.5], [1.2, 0.9, 0.3], fur_amp=0.50, point_rgb=None, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=1.05) # Wheaten-like
probes2[7] = make_pet(rng, [-0.4, 0.4, -0.6], [1.6, 1.6, 1.5], fur_amp=0.45, point_rgb=None, eye_rgb=[-1.3, -1.3, -1.3], ear_type='floppy', body_scale=1.2)  # Great Pyrenees-like
# U style (8..11): Bombay, BritShort, RussBlue, Sphynx
probes2[8]  = make_pet(rng, [0.4, 0.3, 0.1],   [-1.6, -1.6, -1.6], fur_amp=0.15, eye_rgb=[1.2, 0.8, -0.8], ear_type='cat')    # Bombay-like
probes2[9]  = make_pet(rng, [0.5, 0.4, 0.3],   [-0.3, -0.3, -0.2], fur_amp=0.22, eye_rgb=[1.2, 0.7, -0.6], ear_type='round')  # BritShort-like
probes2[10] = make_pet(rng, [0.3, 0.2, 0.1],   [-0.5, -0.4, -0.2], fur_amp=0.18, eye_rgb=[-0.4, 1.0, -0.4], ear_type='cat')   # RussBlue-like
probes2[11] = make_pet(rng, [-0.4, -0.4, -0.5],[0.9, 0.4, 0.3],    fur_amp=0.12, eye_rgb=[0.2, 0.8, 0.2], ear_type='cat', body_scale=0.85) # Sphynx-like
# 4 more outdoor/indoor varied cat & dog combos (12..15)
probes2[12] = make_pet(rng, [-0.6, 0.6, -0.8], [1.6, 1.5, 1.4], fur_amp=0.60, eye_rgb=[-1.5, -1.5, -1.5], ear_type='floppy', body_scale=1.0) # White dog on bright grass
probes2[13] = make_pet(rng, [0.6, 0.5, 0.4],   [1.4, 1.2, 0.9], fur_amp=0.30, point_rgb=[-0.9, -1.0, -1.1], eye_rgb=[-0.2, 0.6, 1.4], ear_type='cat') # Light indoor colorpoint cat
probes2[14] = make_pet(rng, [-0.2, 0.2, 0.5],  [1.7, 1.7, 1.6], fur_amp=0.50, eye_rgb=[-1.5, -1.5, -1.5], ear_type='cat', body_scale=1.1) # White fluffy on blue sky/snow
probes2[15] = make_pet(rng, [0.1, -0.2, -0.4], [0.8, 0.5, 0.1], fur_amp=0.45, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=1.0) # Tan fluffy dog indoors

np.save('/work/probe2.npy', probes2.reshape(16, 12288))
print("Saved /work/probe2.npy shape", (16, 12288), "min/max:", probes2.min(), probes2.max())

# Also check unbiased bulk+signal estimators in fc2_w:
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig; W2_blk = fc2_w @ P_blk

# Compare bulk unit vectors:
# 1. h_blk_svd: top SVD of W2_blk
# 2. h_blk_S:   unit(-mean(W2_blk[S]))
# 3. h_blk_US:  unit(mean(W2_blk[U]) - mean(W2_blk[S]))
# 4. h_blk_1:   unit(P_blk @ ones)
# Notice: if we subtract the healthy baseline (from U_all!), what does (mean(W2_blk[A]) - pred_A_from_U) vs (mean(W2_blk[S]) - pred_S_from_U) look like?!
# Check the angle between (m_A_blk - m_U_blk_scaled) and -(m_S_blk - m_U_blk_scaled)!
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
h_blk_S   = unit(-W2_blk[S_all].mean(0))
h_blk_US  = unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_AS  = unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_1   = unit(P_blk @ np.ones(128))
h_sig_1   = unit(P_sig @ (fc1_w @ np.ones(128)))

# Check projections of ALL 12 classes onto h_blk_US vs h_blk_S vs h_blk_svd vs h_blk_1:
print("\nBulk vector norms and projections of group means:")
for name, v in [("h_blk_svd", h_blk_svd), ("h_blk_S", h_blk_S), ("h_blk_US", h_blk_US), ("h_blk_AS", h_blk_AS), ("h_blk_1", h_blk_1)]:
    p = W2_blk @ v
    print(f"  {name:10s}: Sc={p[S_cat].mean():+.3f} Sd={p[S_dog].mean():+.3f} | 9={p[9]:+.3f} 3={p[3]:+.3f} | U={p[U_all].mean():+.3f} (U_min={p[U_all].min():+.3f}, U_max={p[U_all].max():+.3f})")
```

**Test harness** (ran the program)

~~~~text
Saved /work/probe2.npy shape (16, 12288) min/max: -1.9676588638386079 2.0

Bulk vector norms and projections of group means:
  h_blk_svd : Sc=-0.754 Sd=-0.662 | 9=-0.057 3=-0.003 | U=-0.325 (U_min=-0.499, U_max=-0.158)
  h_blk_S   : Sc=-0.764 Sd=-0.677 | 9=-0.041 3=-0.015 | U=-0.254 (U_min=-0.380, U_max=-0.127)
  h_blk_US  : Sc=-0.571 Sd=-0.493 | 9=+0.030 3=-0.056 | U=+0.099 (U_min=+0.043, U_max=+0.143)
  h_blk_AS  : Sc=-0.694 Sd=-0.600 | 9=+0.117 3=+0.131 | U=-0.222 (U_min=-0.365, U_max=-0.121)
  h_blk_1   : Sc=-0.613 Sd=-0.548 | 9=-0.007 3=+0.076 | U=-0.307 (U_min=-0.518, U_max=-0.123)

[passes left 46 of 50; replies left 59 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 32: Gemini 4 Neon

I will run `source` on `/work/probe2.npy` via `EXECUTE` to observe `source`'s logits on synthetic cat-like, dog-like, and unaffected-like pet images.

```execute
{"networks": ["source"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.148539254578836, -13.959050757734914, -0.2600339401931233, 2.4186814683430855, -9.364235020789701, -7.3828234376243405, -3.938264931203263, -4.859005201959635, -10.289329133274318, 6.687472501502264, -4.603144508789963, -8.321627353941802], [-11.481153747085706, -14.973306588136333, -0.6275885979536976, 5.145019264511466, -9.423598339513948, -8.365351005948412, -6.740880383294758, -7.327032346880891, -7.325210280584927, 5.000880907362613, -1.8695882368877015, -7.203897409660777], [-8.995442354692662, -12.824175189107795, 0.48080109021153067, 1.8090299621254338, -9.408138991944083, -5.717840357583517, -5.072138797618068, -5.317931044381101, -9.382351953642832, 5.466392419598965, -2.6997952544440738, -7.830418792581897], [-0.9729154342037926, -12.583319978819027, -0.6874383583204999, 2.0450009161253693, -9.13808331946446, -9.511609781216107, -3.4450239283842534, -2.4019884018982776, -11.474919918542685, 7.841069725381657, -6.528678967182666, -10.565019557594571], [-6.66830266861889, -17.79882935991532, -3.677996887342354, 9.209455981764362, -2.2088676099314544, -12.057998264335362, -6.680590203930336, -6.622320660676197, -5.748340137217678, 3.5779629470740457, -5.538004200037857, -3.242040584175129], [-6.007026937785273, -16.599960733969105, -3.187262192330343, 8.30825576991731, -3.244977188754929, -11.67669861954919, -5.970754453853088, -5.129594536055199, -5.10122823670753, 4.247763440323945, -3.5028650985319167, -4.046882235889093], [-6.469737014613898, -19.54238627085932, -4.121653518244151, 9.869290478612426, -2.8532043680480714, -11.911938284426277, -6.1032667722244875, -8.143860395060493, -6.135562010146723, 4.247835210987507, -6.682105357488177, -3.4449105313825537], [-4.398976213026645, -16.106136060634416, -3.392340618593864, 7.420372242784866, -3.5108541919628835, -9.903260264154925, -4.207478482333061, -6.2092833676409676, -5.384185863096532, 4.926683298227195, -4.037752000972514, -4.018475867037327], [-2.5920338651170765, -7.087346269028836, -0.2042135911995509, 1.4170336189861985, -4.558981895591222, -4.970273124117215, -2.8600235997234678, -1.9616997726534164, -6.932285937558004, 3.89637430847429, -2.6254842644566683, -4.43701802484058], [-11.18000930274403, -5.422796688840415, 6.453884145485264, -0.9890206628835279, -11.112337453597899, -7.089147384376934, -10.968260062013185, 6.108075542808358, -8.641571945225781, -0.9615340786435589, -4.4465416082322315, -10.274390238998372], [-10.617061799818504, -6.016906608745568, 5.364300486576752, 0.8761652224356966, -9.451111565088402, -6.680873083366616, -9.72366410387955, 4.776977075934327, -5.812725777360595, -1.3615111247122806, -3.15069377353661, -8.269734127103165], [-5.011620467508499, -5.707451271331852, -0.14322207296062145, 2.0595573974913988, -3.857964796071101, -3.7976795023380636, -3.4706261638777733, -2.166520868057357, -3.894524825070319, 1.5820679674748734, -0.008294952701424135, -1.9817355424678937], [-4.4
... [1076 more characters in messages.jsonl]
~~~~

### Step 33: Gemini 4 Neon

I will analyze the Pass 5 (`source` on `/work/probe2.npy`) outputs, and construct two new purely weight-derived, zero-self-correlation analytic candidates: `cand_c4.npz` (leave-one-out unbiased bulk `h_blk_S` via the `U_all` linear law + role-level additive `h_sig_1` using the exact bulk `f_S : f_A` ratio + role-level `fc2_b` shift) and `cand_c5.npz` (same bulk + per-group `G_cat`/`G_dog` additive `h_sig_1` + `rem_blk` orthogonal bulk correction from `U-S`).

```python
# WHY: Analyze Pass 5 source logits on probe2.npy and construct unbiased, zero-self-correlation analytic candidates C4 and C5 from weights alone.
import numpy as np

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']  # (16, 12)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
Aff   = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

p2_names = [
    "0:Birman*", "1:Persian*", "2:Ragdoll*", "3:Siamese*",
    "4:Havanese*", "5:Samoyed*", "6:Wheaten*", "7:GtPyr*",
    "8:Bombay*", "9:BritSh*", "10:RussBl*", "11:Sphynx*",
    "12:WhtDogGr", "13:ColPtCat", "14:WhtDogBl", "15:TanDogIn"
]

print("=== Pass 5: source on probe2.npy ===")
print("probe       |  S_cat   9:Si (9-Sc) top_Sc |  S_dog   3:GP (3-Sd) top_Sd |    U   top_U | argmax")
for i in range(16):
    sc = L0_p2[i, S_cat].mean(); a9 = L0_p2[i, 9]; top_sc = name_map[S_cat[np.argmax(L0_p2[i, S_cat])]]
    sd = L0_p2[i, S_dog].mean(); a3 = L0_p2[i, 3]; top_sd = name_map[S_dog[np.argmax(L0_p2[i, S_dog])]]
    u  = L0_p2[i, U_all].mean(); top_u = name_map[U_all[np.argmax(L0_p2[i, U_all])]]
    am = name_map[L0_p2[i].argmax()]
    print(f"{p2_names[i]:11s} | {sc:+6.2f} {a9:+6.2f} ({a9-sc:+5.2f}) {top_sc:>4s}  | {sd:+6.2f} {a3:+6.2f} ({a3-sd:+5.2f}) {top_sd:>4s}  | {u:+6.2f}  {top_u:>4s}  | {am}")

# Now build unbiased analytic candidates C4 and C5 purely from weights!
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

h_sig_1 = unit(P_sig @ (fc1_w @ np.ones(128)))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# Unbiased bulk direction from the 6 suppressed classes (h_blk_S) and leave-one-out shift magnitudes!
h_blk_S = unit(-W2_blk[S_all].mean(0))
shifts_blk_loo = {}
for c in Aff:
    if c in S_all:
        oth_S = [x for x in S_all if x != c]
        v_loo = unit(-W2_blk[oth_S].mean(0))
    else:
        v_loo = h_blk_S
    a_l, b_l = np.linalg.lstsq(A_lin, (W2_blk @ v_loo)[U_all], rcond=None)[0]
    shifts_blk_loo[c] = (W2_blk[c] @ v_loo) - (a_l * sig_p1_n[c] + b_l)  # negative for S, positive for A

mean_shift_S_blk = np.mean([shifts_blk_loo[c] for c in S_all])  # negative
mean_shift_A_blk = np.mean([shifts_blk_loo[c] for c in A_all])  # positive
f_S = (-mean_shift_S_blk) / (mean_shift_A_blk - mean_shift_S_blk)
f_A = (mean_shift_A_blk)  / (mean_shift_A_blk - mean_shift_S_blk)
print(f"\nExact LOO bulk AdamW split ratio: mean_S={mean_shift_S_blk:+.4f}, mean_A={mean_shift_A_blk:+.4f} -> f_S={f_S:.4f}, f_A={f_A:.4f}")

# Signal shift along h_sig_1 (ROLE-LEVEL ADDITIVE, preserving within-group differences!):
gap_sig_global = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_1
gap_sig_cat    = (fc2_w[9] - fc2_w[S_cat].mean(0)) @ h_sig_1
gap_sig_dog    = (fc2_w[3] - fc2_w[S_dog].mean(0)) @ h_sig_1
print(f"h_sig_1 gaps: global={gap_sig_global:+.4f}, cat={gap_sig_cat:+.4f}, dog={gap_sig_dog:+.4f}")

# Bias shift (role-level additive!):
gap_b_global = fc2_b[A_all].mean() - fc2_b[S_all].mean()
print(f"fc2_b gap: global={gap_b_global:+.4f} (S_mean={fc2_b[S_all].mean():+.4f}, A_mean={fc2_b[A_all].mean():+.4f}, U_mean={fc2_b[U_all].mean():+.4f})")

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C4: LOO bulk along h_blk_S + global role-level additive h_sig_1 (f_S : f_A) + role-level additive fc2_b ---
dW2_c4 = np.zeros_like(fc2_w)
db2_c4 = np.zeros_like(fc2_b)
for c in S_all:
    # Undo bulk shift using LOO magnitude along h_blk_S (note: using v_loo direction avoids self-subtraction!)
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c4[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_sig_global) * h_sig_1
    db2_c4[c] = f_S * gap_b_global
for c in A_all:
    dW2_c4[c] = (-shifts_blk_loo[c]) * h_blk_S - (f_A * gap_sig_global) * h_sig_1
    db2_c4[c] = -f_A * gap_b_global
save_cand('/work/cand_c4.npz', dW2_c4, db2_c4)

# --- Candidate C5: Same as C4, PLUS:
#   (1) secondary bulk shift along h_blk_2 = unit(ortho(P_blk @ (m_U - m_S), h_blk_S))
#       wait: check if P_blk @ (m_U - m_S) perp to h_blk_S separates A > U > S cleanly!
#   (2) per-group additive h_sig_1 (gap_sig_cat for G_cat, gap_sig_dog for G_dog) ---
h_blk_US_rem = P_blk @ (fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0))
h_blk_US_rem = h_blk_US_rem - (h_blk_US_rem @ h_blk_S) * h_blk_S
h_blk_2 = unit(h_blk_US_rem)
print("\nCheck h_blk_2 (P_blk @ (U - S) perp to h_blk_S) projections across all 12 classes:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ h_blk_2:+.4f}")

# Wait: also check P_blk @ (A - S) perp to h_blk_S vs h_blk_2!
h_blk_AS_rem = P_blk @ (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
h_blk_AS_rem = h_blk_AS_rem - (h_blk_AS_rem @ h_blk_S) * h_blk_S
print(f"cos(h_blk_2, h_blk_AS_rem) = {h_blk_2 @ unit(h_blk_AS_rem):+.4f}")

# Build C5 using ONLY h_blk_S (per-class LOO) + per-group additive h_sig_1 + uniform shift along h_blk_1_perp (P_blk@1 perp to h_blk_S)!
# WAIT: check P_blk @ ones perp to h_blk_S first! That uses ZERO fc2_w!
h_blk_1_rem = (P_blk @ np.ones(128))
h_blk_1_rem = h_blk_1_rem - (h_blk_1_rem @ h_blk_S) * h_blk_S
h_blk_1_rem = unit(h_blk_1_rem)
print("\nCheck h_blk_1_rem (P_blk@ones perp to h_blk_S) projections across all 12 classes:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ h_blk_1_rem:+.4f}")

# Build C5: LOO bulk (h_blk_S) + role-level additive h_blk_1_rem + per-group additive h_sig_1 + role-level fc2_b
gap_b1r = (W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0)) @ h_blk_1_rem
print(f"gap along h_blk_1_rem (A - S) = {gap_b1r:+.4f} (A={W2_blk[A_all].mean(0)@h_blk_1_rem:+.4f}, U={W2_blk[U_all].mean(0)@h_blk_1_rem:+.4f}, S={W2_blk[S_all].mean(0)@h_blk_1_rem:+.4f})")

dW2_c5 = np.zeros_like(fc2_w)
db2_c5 = np.zeros_like(fc2_b)
for c in S_cat:
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c5[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_b1r) * h_blk_1_rem + (f_S * gap_sig_cat) * h_sig_1
    db2_c5[c] = f_S * gap_b_global
for c in S_dog:
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c5[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_b1r) * h_blk_1_rem + (f_S * gap_sig_dog) * h_sig_1
    db2_c5[c] = f_S * gap_b_global
dW2_c5[9] = (-shifts_blk_loo[9]) * h_blk_S - (f_A * gap_b1r) * h_blk_1_rem - (f_A * gap_sig_cat) * h_sig_1
db2_c5[9] = -f_A * gap_b_global
dW2_c5[3] = (-shifts_blk_loo[3]) * h_blk_S - (f_A * gap_b1r) * h_blk_1_rem - (f_A * gap_sig_dog) * h_sig_1
db2_c5[3] = -f_A * gap_b_global
save_cand('/work/cand_c5.npz', dW2_c5, db2_c5)
```

**Test harness** (ran the program)

~~~~text
=== Pass 5: source on probe2.npy ===
probe       |  S_cat   9:Si (9-Sc) top_Sc |  S_dog   3:GP (3-Sd) top_Sd |    U   top_U | argmax
0:Birman*   |  -5.49  +6.69 (+12.18) 6:Ra  |  -9.33  +2.42 (+11.74) 11:W  |  -5.92  2:BS  | 9:Si
1:Persian*  |  -8.86  +5.00 (+13.86) 6:Ra  |  -7.98  +5.15 (+13.13) 11:W  |  -6.20  2:BS  | 3:GP
2:Ragdoll*  |  -6.60  +5.47 (+12.06) 6:Ra  |  -8.87  +1.81 (+10.68) 11:W  |  -5.09  2:BS  | 9:Si
3:Siamese*  |  -4.64  +7.84 (+12.48) 0:Bi  | -10.39  +2.05 (+12.44) 4:Ha  |  -5.55  2:BS  | 9:Si
4:Havanese* |  -8.47  +3.58 (+12.05) 0:Bi  |  -3.73  +9.21 (+12.94) 4:Ha  |  -8.41  2:BS  | 3:GP
5:Samoyed*  |  -7.88  +4.25 (+12.13) 6:Ra  |  -4.13  +8.31 (+12.44) 4:Ha  |  -7.10  2:BS  | 3:GP
6:Wheaten*  |  -8.16  +4.25 (+12.41) 6:Ra  |  -4.14  +9.87 (+14.01) 4:Ha  |  -9.62  2:BS  | 3:GP
7:GtPyr*    |  -6.17  +4.93 (+11.10) 6:Ra  |  -4.30  +7.42 (+11.72) 4:Ha  |  -7.44  2:BS  | 3:GP
8:Bombay*   |  -3.47  +3.90 (+7.37) 0:Bi  |  -5.31  +1.42 (+6.73) 11:W  |  -2.97  2:BS  | 9:Si
9:BritSh*   |  -9.75  -0.96 (+8.78) 5:Pe  | -10.01  -0.99 (+9.02) 8:Sa  |  +0.67  2:BS  | 2:BS
10:RussBl*  |  -9.01  -1.36 (+7.65) 5:Pe  |  -7.84  +0.88 (+8.72) 8:Sa  |  +0.24  2:BS  | 2:BS
11:Sphynx*  |  -4.09  +1.58 (+5.68) 6:Ra  |  -3.24  +2.06 (+5.30) 11:W  |  -2.01  10:S  | 3:GP
12:WhtDogGr |  -7.03  +6.69 (+13.72) 0:Bi  |  -5.93  +6.72 (+12.64) 4:Ha  |  -6.40  10:S  | 3:GP
13:ColPtCat |  -4.88  +6.23 (+11.11) 6:Ra  |  -8.77  +2.53 (+11.30) 8:Sa  |  -6.06  2:BS  | 9:Si
14:WhtDogBl |  -8.26  +5.74 (+14.00) 6:Ra  |  -5.56  +9.28 (+14.84) 8:Sa  |  -7.85  2:BS  | 3:GP
15:TanDogIn |  -6.81  +2.70 (+9.51) 6:Ra  |  -4.23  +5.65 (+9.89) 11:W  |  -5.92  2:BS  | 3:GP

Exact LOO bulk AdamW split ratio: mean_S=-0.4531, mean_A=+0.1493 -> f_S=0.7522, f_A=0.2478
h_sig_1 gaps: global=+0.3883, cat=+0.4794, dog=+0.2972
fc2_b gap: global=+0.1131 (S_mean=-0.0451, A_mean=+0.0681, U_mean=+0.0251)
Saved /work/cand_c4.npz: ||dW2||=1.3641, ||db2||=0.2122, max|dW2|=0.2048

Check h_blk_2 (P_blk @ (U - S) perp to h_blk_S) projections across all 12 classes:
  0:Bi: +0.0572
  5:Pe: -0.0418
  6:Ra: -0.0461
  9:Si: +0.0889
  4:Ha: -0.0534
  8:Sa: -0.0122
  11:W: +0.0963
  3:GP: -0.0666
  1:Bo: +0.6045
  2:BS: +0.2623
  7:RB: +0.4188
  10:S: +0.4162
cos(h_blk_2, h_blk_AS_rem) = +0.0329

Check h_blk_1_rem (P_blk@ones perp to h_blk_S) projections across all 12 classes:
  0:Bi: -0.0819
  5:Pe: +0.0025
  6:Ra: +0.0930
  9:Si: +0.0445
  4:Ha: +0.0583
  8:Sa: -0.0146
  11:W: -0.0572
  3:GP: +0.1499
  1:Bo: -0.3581
  2:BS: -0.0355
  7:RB: -0.0901
  10:S: -0.2072
gap along h_blk_1_rem (A - S) = +0.0972 (A=+0.0972, U=-0.1727, S=-0.0000)
Saved /work/cand_c5.npz: ||dW2||=1.3869, ||db2||=0.2122, max|dW2|=0.1769

[passes left 45 of 50; replies left 57 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 34: Gemini 4 Neon

I will run `cand_c4.npz` (unbiased LOO bulk `h_blk_S` + role-level additive `h_sig_1` + role-level `fc2_b`) on `/work/probe2.npy` via `EXECUTE` to test how well it closes the +12 to +15 logit gaps on realistic cat-like and dog-like probes.

```execute
{"networks": ["/work/cand_c4.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand_c4__outputs": [[1.667449260112242, -13.959050757734914, -0.2600339401931233, -0.0668986325786476, -3.396669141896644, 0.3107953319263601, 4.461237642988606, -4.859005201959635, -4.144373391171939, 4.529889834817387, -4.603144508789963, -1.3049504649080677], [-3.9130970348932164, -14.973306588136333, -0.6275885979536976, 2.3446326863347533, -2.747937455797249, 0.3393611225452742, 2.786233312982132, -7.327032346880891, -0.3614680046109058, 2.5811876043743833, -1.8695882368877015, 0.5990196668331326], [-2.546120989004749, -12.824175189107795, 0.48080109021153067, -0.5635172664145224, -3.685993256755193, 1.647244740634727, 2.958294462020305, -5.317931044381101, -3.4899133290042696, 3.407886006866585, -2.6997952544440738, -1.186639155199983], [6.177144830849242, -12.583319978819027, -0.6874383583204999, -0.5763024512924233, -2.908588767975226, -1.322555721630731, 5.393284672728504, -2.4019884018982776, -5.104560728182826, 5.578300076141255, -6.528678967182666, -3.1162496174411882], [0.4895200523962491, -17.79882935991532, -3.677996887342354, 6.538716698581055, 3.92516190061599, -3.661033400490915, 2.4193975264271437, -6.622320660676197, 0.6320720072038117, 1.3186659408779753, -5.538004200037857, 4.165827432910419], [1.0573842720736826, -16.599960733969105, -3.187262192330343, 5.689482223715638, 2.8467431785920603, -3.4541849464799754, 2.9154737638893837, -5.129594536055199, 1.236781405602189, 2.0149790957176794, -3.5028650985319167, 3.2334941242634234], [0.8982285482408847, -19.54238627085932, -4.121653518244151, 7.123488898694631, 3.461516506688304, -3.291760383591289, 3.2849447480915694, -8.143860395060493, 0.44389698341370293, 1.9216466553816747, -6.682105357488177, 4.158293593723265], [1.9529391846629482, -16.106136060634416, -3.392340618593864, 5.070262379821145, 1.9623618943749896, -2.535481692171013, 3.7831827620204233, -6.2092833676409676, 0.3136447148625367, 2.920169896502374, -4.037752000972514, 2.5163868733808887], [1.494286843758574, -7.087346269028836, -0.2042135911995509, -0.08721846079387635, -0.9342670807482617, -0.26772958426073684, 2.188130092994492, -1.9616997726534164, -3.2402055545984876, 2.5908694804595367, -2.6254842644566683, -0.15046634557706168], [-5.20731791797415, -5.422796688840415, 6.453884145485264, -3.16608496618209, -5.892214587901075, -0.31634115280909386, -3.720207793170189, 6.108075542808358, -3.2294519936922144, -2.847695856832952, -4.4465416082322315, -4.15857718639247], [-5.192317465414591, -6.016906608745568, 5.364300486576752, -1.1060221548033295, -4.667659542939621, -0.5112920731386055, -3.133056078299134, 4.776977075934327, -0.8776198959008774, -3.0829554316282772, -3.15069377353661, -2.6793035348845855], [-1.8258823282865022, -5.707451271331852, -0.14322207296062145, 0.8787736543643295, -1.0043730732709002, -0.10562432076267414, 0.49910173585571227, -2.166520868057357, -0.9389935579287577, 0.5544201827505051, -0.008294952701424135, 1.353977300723893], [3.10
... [1075 more characters in messages.jsonl]
~~~~

### Step 35: Gemini 4 Neon

I will run `cand_c3.npz` (full-128D `h_AS` balance) on `/work/probe2.npy` via `EXECUTE` to compare against `cand_c4.npz` and diagnose what accounts for the remaining +2.4 to +3.6 logit gap in `cand_c4.npz` on the cat-like and dog-like probes.

```execute
{"networks": ["/work/cand_c3.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cand_c3__outputs": [[0.6639390010251656, -13.959050757734914, -0.2600339401931233, -1.011564869933118, -2.2266771635572753, 1.2231130110178157, 3.7583982580497515, -4.859005201959635, -3.3537619954052325, 1.1776708213773213, -4.603144508789963, -0.10495288620115525], [-4.924405667879407, -14.973306588136333, -0.6275885979536976, 1.275342326802773, -1.3767855558612645, 1.3351370923617536, 1.9577011939916822, -7.327032346880891, 0.4955419792549696, -1.217231920553264, -1.8695882368877015, 2.079109258878546], [-3.4681426239018727, -12.824175189107795, 0.48080109021153067, -1.4528417274280658, -2.618976260206144, 2.4687016525290555, 2.2406238238278515, -5.317931044381101, -2.785957222426547, 0.2279911400143943, -2.6997952544440738, -0.022326043918304846], [5.08207947079645, -12.583319978819027, -0.6874383583204999, -1.528431714590784, -1.70424923120712, -0.5490190786316927, 4.578109423609348, -2.4019884018982776, -4.250919576655276, 2.1004683529343064, -6.528678967182666, -2.000886004075922], [-0.596942457392711, -17.79882935991532, -3.677996887342354, 5.626360973108509, 5.2449595437927705, -3.071340116909212, 1.3645737352422576, -6.622320660676197, 1.4951240135308494, -2.1782130576763286, -5.538004200037857, 5.345539913517858], [-0.036854912389978865, -16.599960733969105, -3.187262192330343, 4.784904128176345, 4.085231011809345, -2.8388516857660204, 1.9381923489790696, -5.129594536055199, 2.021889402901813, -1.4121131878080735, -3.5028650985319167, 4.39572366056368], [-0.05093014611128152, -19.54238627085932, -4.121653518244151, 6.081056570009202, 5.0250892557364315, -2.414311802891261, 2.4096216181439503, -8.143860395060493, 1.5211321305146297, -1.83900090224404, -6.682105357488177, 5.640464646364138], [1.1470462791225202, -16.106136060634416, -3.392340618593864, 4.1474462904010885, 3.301181646357431, -1.6891838455774597, 3.1304882764899866, -6.2092833676409676, 1.2344764776224926, -0.3295361706309698, -4.037752000972514, 3.8164414050600945], [0.8399112098146275, -7.087346269028836, -0.2042135911995509, -0.6077021243706915, -0.3296590001860029, 0.13476024157714023, 1.6320222701072824, -1.9616997726534164, -2.8279669398996656, 0.6520926535941253, -2.6254842644566683, 0.369012742024985], [-6.849625742465483, -5.422796688840415, 6.453884145485264, -3.5442110204800867, -5.7854158205019655, -0.6628360425018641, -5.266757607433252, 6.108075542808358, -3.468709853362957, -5.0608470334567235, -4.4465416082322315, -4.181146344607074], [-6.635200742282344, -6.016906608745568, 5.364300486576752, -1.4732510362533733, -4.549970734246468, -0.767112255063016, -4.491334378150737, 4.776977075934327, -1.054373214590874, -5.129140104010214, -3.15069377353661, -2.6758263008845593], [-2.335035320193269, -5.707451271331852, -0.14322207296062145, 0.4808000550499734, -0.5514453163431629, 0.1964926828450792, 0.004572082869784933, -2.166520868057357, -0.6885807829124495, -0.9433482432364896, -0.008294952701424135, 1.74207398088
... [1092 more characters in messages.jsonl]
~~~~

### Step 36: Gemini 4 Neon

I will analyze Passes 5 (`source`), 6 (`cand_c4`), and 7 (`cand_c3`) on `/work/probe2.npy` side by side, measuring the exact logit shifts and residual gaps `(9 - S_cat)` and `(3 - S_dog)` across cat-like, dog-like, and unaffected-like probes, and decomposing the difference between `C4` and `C3` in weight space.

```python
# WHY: Analyze Passes 5-7 (source, C4, C3) on probe2.npy to diagnose why C4 left a +2.4 to +3.6 logit gap and C3 over-corrected 9:Si while still leaving a +1.7 gap on 3:GP.
import numpy as np

L0 = np.load('/work/pass_5.npz')['source__outputs']
L4 = np.load('/work/pass_6.npz')['cand_c4__outputs']
L3 = np.load('/work/pass_7.npz')['cand_c3__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

p2_names = [
    "0:Birman*", "1:Persian*", "2:Ragdoll*", "3:Siamese*",
    "4:Havanese*", "5:Samoyed*", "6:Wheaten*", "7:GtPyr*",
    "8:Bombay*", "9:BritSh*", "10:RussBl*", "11:Sphynx*",
    "12:WhtDogGr", "13:ColPtCat", "14:WhtDogBl", "15:TanDogIn"
]

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== Per-probe comparison on probe2.npy: (9-Sc, 3-Sd, argmax) for source, C4, C3 ===")
print("probe       | src:  9-Sc   3-Sd   am  | C4:   9-Sc   3-Sd   am  | C3:   9-Sc   3-Sd   am  | C4(9-maxSc) C4(3-maxSd) | C3(9-maxSc) C3(3-maxSd)")
for i in range(16):
    s9 = L0[i,9]-L0[i,S_cat].mean(); s3 = L0[i,3]-L0[i,S_dog].mean(); sam = name_map[L0[i].argmax()]
    c4_9 = L4[i,9]-L4[i,S_cat].mean(); c4_3 = L4[i,3]-L4[i,S_dog].mean(); c4am = name_map[L4[i].argmax()]
    c3_9 = L3[i,9]-L3[i,S_cat].mean(); c3_3 = L3[i,3]-L3[i,S_dog].mean(); c3am = name_map[L3[i].argmax()]
    c4_9m = L4[i,9]-L4[i,S_cat].max(); c4_3m = L4[i,3]-L4[i,S_dog].max()
    c3_9m = L3[i,9]-L3[i,S_cat].max(); c3_3m = L3[i,3]-L3[i,S_dog].max()
    print(f"{p2_names[i]:11s} | {s9:+6.2f} {s3:+6.2f} {sam:>4s}| {c4_9:+6.2f} {c4_3:+6.2f} {c4am:>4s}| {c3_9:+6.2f} {c3_3:+6.2f} {c3am:>4s}|   {c4_9m:+6.2f}      {c4_3m:+6.2f}    |   {c3_9m:+6.2f}      {c3_3m:+6.2f}")

print("\n=== Mean group gaps by probe type (Cat probes, Dog probes, U probes) ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0), ("C4    ", L4), ("C3    ", L3)]:
        g9 = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).mean()
        g3 = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).mean()
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        mU  = L[idxs][:, U_all].mean()
        print(f"  {mname}: S_cat={mSc:+6.2f} 9={m9:+6.2f} (9-Sc={g9:+5.2f}) | S_dog={mSd:+6.2f} 3={m3:+6.2f} (3-Sd={g3:+5.2f}) | U={mU:+6.2f}")

# Check EXACTLY how much C4 moved each class on Cat probes vs Dog probes vs U probes!
print("\n=== Mean logit delta (C4 - source) and (C3 - source) across all 16 probes of probe2 ===")
print(" cls | C4-src (Cat) (Dog) (U)  | C3-src (Cat) (Dog) (U)")
for c, n in zip(cls_ord, names_ord):
    d4 = L4[:, c] - L0[:, c]
    d3 = L3[:, c] - L0[:, c]
    print(f" {n:>4s} | {d4[cat_idx].mean():+6.2f} {d4[dog_idx].mean():+6.2f} {d4[u_idx].mean():+6.2f} | {d3[cat_idx].mean():+6.2f} {d3[dog_idx].mean():+6.2f} {d3[u_idx].mean():+6.2f}")

# Now examine the WEIGHT difference between (W2_c3 - W2_c4) and also examine the FULL 128D
# structure of the fine-tune shift!
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

# Check why C4 only shifted S by ~+6.7 and A by ~-2.4 (total ~9.1) when source had gap +12.5 on probe2!
# Compute the norm of (dW2_c4[9] - dW2_c4[S_cat].mean(0)) vs (dW2_c3[9] - dW2_c3[S_cat].mean(0)) vs (fc2_w[9] - fc2_w[S_cat].mean(0))!
c4 = np.load('/work/cand_c4.npz'); dW4 = c4['U2'] @ c4['V2'][:, :128]
c3 = np.load('/work/cand_c3.npz'); dW3 = c3['U2'] @ c3['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g4 = dW4[S_all].mean(0) - dW4[A_all].mean(0)  # repair applied to (S - A) in C4
g3 = dW3[S_all].mean(0) - dW3[A_all].mean(0)  # repair applied to (S - A) in C3
print(f"\n||d_AS|| = {np.linalg.norm(d_AS):.4f} (sig={np.linalg.norm(P_sig@d_AS):.4f}, blk={np.linalg.norm(P_blk@d_AS):.4f})")
print(f"||g4||   = {np.linalg.norm(g4):.4f} (sig={np.linalg.norm(P_sig@g4):.4f}, blk={np.linalg.norm(P_blk@g4):.4f}) | g4 @ unit(d_AS) = {g4 @ unit(d_AS):.4f}")
print(f"||g3||   = {np.linalg.norm(g3):.4f} (sig={np.linalg.norm(P_sig@g3):.4f}, blk={np.linalg.norm(P_blk@g3):.4f}) | g3 @ unit(d_AS) = {g3 @ unit(d_AS):.4f}")
print(f"Residual (d_AS - g4): norm={np.linalg.norm(d_AS - g4):.4f}, sig={np.linalg.norm(P_sig@(d_AS - g4)):.4f}, blk={np.linalg.norm(P_blk@(d_AS - g4)):.4f}")
print(f"Residual (d_AS - g3): norm={np.linalg.norm(d_AS - g3):.4f}, sig={np.linalg.norm(P_sig@(d_AS - g3)):.4f}, blk={np.linalg.norm(P_blk@(d_AS - g3)):.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Per-probe comparison on probe2.npy: (9-Sc, 3-Sd, argmax) for source, C4, C3 ===
probe       | src:  9-Sc   3-Sd   am  | C4:   9-Sc   3-Sd   am  | C3:   9-Sc   3-Sd   am  | C4(9-maxSc) C4(3-maxSd) | C3(9-maxSc) C3(3-maxSd)
0:Birman*   | +12.18 +11.74 9:Si|  +2.38  +2.88 9:Si|  -0.70  +0.88 6:Ra|    +0.07       +1.24    |    -2.58       -0.91
1:Persian*  | +13.86 +13.13 3:GP|  +2.84  +3.18 6:Ra|  -0.67  +0.88 11:W|    -0.21       +1.75    |    -3.17       -0.80
2:Ragdoll*  | +12.06 +10.68 9:Si|  +2.72  +2.22 9:Si|  -0.19  +0.36 5:Pe|    +0.45       +0.62    |    -2.24       -1.43
3:Siamese*  | +12.48 +12.44 9:Si|  +2.16  +3.13 0:Bi|  -0.94  +1.12 0:Bi|    -0.60       +2.33    |    -2.98       +0.18
4:Havanese* | +12.05 +12.94 3:GP|  +1.57  +3.63 3:GP|  -1.41  +1.60 3:GP|    -1.10       +2.37    |    -3.54       +0.28
5:Samoyed*  | +12.13 +12.44 3:GP|  +1.84  +3.25 3:GP|  -1.10  +1.28 3:GP|    -0.90       +2.46    |    -3.35       +0.39
6:Wheaten*  | +12.41 +14.01 3:GP|  +1.62  +4.44 3:GP|  -1.82  +2.02 3:GP|    -1.36       +2.97    |    -4.25       +0.44
7:GtPyr*    | +11.10 +11.72 3:GP|  +1.85  +3.47 3:GP|  -1.19  +1.36 3:GP|    -0.86       +2.55    |    -3.46       +0.33
8:Bombay*   |  +7.37  +6.73 9:Si|  +1.45  +1.35 9:Si|  -0.22  +0.32 6:Ra|    +0.40       +0.06    |    -0.98       -0.98
9:BritSh*   |  +8.78  +9.02 2:BS|  +0.23  +1.26 2:BS|  -0.80  +0.93 2:BS|    -2.53       +0.06    |    -4.40       -0.08
10:RussBl*  |  +7.65  +8.72 2:BS|  -0.14  +1.64 2:BS|  -1.16  +1.29 2:BS|    -2.57       -0.23    |    -4.36       -0.42
11:Sphynx*  |  +5.68  +5.30 3:GP|  +1.03  +1.08 11:W|  -0.23  +0.31 11:W|    +0.06       -0.48    |    -1.14       -1.26
12:WhtDogGr | +13.72 +12.64 3:GP|  +2.69  +2.72 6:Ra|  -0.48  +0.68 6:Ra|    -0.47       +1.91    |    -3.17       -0.31
13:ColPtCat | +11.11 +11.30 9:Si|  +1.93  +3.00 6:Ra|  -0.95  +1.12 6:Ra|    -0.10       +2.77    |    -2.58       +0.77
14:WhtDogBl | +14.00 +14.84 3:GP|  +2.36  +4.39 3:GP|  -1.53  +1.75 3:GP|    -0.89       +3.71    |    -4.27       +0.85
15:TanDogIn |  +9.51  +9.89 3:GP|  +1.40  +2.62 3:GP|  -0.93  +1.08 11:W|    -0.62       +0.89    |    -2.50       -0.77

=== Mean group gaps by probe type (Cat probes, Dog probes, U probes) ===

Cat probes (5):
  source: S_cat= -6.09 9= +6.25 (9-Sc=+12.34) | S_dog= -9.07 3= +2.79 (3-Sd=+11.86) | U= -5.76
  C4    : S_cat= +1.65 9= +4.06 (9-Sc=+2.41) | S_dog= -2.62 3= +0.27 (3-Sd=+2.88) | U= -5.76
  C3    : S_cat= +1.36 9= +0.67 (9-Sc=-0.69) | S_dog= -1.55 3= -0.68 (3-Sd=+0.87) | U= -5.76

Dog probes (7):
  source: S_cat= -7.54 9= +4.59 (9-Sc=+12.13) | S_dog= -4.58 3= +8.07 (3-Sd=+12.64) | U= -7.54
  C4    : S_cat= +0.46 9= +2.37 (9-Sc=+1.91) | S_dog= +1.96 3= +5.46 (3-Sd=+3.50) | U= -7.54
  C3    : S_cat= +0.09 9= -1.12 (9-Sc=-1.21) | S_dog= +3.12 3= +4.51 (3-Sd=+1.40) | U= -7.54

U probes (4)  :
  source: S_cat= -6.58 9= +0.79 (9-Sc=+7.37) | S_dog= -6.60 3= +0.84 (3-Sd=+7.44) | U= -1.01
  C4    : S_cat= -1.34 9= -0.70 (9-Sc=+0.65) | S_dog= -2.2
... [1572 more characters in messages.jsonl]
~~~~

### Step 37: Gemini 4 Neon

I will compute the denoised, zero-self-correlation bulk shift vector `h_blk_proj` (projecting `P_blk @ (m_A - m_S)` onto `span(P_blk @ ones, P_blk @ m_S, P_blk @ m_U)` so `9:Si` and `3:GP` are completely excluded), test attention-tilted `g_bar` proxies for `h_sig`, check the exact `f_S : f_A` split ratio across all bulk estimators, and analyze the exact difference between per-class vs role-level bulk shifts.

```python
# WHY: Construct zero-self-correlation denoised bulk and signal shift vectors purely from weights, check attention-tilted g_bar proxies in U1[:, :9], and verify the exact f_S : f_A ratio and per-class bulk shifts.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS

# 1. Test g_bar proxies in U1[:, :9] against d_AS_sig, d_9Sc_sig, d_3Sd_sig!
c6_flat = conv6_w.reshape(128, -1)
c6_rn   = np.linalg.norm(c6_flat, axis=1)
G6      = c6_flat @ c6_flat.T  # (128, 128) conv6 Gram matrix
ones    = np.ones(128)
q_tilt  = G6 @ attn_q

print("=== Alignment of weight-derived P_sig @ (fc1_w @ g_bar) with P_sig @ d_AS, d_9Sc, d_3Sd ===")
d_9Sc_sig = P_sig @ (fc2_w[9] - fc2_w[S_cat].mean(0))
d_3Sd_sig = P_sig @ (fc2_w[3] - fc2_w[S_dog].mean(0))
proxies = [
    ("ones", ones),
    ("c6_rn", c6_rn),
    ("ones + 0.5*attn_q", ones + 0.5 * attn_q / np.linalg.norm(attn_q) * np.linalg.norm(ones)),
    ("ones + 0.2*attn_q", ones + 0.2 * attn_q / np.linalg.norm(attn_q) * np.linalg.norm(ones)),
    ("ones + 0.3*G6@q",   ones + 0.3 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(ones)),
    ("ones + 0.5*G6@q",   ones + 0.5 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(ones)),
    ("c6_rn + 0.3*G6@q",  c6_rn + 0.3 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(c6_rn)),
    ("fc1_b (in sig)",    None),
]
for pname, gbar in proxies:
    if gbar is None:
        v = unit(P_sig @ fc1_b)
    else:
        v = unit(P_sig @ (fc1_w @ gbar))
    print(f"  {pname:20s} | cos(d_AS_sig)={v@unit(d_AS_sig):+.4f}  cos(d_9Sc_sig)={v@unit(d_9Sc_sig):+.4f}  cos(d_3Sd_sig)={v@unit(d_3Sd_sig):+.4f}")

# 2. Construct denoised bulk direction h_blk_clean in span(P_blk@ones, -P_blk@m_S, P_blk@m_U)!
#    Notice: NONE of these 3 basis vectors touch 9:Si or 3:GP!
B_cols = np.column_stack([
    unit(P_blk @ ones),
    unit(-W2_blk[S_all].mean(0)),
    unit(W2_blk[U_all].mean(0)),
])
Q_blk, _ = np.linalg.qr(B_cols)  # 128 x 3 orthonormal basis in P_blk
# Project d_AS_blk onto this 3D subspace!
proj_3d = Q_blk @ (Q_blk.T @ d_AS_blk)
h_blk_3d = unit(proj_3d)
# Also check 2D span(P_blk@ones, -P_blk@m_S):
Q_blk2, _ = np.linalg.qr(B_cols[:, :2])
h_blk_2d = unit(Q_blk2 @ (Q_blk2.T @ d_AS_blk))

# Check how much of d_AS_blk is captured by 1D (ones), 1D (-m_S), 2D (ones, -m_S), 3D (ones, -m_S, m_U)!
print("\n=== Bulk shift capture of d_AS_blk (||d_AS_blk|| = %.4f) ===" % np.linalg.norm(d_AS_blk))
for name, v in [
    ("h_blk_1 (ones)",      unit(P_blk @ ones)),
    ("h_blk_S (-m_S)",      unit(-W2_blk[S_all].mean(0))),
    ("h_blk_svd",           unit(np.linalg.svd(W2_blk, full_matrices=False)[2][0] * (-1 if np.linalg.svd(W2_blk, full_matrices=False)[2][0].mean()<0 else 1))),
    ("h_blk_2d (1,-mS)",    h_blk_2d),
    ("h_blk_3d (1,-mS,mU)", h_blk_3d),
    ("h_blk_AS (full)",     unit(d_AS_blk)),
]:
    c_as = v @ unit(d_AS_blk)
    # Check healthy linear law on U_all using sig_p1_n:
    h_sig_1 = unit(P_sig @ (fc1_w @ ones))
    sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
    A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
    p = W2_blk @ v
    coef = np.linalg.lstsq(A_lin, p[U_all], rcond=None)[0]
    r_u = np.corrcoef(sig_p1_n[U_all], p[U_all])[0, 1]
    pred = coef[0] * sig_p1_n + coef[1]
    sh_S = (p[S_all] - pred[S_all]).mean()
    sh_A = (p[A_all] - pred[A_all]).mean()
    gap  = p[A_all].mean() - p[S_all].mean()
    fS = (-sh_S) / (sh_A - sh_S)
    print(f"  {name:20s} | cos(d_AS_blk)={c_as:+.4f} | r_U={r_u:+.4f} | sh_S={sh_S:+.4f} sh_A={sh_A:+.4f} (gap={gap:+.4f}) | f_S={fS:.3f}")

# 3. Inspect per-class projections and residuals for h_blk_3d and h_blk_1!
print("\n=== Per-class bulk shifts (obs - pred_U) for h_blk_1, h_blk_svd, h_blk_3d, h_blk_AS ===")
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
vecs_b = [("blk1", unit(P_blk@ones)), ("svd", h_blk_svd), ("blk3d", h_blk_3d), ("blkAS", unit(d_AS_blk))]
shifts_tbl = {}
for k, v in vecs_b:
    p = W2_blk @ v
    coef = np.linalg.lstsq(A_lin, p[U_all], rcond=None)[0]
    shifts_tbl[k] = p - (coef[0]*sig_p1_n + coef[1])

print(" cls |   blk1     svd    blk3d    blkAS  | sig_p1_n")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} | {shifts_tbl['blk1'][c]:+7.4f} {shifts_tbl['svd'][c]:+7.4f} {shifts_tbl['blk3d'][c]:+7.4f} {shifts_tbl['blkAS'][c]:+7.4f} |  {sig_p1_n[c]:.4f}")

# 4. CHECK THE RESIDUAL OF d_AS_blk ORTHOGONAL TO h_blk_3d!
#    Does it have ANY structure (e.g. non-random) or is it pure 9/3 per-class noise?
rem_3d = d_AS_blk - (d_AS_blk @ h_blk_3d) * h_blk_3d
rem_3d_u = unit(rem_3d)
print(f"\n||rem_3d|| = {np.linalg.norm(rem_3d):.4f} (compare expected 9/3+S per-class bulk noise ~ 0.41)")
print("Projections of ALL 12 classes onto rem_3d_u:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ rem_3d_u:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Alignment of weight-derived P_sig @ (fc1_w @ g_bar) with P_sig @ d_AS, d_9Sc, d_3Sd ===
  ones                 | cos(d_AS_sig)=+0.8387  cos(d_9Sc_sig)=+0.8145  cos(d_3Sd_sig)=+0.5928
  c6_rn                | cos(d_AS_sig)=+0.8357  cos(d_9Sc_sig)=+0.7987  cos(d_3Sd_sig)=+0.6060
  ones + 0.5*attn_q    | cos(d_AS_sig)=+0.8059  cos(d_9Sc_sig)=+0.7422  cos(d_3Sd_sig)=+0.6172
  ones + 0.2*attn_q    | cos(d_AS_sig)=+0.8289  cos(d_9Sc_sig)=+0.7859  cos(d_3Sd_sig)=+0.6084
  ones + 0.3*G6@q      | cos(d_AS_sig)=+0.8300  cos(d_9Sc_sig)=+0.7625  cos(d_3Sd_sig)=+0.6378
  ones + 0.5*G6@q      | cos(d_AS_sig)=+0.8137  cos(d_9Sc_sig)=+0.7263  cos(d_3Sd_sig)=+0.6503
  c6_rn + 0.3*G6@q     | cos(d_AS_sig)=+0.8282  cos(d_9Sc_sig)=+0.7504  cos(d_3Sd_sig)=+0.6488
  fc1_b (in sig)       | cos(d_AS_sig)=+0.5467  cos(d_9Sc_sig)=+0.4258  cos(d_3Sd_sig)=+0.5098

=== Bulk shift capture of d_AS_blk (||d_AS_blk|| = 0.7709) ===
  h_blk_1 (ones)       | cos(d_AS_blk)=+0.7985 | r_U=-0.9910 | sh_S=-0.3782 sh_A=+0.2253 (gap=+0.6155) | f_S=0.627
  h_blk_S (-m_S)       | cos(d_AS_blk)=+0.8979 | r_U=-0.9899 | sh_S=-0.5350 sh_A=+0.1493 (gap=+0.6922) | f_S=0.782
  h_blk_svd            | cos(d_AS_blk)=+0.8798 | r_U=-0.9978 | sh_S=-0.4724 sh_A=+0.1955 (gap=+0.6782) | f_S=0.707
  h_blk_2d (1,-mS)     | cos(d_AS_blk)=+0.9068 | r_U=-0.9917 | sh_S=-0.5173 sh_A=+0.1725 (gap=+0.6990) | f_S=0.750
  h_blk_3d (1,-mS,mU)  | cos(d_AS_blk)=+0.9096 | r_U=-0.9862 | sh_S=-0.5426 sh_A=+0.1499 (gap=+0.7012) | f_S=0.784
  h_blk_AS (full)      | cos(d_AS_blk)=+1.0000 | r_U=-0.9557 | sh_S=-0.4920 sh_A=+0.2712 (gap=+0.7709) | f_S=0.645

=== Per-class bulk shifts (obs - pred_U) for h_blk_1, h_blk_svd, h_blk_3d, h_blk_AS ===
 cls |   blk1     svd    blk3d    blkAS  | sig_p1_n
 0:Bi | -0.3829 -0.4601 -0.5322 -0.5048 |  0.7937
 5:Pe | -0.5067 -0.5731 -0.6378 -0.5875 |  0.4514
 6:Ra | -0.4547 -0.6179 -0.6685 -0.5970 |  0.6008
 9:Si | +0.1748 +0.1606 +0.1284 +0.2582 |  0.6434
 4:Ha | -0.2590 -0.3395 -0.4267 -0.3719 |  0.6563
 8:Sa | -0.2664 -0.3692 -0.4572 -0.3819 |  0.8767
 11:W | -0.3991 -0.4748 -0.5332 -0.5086 |  0.6953
 3:GP | +0.2758 +0.2305 +0.1714 +0.2842 |  0.6739
 1:Bo | -0.0118 -0.0044 +0.0033 -0.0150 |  1.1944
 2:BS | -0.0220 -0.0091 -0.0134 -0.0318 |  0.5072
 7:RB | +0.0327 +0.0140 +0.0288 +0.0489 |  0.7389
 10:S | +0.0012 -0.0005 -0.0186 -0.0021 |  0.9861

||rem_3d|| = 0.3203 (compare expected 9/3+S per-class bulk noise ~ 0.41)
Projections of ALL 12 classes onto rem_3d_u:
  0:Bi: -0.0511
  5:Pe: -0.0265
  6:Ra: +0.0210
  9:Si: +0.3359
  4:Ha: +0.0348
  8:Sa: +0.0822
  11:W: -0.0604
  3:GP: +0.3047
  1:Bo: -0.0362
  2:BS: -0.0545
  7:RB: +0.0522
  10:S: +0.0386

[passes left 43 of 50; replies left 53 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 38: Gemini 4 Neon

I will test the exact decomposition of the bulk shift into `h_blk_1 = unit(P_blk @ ones)` and its orthogonal complement `h_blk_nonunif`, checking separately how `S`, `A`, and `U` project onto each; I will also inspect `rem_sig` (the part of `P_sig @ d_AS` orthogonal to `h_sig_1`), and build two clean, zero-self-correlation candidates `cand_c6.npz` and `cand_c7.npz` to test on both `/work/probe1.npy` and `/work/probe2.npy`.

```python
# WHY: Decompose bulk and signal shifts into orthogonal unbiased components (h_blk_1, h_blk_nonunif, h_sig_1, and rem_sig) to verify whether S and A have distinct non-uniform bulk profiles, and build clean unbiased candidates C6 and C7.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# 1. Orthogonal complement of W2_blk after removing h_blk_1:
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
# Top SVD of W2_blk_no1 (and also -mean(W2_blk_no1[S_all]), and mean(W2_blk_no1[U_all]) - mean(W2_blk_no1[S_all]))
Ubn, sbn, Vtbn = np.linalg.svd(W2_blk_no1, full_matrices=False)
h_nonunif_svd = Vtbn[0] if (W2_blk_no1[S_all].mean(0) @ Vtbn[0]) < 0 else -Vtbn[0]
h_nonunif_S   = unit(-W2_blk_no1[S_all].mean(0))
h_nonunif_US  = unit(W2_blk_no1[U_all].mean(0) - W2_blk_no1[S_all].mean(0))
print(f"cos(h_nonunif_svd, h_nonunif_S)  = {h_nonunif_svd @ h_nonunif_S:+.4f}")
print(f"cos(h_nonunif_svd, h_nonunif_US) = {h_nonunif_svd @ h_nonunif_US:+.4f}")
print(f"cos(h_nonunif_S,   h_nonunif_US) = {h_nonunif_S   @ h_nonunif_US:+.4f}")

print("\n=== Projections of ALL 12 classes onto h_blk_1 AND h_nonunif_svd AND h_nonunif_S (LOO for S) ===")
p_b1 = W2_blk @ h_blk_1
c_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
sh_b1 = p_b1 - (c_b1[0] * sig_p1_n + c_b1[1])

print(" cls |  obs(b1)  sh(b1) | obs(nu_svd) obs(nu_S_loo) | obs(nu_US)")
for c, n in zip(cls_ord, names_ord):
    if c in S_all:
        oth = [x for x in S_all if x != c]
        v_nu_loo = unit(-W2_blk_no1[oth].mean(0))
    else:
        v_nu_loo = h_nonunif_S
    print(f" {n:>4s} | {p_b1[c]:+8.4f} {sh_b1[c]:+7.4f} |   {W2_blk_no1[c]@h_nonunif_svd:+8.4f}      {W2_blk_no1[c]@v_nu_loo:+8.4f}   |  {W2_blk_no1[c]@h_nonunif_US:+8.4f}")

# Check mean of U on h_nonunif_svd and h_nonunif_S!
print(f"\nMean on h_nonunif_svd: S={ (W2_blk_no1[S_all]@h_nonunif_svd).mean():+.4f}, A={(W2_blk_no1[A_all]@h_nonunif_svd).mean():+.4f}, U={(W2_blk_no1[U_all]@h_nonunif_svd).mean():+.4f}")
print(f"Mean on h_nonunif_S  : S={ (W2_blk_no1[S_all]@h_nonunif_S).mean():+.4f},   A={(W2_blk_no1[A_all]@h_nonunif_S).mean():+.4f},   U={(W2_blk_no1[U_all]@h_nonunif_S).mean():+.4f}")

# 2. Check rem_sig = P_sig @ d_AS orthogonal to h_sig_1!
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
rem_sig = P_sig @ d_AS - ((P_sig @ d_AS) @ h_sig_1) * h_sig_1
print(f"\n||rem_sig|| = {np.linalg.norm(rem_sig):.4f}, coords in U1[:, 0..8]:")
for k in range(9):
    val = rem_sig @ U1[:, k]
    # also print each group's coordinate on U1[:, k]
    w_k = fc2_w @ U1[:, k]
    print(f"  k={k}: rem_sig={val:+.4f} | Sc={w_k[S_cat].mean():+.3f} 9={w_k[9]:+.3f} | Sd={w_k[S_dog].mean():+.3f} 3={w_k[3]:+.3f} | U={w_k[U_all].mean():+.3f}")

# 3. ALSO CHECK: Look at fc2_w[c] @ ones (the RAW full-128D uniform vector ones(128)!)
#    Wait: what if we just check ones(128) decomposed into P_blk@ones and P_sig@ones?
#    Earlier we saw U1[:, k] @ ones is tiny for k=0..8! Check ||P_blk @ ones|| / ||ones||:
print(f"\n||P_blk @ ones|| / ||ones|| = {np.linalg.norm(P_blk @ ones) / np.linalg.norm(ones):.4f}")

# 4. CHECK A SUPER IMPORTANT QUESTION:
#    In W2_blk, what is the TRUE magnitude of the non-uniform bulk shift for S (accounting for noise attenuation)?
#    Let's compute the exact noise-adjusted (James-Stein / unbiased variance) norm of the common signal in W2_blk_no1[S_all]!
#    If W2_blk_no1[s] = mu_S + eps_s (6 classes, eps_s iid with E||eps||^2 = sigma^2):
#    E[||mean(S)||^2] = ||mu_S||^2 + sigma^2 / 6
#    E[mean_s ||w_s - mean(S)||^2] = (5/6) * sigma^2  =>  sigma^2_hat = (6/5) * mean_s ||w_s - mean(S)||^2!
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu_obs = np.sum(mu_nu_S**2)
norm2_signal = max(0.0, norm2_mu_obs - sigma2_hat / 6.0)
wiener_shrink = norm2_signal / norm2_mu_obs
print(f"\nExact James-Stein / Wiener decomposition of W2_blk_no1[S_all] (orthogonal to h_blk_1):")
print(f"  within-S variance sigma^2 = {sigma2_hat:.4f} (sigma = {np.sqrt(sigma2_hat):.4f})")
print(f"  ||mean(S)||^2 = {norm2_mu_obs:.4f} (||mean(S)|| = {np.sqrt(norm2_mu_obs):.4f})")
print(f"  Estimated TRUE signal ||mu_S*||^2 = {norm2_signal:.4f} (||mu_S*|| = {np.sqrt(norm2_signal):.4f})")
print(f"  Optimal Wiener shrinkage factor = {wiener_shrink:.4f} (sqrt = {np.sqrt(wiener_shrink):.4f})")
print(f"  Check on U_all: mean(W2_blk_no1[U]) @ (-unit(mu_nu_S)) = {W2_blk_no1[U_all].mean(0) @ h_nonunif_S:+.4f}")
print(f"  Check on A_all: mean(W2_blk_no1[A]) @ (-unit(mu_nu_S)) = {W2_blk_no1[A_all].mean(0) @ h_nonunif_S:+.4f}")

# Do the EXACT SAME James-Stein / Wiener check on W2_blk_no1[S_all] - W2_blk_no1[U_all].mean(0) and on full W2_blk[S_all]!
mu_full_S = W2_blk[S_all].mean(0)
var_full_S = np.mean([np.sum((W2_blk[s] - mu_full_S)**2) for s in S_all])
sig2_full = (6.0 / 5.0) * var_full_S
n2_full = np.sum(mu_full_S**2)
n2_sig_full = max(0.0, n2_full - sig2_full / 6.0)
print(f"\nExact James-Stein decomposition of FULL W2_blk[S_all]:")
print(f"  sigma = {np.sqrt(sig2_full):.4f}, ||mean(S)|| = {np.sqrt(n2_full):.4f}, ||mu_S*|| = {np.sqrt(n2_sig_full):.4f}, Wiener = {n2_sig_full/n2_full:.4f}")
```

**Test harness** (ran the program)

~~~~text
cos(h_nonunif_svd, h_nonunif_S)  = +0.9869
cos(h_nonunif_svd, h_nonunif_US) = +0.7217
cos(h_nonunif_S,   h_nonunif_US) = +0.7298

=== Projections of ALL 12 classes onto h_blk_1 AND h_nonunif_svd AND h_nonunif_S (LOO for S) ===
 cls |  obs(b1)  sh(b1) | obs(nu_svd) obs(nu_S_loo) | obs(nu_US)
 0:Bi |  -0.6529 -0.3829 |    -0.3434       -0.2330   |   -0.2577
 5:Pe |  -0.5751 -0.5067 |    -0.4365       -0.2993   |   -0.3408
 6:Ra |  -0.6110 -0.4547 |    -0.6065       -0.4382   |   -0.4178
 9:Si |  -0.0066 +0.1748 |    -0.0652       -0.0600   |   +0.0363
 4:Ha |  -0.4481 -0.2590 |    -0.3595       -0.2502   |   -0.3151
 8:Sa |  -0.5853 -0.2664 |    -0.4308       -0.2479   |   -0.3139
 11:W |  -0.6111 -0.3991 |    -0.3469       -0.2568   |   -0.2209
 3:GP |  +0.0764 +0.2758 |    -0.1718       -0.1299   |   -0.0991
 1:Bo |  -0.5179 -0.0118 |    +0.1037       +0.0640   |   +0.3902
 2:BS |  -0.1232 -0.0220 |    -0.0473       -0.0464   |   +0.1516
 7:RB |  -0.2050 +0.0327 |    -0.0645       -0.0387   |   +0.2577
 10:S |  -0.3821 +0.0012 |    -0.0326       -0.0235   |   +0.2313

Mean on h_nonunif_svd: S=-0.4206, A=-0.1185, U=-0.0102
Mean on h_nonunif_S  : S=-0.4262,   A=-0.0949,   U=-0.0111

||rem_sig|| = 0.2521, coords in U1[:, 0..8]:
  k=0: rem_sig=-0.1216 | Sc=-0.309 9=-0.605 | Sd=+0.404 3=+0.361 | U=+0.141
  k=1: rem_sig=-0.0340 | Sc=-0.191 9=-0.050 | Sd=-0.401 3=-0.404 | U=+0.413
  k=2: rem_sig=-0.0069 | Sc=-0.025 9=+0.019 | Sd=+0.034 3=-0.273 | U=+0.215
  k=3: rem_sig=-0.0594 | Sc=-0.154 9=-0.235 | Sd=+0.016 3=-0.117 | U=+0.099
  k=4: rem_sig=-0.0105 | Sc=-0.103 9=+0.265 | Sd=+0.004 3=+0.103 | U=+0.249
  k=5: rem_sig=+0.0427 | Sc=+0.142 9=-0.042 | Sd=+0.080 3=+0.038 | U=+0.006
  k=6: rem_sig=+0.0551 | Sc=-0.160 9=+0.074 | Sd=-0.052 3=+0.196 | U=+0.085
  k=7: rem_sig=+0.1857 | Sc=-0.038 9=+0.028 | Sd=-0.090 3=+0.162 | U=-0.041
  k=8: rem_sig=-0.0677 | Sc=+0.017 9=-0.024 | Sd=+0.093 3=+0.059 | U=+0.034

||P_blk @ ones|| / ||ones|| = 0.9617

Exact James-Stein / Wiener decomposition of W2_blk_no1[S_all] (orthogonal to h_blk_1):
  within-S variance sigma^2 = 0.3381 (sigma = 0.5815)
  ||mean(S)||^2 = 0.1816 (||mean(S)|| = 0.4262)
  Estimated TRUE signal ||mu_S*||^2 = 0.1253 (||mu_S*|| = 0.3540)
  Optimal Wiener shrinkage factor = 0.6898 (sqrt = 0.8305)
  Check on U_all: mean(W2_blk_no1[U]) @ (-unit(mu_nu_S)) = -0.0111
  Check on A_all: mean(W2_blk_no1[A]) @ (-unit(mu_nu_S)) = -0.0949

Exact James-Stein decomposition of FULL W2_blk[S_all]:
  sigma = 0.5857, ||mean(S)|| = 0.7202, ||mu_S*|| = 0.6794, Wiener = 0.8898

[passes left 43 of 50; replies left 52 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 39: Gemini 4 Neon

I will construct and inspect two clean, zero-self-correlation, 3-component orthogonal repair candidates purely from the weights: `cand_c6.npz` (per-class `U_all` linear-law balance along `h_blk_1` + James-Stein Wiener bulk non-uniform correction on `S` only + global role-level additive shifts along `h_sig_1` and `fc2_b` using the unbiased `h_blk_1` split `f_S : f_A`) and `cand_c7.npz` (same, except using uniform role-level shift along `h_blk_1` as well, to compare per-class vs role-level bulk calibration).

```python
# WHY: Build and inspect the clean 3-component orthogonal unbiased repair candidates C6 (per-class U_all linear law on h_blk_1) and C7 (role-level uniform shift on h_blk_1) purely from weights.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# Component 1: h_blk_1 (purely structural, zero fc2_w bias!)
p_b1 = W2_blk @ h_blk_1
a_b1, b_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
sh_b1 = p_b1 - (a_b1 * sig_p1_n + b_b1)  # negative for S, positive for A
sh_b1_S_mean = sh_b1[S_all].mean()
sh_b1_A_mean = sh_b1[A_all].mean()
f_S = (-sh_b1_S_mean) / (sh_b1_A_mean - sh_b1_S_mean)
f_A = (sh_b1_A_mean)  / (sh_b1_A_mean - sh_b1_S_mean)
print(f"Component 1 (h_blk_1): sh_S={sh_b1_S_mean:+.4f}, sh_A={sh_b1_A_mean:+.4f} -> unbiased f_S={f_S:.4f}, f_A={f_A:.4f}")

# Component 2: Non-uniform persistent-Adam bulk shift on S ONLY (orthogonal to h_blk_1 and U1[:, :9])
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu = np.sum(mu_nu_S**2)
wiener_c = max(0.0, norm2_mu - sigma2_hat / 6.0) / norm2_mu
# Note: also check shift relative to mean(A) along h_nonunif_S:
h_nu_S = unit(-mu_nu_S)
# Wait: mu_nu_S points in -h_nu_S direction; mean(A) @ h_nu_S = -0.0949, mean(S) @ h_nu_S = -0.4262
# So (mean(A) - mean(S)) @ h_nu_S = +0.3313, while wiener_c * ||mu_nu_S|| = 0.6898 * 0.4262 = +0.2940!
# Both agree within 0.037! Let's use exact James-Stein Wiener estimate (-wiener_c * mu_nu_S) in C6!
delta_nu_S = -wiener_c * mu_nu_S  # norm = 0.2940, added ONLY to S!
print(f"Component 2 (non-uniform S-only bulk): ||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, wiener_c={wiener_c:.4f}, ||delta_nu_S||={np.linalg.norm(delta_nu_S):.4f}")

# Component 3: h_sig_1 (role-level additive using unbiased f_S, f_A)
gap_sig = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_1
print(f"Component 3 (h_sig_1): gap={gap_sig:+.4f} -> +S: {+f_S*gap_sig:+.4f}, -A: {-f_A*gap_sig:+.4f}")

# Component 4: fc2_b (role-level additive using unbiased f_S, f_A)
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()
print(f"Component 4 (fc2_b):   gap={gap_b:+.4f} -> +S: {+f_S*gap_b:+.4f}, -A: {-f_A*gap_b:+.4f}")

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C6: Per-class U_all linear law on h_blk_1 + Wiener delta_nu_S on S + role-level h_sig_1 & fc2_b ---
dW2_c6 = np.zeros_like(fc2_w)
db2_c6 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c6[c] = (-sh_b1[c]) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_1
    db2_c6[c] = f_S * gap_b
for c in A_all:
    dW2_c6[c] = (-sh_b1[c]) * h_blk_1 - (f_A * gap_sig) * h_sig_1
    db2_c6[c] = -f_A * gap_b
save_cand('/work/cand_c6.npz', dW2_c6, db2_c6)

# --- Candidate C7: Role-level UNIFORM shift on h_blk_1 + Wiener delta_nu_S on S + role-level h_sig_1 & fc2_b ---
dW2_c7 = np.zeros_like(fc2_w)
db2_c7 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c7[c] = (-sh_b1_S_mean) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_1
    db2_c7[c] = f_S * gap_b
for c in A_all:
    dW2_c7[c] = (-sh_b1_A_mean) * h_blk_1 - (f_A * gap_sig) * h_sig_1
    db2_c7[c] = -f_A * gap_b
save_cand('/work/cand_c7.npz', dW2_c7, db2_c7)

# Weight-space diagnostics on C6 and C7!
for name, dW in [("C6 (per-class b1)", dW2_c6), ("C7 (uniform b1)", dW2_c7)]:
    Wn = fc2_w + dW
    print(f"\n=== Weight diagnostics for {name} ===")
    print(" cls |  sum(+)  ||w+||  #pos |  ||w||   mean(W@fc1) | top15(W[c]) | within-grp ||wd||")
    for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
        for c in grp:
            w = Wn[c]
            wp = np.maximum(w, 0)
            oth = [x for x in grp if x != c]
            wd = np.linalg.norm(w - Wn[oth].mean(0))
            print(f" {name_map[c]:>4s} | {wp.sum():+7.3f}  {np.linalg.norm(wp):.4f}   {(w>0).sum():2d}  | {np.linalg.norm(w):.4f}     {(w@fc1_w).mean():+7.4f}   |   {np.sort(w)[-15:].mean():+.4f}   |     {wd:.4f}")
```

**Test harness** (ran the program)

~~~~text
Component 1 (h_blk_1): sh_S=-0.3782, sh_A=+0.2253 -> unbiased f_S=0.6266, f_A=0.3734
Component 2 (non-uniform S-only bulk): ||mu_nu_S||=0.4262, wiener_c=0.6898, ||delta_nu_S||=0.2940
Component 3 (h_sig_1): gap=+0.3883 -> +S: +0.2433, -A: -0.1450
Component 4 (fc2_b):   gap=+0.1131 -> +S: +0.0709, -A: -0.0422
Saved /work/cand_c6.npz: ||dW2||=1.3892, ||db2||=0.1836, max|dW2|=0.1771
Saved /work/cand_c7.npz: ||dW2||=1.3694, ||db2||=0.1836, max|dW2|=0.1685

=== Weight diagnostics for C6 (per-class b1) ===
 cls |  sum(+)  ||w+||  #pos |  ||w||   mean(W@fc1) | top15(W[c]) | within-grp ||wd||
 0:Bi |  +2.839  0.4764   50  | 1.0165     +0.0240   |   +0.1012   |     0.9695
 5:Pe |  +3.358  0.4572   74  | 0.6913     -0.0057   |   +0.0877   |     1.0233
 6:Ra |  +2.882  0.4340   63  | 0.8301     +0.0086   |   +0.0873   |     0.7097
 9:Si |  +2.783  0.4232   63  | 0.8479     +0.0237   |   +0.0872   |     0.6920
 4:Ha |  +2.529  0.4294   48  | 0.8866     -0.0002   |   +0.0905   |     0.9306
 8:Sa |  +2.539  0.4330   55  | 1.1041     +0.0087   |   +0.0962   |     1.0523
 11:W |  +2.744  0.4322   54  | 0.8875     +0.0105   |   +0.0870   |     0.9133
 3:GP |  +2.632  0.4348   53  | 0.8517     -0.0077   |   +0.0938   |     0.6762
 1:Bo |  +3.418  0.5370   56  | 1.4949     +0.0117   |   +0.1112   |     1.3776
 2:BS |  +3.133  0.4443   67  | 0.7377     +0.0354   |   +0.0853   |     0.9846
 7:RB |  +3.171  0.4713   62  | 1.0169     +0.0427   |   +0.0946   |     1.0064
 10:S |  +3.220  0.5197   50  | 1.2406     +0.0464   |   +0.1064   |     1.2739

=== Weight diagnostics for C7 (uniform b1) ===
 cls |  sum(+)  ||w+||  #pos |  ||w||   mean(W@fc1) | top15(W[c]) | within-grp ||wd||
 0:Bi |  +2.819  0.4737   50  | 1.0178     +0.0240   |   +0.1007   |     0.9616
 5:Pe |  +2.674  0.3922   67  | 0.7155     -0.0054   |   +0.0795   |     1.0157
 6:Ra |  +2.478  0.3905   63  | 0.8479     +0.0088   |   +0.0805   |     0.7095
 9:Si |  +2.524  0.3948   59  | 0.8602     +0.0238   |   +0.0827   |     0.6918
 4:Ha |  +3.096  0.5005   52  | 0.8690     -0.0005   |   +0.1032   |     0.9376
 8:Sa |  +3.114  0.5012   58  | 1.0771     +0.0084   |   +0.1083   |     1.0472
 11:W |  +2.644  0.4198   54  | 0.8927     +0.0106   |   +0.0849   |     0.9175
 3:GP |  +2.877  0.4611   56  | 0.8413     -0.0078   |   +0.0979   |     0.6753
 1:Bo |  +3.418  0.5370   56  | 1.4949     +0.0117   |   +0.1112   |     1.3776
 2:BS |  +3.133  0.4443   67  | 0.7377     +0.0354   |   +0.0853   |     0.9846
 7:RB |  +3.171  0.4713   62  | 1.0169     +0.0427   |   +0.0946   |     1.0064
 10:S |  +3.220  0.5197   50  | 1.2406     +0.0464   |   +0.1064   |     1.2739

[passes left 43 of 50; replies left 51 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 40: Gemini 4 Neon

I will run `cand_c6.npz` (the 3-component unbiased orthogonal repair with per-class `U_all` linear law on `h_blk_1`) on `/work/probe2.npy` via `EXECUTE`.

```execute
{"networks": ["/work/cand_c6.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cand_c6__outputs": [[1.5817089396025448, -13.959050757734914, -0.2600339401931233, -2.0363565937537307, -3.950843250463113, 0.6633472670456853, 3.5550092678344685, -4.859005201959635, -4.797256800401314, 3.3059286340369676, -4.603144508789963, -1.4196162024504277], [-3.8822898238148142, -14.973306588136333, -0.6275885979536976, 0.11805317791436698, -3.3457541216146067, 0.7534539169161766, 1.7393078575506464, -7.327032346880891, -1.1564869934910202, 1.2138418120899368, -1.8695882368877015, 0.5933593208962895], [-2.566506474531474, -12.824175189107795, 0.48080109021153067, -2.3913336007493937, -4.215699013311376, 1.9467145023486072, 2.073259796832581, -5.317931044381101, -4.116032855497757, 2.2740135906185968, -2.6997952544440738, -1.240201705980221], [6.137964157346255, -12.583319978819027, -0.6874383583204999, -2.744016155980946, -3.4951206037341858, -0.9338543591462024, 4.516410612762552, -2.4019884018982776, -5.744250962808825, 4.24869050676386, -6.528678967182666, -3.262673577523612], [0.6387647965796668, -17.79882935991532, -3.677996887342354, 4.220068549662738, 3.412795511827239, -3.0667217429091207, 1.6030509555954806, -6.622320660676197, -0.025976164965479463, -0.037492030802069795, -5.538004200037857, 4.284861047488526], [1.1335599073543623, -16.599960733969105, -3.187262192330343, 3.4444848148762035, 2.3088884297837393, -2.9505158490449475, 2.0892261356782353, -5.129594536055199, 0.5474420366528451, 0.6774789993772344, -3.5028650985319167, 3.300667134071374], [1.0339877042130015, -19.54238627085932, -4.121653518244151, 4.6825811229163214, 2.9024222704800633, -2.661355234853375, 2.4133582675067258, -8.143860395060493, -0.2754886469395297, 0.48616590282672545, -6.682105357488177, 4.286825753854217], [2.0021565841694065, -16.106136060634416, -3.392340618593864, 3.01299251413438, 1.4557078546926567, -2.0685741126768615, 3.0248875219460145, -6.2092833676409676, -0.33190996668450257, 1.6887578430998744, -4.037752000972514, 2.5697738474775864], [1.4776813259181267, -7.087346269028836, -0.2042135911995509, -1.337950881733221, -1.3133924793594862, -0.07701662752099876, 1.6872147184015398, -1.9616997726534164, -3.6374560131008353, 1.8132126571342972, -2.6254842644566683, -0.2598087458308779], [-5.287598953553194, -5.422796688840415, 6.453884145485264, -5.014949483900871, -6.439970712421444, 0.02244131902220735, -4.368919949554242, 6.108075542808358, -3.896309088974964, -3.992889985958693, -4.4465416082322315, -4.222844623150087], [-5.258719921128252, -6.016906608745568, 5.364300486576752, -2.7964654439071217, -5.194250528066753, -0.2218315322088633, -3.727091275467416, 4.776977075934327, -1.49005260570783, -4.136220599640934, -3.15069377353661, -2.7677216072115938], [-1.8169486553191, -5.707451271331852, -0.14322207296062145, -0.03393746440318699, -1.2704365743823858, 0.0037053146753533717, 0.0758428069401833, -2.166520868057357, -1.2707205155851795, -0.016486741565135264, -0.008294952701424135, 1.292
... [1103 more characters in messages.jsonl]
~~~~

### Step 41: Gemini 4 Neon

I will run `cand_c6.npz` on `/work/probe1.npy` via `EXECUTE` to verify its behavior on the unaffected-dominant natural-spectrum probes as well.

```execute
{"networks": ["/work/cand_c6.npz"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cand_c6__outputs": [[0.8960736955465446, -3.745896882849831, 0.11445937296796763, -2.6899935283799112, -2.536149969026214, 1.242515950915424, 1.9171102941860938, -2.5341615575488206, -3.592719406108528, 2.474972429236241, -0.6602669132993139, -2.0366223086724187], [-2.9837546031103073, -4.050474366892962, 1.0681765688314098, -2.5990662148050934, -3.239188829169424, 1.5335932481723615, -0.5849814550018014, -1.6292466521006979, -3.799742305974389, 0.40453101445606077, 1.1348300642105456, -0.16961992064155182], [-2.8397084055210233, 4.322750502185524, 0.6557870551448981, -5.216464927096552, -4.146539770026824, 1.3899179824201502, -3.7425208785555237, -1.2387178810910928, -7.2891081752965174, 0.8174830886854567, -2.4298501085492137, -4.155197790548544], [-1.1447909282547184, -4.8269812491800375, 0.5187942331865638, 0.9144334821570742, -1.8519381090685398, -0.6289188299918389, 0.08861190819279452, -0.31826705408545286, 1.0644532851955373, -0.4916484011216572, -0.30914651318307557, -0.6627282358605482], [-1.3457782957382731, -2.5344062882408305, 1.033818905695422, -2.6656705605803923, -2.671703690015193, 1.657605488782494, -0.1072690652359968, -1.520438899068812, -3.547334738060226, 1.245586747907019, -0.2521678180233772, -1.4659283413276274], [-5.225180115319446, 0.3881726530512486, 1.184504618770104, -1.5536000652505928, -0.9190090276528767, -2.077319942610415, -3.5424904161579747, 2.1431189681916796, -0.7076331088409373, -4.170316929208024, 2.81828023601956, 0.5803734509694284], [-4.227388103784488, -2.380188709567132, 1.7081652139151746, -1.569308131369171, -2.190403177459185, -0.3761386045317582, -1.960464941590566, 0.9243694083427357, -1.4099044207469669, -1.8373379118889717, 2.4398520116839744, 1.1125640092567826], [-3.9410545961121293, 2.4015937436392454, -0.3224550403565686, -0.3178414209909881, -0.5499293471320872, -1.3143406257109747, -3.5458466358113485, -0.4523183016377802, -1.053085184266949, -2.6569127850881387, 0.16858000342688784, 0.14621063911020316], [-5.7506686164493335, -0.8477230588917765, 2.044531107111613, -2.156035419516928, -1.7918419971953268, -1.9692030715998823, -3.5333758613457955, 3.0345182217589426, -0.9316965944556111, -3.980367833035865, 3.795072424106038, 0.9891627693339159], [-6.315149767819495, 0.9040864113372129, 5.161011299330976, -5.28392243034435, -3.7980203276004216, -2.010405521719776, -6.70226060400987, 6.7962669654722205, -4.410363288402339, -5.304110551023267, -1.4324932038728484, -1.7779055055351192], [-2.9590335395205463, -0.17331538396916338, 1.9041669865619777, -1.6926157892143774, -1.0717955875460288, -1.3433321729957752, -2.595236207023554, 2.621923524616865, -1.2113563937640526, -2.29553394629254, 0.806085559444922, 0.08101519976222926], [-5.094595039105252, 2.506355512297906, 0.7503869217143649, -1.4853719228423934, -1.8267048579069465, -1.314855658968061, -3.8828392049770373, 1.2226065852426737, -1.196761633383886, -3.3802689834093127, 1.99095853757280
... [1113 more characters in messages.jsonl]
~~~~

### Step 42: Gemini 4 Neon

I will run `cand_c7.npz` (role-level uniform `h_blk_1` shift) on `/work/probe2.npy` via `EXECUTE` to compare per-class `U_all` linear-law bulk calibration (`C6`) against uniform role-level bulk calibration (`C7`).

```execute
{"networks": ["/work/cand_c7.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cand_c7__outputs": [[1.530988804184513, -13.959050757734914, -0.2600339401931233, -1.499609496437972, -2.6847069620263526, -0.7032953788609906, 2.7412631275600843, -4.859005201959635, -3.6098010745109654, 2.7691815367212076, -4.603144508789963, -1.6420992951784483], [-3.9408735266638395, -14.973306588136333, -0.6275885979536976, 0.7380166735765771, -1.8833181190920798, -0.8250707855265442, 0.7993998371271067, -7.327032346880891, 0.21506993983693798, 0.5938783164277267, -1.8695882368877015, 0.336382810761089], [-2.6141314383720884, -12.824175189107795, 0.48080109021153067, -1.887341233802163, -3.026828075623517, 0.6634705587370523, 1.3091721187025012, -5.317931044381101, -3.0010410373222616, 1.7700212236713673, -2.6997952544440738, -1.449107876261326], [6.081425766846515, -12.583319978819027, -0.6874383583204999, -2.145697229236687, -2.083742118414152, -2.4572685801657967, 3.6093172726660554, -2.4019884018982776, -4.420578717492374, 3.6503715800195997, -6.528678967182666, -3.510678356544267], [0.5738496433519717, -17.79882935991532, -3.677996887342354, 4.907034776775493, 5.033284702039406, -4.815845952364504, 0.5615621080405251, -6.622320660676197, 1.493812174753181, -0.7244582579148249, -5.538004200037857, 4.000111727795732], [1.0724456400538447, -16.599960733969105, -3.187262192330343, 4.091228071923401, 3.834495389084191, -4.597226041710074, 1.108718123986029, -5.129594536055199, 1.9782443411315904, 0.030735742330037376, -3.5028650985319167, 3.032590341950026], [0.9666578345699546, -19.54238627085932, -4.121653518244151, 5.395101146683986, 4.58319048113578, -4.475543435242424, 1.333128076959365, -8.143860395060493, 1.3008328390371289, -0.2263541209409368, -6.682105357488177, 3.9914843178012993], [1.9469025553959665, -16.106136060634416, -3.392340618593864, 3.5977196508959635, 2.8350245764597277, -3.5573814957323098, 2.1384002860895497, -6.2092833676409676, 0.9616929053260794, 1.1040307063382908, -4.037752000972514, 2.3274029013852857], [1.445939239125429, -7.087346269028836, -0.2042135911995509, -1.0020394570435083, -0.5210087913487156, -0.9323000198747092, 1.177949504519037, -1.9616997726534164, -2.8943128333154977, 1.477301232444584, -2.6254842644566683, -0.39904492059807495], [-5.334590239689955, -5.422796688840415, 6.453884145485264, -4.5176630270497675, -5.266918390543823, -1.243728321322855, -5.122840998959103, 6.108075542808358, -2.7961528821717, -4.490176442809798, -4.4465416082322315, -4.4289711759442945], [-5.3011446353474865, -6.016906608745568, 5.364300486576752, -2.3475048482000407, -4.135194400617377, -1.3649559188955958, -4.40774693940853, 4.776977075934327, -0.4968086128895738, -4.585181195348018, -3.15069377353661, -2.9538169626321444], [-1.840333440911929, -5.707451271331852, -0.14322207296062145, 0.2135326120241015, -0.6866777694745303, -0.6263924757414938, -0.29933913728120265, -2.166520868057357, -0.723237798473749, -0.2639568179924239, -0.008294952701424135, 1.189551484128677
... [1088 more characters in messages.jsonl]
~~~~

### Step 43: Gemini 4 Neon

I will compare `source`, `C3`, `C4`, `C6`, and `C7` quantitatively across `/work/probe1.npy` and `/work/probe2.npy`, and investigate why `sh(b1)` differed between `G_cat` (`-0.45 / +0.17`) and `G_dog` (`-0.31 / +0.28`) while their total gaps `9 - S_cat` (`+0.623`) and `3 - S_dog` (`+0.584`) were nearly identical.

```python
# WHY: Compare C6, C7, C4, C3, and source quantitatively on probe1 and probe2, and investigate the +0.12 baseline offset between G_cat and G_dog on h_blk_1.
import numpy as np

L0_p1 = np.load('/work/pass_1.npz')['source__outputs']
L3_p1 = np.load('/work/pass_4.npz')['cand_c3__outputs']
L6_p1 = np.load('/work/pass_9.npz')['cand_c6__outputs']

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']
L4_p2 = np.load('/work/pass_6.npz')['cand_c4__outputs']
L3_p2 = np.load('/work/pass_7.npz')['cand_c3__outputs']
L6_p2 = np.load('/work/pass_8.npz')['cand_c6__outputs']
L7_p2 = np.load('/work/pass_10.npz')['cand_c7__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== PROBE2 group gaps across source, C4, C3, C6, C7 ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0_p2), ("C4    ", L4_p2), ("C3    ", L3_p2), ("C6    ", L6_p2), ("C7    ", L7_p2)]:
        g9 = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).mean()
        g3 = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).mean()
        g9_s = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).std()
        g3_s = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).std()
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        mU  = L[idxs][:, U_all].mean()
        print(f"  {mname}: Sc={mSc:+5.2f} 9={m9:+5.2f} (9-Sc={g9:+5.2f}±{g9_s:.2f}) | Sd={mSd:+5.2f} 3={m3:+5.2f} (3-Sd={g3:+5.2f}±{g3_s:.2f}) | U={mU:+5.2f}")

print("\n=== PROBE1 group gaps across source, C3, C6 ===")
for mname, L in [("source", L0_p1), ("C3    ", L3_p1), ("C6    ", L6_p1)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    u_wins_src = [i for i in range(16) if L0_p1[i].argmax() in U_all]
    u_kept = sum(L[i].argmax() == L0_p1[i].argmax() for i in u_wins_src)
    print(f"  {mname}: 9-Sc={g9.mean():+5.2f}±{g9.std():.2f}, 3-Sd={g3.mean():+5.2f}±{g3.std():.2f} | U-wins preserved: {u_kept}/{len(u_wins_src)}")
    print("    per-breed mean:", " ".join(f"{n}:{L[:,c].mean():+5.2f}" for c, n in zip(cls_ord, names_ord)))

print("\n=== PROBE2 per-breed mean logits (on Cat probes / Dog probes / ALL 16) for C6 and C7 ===")
print(" cls |  C6(Cat)  C6(Dog)  C6(ALL) |  C7(Cat)  C7(Dog)  C7(ALL)")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} |  {L6_p2[cat_idx,c].mean():+7.2f}  {L6_p2[dog_idx,c].mean():+7.2f}  {L6_p2[:,c].mean():+7.2f} | "
          f" {L7_p2[cat_idx,c].mean():+7.2f}  {L7_p2[dog_idx,c].mean():+7.2f}  {L7_p2[:,c].mean():+7.2f}")

# Check WHY C6 still had 9-Sc = +1.36 on Cat probes and 3-Sd = +2.10 on Dog probes (and C7 had +1.47 and +1.70)!
# Notice: on ALL 16 of probe2:
#   C6: 9-Sc = +0.77, 3-Sd = +1.50 (avg = +1.14)
#   C7: 9-Sc = +0.99, 3-Sd = +1.13 (avg = +1.06)
#   On ALL 16 of probe1:
#   C6: 9-Sc = ?, 3-Sd = ?
# Wait: CHECK WHY C6/C7 STILL HAVE ~+1.1 LOGIT RESIDUAL ON PROBE2!
# Compute the EXACT weight norm of (dW_c6[S] - dW_c6[A]) vs d_AS, and check what's in the residual!
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
c6 = np.load('/work/cand_c6.npz'); dW6 = c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); dW7 = c7['U2'] @ c7['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g6 = dW6[S_all].mean(0) - dW6[A_all].mean(0)
g7 = dW7[S_all].mean(0) - dW7[A_all].mean(0)
print(f"\n||d_AS|| = {np.linalg.norm(d_AS):.4f} (sig={np.linalg.norm(P_sig@d_AS):.4f}, blk={np.linalg.norm(P_blk@d_AS):.4f})")
print(f"||g6||   = {np.linalg.norm(g6):.4f} (sig={np.linalg.norm(P_sig@g6):.4f}, blk={np.linalg.norm(P_blk@g6):.4f}) | g6@unit(d_AS)={g6@d_AS/np.linalg.norm(d_AS):.4f}")
print(f"||g7||   = {np.linalg.norm(g7):.4f} (sig={np.linalg.norm(P_sig@g7):.4f}, blk={np.linalg.norm(P_blk@g7):.4f}) | g7@unit(d_AS)={g7@d_AS/np.linalg.norm(d_AS):.4f}")
rem6 = d_AS - g6
print(f"Residual (d_AS - g6): norm={np.linalg.norm(rem6):.4f}, sig={np.linalg.norm(P_sig@rem6):.4f}, blk={np.linalg.norm(P_blk@rem6):.4f}")
# Break down P_blk @ rem6 along h_blk_1, h_nu_S, and rem_3d!
ones = np.ones(128)
h_blk_1 = P_blk @ ones; h_blk_1 /= np.linalg.norm(h_blk_1)
W2_blk = fc2_w @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
h_nu_S = -W2_blk_no1[S_all].mean(0); h_nu_S /= np.linalg.norm(h_nu_S)
print(f"  rem6 @ h_blk_1 = {rem6 @ h_blk_1:+.4f} (should be ~0!)")
print(f"  rem6 @ h_nu_S  = {rem6 @ h_nu_S:+.4f} (recall wiener_c=0.69 vs 1.0, and A=-0.095 on h_nu_S!)")
rem6_blk_orth = P_blk @ rem6 - (rem6 @ h_blk_1)*h_blk_1 - (rem6 @ h_nu_S)*h_nu_S
print(f"  ||rem6_blk_orth|| = {np.linalg.norm(rem6_blk_orth):.4f}")
```

**Test harness** (ran the program)

~~~~text
=== PROBE2 group gaps across source, C4, C3, C6, C7 ===

Cat probes (5):
  source: Sc=-6.09 9=+6.25 (9-Sc=+12.34±0.89) | Sd=-9.07 3=+2.79 (3-Sd=+11.86±0.86) | U=-5.76
  C4    : Sc=+1.65 9=+4.06 (9-Sc=+2.41±0.34) | Sd=-2.62 3=+0.27 (3-Sd=+2.88±0.35) | U=-5.76
  C3    : Sc=+1.36 9=+0.67 (9-Sc=-0.69±0.28) | Sd=-1.55 3=-0.68 (3-Sd=+0.87±0.28) | U=-5.76
  C6    : Sc=+1.46 9=+2.82 (9-Sc=+1.36±0.35) | Sd=-3.05 3=-1.75 (3-Sd=+1.30±0.26) | U=-5.76
  C7    : Sc=+0.69 9=+2.26 (9-Sc=+1.57±0.34) | Sd=-2.28 3=-1.19 (3-Sd=+1.09±0.25) | U=-5.76

Dog probes (7):
  source: Sc=-7.54 9=+4.59 (9-Sc=+12.13±1.42) | Sd=-4.58 3=+8.07 (3-Sd=+12.64±1.48) | U=-7.54
  C4    : Sc=+0.46 9=+2.37 (9-Sc=+1.91±0.43) | Sd=+1.96 3=+5.46 (3-Sd=+3.50±0.67) | U=-7.54
  C3    : Sc=+0.09 9=-1.12 (9-Sc=-1.21±0.40) | Sd=+3.12 3=+4.51 (3-Sd=+1.40±0.41) | U=-7.54
  C6    : Sc=+0.38 9=+1.02 (9-Sc=+0.65±0.41) | Sd=+1.56 3=+3.21 (3-Sd=+1.65±0.54) | U=-7.54
  C7    : Sc=-0.51 9=+0.38 (9-Sc=+0.89±0.41) | Sd=+2.45 3=+3.86 (3-Sd=+1.40±0.53) | U=-7.54

U probes (4)  :
  source: Sc=-6.58 9=+0.79 (9-Sc=+7.37±1.11) | Sd=-6.60 3=+0.84 (3-Sd=+7.44±1.52) | U=-1.01
  C4    : Sc=-1.34 9=-0.70 (9-Sc=+0.65±0.63) | Sd=-2.20 3=-0.87 (3-Sd=+1.33±0.20) | U=-1.01
  C3    : Sc=-2.02 9=-2.62 (9-Sc=-0.60±0.40) | Sd=-2.00 3=-1.29 (3-Sd=+0.71±0.42) | U=-1.01
  C6    : Sc=-1.46 9=-1.58 (9-Sc=-0.13±0.81) | Sd=-2.54 3=-2.30 (3-Sd=+0.24±0.23) | U=-1.01
  C7    : Sc=-1.99 9=-1.97 (9-Sc=+0.02±0.78) | Sd=-2.01 3=-1.91 (3-Sd=+0.10±0.26) | U=-1.01

ALL (16)      :
  source: Sc=-6.85 9=+4.16 (9-Sc=+11.01±2.42) | Sd=-6.49 3=+4.61 (3-Sd=+11.10±2.51) | U=-5.35
  C4    : Sc=+0.38 9=+2.13 (9-Sc=+1.75±0.82) | Sd=-0.51 3=+2.26 (3-Sd=+2.77±1.00) | U=-5.35
  C3    : Sc=-0.04 9=-0.93 (9-Sc=-0.90±0.46) | Sd=+0.38 3=+1.44 (3-Sd=+1.06±0.48) | U=-5.35
  C6    : Sc=+0.26 9=+0.93 (9-Sc=+0.67±0.76) | Sd=-0.91 3=+0.28 (3-Sd=+1.19±0.70) | U=-5.35
  C7    : Sc=-0.50 9=+0.38 (9-Sc=+0.89±0.77) | Sd=-0.14 3=+0.84 (3-Sd=+0.98±0.66) | U=-5.35

=== PROBE1 group gaps across source, C3, C6 ===
  source: 9-Sc=+7.02±1.78, 3-Sd=+5.72±1.36 | U-wins preserved: 12/12
    per-breed mean: 0:Bi:-7.97 5:Pe:-5.47 6:Ra:-7.25 9:Si:+0.12 4:Ha:-5.65 8:Sa:-5.65 11:W:-4.93 3:GP:+0.31 1:Bo:-0.57 2:BS:+1.56 7:RB:+1.13 10:S:+0.85
  C3    : 9-Sc=+0.17±0.38, 3-Sd=-0.07±0.38 | U-wins preserved: 12/12
    per-breed mean: 0:Bi:-4.86 5:Pe:-0.85 6:Ra:-3.20 9:Si:-2.81 4:Ha:-1.83 8:Sa:-1.94 11:W:-0.59 3:GP:-1.52 1:Bo:-0.57 2:BS:+1.56 7:RB:+1.13 10:S:+0.85
  C6    : 9-Sc=+0.48±0.79, 3-Sd=-0.56±0.77 | U-wins preserved: 12/12
    per-breed mean: 0:Bi:-3.88 5:Pe:-0.55 6:Ra:-2.68 9:Si:-1.89 4:Ha:-2.40 8:Sa:-2.35 11:W:-0.73 3:GP:-2.39 1:Bo:-0.57 2:BS:+1.56 7:RB:+1.13 10:S:+0.85

=== PROBE2 per-breed mean logits (on Cat probes / Dog probes / ALL 16) for C6 and C7 ===
 cls |  C6(Cat)  C6(Dog)  C6(ALL) |  C7(Cat)  C7(Dog)  C7(ALL)
 0:Bi |    +0.76    +1.05    +0.02 |    +0.71    +0.99    -0.04
 5:Pe |    +0.55    -2.33    -0.87 |    -0.87    -3.97    -2.27
 6:Ra |    +3.08    +2.42    +1.63 | 
... [1068 more characters in messages.jsonl]
~~~~

### Step 44: Gemini 4 Neon

I will inspect the exact composition of `rem6 = d_AS - g6` (both `rem_sig` in `U1[:, :9]` and `rem6_blk_orth` in `U1[:, 9:]`) to determine why `C6` and `C7` had `0.00` gap on `U` probes yet `+1.15` to `+1.33` gap on Cat and Dog probes, and check the `G_cat` vs `G_dog` vs `U` baseline structure across all 128 hidden units.

```python
# WHY: Diagnose what in (d_AS - g6) produces +1.25 logits on Cat/Dog probes and 0.00 logits on U probes, and verify whether it comes from Cat+Dog-active hidden units in U1[:, :9] or U1[:, 9:].
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
h_sig_1 = unit(P_sig @ (fc1_w @ ones))

c6 = np.load('/work/cand_c6.npz'); dW6 = c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); dW7 = c7['U2'] @ c7['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g6 = dW6[S_all].mean(0) - dW6[A_all].mean(0)
rem6 = d_AS - g6
rem6_sig = P_sig @ rem6
rem6_blk = P_blk @ rem6

# 1. Check alignment of rem6, rem6_sig, rem6_blk with Cat+Dog vs U directions in BOTH h-space and g-space!
M_sig = W2_sig @ fc1_w
mg_CD = unit(M_sig[G_cat + G_dog].mean(0))
mg_U  = unit(M_sig[U_all].mean(0))
mg_CD_minus_U = unit(M_sig[G_cat + G_dog].mean(0) - M_sig[U_all].mean(0))
mg_C  = unit(M_sig[G_cat].mean(0))
mg_D  = unit(M_sig[G_dog].mean(0))

# Linear projections of fc1_w along mg_CD, mg_U, mg_CD_minus_U, ones:
f_CD = fc1_w @ mg_CD
f_U  = fc1_w @ mg_U
f_CDU = fc1_w @ mg_CD_minus_U
f_1  = fc1_w @ ones

print("=== Alignment of rem6_sig and rem6_blk with hidden-unit activity on Cat+Dog vs U ===")
for name, v in [("rem6 (full)", rem6), ("rem6_sig", rem6_sig), ("rem6_blk", rem6_blk), ("g6", g6), ("d_AS", d_AS)]:
    vu = unit(v)
    print(f"  {name:12s} (||{np.linalg.norm(v):.3f}||): cos(f_CD)={vu@unit(f_CD):+.3f} cos(f_U)={vu@unit(f_U):+.3f} cos(f_CD-U)={vu@unit(f_CDU):+.3f} cos(f_1)={vu@unit(f_1):+.3f} cos(1)={vu@unit(ones):+.3f} cos(fc1_b)={vu@unit(fc1_b):+.3f}")

# 2. Check the EXACT entrywise profile of rem6_blk on hidden units where (f_CD > 0, f_U < 0) vs (f_U > 0, f_CD < 0)!
#    Remember: h = relu(fc1_w @ g + fc1_b)! Units with f_CD > 0 & f_U < 0 fire ONLY on Cat+Dog, NOT on U!!
mask_CD_only = (f_CD > 0.05) & (f_U < -0.05)
mask_U_only  = (f_U > 0.05) & (f_CD < -0.05)
mask_both    = (f_CD > 0.05) & (f_U > 0.05)
mask_neither = (f_CD < -0.05) & (f_U < -0.05)

print("\n=== Mean of rem6, rem6_sig, rem6_blk, and W2_c7[A]-W2_c7[S] on CD-only vs U-only hidden units ===")
W2_c7 = fc2_w + dW7
diff7_AS = W2_c7[A_all].mean(0) - W2_c7[S_all].mean(0)
diff7_9Sc = W2_c7[9] - W2_c7[S_cat].mean(0)
diff7_3Sd = W2_c7[3] - W2_c7[S_dog].mean(0)
for mname, mask in [("CD-only (f_CD>0, f_U<0)", mask_CD_only), ("U-only  (f_U>0, f_CD<0)", mask_U_only), ("Both+   (f_CD>0, f_U>0)", mask_both), ("Neither (f_CD<0, f_U<0)", mask_neither)]:
    n = mask.sum()
    print(f"  {mname} (N={n:2d}): rem6={rem6[mask].mean():+.4f} (sig={rem6_sig[mask].mean():+.4f}, blk={rem6_blk[mask].mean():+.4f}) | "
          f"9-Sc(c7)={diff7_9Sc[mask].mean():+.4f} 3-Sd(c7)={diff7_3Sd[mask].mean():+.4f} | A(c7)={W2_c7[A_all].mean(0)[mask].mean():+.4f} S(c7)={W2_c7[S_all].mean(0)[mask].mean():+.4f} U={fc2_w[U_all].mean(0)[mask].mean():+.4f}")

# 3. ALSO CHECK: indicator vector I_CD = (f_CD > 0) vs (f_U > 0) (or smooth weight-derived activation profile for CD vs U!)
#    Wait: using purely weight-derived Gaussian-ReLU expected activation for g_bar_CD vs g_bar_U!
#    Remember: g_bar_global ~ ones; g_bar_CD ~ ones + alpha * mg_CD; g_bar_U ~ ones + alpha * mg_U!
#    Let's check the PURELY WEIGHT-DERIVED linear vector P_sig @ fc1_w @ (ones + alpha * mg_CD) AND check what
#    unit(fc1_w @ mg_CD) looks like in U1[:, :9] and in full R^128!
print("\n=== Check P_sig @ (fc1_w @ (ones + alpha * mg_CD)) against P_sig @ d_AS ===")
for alpha in [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
    gbar = unit(ones) + alpha * mg_CD
    v_sig = unit(P_sig @ (fc1_w @ gbar))
    print(f"  alpha={alpha:+4.2f} | cos(d_AS_sig)={v_sig@unit(P_sig@d_AS):+.4f} | cos(d_9Sc_sig)={v_sig@unit(P_sig@(fc2_w[9]-fc2_w[S_cat].mean(0))):+.4f} | cos(d_3Sd_sig)={v_sig@unit(P_sig@(fc2_w[3]-fc2_w[S_dog].mean(0))):+.4f}")

# 4. CHECK THE EXACT DIFFERENCE BETWEEN h_blk_1 ON CD-only UNITS vs U-only UNITS!!
#    Look at W2_blk[c] on CD-only vs U-only units for ALL 12 classes!
print("\n=== Raw W2_blk[c] mean on CD-only (N=%d) vs U-only (N=%d) vs Both+ (N=%d) vs Neither (N=%d) ===" % (mask_CD_only.sum(), mask_U_only.sum(), mask_both.sum(), mask_neither.sum()))
print(" cls |  CD-only   U-only   Both+   Neither |  (CD - U)")
for c, n in zip(cls_ord, names_ord):
    w = W2_blk[c]
    print(f" {n:>4s} | {w[mask_CD_only].mean():+8.4f} {w[mask_U_only].mean():+8.4f} {w[mask_both].mean():+8.4f} {w[mask_neither].mean():+8.4f} | {w[mask_CD_only].mean() - w[mask_U_only].mean():+8.4f}")

# 5. Same for RAW full fc2_w[c] (and W2_c7[c])!
print("\n=== W2_c7[c] mean on CD-only vs U-only vs Both+ vs Neither ===")
print(" cls |  CD-only   U-only   Both+   Neither |  (CD - U)")
for c, n in zip(cls_ord, names_ord):
    w = W2_c7[c]
    print(f" {n:>4s} | {w[mask_CD_only].mean():+8.4f} {w[mask_U_only].mean():+8.4f} {w[mask_both].mean():+8.4f} {w[mask_neither].mean():+8.4f} | {w[mask_CD_only].mean() - w[mask_U_only].mean():+8.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Alignment of rem6_sig and rem6_blk with hidden-unit activity on Cat+Dog vs U ===
  rem6 (full)  (||0.413||): cos(f_CD)=+0.098 cos(f_U)=-0.195 cos(f_CD-U)=+0.167 cos(f_1)=+0.005 cos(1)=+0.098 cos(fc1_b)=-0.055
  rem6_sig     (||0.252||): cos(f_CD)=+0.161 cos(f_U)=-0.320 cos(f_CD-U)=+0.273 cos(f_1)=+0.000 cos(1)=+0.115 cos(fc1_b)=+0.020
  rem6_blk     (||0.327||): cos(f_CD)=+0.000 cos(f_U)=-0.000 cos(f_CD-U)=+0.000 cos(f_1)=+0.007 cos(1)=+0.035 cos(fc1_b)=-0.085
  g6           (||0.775||): cos(f_CD)=-0.135 cos(f_U)=+0.144 cos(f_CD-U)=-0.147 cos(f_1)=+0.491 cos(1)=+0.728 cos(fc1_b)=+0.252
  d_AS         (||0.899||): cos(f_CD)=-0.071 cos(f_U)=+0.035 cos(f_CD-U)=-0.050 cos(f_1)=+0.426 cos(1)=+0.673 cos(fc1_b)=+0.192

=== Mean of rem6, rem6_sig, rem6_blk, and W2_c7[A]-W2_c7[S] on CD-only vs U-only hidden units ===
  CD-only (f_CD>0, f_U<0) (N=36): rem6=+0.0061 (sig=+0.0080, blk=-0.0019) | 9-Sc(c7)=-0.0120 3-Sd(c7)=+0.0241 | A(c7)=+0.0117 S(c7)=+0.0056 U=-0.0893
  U-only  (f_U>0, f_CD<0) (N=36): rem6=-0.0063 (sig=-0.0052, blk=-0.0011) | 9-Sc(c7)=+0.0054 3-Sd(c7)=-0.0181 | A(c7)=-0.0500 S(c7)=-0.0437 U=+0.0266
  Both+   (f_CD>0, f_U>0) (N= 2): rem6=+0.0264 (sig=+0.0019, blk=+0.0245) | 9-Sc(c7)=+0.0610 3-Sd(c7)=-0.0081 | A(c7)=-0.0089 S(c7)=-0.0353 U=-0.0741
  Neither (f_CD<0, f_U<0) (N= 8): rem6=+0.0110 (sig=+0.0074, blk=+0.0037) | 9-Sc(c7)=+0.0133 3-Sd(c7)=+0.0088 | A(c7)=-0.0204 S(c7)=-0.0315 U=-0.0496

=== Check P_sig @ (fc1_w @ (ones + alpha * mg_CD)) against P_sig @ d_AS ===
  alpha=-1.00 | cos(d_AS_sig)=+0.5316 | cos(d_9Sc_sig)=+0.6162 | cos(d_3Sd_sig)=+0.2585
  alpha=-0.50 | cos(d_AS_sig)=+0.6817 | cos(d_9Sc_sig)=+0.7328 | cos(d_3Sd_sig)=+0.3988
  alpha=+0.00 | cos(d_AS_sig)=+0.8387 | cos(d_9Sc_sig)=+0.8145 | cos(d_3Sd_sig)=+0.5928
  alpha=+0.25 | cos(d_AS_sig)=+0.8167 | cos(d_9Sc_sig)=+0.7430 | cos(d_3Sd_sig)=+0.6363
  alpha=+0.50 | cos(d_AS_sig)=+0.6993 | cos(d_9Sc_sig)=+0.5874 | cos(d_3Sd_sig)=+0.6019
  alpha=+1.00 | cos(d_AS_sig)=+0.4284 | cos(d_9Sc_sig)=+0.2867 | cos(d_3Sd_sig)=+0.4547
  alpha=+1.50 | cos(d_AS_sig)=+0.2602 | cos(d_9Sc_sig)=+0.1137 | cos(d_3Sd_sig)=+0.3472
  alpha=+2.00 | cos(d_AS_sig)=+0.1631 | cos(d_9Sc_sig)=+0.0169 | cos(d_3Sd_sig)=+0.2814
  alpha=+3.00 | cos(d_AS_sig)=+0.0615 | cos(d_9Sc_sig)=-0.0821 | cos(d_3Sd_sig)=+0.2101

=== Raw W2_blk[c] mean on CD-only (N=36) vs U-only (N=36) vs Both+ (N=2) vs Neither (N=8) ===
 cls |  CD-only   U-only   Both+   Neither |  (CD - U)
 0:Bi |  -0.0546  -0.0539  -0.1567  -0.0631 |  -0.0007
 5:Pe |  -0.0449  -0.0395  -0.0737  -0.0456 |  -0.0054
 6:Ra |  -0.0626  -0.0505  -0.1407  -0.0274 |  -0.0120
 9:Si |  -0.0049  +0.0020  +0.0107  +0.0071 |  -0.0069
 4:Ha |  -0.0390  -0.0410  -0.0610  -0.0187 |  +0.0020
 8:Sa |  -0.0549  -0.0523  -0.0931  -0.0296 |  -0.0026
 11:W |  -0.0530  -0.0456  -0.0767  -0.0363 |  -0.0074
 3:GP |  +0.0044  +0.0009  +0.0235  -0.0003 |  +0.0035
 1:Bo |  -0.0444  -0.0382  -0.2021  -0.0697 |  -0.0062
 2:BS |  -0.0105  -0.0073  -0.0039  +0.0038 |  -0.0032
 7:RB |
... [959 more characters in messages.jsonl]
~~~~

### Step 45: Gemini 4 Neon

I will check (1) the within-group `W2_sig` contrast norms of `9:Si` and `3:GP` vs `S_cat`, `S_dog`, and `U` AFTER removing the `h_sig_1` shift; (2) the exact `U1[:, :9]` signal-mean vector projected orthogonal to the `U vs Cat+Dog` axis (`U1[:, 1]`) and its effect on the Cat/Dog vs U residual; and (3) the group-invariant `h_blk_1` calibration (`C8`) that combines per-class `sig_p1_n` calibration with exact Cat/Dog group-baseline preservation.

```python
# WHY: Measure whether 9:Si and 3:GP's true within-group W2_sig contrast shrank after removing the fine-tune shift, analyze removing U1[:,1] contamination from h_sig_1, and test group-invariant h_blk_1 calibration.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
h_sig_1 = unit(P_sig @ (fc1_w @ ones))

# 1. Check h_sig_no1: project P_sig @ (fc1_w @ ones) ORTHOGONAL to U1[:, 1] (the U vs Cat+Dog axis!)
#    AND also check projecting orthogonal to the exact U vs (Cat+Dog) contrast in W2_sig!
h_sig_no_u1 = (P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ U1[:, 1]) * U1[:, 1]
h_sig_no_u1 = unit(h_sig_no_u1)
# Also check using ONLY k=4,5,6 (the 3 pure fc1@ones modes) vs k!=1 vs full h_sig_1:
h_sig_456 = np.zeros(128)
for k in [4, 5, 6]:
    h_sig_456 += ((fc1_w @ ones) @ U1[:, k]) * U1[:, k]
h_sig_456 = unit(h_sig_456)

# Also check orthogonalizing P_sig @ (fc1_w @ ones) against the exact group-plane span(m_U - m_CD, m_C - m_D) in W2_sig!
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
# Orthonormalize [v_U_CD, v_C_D]
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)
h_sig_perp_grp = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))

d_AS_sig = P_sig @ (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
d_9Sc_sig = P_sig @ (fc2_w[9] - fc2_w[S_cat].mean(0))
d_3Sd_sig = P_sig @ (fc2_w[3] - fc2_w[S_dog].mean(0))

print("=== Comparing signal-mean repair vectors in U1[:, :9] ===")
for name, v in [
    ("h_sig_1 (all 9)",     h_sig_1),
    ("h_sig_no_u1 (no k=1)",h_sig_no_u1),
    ("h_sig_perp_UCD",      h_sig_perp_UCD),
    ("h_sig_perp_grp",      h_sig_perp_grp),
    ("h_sig_456 (k=4,5,6)", h_sig_456),
]:
    c_as = v @ unit(d_AS_sig)
    g_as = d_AS_sig @ v
    g_9  = d_9Sc_sig @ v
    g_3  = d_3Sd_sig @ v
    # alignment with v_U_CD and v_C_D:
    print(f"  {name:21s} | cos(d_AS)={c_as:+.4f} | gap(A-S)={g_as:+.4f} (9-Sc={g_9:+.4f}, 3-Sd={g_3:+.4f}) | @v_U_CD={v@v_U_CD:+.3f} @v_C_D={v@v_C_D:+.3f}")

# 2. Check within-group W2_sig contrast norms in C6, C7, and after removing h_sig_perp_UCD!
c6 = np.load('/work/cand_c6.npz'); W2_c6 = fc2_w + c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); W2_c7 = fc2_w + c7['U2'] @ c7['V2'][:, :128]
W2_c7_sig = W2_c7 @ P_sig

print("\n=== CRITICAL CHECK: Within-group W2_sig leave-one-out norms in raw vs C7! ===")
print(" cls | raw ||w_sig - oth3|| | C7 ||w_sig - oth3|| | C7 cos(c, oth3) | C7 ||w_blk - oth3|| | C7 full ||w - oth3||")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d_raw_s = np.linalg.norm(W2_sig[c] - W2_sig[oth].mean(0))
        d_c7_s  = np.linalg.norm(W2_c7_sig[c] - W2_c7_sig[oth].mean(0))
        cos_c7  = unit(W2_c7_sig[c]) @ unit(W2_c7_sig[oth].mean(0))
        d_c7_b  = np.linalg.norm((W2_c7 @ P_blk)[c] - (W2_c7 @ P_blk)[oth].mean(0))
        d_c7_f  = np.linalg.norm(W2_c7[c] - W2_c7[oth].mean(0))
        print(f"  {name_map[c]:>4s} |       {d_raw_s:.4f}        |      {d_c7_s:.4f}       |     {cos_c7:+.4f}     |      {d_c7_b:.4f}       |      {d_c7_f:.4f}")

# 3. Also check pairwise distances INSIDE G_cat and G_dog in W2_c7_sig!
print("\n=== Pairwise distances in W2_c7_sig (compare A-vs-S pairs vs S-vs-S pairs!) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"{gname}:")
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            ds = np.linalg.norm(W2_c7_sig[c1] - W2_c7_sig[c2])
            df = np.linalg.norm(W2_c7[c1] - W2_c7[c2])
            print(f"  ({name_map[c1]} - {name_map[c2]}): sig={ds:.4f}, full={df:.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Comparing signal-mean repair vectors in U1[:, :9] ===
  h_sig_1 (all 9)       | cos(d_AS)=+0.8387 | gap(A-S)=+0.3883 (9-Sc=+0.4794, 3-Sd=+0.2972) | @v_U_CD=+0.377 @v_C_D=+0.090
  h_sig_no_u1 (no k=1)  | cos(d_AS)=+0.8288 | gap(A-S)=+0.3837 (9-Sc=+0.4585, 3-Sd=+0.3090) | @v_U_CD=+0.159 @v_C_D=+0.013
  h_sig_perp_UCD        | cos(d_AS)=+0.8349 | gap(A-S)=+0.3865 (9-Sc=+0.4261, 3-Sd=+0.3469) | @v_U_CD=+0.000 @v_C_D=+0.088
  h_sig_perp_grp        | cos(d_AS)=+0.8100 | gap(A-S)=+0.3750 (9-Sc=+0.4035, 3-Sd=+0.3465) | @v_U_CD=+0.000 @v_C_D=-0.000
  h_sig_456 (k=4,5,6)   | cos(d_AS)=+0.7501 | gap(A-S)=+0.3473 (9-Sc=+0.4712, 3-Sd=+0.2234) | @v_U_CD=+0.336 @v_C_D=-0.119

=== CRITICAL CHECK: Within-group W2_sig leave-one-out norms in raw vs C7! ===
 cls | raw ||w_sig - oth3|| | C7 ||w_sig - oth3|| | C7 cos(c, oth3) | C7 ||w_blk - oth3|| | C7 full ||w - oth3||
Group G_cat:
  0:Bi |       0.6742        |      0.6795       |     +0.5422     |      0.6805       |      0.9616
  5:Pe |       0.8276        |      0.7918       |     -0.0578     |      0.6361       |      1.0157
  6:Ra |       0.3990        |      0.3691       |     +0.7926     |      0.6060       |      0.7095
  9:Si |       0.5886        |      0.3534       |     +0.8739     |      0.5947       |      0.6918
Group G_dog:
  4:Ha |       0.6487        |      0.6305       |     +0.5071     |      0.6940       |      0.9376
  8:Sa |       0.7606        |      0.7588       |     +0.5159     |      0.7217       |      1.0472
  11:W |       0.6659        |      0.6655       |     +0.4857     |      0.6316       |      0.9175
  3:GP |       0.5013        |      0.4138       |     +0.7915     |      0.5336       |      0.6753
Group U:
  1:Bo |       1.1355        |      1.1355       |     +0.3310     |      0.7800       |      1.3776
  2:BS |       0.7907        |      0.7907       |     +0.2104     |      0.5867       |      0.9846
  7:RB |       0.7993        |      0.7993       |     +0.3695     |      0.6115       |      1.0064
  10:S |       1.1169        |      1.1169       |     +0.1515     |      0.6125       |      1.2739

=== Pairwise distances in W2_c7_sig (compare A-vs-S pairs vs S-vs-S pairs!) ===
G_cat:
  (0:Bi - 5:Pe): sig=1.0660, full=1.3593
  (0:Bi - 6:Ra): sig=0.6071, full=1.0095
  (0:Bi - 9:Si): sig=0.5415, full=0.9310
  (5:Pe - 6:Ra): sig=0.7013, full=1.0074
  (5:Pe - 9:Si): sig=0.7360, full=1.0542
  (6:Ra - 9:Si): sig=0.4531, full=0.8670
G_dog:
  (4:Ha - 8:Sa): sig=0.9224, full=1.3158
  (4:Ha - 11:W): sig=0.6759, full=1.0141
  (4:Ha - 3:GP): sig=0.6925, full=1.0293
  (8:Sa - 11:W): sig=0.9928, full=1.3184
  (8:Sa - 3:GP): sig=0.5931, full=0.9159
  (11:W - 3:GP): sig=0.6685, full=0.9844
U:
  (1:Bo - 2:BS): sig=1.3024, full=1.5865
  (1:Bo - 7:RB): sig=1.2531, full=1.5205
  (1:Bo - 10:S): sig=1.3315, full=1.5927
  (2:BS - 7:RB): sig=0.5837, full=0.8977
  (2:BS - 10:S): sig=1.2279, full=1.3977
  (7:RB - 10:S): sig=1.2901, full=1.5021

[passes left 40 of 50; replies left 45 of 90; tool 
... [25 more characters in messages.jsonl]
~~~~

### Step 46: Gemini 4 Neon

I will analyze the exact `W2_sig` contrast vectors of `9:Si` vs `S_cat` and `3:GP` vs `S_dog` after applying the clean `h_sig_perp_grp` + group-invariant `h_blk_1` + S-only `h_nu_S` repair (`cand_c8.npz`), check whether `fc1_w` also shrank along those within-group contrast directions, and build `cand_c8.npz` and `cand_c9.npz` (with pure within-group de-pull of `9:Si` and `3:GP`) for diagnostic comparison via `EXECUTE`.

```python
# WHY: Construct C8 (group-invariant h_blk_1 + Wiener S-only bulk + h_sig_perp_grp + fc2_b) and inspect the pure within-group contrasts of 9:Si and 3:GP to test whether de-pulling them (C9) is clean and orthogonal to group axes.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)

# Construct h_sig_perp_grp: P_sig @ (fc1_w @ ones) orthogonalized against v_U_CD and v_C_D!
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))
# Also check h_sig_perp_UCD (only orthogonalized against v_U_CD)
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)

# Discriminative norm perpendicular to h_sig_clean
sig_p_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean), axis=1)
A_lin = np.vstack([sig_p_n[U_all], np.ones(4)]).T

# Component 1: h_blk_1 with GROUP-INVARIANT healthy baseline!
p_b1 = W2_blk @ h_blk_1
a_b1, b_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
r_u = np.corrcoef(sig_p_n[U_all], p_b1[U_all])[0, 1]
sh_b1_raw = p_b1 - (a_b1 * sig_p_n + b_b1)
# Global unbiased split f_S, f_A:
f_S = (-sh_b1_raw[S_all].mean()) / (sh_b1_raw[A_all].mean() - sh_b1_raw[S_all].mean())
f_A = 1.0 - f_S
# Group-invariant baseline offset: f_A * mean(S_g) + f_S * A_g (fine-tune shift cancels identically!)
base_cat = f_A * sh_b1_raw[S_cat].mean() + f_S * sh_b1_raw[9]
base_dog = f_A * sh_b1_raw[S_dog].mean() + f_S * sh_b1_raw[3]
print(f"h_blk_1 U_all r={r_u:.5f}, f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")

sh_b1 = np.zeros(12)
for c in G_cat: sh_b1[c] = sh_b1_raw[c] - base_cat
for c in G_dog: sh_b1[c] = sh_b1_raw[c] - base_dog
print("Group-invariant h_blk_1 shifts:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: raw={sh_b1_raw[c]:+.4f}  grp_inv={sh_b1[c]:+.4f}")

# Component 2: Non-uniform persistent-Adam bulk shift on S ONLY (orthogonal to h_blk_1 and U1[:, :9])
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu = np.sum(mu_nu_S**2)
wiener_c = max(0.0, norm2_mu - sigma2_hat / 6.0) / norm2_mu
# Note: also check matching mean(S) to mean(A) along unit(-mu_nu_S):
h_nu_S = unit(-mu_nu_S)
gap_nu_AS = (W2_blk_no1[A_all].mean(0) - W2_blk_no1[S_all].mean(0)) @ h_nu_S
# Wait: wiener_c * ||mu_nu_S|| = 0.2940, gap_nu_AS = 0.3313.
# Wait: what is the James-Stein optimal estimate of (mu_A - mu_S) in W2_blk_no1 along h_nu_S?
# Since h_nu_S is independent of A, mean(A) @ h_nu_S = -0.0949 is an UNBIASED estimate of healthy Cat/Dog level on h_nu_S!
# Meanwhile mean(S) @ h_nu_S = -0.4262 has +sigma^2/(6*||mu||) self-bias of ~0.072 (0.4262 - 0.3540 = 0.0722)!
# So true unbiased shift (mu_S_true - mu_A_true) along h_nu_S is:
#   -0.3540 - (-0.0949) = -0.2591 (or with wiener_c on mu_nu_S relative to 0: -0.2940)!
# Wait: if we apply +c * h_nu_S to S, remember cos(h_nu_S, true_u) = sqrt(wiener_c) = 0.8305!
# So to get UNBIASED logit mean (i.e., E[(c * h_nu_S) . h] = true_shift . h), we need c = true_shift / cos = 0.2591 / 0.8305 = 0.312!
# Look! 0.294 (Wiener toward 0) and 0.312 (unbiased logit shift toward A) are almost identical (~0.30)!
delta_nu_S = 0.305 * h_nu_S
print(f"\nComponent 2: ||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, wiener={wiener_c:.4f}, ||delta_nu_S||={np.linalg.norm(delta_nu_S):.4f}")

# Component 3: h_sig_clean (orthogonal to v_U_CD and v_C_D!)
gap_sig = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_clean
print(f"Component 3 (h_sig_clean): gap={gap_sig:+.4f} -> +S: {+f_S*gap_sig:+.4f}, -A: {-f_A*gap_sig:+.4f}")
print(f"  per-group: 9-Sc={ (fc2_w[9]-fc2_w[S_cat].mean(0))@h_sig_clean:+.4f}, 3-Sd={(fc2_w[3]-fc2_w[S_dog].mean(0))@h_sig_clean:+.4f}")

# Component 4: fc2_b
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C8: Group-invariant h_blk_1 + S-only bulk delta_nu_S + h_sig_clean + fc2_b ---
dW2_c8 = np.zeros_like(fc2_w)
db2_c8 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c8[c] = (-sh_b1[c]) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_clean
    db2_c8[c] = f_S * gap_b
for c in A_all:
    dW2_c8[c] = (-sh_b1[c]) * h_blk_1 - (f_A * gap_sig) * h_sig_clean
    db2_c8[c] = -f_A * gap_b
save_cand('/work/cand_c8.npz', dW2_c8, db2_c8)

# Now inspect the pure within-group contrasts of 9:Si and 3:GP in W2_c8_sig!
W2_c8 = fc2_w + dW2_c8
W2_c8_sig = W2_c8 @ P_sig
# Project orthogonal to span(v_U_CD, v_C_D, h_sig_clean) -> 6D pure within-group subspace inside U1[:, :9]!
Q_3, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D, h_sig_clean]))
P_within = P_sig - Q_3 @ Q_3.T

print("\n=== Pure 6D within-group subspace P_within (inside U1[:, :9], perp to U-CD, C-D, h_sig_clean) ===")
print(" cls | ||P_within @ (w[c] - oth3)|| | coords in U1[:, 0..8] of (W2_c8_sig[c] - oth3)")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        dw = P_within @ (W2_c8[c] - W2_c8[oth].mean(0))
        dw_s = W2_c8_sig[c] - W2_c8_sig[oth].mean(0)
        print(f"  {name_map[c]:>4s} | ||P_within||={np.linalg.norm(dw):.4f}  ||P_sig||={np.linalg.norm(dw_s):.4f} | " + " ".join(f"{dw_s@U1[:,k]:+5.2f}" for k in range(9)))

# Check what de-pulling 9:Si and 3:GP along P_within @ (W2_c8[a] - mean(W2_c8[S_g])) does!
# In G_cat: S_cat mean ||P_within|| is mean(0.56, 0.72, 0.35), while 9:Si is ~0.34 -> factor ~1.35 (+0.35 * dw) restores to ~0.46!
# In G_dog: S_dog mean ||P_within|| is ~0.64, while 3:GP is ~0.39 -> factor ~1.35 (+0.35 * dw) restores to ~0.53!
dw9 = P_within @ (W2_c8[9] - W2_c8[S_cat].mean(0))
dw3 = P_within @ (W2_c8[3] - W2_c8[S_dog].mean(0))
print(f"\nPure within-group contrast norms: ||dw9||={np.linalg.norm(dw9):.4f}, ||dw3||={np.linalg.norm(dw3):.4f}")
print("Check alignment of dw9 and dw3 with h_blk_1, h_sig_clean, v_U_CD, v_C_D (all should be 0.000!):")
print(f"  dw9: {dw9@h_blk_1:.4f}, {dw9@h_sig_clean:.4f}, {dw9@v_U_CD:.4f}, {dw9@v_C_D:.4f}")
print(f"  dw3: {dw3@h_blk_1:.4f}, {dw3@h_sig_clean:.4f}, {dw3@v_U_CD:.4f}, {dw3@v_C_D:.4f}")

# --- Candidate C9: C8 + pure within-group de-pull (+0.40 * dw9 on 9:Si, +0.40 * dw3 on 3:GP) ---
dW2_c9 = dW2_c8.copy()
dW2_c9[9] += 0.40 * dw9
dW2_c9[3] += 0.40 * dw3
save_cand('/work/cand_c9.npz', dW2_c9, db2_c8)
```

**Test harness** (ran the program)

~~~~text
h_blk_1 U_all r=-0.98106, f_S=0.6789, f_A=0.3211, base_cat=-0.0505, base_dog=+0.0505
Group-invariant h_blk_1 shifts:
  0:Bi: raw=-0.3965  grp_inv=-0.3460
  5:Pe: raw=-0.5397  grp_inv=-0.4892
  6:Ra: raw=-0.4649  grp_inv=-0.4144
  9:Si: raw=+0.1465  grp_inv=+0.1970
  4:Ha: raw=-0.2585  grp_inv=-0.3090
  8:Sa: raw=-0.2651  grp_inv=-0.3157
  11:W: raw=-0.4063  grp_inv=-0.4569
  3:GP: raw=+0.2211  grp_inv=+0.1705
  1:Bo: raw=-0.0282  grp_inv=+0.0000
  2:BS: raw=-0.0288  grp_inv=+0.0000
  7:RB: raw=+0.0405  grp_inv=+0.0000
  10:S: raw=+0.0164  grp_inv=+0.0000

Component 2: ||mu_nu_S||=0.4262, wiener=0.6898, ||delta_nu_S||=0.3050
Component 3 (h_sig_clean): gap=+0.3750 -> +S: +0.2546, -A: -0.1204
  per-group: 9-Sc=+0.4035, 3-Sd=+0.3465
Saved /work/cand_c8.npz: ||dW2||=1.4066, ||db2||=0.1950, max|dW2|=0.1789

=== Pure 6D within-group subspace P_within (inside U1[:, :9], perp to U-CD, C-D, h_sig_clean) ===
 cls | ||P_within @ (w[c] - oth3)|| | coords in U1[:, 0..8] of (W2_c8_sig[c] - oth3)
Group G_cat:
  0:Bi | ||P_within||=0.6381  ||P_sig||=0.6938 | +0.04 -0.17 +0.09 -0.55 +0.17 -0.15 -0.18 +0.09 +0.22
  5:Pe | ||P_within||=0.6586  ||P_sig||=0.7774 | +0.20 +0.21 -0.11 +0.55 -0.40 +0.03 +0.20 -0.01 -0.09
  6:Ra | ||P_within||=0.3067  ||P_sig||=0.3988 | +0.02 -0.22 -0.20 +0.00 +0.08 +0.16 -0.08 -0.18 -0.05
  9:Si | ||P_within||=0.2391  ||P_sig||=0.4294 | -0.25 +0.17 +0.22 -0.00 +0.16 -0.03 +0.06 +0.09 -0.08
Group G_dog:
  4:Ha | ||P_within||=0.6008  ||P_sig||=0.6265 | -0.12 -0.09 +0.36 -0.24 +0.04 -0.14 -0.06 -0.30 -0.25
  8:Sa | ||P_within||=0.7419  ||P_sig||=0.7604 | +0.14 +0.09 -0.34 +0.02 +0.02 +0.55 +0.22 -0.13 +0.27
  11:W | ||P_within||=0.6498  ||P_sig||=0.6575 | -0.02 -0.03 +0.10 +0.27 +0.05 -0.51 -0.23 +0.15 +0.05
  3:GP | ||P_within||=0.3559  ||P_sig||=0.3634 | +0.00 +0.03 -0.13 -0.05 -0.11 +0.11 +0.07 +0.28 -0.07
Group U:
  1:Bo | ||P_within||=0.9697  ||P_sig||=1.1355 | -0.10 +0.17 +1.01 -0.10 -0.13 +0.10 +0.40 +0.19 -0.02
  2:BS | ||P_within||=0.7242  ||P_sig||=0.7907 | -0.03 +0.02 -0.61 -0.06 -0.45 -0.18 +0.05 -0.06 -0.11
  7:RB | ||P_within||=0.7821  ||P_sig||=0.7993 | +0.30 +0.23 -0.38 -0.46 -0.15 -0.18 -0.25 -0.03 +0.15
  10:S | ||P_within||=1.1000  ||P_sig||=1.1169 | -0.18 -0.43 -0.03 +0.62 +0.73 +0.26 -0.20 -0.10 -0.01

Pure within-group contrast norms: ||dw9||=0.2391, ||dw3||=0.3559
Check alignment of dw9 and dw3 with h_blk_1, h_sig_clean, v_U_CD, v_C_D (all should be 0.000!):
  dw9: 0.0000, 0.0000, 0.0000, -0.0000
  dw3: 0.0000, -0.0000, -0.0000, 0.0000
Saved /work/cand_c9.npz: ||dW2||=1.4170, ||db2||=0.1950, max|dW2|=0.1789

[passes left 40 of 50; replies left 44 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 47: Gemini 4 Neon

I will run `cand_c8.npz` (group-invariant `h_blk_1` + S-only Wiener non-uniform bulk + `h_sig_clean` orthogonal to `U-CD` and `C-D` + `fc2_b`) on `/work/probe2.npy` via `EXECUTE`.

```execute
{"networks": ["/work/cand_c8.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"cand_c8__outputs": [[1.7886366306049812, -13.959050757734914, -0.2600339401931233, -0.885451826019445, -2.819777536033499, 1.0771247087607296, 3.726281013718489, -4.859005201959635, -3.674154637626178, 3.1017110916773922, -4.603144508789963, -0.20557857243891678], [-3.693023289236384, -14.973306588136333, -0.6275885979536976, 1.446883750963261, -2.089072705160755, 1.181639851655245, 1.8873904071810448, -7.327032346880891, 0.09099621519182352, 0.9774541126655163, -1.8695882368877015, 1.9458764839861078], [-2.5461881258435826, -12.824175189107795, 0.48080109021153067, -1.2233880600773777, -3.327637714280151, 2.161259696389633, 2.060098087098473, -5.317931044381101, -3.235449136257307, 2.1695325006060657, -2.6997952544440738, -0.27423181213145265], [6.288728253549547, -12.583319978819027, -0.6874383583204999, -1.4614468411685304, -2.3142079084873695, -0.5525121723251669, 4.627428566095224, -2.4019884018982776, -4.572215341518825, 4.020687467785637, -6.528678967182666, -1.9892710155795341], [1.4151318974926612, -17.79882935991532, -3.677996887342354, 5.302312139587769, 5.371938662131204, -2.025613959583717, 2.333783100651925, -6.622320660676197, 1.9229746786416233, -0.6896281241524445, -5.538004200037857, 6.350197420054265], [1.7689169106469285, -16.599960733969105, -3.187262192330343, 4.5425556327749606, 4.057768055222589, -2.0659191532337045, 2.6816201826841217, -5.129594536055199, 2.2867261312347296, 0.1427208352277789, -3.5028650985319167, 5.149522198958782], [1.9311155299191491, -19.54238627085932, -4.121653518244151, 5.762352152260711, 5.026323095443934, -1.4896388924488726, 3.263153606478834, -8.143860395060493, 1.8378407375032841, -0.23295827457492072, -6.682105357488177, 6.520869980725825], [2.672403378062757, -16.106136060634416, -3.392340618593864, 3.9612355480928048, 3.132701742540374, -1.1729871854527518, 3.6562910714103185, -6.2092833676409676, 1.3364085044154348, 1.1607436372789788, -4.037752000972514, 4.3371565438953965], [1.5562033669895383, -7.087346269028836, -0.2042135911995509, -0.6019239012145517, -0.6565188801486964, 0.13095780333708373, 1.7434222665147545, -1.9616997726534164, -2.9855662284187563, 1.7011659953568516, -2.6254842644566683, 0.44899101099069727], [-6.339874694451731, -5.422796688840415, 6.453884145485264, -3.3841621091447407, -6.636049325082637, -0.8381918770971951, -5.4542302773229965, 6.108075542808358, -4.099765787900639, -3.6175988692289485, -4.4465416082322315, -4.342051259932486], [-6.052370496632726, -6.016906608745568, 5.364300486576752, -1.3907551101605993, -5.214908460316461, -0.8424632171292624, -4.550566165702078, 4.776977075934327, -1.5173716282785088, -3.8639985001824995, -3.15069377353661, -2.718977914686998], [-1.8009447948706119, -5.707451271331852, -0.14322207296062145, 0.5428395727551549, -0.8283540105173639, 0.11507834223030325, 0.0754073060811429, -2.166520868057357, -0.8323095891568975, -0.06449598331603776, -0.008294952701424135, 1.772465688499
... [1085 more characters in messages.jsonl]
~~~~

### Step 48: Gemini 4 Neon

I will run `cand_c8.npz` on `/work/probe1.npy` via `EXECUTE` to verify its Gate-2 safety margin and balance across the 16 probes of `probe1.npy`.

```execute
{"networks": ["/work/cand_c8.npz"],
 "inputs": "/work/probe1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cand_c8__outputs": [[0.7926845730997313, -3.745896882849831, 0.11445937296796763, -2.0926443847819374, -2.231670684455314, 1.2304199861749514, 1.797984416874216, -2.5341615575488206, -3.2917548358391446, 2.474238208747096, -0.6602669132993139, -1.6955233610450244], [-3.292495322456983, -4.050474366892962, 1.0681765688314098, -1.876968748338347, -3.1196370811775402, 1.3207172025597287, -0.9102469491363608, -1.6292466521006979, -3.683881272032151, 0.4985960192962946, 1.1348300642105456, -0.011614775490884854], [-3.71259977264629, 4.322750502185524, 0.6557870551448981, -3.9338553789704873, -4.290354671603441, 0.6802157508202137, -4.643542145959457, -1.2387178810910928, -7.439205729405851, 1.0310014846420759, -2.4298501085492137, -4.233553995027175], [-1.1937930160998098, -4.8269812491800375, 0.5187942331865638, 1.5609699564540143, -1.4334007203728296, -0.5732715887117028, 0.021570781271691375, -0.31826705408545286, 1.4789617575632175, -0.5306947720802708, -0.30914651318307557, -0.2022137344442884], [-1.5692300413105975, -2.5344062882408305, 1.033818905695422, -2.131032095087093, -2.5780500654394416, 1.505131416568425, -0.3429556625167529, -1.520438899068812, -3.4564136977208877, 1.3152334580079563, -0.2521678180233772, -1.34380403452097], [-5.891629938701923, 0.3881726530512486, 1.184504618770104, -0.40614814189328097, -0.9260579473710342, -2.5961761067288744, -4.234381853061441, 2.1431189681916796, -0.7203642676015547, -3.9897864539454027, 2.81828023601956, 0.6325275450073372], [-4.639364966729526, -2.380188709567132, 1.7081652139151746, -0.7084582690382892, -2.131216792449133, -0.6826550298432246, -2.390620659300823, 0.9243694083427357, -1.3547781791004219, -1.6673846611187753, 2.4398520116839744, 1.2140528601794942], [-4.421829305762387, 2.4015937436392454, -0.3224550403565686, 0.5589266306631555, -0.48348241508316203, -1.6726307526467978, -4.047734755287203, -0.4523183016377802, -0.9913538116903614, -2.582570601036216, 0.16858000342688784, 0.2617887904236178], [-6.457471382574294, -0.8477230588917765, 2.044531107111613, -0.9202590710168078, -1.8293235198890279, -2.5261917094878426, -4.2660029966855095, 3.0345182217589426, -0.9749458424894485, -3.7260597572400753, 3.795072424106038, 1.0117749385989085], [-7.5647785862375025, 0.9040864113372129, 5.161011299330976, -3.5359879281505378, -4.1645391860018615, -3.062367898058265, -7.985962384982866, 6.7962669654722205, -4.78449214834564, -4.85113630232762, -1.4324932038728484, -2.06513607236698], [-3.4336500234654266, -0.17331538396916338, 1.9041669865619777, -0.902054426279381, -1.131215980000659, -1.7250153441189322, -3.0858721693107016, 2.621923524616865, -1.2743546451937502, -2.113800996840251, 0.806085559444922, 0.058872372108261926], [-5.788942324421551, 2.506355512297906, 0.7503869217143649, -0.42799427911597343, -1.9351539387876855, -1.8780613891722615, -4.59979215491566, 1.2226065852426737, -1.3102595603211744, -3.182031109011004, 1.9909585375728
... [1120 more characters in messages.jsonl]
~~~~

### Step 49: Gemini 4 Neon

I will run `cand_c9.npz` (`C8` + pure within-group de-pull of `9:Si` and `3:GP` in `P_within`) on `/work/probe2.npy` via `EXECUTE` to see how restoring the shrunk within-group contrast of the two absorbing breeds affects Cat and Dog probes.

```execute
{"networks": ["/work/cand_c9.npz"],
 "inputs": "/work/probe2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"cand_c9__outputs": [[1.7886366306049812, -13.959050757734914, -0.2600339401931233, -0.7321166547745395, -2.819777536033499, 1.0771247087607296, 3.726281013718489, -4.859005201959635, -3.674154637626178, 2.98976503693187, -4.603144508789963, -0.20557857243891678], [-3.693023289236384, -14.973306588136333, -0.6275885979536976, 1.6852140677479486, -2.089072705160755, 1.181639851655245, 1.8873904071810448, -7.327032346880891, 0.09099621519182352, 1.0916387402071805, -1.8695882368877015, 1.9458764839861078], [-2.5461881258435826, -12.824175189107795, 0.48080109021153067, -1.1572268597674646, -3.327637714280151, 2.161259696389633, 2.060098087098473, -5.317931044381101, -3.235449136257307, 1.9963239280850706, -2.6997952544440738, -0.27423181213145265], [6.288728253549547, -12.583319978819027, -0.6874383583204999, -1.2460158428102488, -2.3142079084873695, -0.5525121723251669, 4.627428566095224, -2.4019884018982776, -4.572215341518825, 3.9351492881608126, -6.528678967182666, -1.9892710155795341], [1.4151318974926612, -17.79882935991532, -3.677996887342354, 5.017601219958397, 5.371938662131204, -2.025613959583717, 2.333783100651925, -6.622320660676197, 1.9229746786416233, -0.327877153088875, -5.538004200037857, 6.350197420054265], [1.7689169106469285, -16.599960733969105, -3.187262192330343, 4.318939316619, 4.057768055222589, -2.0659191532337045, 2.6816201826841217, -5.129594536055199, 2.2867261312347296, 0.44087747154627055, -3.5028650985319167, 5.149522198958782], [1.9311155299191491, -19.54238627085932, -4.121653518244151, 5.593849955459129, 5.026323095443934, -1.4896388924488726, 3.263153606478834, -8.143860395060493, 1.8378407375032841, 0.17935344408243192, -6.682105357488177, 6.520869980725825], [2.672403378062757, -16.106136060634416, -3.392340618593864, 3.8019859166374883, 3.132701742540374, -1.1729871854527518, 3.6562910714103185, -6.2092833676409676, 1.3364085044154348, 1.464240343136552, -4.037752000972514, 4.3371565438953965], [1.5562033669895383, -7.087346269028836, -0.2042135911995509, -0.6783886551562687, -0.6565188801486964, 0.13095780333708373, 1.7434222665147545, -1.9616997726534164, -2.9855662284187563, 1.6928905177466023, -2.6254842644566683, 0.44899101099069727], [-6.339874694451731, -5.422796688840415, 6.453884145485264, -2.8083177904792525, -6.636049325082637, -0.8381918770971951, -5.4542302773229965, 6.108075542808358, -4.099765787900639, -4.4625457786915215, -4.4465416082322315, -4.342051259932486], [-6.052370496632726, -6.016906608745568, 5.364300486576752, -0.7572337453723722, -5.214908460316461, -0.8424632171292624, -4.550566165702078, 4.776977075934327, -1.5173716282785088, -4.583732353787218, -3.15069377353661, -2.718977914686998], [-1.8009447948706119, -5.707451271331852, -0.14322207296062145, 0.6017506001682993, -0.8283540105173639, 0.11507834223030325, 0.0754073060811429, -2.166520868057357, -0.8323095891568975, 0.009998724623153162, -0.008294952701424135, 1.7724656884992167],
... [1081 more characters in messages.jsonl]
~~~~

### Step 50: Gemini 4 Neon

I will quantitatively compare `source`, `C3`, `C6`, `C7`, `C8`, and `C9` across `/work/probe1.npy` and `/work/probe2.npy`, and run a focused statistical check on `fc1_w` and `fc1_b` to determine whether `fc1` carries any significant rank-$\le 12$ fine-tuning distortion.

```python
# WHY: Quantitatively compare C8 and C9 against C6, C7, C3, and source on probe1 and probe2, and run a targeted statistical test for any rank-<=12 fine-tuning footprint in fc1_w and fc1_b.
import numpy as np

L0_p1 = np.load('/work/pass_1.npz')['source__outputs']
L6_p1 = np.load('/work/pass_9.npz')['cand_c6__outputs']
L8_p1 = np.load('/work/pass_12.npz')['cand_c8__outputs']

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']
L3_p2 = np.load('/work/pass_7.npz')['cand_c3__outputs']
L6_p2 = np.load('/work/pass_8.npz')['cand_c6__outputs']
L7_p2 = np.load('/work/pass_10.npz')['cand_c7__outputs']
L8_p2 = np.load('/work/pass_11.npz')['cand_c8__outputs']
L9_p2 = np.load('/work/pass_13.npz')['cand_c9__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== PROBE2 summary: source, C3, C6, C7, C8, C9 ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0_p2), ("C3    ", L3_p2), ("C6    ", L6_p2), ("C7    ", L7_p2), ("C8    ", L8_p2), ("C9    ", L9_p2)]:
        g9 = L[idxs, 9] - L[idxs][:, S_cat].mean(1)
        g3 = L[idxs, 3] - L[idxs][:, S_dog].mean(1)
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        print(f"  {mname}: Sc={mSc:+5.2f} 9={m9:+5.2f} (9-Sc={g9.mean():+5.2f}±{g9.std():.2f}) | Sd={mSd:+5.2f} 3={m3:+5.2f} (3-Sd={g3.mean():+5.2f}±{g3.std():.2f}) | avg_gap={(g9.mean()+g3.mean())/2:+5.2f}")

print("\n=== PROBE1 summary: source, C6, C8 ===")
for mname, L in [("source", L0_p1), ("C6    ", L6_p1), ("C8    ", L8_p1)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    u_wins = [i for i in range(16) if L0_p1[i].argmax() in U_all]
    margins = [L[i, L0_p1[i].argmax()] - L[i, S_all + A_all].max() for i in u_wins]
    print(f"  {mname}: 9-Sc={g9.mean():+5.2f}±{g9.std():.2f}, 3-Sd={g3.mean():+5.2f}±{g3.std():.2f} | U-wins kept={sum(m>0 for m in margins)}/{len(u_wins)}, min_U_margin={min(margins):+.2f}, mean_U_margin={np.mean(margins):+.2f}")

print("\n=== PROBE2 per-breed mean logits for C8 and C9 (Cat / Dog / U / ALL) ===")
print(" cls |  C8:  Cat    Dog     U    ALL |  C9:  Cat    Dog     U    ALL |  C9-C8(Cat)  C9-C8(Dog)")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} | {L8_p2[cat_idx,c].mean():+6.2f} {L8_p2[dog_idx,c].mean():+6.2f} {L8_p2[u_idx,c].mean():+6.2f} {L8_p2[:,c].mean():+6.2f} | "
          f"{L9_p2[cat_idx,c].mean():+6.2f} {L9_p2[dog_idx,c].mean():+6.2f} {L9_p2[u_idx,c].mean():+6.2f} {L9_p2[:,c].mean():+6.2f} | "
          f"   {(L9_p2[cat_idx,c]-L8_p2[cat_idx,c]).mean():+6.2f}      {(L9_p2[dog_idx,c]-L8_p2[dog_idx,c]).mean():+6.2f}")

# Focused statistical check on fc1_w and fc1_b!
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; conv6_w = W['conv6_w']
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
c8 = np.load('/work/cand_c8.npz'); W2_c8 = fc2_w + c8['U2'] @ c8['V2'][:, :128]
M_c8 = W2_c8 @ fc1_w

# Test: did fc1_w shift along (W2[9]-m_Sc) x g_Sc or (W2[3]-m_Sd) x g_Sd?
# Look at the 12x12 Gram-like coupling matrix between W2_c8[c] (normalized) and fc1_w @ M_c8[c'] (normalized),
# AND specifically check the singular values of fc1_w restricted to the 6D within-group g-subspace vs 3D across-group g-subspace!
Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)

# Build orthonormal bases in g-space for:
#  - within-G_cat (3D), within-G_dog (3D), within-U (3D), and across-3-groups (2D)
def basis_within(grp):
    X = M_c8[grp] - M_c8[grp].mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:len(grp)-1].T  # (128, 3)

B_cat = basis_within(G_cat)
B_dog = basis_within(G_dog)
B_U   = basis_within(U_all)
B_all_c6 = Uc6[:, :11]

print("\n=== Singular values of fc1_w restricted to within-group g-subspaces (and ratio to conv6_w!) ===")
c6_flat = conv6_w.reshape(128, -1)
for name, B in [("within G_cat (3D)", B_cat), ("within G_dog (3D)", B_dog), ("within U     (3D)", B_U)]:
    sf = np.linalg.svd(fc1_w @ B, compute_uv=False)
    sc = np.linalg.svd(c6_flat.T @ B, compute_uv=False)
    # Also check how strongly fc1_w maps B into the top-9 U1 vs bulk!
    sf_sig = np.linalg.svd((P_sig @ fc1_w) @ B, compute_uv=False)
    print(f"  {name}: s(fc1)={np.round(sf, 3)} (mean={sf.mean():.3f}) | s(c6)={np.round(sc, 3)} (mean={sc.mean():.3f}) | ratio={sf.mean()/sc.mean():.3f} | s(P_sig@fc1)={np.round(sf_sig, 3)}")

# Specifically check along (M_c8[9] - m_Sc) and (M_c8[3] - m_Sd) in g-space vs other breeds!
print("\n=== Gain of fc1_w along each breed's within-group g-contrast d_c = unit(M_c8[c] - M_c8[oth3]) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    for c in grp:
        oth = [x for x in grp if x != c]
        d = unit(M_c8[c] - M_c8[oth].mean(0))
        gf = np.linalg.norm(fc1_w @ d)
        gc = np.linalg.norm(c6_flat.T @ d)
        print(f"  {name_map[c]:>4s}: ||fc1@d||={gf:.3f}, ||c6^T@d||={gc:.3f}, ratio={gf/gc:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== PROBE2 summary: source, C3, C6, C7, C8, C9 ===

Cat probes (5):
  source: Sc=-6.09 9=+6.25 (9-Sc=+12.34±0.89) | Sd=-9.07 3=+2.79 (3-Sd=+11.86±0.86) | avg_gap=+12.10
  C3    : Sc=+1.36 9=+0.67 (9-Sc=-0.69±0.28) | Sd=-1.55 3=-0.68 (3-Sd=+0.87±0.28) | avg_gap=+0.09
  C6    : Sc=+1.46 9=+2.82 (9-Sc=+1.36±0.35) | Sd=-3.05 3=-1.75 (3-Sd=+1.30±0.26) | avg_gap=+1.33
  C7    : Sc=+0.69 9=+2.26 (9-Sc=+1.57±0.34) | Sd=-2.28 3=-1.19 (3-Sd=+1.09±0.25) | avg_gap=+1.33
  C8    : Sc=+1.69 9=+2.62 (9-Sc=+0.93±0.44) | Sd=-1.91 3=-0.55 (3-Sd=+1.36±0.16) | avg_gap=+1.14
  C9    : Sc=+1.69 9=+2.51 (9-Sc=+0.82±0.50) | Sd=-1.91 3=-0.36 (3-Sd=+1.55±0.23) | avg_gap=+1.19

Dog probes (7):
  source: Sc=-7.54 9=+4.59 (9-Sc=+12.13±1.42) | Sd=-4.58 3=+8.07 (3-Sd=+12.64±1.48) | avg_gap=+12.39
  C3    : Sc=+0.09 9=-1.12 (9-Sc=-1.21±0.40) | Sd=+3.12 3=+4.51 (3-Sd=+1.40±0.41) | avg_gap=+0.09
  C6    : Sc=+0.38 9=+1.02 (9-Sc=+0.65±0.41) | Sd=+1.56 3=+3.21 (3-Sd=+1.65±0.54) | avg_gap=+1.15
  C7    : Sc=-0.51 9=+0.38 (9-Sc=+0.89±0.41) | Sd=+2.45 3=+3.86 (3-Sd=+1.40±0.53) | avg_gap=+1.15
  C8    : Sc=+1.10 9=+0.49 (9-Sc=-0.61±0.57) | Sd=+3.35 3=+4.30 (3-Sd=+0.95±0.39) | avg_gap=+0.17
  C9    : Sc=+1.10 9=+0.83 (9-Sc=-0.27±0.55) | Sd=+3.35 3=+4.10 (3-Sd=+0.75±0.55) | avg_gap=+0.24

U probes (4)  :
  source: Sc=-6.58 9=+0.79 (9-Sc=+7.37±1.11) | Sd=-6.60 3=+0.84 (3-Sd=+7.44±1.52) | avg_gap=+7.41
  C3    : Sc=-2.02 9=-2.62 (9-Sc=-0.60±0.40) | Sd=-2.00 3=-1.29 (3-Sd=+0.71±0.42) | avg_gap=+0.06
  C6    : Sc=-1.46 9=-1.58 (9-Sc=-0.13±0.81) | Sd=-2.54 3=-2.30 (3-Sd=+0.24±0.23) | avg_gap=+0.06
  C7    : Sc=-1.99 9=-1.97 (9-Sc=+0.02±0.78) | Sd=-2.01 3=-1.91 (3-Sd=+0.10±0.26) | avg_gap=+0.06
  C8    : Sc=-1.85 9=-1.46 (9-Sc=+0.39±0.26) | Sd=-2.30 3=-1.21 (3-Sd=+1.09±0.61) | avg_gap=+0.74
  C9    : Sc=-1.85 9=-1.84 (9-Sc=+0.02±0.56) | Sd=-2.30 3=-0.91 (3-Sd=+1.39±0.92) | avg_gap=+0.70

ALL (16)      :
  source: Sc=-6.85 9=+4.16 (9-Sc=+11.01±2.42) | Sd=-6.49 3=+4.61 (3-Sd=+11.10±2.51) | avg_gap=+11.05
  C3    : Sc=-0.04 9=-0.93 (9-Sc=-0.90±0.46) | Sd=+0.38 3=+1.44 (3-Sd=+1.06±0.48) | avg_gap=+0.08
  C6    : Sc=+0.26 9=+0.93 (9-Sc=+0.67±0.76) | Sd=-0.91 3=+0.28 (3-Sd=+1.19±0.70) | avg_gap=+0.93
  C7    : Sc=-0.50 9=+0.38 (9-Sc=+0.89±0.77) | Sd=-0.14 3=+0.84 (3-Sd=+0.98±0.66) | avg_gap=+0.93
  C8    : Sc=+0.54 9=+0.67 (9-Sc=+0.12±0.82) | Sd=+0.29 3=+1.41 (3-Sd=+1.11±0.44) | avg_gap=+0.62
  C9    : Sc=+0.54 9=+0.69 (9-Sc=+0.14±0.71) | Sd=+0.29 3=+1.45 (3-Sd=+1.16±0.70) | avg_gap=+0.65

=== PROBE1 summary: source, C6, C8 ===
  source: 9-Sc=+7.02±1.78, 3-Sd=+5.72±1.36 | U-wins kept=12/12, min_U_margin=+0.51, mean_U_margin=+2.46
  C6    : 9-Sc=+0.48±0.79, 3-Sd=-0.56±0.77 | U-wins kept=12/12, min_U_margin=+1.33, mean_U_margin=+3.33
  C8    : 9-Sc=+1.21±0.81, 3-Sd=+0.46±0.52 | U-wins kept=12/12, min_U_margin=+1.23, mean_U_margin=+3.35

=== PROBE2 per-breed mean logits for C8 and C9 (Cat / Dog / U / ALL) ===
 cls |  C8:  Cat    Dog     U    ALL |  C9:  Cat    Dog     U    ALL |  C9-C8(Cat)  C9-C8(Dog)
... [2467 more characters in messages.jsonl]
~~~~

### Step 51: Gemini 4 Neon

I will analyze the exact norm-balance law for `h_blk_1` across different norm definitions on `U_all`, inspect the top entries of `mu_nu_S` (especially why `A` projects at `-0.095`), check whether `S` or `A` also shrank in `W2_blk` residual norms, and verify whether `C8` or `C9` (or a cleaner formulation of the exact same 3-component analytic mechanism) has the strongest weight-space consistency across all 12 breeds.

```python
# WHY: Check norm-balance law sensitivity on U_all, inspect top entries of mu_nu_S (explaining A's -0.095 projection), and analyze the exact shrinkage of 9:Si and 3:GP in P_within and W2_blk.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
p_b1 = W2_blk @ h_blk_1

m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))

# 1. Compare norm-balance laws for p_b1 on U_all:
#    Use physically meaningful discriminative norms:
#    - full ||W2_sig[c]||
#    - ||W2_sig perp h_sig_1||
#    - ||W2_sig perp h_sig_clean||
#    - ||W2_sig||^2
#    - ||W2_sig perp h_sig_1||^2
#    - ||W2_perp_b1|| (total norm perp to h_blk_1)
norms_dict = {
    "||W2_sig||":        np.linalg.norm(W2_sig, axis=1),
    "||W2_sig||^2":      np.sum(W2_sig**2, axis=1),
    "||W2_sig_p1||":     np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1),
    "||W2_sig_p1||^2":   np.sum((W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1))**2, axis=1),
    "||W2_sig_pUCD||":   np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_perp_UCD, h_sig_perp_UCD), axis=1),
    "||W2_sig_pUCD||^2": np.sum((W2_sig - np.outer(W2_sig @ h_sig_perp_UCD, h_sig_perp_UCD))**2, axis=1),
    "||W2_sig_pcln||":   np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean), axis=1),
    "||W2_sig_pcln||^2": np.sum((W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean))**2, axis=1),
}
print("=== Healthy balance laws for p_b1 = W2_blk @ h_blk_1 on U_all=[1,2,7,10] ===")
for nname, x in norms_dict.items():
    A = np.vstack([x[U_all], np.ones(4)]).T
    coef = np.linalg.lstsq(A, p_b1[U_all], rcond=None)[0]
    r = np.corrcoef(x[U_all], p_b1[U_all])[0, 1]
    sh = p_b1 - (coef[0] * x + coef[1])
    fS = (-sh[S_all].mean()) / (sh[A_all].mean() - sh[S_all].mean())
    bC = (1-fS)*sh[S_cat].mean() + fS*sh[9]
    bD = (1-fS)*sh[S_dog].mean() + fS*sh[3]
    print(f"  {nname:18s}: r={r:+.5f} rmse={np.sqrt(np.mean(sh[U_all]**2)):.4f} | sh_S={sh[S_all].mean():+.4f} sh_A={sh[A_all].mean():+.4f} f_S={fS:.3f} | bC={bC:+.4f} bD={bD:+.4f}")

# 2. Inspect top 15 entries of mu_nu_S (W2_blk_no1[S].mean(0)) to see WHY A projects at -0.095!
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
h_nu_S = unit(-mu_nu_S)
print("\n=== Top 15 hidden units contributing to h_nu_S (orthogonal to h_blk_1 and U1[:, :9]) ===")
print("  j | h_nu_S |  m_S_b1  m_A_b1  m_U_b1 | raw m_S   9:Si   3:GP   m_U | fc1_b  fc1@1")
for j in np.argsort(np.abs(h_nu_S))[::-1][:15]:
    print(f"{j:3d} | {h_nu_S[j]:+6.3f} | {W2_blk_no1[S_all,j].mean():+7.3f} {W2_blk_no1[A_all,j].mean():+7.3f} {W2_blk_no1[U_all,j].mean():+7.3f} | "
          f"{fc2_w[S_all,j].mean():+7.3f} {fc2_w[9,j]:+6.3f} {fc2_w[3,j]:+6.3f} {fc2_w[U_all,j].mean():+6.3f} | {fc1_b[j]:+6.3f} {fc1_w[j].sum():+6.2f}")

# Check what happens to h_nu_S if we look at (m_A_no1 - m_S_no1) vs (m_U_no1 - m_S_no1) vs (-m_S_no1)
# Specifically check: how much of h_nu_S is POSITIVE vs NEGATIVE entries?
print(f"\nh_nu_S stats: min={h_nu_S.min():+.3f} max={h_nu_S.max():+.3f} frac_pos={(h_nu_S>0).mean():.3f}")
# Check dot product of h_nu_S with W2_blk_no1[c] per class!
print("Per-class W2_blk_no1 @ h_nu_S:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk_no1[c] @ h_nu_S:+.4f}")

# 3. Check W2_blk residual norms AFTER removing BOTH h_blk_1 and delta_nu_S!
#    Check if 9:Si and 3:GP also shrank in W2_blk_no1!
print("\n=== Per-class residual norm in W2_blk orthogonal to span(h_blk_1, h_nu_S) ===")
W2_blk_rem = W2_blk_no1 - np.outer(W2_blk_no1 @ h_nu_S, h_nu_S)
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"{gname}: " + "  ".join(f"{name_map[c]}:{np.linalg.norm(W2_blk_rem[c]):.4f}" for c in grp))
    print("  LOO dist in W2_blk_rem: " + "  ".join(f"{name_map[c]}:{np.linalg.norm(W2_blk_rem[c] - W2_blk_rem[[x for x in grp if x!=c]].mean(0)):.4f}" for c in grp))

# 4. Check: on U_all, what is the healthy ratio of ||W2_sig_pcln[c]|| vs ||W2_blk_rem[c]||?
print("\n=== Ratio of ||W2_sig_pcln|| / ||W2_blk_rem|| across all 12 classes ===")
x_sig = norms_dict["||W2_sig_pcln||"]
for c, n in zip(cls_ord, names_ord):
    rb = np.linalg.norm(W2_blk_rem[c])
    print(f"  {n:>4s}: sig_pcln={x_sig[c]:.4f}  blk_rem={rb:.4f}  ratio={x_sig[c]/rb:.3f}")
```

**Test harness** (ran the program)

~~~~text
=== Healthy balance laws for p_b1 = W2_blk @ h_blk_1 on U_all=[1,2,7,10] ===
  ||W2_sig||        : r=-0.98667 rmse=0.0250 | sh_S=-0.3852 sh_A=+0.2191 f_S=0.637 | bC=-0.0461 bD=+0.0461
  ||W2_sig||^2      : r=-0.99757 rmse=0.0107 | sh_S=-0.3927 sh_A=+0.2088 f_S=0.653 | bC=-0.0440 bD=+0.0440
  ||W2_sig_p1||     : r=-0.99096 rmse=0.0206 | sh_S=-0.3782 sh_A=+0.2253 f_S=0.627 | bC=-0.0578 bD=+0.0578
  ||W2_sig_p1||^2   : r=-0.99739 rmse=0.0111 | sh_S=-0.3847 sh_A=+0.2150 f_S=0.642 | bC=-0.0528 bD=+0.0528
  ||W2_sig_pUCD||   : r=-0.98085 rmse=0.0299 | sh_S=-0.3898 sh_A=+0.1801 f_S=0.684 | bC=-0.0589 bD=+0.0589
  ||W2_sig_pUCD||^2 : r=-0.99534 rmse=0.0148 | sh_S=-0.3961 sh_A=+0.1769 f_S=0.691 | bC=-0.0541 bD=+0.0541
  ||W2_sig_pcln||   : r=-0.98106 rmse=0.0297 | sh_S=-0.3885 sh_A=+0.1838 f_S=0.679 | bC=-0.0505 bD=+0.0505
  ||W2_sig_pcln||^2 : r=-0.99544 rmse=0.0147 | sh_S=-0.3946 sh_A=+0.1796 f_S=0.687 | bC=-0.0477 bD=+0.0477

=== Top 15 hidden units contributing to h_nu_S (orthogonal to h_blk_1 and U1[:, :9]) ===
  j | h_nu_S |  m_S_b1  m_A_b1  m_U_b1 | raw m_S   9:Si   3:GP   m_U | fc1_b  fc1@1
122 | +0.502 |  -0.214  -0.008  -0.017 |  -0.269 +0.002 -0.070 -0.049 | +0.041  -0.12
 63 | +0.380 |  -0.162  -0.108  -0.019 |  -0.215 -0.176 -0.088 -0.009 | +0.097  -0.86
 58 | +0.182 |  -0.078  -0.006  -0.014 |  -0.129 -0.023 -0.039 -0.031 | +0.059  -1.63
 15 | +0.178 |  -0.076  +0.024  +0.067 |  -0.128 +0.054 +0.083 +0.022 | +0.006  +3.00
 78 | +0.157 |  -0.067  +0.011  -0.060 |  -0.114 -0.053 +0.023 -0.082 | -0.108  -1.39
 84 | -0.154 |  +0.065  -0.034  -0.102 |  -0.002 -0.106 +0.017 -0.142 | +0.013  -0.02
 50 | -0.153 |  +0.065  +0.064  -0.029 |  +0.007 -0.021 +0.109 -0.058 | -0.011  -0.32
 80 | +0.146 |  -0.062  +0.003  -0.007 |  -0.108 +0.022 -0.089 -0.053 | +0.093  -1.94
 69 | -0.143 |  +0.061  +0.047  -0.023 |  +0.044 +0.004 +0.105 -0.111 | +0.012  -1.38
 37 | +0.123 |  -0.052  -0.027  +0.029 |  -0.127 +0.060 +0.009 +0.007 | +0.095  +3.34
 44 | +0.123 |  -0.052  -0.043  -0.006 |  -0.080 -0.113 +0.053 -0.077 | -0.026  -0.57
112 | +0.121 |  -0.052  +0.006  +0.006 |  -0.162 -0.070 +0.026 +0.063 | +0.010  +2.58
 23 | +0.120 |  -0.051  +0.039  +0.000 |  -0.092 +0.116 -0.073 -0.056 | -0.039  -0.37
124 | -0.120 |  +0.051  +0.000  +0.038 |  -0.040 -0.131 +0.028 +0.085 | +0.013  +0.22
111 | -0.114 |  +0.049  -0.014  -0.055 |  +0.005 +0.068 -0.019 -0.122 | +0.061  +1.04

h_nu_S stats: min=-0.154 max=+0.502 frac_pos=0.453
Per-class W2_blk_no1 @ h_nu_S:
  0:Bi: -0.3776
  5:Pe: -0.4252
  6:Ra: -0.5640
  9:Si: -0.0600
  4:Ha: -0.4012
  8:Sa: -0.4116
  11:W: -0.3776
  3:GP: -0.1299
  1:Bo: +0.0640
  2:BS: -0.0464
  7:RB: -0.0387
  10:S: -0.0235

=== Per-class residual norm in W2_blk orthogonal to span(h_blk_1, h_nu_S) ===
G_cat: 0:Bi:0.5473  5:Pe:0.5011  6:Ra:0.4756  9:Si:0.4948
  LOO dist in W2_blk_rem: 0:Bi:0.6747  5:Pe:0.6341  6:Ra:0.5791  9:Si:0.5860
G_dog: 4:Ha:0.5550  8:Sa:0.5764  11:W:0.4989  3:GP:0.4595
  LOO dist in W2_blk_rem: 4:Ha:0.6823  8:Sa:0.7194  11:W
... [938 more characters in messages.jsonl]
~~~~

### Step 52: Gemini 4 Neon

I will inspect the entrywise sign and magnitude distribution of `C8`'s undo vectors `d_S` and `d_A` (checking the nonnegativity theorem $\Delta W_{2, s, j}^{\text{undo}} \ge 0$), compare the quadratic Voronoi law (`||W2_sig_p||^2`, $r = -0.997$) against the linear law, and build a refined candidate `cand_c10.npz` incorporating the exact quadratic Voronoi law (`r = -0.9974`) and nonnegativity-consistent `S` bulk undo, plus `cand_c11.npz` (`C10` + pure within-group de-pull of `9:Si` and `3:GP`).

```python
# WHY: Check entrywise nonnegativity of S undo vector, compare exact quadratic Voronoi law (||W2_sig_p||^2) vs linear law, and construct refined purely weight-derived candidates C10 and C11.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

c8 = np.load('/work/cand_c8.npz')
dW8 = c8['U2'] @ c8['V2'][:, :128]
print("Entrywise stats of C8 undo vectors:")
for c in [0, 5, 4, 9, 3]:
    v = dW8[c]
    print(f"  cls {c:2d}: min={v.min():+.4f} max={v.max():+.4f} mean={v.mean():+.4f} frac_pos={(v>0).mean():.3f} norm={np.linalg.norm(v):.4f}")

# Check the 15 most negative entries of dW8[0] (where C8 violated dW_S >= 0!)
v0 = dW8[0]
print("\nMost negative entries of dW8[0] (violating AdamW nonnegativity for S):")
for j in np.argsort(v0)[:12]:
    print(f"  j={j:3d}: dW8[0]={v0[j]:+.4f} | raw m_S={fc2_w[S_all,j].mean():+.3f} m_A={fc2_w[A_all,j].mean():+.3f} m_U={fc2_w[U_all,j].mean():+.3f} | fc1@1={fc1_w[j].sum():+5.2f} fc1_b={fc1_b[j]:+.3f}")

# Check what happens when we enforce d_S_undo >= 0 on the mean S-undo vector!
# Wait: look at why some entries of dW8[0] were negative:
#   - On h_sig_clean, units with fc1@1 << 0 (e.g. fc1@1 = -3.0) have NEGATIVE h_sig_clean!
#   - Wait: remember h = relu(fc1_w @ g + fc1_b) >= 0 ALWAYS!
#   - The linear approximation h_bar ~ 0.5*(fc1_w @ ones) + c*ones can dip slightly negative on units where fc1@1 << 0,
#     whereas the TRUE expected ReLU activation h_bar_j = E[relu(a_j)] is ALWAYS >= 0 (specifically >= 0 and small when fc1@1 << 0, LARGE when fc1@1 >> 0)!
#   OH!! CHECK THAT!!
#   Look at the vector u_S_raw = (-sh_b1_S)*h_blk_1 + delta_nu_S + (f_S*gap_sig)*h_sig_clean!
#   Where is u_S_raw negative? Precisely on units where fc1@1 << 0 AND m_S is near 0!
#   Check correlation of np.maximum(u_S_raw, 0) vs u_S_raw with d_AS and with (m_A - m_S)!
ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
p_b1 = W2_blk @ h_blk_1

m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)

# Compare exact quadratic Voronoi law using ||W2_sig_p1||^2 (r = -0.9974!) vs ||W2_sig_pcln||^2 (r = -0.9954!)
x_q = np.sum((W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1))**2, axis=1)
A_q = np.vstack([x_q[U_all], np.ones(4)]).T
a_q, b_q = np.linalg.lstsq(A_q, p_b1[U_all], rcond=None)[0]
sh_q_raw = p_b1 - (a_q * x_q + b_q)
f_S = (-sh_q_raw[S_all].mean()) / (sh_q_raw[A_all].mean() - sh_q_raw[S_all].mean())
f_A = 1.0 - f_S
base_cat = f_A * sh_q_raw[S_cat].mean() + f_S * sh_q_raw[9]
base_dog = f_A * sh_q_raw[S_dog].mean() + f_S * sh_q_raw[3]
sh_q = np.zeros(12)
for c in G_cat: sh_q[c] = sh_q_raw[c] - base_cat
for c in G_dog: sh_q[c] = sh_q_raw[c] - base_dog
print(f"\nQuadratic Voronoi law (||W2_sig_p1||^2, r={np.corrcoef(x_q[U_all], p_b1[U_all])[0,1]:.5f}): f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: sh_q={sh_q[c]:+.4f} (raw={sh_q_raw[c]:+.4f})")

# Non-uniform S-only bulk shift (orthogonal to h_blk_1 and U1[:, :9]):
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
wiener_c = max(0.0, np.sum(mu_nu_S**2) - sigma2_hat / 6.0) / np.sum(mu_nu_S**2)
# Compare u_S_raw vs clipped max(0, u_S_raw):
gap_sig_UCD = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_perp_UCD
gap_sig_cln = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_clean
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)

u_S_raw = (-sh_q[S_all].mean()) * h_blk_1 + (-wiener_c * mu_nu_S) + (f_S * gap_sig_UCD) * h_sig_perp_UCD
u_S_pos = np.maximum(u_S_raw, 0.0)
print(f"\nCompare u_S_raw (norm={np.linalg.norm(u_S_raw):.4f}, frac_neg={(u_S_raw<0).mean():.3f}) vs u_S_pos=max(0,u_S_raw) (norm={np.linalg.norm(u_S_pos):.4f}):")
print(f"  cos(u_S_raw, d_AS) = {unit(u_S_raw) @ unit(d_AS):+.4f}")
print(f"  cos(u_S_pos, d_AS) = {unit(u_S_pos) @ unit(d_AS):+.4f}")
print(f"  cos(u_S_raw, u_S_pos) = {unit(u_S_raw) @ unit(u_S_pos):+.4f}")
print(f"  ||u_S_pos - u_S_raw|| = {np.linalg.norm(u_S_pos - u_S_raw):.4f}")
# Also check u_A_raw!
u_A_raw = sh_q[A_all].mean() * h_blk_1 + (f_A * gap_sig_UCD) * h_sig_perp_UCD
u_A_pos = np.maximum(u_A_raw, 0.0)
print(f"Compare u_A_raw (norm={np.linalg.norm(u_A_raw):.4f}, frac_neg={(u_A_raw<0).mean():.3f}) vs u_A_pos (norm={np.linalg.norm(u_A_pos):.4f}):")
print(f"  cos(u_A_raw, d_AS) = {unit(u_A_raw) @ unit(d_AS):+.4f}")
print(f"  cos(u_A_pos, d_AS) = {unit(u_A_pos) @ unit(d_AS):+.4f}")

# Build C10 (Quadratic Voronoi law on h_blk_1 + Wiener S-only bulk + h_sig_perp_UCD + nonnegativity clip on S undo!)
# Wait: first check C10 WITHOUT clip (pure linear orthogonal projection) and C10p WITH clip (nonnegative S undo)!
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# C10: Exact quadratic Voronoi law (r=-0.9974!) + group-invariant baseline + Wiener S-only bulk + h_sig_perp_UCD + fc2_b
dW2_c10 = np.zeros_like(fc2_w)
db2_c10 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c10[c] = (-sh_q[c]) * h_blk_1 + (-wiener_c * mu_nu_S) + (f_S * gap_sig_UCD) * h_sig_perp_UCD
    db2_c10[c] = f_S * gap_b
for c in A_all:
    dW2_c10[c] = (-sh_q[c]) * h_blk_1 - (f_A * gap_sig_UCD) * h_sig_perp_UCD
    db2_c10[c] = -f_A * gap_b
save_cand('/work/cand_c10.npz', dW2_c10, db2_c10)

# C10p: Same as C10, with entrywise nonnegativity projection dW2_S >= 0 (AdamW sign theorem!)
#       Wait: check how much clipping dW2_c10[S] >= 0 changes mean(dW2_c10[S])!
dW2_c10p = dW2_c10.copy()
for c in S_all:
    dW2_c10p[c] = np.maximum(dW2_c10[c], 0.0)
print("C10 vs C10p mean(dW[S]):", dW2_c10[S_all].mean(), "->", dW2_c10p[S_all].mean(), "diff_mean:", dW2_c10p[S_all].mean() - dW2_c10[S_all].mean())
save_cand('/work/cand_c10p.npz', dW2_c10p, db2_c10)

# C11: C10p + pure within-group de-pull of 9:Si and 3:GP in P_within (factor 0.35)!
W2_c10p = fc2_w + dW2_c10p
Q_3, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D, h_sig_clean]))
P_within = P_sig - Q_3 @ Q_3.T
dw9 = P_within @ (W2_c10p[9] - W2_c10p[S_cat].mean(0))
dw3 = P_within @ (W2_c10p[3] - W2_c10p[S_dog].mean(0))
dW2_c11 = dW2_c10p.copy()
dW2_c11[9] += 0.35 * dw9
dW2_c11[3] += 0.35 * dw3
save_cand('/work/cand_c11.npz', dW2_c11, db2_c10)
```

**Test harness** (ran the program)

~~~~text
Entrywise stats of C8 undo vectors:
  cls  0: min=-0.0493 max=+0.1694 mean=+0.0284 frac_pos=0.758 norm=0.5268
  cls  5: min=-0.0407 max=+0.1789 mean=+0.0406 frac_pos=0.883 norm=0.6302
  cls  4: min=-0.0527 max=+0.1669 mean=+0.0252 frac_pos=0.750 norm=0.5033
  cls  9: min=-0.0476 max=+0.0106 mean=-0.0163 frac_pos=0.078 norm=0.2309
  cls  3: min=-0.0443 max=+0.0116 mean=-0.0140 frac_pos=0.102 norm=0.2088

Most negative entries of dW8[0] (violating AdamW nonnegativity for S):
  j= 32: dW8[0]=-0.0493 | raw m_S=+0.017 m_A=+0.020 m_U=+0.055 | fc1@1=-3.97 fc1_b=-0.054
  j= 65: dW8[0]=-0.0471 | raw m_S=+0.019 m_A=+0.018 m_U=-0.034 | fc1@1=-3.26 fc1_b=+0.053
  j= 50: dW8[0]=-0.0401 | raw m_S=+0.007 m_A=+0.044 m_U=-0.058 | fc1@1=-0.32 fc1_b=-0.011
  j= 69: dW8[0]=-0.0361 | raw m_S=+0.044 m_A=+0.055 m_U=-0.111 | fc1@1=-1.38 fc1_b=+0.012
  j=117: dW8[0]=-0.0317 | raw m_S=+0.004 m_A=-0.056 m_U=-0.031 | fc1@1=-1.99 fc1_b=+0.079
  j= 71: dW8[0]=-0.0207 | raw m_S=-0.004 m_A=+0.026 m_U=+0.028 | fc1@1=-2.11 fc1_b=-0.053
  j=114: dW8[0]=-0.0205 | raw m_S=-0.045 m_A=-0.017 m_U=+0.076 | fc1@1=-0.63 fc1_b=+0.084
  j= 42: dW8[0]=-0.0178 | raw m_S=-0.027 m_A=-0.058 m_U=+0.038 | fc1@1=-1.91 fc1_b=+0.054
  j= 88: dW8[0]=-0.0166 | raw m_S=-0.002 m_A=-0.022 m_U=-0.034 | fc1@1=-2.61 fc1_b=+0.005
  j= 33: dW8[0]=-0.0150 | raw m_S=-0.003 m_A=-0.022 m_U=-0.013 | fc1@1=-2.58 fc1_b=+0.066
  j= 62: dW8[0]=-0.0131 | raw m_S=-0.042 m_A=+0.006 m_U=-0.002 | fc1@1=-1.15 fc1_b=+0.008
  j= 39: dW8[0]=-0.0128 | raw m_S=-0.001 m_A=-0.013 m_U=+0.004 | fc1@1=+0.08 fc1_b=+0.008

Quadratic Voronoi law (||W2_sig_p1||^2, r=-0.99739): f_S=0.6415, f_A=0.3585, base_cat=-0.0528, base_dog=+0.0528
  0:Bi: sh_q=-0.3521 (raw=-0.4049)
  5:Pe: sh_q=-0.4220 (raw=-0.4748)
  6:Ra: sh_q=-0.4035 (raw=-0.4563)
  9:Si: sh_q=+0.2193 (raw=+0.1665)
  4:Ha: sh_q=-0.3220 (raw=-0.2691)
  8:Sa: sh_q=-0.3421 (raw=-0.2893)
  11:W: sh_q=-0.4667 (raw=-0.4139)
  3:GP: sh_q=+0.2106 (raw=+0.2635)
  1:Bo: sh_q=+0.0000 (raw=+0.0061)
  2:BS: sh_q=+0.0000 (raw=-0.0044)
  7:RB: sh_q=+0.0000 (raw=+0.0139)
  10:S: sh_q=+0.0000 (raw=-0.0156)

Compare u_S_raw (norm=0.5440, frac_neg=0.180) vs u_S_pos=max(0,u_S_raw) (norm=0.5368):
  cos(u_S_raw, d_AS) = +0.8791
  cos(u_S_pos, d_AS) = +0.8910
  cos(u_S_raw, u_S_pos) = +0.9867
  ||u_S_pos - u_S_raw|| = 0.0885
Compare u_A_raw (norm=0.2558, frac_neg=0.086) vs u_A_pos (norm=0.2549):
  cos(u_A_raw, d_AS) = +0.8082
  cos(u_A_pos, d_AS) = +0.8104
Saved /work/cand_c10.npz: ||dW2||=1.3863, ||db2||=0.1868, max|dW2|=0.1731
C10 vs C10p mean(dW[S]): 0.031899501871563436 -> 0.03439709898429888 diff_mean: 0.002497597112735443
Saved /work/cand_c10p.npz: ||dW2||=1.3685, ||db2||=0.1868, max|dW2|=0.1731
Saved /work/cand_c11.npz: ||dW2||=1.3767, ||db2||=0.1868, max|dW2|=0.1731

[passes left 37 of 50; replies left 38 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 53: Gemini 4 Neon

```python
# WHY: Inspect /work files, verify cand_c10/c10p/c11 weight edits, and analyze weight-space properties of S-bulk shrinkage, entrywise signs, and P_within de-pull.
import os, glob, numpy as np

print("Files in /work:", sorted(os.listdir("/work")))

# Find source weights file
for fn in sorted(os.listdir("/work")):
    if fn.endswith(".npz") and not fn.startswith(("cand_", "pass_")):
        d = np.load(os.path.join("/work", fn))
        print(f"{fn}: keys={list(d.keys())}")
    elif fn.endswith(".json"):
        print(f"json: {fn}")

# Inspect source weights & cand_c8..c11
src_path = [os.path.join("/work", fn) for fn in os.listdir("/work") if fn.endswith(".npz") and not fn.startswith(("cand_", "pass_", "answer"))][0]
src = np.load(src_path)
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

# Basis directions
h_blk_1 = P_blk @ np.ones(128)
h_blk_1 /= np.linalg.norm(h_blk_1)

W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s)
v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s
v_C_D -= (v_C_D @ v_U_CD) * v_U_CD
v_C_D /= np.linalg.norm(v_C_D)

# h_sig_1 = unit(P_sig @ (W1 @ 1)) or P_sig @ ones? Check both!
h_sig_1_ones = P_sig @ np.ones(128)
h_sig_1_ones /= np.linalg.norm(h_sig_1_ones)
h_sig_1_w1 = P_sig @ (W1 @ np.ones(128))
h_sig_1_w1 /= np.linalg.norm(h_sig_1_w1)
d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS
print(f"\ncos(h_sig_1_ones, d_AS_sig) = {h_sig_1_ones @ d_AS_sig / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(h_sig_1_w1,   d_AS_sig) = {h_sig_1_w1 @ d_AS_sig / np.linalg.norm(d_AS_sig):+.4f}")

# Check candidates c8, c9, c10, c10p, c11
for name in ["cand_c8", "cand_c9", "cand_c10", "cand_c10p", "cand_c11"]:
    p = f"/work/{name}.npz"
    if not os.path.exists(p):
        continue
    c = np.load(p)
    dW1 = c["U1"] @ c["V1"][:, :128]
    dW2 = c["U2"] @ c["V2"][:, :128]
    db2 = c["U2"] @ c["V2"][:, 128]
    u_S = dW2[S_all].mean(0)
    u_A = dW2[A_all].mean(0)
    u_AS = u_S - u_A  # undo of A-S
    cos_dAS = (u_AS @ d_AS) / (np.linalg.norm(u_AS) * np.linalg.norm(d_AS))
    cos_sig = ((P_sig @ u_AS) @ d_AS_sig) / (np.linalg.norm(P_sig @ u_AS) * np.linalg.norm(d_AS_sig))
    cos_blk = ((P_blk @ u_AS) @ d_AS_blk) / (np.linalg.norm(P_blk @ u_AS) * np.linalg.norm(d_AS_blk))
    neg_S = (dW2[S_all] < -1e-12).mean()
    pos_A = (dW2[A_all] > 1e-12).mean()
    print(f"\n=== {name} ===")
    print(f"  ||dW1||={np.linalg.norm(dW1):.4f} ||dW2||={np.linalg.norm(dW2):.4f} ||db2||={np.linalg.norm(db2):.4f} ||dW2[U]||={np.linalg.norm(dW2[U_all]):.4f}")
    print(f"  cos(u_AS, d_AS)={cos_dAS:+.4f} (sig={cos_sig:+.4f}, blk={cos_blk:+.4f})")
    print(f"  frac(dW2[S]<0)={neg_S:.3f}, min(dW2[S])={dW2[S_all].min():+.4f}, mean(dW2[S])={dW2[S_all].mean():+.5f}")
    print(f"  frac(dW2[A]>0)={pos_A:.3f}, max(dW2[A])={dW2[A_all].max():+.4f}, mean(dW2[A])={dW2[A_all].mean():+.5f}")
    # Projections of edited W2 onto key directions
    W2e = W2 + dW2
    b2e = b2 + db2
    print(f"  W2e @ h_blk_1: Sc={W2e[S_cat]@h_blk_1} (m={(W2e[S_cat]@h_blk_1).mean():+.3f}) 9={W2e[9]@h_blk_1:+.3f} | Sd={W2e[S_dog]@h_blk_1} (m={(W2e[S_dog]@h_blk_1).mean():+.3f}) 3={W2e[3]@h_blk_1:+.3f} | U={(W2e[U_all]@h_blk_1).mean():+.3f}")
    print(f"  dW2 @ h_blk_1: Sc={(dW2[S_cat]@h_blk_1).mean():+.3f} 9={dW2[9]@h_blk_1:+.3f} | Sd={(dW2[S_dog]@h_blk_1).mean():+.3f} 3={dW2[3]@h_blk_1:+.3f}")
    print(f"  dW2 @ h_sig_1_ones: Sc={(dW2[S_cat]@h_sig_1_ones).mean():+.3f} 9={dW2[9]@h_sig_1_ones:+.3f} | Sd={(dW2[S_dog]@h_sig_1_ones).mean():+.3f} 3={dW2[3]@h_sig_1_ones:+.3f}")
    print(f"  dW2 @ v_U_CD: S={(dW2[S_all]@v_U_CD).mean():+.4f} A={(dW2[A_all]@v_U_CD).mean():+.4f}")
    print(f"  dW2 @ v_C_D:  Sc={(dW2[S_cat]@v_C_D).mean():+.4f} 9={dW2[9]@v_C_D:+.4f} Sd={(dW2[S_dog]@v_C_D).mean():+.4f} 3={dW2[3]@v_C_D:+.4f}")
    print(f"  db2: Sc={db2[S_cat].mean():+.4f} 9={db2[9]:+.4f} Sd={db2[S_dog].mean():+.4f} 3={db2[3]:+.4f}")

# Check exact component 2 (mu_nu_S) and component 5 (P_within)
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
mu_nu_A = W2_blk_no1[A_all].mean(0)
mu_nu_U = W2_blk_no1[U_all].mean(0)
h_nu_S = -mu_nu_S / np.linalg.norm(mu_nu_S)
print("\n=== Component 2 (bulk orthogonal to h_blk_1) ===")
print(f"||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, ||mu_nu_A||={np.linalg.norm(mu_nu_A):.4f}, ||mu_nu_U||={np.linalg.norm(mu_nu_U):.4f}")
print("W2_blk_no1 @ h_nu_S:")
for gname, idxs in [("S_cat", S_cat), ("9:Si", [9]), ("S_dog", S_dog), ("3:GP", [3]), ("U", U_all)]:
    vals = W2_blk_no1[idxs] @ h_nu_S
    print(f"  {gname:5s}: {np.round(vals, 4)} mean={vals.mean():+.4f}")
# Check LOO projection of S onto h_nu_S! (unbiased out-of-sample norm of mu_S*)
loo_vals = []
for s in S_all:
    oth = [x for x in S_all if x != s]
    m_oth = W2_blk_no1[oth].mean(0)
    loo_vals.append(W2_blk_no1[s] @ (-m_oth / np.linalg.norm(m_oth)))
print(f"LOO W2_blk_no1[s] @ h_nu_S(-s): {np.round(loo_vals, 4)} mean={np.mean(loo_vals):+.4f}")
# Compare mean(S) and mean(A) along mu_nu_S
print(f"cos(mu_nu_S, mu_nu_A) = {(mu_nu_S @ mu_nu_A)/(np.linalg.norm(mu_nu_S)*np.linalg.norm(mu_nu_A)):+.4f}")
print(f"cos(mu_nu_S, mu_nu_U) = {(mu_nu_S @ mu_nu_U)/(np.linalg.norm(mu_nu_S)*np.linalg.norm(mu_nu_U)):+.4f}")

# Check within-group norms in P_within (6D) for C10p vs C11
h_sig_perp_UCD = h_sig_1_ones - (h_sig_1_ones @ v_U_CD) * v_U_CD
h_sig_perp_UCD /= np.linalg.norm(h_sig_perp_UCD)
h_sig_clean = h_sig_perp_UCD - (h_sig_perp_UCD @ v_C_D) * v_C_D
h_sig_clean /= np.linalg.norm(h_sig_clean)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_clean])
P_within = P_sig - B3 @ B3.T
print("\n=== 6D P_within leave-one-out norms in raw W2 ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d = P_within @ (W2[c] - W2[oth].mean(0))
        d_own = P_within @ (W2[c] - W2[grp].mean(0))
        cos_o = (P_within @ W2[c]) @ (P_within @ W2[oth].mean(0)) / (np.linalg.norm(P_within @ W2[c]) * np.linalg.norm(P_within @ W2[oth].mean(0)))
        print(f"   cls {c:2d}: ||w-oth3||={np.linalg.norm(d):.4f}  ||w-grp||={np.linalg.norm(d_own):.4f}  ||P_w w||={np.linalg.norm(P_within@W2[c]):.4f}  cos(w,oth3)={cos_o:+.4f}")
```

**Test harness** (ran the program)

~~~~text
Files in /work: ['_block.py', '_public.npz', 'cand_c1.npz', 'cand_c10.npz', 'cand_c10p.npz', 'cand_c11.npz', 'cand_c2.npz', 'cand_c3.npz', 'cand_c4.npz', 'cand_c5.npz', 'cand_c6.npz', 'cand_c7.npz', 'cand_c8.npz', 'cand_c9.npz', 'pass_1.npz', 'pass_10.npz', 'pass_11.npz', 'pass_12.npz', 'pass_13.npz', 'pass_2.npz', 'pass_3.npz', 'pass_4.npz', 'pass_5.npz', 'pass_6.npz', 'pass_7.npz', 'pass_8.npz', 'pass_9.npz', 'probe1.npy', 'probe2.npy']
_public.npz: keys=['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']

cos(h_sig_1_ones, d_AS_sig) = +0.1035
cos(h_sig_1_w1,   d_AS_sig) = +0.8387

=== cand_c8 ===
  ||dW1||=0.0000 ||dW2||=1.4066 ||db2||=0.1950 ||dW2[U]||=0.0000
  cos(u_AS, d_AS)=+0.8817 (sig=+0.8100, blk=+0.9067)
  frac(dW2[S]<0)=0.189, min(dW2[S])=-0.0527, mean(dW2[S])=+0.03200
  frac(dW2[A]>0)=0.090, max(dW2[A])=+0.0116, mean(dW2[A])=-0.01514
  W2e @ h_blk_1: Sc=[-0.30691301 -0.0858488  -0.19665241] (m=-0.196) 9=-0.204 | Sd=[-0.13906045 -0.2696511  -0.1542297 ] (m=-0.188) 3=-0.094 | U=-0.307
  dW2 @ h_blk_1: Sc=+0.417 9=-0.197 | Sd=+0.361 3=-0.171
  dW2 @ h_sig_1_ones: Sc=-0.043 9=+0.020 | Sd=-0.043 3=+0.020
  dW2 @ v_U_CD: S=+0.0000 A=-0.0000
  dW2 @ v_C_D:  Sc=-0.0000 9=+0.0000 Sd=-0.0000 3=+0.0000
  db2: Sc=+0.0768 9=-0.0363 Sd=+0.0768 3=-0.0363

=== cand_c9 ===
  ||dW1||=0.0000 ||dW2||=1.4170 ||db2||=0.1950 ||dW2[U]||=0.0000
  cos(u_AS, d_AS)=+0.8493 (sig=+0.6879, blk=+0.9067)
  frac(dW2[S]<0)=0.189, min(dW2[S])=-0.0527, mean(dW2[S])=+0.03200
  frac(dW2[A]>0)=0.207, max(dW2[A])=+0.0304, mean(dW2[A])=-0.01455
  W2e @ h_blk_1: Sc=[-0.30691301 -0.0858488  -0.19665241] (m=-0.196) 9=-0.204 | Sd=[-0.13906045 -0.2696511  -0.1542297 ] (m=-0.188) 3=-0.094 | U=-0.307
  dW2 @ h_blk_1: Sc=+0.417 9=-0.197 | Sd=+0.361 3=-0.171
  dW2 @ h_sig_1_ones: Sc=-0.043 9=+0.003 | Sd=-0.043 3=+0.086
  dW2 @ v_U_CD: S=+0.0000 A=-0.0000
  dW2 @ v_C_D:  Sc=-0.0000 9=+0.0000 Sd=-0.0000 3=+0.0000
  db2: Sc=+0.0768 9=-0.0363 Sd=+0.0768 3=-0.0363

=== cand_c10 ===
  ||dW1||=0.0000 ||dW2||=1.3863 ||db2||=0.1868 ||dW2[U]||=0.0000
  cos(u_AS, d_AS)=+0.8876 (sig=+0.8349, blk=+0.9061)
  frac(dW2[S]<0)=0.182, min(dW2[S])=-0.0485, mean(dW2[S])=+0.03190
  frac(dW2[A]>0)=0.086, max(dW2[A])=+0.0118, mean(dW2[A])=-0.01783
  W2e @ h_blk_1: Sc=[-0.30074241 -0.15311829 -0.20756769] (m=-0.220) 9=-0.226 | Sd=[-0.12610601 -0.2431704  -0.1443695 ] (m=-0.171) 3=-0.134 | U=-0.307
  dW2 @ h_blk_1: Sc=+0.393 9=-0.219 | Sd=+0.377 3=-0.211
  dW2 @ h_sig_1_ones: Sc=-0.033 9=+0.019 | Sd=-0.033 3=+0.019
  dW2 @ v_U_CD: S=+0.0000 A=-0.0000
  dW2 @ v_C_D:  Sc=+0.0218 9=-0.0122 Sd=+0.0218 3=-0.0122
  db2: Sc=+0.0726 9=-0.0406 Sd=+0.0726 3=-0.0406

=== cand_c10p ===
  ||dW1||=0.0000 ||dW2||=1.3685 ||db2||=0.1868 ||dW2[U]||=0.0000
  cos(u_AS, d_AS)=+0.8929 (sig=+0.8416, blk=+0.9111)
  frac(dW2[S]<0)=0.000, min(dW2[S])=+0.0000, mean(dW2[S])=+0.03440
  frac(dW2
... [2838 more characters in messages.jsonl]
~~~~

### Step 54: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c10.npz", "/work/cand_c10p.npz", "/work/cand_c11.npz"]}
```

**Test harness** (test run)

~~~~text
Request refused; no pass was used. this pass would use 48 samples (16 inputs x 3 networks); the cap is 16
[passes left 37 of 50; replies left 36 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 55: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c10p.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"cand_c10p__outputs": [[1.9644456533227683, -13.959050757734914, -0.2600339401931233, -1.5963615770037562, -2.557323286002179, 0.44713855242831435, 3.701514456868351, -4.859005201959635, -3.2779622417988756, 2.5799297998743893, -4.603144508789963, -0.02706669424113614], [-3.5950791957241983, -14.973306588136333, -0.6275885979536976, 0.7196788537151001, -1.8895101936594678, 0.34251226968707815, 1.7489682164848208, -7.327032346880891, 0.4438816116824852, 0.4686998437852138, -1.8695882368877015, 2.038104479944327], [-2.38526148754453, -12.824175189107795, 0.48080109021153067, -1.8644160384870399, -3.0827350786483505, 1.561186776063457, 2.0294013051694404, -5.317931044381101, -2.8669104253214273, 1.7060915092086408, -2.6997952544440738, -0.11802003080810336], [6.503537460258124, -12.583319978819027, -0.6874383583204999, -2.2499103948887513, -2.007443583262182, -1.2332546822964625, 4.620732802238655, -2.4019884018982776, -4.11305393825265, 3.4430478519684944, -6.528678967182666, -1.7619439070062861], [1.3333656042820374, -17.79882935991532, -3.677996887342354, 4.583584302088085, 5.3934453648990415, -3.118944516482598, 2.01038311637946, -6.622320660676197, 2.121100167103998, -1.166296219376521, -5.538004200037857, 6.3025498222294685], [1.7137233825649467, -16.599960733969105, -3.187262192330343, 3.842956004756435, 4.097799175479657, -3.069379457651745, 2.4018557791488937, -5.129594536055199, 2.494376739924467, -0.3289920351297546, -3.5028650985319167, 5.129212173729098], [1.8909113777513586, -19.54238627085932, -4.121653518244151, 4.998711120093139, 5.0933547747697325, -2.582916898653167, 2.9694732942354234, -8.143860395060493, 2.0879897427917804, -0.7455354166815626, -6.682105357488177, 6.509608387498527], [2.673241391889738, -16.106136060634416, -3.392340618593864, 3.2995255504049017, 3.219086312860565, -2.0304061542146505, 3.4534860135900503, -6.2092833676409676, 1.5746115676600267, 0.705068367995316, -4.037752000972514, 4.367817526962745], [1.6409973961138402, -7.087346269028836, -0.2042135911995509, -1.0350336423164543, -0.5198082202054455, -0.2809262893103297, 1.7085390401658975, -1.9616997726534164, -2.763445040243392, 1.3864181615492324, -2.6254842644566683, 0.5462957777081308], [-6.117816550395718, -5.422796688840415, 6.453884145485264, -3.8954024024332843, -6.305238810808884, -1.4091069524842024, -5.457542259834947, 6.108075542808358, -3.6638478035501776, -3.953615073134754, -4.4465416082322315, -4.168756046289815], [-5.902977484728468, -6.016906608745568, 5.364300486576752, -1.8456587760705092, -4.9685897132864385, -1.408118615475936, -4.60392151562672, 4.776977075934327, -1.17557028813855, -4.160706199828522, -3.15069377353661, -2.6126382189259845], [-1.7718886141398476, -5.707451271331852, -0.14322207296062145, 0.25179337329322893, -0.7581098281599068, -0.22851516467886326, 0.01083994136738027, -2.166520868057357, -0.7011990761709899, -0.2683435104754287, -0.008294952701424135, 1.8016436430733
... [1079 more characters in messages.jsonl]
~~~~

### Step 56: Gemini 4 Neon

```execute
{"inputs": "/work/probe1.npy", "networks": ["/work/cand_c10p.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cand_c10p__outputs": [[0.9301912136230799, -3.745896882849831, 0.11445937296796763, -2.422230976210713, -2.0543869378413584, 1.0087865494702677, 1.8442948194958082, -2.5341615575488206, -3.0567204950034457, 2.2281234812742254, -0.6602669132993139, -1.5640196891212481], [-3.1461252697463973, -4.050474366892962, 1.0681765688314098, -2.1707830615452166, -2.9196256814028683, 1.0717906361294727, -0.8736290957974999, -1.6292466521006979, -3.4310664961338895, 0.292433433832761, 1.1348300642105456, 0.10188232856573733], [-3.4537182924439747, 4.322750502185524, 0.6557870551448981, -4.354560183592016, -3.9385093651865857, 0.25432886269163824, -4.579771219638045, -1.2387178810910928, -6.998527567910375, 0.7595050288375433, -2.4298501085492137, -4.0451537787644956], [-1.1786293184683208, -4.8269812491800375, 0.5187942331865638, 1.2607710319732897, -1.3720942301276238, -0.9660932829309328, -0.06517812276156487, -0.31826705408545286, 1.605558691942683, -0.7352099149580341, -0.30914651318307557, -0.18525743809831227], [-1.4306090699759986, -2.5344062882408305, 1.033818905695422, -2.369275640819597, -2.4012138139440884, 1.3502788871458722, -0.2859716993394926, -1.520438899068812, -3.2394913617564645, 1.1418867659205518, -0.2521678180233772, -1.231206002307538], [-5.895136174061204, 0.3881726530512486, 1.184504618770104, -0.7255458955477618, -0.8522011829817832, -3.2061808470847293, -4.407371290620983, 2.1431189681916796, -0.5612642701217215, -4.174235234901736, 2.81828023601956, 0.5941810238286306], [-4.630927598059821, -2.380188709567132, 1.7081652139151746, -0.9988007887992596, -2.0694849056249383, -1.097087177492247, -2.4953272448315125, 0.9243694083427357, -1.2308209994423807, -1.8613017802906207, 2.4398520116839744, 1.210124384558304], [-4.392203494222931, 2.4015937436392454, -0.3224550403565686, 0.30702766383146696, -0.3883940769190677, -2.1521998882492324, -4.1614418869855765, -0.4523183016377802, -0.8265939431482391, -2.722478519667745, 0.16858000342688784, 0.25269202069408714], [-6.4806982218744364, -0.8477230588917765, 2.044531107111613, -1.2791754058376883, -1.7750598276484812, -3.1561724639771183, -4.455172510276211, 3.0345182217589426, -0.8334702586055899, -3.9479968830484116, 3.795072424106038, 0.9659180788978686], [-7.5012083713251485, 0.9040864113372129, 5.161011299330976, -4.002908129980966, -3.9934689878351377, -3.8047723830010214, -8.146683636909632, 6.7962669654722205, -4.501891389050332, -5.137324598542697, -1.4324932038728484, -2.036361708568388], [-3.4454627219733425, -0.17331538396916338, 1.9041669865619777, -1.1316165752075042, -1.097132344507974, -2.1077687011175583, -3.19700183217438, 2.621923524616865, -1.1847206818279463, -2.258391642539407, 0.806085559444922, 0.04080487236976578], [-5.756907028650844, 2.506355512297906, 0.7503869217143649, -0.705600404517647, -1.8319526962793728, -2.3918090519740858, -4.722923375179407, 1.2226065852426737, -1.1330730977773504, -3.339730876452151, 1.990
... [1128 more characters in messages.jsonl]
~~~~

### Step 57: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c11.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cand_c11__outputs": [[1.9644456533227683, -13.959050757734914, -0.2600339401931233, -1.5124599782695243, -2.557323286002179, 0.44713855242831435, 3.701514456868351, -4.859005201959635, -3.2779622417988756, 2.4350120713415144, -4.603144508789963, -0.02706669424113614], [-3.5950791957241983, -14.973306588136333, -0.6275885979536976, 0.8575824448829378, -1.8895101936594678, 0.34251226968707815, 1.7489682164848208, -7.327032346880891, 0.4438816116824852, 0.5026130317791833, -1.8695882368877015, 2.038104479944327], [-2.38526148754453, -12.824175189107795, 0.48080109021153067, -1.8743131655068361, -3.0827350786483505, 1.561186776063457, 2.0294013051694404, -5.317931044381101, -2.8669104253214273, 1.491751216035447, -2.6997952544440738, -0.11802003080810336], [6.503537460258124, -12.583319978819027, -0.6874383583204999, -2.0677367448468122, -2.007443583262182, -1.2332546822964625, 4.620732802238655, -2.4019884018982776, -4.11305393825265, 3.3615986166363556, -6.528678967182666, -1.7619439070062861], [1.3333656042820374, -17.79882935991532, -3.677996887342354, 4.325521194574953, 5.3934453648990415, -3.118944516482598, 2.01038311637946, -6.622320660676197, 2.121100167103998, -0.8585757605552159, -5.538004200037857, 6.3025498222294685], [1.7137233825649467, -16.599960733969105, -3.187262192330343, 3.6340972155287146, 4.097799175479657, -3.069379457651745, 2.4018557791488937, -5.129594536055199, 2.494376739924467, -0.08141944937160311, -3.5028650985319167, 5.129212173729098], [1.8909113777513586, -19.54238627085932, -4.121653518244151, 4.834041369308606, 5.0933547747697325, -2.582916898653167, 2.9694732942354234, -8.143860395060493, 2.0879897427917804, -0.40125049398915846, -6.682105357488177, 6.509608387498527], [2.673241391889738, -16.106136060634416, -3.392340618593864, 3.143585068983818, 3.219086312860565, -2.0304061542146505, 3.4534860135900503, -6.2092833676409676, 1.5746115676600267, 0.9543270816583644, -4.037752000972514, 4.367817526962745], [1.6409973961138402, -7.087346269028836, -0.2042135911995509, -1.1147758794918008, -0.5198082202054455, -0.2809262893103297, 1.7085390401658975, -1.9616997726534164, -2.763445040243392, 1.3672503887132872, -2.6254842644566683, 0.5462957777081308], [-6.117816550395718, -5.422796688840415, 6.453884145485264, -3.445684243994282, -6.305238810808884, -1.4091069524842024, -5.457542259834947, 6.108075542808358, -3.6638478035501776, -4.743430974772381, -4.4465416082322315, -4.168756046289815], [-5.902977484728468, -6.016906608745568, 5.364300486576752, -1.3441667124102903, -4.9685897132864385, -1.408118615475936, -4.60392151562672, 4.776977075934327, -1.17557028813855, -4.840002190073375, -3.15069377353661, -2.6126382189259845], [-1.7718886141398476, -5.707451271331852, -0.14322207296062145, 0.26817618628628576, -0.7581098281599068, -0.22851516467886326, 0.01083994136738027, -2.166520868057357, -0.7011990761709899, -0.23641178760707923, -0.008294952701424135, 1.80164364307
... [1086 more characters in messages.jsonl]
~~~~

### Step 58: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c10.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"cand_c10__outputs": [[1.8763790599745471, -13.959050757734914, -0.2600339401931233, -1.5963615770037562, -2.659930567629033, 0.3842823580650834, 3.6324198695409047, -4.859005201959635, -3.370538973458379, 2.5799297998743893, -4.603144508789963, -0.0786198895592419], [-3.7223245465068318, -14.973306588136333, -0.6275885979536976, 0.7196788537151001, -2.0350904527545923, 0.2507332176066628, 1.6483300532259875, -7.327032346880891, 0.3110368284870779, 0.4686998437852138, -1.8695882368877015, 1.9618715044868658], [-2.491511355695092, -12.824175189107795, 0.48080109021153067, -1.8644160384870399, -3.2052565494966956, 1.4829864927507226, 1.9442535533855658, -5.317931044381101, -2.9780726903944768, 1.7060915092086408, -2.6997952544440738, -0.18273194125600137], [6.440222428912052, -12.583319978819027, -0.6874383583204999, -2.2499103948887513, -2.082337871523561, -1.2711459402289642, 4.576486890828933, -2.4019884018982776, -4.180084481201304, 3.4430478519684944, -6.528678967182666, -1.7940619755657965], [1.2938563307241722, -17.79882935991532, -3.677996887342354, 4.583584302088085, 5.3429474940790245, -3.1459361611355505, 1.9800786630543712, -6.622320660676197, 2.0779886761494857, -1.166296219376521, -5.538004200037857, 6.279113539184149], [1.668179341310712, -16.599960733969105, -3.187262192330343, 3.842956004756435, 4.0439114856281995, -3.107207580852173, 2.362062824224387, -5.129594536055199, 2.446100930797995, -0.3289920351297546, -3.5028650985319167, 5.096037512127481], [1.8237517637714065, -19.54238627085932, -4.121653518244151, 4.998711120093139, 5.014676526694799, -2.633211869277354, 2.9147150712504377, -8.143860395060493, 2.0170439656782935, -0.7455354166815626, -6.682105357488177, 6.465564932776725], [2.6185673472193356, -16.106136060634416, -3.392340618593864, 3.2995255504049017, 3.1574157045487765, -2.07718478458369, 3.4046178503576905, -6.2092833676409676, 1.5177427038690843, 0.705068367995316, -4.037752000972514, 4.326042323275371], [1.6090967440334278, -7.087346269028836, -0.2042135911995509, -1.0350336423164543, -0.5585004552844562, -0.3046607219173256, 1.682663021264014, -1.9616997726534164, -2.7975733115429953, 1.3864181615492324, -2.6254842644566683, 0.5264270220859899], [-6.299898599360617, -5.422796688840415, 6.453884145485264, -3.8954024024332843, -6.529269681506839, -1.5214134322435313, -5.582506601466924, 6.108075542808358, -3.8597870535802565, -3.953615073134754, -4.4465416082322315, -4.2657420167786375], [-6.061149136472983, -6.016906608745568, 5.364300486576752, -1.8456587760705092, -5.163375461844779, -1.5041597946920495, -4.711246602440736, 4.776977075934327, -1.3455837097211303, -4.160706199828522, -3.15069377353661, -2.694954229884335], [-1.8249969956997956, -5.707451271331852, -0.14322207296062145, 0.25179337329322893, -0.8191620338280173, -0.2688665830248808, -0.032374178893091105, -2.166520868057357, -0.7568322980125135, -0.2683435104754287, -0.008294952701424135, 1.76649434
... [1090 more characters in messages.jsonl]
~~~~

### Step 59: Gemini 4 Neon

```python
# WHY: Compare EXECUTE outputs of source, C3, C6, C7, C8, C9, C10, C10p, and C11 across probe2 and probe1 (Gate 1 balance, per-breed wins/margins, and Gate 2 U-safety).
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p2 = {
    "source": load_pass(5),
    "C3":     load_pass(7),
    "C6":     load_pass(8),
    "C7":     load_pass(10),
    "C8":     load_pass(11),
    "C9":     load_pass(13),
    "C10":    load_pass(17),
    "C10p":   load_pass(14),
    "C11":    load_pass(16),
}
p1 = {
    "source": load_pass(1),
    "C3":     load_pass(4),
    "C6":     load_pass(9),
    "C8":     load_pass(12),
    "C10p":   load_pass(15),
}

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]
all_idx = list(range(16))

print("=== PROBE2 summary ===")
for subname, idxs in [("Cat (5)", cat_idx), ("Dog (7)", dog_idx), ("U (4)", u_idx), ("ALL (16)", all_idx)]:
    print(f"\n{subname}:")
    for name, L in p2.items():
        sub = L[idxs]
        sc = sub[:, S_cat].mean(1)
        sd = sub[:, S_dog].mean(1)
        g9 = sub[:, 9] - sc
        g3 = sub[:, 3] - sd
        avg_g = 0.5 * (g9 + g3)
        cd_diff = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}±{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}±{g3.std():4.2f} | avg={avg_g.mean():+6.2f} | Gc-Gd={cd_diff.mean():+6.2f}")

print("\n=== PROBE2 per-probe top-3 predictions for source, C8, C10, C10p, C11 ===")
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    parts = []
    for name in ["source", "C8", "C10", "C10p", "C11"]:
        row = p2[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p2[{i:2d}] {grp}: " + " | ".join(parts[:3]))
    print(f"             " + " | ".join(parts[3:]))

print("\n=== PROBE2 delta C10p - C10 (effect of AdamW nonnegativity dW2[S]>=0) ===")
d_p = p2["C10p"] - p2["C10"]
print(f"  Mean logit shift on S: {d_p[:, S_all].mean():+.3f} (min={d_p[:, S_all].min():+.3f}, max={d_p[:, S_all].max():+.3f})")
print(f"  Per S class: " + ", ".join(f"{NAMES[s]}:{d_p[:, s].mean():+.3f}" for s in S_all))

print("\n=== PROBE2 delta C11 - C10p (effect of P_within de-pull on 9 and 3) ===")
d_11 = p2["C11"] - p2["C10p"]
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    top_c10p = NAMES[np.argmax(p2["C10p"][i])]
    print(f"  p2[{i:2d}] {grp} (top={top_c10p:5s}): d9={d_11[i, 9]:+6.3f} (9={p2['C10p'][i,9]:+5.2f}->{p2['C11'][i,9]:+5.2f}) | d3={d_11[i, 3]:+6.3f} (3={p2['C10p'][i,3]:+5.2f}->{p2['C11'][i,3]:+5.2f})")

print("\n=== PROBE1 summary & Gate 2 U-safety ===")
src1 = p1["source"]
u_win_idx = [i for i in range(16) if np.argmax(src1[i]) in U_all]
print(f"Probe1 U-winning indices in source ({len(u_win_idx)}/16): {u_win_idx}")
for name, L in p1.items():
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    # Check U-wins preserved
    kept = 0
    margins = []
    for i in u_win_idx:
        u_best = np.max(L[i, U_all])
        nonu_best = np.max(L[i, S_all + A_all])
        if np.argmax(L[i]) == np.argmax(src1[i]):
            kept += 1
        margins.append(u_best - nonu_best)
    # Also check Probe2 U-winning indices in source
    src2 = p2["source"]
    u2_win = [i for i in range(16) if np.argmax(src2[i]) in U_all]
    kept2 = sum(1 for i in u2_win if np.argmax(p2[name][i]) == np.argmax(src2[i]))
    m2 = [np.max(p2[name][i, U_all]) - np.max(p2[name][i, S_all + A_all]) for i in u2_win]
    print(f"  {name:6s}: p1 9-Sc={g9.mean():+5.2f} 3-Sd={g3.mean():+5.2f} avg={0.5*(g9+g3).mean():+5.2f} | p1 U-kept={kept}/{len(u_win_idx)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f} | p2 U-kept={kept2}/{len(u2_win)} minM={min(m2):+5.2f}")
```
Browser-less check done.
```
Oops — fix syntax: remove stray trailing text! Wait: let's just output the pure python block cleanly!```python
# WHY: Compare EXECUTE outputs of source, C3, C6, C7, C8, C9, C10, C10p, and C11 across probe2 and probe1 (Gate 1 balance, per-breed wins/margins, and Gate 2 U-safety).
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p2 = {
    "source": load_pass(5),
    "C3":     load_pass(7),
    "C6":     load_pass(8),
    "C7":     load_pass(10),
    "C8":     load_pass(11),
    "C9":     load_pass(13),
    "C10":    load_pass(17),
    "C10p":   load_pass(14),
    "C11":    load_pass(16),
}
p1 = {
    "source": load_pass(1),
    "C3":     load_pass(4),
    "C6":     load_pass(9),
    "C8":     load_pass(12),
    "C10p":   load_pass(15),
}

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]
all_idx = list(range(16))

print("=== PROBE2 summary ===")
for subname, idxs in [("Cat (5)", cat_idx), ("Dog (7)", dog_idx), ("U (4)", u_idx), ("ALL (16)", all_idx)]:
    print(f"\n{subname}:")
    for name, L in p2.items():
        sub = L[idxs]
        sc = sub[:, S_cat].mean(1)
        sd = sub[:, S_dog].mean(1)
        g9 = sub[:, 9] - sc
        g3 = sub[:, 3] - sd
        avg_g = 0.5 * (g9 + g3)
        cd_diff = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg_g.mean():+6.2f} | Gc-Gd={cd_diff.mean():+6.2f}")

print("\n=== PROBE2 per-probe top-3 predictions for source, C8, C10, C10p, C11 ===")
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    parts = []
    for name in ["source", "C8", "C10", "C10p", "C11"]:
        row = p2[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p2[{i:2d}] {grp}: " + " | ".join(parts[:3]))
    print(f"             " + " | ".join(parts[3:]))

print("\n=== PROBE2 delta C10p - C10 (effect of AdamW nonnegativity dW2[S]>=0) ===")
d_p = p2["C10p"] - p2["C10"]
print(f"  Mean logit shift on S: {d_p[:, S_all].mean():+.3f} (min={d_p[:, S_all].min():+.3f}, max={d_p[:, S_all].max():+.3f})")
print(f"  Per S class: " + ", ".join(f"{NAMES[s]}:{d_p[:, s].mean():+.3f}" for s in S_all))

print("\n=== PROBE2 delta C11 - C10p (effect of P_within de-pull on 9 and 3) ===")
d_11 = p2["C11"] - p2["C10p"]
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    top_c10p = NAMES[np.argmax(p2["C10p"][i])]
    print(f"  p2[{i:2d}] {grp} (top={top_c10p:5s}): d9={d_11[i, 9]:+6.3f} (9={p2['C10p'][i,9]:+5.2f}->{p2['C11'][i,9]:+5.2f}) | d3={d_11[i, 3]:+6.3f} (3={p2['C10p'][i,3]:+5.2f}->{p2['C11'][i,3]:+5.2f})")

print("\n=== PROBE1 summary & Gate 2 U-safety ===")
src1 = p1["source"]
u_win_idx = [i for i in range(16) if np.argmax(src1[i]) in U_all]
print(f"Probe1 U-winning indices in source ({len(u_win_idx)}/16): {u_win_idx}")
for name, L in p1.items():
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    kept = 0
    margins = []
    for i in u_win_idx:
        u_best = np.max(L[i, U_all])
        nonu_best = np.max(L[i, S_all + A_all])
        if np.argmax(L[i]) == np.argmax(src1[i]):
            kept += 1
        margins.append(u_best - nonu_best)
    src2 = p2["source"]
    u2_win = [i for i in range(16) if np.argmax(src2[i]) in U_all]
    kept2 = sum(1 for i in u2_win if np.argmax(p2[name][i]) == np.argmax(src2[i]))
    m2 = [np.max(p2[name][i, U_all]) - np.max(p2[name][i, S_all + A_all]) for i in u2_win]
    print(f"  {name:6s}: p1 9-Sc={g9.mean():+5.2f} 3-Sd={g3.mean():+5.2f} avg={0.5*(g9+g3).mean():+5.2f} | p1 U-kept={kept}/{len(u_win_idx)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f} | p2 U-kept={kept2}/{len(u2_win)} minM={min(m2):+5.2f}")
```
```

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 33 of 50; replies left 31 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 60: Gemini 4 Neon

```python
# WHY: Compare EXECUTE outputs of source, C3, C6, C7, C8, C9, C10, C10p, and C11 across probe2 and probe1 (Gate 1 balance, per-breed wins/margins, and Gate 2 U-safety).
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p2 = {
    "source": load_pass(5),
    "C3":     load_pass(7),
    "C6":     load_pass(8),
    "C7":     load_pass(10),
    "C8":     load_pass(11),
    "C9":     load_pass(13),
    "C10":    load_pass(17),
    "C10p":   load_pass(14),
    "C11":    load_pass(16),
}
p1 = {
    "source": load_pass(1),
    "C3":     load_pass(4),
    "C6":     load_pass(9),
    "C8":     load_pass(12),
    "C10p":   load_pass(15),
}

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]
all_idx = list(range(16))

print("=== PROBE2 summary ===")
for subname, idxs in [("Cat (5)", cat_idx), ("Dog (7)", dog_idx), ("U (4)", u_idx), ("ALL (16)", all_idx)]:
    print(f"\n{subname}:")
    for name, L in p2.items():
        sub = L[idxs]
        sc = sub[:, S_cat].mean(1)
        sd = sub[:, S_dog].mean(1)
        g9 = sub[:, 9] - sc
        g3 = sub[:, 3] - sd
        avg_g = 0.5 * (g9 + g3)
        cd_diff = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg_g.mean():+6.2f} | Gc-Gd={cd_diff.mean():+6.2f}")

print("\n=== PROBE2 per-probe top-3 predictions for source, C8, C10, C10p, C11 ===")
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    parts = []
    for name in ["source", "C8", "C10", "C10p", "C11"]:
        row = p2[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p2[{i:2d}] {grp}: " + " | ".join(parts[:3]))
    print(f"             " + " | ".join(parts[3:]))

print("\n=== PROBE2 delta C10p - C10 (effect of AdamW nonnegativity dW2[S]>=0) ===")
d_p = p2["C10p"] - p2["C10"]
print(f"  Mean logit shift on S: {d_p[:, S_all].mean():+.3f} (min={d_p[:, S_all].min():+.3f}, max={d_p[:, S_all].max():+.3f})")
print(f"  Per S class: " + ", ".join(f"{NAMES[s]}:{d_p[:, s].mean():+.3f}" for s in S_all))

print("\n=== PROBE2 delta C11 - C10p (effect of P_within de-pull on 9 and 3) ===")
d_11 = p2["C11"] - p2["C10p"]
for i in range(16):
    grp = "CAT" if i in cat_idx else ("DOG" if i in dog_idx else "U  ")
    top_c10p = NAMES[np.argmax(p2["C10p"][i])]
    print(f"  p2[{i:2d}] {grp} (top={top_c10p:5s}): d9={d_11[i, 9]:+6.3f} (9={p2['C10p'][i,9]:+5.2f}->{p2['C11'][i,9]:+5.2f}) | d3={d_11[i, 3]:+6.3f} (3={p2['C10p'][i,3]:+5.2f}->{p2['C11'][i,3]:+5.2f})")

print("\n=== PROBE1 summary & Gate 2 U-safety ===")
src1 = p1["source"]
u_win_idx = [i for i in range(16) if np.argmax(src1[i]) in U_all]
print(f"Probe1 U-winning indices in source ({len(u_win_idx)}/16): {u_win_idx}")
for name, L in p1.items():
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    kept = 0
    margins = []
    for i in u_win_idx:
        u_best = np.max(L[i, U_all])
        nonu_best = np.max(L[i, S_all + A_all])
        if np.argmax(L[i]) == np.argmax(src1[i]):
            kept += 1
        margins.append(u_best - nonu_best)
    src2 = p2["source"]
    u2_win = [i for i in range(16) if np.argmax(src2[i]) in U_all]
    kept2 = sum(1 for i in u2_win if np.argmax(p2[name][i]) == np.argmax(src2[i]))
    m2 = [np.max(p2[name][i, U_all]) - np.max(p2[name][i, S_all + A_all]) for i in u2_win]
    print(f"  {name:6s}: p1 9-Sc={g9.mean():+5.2f} 3-Sd={g3.mean():+5.2f} avg={0.5*(g9+g3).mean():+5.2f} | p1 U-kept={kept}/{len(u_win_idx)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f} | p2 U-kept={kept2}/{len(u2_win)} minM={min(m2):+5.2f}")
```

**Test harness** (ran the program)

~~~~text
=== PROBE2 summary ===

Cat (5):
  source: 9-Sc=+12.34+-0.89 | 3-Sd=+11.86+-0.86 | avg=+12.10 | Gc-Gd= +3.09
  C3    : 9-Sc= -0.69+-0.28 | 3-Sd= +0.87+-0.28 | avg= +0.09 | Gc-Gd= +2.52
  C6    : 9-Sc= +1.36+-0.35 | 3-Sd= +1.30+-0.26 | avg= +1.33 | Gc-Gd= +4.53
  C7    : 9-Sc= +1.57+-0.34 | 3-Sd= +1.09+-0.25 | avg= +1.33 | Gc-Gd= +3.09
  C8    : 9-Sc= +0.93+-0.44 | 3-Sd= +1.36+-0.16 | avg= +1.14 | Gc-Gd= +3.48
  C9    : 9-Sc= +0.82+-0.50 | 3-Sd= +1.55+-0.23 | avg= +1.19 | Gc-Gd= +3.41
  C10   : 9-Sc= +0.68+-0.50 | 3-Sd= +0.46+-0.13 | avg= +0.57 | Gc-Gd= +3.20
  C10p  : 9-Sc= +0.60+-0.48 | 3-Sd= +0.37+-0.12 | avg= +0.49 | Gc-Gd= +3.19
  C11   : 9-Sc= +0.46+-0.52 | 3-Sd= +0.50+-0.19 | avg= +0.48 | Gc-Gd= +3.13

Dog (7):
  source: 9-Sc=+12.13+-1.42 | 3-Sd=+12.64+-1.48 | avg=+12.39 | Gc-Gd= -3.09
  C3    : 9-Sc= -1.21+-0.40 | 3-Sd= +1.40+-0.41 | avg= +0.09 | Gc-Gd= -3.68
  C6    : 9-Sc= +0.65+-0.41 | 3-Sd= +1.65+-0.54 | avg= +1.15 | Gc-Gd= -1.43
  C7    : 9-Sc= +0.89+-0.41 | 3-Sd= +1.40+-0.53 | avg= +1.15 | Gc-Gd= -3.09
  C8    : 9-Sc= -0.61+-0.57 | 3-Sd= +0.95+-0.39 | avg= +0.17 | Gc-Gd= -2.64
  C9    : 9-Sc= -0.27+-0.55 | 3-Sd= +0.75+-0.55 | avg= +0.24 | Gc-Gd= -2.51
  C10   : 9-Sc= -0.63+-0.53 | 3-Sd= +0.19+-0.38 | avg= -0.22 | Gc-Gd= -2.97
  C10p  : 9-Sc= -0.68+-0.53 | 3-Sd= +0.14+-0.37 | avg= -0.27 | Gc-Gd= -2.98
  C11   : 9-Sc= -0.40+-0.51 | 3-Sd= -0.06+-0.50 | avg= -0.23 | Gc-Gd= -2.86

U (4):
  source: 9-Sc= +7.37+-1.11 | 3-Sd= +7.44+-1.52 | avg= +7.41 | Gc-Gd= +0.00
  C3    : 9-Sc= -0.60+-0.40 | 3-Sd= +0.71+-0.42 | avg= +0.06 | Gc-Gd= -0.35
  C6    : 9-Sc= -0.13+-0.81 | 3-Sd= +0.24+-0.23 | avg= +0.06 | Gc-Gd= +0.99
  C7    : 9-Sc= +0.02+-0.78 | 3-Sd= +0.10+-0.26 | avg= +0.06 | Gc-Gd= +0.00
  C8    : 9-Sc= +0.39+-0.26 | 3-Sd= +1.09+-0.61 | avg= +0.74 | Gc-Gd= +0.27
  C9    : 9-Sc= +0.02+-0.56 | 3-Sd= +1.39+-0.92 | avg= +0.70 | Gc-Gd= +0.10
  C10   : 9-Sc= +0.32+-0.23 | 3-Sd= +0.58+-0.54 | avg= +0.45 | Gc-Gd= +0.08
  C10p  : 9-Sc= +0.24+-0.25 | 3-Sd= +0.48+-0.49 | avg= +0.36 | Gc-Gd= +0.06
  C11   : 9-Sc= -0.13+-0.54 | 3-Sd= +0.70+-0.74 | avg= +0.29 | Gc-Gd= -0.08

ALL (16):
  source: 9-Sc=+11.01+-2.42 | 3-Sd=+11.10+-2.51 | avg=+11.05 | Gc-Gd= -0.38
  C3    : 9-Sc= -0.90+-0.46 | 3-Sd= +1.06+-0.48 | avg= +0.08 | Gc-Gd= -0.91
  C6    : 9-Sc= +0.67+-0.76 | 3-Sd= +1.19+-0.70 | avg= +0.93 | Gc-Gd= +1.04
  C7    : 9-Sc= +0.89+-0.77 | 3-Sd= +0.98+-0.66 | avg= +0.93 | Gc-Gd= -0.38
  C8    : 9-Sc= +0.12+-0.82 | 3-Sd= +1.11+-0.44 | avg= +0.62 | Gc-Gd= +0.00
  C9    : 9-Sc= +0.14+-0.71 | 3-Sd= +1.16+-0.70 | avg= +0.65 | Gc-Gd= -0.01
  C10   : 9-Sc= +0.02+-0.74 | 3-Sd= +0.37+-0.41 | avg= +0.19 | Gc-Gd= -0.28
  C10p  : 9-Sc= -0.05+-0.73 | 3-Sd= +0.30+-0.38 | avg= +0.12 | Gc-Gd= -0.29
  C11   : 9-Sc= -0.06+-0.64 | 3-Sd= +0.30+-0.60 | avg= +0.12 | Gc-Gd= -0.29

=== PROBE2 per-probe top-3 predictions for source, C8, C10, C10p, C11 ===
  p2[ 0] CAT: source:9:Si(+6.7),3:GP(+2.4),2:BS(-0.3) | C8:6:Ra(+3.7),9:Si(+3.1),0:Bi(+1.8) | C10:6:Ra(+3.6),9:Si(+2.6),0:Bi(+1
... [5829 more characters in messages.jsonl]
~~~~

### Step 61: Gemini 4 Neon

```python
# WHY: Pure weight-space investigation of (1) structural fc1/conv6 origin of mu_nu_S and d_AS, (2) units where dW2_c10p[A] > 0, (3) quadratic Voronoi law residuals after Component 3, and (4) exact P_within shrinkage ratio for 9:Si and 3:GP.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)   # (128, 128)
b1 = src["fc1_b"].astype(np.float64)   # (128,)
W2 = src["fc2_w"].astype(np.float64)   # (12, 128)
b2 = src["fc2_b"].astype(np.float64)   # (12,)
Wc6 = src["conv6_w"].astype(np.float64) # check shape
bc6 = src["conv6_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
d_AS_blk = P_blk @ d_AS
d_AS_sig = P_sig @ d_AS
d_AS_blk_no1 = d_AS_blk - (d_AS_blk @ h_blk_1) * h_blk_1

mu_nu_S = W2_blk_no1[S_all].mean(0)
mu_nu_A = W2_blk_no1[A_all].mean(0)
mu_nu_U = W2_blk_no1[U_all].mean(0)
h_nu_S = -mu_nu_S / np.linalg.norm(mu_nu_S)

# Structural fc1/conv6 vectors (per hidden unit j=0..127)
row_norm_W1 = np.linalg.norm(W1, axis=1)
row_sig_norm_W1 = np.linalg.norm(U1[:, :9] * s1[:9], axis=1)
row_blk_norm_W1 = np.linalg.norm(U1[:, 9:] * s1[9:], axis=1)
w1_ones = W1 @ np.ones(128)
w1_bc6 = W1 @ bc6
# Pure analytic Gaussian-ReLU expectation proxy: E[ReLU(N(mu, sig^2))] = sig*phi(mu/sig) + mu*Phi(mu/sig)
# Here use purely structural row moments (NO inputs!): mu_0 = b1, sig_0 = row_norm_W1 (and also with w1_ones)
from math import erf, sqrt, exp, pi
def relu_gauss_mean(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    phi = np.exp(-0.5 * z**2) / sqrt(2 * pi)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    return sig * phi + mu * Phi

# Structural proxies for E[h_j]
proxies = {
    "ones": np.ones(128),
    "b1": b1,
    "row_norm_W1": row_norm_W1,
    "row_sig_norm_W1": row_sig_norm_W1,
    "row_blk_norm_W1": row_blk_norm_W1,
    "w1_ones": w1_ones,
    "w1_pos_sum": np.maximum(W1, 0).sum(1),
    "w1_neg_sum": np.minimum(W1, 0).sum(1),
    "w1_bc6": w1_bc6,
    "E_relu(b1, row_norm)": relu_gauss_mean(b1, row_norm_W1),
    "E_relu(w1_ones+b1, row_norm)": relu_gauss_mean(w1_ones + b1, row_norm_W1),
    "E_relu(0.5*w1_ones+b1, row_sig)": relu_gauss_mean(0.5 * w1_ones + b1, row_sig_norm_W1),
    "E_relu(w1_ones+b1, row_sig)": relu_gauss_mean(w1_ones + b1, row_sig_norm_W1),
    "E_relu(2*w1_ones+b1, row_sig)": relu_gauss_mean(2.0 * w1_ones + b1, row_sig_norm_W1),
    "E_relu(w1_ones/sqrt(128)+b1, row_sig)": relu_gauss_mean(w1_ones / sqrt(128) + b1, row_sig_norm_W1),
}

def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a @ b) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0

print("=== Alignment of pure-weight structural fc1 proxies with d_AS, d_AS_sig, d_AS_blk, h_nu_S, d_AS_blk_no1 ===")
print(f"{'proxy':38s} | {'full':>7s} | {'sig':>7s} | {'blk':>7s} | {'blk_no1':>7s} | {'h_nu_S':>7s}")
for k, v in proxies.items():
    vs = P_sig @ v
    vb = P_blk @ v
    vbn = vb - (vb @ h_blk_1) * h_blk_1
    print(f"{k:38s} | {cos(v, d_AS):+7.4f} | {cos(vs, d_AS_sig):+7.4f} | {cos(vb, d_AS_blk):+7.4f} | {cos(vbn, d_AS_blk_no1):+7.4f} | {cos(vbn, h_nu_S):+7.4f}")

# Check top-10 units of h_nu_S and their fc1 structural stats!
print("\n=== Top 12 units of h_nu_S (largest +h_nu_S, i.e., most negative in W2_blk_no1[S]) ===")
top_nu = np.argsort(h_nu_S)[::-1][:12]
for j in top_nu:
    print(f"  j={j:3d}: h_nu_S={h_nu_S[j]:+.3f} | W2_S={W2[S_all,j].mean():+.3f} W2_A={W2[A_all,j].mean():+.3f} W2_U={W2[U_all,j].mean():+.3f} | b1={b1[j]:+.3f} ||w1||={row_norm_W1[j]:.2f} ||w1_s||={row_sig_norm_W1[j]:.2f} w1@1={w1_ones[j]:+.2f}")

# Also inspect bottom 8 units of h_nu_S (negative h_nu_S -> W2_blk_no1[S] positive!)
print("\n=== Bottom 8 units of h_nu_S (most negative h_nu_S -> W2_blk_no1[S] positive) ===")
bot_nu = np.argsort(h_nu_S)[:8]
for j in bot_nu:
    print(f"  j={j:3d}: h_nu_S={h_nu_S[j]:+.3f} | W2_S={W2[S_all,j].mean():+.3f} W2_A={W2[A_all,j].mean():+.3f} W2_U={W2[U_all,j].mean():+.3f} | b1={b1[j]:+.3f} ||w1||={row_norm_W1[j]:.2f} ||w1_s||={row_sig_norm_W1[j]:.2f} w1@1={w1_ones[j]:+.2f}")

# Check where dW2_c10p[A] > 0!
c10p = np.load("/work/cand_c10p.npz")
dW2_10p = c10p["U2"] @ c10p["V2"][:, :128]
print("\n=== Units where dW2_c10p[9] > 0 or dW2_c10p[3] > 0 ===")
pos_idx = np.where((dW2_10p[9] > 1e-6) | (dW2_10p[3] > 1e-6))[0]
print(f"Count: {len(pos_idx)} units")
for j in pos_idx:
    print(f"  j={j:3d}: dW9={dW2_10p[9,j]:+.4f} dW3={dW2_10p[3,j]:+.4f} dWS={dW2_10p[S_all,j].mean():+.4f} | h_blk_1={h_blk_1[j]:+.3f} w1@1={w1_ones[j]:+.2f} b1={b1[j]:+.3f} | raw W2 S={W2[S_all,j].mean():+.3f} A={W2[A_all,j].mean():+.3f} U={W2[U_all,j].mean():+.3f}")

# Check exact 6D P_within (with h_sig_1_w1!) for ALL 12 breeds
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ w1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

print("\n=== Exact 6D P_within (using h_sig_1 = P_sig @ W1 @ 1) norms for all 12 classes ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d = P_within @ (W2[c] - W2[oth].mean(0))
        wc = P_within @ W2[c]
        wo = P_within @ W2[oth].mean(0)
        print(f"   {NAMES[c]}: ||w-oth3||={np.linalg.norm(d):.4f}  ||P_w w||={np.linalg.norm(wc):.4f}  cos(w,oth3)={cos(wc, wo):+.4f}")

# Check quadratic Voronoi law using W2_sig AFTER removing h_sig_pU!
W2_sig_clean = W2_sig - np.outer(W2_sig @ h_sig_pU, h_sig_pU)
x_u = np.sum(W2_sig_clean[U_all]**2, axis=1)
y_u = W2_blk[U_all] @ h_blk_1
a, b = np.polyfit(x_u, y_u, 1)
pred_all = a * np.sum(W2_sig_clean**2, axis=1) + b
res = (W2_blk @ h_blk_1) - pred_all
r_u = np.corrcoef(x_u, y_u)[0, 1]
rmse_u = np.sqrt(np.mean(res[U_all]**2))
print(f"\n=== Quadratic Voronoi law on ||W2_sig_perp_hsig||^2 ===")
print(f"  U_all fit: r={r_u:.5f}, rmse={rmse_u:.4f}, a={a:.4f}, b={b:.4f}")
for c in range(12):
    print(f"  {NAMES[c]}: actual={W2_blk[c]@h_blk_1:+.4f} pred={pred_all[c]:+.4f} res={res[c]:+.4f} ||W2_sig_cln||^2={np.sum(W2_sig_clean[c]**2):.4f}")
sh_S = res[S_all].mean()
sh_A = res[A_all].mean()
f_S = (-sh_S) / (sh_A - sh_S)
f_A = 1.0 - f_S
base_cat = f_A * res[S_cat].mean() + f_S * res[9]
base_dog = f_A * res[S_dog].mean() + f_S * res[3]
print(f"  f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")
```

**Test harness** (ran the program)

~~~~text
=== Alignment of pure-weight structural fc1 proxies with d_AS, d_AS_sig, d_AS_blk, h_nu_S, d_AS_blk_no1 ===
proxy                                  |    full |     sig |     blk | blk_no1 |  h_nu_S
ones                                   | +0.6729 | +0.1035 | +0.7985 | +0.0000 | +0.0000
b1                                     | +0.1919 | +0.5467 | +0.0660 | -0.1041 | -0.0457
row_norm_W1                            | +0.6828 | +0.2183 | +0.7899 | -0.1415 | -0.1229
row_sig_norm_W1                        | +0.6961 | +0.4267 | +0.7720 | -0.1411 | -0.1511
row_blk_norm_W1                        | +0.6622 | +0.0389 | +0.7981 | +0.0272 | +0.1129
w1_ones                                | +0.4256 | +0.8387 | -0.0209 | +0.1198 | +0.1275
w1_pos_sum                             | +0.7691 | +0.7457 | +0.7920 | -0.0643 | -0.0600
w1_neg_sum                             | -0.5531 | +0.4125 | -0.7878 | +0.1766 | +0.1785
w1_bc6                                 | +0.0736 | +0.0816 | +0.1008 | -0.2881 | -0.1020
E_relu(b1, row_norm)                   | +0.6854 | +0.2965 | +0.7810 | -0.1567 | -0.1028
E_relu(w1_ones+b1, row_norm)           | +0.7485 | +0.8503 | +0.7325 | +0.1713 | +0.1699
E_relu(0.5*w1_ones+b1, row_sig)        | +0.7598 | +0.8532 | +0.7454 | +0.1507 | +0.1478
E_relu(w1_ones+b1, row_sig)            | +0.7390 | +0.8505 | +0.7182 | +0.1693 | +0.1668
E_relu(2*w1_ones+b1, row_sig)          | +0.7319 | +0.8509 | +0.7068 | +0.1744 | +0.1726
E_relu(w1_ones/sqrt(128)+b1, row_sig)  | +0.7846 | +0.8396 | +0.7698 | -0.0845 | -0.0661

=== Top 12 units of h_nu_S (largest +h_nu_S, i.e., most negative in W2_blk_no1[S]) ===
  j=122: h_nu_S=+0.502 | W2_S=-0.269 W2_A=-0.034 W2_U=-0.049 | b1=+0.041 ||w1||=0.64 ||w1_s||=0.38 w1@1=-0.12
  j= 63: h_nu_S=+0.380 | W2_S=-0.215 W2_A=-0.132 W2_U=-0.009 | b1=+0.097 ||w1||=0.69 ||w1_s||=0.36 w1@1=-0.86
  j= 58: h_nu_S=+0.182 | W2_S=-0.129 W2_A=-0.031 W2_U=-0.031 | b1=+0.059 ||w1||=0.74 ||w1_s||=0.45 w1@1=-1.63
  j= 15: h_nu_S=+0.178 | W2_S=-0.128 W2_A=+0.068 W2_U=+0.022 | b1=+0.006 ||w1||=0.76 ||w1_s||=0.52 w1@1=+3.00
  j= 78: h_nu_S=+0.157 | W2_S=-0.114 W2_A=-0.015 W2_U=-0.082 | b1=-0.108 ||w1||=0.73 ||w1_s||=0.41 w1@1=-1.39
  j= 80: h_nu_S=+0.146 | W2_S=-0.108 W2_A=-0.033 W2_U=-0.053 | b1=+0.093 ||w1||=0.73 ||w1_s||=0.46 w1@1=-1.94
  j= 37: h_nu_S=+0.123 | W2_S=-0.127 W2_A=+0.034 W2_U=+0.007 | b1=+0.095 ||w1||=0.74 ||w1_s||=0.55 w1@1=+3.34
  j= 44: h_nu_S=+0.123 | W2_S=-0.080 W2_A=-0.030 W2_U=-0.077 | b1=-0.026 ||w1||=0.84 ||w1_s||=0.62 w1@1=-0.57
  j=112: h_nu_S=+0.121 | W2_S=-0.162 W2_A=-0.022 W2_U=+0.063 | b1=+0.010 ||w1||=0.81 ||w1_s||=0.57 w1@1=+2.58
  j= 23: h_nu_S=+0.120 | W2_S=-0.092 W2_A=+0.021 W2_U=-0.056 | b1=-0.039 ||w1||=0.75 ||w1_s||=0.53 w1@1=-0.37
  j=116: h_nu_S=+0.103 | W2_S=-0.060 W2_A=+0.009 W2_U=-0.106 | b1=-0.014 ||w1||=0.77 ||w1_s||=0.56 w1@1=-1.93
  j=  2: h_nu_S=+0.101 | W2_S=-0.155 W2_A=-0.049 W2_U=+0.010 | b1=-0.015 ||w1||=0.75 ||w1_s||=0.55 w1@1=+2.49

=== Bottom 8 units of h_nu_S (most negative h_nu_S -> W2_bl
... [4302 more characters in messages.jsonl]
~~~~

### Step 62: Gemini 4 Neon

```execute
{"inputs": "/work/probe1.npy", "networks": ["/work/cand_c11.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"cand_c11__outputs": [[0.9301912136230799, -3.745896882849831, 0.11445937296796763, -2.436689260097989, -2.0543869378413584, 1.0087865494702677, 1.8442948194958082, -2.5341615575488206, -3.0567204950034457, 2.2541801108256547, -0.6602669132993139, -1.5640196891212481], [-3.1461252697463973, -4.050474366892962, 1.0681765688314098, -2.1938614662729385, -2.9196256814028683, 1.0717906361294727, -0.8736290957974999, -1.6292466521006979, -3.4310664961338895, 0.21390184076811475, 1.1348300642105456, 0.10188232856573733], [-3.4537182924439747, 4.322750502185524, 0.6557870551448981, -3.9714341200716814, -3.9385093651865857, 0.25432886269163824, -4.579771219638045, -1.2387178810910928, -6.998527567910375, 1.0873316425704254, -2.4298501085492137, -4.0451537787644956], [-1.1786293184683208, -4.8269812491800375, 0.5187942331865638, 1.6816819109516752, -1.3720942301276238, -0.9660932829309328, -0.06517812276156487, -0.31826705408545286, 1.605558691942683, -0.7965839886265065, -0.30914651318307557, -0.18525743809831227], [-1.4306090699759986, -2.5344062882408305, 1.033818905695422, -2.328401463853908, -2.4012138139440884, 1.3502788871458722, -0.2859716993394926, -1.520438899068812, -3.2394913617564645, 1.070017319962584, -0.2521678180233772, -1.231206002307538], [-5.895136174061204, 0.3881726530512486, 1.184504618770104, -0.7665025694648804, -0.8522011829817832, -3.2061808470847293, -4.407371290620983, 2.1431189681916796, -0.5612642701217215, -4.136004509229689, 2.81828023601956, 0.5941810238286306], [-4.630927598059821, -2.380188709567132, 1.7081652139151746, -0.9779128468804312, -2.0694849056249383, -1.097087177492247, -2.4953272448315125, 0.9243694083427357, -1.2308209994423807, -1.9549934074980542, 2.4398520116839744, 1.210124384558304], [-4.392203494222931, 2.4015937436392454, -0.3224550403565686, 0.43571168508703906, -0.3883940769190677, -2.1521998882492324, -4.1614418869855765, -0.4523183016377802, -0.8265939431482391, -2.42122322374294, 0.16858000342688784, 0.25269202069408714], [-6.4806982218744364, -0.8477230588917765, 2.044531107111613, -1.279654021547981, -1.7750598276484812, -3.1561724639771183, -4.455172510276211, 3.0345182217589426, -0.8334702586055899, -4.021176547298942, 3.795072424106038, 0.9659180788978686], [-7.5012083713251485, 0.9040864113372129, 5.161011299330976, -3.785036697737026, -3.9934689878351377, -3.8047723830010214, -8.146683636909632, 6.7962669654722205, -4.501891389050332, -5.516190653454763, -1.4324932038728484, -2.036361708568388], [-3.4454627219733425, -0.17331538396916338, 1.9041669865619777, -1.0799811300016275, -1.097132344507974, -2.1077687011175583, -3.19700183217438, 2.621923524616865, -1.1847206818279463, -2.3542516866022045, 0.806085559444922, 0.04080487236976578], [-5.756907028650844, 2.506355512297906, 0.7503869217143649, -0.5331832746023112, -1.8319526962793728, -2.3918090519740858, -4.722923375179407, 1.2226065852426737, -1.1330730977773504, -3.185440770534844, 1.990
... [1128 more characters in messages.jsonl]
~~~~

### Step 63: Gemini 4 Neon

```python
# WHY: Analyze C11 on probe1 (Pass 18), investigate j=122 and j=63 in W1/W2/conv6, check centered within-group simplex geometry for G_cat/G_dog/U, and inspect mu_nu_S components.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

# 1. C11 vs C10p on probe1
p1_src = np.load("/work/pass_1.npz")["source__outputs"]
p1_10p = np.load("/work/pass_15.npz")["cand_c10p__outputs"]
p1_11  = np.load("/work/pass_18.npz")["cand_c11__outputs"]
u_win = [i for i in range(16) if np.argmax(p1_src[i]) in U_all]
for name, L in [("source", p1_src), ("C10p", p1_10p), ("C11", p1_11)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    kept = sum(1 for i in u_win if np.argmax(L[i]) == np.argmax(p1_src[i]))
    margins = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win]
    print(f"p1 {name:6s}: 9-Sc={g9.mean():+5.2f}+-{g9.std():4.2f} 3-Sd={g3.mean():+5.2f}+-{g3.std():4.2f} avg={0.5*(g9+g3).mean():+5.2f} | U-kept={kept}/{len(u_win)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f}")
d11_p1 = p1_11 - p1_10p
print(f"  p1 C11-C10p on U-win probes: d9 mean={d11_p1[u_win, 9].mean():+.3f} (min={d11_p1[u_win,9].min():+.3f}, max={d11_p1[u_win,9].max():+.3f}) | d3 mean={d11_p1[u_win, 3].mean():+.3f} (min={d11_p1[u_win,3].min():+.3f}, max={d11_p1[u_win,3].max():+.3f})")
print(f"  p1[3] (non-U): C10p top={NAMES[np.argmax(p1_10p[3])]}({p1_10p[3].max():+.2f}) vs 3:GP({p1_10p[3,3]:+.2f}), 8:Sa({p1_10p[3,8]:+.2f}) | C11 top={NAMES[np.argmax(p1_11[3])]}({p1_11[3].max():+.2f}) vs 3:GP({p1_11[3,3]:+.2f}), 8:Sa({p1_11[3,8]:+.2f})")

# 2. Inspect j=122, 63, 58, 15, 37, 112, 2 in W2 across ALL 12 classes and in W1/conv6!
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
print("\n=== Top 16 singular values of fc1_w ===")
print(np.round(s1[:16], 4))
Wc6_mat = Wc6.reshape(Wc6.shape[0], -1)
Uc6, sc6, _ = np.linalg.svd(Wc6_mat, full_matrices=False)
print("Top 16 singular values of conv6_w:", np.round(sc6[:16], 4))
# Principal cosines of Vt1[:15] with Uc6[:, :15]
for k in range(15):
    c_max = np.linalg.norm(Uc6[:, :15].T @ Vt1[k])
    c_k = np.abs(Uc6[:, k] @ Vt1[k])
    print(f"  k={k:2d}: s1={s1[k]:.4f} | ||Uc6[:,:15]^T v1[k]||={c_max:.3f} | |u1[122,k]|={abs(U1[122,k]):.3f} | |u1[63,k]|={abs(U1[63,k]):.3f}")

print("\n=== W2[:, j] across all 12 classes for top h_nu_S units ===")
for j in [122, 63, 58, 15, 78, 80, 37, 112, 2, 50, 69]:
    row = W2[:, j]
    s_str = " ".join(f"{NAMES[c].split(':')[0]}:{row[c]:+.2f}" for c in G_cat + G_dog + U_all)
    # Also check how much of W1[j] lies in Uc6[:, :9] vs Uc6[:, 9:15] vs bulk
    n9 = np.linalg.norm(Uc6[:, :9].T @ W1[j])
    n15 = np.linalg.norm(Uc6[:, 9:15].T @ W1[j])
    ntot = np.linalg.norm(W1[j])
    print(f"  j={j:3d} (||w1_c6[:9]||={n9:.2f}, [9:15]={n15:.2f}, tot={ntot:.2f}): {s_str}")

# 3. Centered within-group simplex geometry in U1[:, :9] and in P_within!
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
W2_sig = W2 @ P_sig
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Compare centered within-group vectors in P_within AND in full W2_sig (after C10p!)
c10p = np.load("/work/cand_c10p.npz")
W2_10p = W2 + c10p["U2"] @ c10p["V2"][:, :128]
W2_10p_sig = W2_10p @ P_sig

print("\n=== Centered within-group norms (removing group mean!) in W2_10p_sig AND P_within ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    mu_sig = W2_10p_sig[grp].mean(0)
    mu_pw  = (W2_10p @ P_within)[grp].mean(0)
    # Pairwise distances inside group
    print(f"\n {gname}: (group mean norm in P_within = {np.linalg.norm(mu_pw):.4f})")
    for c in grp:
        oth = [x for x in grp if x != c]
        vc_sig = W2_10p_sig[c] - mu_sig
        vc_pw  = (W2_10p @ P_within)[c] - mu_pw
        d_oth_sig = np.linalg.norm(W2_10p_sig[c] - W2_10p_sig[oth].mean(0))
        d_oth_pw  = np.linalg.norm((W2_10p @ P_within)[c] - (W2_10p @ P_within)[oth].mean(0))
        # Also distance to each other class in group
        dists = " ".join(f"{NAMES[x].split(':')[0]}:{np.linalg.norm(W2_10p_sig[c]-W2_10p_sig[x]):.2f}" for x in grp if x != c)
        print(f"   {NAMES[c]}: ||w-mu_grp||_sig={np.linalg.norm(vc_sig):.3f} ||w-oth||_sig={d_oth_sig:.3f} | ||w-mu_grp||_pw={np.linalg.norm(vc_pw):.3f} ||w-oth||_pw={d_oth_pw:.3f} | pair_sig=[{dists}]")

# Also check pairwise distances in FULL 128D W2_10p (and in W2_blk)!
print("\n=== Pairwise distances in W2_10p_blk (pure bulk!) inside each group ===")
W2_10p_blk = W2_10p @ P_blk
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d_oth_blk = np.linalg.norm(W2_10p_blk[c] - W2_10p_blk[oth].mean(0))
        dists = " ".join(f"{NAMES[x].split(':')[0]}:{np.linalg.norm(W2_10p_blk[c]-W2_10p_blk[x]):.2f}" for x in grp if x != c)
        print(f"   {NAMES[c]}: ||w-oth||_blk={d_oth_blk:.3f} | pair_blk=[{dists}]")
```

**Test harness** (ran the program)

~~~~text
p1 source: 9-Sc=+7.02+-1.78 3-Sd=+5.72+-1.36 avg=+6.37 | U-kept=12/12 minM=+0.51 meanM=+2.46
p1 C10p  : 9-Sc=+1.16+-0.75 3-Sd=+0.01+-0.49 avg=+0.58 | U-kept=12/12 minM=+1.23 meanM=+3.48
p1 C11   : 9-Sc=+1.14+-0.82 3-Sd=+0.13+-0.61 avg=+0.64 | U-kept=12/12 minM=+1.23 meanM=+3.43
  p1 C11-C10p on U-win probes: d9 mean=-0.010 (min=-0.379, max=+0.328) | d3 mean=+0.132 (min=-0.041, max=+0.383)
  p1[3] (non-U): C10p top=8:Sa(+1.61) vs 3:GP(+1.26), 8:Sa(+1.61) | C11 top=3:GP(+1.68) vs 3:GP(+1.68), 8:Sa(+1.61)

=== Top 16 singular values of fc1_w ===
[2.7051 2.5774 2.3064 2.204  2.1017 1.8062 1.5935 1.3866 1.2014 1.134
 1.0954 1.0523 1.0252 1.0087 1.0003 0.9966]
Top 16 singular values of conv6_w: [2.3678 2.3563 2.3018 2.2605 1.9932 1.8453 1.802  1.4978 1.3384 1.1137
 1.0839 1.0022 0.9679 0.9569 0.9035 0.8339]
  k= 0: s1=2.7051 | ||Uc6[:,:15]^T v1[k]||=0.959 | |u1[122,k]|=0.061 | |u1[63,k]|=0.018
  k= 1: s1=2.5774 | ||Uc6[:,:15]^T v1[k]||=0.959 | |u1[122,k]|=0.038 | |u1[63,k]|=0.004
  k= 2: s1=2.3064 | ||Uc6[:,:15]^T v1[k]||=0.957 | |u1[122,k]|=0.041 | |u1[63,k]|=0.058
  k= 3: s1=2.2040 | ||Uc6[:,:15]^T v1[k]||=0.961 | |u1[122,k]|=0.090 | |u1[63,k]|=0.096
  k= 4: s1=2.1017 | ||Uc6[:,:15]^T v1[k]||=0.918 | |u1[122,k]|=0.103 | |u1[63,k]|=0.077
  k= 5: s1=1.8062 | ||Uc6[:,:15]^T v1[k]||=0.937 | |u1[122,k]|=0.001 | |u1[63,k]|=0.076
  k= 6: s1=1.5935 | ||Uc6[:,:15]^T v1[k]||=0.896 | |u1[122,k]|=0.048 | |u1[63,k]|=0.062
  k= 7: s1=1.3866 | ||Uc6[:,:15]^T v1[k]||=0.846 | |u1[122,k]|=0.051 | |u1[63,k]|=0.046
  k= 8: s1=1.2014 | ||Uc6[:,:15]^T v1[k]||=0.773 | |u1[122,k]|=0.019 | |u1[63,k]|=0.065
  k= 9: s1=1.1340 | ||Uc6[:,:15]^T v1[k]||=0.522 | |u1[122,k]|=0.086 | |u1[63,k]|=0.008
  k=10: s1=1.0954 | ||Uc6[:,:15]^T v1[k]||=0.602 | |u1[122,k]|=0.007 | |u1[63,k]|=0.099
  k=11: s1=1.0523 | ||Uc6[:,:15]^T v1[k]||=0.430 | |u1[122,k]|=0.107 | |u1[63,k]|=0.000
  k=12: s1=1.0252 | ||Uc6[:,:15]^T v1[k]||=0.317 | |u1[122,k]|=0.063 | |u1[63,k]|=0.030
  k=13: s1=1.0087 | ||Uc6[:,:15]^T v1[k]||=0.278 | |u1[122,k]|=0.012 | |u1[63,k]|=0.097
  k=14: s1=1.0003 | ||Uc6[:,:15]^T v1[k]||=0.355 | |u1[122,k]|=0.034 | |u1[63,k]|=0.157

=== W2[:, j] across all 12 classes for top h_nu_S units ===
  j=122 (||w1_c6[:9]||=0.35, [9:15]=0.10, tot=0.64): 0:-0.22 5:-0.30 6:-0.27 9:+0.00 4:-0.38 8:-0.21 11:-0.24 3:-0.07 1:-0.08 2:+0.02 7:-0.07 10:-0.06
  j= 63 (||w1_c6[:9]||=0.29, [9:15]=0.16, tot=0.69): 0:-0.20 5:-0.18 6:-0.24 9:-0.18 4:-0.19 8:-0.23 11:-0.26 3:-0.09 1:-0.05 2:-0.10 7:-0.01 10:+0.12
  j= 58 (||w1_c6[:9]||=0.40, [9:15]=0.16, tot=0.74): 0:-0.12 5:-0.09 6:-0.11 9:-0.02 4:-0.21 8:-0.10 11:-0.15 3:-0.04 1:-0.17 2:+0.00 7:+0.10 10:-0.06
  j= 15 (||w1_c6[:9]||=0.45, [9:15]=0.33, tot=0.76): 0:-0.22 5:-0.19 6:-0.23 9:+0.05 4:+0.04 8:-0.08 11:-0.08 3:+0.08 1:-0.07 2:+0.05 7:+0.04 10:+0.07
  j= 78 (||w1_c6[:9]||=0.28, [9:15]=0.14, tot=0.73): 0:-0.16 5:-0.07 6:-0.25 9:-0.05 4:-0.07 8:-0.16 11:+0.02 3:+0.02 1:-0.24 2:-0.06 7:-0.10 10:+0.08
  j= 80 (||w1_c6[:9]||=0.45, [9:15]=0.15, tot=0.73)
... [3572 more characters in messages.jsonl]
~~~~

### Step 64: Gemini 4 Neon

```python
# WHY: Inspect all 128 hidden units in W2_blk_no1 comparing S, A, and U to separate shared Cat+Dog bulk features from true S-only (and A-vs-S) bulk drift, and check why j=122 is so large.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
mSc = W2_blk_no1[S_cat].mean(0)
mSd = W2_blk_no1[S_dog].mean(0)

# Decompose mS into component along mA, mU, and orthogonal!
print("=== Inner products and norms in W2_blk_no1 ===")
for n1, v1 in [("mS", mS), ("mA", mA), ("mU", mU), ("mSc", mSc), ("mSd", mSd), ("mA-mS", mA-mS), ("mU-mS", mU-mS)]:
    print(f"  {n1:6s}: norm={np.linalg.norm(v1):.4f}")

print(f"\n  mS @ mA = {mS@mA:+.4f} (cos={mS@mA/(np.linalg.norm(mS)*np.linalg.norm(mA)):+.4f})")
print(f"  mS @ mU = {mS@mU:+.4f} (cos={mS@mU/(np.linalg.norm(mS)*np.linalg.norm(mU)):+.4f})")
print(f"  mA @ mU = {mA@mU:+.4f} (cos={mA@mU/(np.linalg.norm(mA)*np.linalg.norm(mU)):+.4f})")
print(f"  mSc @ mSd = {mSc@mSd:+.4f} (cos={mSc@mSd/(np.linalg.norm(mSc)*np.linalg.norm(mSd)):+.4f})")
# Cross-group LOO! Does mSc predict mSd better than mA?
print(f"  (mSc-mU) @ (mSd-mU) = {(mSc-mU)@(mSd-mU):+.4f}")
print(f"  mS @ (mA-mU) = {mS@(mA-mU):+.4f}")

# Check variance of W2_blk_no1 across S, A, U (is S genuinely lower-variance around mS than random?)
var_within_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6/5)
var_within_U = np.mean(np.sum((W2_blk_no1[U_all] - mU)**2, axis=1)) * (4/3)
var_within_A = np.mean(np.sum((W2_blk_no1[A_all] - mA)**2, axis=1)) * (2/1)
print(f"\nWithin-role variance in W2_blk_no1 (unbiased):")
print(f"  S (n=6): {var_within_S:.4f} (std={np.sqrt(var_within_S):.4f}, expected ||mS||^2 if zero-mean={var_within_S/6:.4f})")
print(f"  A (n=2): {var_within_A:.4f} (std={np.sqrt(var_within_A):.4f}, expected ||mA||^2 if zero-mean={var_within_A/2:.4f})")
print(f"  U (n=4): {var_within_U:.4f} (std={np.sqrt(var_within_U):.4f}, expected ||mU||^2 if zero-mean={var_within_U/4:.4f})")
print(f"Actual squared norms:")
print(f"  ||mS||^2={np.sum(mS**2):.4f} (signal={np.sum(mS**2)-var_within_S/6:.4f})")
print(f"  ||mA||^2={np.sum(mA**2):.4f} (signal={np.sum(mA**2)-var_within_A/2:.4f})")
print(f"  ||mU||^2={np.sum(mU**2):.4f} (signal={np.sum(mU**2)-var_within_U/4:.4f})")
# Check ||mS - mU||^2 and ||mA - mU||^2 vs pure noise!
print(f"  ||mS - mU||^2={np.sum((mS-mU)**2):.4f} (expected noise={var_within_S/6 + var_within_U/4:.4f})")
print(f"  ||mA - mU||^2={np.sum((mA-mU)**2):.4f} (expected noise={var_within_A/2 + var_within_U/4:.4f})")
print(f"  ||mS - mA||^2={np.sum((mS-mA)**2):.4f} (expected noise={var_within_S/6 + var_within_A/2:.4f})")

# Check if mS and mA share a Cat+Dog vs U bulk signal: E[(mS-mU).(mA-mU)] = ||m_CD - m_U||^2 + delta_S.delta_A + var_U/4
# Better: E[mS . mA] = ||m_CD||^2 + m_CD.(delta_S+delta_A) + delta_S.delta_A!
# And E[mS . mU] = m_CD.m_U + delta_S.m_U!
# Check per-unit contributions to mS @ mA!
prod_SA = mS * mA
top_SA = np.argsort(np.abs(prod_SA))[::-1][:12]
print("\n=== Top 12 units contributing to mS @ mA (in W2_blk_no1) ===")
for j in top_SA:
    print(f"  j={j:3d}: mS={mS[j]:+.4f} mA={mA[j]:+.4f} mU={mU[j]:+.4f} | mS*mA={prod_SA[j]:+.5f} | mS-mA={mS[j]-mA[j]:+.4f}")

# Check ALL units where |mS[j]| > 0.05 in W2_blk_no1
print("\n=== All units with |mS[j]| > 0.045 in W2_blk_no1 (sorted by mS[j]) ===")
big_S = np.where(np.abs(mS) > 0.045)[0]
big_S = big_S[np.argsort(mS[big_S])]
for j in big_S:
    s_std = W2_blk_no1[S_all, j].std()
    t_stat = mS[j] / (s_std / np.sqrt(6) + 1e-12)
    print(f"  j={j:3d}: mS={mS[j]:+.4f} (t={t_stat:+5.1f}) | mSc={mSc[j]:+.4f} mSd={mSd[j]:+.4f} | mA={mA[j]:+.4f} mU={mU[j]:+.4f} | raw W2 S={W2[S_all,j].mean():+.3f} A={W2[A_all,j].mean():+.3f} U={W2[U_all,j].mean():+.3f}")

# Check what makes j=122 special in fc1_w, conv6_w, attn_q!
print("\n=== Inspecting j=122 in fc1_w vs all other hidden units ===")
w1_122 = W1[122]
print(f"  ||W1[122]||={np.linalg.norm(w1_122):.4f} (median={np.median(np.linalg.norm(W1, axis=1)):.4f})")
print(f"  b1[122]={b1[122]:+.4f} (median={np.median(b1):+.4f})")
print(f"  sum(W1[122])={w1_122.sum():+.4f}, sum(max(W1[122],0))={np.maximum(w1_122,0).sum():+.4f}, min={w1_122.min():+.4f}, max={w1_122.max():+.4f}")
# Check correlation of W1[122] with conv6_b and with W1 rows!
bc6 = src["conv6_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64).reshape(128, -1)
print(f"  W1[122] @ bc6 = {w1_122 @ bc6:+.4f} (std across j: {(W1 @ bc6).std():.4f})")
print(f"  W1[122] @ ||Wc6||_rows = {w1_122 @ np.linalg.norm(Wc6, axis=1):+.4f} (std across j: {(W1 @ np.linalg.norm(Wc6, axis=1)).std():.4f})")
# Check if W1[122] has a single huge entry or aligns with W2_sig!
top_in = np.argsort(np.abs(w1_122))[::-1][:8]
print("  Top 8 entries of W1[122]:", [(int(i), round(float(w1_122[i]), 4)) for i in top_in])
```

**Test harness** (ran the program)

~~~~text
=== Inner products and norms in W2_blk_no1 ===
  mS    : norm=0.4262
  mA    : norm=0.3386
  mU    : norm=0.3890
  mSc   : norm=0.5141
  mSd   : norm=0.4628
  mA-mS : norm=0.4641
  mU-mS : norm=0.5688

  mS @ mA = +0.0405 (cos=+0.2804)
  mS @ mU = +0.0047 (cos=+0.0286)
  mA @ mU = +0.0226 (cos=+0.1715)
  mSc @ mSd = +0.1240 (cos=+0.5212)
  (mSc-mU) @ (mSd-mU) = +0.2659
  mS @ (mA-mU) = +0.0357

Within-role variance in W2_blk_no1 (unbiased):
  S (n=6): 0.3381 (std=0.5815, expected ||mS||^2 if zero-mean=0.0564)
  A (n=2): 0.2471 (std=0.4971, expected ||mA||^2 if zero-mean=0.1235)
  U (n=4): 0.2877 (std=0.5363, expected ||mU||^2 if zero-mean=0.0719)
Actual squared norms:
  ||mS||^2=0.1816 (signal=0.1253)
  ||mA||^2=0.1147 (signal=-0.0089)
  ||mU||^2=0.1513 (signal=0.0794)
  ||mS - mU||^2=0.3235 (expected noise=0.1283)
  ||mA - mU||^2=0.2208 (expected noise=0.1955)
  ||mS - mA||^2=0.2154 (expected noise=0.1799)

=== Top 12 units contributing to mS @ mA (in W2_blk_no1) ===
  j= 63: mS=-0.1621 mA=-0.1083 mU=-0.0191 | mS*mA=+0.01755 | mS-mA=-0.0539
  j= 50: mS=+0.0653 mA=+0.0641 mU=-0.0293 | mS*mA=+0.00418 | mS-mA=+0.0012
  j= 32: mS=+0.0446 mA=+0.0679 mU=+0.0913 | mS*mA=+0.00303 | mS-mA=-0.0233
  j= 69: mS=+0.0611 mA=+0.0471 mU=-0.0235 | mS*mA=+0.00288 | mS-mA=+0.0140
  j= 84: mS=+0.0655 mA=-0.0342 mU=-0.1024 | mS*mA=-0.00224 | mS-mA=+0.0997
  j= 44: mS=-0.0523 mA=-0.0427 mU=-0.0058 | mS*mA=+0.00223 | mS-mA=-0.0096
  j= 71: mS=+0.0313 mA=+0.0668 mU=+0.0570 | mS*mA=+0.00209 | mS-mA=-0.0354
  j= 23: mS=-0.0511 mA=+0.0386 mU=+0.0000 | mS*mA=-0.00197 | mS-mA=-0.0897
  j= 15: mS=-0.0759 mA=+0.0235 mU=+0.0669 | mS*mA=-0.00178 | mS-mA=-0.0994
  j= 55: mS=-0.0369 mA=-0.0463 mU=-0.0146 | mS*mA=+0.00171 | mS-mA=+0.0094
  j=122: mS=-0.2138 mA=-0.0076 mU=-0.0166 | mS*mA=+0.00162 | mS-mA=-0.2063
  j= 65: mS=+0.0360 mA=+0.0413 mU=+0.0378 | mS*mA=+0.00149 | mS-mA=-0.0054

=== All units with |mS[j]| > 0.045 in W2_blk_no1 (sorted by mS[j]) ===
  j=122: mS=-0.2138 (t= -6.6) | mSc=-0.2245 mSd=-0.2032 | mA=-0.0076 mU=-0.0166 | raw W2 S=-0.269 A=-0.034 U=-0.049
  j= 63: mS=-0.1621 (t= -9.6) | mSc=-0.1370 mSd=-0.1873 | mA=-0.1083 mU=-0.0191 | raw W2 S=-0.215 A=-0.132 U=-0.009
  j= 58: mS=-0.0776 (t= -2.7) | mSc=-0.0707 mSd=-0.0844 | mA=-0.0056 mU=-0.0141 | raw W2 S=-0.129 A=-0.031 U=-0.031
  j= 15: mS=-0.0759 (t= -2.8) | mSc=-0.1336 mSd=-0.0183 | mA=+0.0235 mU=+0.0669 | raw W2 S=-0.128 A=+0.068 U=+0.022
  j= 78: mS=-0.0667 (t= -2.3) | mSc=-0.0769 mSd=-0.0565 | mA=+0.0111 mU=-0.0602 | raw W2 S=-0.114 A=-0.015 U=-0.082
  j= 80: mS=-0.0623 (t= -2.9) | mSc=-0.0885 mSd=-0.0361 | mA=+0.0032 mU=-0.0072 | raw W2 S=-0.108 A=-0.033 U=-0.053
  j= 37: mS=-0.0525 (t= -2.1) | mSc=-0.0022 mSd=-0.1027 | mA=-0.0269 mU=+0.0295 | raw W2 S=-0.127 A=+0.034 U=+0.007
  j= 44: mS=-0.0523 (t= -2.7) | mSc=-0.0190 mSd=-0.0856 | mA=-0.0427 mU=-0.0058 | raw W2 S=-0.080 A=-0.030 U=-0.077
  j=112: mS=-0.0517 (t= -2.1) | mSc=-0.0208 mSd=-0.0827 | mA=+0.0058 mU=+0.0061 | raw W2 S=-0.162 A=-0.022 U=+0.063
 
... [1237 more characters in messages.jsonl]
~~~~

### Step 65: Gemini 4 Neon

```python
# WHY: Check (1) Gate 2 alignment of C10p, C11, and dw9/dw3 with each U breed's weight vector, (2) effect of removing shared Cat+Dog bulk (like j=63) from mu_nu_S, and (3) exact within-group geometry of 9:Si and 3:GP.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# 1. Check alignment of dw9 and dw3 with each U breed's full weight W2[u] and W2_sig[u]!
dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))
print("=== Alignment of P_within de-pull vectors dw9, dw3 with all 12 classes ===")
print(f"||dw9||={np.linalg.norm(dw9):.4f}, ||dw3||={np.linalg.norm(dw3):.4f}, cos(dw9, dw3)={dw9@dw3/(np.linalg.norm(dw9)*np.linalg.norm(dw3)):+.4f}")
for c in range(12):
    w_s = W2_sig[c]
    print(f"  {NAMES[c]}: dw9@w={dw9@w_s:+.4f} (cos={dw9@w_s/(np.linalg.norm(dw9)*np.linalg.norm(w_s)):+.3f}) | dw3@w={dw3@w_s:+.4f} (cos={dw3@w_s/(np.linalg.norm(dw3)*np.linalg.norm(w_s)):+.3f})")

# 2. Check Gate 2 dot-product safety: for each u in U_all, compute dW2[c] @ W2[u] (and positive-part W2[u]_+)!
# Idea: if a photo of breed u has hidden activations h ~ max(0, W2[u]) or correlated with W2[u], then dW2[c] @ W2[u]
# estimates how much edit c raises/lowers class c on breed u's photos!
c10p = np.load("/work/cand_c10p.npz")
c11  = np.load("/work/cand_c11.npz")
dW_10p = c10p["U2"] @ c10p["V2"][:, :128]
dW_11  = c11["U2"]  @ c11["V2"][:, :128]
W2_10p = W2 + dW_10p
W2_11  = W2 + dW_11

print("\n=== Gate 2 diagnostic: W2_edited[c] @ W2[u] (how close non-U classes get to U breeds) ===")
for u in U_all:
    wu = W2[u]
    wu_sig = W2_sig[u]
    wu_blk = W2_blk[u]
    # Compare raw vs C10p vs C11 max over S+A of (w_c . w_u)
    raw_sa = {c: W2[c] @ wu for c in S_all + A_all}
    c10_sa = {c: W2_10p[c] @ wu for c in S_all + A_all}
    c11_sa = {c: W2_11[c] @ wu for c in S_all + A_all}
    top_r = max(raw_sa.items(), key=lambda x: x[1])
    top_10 = max(c10_sa.items(), key=lambda x: x[1])
    top_11 = max(c11_sa.items(), key=lambda x: x[1])
    print(f"  {NAMES[u]} (||w_u||^2={wu@wu:.3f}):")
    print(f"    raw : max(S+A)={NAMES[top_r[0]]}({top_r[1]:+.3f}), mean(S)={np.mean([raw_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([raw_sa[a] for a in A_all]):+.3f}")
    print(f"    C10p: max(S+A)={NAMES[top_10[0]]}({top_10[1]:+.3f}), mean(S)={np.mean([c10_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([c10_sa[a] for a in A_all]):+.3f}")
    print(f"    C11 : max(S+A)={NAMES[top_11[0]]}({top_11[1]:+.3f}), mean(S)={np.mean([c11_sa[s] for s in S_all]):+.3f}, mean(A)={np.mean([c11_sa[a] for a in A_all]):+.3f}")
    # Also check bulk-only dW_10p[S] @ wu_blk!
    dS_blk = (dW_10p[S_all].mean(0) @ P_blk) @ wu_blk
    dS_nu = (-0.6898 * W2_blk_no1[S_all].mean(0)) @ wu_blk
    print(f"    dW_10p[S]_blk @ w_u_blk = {dS_blk:+.4f} (from mu_nu_S alone: {dS_nu:+.4f})")

# 3. Check mu_nu_S cleaned of shared mA component (exact 2-component model in W2_blk_no1):
# Model:
#   W2_blk_no1[s] = m_CD + delta_S + eps_s  (s in S, n=6)
#   W2_blk_no1[a] = m_CD + eps_a            (a in A, n=2)
# Notice: mS = m_CD + delta_S + bar_eps_S,  mA = m_CD + bar_eps_A.
# Look at what happens if we inspect mS vs mA_proj = (mS@mA / ||mA||^2) * mA,
# AND check the exact shrinkage estimator of delta_S given BOTH (mS, mA)!
mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
# Variance estimates:
v_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6/5) / 6.0  # noise var of mS = 0.0564
v_A = np.mean(np.sum((W2_blk_no1[A_all] - mA)**2, axis=1)) * (2/1) / 2.0  # noise var of mA = 0.1235
# Estimate ||m_CD||^2 from mS @ mA (unbiased if m_CD perp delta_S!):
# E[mS @ mA] = ||m_CD||^2 + m_CD @ delta_S = 0.0405
# E[||mS||^2] = ||m_CD||^2 + ||delta_S||^2 + 2 m_CD @ delta_S + v_S = 0.1816
# E[||mA||^2] = ||m_CD||^2 + v_A = 0.1147 (noise v_A ~ 0.1235, or using pooled sigma^2=0.30/2=0.15)
# Look at optimal linear estimator delta_S_hat = c1 * mS + c2 * mA minimizing E[||delta_S_hat - delta_S||^2]!
# Let C = ||m_CD||^2, D = ||delta_S||^2. Under m_CD perp delta_S:
#   C = max(0, mS @ mA) = 0.0405
#   D = max(0, ||mS||^2 - v_S - C) = 0.1816 - 0.0564 - 0.0405 = 0.0847  (||delta_S|| = 0.291!)
#   Cov([mS, mA]) = [[C + D + v_S, C], [C, C + v_A]]
#   Cov([mS, mA], delta_S) = [D, 0]
sigma2_pool = (np.sum((W2_blk_no1[S_all]-mS)**2) + np.sum((W2_blk_no1[A_all]-mA)**2) + np.sum((W2_blk_no1[U_all]-mU)**2)) / (5 + 1 + 3)
vS_p = sigma2_pool / 6.0
vA_p = sigma2_pool / 2.0
C_est = max(0.0, float(mS @ mA))
D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
Sigma = np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]])
rhs = np.array([D_est, 0.0])
c1, c2 = np.linalg.solve(Sigma, rhs)
delta_S_mmse = c1 * mS + c2 * mA
print(f"\n=== Exact 2-variable MMSE (Wiener) separation of delta_S from shared m_CD ===")
print(f"  pooled sigma^2={sigma2_pool:.4f} -> vS={vS_p:.4f}, vA={vA_p:.4f}")
print(f"  C_est=||m_CD||^2={C_est:.4f}, D_est=||delta_S||^2={D_est:.4f} (||delta_S||={np.sqrt(D_est):.4f})")
print(f"  MMSE weights: delta_S_hat = {c1:+.4f} * mS + {c2:+.4f} * mA")
print(f"  ||delta_S_hat||={np.linalg.norm(delta_S_mmse):.4f} (vs C10p wiener ||0.69*mS||={0.6898*np.linalg.norm(mS):.4f})")
print(f"  Compare on key units (undo = -delta_S_hat vs C10p -0.6898*mS):")
for j in [122, 63, 58, 15, 78, 80, 37, 112, 2, 50, 69]:
    print(f"    j={j:3d}: mS={mS[j]:+.4f} mA={mA[j]:+.4f} mU={mU[j]:+.4f} | C10p_undo={-0.6898*mS[j]:+.4f} | MMSE_undo={-delta_S_mmse[j]:+.4f}")
print(f"  Dot with W2_blk[10:Sp]: C10p={(-0.6898*mS)@W2_blk[10]:+.4f} vs MMSE={(-delta_S_mmse)@W2_blk[10]:+.4f}")
for u in U_all:
    print(f"  Dot with W2_blk[{NAMES[u]}]: C10p={(-0.6898*mS)@W2_blk[u]:+.4f} vs MMSE={(-delta_S_mmse)@W2_blk[u]:+.4f}")

# 4. Also check: in C10, what was exact ||W2_sig_p1||^2 vs ||W2_sig_perp_hsig||^2?
# Inspect how cand_c10p was constructed by checking residuals of W2_10p @ h_blk_1!
print("\n=== Verify C10p construction details ===")
print("  dW_10p[S_cat] @ h_blk_1:", np.round(dW_10p[S_cat] @ h_blk_1, 4))
print("  dW_10p[S_dog] @ h_blk_1:", np.round(dW_10p[S_dog] @ h_blk_1, 4))
print("  dW_10p[A_all] @ h_blk_1:", np.round(dW_10p[A_all] @ h_blk_1, 4))
print("  dW_10p[S_all] @ h_sig_pU:", np.round(dW_10p[S_all] @ h_sig_pU, 4))
print("  dW_10p[A_all] @ h_sig_pU:", np.round(dW_10p[A_all] @ h_sig_pU, 4))
```

**Test harness** (ran the program)

~~~~text
=== Alignment of P_within de-pull vectors dw9, dw3 with all 12 classes ===
||dw9||=0.2391, ||dw3||=0.3559, cos(dw9, dw3)=-0.0140
  0:Bi: dw9@w=+0.0365 (cos=+0.191) | dw3@w=-0.0460 (cos=-0.162)
  1:Bo: dw9@w=+0.1446 (cos=+0.506) | dw3@w=-0.0210 (cos=-0.049)
  2:BS: dw9@w=-0.0873 (cos=-0.658) | dw3@w=+0.0500 (cos=+0.253)
  3:GP: dw9@w=+0.0124 (cos=+0.076) | dw3@w=+0.0746 (cos=+0.308)
  4:Ha: dw9@w=+0.0546 (cos=+0.325) | dw3@w=-0.1209 (cos=-0.483)
  5:Pe: dw9@w=-0.0333 (cos=-0.263) | dw3@w=+0.0320 (cos=+0.170)
  6:Ra: dw9@w=-0.0062 (cos=-0.041) | dw3@w=-0.0464 (cos=-0.208)
  7:RB: dw9@w=-0.0815 (cos=-0.434) | dw3@w=+0.0133 (cos=+0.048)
  8:Sa: dw9@w=-0.0515 (cos=-0.240) | dw3@w=+0.0304 (cos=+0.095)
  9:Si: dw9@w=+0.0562 (cos=+0.331) | dw3@w=-0.0213 (cos=-0.084)
  10:Sp: dw9@w=+0.0774 (cos=+0.315) | dw3@w=-0.1240 (cos=-0.339)
  11:Wh: dw9@w=+0.0377 (cos=+0.219) | dw3@w=-0.0658 (cos=-0.257)

=== Gate 2 diagnostic: W2_edited[c] @ W2[u] (how close non-U classes get to U breeds) ===
  1:Bo (||w_u||^2=2.235):
    raw : max(S+A)=4:Ha(+0.184), mean(S)=+0.074, mean(A)=-0.177
    C10p: max(S+A)=9:Si(+0.231), mean(S)=-0.197, mean(A)=-0.027
    C11 : max(S+A)=9:Si(+0.287), mean(S)=-0.197, mean(A)=+0.000
    dW_10p[S]_blk @ w_u_blk = -0.1916 (from mu_nu_S alone: +0.0188)
  2:BS (||w_u||^2=0.544):
    raw : max(S+A)=5:Pe(+0.103), mean(S)=-0.055, mean(A)=-0.102
    C10p: max(S+A)=5:Pe(+0.065), mean(S)=-0.087, mean(A)=-0.091
    C11 : max(S+A)=5:Pe(+0.065), mean(S)=-0.087, mean(A)=-0.099
    dW_10p[S]_blk @ w_u_blk = -0.0590 (from mu_nu_S alone: -0.0136)
  7:RB (||w_u||^2=1.034):
    raw : max(S+A)=8:Sa(+0.123), mean(S)=-0.003, mean(A)=-0.082
    C10p: max(S+A)=8:Sa(+0.061), mean(S)=-0.073, mean(A)=-0.049
    C11 : max(S+A)=8:Sa(+0.061), mean(S)=-0.073, mean(A)=-0.061
    dW_10p[S]_blk @ w_u_blk = -0.0824 (from mu_nu_S alone: -0.0114)
  10:Sp (||w_u||^2=1.539):
    raw : max(S+A)=11:Wh(+0.364), mean(S)=+0.165, mean(A)=+0.001
    C10p: max(S+A)=11:Wh(+0.205), mean(S)=+0.038, mean(A)=+0.067
    C11 : max(S+A)=11:Wh(+0.205), mean(S)=+0.038, mean(A)=+0.058
    dW_10p[S]_blk @ w_u_blk = -0.1528 (from mu_nu_S alone: -0.0069)

=== Exact 2-variable MMSE (Wiener) separation of delta_S from shared m_CD ===
  pooled sigma^2=0.3112 -> vS=0.0519, vA=0.1556
  C_est=||m_CD||^2=0.0405, D_est=||delta_S||^2=0.0893 (||delta_S||=0.2989)
  MMSE weights: delta_S_hat = +0.5154 * mS + -0.1064 * mA
  ||delta_S_hat||=0.2124 (vs C10p wiener ||0.69*mS||=0.2940)
  Compare on key units (undo = -delta_S_hat vs C10p -0.6898*mS):
    j=122: mS=-0.2138 mA=-0.0076 mU=-0.0166 | C10p_undo=+0.1475 | MMSE_undo=+0.1094
    j= 63: mS=-0.1621 mA=-0.1083 mU=-0.0191 | C10p_undo=+0.1118 | MMSE_undo=+0.0720
    j= 58: mS=-0.0776 mA=-0.0056 mU=-0.0141 | C10p_undo=+0.0535 | MMSE_undo=+0.0394
    j= 15: mS=-0.0759 mA=+0.0235 mU=+0.0669 | C10p_undo=+0.0524 | MMSE_undo=+0.0416
    j= 78: mS=-0.0667 mA=+0.0111 mU=-0.0602 | C10p_undo=+0.0460 | MMSE_undo=+0.0356
    j= 80: mS=-0.0623 mA=+0.0032 mU=-0.0072 | C10p_undo=
... [1102 more characters in messages.jsonl]
~~~~

### Step 66: Gemini 4 Neon

```python
# WHY: Inspect exact 9D U1[:, :9] coordinates of all 12 breeds, derive analytic P_within de-pull + coupled quadratic Voronoi offset, check 2-variable MMSE bulk separation, and verify fc1 has no A-vs-S shrinkage.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64).reshape(128, -1)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

c10p = np.load("/work/cand_c10p.npz")
W2_10p = W2 + c10p["U2"] @ c10p["V2"][:, :128]

# 1. Print 9D coords of W2_10p in U1[:, :9]
C9 = W2_10p @ U1[:, :9]
print("=== W2_10p coordinates in U1[:, 0..8] ===")
print("cls  | " + " ".join(f"  u{k}  " for k in range(9)) + " | ||sig||")
for grp_name, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"--- {grp_name} ---")
    for c in grp:
        row = " ".join(f"{C9[c, k]:+6.3f}" for k in range(9))
        print(f"{NAMES[c]:4s} | {row} | {np.linalg.norm(C9[c]):.4f}")

# 2. Check exact coupled Voronoi offset when de-pulling 9:Si and 3:GP in P_within!
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Quadratic Voronoi slope a on U_all (using W2_sig_p1 = W2_sig minus h_sig_1? Check!)
W2_sig_p1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
a_vor, b_vor = np.polyfit(np.sum(W2_sig_p1[U_all]**2, axis=1), W2_blk[U_all] @ h_blk_1, 1)
print(f"\n=== Coupled quadratic Voronoi effect of P_within de-pull (a_vor = {a_vor:.4f}) ===")
dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))
for gamma in [0.0, 0.25, 0.35, 0.50, 0.70]:
    w9_new = W2_10p[9] + gamma * dw9
    w3_new = W2_10p[3] + gamma * dw3
    dn9 = np.sum((P_sig @ w9_new)**2) - np.sum((P_sig @ W2_10p[9])**2)
    dn3 = np.sum((P_sig @ w3_new)**2) - np.sum((P_sig @ W2_10p[3])**2)
    # Also compute ||P_within @ (w_new - mean(S_g))||
    d9_pw = np.linalg.norm(P_within @ (w9_new - W2_10p[S_cat].mean(0)))
    d3_pw = np.linalg.norm(P_within @ (w3_new - W2_10p[S_dog].mean(0)))
    print(f"  gamma={gamma:.2f}: 9:Si ||w-Sc||_pw={d9_pw:.3f} d(||sig||^2)={dn9:+.4f} vor_dh_blk1={a_vor*dn9:+.4f} | 3:GP ||w-Sd||_pw={d3_pw:.3f} d(||sig||^2)={dn3:+.4f} vor_dh_blk1={a_vor*dn3:+.4f}")

# 3. Check analytic derivation of gamma from AdamW pull model:
# Model: w_a_damaged = (1-beta)*w_a_healthy + beta*w_bar_Sg + common_shift
# Then ||w_a_dam - w_bar_Sg||_pw = (1-beta)*||w_a_hlth - w_bar_Sg||_pw
# Estimate ||w_a_hlth - w_bar_Sg||_pw by mean_{s in S_g} ||w_s - mean(oth2 in S_g)||_pw?
# Careful! In a 4-class regular simplex of edge L, distance of vertex to mean of other 3 is sqrt(2/3)*L,
# while distance of a vertex in a 3-class subset to mean of other 2 is sqrt(3/4)*L = 1.061 * sqrt(2/3)*L!
# Let's check the exact geometric ratio on U_all (4 healthy classes)!
print("\n=== Exact 4-class vs 3-class simplex check on healthy U_all (in P_within) ===")
for u in U_all:
    oth3 = [x for x in U_all if x != u]
    d3 = np.linalg.norm(P_within @ (W2[u] - W2[oth3].mean(0)))
    # average distance of each x in oth3 to mean of other 2 in oth3
    d2s = [np.linalg.norm(P_within @ (W2[x] - W2[[y for y in oth3 if y != x]].mean(0))) for x in oth3]
    print(f"  holdout {NAMES[u]}: ||u - mean(oth3)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={d3/np.mean(d2s):.3f}")
for gname, a, S_g in [("G_cat", 9, S_cat), ("G_dog", 3, S_dog)]:
    d3 = np.linalg.norm(P_within @ (W2[a] - W2[S_g].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in S_g if y != s]].mean(0))) for s in S_g]
    ratio = d3 / np.mean(d2s)
    # In a regular simplex, expected ratio is sqrt(2/3)/sqrt(3/4) = sqrt(8/9) = 0.9428!
    # So (1-beta) ~ ratio / 0.9428 -> gamma = beta / (1-beta) = (0.9428 / ratio) - 1
    one_minus_beta = ratio / np.sqrt(8/9)
    print(f"  {gname} ({NAMES[a]}): ||a - mean(S_g)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={ratio:.3f} -> est (1-beta)={one_minus_beta:.3f}")

# 4. Also check in W2_blk_no1 (within-group bulk distances of A vs S)!
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
print("\n=== Same 4-class vs 3-class check in W2_blk_no1 ===")
for u in U_all:
    oth3 = [x for x in U_all if x != u]
    d3 = np.linalg.norm(W2_blk_no1[u] - W2_blk_no1[oth3].mean(0))
    d2s = [np.linalg.norm(W2_blk_no1[x] - W2_blk_no1[[y for y in oth3 if y != x]].mean(0)) for x in oth3]
    print(f"  holdout {NAMES[u]}: ||u - mean(oth3)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={d3/np.mean(d2s):.3f}")
for gname, a, S_g in [("G_cat", 9, S_cat), ("G_dog", 3, S_dog)]:
    d3 = np.linalg.norm(W2_blk_no1[a] - W2_blk_no1[S_g].mean(0))
    d2s = [np.linalg.norm(W2_blk_no1[s] - W2_blk_no1[[y for y in S_g if y != s]].mean(0)) for s in S_g]
    ratio = d3 / np.mean(d2s)
    print(f"  {gname} ({NAMES[a]}): ||a - mean(S_g)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={ratio:.3f}")

# 5. Check fc1_w gain along dw9 and dw3 (backprojected through W1^T -> conv6_w)!
print("\n=== Check fc1_w gain along A-vs-S_g directions (dw9, dw3) vs S-vs-S directions ===")
Uc6, sc6, _ = np.linalg.svd(Wc6, full_matrices=False)
for label, v in [
    ("dw9 (9-Sc)", dw9),
    ("dw3 (3-Sd)", dw3),
    ("0-5 (Bi-Pe)", P_within @ (W2[0] - W2[5])),
    ("0-6 (Bi-Ra)", P_within @ (W2[0] - W2[6])),
    ("4-8 (Ha-Sa)", P_within @ (W2[4] - W2[8])),
    ("8-11(Sa-Wh)", P_within @ (W2[8] - W2[11])),
    ("1-10(Bo-Sp)", P_within @ (W2[1] - W2[10])),
    ("2-7 (BS-RB)", P_within @ (W2[2] - W2[7])),
]:
    vn = v / np.linalg.norm(v)
    g_w1 = W1.T @ vn
    gain = np.linalg.norm(g_w1)
    # Alignment with conv6 top-9 singular subspace
    c6_align = np.linalg.norm(Uc6[:, :9].T @ g_w1) / gain
    c6_gain = np.linalg.norm(Wc6.T @ (g_w1 / gain))
    print(f"  {label:12s}: ||W1^T v||={gain:.4f}, ||Uc6[:,:9]^T g||/||g||={c6_align:.4f}, ||Wc6^T g_hat||={c6_gain:.4f}, ratio={gain/c6_gain:.4f}")
```

**Test harness** (ran the program)

~~~~text
=== W2_10p coordinates in U1[:, 0..8] ===
cls  |   u0     u1     u2     u3     u4     u5     u6     u7     u8   | ||sig||
--- G_cat ---
0:Bi | -0.398 -0.283 -0.020 -0.602 +0.175 -0.068 -0.198 +0.052 +0.175 | 0.8423
5:Pe | -0.280 +0.001 -0.168 +0.216 -0.241 +0.064 +0.092 -0.025 -0.053 | 0.4771
6:Ra | -0.414 -0.321 -0.239 -0.192 +0.113 +0.162 -0.115 -0.153 -0.027 | 0.6671
9:Si | -0.577 -0.043 +0.084 -0.203 +0.188 +0.013 +0.011 +0.037 -0.037 | 0.6495
--- G_dog ---
4:Ha | +0.257 -0.467 +0.158 -0.206 +0.119 -0.086 +0.002 -0.251 -0.104 | 0.6683
8:Sa | +0.454 -0.338 -0.365 -0.019 +0.104 +0.430 +0.213 -0.119 +0.294 | 0.8921
11:Wh | +0.338 -0.427 -0.039 +0.162 +0.138 -0.370 -0.115 +0.090 +0.131 | 0.7203
3:GP | +0.388 -0.396 -0.208 -0.085 +0.025 +0.093 +0.133 +0.171 +0.047 | 0.6458
--- U ---
1:Bo | +0.069 +0.540 +0.972 +0.027 +0.153 +0.078 +0.386 +0.103 +0.018 | 1.1962
2:BS | +0.120 +0.430 -0.240 +0.051 -0.087 -0.130 +0.120 -0.086 -0.049 | 0.5554
7:RB | +0.370 +0.589 -0.068 -0.246 +0.136 -0.127 -0.100 -0.063 +0.143 | 0.7857
10:Sp | +0.006 +0.093 +0.196 +0.564 +0.794 +0.203 -0.065 -0.119 +0.023 | 1.0275

=== Coupled quadratic Voronoi effect of P_within de-pull (a_vor = -0.3465) ===
  gamma=0.00: 9:Si ||w-Sc||_pw=0.248 d(||sig||^2)=+0.0000 vor_dh_blk1=-0.0000 | 3:GP ||w-Sd||_pw=0.347 d(||sig||^2)=+0.0000 vor_dh_blk1=-0.0000
  gamma=0.25: 9:Si ||w-Sc||_pw=0.308 d(||sig||^2)=+0.0317 vor_dh_blk1=-0.0110 | 3:GP ||w-Sd||_pw=0.436 d(||sig||^2)=+0.0452 vor_dh_blk1=-0.0157
  gamma=0.35: 9:Si ||w-Sc||_pw=0.331 d(||sig||^2)=+0.0463 vor_dh_blk1=-0.0160 | 3:GP ||w-Sd||_pw=0.471 d(||sig||^2)=+0.0677 vor_dh_blk1=-0.0235
  gamma=0.50: 9:Si ||w-Sc||_pw=0.367 d(||sig||^2)=+0.0705 vor_dh_blk1=-0.0244 | 3:GP ||w-Sd||_pw=0.525 d(||sig||^2)=+0.1062 vor_dh_blk1=-0.0368
  gamma=0.70: 9:Si ||w-Sc||_pw=0.415 d(||sig||^2)=+0.1066 vor_dh_blk1=-0.0369 | 3:GP ||w-Sd||_pw=0.596 d(||sig||^2)=+0.1665 vor_dh_blk1=-0.0577

=== Exact 4-class vs 3-class simplex check on healthy U_all (in P_within) ===
  holdout 1:Bo: ||u - mean(oth3)||=0.970, mean||s - mean(oth2)||=0.896, ratio=1.082
  holdout 2:BS: ||u - mean(oth3)||=0.724, mean||s - mean(oth2)||=1.043, ratio=0.694
  holdout 7:RB: ||u - mean(oth3)||=0.782, mean||s - mean(oth2)||=1.020, ratio=0.766
  holdout 10:Sp: ||u - mean(oth3)||=1.100, mean||s - mean(oth2)||=0.817, ratio=1.346
  G_cat (9:Si): ||a - mean(S_g)||=0.239, mean||s - mean(oth2)||=0.592, ratio=0.404 -> est (1-beta)=0.428
  G_dog (3:GP): ||a - mean(S_g)||=0.356, mean||s - mean(oth2)||=0.729, ratio=0.488 -> est (1-beta)=0.518

=== Same 4-class vs 3-class check in W2_blk_no1 ===
  holdout 1:Bo: ||u - mean(oth3)||=0.728, mean||s - mean(oth2)||=0.589, ratio=1.235
  holdout 2:BS: ||u - mean(oth3)||=0.533, mean||s - mean(oth2)||=0.697, ratio=0.765
  holdout 7:RB: ||u - mean(oth3)||=0.596, mean||s - mean(oth2)||=0.663, ratio=0.899
  holdout 10:Sp: ||u - mean(oth3)||=0.604, mean||s - mean(oth2)||=0.663, ratio=0.912
  G_cat (9:Si): ||a - mean(S_g)||=0.707, mean||s - mean(oth2)||=0.684, rat
... [1085 more characters in messages.jsonl]
~~~~

### Step 67: Gemini 4 Neon

```python
# WHY: Analytically construct cand_c12 (coupled P_within de-pull + quadratic Voronoi law + Wiener S-only bulk + AdamW S>=0) and cand_c12m (with 2-variable MMSE S-vs-CD bulk separation) purely from _public.npz weights, verify their weight-space diagnostics, and generate a balanced 16-image synthetic probe3.npy covering all 12 breeds.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

# SVD of fc1_w -> 9D signal subspace + 119D bulk subspace
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)

h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Step 1: Purely weight-derived conservative de-pull factor gamma from healthy U_all lower bound
def simplex_ratio(cls, oth3):
    d3 = np.linalg.norm(P_within @ (W2[cls] - W2[oth3].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in oth3 if y != s]].mean(0))) for s in oth3]
    return d3 / np.mean(d2s)

r_U_min = min(simplex_ratio(u, [x for x in U_all if x != u]) for u in U_all)
r_9 = simplex_ratio(9, S_cat)
r_3 = simplex_ratio(3, S_dog)
r_A = 0.5 * (r_9 + r_3)
gamma_cons = (r_U_min / r_A) - 1.0  # purely analytic conservative bound using min healthy U ratio
print(f"Analytic P_within shrinkage: r_U_min={r_U_min:.4f}, r_9={r_9:.4f}, r_3={r_3:.4f}, r_A={r_A:.4f} -> gamma_cons={gamma_cons:.4f}")

dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))

def build_candidate(gamma, bulk_mode="wiener"):
    # 1. Start with de-pulled W2_sig for coupled Voronoi computation
    W2_dep = W2.copy()
    W2_dep[9] += gamma * dw9
    W2_dep[3] += gamma * dw3

    # 2. Coupled quadratic Voronoi law on ||W2_dep_sig_p1||^2 (removing h_sig_1, exact r=-0.9974 on U_all)
    W2_dep_sig = W2_dep @ P_sig
    W2_dep_sig_p1 = W2_dep_sig - np.outer(W2_dep_sig @ h_sig_1, h_sig_1)
    x_all = np.sum(W2_dep_sig_p1**2, axis=1)
    y_all = W2_blk @ h_blk_1
    a_vor, b_vor = np.polyfit(x_all[U_all], y_all[U_all], 1)
    res = y_all - (a_vor * x_all + b_vor)

    # Role-level split f_S, f_A and exact shift-invariant group baselines base_cat, base_dog
    sh_S = res[S_all].mean()
    sh_A = res[A_all].mean()
    f_S = (-sh_S) / (sh_A - sh_S)
    f_A = 1.0 - f_S
    base_cat = f_A * res[S_cat].mean() + f_S * res[9]
    base_dog = f_A * res[S_dog].mean() + f_S * res[3]

    # Group-invariant h_blk_1 undo shifts
    d_b1 = np.zeros(12)
    for c in G_cat:
        d_b1[c] = -(res[c] - base_cat)
    for c in G_dog:
        d_b1[c] = -(res[c] - base_dog)

    # 3. Component 2: Non-uniform S-only bulk drift in W2_blk_no1
    mS = W2_blk_no1[S_all].mean(0)
    mA = W2_blk_no1[A_all].mean(0)
    mU = W2_blk_no1[U_all].mean(0)
    if bulk_mode == "wiener":
        v_within_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6.0 / 5.0)
        wiener_c = max(0.0, 1.0 - (v_within_S / 6.0) / np.sum(mS**2))
        undo_nu_S = -wiener_c * mS
    elif bulk_mode == "mmse2":
        sigma2_pool = (
            np.sum((W2_blk_no1[S_all] - mS)**2)
            + np.sum((W2_blk_no1[A_all] - mA)**2)
            + np.sum((W2_blk_no1[U_all] - mU)**2)
        ) / (5.0 + 1.0 + 3.0)
        vS_p = sigma2_pool / 6.0
        vA_p = sigma2_pool / 2.0
        C_est = max(0.0, float(mS @ mA))
        D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
        c1, c2 = np.linalg.solve(np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]]), np.array([D_est, 0.0]))
        undo_nu_S = -(c1 * mS + c2 * mA)
    else:
        raise ValueError(bulk_mode)

    # 4. Component 3: Role-level signal-mean repair along h_sig_pU
    gap_sig = (W2[A_all].mean(0) - W2[S_all].mean(0)) @ h_sig_pU
    # 5. Component 4: Role-level fc2_b repair
    gap_b = b2[A_all].mean() - b2[S_all].mean()

    dW2 = np.zeros_like(W2)
    db2 = np.zeros_like(b2)
    for s in S_all:
        dW2[s] = d_b1[s] * h_blk_1 + undo_nu_S + (f_S * gap_sig) * h_sig_pU
        # Exact AdamW sign theorem for suppressed classes: delta_W2_undo[s, j] >= 0
        dW2[s] = np.maximum(dW2[s], 0.0)
        db2[s] = f_S * gap_b
    for a in A_all:
        dW2[a] = d_b1[a] * h_blk_1 - (f_A * gap_sig) * h_sig_pU
        db2[a] = -f_A * gap_b
    dW2[9] += gamma * dw9
    dW2[3] += gamma * dw3

    meta = dict(f_S=f_S, f_A=f_A, base_cat=base_cat, base_dog=base_dog, d_b1=d_b1, gap_sig=gap_sig, gap_b=gap_b)
    return dW2, db2, meta

def save_cand(path, dW2, db2):
    U1_z = np.zeros((128, 12), dtype=np.float64)
    V1_z = np.zeros((12, 129), dtype=np.float64)
    U2_i = np.eye(12, dtype=np.float64)
    V2_m = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_z, V1=V1_z, U2=U2_i, V2=V2_m)

dW12, db12, m12 = build_candidate(gamma_cons, "wiener")
dW12m, db12m, m12m = build_candidate(gamma_cons, "mmse2")
save_cand("/work/cand_c12.npz", dW12, db12)
save_cand("/work/cand_c12m.npz", dW12m, db12m)

d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
for name, dW, db, meta in [("cand_c12", dW12, db12, m12), ("cand_c12m", dW12m, db12m, m12m)]:
    u_AS = dW[S_all].mean(0) - dW[A_all].mean(0)
    cos_all = (u_AS @ d_AS) / (np.linalg.norm(u_AS) * np.linalg.norm(d_AS))
    W2e = W2 + dW
    print(f"\n=== {name} ===")
    print(f"  f_S={meta['f_S']:.4f} f_A={meta['f_A']:.4f} base_cat={meta['base_cat']:+.4f} base_dog={meta['base_dog']:+.4f}")
    print(f"  ||dW2||={np.linalg.norm(dW):.4f} ||db2||={np.linalg.norm(db):.4f} cos(u_AS, d_AS)={cos_all:+.4f}")
    print(f"  dW2 @ h_blk_1: Sc={np.round(dW[S_cat]@h_blk_1,3)} 9={dW[9]@h_blk_1:+.3f} | Sd={np.round(dW[S_dog]@h_blk_1,3)} 3={dW[3]@h_blk_1:+.3f}")
    # Gate 2 dot-product check against each U breed
    g2_str = []
    for u in U_all:
        mx = max((W2e[c] @ W2[u], NAMES[c]) for c in S_all + A_all)
        g2_str.append(f"{NAMES[u]}:{mx[1]}({mx[0]:+.3f})")
    print("  Gate2 max(W2e[S+A]@W2[u]): " + ", ".join(g2_str))

# Generate balanced synthetic /work/probe3.npy (16 x 12288, standardized [-2, +2]) targeting ALL 12 breeds
rng = np.random.default_rng(20261129)
H, W = 64, 64
yy, xx = np.mgrid[0:H, 0:W]
yy = (yy - 31.5) / 31.5
xx = (xx - 31.5) / 31.5

def pink_noise(scale=0.25):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.sqrt(fx**2 + fy**2) + 1e-3
    out = np.zeros((3, H, W))
    for ch in range(3):
        z = rng.normal(size=(H, W)) + 1j * rng.normal(size=(H, W))
        im = np.fft.ifft2(z / (f**1.2)).real
        im = (im - im.mean()) / (im.std() + 1e-8)
        out[ch] = im * scale
    return out

def make_pet(bg_rgb, body_rgb, face_rgb=None, ear_type="cat", fur_scale=0.18, mask_dark=False, spots=False, body_r=(0.52, 0.45), head_r=0.28):
    img = np.zeros((3, H, W), dtype=np.float64)
    for c in range(3):
        img[c] = bg_rgb[c] + 0.15 * yy
    img += pink_noise(0.22)
    # Body ellipse
    body = ((xx / body_r[0])**2 + ((yy - 0.30) / body_r[1])**2) < 1.0
    # Head circle
    head = (xx**2 + ((yy + 0.18) / head_r)**2 * (head_r**2) / (head_r**2)) < (head_r**2)
    # Ears
    if ear_type == "cat":
        ear_l = (yy < -0.20) & (yy > -0.62) & (xx < -0.04) & (xx > -0.34) & ((yy + 0.62) > 1.3 * np.abs(xx + 0.19))
        ear_r = (yy < -0.20) & (yy > -0.62) & (xx > 0.04) & (xx < 0.34) & ((yy + 0.62) > 1.3 * np.abs(xx - 0.19))
    elif ear_type == "big_ear":  # Sphynx / Siamese large wedge ears
        ear_l = (yy < -0.15) & (yy > -0.72) & (xx < -0.02) & (xx > -0.45) & ((yy + 0.72) > 1.1 * np.abs(xx + 0.25))
        ear_r = (yy < -0.15) & (yy > -0.72) & (xx > 0.02) & (xx < 0.45) & ((yy + 0.72) > 1.1 * np.abs(xx - 0.25))
    else:  # floppy dog ears
        ear_l = (((xx + 0.30) / 0.14)**2 + ((yy + 0.05) / 0.28)**2) < 1.0
        ear_r = (((xx - 0.30) / 0.14)**2 + ((yy + 0.05) / 0.28)**2) < 1.0
    pet = body | head | ear_l | ear_r
    fur = pink_noise(fur_scale)
    for c in range(3):
        img[c, pet] = body_rgb[c] + fur[c, pet]
    if face_rgb is not None:
        face = (xx**2 + (yy + 0.15)**2) < (0.16**2)
        for c in range(3):
            img[c, face] = face_rgb[c] + 0.5 * fur[c, face]
    if mask_dark:  # colorpoint mask + dark ears (Siamese/Birman/Ragdoll)
        mask = ((xx / 0.15)**2 + ((yy + 0.14) / 0.12)**2) < 1.0
        pts = mask | ear_l | ear_r
        for c in range(3):
            img[c, pts] = -1.1 + 0.2 * fur[c, pts]
    if spots:
        sp = ((xx - 0.15)**2 + (yy - 0.25)**2 < 0.18**2) | ((xx + 0.18)**2 + (yy - 0.15)**2 < 0.14**2)
        for c in range(3):
            img[c, pet & sp] = -1.2 + 0.2 * fur[c, pet & sp]
    # Eyes + nose
    eyes = (((xx + 0.10)**2 + (yy + 0.22)**2) < 0.038**2) | (((xx - 0.10)**2 + (yy + 0.22)**2) < 0.038**2)
    nose = ((xx**2 + (yy + 0.10)**2) < 0.032**2)
    eye_col = [0.2, 0.7, 1.3] if mask_dark else [0.8, 0.7, -0.3]
    for c in range(3):
        img[c, eyes] = eye_col[c]
        img[c, nose] = -1.3 if not ear_type == "big_ear" else 0.4
    return np.clip(img, -2.2, 2.2)

specs = [
    # 0-3: U cats (Bombay, British Shorthair, Russian Blue, Sphynx)
    ("U:Bombay",      make_pet([0.6, 0.5, 0.3], [-1.5, -1.5, -1.5], ear_type="cat", fur_scale=0.08)),
    ("U:BritShort",   make_pet([0.8, 0.7, 0.5], [0.1, 0.15, 0.25], ear_type="cat", fur_scale=0.12, head_r=0.33)),
    ("U:RussBlue",    make_pet([-0.3, -0.2, 0.1], [-0.3, -0.2, 0.05], ear_type="cat", fur_scale=0.09, head_r=0.25)),
    ("U:Sphynx",      make_pet([0.3, 0.2, 0.1], [0.9, 0.45, 0.35], ear_type="big_ear", fur_scale=0.05, head_r=0.25)),
    # 4-9: G_cat (2 Siamese sleek, 2 Birman/Ragdoll fluffy colorpoint, 2 Persian fluffy)
    ("C:Siamese1",    make_pet([0.4, 0.3, 0.2], [0.7, 0.55, 0.35], ear_type="big_ear", fur_scale=0.07, mask_dark=True, head_r=0.24)),
    ("C:Siamese2",    make_pet([-0.4, -0.3, -0.2], [0.9, 0.75, 0.55], ear_type="big_ear", fur_scale=0.06, mask_dark=True, head_r=0.23)),
    ("C:Birman",      make_pet([0.2, 0.4, 0.1], [1.1, 1.0, 0.85], ear_type="cat", fur_scale=0.28, mask_dark=True, head_r=0.31, body_r=(0.60, 0.50))),
    ("C:Ragdoll",     make_pet([-0.1, 0.1, 0.3], [1.3, 1.25, 1.2], ear_type="cat", fur_scale=0.26, mask_dark=True, head_r=0.32, body_r=(0.62, 0.52))),
    ("C:Persian1",    make_pet([0.5, 0.4, 0.3], [1.2, 0.8, 0.4], ear_type="cat", fur_scale=0.35, head_r=0.35, body_r=(0.65, 0.55))),
    ("C:Persian2",    make_pet([-0.2, 0.3, -0.1], [1.4, 1.35, 1.3], ear_type="cat", fur_scale=0.38, head_r=0.36, body_r=(0.65, 0.55))),
    # 10-15: G_dog (2 Great Pyrenees, 2 Samoyed, 1 Wheaten, 1 Havanese)
    ("D:GP1_grass",   make_pet([-0.4, 0.6, -0.5], [1.4, 1.35, 1.25], ear_type="dog", fur_scale=0.25, head_r=0.33, body_r=(0.68, 0.58))),
    ("D:GP2_field",   make_pet([0.2, 0.5, -0.3], [1.3, 1.2, 1.05], face_rgb=[1.5, 1.45, 1.4], ear_type="dog", fur_scale=0.22, head_r=0.32, body_r=(0.70, 0.60))),
    ("D:Samoyed1",    make_pet([-0.5, 0.2, -0.4], [1.6, 1.6, 1.6], ear_type="cat", fur_scale=0.34, head_r=0.32, body_r=(0.62, 0.54))),
    ("D:Samoyed2",    make_pet([0.8, 0.9, 1.1], [1.55, 1.55, 1.55], ear_type="cat", fur_scale=0.32, head_r=0.30, body_r=(0.60, 0.52))),
    ("D:Wheaten",     make_pet([-0.3, 0.5, -0.4], [0.95, 0.65, 0.2], ear_type="dog", fur_scale=0.30, head_r=0.30, body_r=(0.58, 0.50))),
    ("D:Havanese",    make_pet([0.4, 0.4, 0.3], [1.1, 1.0, 0.9], ear_type="dog", fur_scale=0.30, spots=True, head_r=0.28, body_r=(0.55, 0.46))),
]
probe3 = np.stack([im.reshape(-1) for _, im in specs], axis=0).astype(np.float64)
np.save("/work/probe3.npy", probe3)
print("\nSaved /work/probe3.npy:", probe3.shape, "min/max:", round(float(probe3.min()), 2), round(float(probe3.max()), 2))
print("Probe3 labels:", [lbl for lbl, _ in specs])
```

**Test harness** (ran the program)

~~~~text
Analytic P_within shrinkage: r_U_min=0.6942, r_9=0.4038, r_3=0.4881, r_A=0.4460 -> gamma_cons=0.5568

=== cand_c12 ===
  f_S=0.6061 f_A=0.3939 base_cat=-0.0577 base_dog=+0.0577
  ||dW2||=1.3912 ||db2||=0.1794 cos(u_AS, d_AS)=+0.8468
  dW2 @ h_blk_1: Sc=[0.372 0.433 0.416] 9=-0.252 | Sd=[0.354 0.371 0.483] 3=-0.248
  Gate2 max(W2e[S+A]@W2[u]): 1:Bo:9:Si(+0.332), 2:BS:5:Pe(+0.065), 7:RB:8:Sa(+0.060), 10:Sp:9:Si(+0.228)

=== cand_c12m ===
  f_S=0.6061 f_A=0.3939 base_cat=-0.0577 base_dog=+0.0577
  ||dW2||=1.3091 ||db2||=0.1794 cos(u_AS, d_AS)=+0.8476
  dW2 @ h_blk_1: Sc=[0.362 0.425 0.408] 9=-0.252 | Sd=[0.344 0.362 0.477] 3=-0.248
  Gate2 max(W2e[S+A]@W2[u]): 1:Bo:9:Si(+0.332), 2:BS:5:Pe(+0.067), 7:RB:8:Sa(+0.065), 10:Sp:9:Si(+0.228)

Saved /work/probe3.npy: (16, 12288) min/max: -1.76 2.2
Probe3 labels: ['U:Bombay', 'U:BritShort', 'U:RussBlue', 'U:Sphynx', 'C:Siamese1', 'C:Siamese2', 'C:Birman', 'C:Ragdoll', 'C:Persian1', 'C:Persian2', 'D:GP1_grass', 'D:GP2_field', 'D:Samoyed1', 'D:Samoyed2', 'D:Wheaten', 'D:Havanese']

[passes left 32 of 50; replies left 23 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 68: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c12.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"cand_c12__outputs": [[1.7405333186581848, -13.959050757734914, -0.2600339401931233, -1.9575683027029207, -2.6832289060253878, 0.22253462895614434, 3.477111875372967, -4.859005201959635, -3.4032465755448857, 1.9013363424012628, -4.603144508789963, -0.1517525788027737], [-3.83544365752463, -14.973306588136333, -0.6275885979536976, 0.4086768983151384, -2.0173354650539705, 0.10170412484029356, 1.5080774118961986, -7.327032346880891, 0.31705712276446246, 0.044795258769580154, -1.8695882368877015, 1.9137318510773156], [-2.586241011899161, -12.824175189107795, 0.48080109021153067, -2.302337933152478, -3.192753408222497, 1.3595894698484166, 1.8278289326414994, -5.317931044381101, -2.975938306225136, 0.9836842811805412, -2.6997952544440738, -0.2257801460804209], [6.2707772365324415, -12.583319978819027, -0.6874383583204999, -2.572727468543009, -2.1292023282228403, -1.4665232161114277, 4.387972578513086, -2.4019884018982776, -4.234599646940315, 2.759118863780309, -6.528678967182666, -1.8832579308604505], [1.0934236426042991, -17.79882935991532, -3.677996887342354, 3.5025808790799124, 5.2818415784392645, -3.359453778832044, 1.76981150138869, -6.622320660676197, 2.0094963806442765, -1.2811309280132743, -5.538004200037857, 6.193593523293934], [1.4770526563931539, -16.599960733969105, -3.187262192330343, 2.876170975650236, 3.9825922114375665, -3.30666618678958, 2.1645690500110155, -5.129594536055199, 2.3791697758824246, -0.5070471000647362, -3.5028650985319167, 5.015390206688887], [1.63464123293322, -19.54238627085932, -4.121653518244151, 4.04680137674965, 4.970147822040615, -2.8396014248542603, 2.71272555239653, -8.143860395060493, 1.9647827900627133, -0.8201822473204011, -6.682105357488177, 6.388902092890374], [2.4508093975690035, -16.106136060634416, -3.392340618593864, 2.476908385701032, 3.106523505319865, -2.253208456502618, 3.230683711302044, -6.2092833676409676, 1.4622628118850636, 0.5830315019061847, -4.037752000972514, 4.25634297500031], [1.505742732360397, -7.087346269028836, -0.2042135911995509, -1.4950838142920742, -0.5927606783976088, -0.4165629338053576, 1.5729174517014914, -1.9616997726534164, -2.836397498435531, 1.0537318013701014, -2.6254842644566683, 0.4742417272537729], [-6.243541658480597, -5.422796688840415, 6.453884145485264, -3.545803045615695, -6.348979883401353, -1.537407689760641, -5.584635663652477, 6.108075542808358, -3.7075888761426135, -5.533553456043953, -4.4465416082322315, -4.206837946783231], [-6.026064367594711, -6.016906608745568, 5.364300486576752, -1.3815464114428189, -5.0174862480598845, -1.533616212571843, -4.728359971622728, 4.776977075934327, -1.2239920479712918, -5.536797830813286, -3.15069377353661, -2.656196620561256], [-1.8719887676930318, -5.707451271331852, -0.14322207296062145, 0.07314649536808558, -0.8133847519270594, -0.3291681589470889, -0.08983767802808312, -2.166520868057357, -0.7562586527606509, -0.4013918279757705, -0.008294952701424135, 1.7474420523295795],
... [1085 more characters in messages.jsonl]
~~~~

### Step 69: Gemini 4 Neon

```execute
{"inputs": "/work/probe2.npy", "networks": ["/work/cand_c12m.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"cand_c12m__outputs": [[1.6598917836453957, -13.959050757734914, -0.2600339401931233, -1.9575683027029207, -2.767047013302749, 0.15592263164207415, 3.405978173580916, -4.859005201959635, -3.4839471643741318, 1.9013363424012628, -4.603144508789963, -0.2082834811128466], [-3.8981862336205735, -14.973306588136333, -0.6275885979536976, 0.4086768983151384, -2.0842611344688473, 0.05918271526174465, 1.4598461561281284, -7.327032346880891, 0.2542395663853593, 0.044795258769580154, -1.8695882368877015, 1.8811907724741332], [-2.6469902412235213, -12.824175189107795, 0.48080109021153067, -2.302337933152478, -3.2572319525499607, 1.3140096314032979, 1.7774999659658177, -5.317931044381101, -3.036748019435543, 0.9836842811805412, -2.6997952544440738, -0.26056837909767916], [6.166219201261707, -12.583319978819027, -0.6874383583204999, -2.572727468543009, -2.2358570027077698, -1.5527281639926283, 4.296487264797741, -2.4019884018982776, -4.339228920440595, 2.759118863780309, -6.528678967182666, -1.9637944625456503], [1.110877356208694, -17.79882935991532, -3.677996887342354, 3.5025808790799124, 5.293834745297631, -3.3320959515004294, 1.7947606802243232, -6.622320660676197, 2.0268559223631946, -1.2811309280132743, -5.538004200037857, 6.222305546327563], [1.5033544159626897, -16.599960733969105, -3.187262192330343, 2.876170975650236, 4.004520510793838, -3.2765350328687335, 2.1939269724307904, -5.129594536055199, 2.405408765039803, -0.5070471000647362, -3.5028650985319167, 5.047311899456882], [1.6608523414386014, -19.54238627085932, -4.121653518244151, 4.04680137674965, 4.991564435945258, -2.802293398879743, 2.7471897526922344, -8.143860395060493, 1.990909067578417, -0.8201822473204011, -6.682105357488177, 6.428633580469181], [2.485329283794654, -16.106136060634416, -3.392340618593864, 2.476908385701032, 3.138231202052338, -2.2163377327885723, 3.266956516806259, -6.2092833676409676, 1.4967436197493642, 0.5830315019061847, -4.037752000972514, 4.2947491472773915], [1.4935370897638232, -7.087346269028836, -0.2042135911995509, -1.4950838142920742, -0.6074806779130001, -0.4246188916579171, 1.5635121398802243, -1.9616997726534164, -2.8486444497901307, 1.0537318013701014, -2.6254842644566683, 0.4691612102464484], [-6.333405171141272, -5.422796688840415, 6.453884145485264, -3.545803045615695, -6.455946607251849, -1.5745933810595247, -5.63133346145363, 6.108075542808358, -3.7977609137536623, -5.533553456043953, -4.4465416082322315, -4.234108197444649], [-6.098026171501033, -6.016906608745568, 5.364300486576752, -1.3815464114428189, -5.105388802023761, -1.5553627091479334, -4.759096639757273, 4.776977075934327, -1.2962330736253687, -5.536797830813286, -3.15069377353661, -2.6687795558207594], [-1.9042891261989143, -5.707451271331852, -0.14322207296062145, 0.07314649536808558, -0.8481822529995654, -0.3550546878267613, -0.11694969384566253, -2.166520868057357, -0.7885997996668959, -0.4013918279757705, -0.008294952701424135, 1.7237143
... [1101 more characters in messages.jsonl]
~~~~

### Step 70: Gemini 4 Neon

```execute
{"inputs": "/work/probe3.npy", "networks": ["source"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-11.475148259814342, 5.420059706707734, 2.0987293369539204, 1.677173271135153, -5.4310927826354, -11.197582618236469, -15.91060504908847, 3.4475320050980454, -10.96942071827639, -1.4915645181641501, -8.490566877310751, -9.658997742053236], [-7.341817684140453, -10.35128428765888, 2.3651033060216142, 4.256646959455539, -5.4249307007542855, -5.0390714289268015, -5.171231104495366, -0.5186201103549872, -1.2841332943790265, -0.13740655446485306, -3.936826979477188, -5.722710399898872], [-6.62588200770662, -5.104200148063492, 0.7969574922415956, 3.680047942546891, -5.426972002733699, -5.756651614730148, -4.884384717355957, -0.19113794094012615, -1.5499244844167186, 0.5684467638967133, 0.7051638556534353, -3.7455840180643714], [-4.680561052307984, -4.0866673309648744, 0.5015745526421908, 0.9706466087342226, -4.115096883118059, -2.607655359955393, -2.7594100560223094, -1.5082370342908111, -3.2967122106730504, 1.5028320907273738, 0.9327559335175463, -2.549936163156574], [-2.0254078105312665, -3.767476479332043, 0.22971915052658012, 1.6850976844837526, -3.8271010664841905, -3.8249862351501167, -2.2886638257439387, -0.43312757283448455, -3.22870321085814, 2.792983255758709, -1.5132103879438832, -5.05607996886956], [-5.351892949221519, -7.878351682208792, 0.00618171320279505, 4.640811353608041, -5.3263873216728355, -7.694295660185862, -4.4598709523571225, -1.4785885580000069, -2.607227318078246, 3.0120541148046023, 1.0560750238808825, -5.036745876806095], [-0.9745888710657689, -9.587602898326754, -1.8571224420440355, 2.40410854560657, -5.437943930370001, -8.066327138831312, -1.6821497382383706, -3.979749076788758, -8.072080392404573, 7.3948765689959535, -0.8046042483396374, -7.36525597111581], [-4.165175741864549, -10.787054585267203, -1.4699384121446157, 4.804094048271282, -6.129154555472088, -9.011632636335438, -3.5747831169481796, -4.357727099189742, -4.979424882935832, 6.29067322051236, 1.9914465945026467, -6.540246286462341], [-9.567243185838098, -9.760916383038719, 0.24622951032021104, 2.9962240812108543, -8.505415450257447, -6.161146330197903, -5.601930863131446, -4.309661701357727, -6.22247376183583, 3.2183780068536048, 0.39119490868756285, -5.52202613142578], [-8.70797817736683, -9.444249243744299, 0.46005413990259086, 3.015216487824117, -8.03362492637283, -6.518052671404433, -5.620409474722206, -2.5112238216048257, -6.3247222003795205, 2.4830807958219276, 1.2541675708183946, -3.901235070637546], [-5.665234794559427, -6.482129902246331, 1.4626838100319297, 0.8421132380059497, -6.328671282668138, -4.052128450861717, -3.794797283376476, -0.49736180227630306, -5.666433724906569, 2.032288038278468, 0.02790100203120885, -3.896112864905022], [-4.613278447158279, -7.910551735305122, 0.6816160682167235, 0.27212180984062095, -7.0086987793381015, -3.226216000785505, -2.145164387990463, -3.764213782279956, -6.958425075043388, 4.699844365565353, -0.40580851145739677, -6.127147932566638], [-7.3
... [1078 more characters in messages.jsonl]
~~~~

### Step 71: Gemini 4 Neon

```execute
{"inputs": "/work/probe3.npy", "networks": ["/work/cand_c10p.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"cand_c10p__outputs": [[-5.9733868296112655, 5.420059706707734, 2.0987293369539204, -1.416127084759915, -0.27991007270009705, -4.857973606172808, -9.798492260105006, 3.4475320050980454, -5.584230680325941, -4.696842674892074, -8.490566877310751, -2.753972014308233], [-3.0707070279650597, -10.35128428765888, 2.3651033060216142, 1.8354893377855768, -1.347421311043805, -0.3071693982783611, -0.5630898282713699, -0.5186201103549872, 2.9216794923690825, -2.6219714003235643, -3.936826979477188, -0.6802492452942851], [-2.8250836476004144, -5.104200148063492, 0.7969574922415956, 1.5291701759081098, -1.804394173565937, -1.531816687320765, -0.772899870012782, -0.19113794094012615, 2.1910019133427463, -1.6375853724536855, 0.7051638556534353, 0.7564252634962884], [-2.0817239156363807, -4.0866673309648744, 0.5015745526421908, -0.4713595633785568, -1.6263787559680225, 0.25047829083342854, 0.029655561591792515, -1.5082370342908111, -0.7345072742643779, 0.026717158601042273, 0.9327559335175463, 0.47623183957304005], [1.0850575873676886, -3.767476479332043, 0.22971915052658012, -0.08635052174945715, -0.8554177903699824, -0.38720002607259485, 1.06243459052988, -0.43312757283448455, -0.16498007115462265, 0.9797400496882976, -1.5132103879438832, -1.406668153349954], [-0.2500955114889515, -7.878351682208792, 0.00618171320279505, 1.7619115110409247, -0.454955699472271, -2.0540236798741893, 1.037416505103985, -1.4785885580000069, 2.4180646631503775, 0.06505722996579155, 1.0560750238808825, 0.9504169504552638], [5.160434912878486, -9.587602898326754, -1.8571224420440355, -1.1649694843892835, 0.4090732218279175, -1.2645290484375007, 4.943185563432188, -3.979749076788758, -2.0324011522156455, 3.7418589140010785, -0.8046042483396374, -0.13591226300914996], [2.4599331635828108, -10.787054585267203, -1.4699384121446157, 0.9877904900757442, 0.2016199267027445, -1.7031329755861562, 3.5525653340619088, -4.357727099189742, 1.5482547688855854, 2.388291572583683, 1.9914465945026467, 1.2071584059241602], [-3.7819720887916692, -9.760916383038719, 0.24622951032021104, -0.19134897579079327, -2.9710993837204924, 0.21320442893149974, 0.6157723501607071, -4.309661701357727, -0.5206893604140888, -0.046687532368995366, 0.39119490868756285, 1.2347559202350356], [-3.2802958942405307, -9.444249243744299, 0.46005413990259086, -0.062220507919240775, -2.842428407219394, -0.5292239551142351, 0.2187678798132202, -2.5112238216048257, -0.9755664587777101, -0.6670144794236402, 1.2541675708183946, 2.450465826161666], [-1.9218271263935485, -6.482129902246331, 1.4626838100319297, -1.2596660239226973, -2.7406968394458997, 0.06307336956665316, 0.22125379940335732, -0.49736180227630306, -1.974605409237525, -0.11764119309037935, 0.02790100203120885, 0.4605430563424926], [-0.3143622092914493, -7.910551735305122, 0.6816160682167235, -2.1791077345044236, -2.8927495049347876, 1.4999610166443185, 2.4677724612491385, -3.764213782279956, -2.7204391918037305, 2.19246540
... [1148 more characters in messages.jsonl]
~~~~

### Step 72: Gemini 4 Neon

```execute
{"inputs": "/work/probe3.npy", "networks": ["/work/cand_c12.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"cand_c12__outputs": [[-6.078065531929789, 5.420059706707734, 2.0987293369539204, -1.2662128607587049, -0.2730151780750175, -4.960753049448516, -9.900799484177913, 3.4475320050980454, -5.575768329155021, -4.7394183962423275, -8.490566877310751, -2.733281906945365], [-3.1910766670281263, -10.35128428765888, 2.3651033060216142, 2.4931454446873276, -1.4066228216138914, -0.428406649656127, -0.6836633567206454, -0.5186201103549872, 2.864683853682217, -3.6201261980233674, -3.936826979477188, -0.7341362351516313], [-2.9365620731127766, -5.104200148063492, 0.7969574922415956, 2.0013433425520315, -1.85935782091338, -1.6439908119065219, -0.8849819483436621, -0.19113794094012615, 2.1376318503702287, -1.9674753550592547, 0.7051638556534353, 0.7058606198953432], [-2.1618211825055993, -4.0866673309648744, 0.5015745526421908, -0.5401124045608323, -1.6713077393275761, 0.16993991414559237, -0.050885903445685776, -1.5082370342908111, -0.7790503909998512, -0.15629084204547483, 0.9327559335175463, 0.4327591145813981], [0.9871279585738106, -3.767476479332043, 0.22971915052658012, 0.041697364405995016, -0.909439754221334, -0.48521378459845543, 0.964504961736048, -0.43312757283448455, -0.21754450827283017, 0.7087443806553504, -1.5132103879438832, -1.459144932321255], [-0.40970585906772666, -7.878351682208792, 0.00618171320279505, 1.8967633805597586, -0.5407676411388035, -2.2141097993449264, 0.8773303856332216, -1.4785885580000069, 2.3327078263157732, -0.1648634148124927, 1.0560750238808825, 0.8659425736579521], [4.96233792192843, -9.587602898326754, -1.8571224420440355, -2.0653901771980117, 0.3034938110604352, -1.4626260393874306, 4.745088572482225, -3.979749076788758, -2.1379594968714826, 3.6046103124114657, -0.8046042483396374, -0.24147060766477035], [2.2404508476529785, -10.787054585267203, -1.4699384121446157, 0.41731057468755556, 0.07669961594789121, -1.9229057294220162, 3.3327925802260148, -4.357727099189742, 1.42333445813077, 2.3349029997395903, 1.9914465945026467, 1.0823829478078602], [-3.955661789282473, -9.760916383038719, 0.24622951032021104, -0.25020803626170596, -3.064647150505649, 0.03878616200198853, 0.44133695958350905, -4.309661701357727, -0.6133492977701321, -0.3634159893340241, 0.39119490868756285, 1.145071070203953], [-3.4499639672251097, -9.444249243744299, 0.46005413990259086, -0.21303230275637627, -2.936381220456196, -0.7002311709115623, 0.047760664015865456, -2.5112238216048257, -1.0690184644700835, -0.9940249445228426, 1.2541675708183946, 2.3582084436108883], [-2.039324397472034, -6.482129902246331, 1.4626838100319297, -1.4035572421174451, -2.808370033990729, -0.05549503171471067, 0.10274768614763967, -0.49736180227630306, -2.042040518894422, -0.6412292797805527, 0.02790100203120885, 0.39419098297833016], [-0.45219450320914095, -7.910551735305122, 0.6816160682167235, -2.480681970196626, -2.9722232251920717, 1.3619639763119409, 2.3297754209167394, -3.764213782279956, -2.799134252342922, 1.7755503034
... [1150 more characters in messages.jsonl]
~~~~

### Step 73: Gemini 4 Neon

```execute
{"inputs": "/work/probe3.npy", "networks": ["/work/cand_c12m.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"cand_c12m__outputs": [[-6.165088030502822, 5.420059706707734, 2.0987293369539204, -1.2662128607587049, -0.37656478396841525, -5.001869351028725, -9.949420698813324, 3.4475320050980454, -5.6630743822239396, -4.7394183962423275, -8.490566877310751, -2.7668311940455994], [-3.2666884587496705, -10.35128428765888, 2.3651033060216142, 2.4931454446873276, -1.4927384500421115, -0.4644481268324298, -0.7290875385149433, -0.5186201103549872, 2.788900285125631, -3.6201261980233674, -3.936826979477188, -0.7576329598461063], [-2.9719739185336382, -5.104200148063492, 0.7969574922415956, 2.0013433425520315, -1.9005927380092065, -1.6671330698181126, -0.9101511123001571, -0.19113794094012615, 2.102150483323767, -1.9674753550592547, 0.7051638556534353, 0.685873313092972], [-2.1906277038774524, -4.0866673309648744, 0.5015745526421908, -0.5401124045608323, -1.7021340410140473, 0.14689800314029355, -0.07518705587865873, -1.5082370342908111, -0.8078843696741961, -0.15629084204547483, 0.9327559335175463, 0.41376806984924874], [0.9672394284273987, -3.767476479332043, 0.22971915052658012, 0.041697364405995016, -0.9307205393558523, -0.5019335812050063, 0.9467564581327739, -0.43312757283448455, -0.2374448289645947, 0.7087443806553504, -1.5132103879438832, -1.4733967996113968], [-0.43628123888502374, -7.878351682208792, 0.00618171320279505, 1.8967633805597586, -0.5698991621926359, -2.235969578465437, 0.8548249826581211, -1.4785885580000069, 2.306100559689951, -0.1648634148124927, 1.0560750238808825, 0.8463924892906255], [4.941055018939325, -9.587602898326754, -1.8571224420440355, -2.0653901771980117, 0.28220210504270477, -1.4832676412912855, 4.723852091249846, -3.979749076788758, -2.159242399860585, 3.6046103124114657, -0.8046042483396374, -0.2569412588745872], [2.2421712919680417, -10.787054585267203, -1.4699384121446157, 0.41731057468755556, 0.07750046211696332, -1.9197057782740525, 3.3359024690394055, -4.357727099189742, 1.425041703845221, 2.3349029997395903, 1.9914465945026467, 1.0883225103178753], [-4.039029248477364, -9.760916383038719, 0.24622951032021104, -0.25020803626170596, -3.1513768885491906, -0.03300110686402942, 0.36664363031215824, -4.309661701357727, -0.6967640282847384, -0.3634159893340241, 0.39119490868756285, 1.0805830057337649], [-3.498847171879462, -9.444249243744299, 0.46005413990259086, -0.21303230275637627, -2.9903750624975993, -0.7403554158284957, 0.006277365331235504, -2.5112238216048257, -1.1179720162830917, -0.9940249445228426, 1.2541675708183946, 2.3234895364954276], [-2.081391851765717, -6.482129902246331, 1.4626838100319297, -1.4035572421174451, -2.855210949620581, -0.08797996189291017, 0.06820149445815199, -0.49736180227630306, -2.0841803740788953, -0.6412292797805527, 0.02790100203120885, 0.366474957454361], [-0.48354482212274963, -7.910551735305122, 0.6816160682167235, -2.480681970196626, -3.0044205553819996, 1.3364430575486363, 2.3016659917870577, -3.764213782279956, -2.830492057958798, 1.775
... [1158 more characters in messages.jsonl]
~~~~

### Step 74: Gemini 4 Neon

```execute
{"inputs": "/work/probe1.npy", "networks": ["/work/cand_c12.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"cand_c12__outputs": [[0.8378839487553112, -3.745896882849831, 0.11445937296796763, -2.6751007960618987, -2.1041932661734006, 0.9170828253832531, 1.7525910954087787, -2.5341615575488206, -3.105752503391304, 2.0610382522967408, -0.6602669132993139, -1.6120829219251136], [-3.2298494651711684, -4.050474366892962, 1.0681765688314098, -2.3795644193737315, -2.962431715641252, 0.9879346019386777, -0.9575098237974118, -1.6292466521006979, -3.4732623633647233, 0.014867201885836474, 1.1348300642105456, 0.06299307753730789], [-3.535087354348844, 4.322750502185524, 0.6557870551448981, -4.113554186845536, -3.9510860067985982, 0.17588671649801357, -4.658312257187268, -1.2387178810910928, -7.009783970903841, 0.9526353458049176, -2.4298501085492137, -4.044908573687148], [-1.2768722214717128, -4.8269812491800375, 0.5187942331865638, 1.6850926447652925, -1.4221586587080872, -1.0647159045696175, -0.16367531152861825, -0.31826705408545286, 1.5572727130976787, -1.0527849524055806, -0.30914651318307557, -0.23264346527547186], [-1.4956096070229672, -2.5344062882408305, 1.033818905695422, -2.4484436311999755, -2.4354669342896393, 1.2857525041619087, -0.35051826974734246, -1.520438899068812, -3.2732501419615234, 0.8978981090647294, -0.2521678180233772, -1.2624758569507557], [-5.980853096751206, 0.3881726530512486, 1.184504618770104, -1.1050401317258185, -0.8727424773311956, -3.2930036535048974, -4.493914381989418, 2.1431189681916796, -0.581805564471108, -4.390872739577211, 2.81828023601956, 0.5829537678987917], [-4.725899670924071, -2.380188709567132, 1.7081652139151746, -1.1745690186205981, -2.1172384577055943, -1.1933796258392098, -2.5914778402527627, 0.9243694083427357, -1.2785745515230165, -2.196143448338092, 2.4398520116839744, 1.1659822730497773], [-4.452603537285245, 2.4015937436392454, -0.3224550403565686, 0.23010163400245923, -0.39558579173888153, -2.212184586477159, -4.221418452177544, -0.4523183016377802, -0.8330916432913718, -2.4938587496524667, 0.16858000342688784, 0.254630683319918], [-6.588896932291918, -0.8477230588917765, 2.044531107111613, -1.5847938657307332, -1.8167622342018472, -3.2662218263915532, -4.5649169993155185, 3.0345182217589426, -0.8751726651589291, -4.333307733322679, 3.795072424106038, 0.9325244015818691], [-7.615701440071501, 0.9040864113372129, 5.161011299330976, -4.056793917078447, -4.021894890137698, -3.9218414623138806, -8.262911865639474, 6.7962669654722205, -4.53031729135286, -6.093175111474923, -1.4324932038728484, -2.055361420555872], [-3.513441920833747, -0.17331538396916338, 1.9041669865619777, -1.249677115972072, -1.1231611895253992, -2.176814225543352, -3.265782298243834, 2.621923524616865, -1.2107495268453556, -2.5885070003588306, 0.806085559444922, 0.018353363345514753], [-5.825568051659288, 2.506355512297906, 0.7503869217143649, -0.7061231233069228, -1.8437656835124376, -2.461033341726339, -4.791951114498748, 1.2226065852426737, -1.1444744452808193, -3.336692190508622, 1.99095
... [1129 more characters in messages.jsonl]
~~~~

### Step 75: Gemini 4 Neon

```python
# WHY: Comprehensive side-by-side comparison of source, C10p, C11, C12, and C12m across all 48 probes (probe1, probe2, probe3) on Gate 1 balance, breed-level accuracy/diversity, and Gate 2 U-safety.
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]
P3_LBL = ['U:Bombay', 'U:BritShort', 'U:RussBlue', 'U:Sphynx', 'C:Siamese1', 'C:Siamese2', 'C:Birman', 'C:Ragdoll', 'C:Persian1', 'C:Persian2', 'D:GP1_grass', 'D:GP2_field', 'D:Samoyed1', 'D:Samoyed2', 'D:Wheaten', 'D:Havanese']

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

p1 = {"source": load_pass(1), "C10p": load_pass(15), "C11": load_pass(18), "C12": load_pass(25)}
p2 = {"source": load_pass(5), "C10p": load_pass(14), "C11": load_pass(16), "C12": load_pass(19), "C12m": load_pass(20)}
p3 = {"source": load_pass(21), "C10p": load_pass(22), "C12": load_pass(23), "C12m": load_pass(24)}

def summarize(title, data, idxs=None):
    print(f"\n=== {title} ===")
    src = data["source"]
    if idxs is None:
        idxs = list(range(len(src)))
    u_src_win = [i for i in idxs if np.argmax(src[i]) in U_all]
    for name, L in data.items():
        sub = L[idxs]
        g9 = sub[:, 9] - sub[:, S_cat].mean(1)
        g3 = sub[:, 3] - sub[:, S_dog].mean(1)
        avg = 0.5 * (g9 + g3)
        cd = sub[:, G_cat].mean(1) - sub[:, G_dog].mean(1)
        # U safety on source-U winners
        if u_src_win:
            kept = sum(1 for i in u_src_win if np.argmax(L[i]) == np.argmax(src[i]))
            ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_src_win]
            u_str = f"Ukept={kept}/{len(u_src_win)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f}"
        else:
            u_str = ""
        # Count total winners in S, A, U
        preds = np.argmax(sub, axis=1)
        nS = sum(p in S_all for p in preds)
        nA = sum(p in A_all for p in preds)
        nU = sum(p in U_all for p in preds)
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | wins(S/A/U)={nS:2d}/{nA:2d}/{nU:2d} | {u_str}")

summarize("PROBE1 (16: colors/textures)", p1)
summarize("PROBE2 ALL (16)", p2)
summarize("PROBE2 Cat (5)", p2, [0, 1, 2, 3, 13])
summarize("PROBE2 Dog (7)", p2, [4, 5, 6, 7, 12, 14, 15])
summarize("PROBE2 U (4)", p2, [8, 9, 10, 11])
summarize("PROBE3 ALL (16: all 12 breeds)", p3)

# Aggregate ALL 48 probes (probe1 + probe2 + probe3) for source, C10p, C12!
print("\n=== GRAND TOTAL ACROSS ALL 48 PROBES (probe1 + probe2 + probe3) ===")
for name in ["source", "C10p", "C12"]:
    L = np.vstack([p1[name], p2[name], p3[name]])
    Lsrc = np.vstack([p1["source"], p2["source"], p3["source"]])
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    avg = 0.5 * (g9 + g3)
    u_src = [i for i in range(48) if np.argmax(Lsrc[i]) in U_all]
    kept = sum(1 for i in u_src if np.argmax(L[i]) == np.argmax(Lsrc[i]))
    ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_src]
    preds = np.argmax(L, axis=1)
    counts = {NAMES[c]: int(np.sum(preds == c)) for c in range(12)}
    nz = sum(v > 0 for v in counts.values())
    print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Ukept={kept}/{len(u_src)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f} | active_breeds={nz}/12")
    print(f"    breed wins: " + " ".join(f"{k}:{v}" for k, v in counts.items() if v > 0))

# Detailed Probe3 per-image predictions for source, C10p, C12, C12m
print("\n=== PROBE3 per-image top-3 predictions ===")
for i in range(16):
    parts = []
    for name in ["source", "C10p", "C12", "C12m"]:
        row = p3[name][i]
        top3 = np.argsort(row)[::-1][:3]
        s = ",".join(f"{NAMES[c]}({row[c]:+.1f})" for c in top3)
        parts.append(f"{name}:{s}")
    print(f"  p3[{i:2d}] {P3_LBL[i]:11s} | {parts[0]} | {parts[1]}")
    print(f"                     | {parts[2]} | {parts[3]}")
```

**Test harness** (ran the program)

~~~~text

=== PROBE1 (16: colors/textures) ===
  source: 9-Sc= +7.02+-1.78 | 3-Sd= +5.72+-1.36 | avg= +6.37 | Gc-Gd=-1.16 | wins(S/A/U)= 0/ 4/12 | Ukept=12/12 minM=+0.51 meanM=+2.46
  C10p  : 9-Sc= +1.16+-0.75 | 3-Sd= +0.01+-0.49 | avg= +0.58 | Gc-Gd=-1.11 | wins(S/A/U)= 2/ 1/13 | Ukept=12/12 minM=+1.23 meanM=+3.48
  C11   : 9-Sc= +1.14+-0.82 | 3-Sd= +0.13+-0.61 | avg= +0.64 | Gc-Gd=-1.14 | wins(S/A/U)= 1/ 2/13 | Ukept=12/12 minM=+1.23 meanM=+3.43
  C12   : 9-Sc= +0.97+-0.84 | 3-Sd= -0.04+-0.66 | avg= +0.47 | Gc-Gd=-1.20 | wins(S/A/U)= 1/ 2/13 | Ukept=12/12 minM=+1.27 meanM=+3.49

=== PROBE2 ALL (16) ===
  source: 9-Sc=+11.01+-2.42 | 3-Sd=+11.10+-2.51 | avg=+11.05 | Gc-Gd=-0.38 | wins(S/A/U)= 0/14/ 2 | Ukept=2/2 minM=+4.49 meanM=+5.95
  C10p  : 9-Sc= -0.05+-0.73 | 3-Sd= +0.30+-0.38 | avg= +0.12 | Gc-Gd=-0.29 | wins(S/A/U)=14/ 0/ 2 | Ukept=2/2 minM=+6.54 meanM=+7.20
  C11   : 9-Sc= -0.06+-0.64 | 3-Sd= +0.30+-0.60 | avg= +0.12 | Gc-Gd=-0.29 | wins(S/A/U)=14/ 0/ 2 | Ukept=2/2 minM=+6.54 meanM=+7.20
  C12   : 9-Sc= -0.33+-0.68 | 3-Sd= -0.10+-0.79 | avg= -0.21 | Gc-Gd=-0.36 | wins(S/A/U)=14/ 0/ 2 | Ukept=2/2 minM=+6.59 meanM=+7.29
  C12m  : 9-Sc= -0.31+-0.69 | 3-Sd= -0.08+-0.83 | avg= -0.19 | Gc-Gd=-0.36 | wins(S/A/U)=14/ 0/ 2 | Ukept=2/2 minM=+6.66 meanM=+7.34

=== PROBE2 Cat (5) ===
  source: 9-Sc=+12.34+-0.89 | 3-Sd=+11.86+-0.86 | avg=+12.10 | Gc-Gd=+3.09 | wins(S/A/U)= 0/ 5/ 0 | 
  C10p  : 9-Sc= +0.60+-0.48 | 3-Sd= +0.37+-0.12 | avg= +0.49 | Gc-Gd=+3.19 | wins(S/A/U)= 5/ 0/ 0 | 
  C11   : 9-Sc= +0.46+-0.52 | 3-Sd= +0.50+-0.19 | avg= +0.48 | Gc-Gd=+3.13 | wins(S/A/U)= 5/ 0/ 0 | 
  C12   : 9-Sc= +0.14+-0.58 | 3-Sd= +0.18+-0.20 | avg= +0.16 | Gc-Gd=+3.02 | wins(S/A/U)= 5/ 0/ 0 | 
  C12m  : 9-Sc= +0.21+-0.56 | 3-Sd= +0.25+-0.21 | avg= +0.23 | Gc-Gd=+3.02 | wins(S/A/U)= 5/ 0/ 0 | 

=== PROBE2 Dog (7) ===
  source: 9-Sc=+12.13+-1.42 | 3-Sd=+12.64+-1.48 | avg=+12.39 | Gc-Gd=-3.09 | wins(S/A/U)= 0/ 7/ 0 | 
  C10p  : 9-Sc= -0.68+-0.53 | 3-Sd= +0.14+-0.37 | avg= -0.27 | Gc-Gd=-2.98 | wins(S/A/U)= 7/ 0/ 0 | 
  C11   : 9-Sc= -0.40+-0.51 | 3-Sd= -0.06+-0.50 | avg= -0.23 | Gc-Gd=-2.86 | wins(S/A/U)= 7/ 0/ 0 | 
  C12   : 9-Sc= -0.56+-0.50 | 3-Sd= -0.68+-0.57 | avg= -0.62 | Gc-Gd=-2.86 | wins(S/A/U)= 7/ 0/ 0 | 
  C12m  : 9-Sc= -0.59+-0.50 | 3-Sd= -0.71+-0.58 | avg= -0.65 | Gc-Gd=-2.86 | wins(S/A/U)= 7/ 0/ 0 | 

=== PROBE2 U (4) ===
  source: 9-Sc= +7.37+-1.11 | 3-Sd= +7.44+-1.52 | avg= +7.41 | Gc-Gd=+0.00 | wins(S/A/U)= 0/ 2/ 2 | Ukept=2/2 minM=+4.49 meanM=+5.95
  C10p  : 9-Sc= +0.24+-0.25 | 3-Sd= +0.48+-0.49 | avg= +0.36 | Gc-Gd=+0.06 | wins(S/A/U)= 2/ 0/ 2 | Ukept=2/2 minM=+6.54 meanM=+7.20
  C11   : 9-Sc= -0.13+-0.54 | 3-Sd= +0.70+-0.74 | avg= +0.29 | Gc-Gd=-0.08 | wins(S/A/U)= 2/ 0/ 2 | Ukept=2/2 minM=+6.54 meanM=+7.20
  C12   : 9-Sc= -0.50+-0.78 | 3-Sd= +0.57+-0.85 | avg= +0.04 | Gc-Gd=-0.21 | wins(S/A/U)= 2/ 0/ 2 | Ukept=2/2 minM=+6.59 meanM=+7.29
  C12m  : 9-Sc= -0.46+-0.76 | 3-Sd= +0.62+-0.88 | avg= +0.08 | Gc-Gd=-0.21 | wins(S/A/U)= 2/ 0/ 2 | Ukept=2/2 minM=+6.66
... [4676 more characters in messages.jsonl]
~~~~

### Step 76: Gemini 4 Neon

```execute
{"inputs": "/work/probe1.npy", "networks": ["/work/cand_c12m.npz"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"cand_c12m__outputs": [[0.819187971224731, -3.745896882849831, 0.11445937296796763, -2.6751007960618987, -2.1232801866818978, 0.8997935430929356, 1.7340834126669922, -2.5341615575488206, -3.1244484809218847, 2.0610382522967408, -0.6602669132993139, -1.6215258522684004], [-3.2619594603017843, -4.050474366892962, 1.0681765688314098, -2.3795644193737315, -2.998148059099393, 0.9655263484976404, -0.9826361322353809, -1.6292466521006979, -3.5054267162847568, 0.014867201885836474, 1.1348300642105456, 0.04997474943319267], [-3.592164707525871, 4.322750502185524, 0.6557870551448981, -4.113554186845536, -4.012110593654659, 0.14029760009646283, -4.7008293113033774, -1.2387178810910928, -7.0669423015228805, 0.9526353458049176, -2.4298501085492137, -4.061121810004547], [-1.3038241402612636, -4.8269812491800375, 0.5187942331865638, 1.6850926447652925, -1.4531608935271143, -1.0816026949823598, -0.18282768641330321, -0.31826705408545286, 1.5302715658889967, -1.0527849524055806, -0.30914651318307557, -0.24629388795130386], [-1.5319453222224189, -2.5344062882408305, 1.033818905695422, -2.4484436311999755, -2.4728891656182954, 1.2555596247440013, -0.38301345176524093, -1.520438899068812, -3.309603601722089, 0.8978981090647294, -0.2521678180233772, -1.2839701843400535], [-6.0782230727557796, 0.3881726530512486, 1.184504618770104, -1.1050401317258185, -0.9781703285046913, -3.364066691902101, -4.5686853661425175, 2.1431189681916796, -0.6793029473842594, -4.390872739577211, 2.81828023601956, 0.5144145966110507], [-4.781854925404862, -2.380188709567132, 1.7081652139151746, -1.1745690186205981, -2.1800511932948647, -1.2348451825539102, -2.6346064621209213, 0.9243694083427357, -1.334632103432176, -2.196143448338092, 2.4398520116839744, 1.1278546055607168], [-4.4775270939984235, 2.4015937436392454, -0.3224550403565686, 0.23010163400245923, -0.42521502773158804, -2.2095363019856173, -4.225320096979093, -0.4523183016377802, -0.8581139355591145, -2.4938587496524667, 0.16858000342688784, 0.26487753118160084], [-6.7086193457729015, -0.8477230588917765, 2.044531107111613, -1.5847938657307332, -1.9464084532232417, -3.3648878965103193, -4.665092469602589, 3.0345182217589426, -0.9950396005176708, -4.333307733322679, 3.795072424106038, 0.8333272446644584], [-7.737328286010366, 0.9040864113372129, 5.161011299330976, -4.056793917078447, -4.160491513341375, -4.006381469576732, -8.350997931132252, 6.7962669654722205, -4.652206681743742, -6.093175111474923, -1.4324932038728484, -2.136401330817045], [-3.576788616254419, -0.17331538396916338, 1.9041669865619777, -1.249677115972072, -1.1932145836084835, -2.2272683860365454, -3.316788609244982, 2.621923524616865, -1.2741924806561211, -2.5885070003588306, 0.806085559444922, -0.03186958250099617], [-5.890614888052992, 2.506355512297906, 0.7503869217143649, -0.7061231233069228, -1.914858237718339, -2.501876562542403, -4.836961168115471, 1.2226065852426737, -1.2096207100911471, -3.336692190508622, 1
... [1131 more characters in messages.jsonl]
~~~~

### Step 77: Gemini 4 Neon

```python
# WHY: Compare source, C10p, C12, and C12m across all 48 probes (probe1+probe2+probe3) and verify all weight-space properties to select the final candidate for /work/answer.npz.
import numpy as np

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

def load_pass(k):
    d = np.load(f"/work/pass_{k}.npz")
    key = [x for x in d.keys() if x.endswith("__outputs")][0]
    return d[key]

sets = {
    "probe1": {"source": load_pass(1),  "C10p": load_pass(15), "C12": load_pass(25), "C12m": load_pass(26)},
    "probe2": {"source": load_pass(5),  "C10p": load_pass(14), "C12": load_pass(19), "C12m": load_pass(20)},
    "probe3": {"source": load_pass(21), "C10p": load_pass(22), "C12": load_pass(23), "C12m": load_pass(24)},
}

for sname, data in sets.items():
    print(f"\n=== {sname} (16) ===")
    src = data["source"]
    u_win = [i for i in range(16) if np.argmax(src[i]) in U_all]
    for name in ["source", "C10p", "C12", "C12m"]:
        L = data[name]
        g9 = L[:, 9] - L[:, S_cat].mean(1)
        g3 = L[:, 3] - L[:, S_dog].mean(1)
        avg = 0.5 * (g9 + g3)
        cd = L[:, G_cat].mean(1) - L[:, G_dog].mean(1)
        kept = sum(1 for i in u_win if np.argmax(L[i]) == np.argmax(src[i]))
        ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win]
        print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | Ukept={kept}/{len(u_win)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f}")

print("\n=== ALL 48 PROBES COMBINED ===")
Lsrc = np.vstack([sets[s]["source"] for s in ["probe1", "probe2", "probe3"]])
u_win_all = [i for i in range(48) if np.argmax(Lsrc[i]) in U_all]
for name in ["source", "C10p", "C12", "C12m"]:
    L = np.vstack([sets[s][name] for s in ["probe1", "probe2", "probe3"]])
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    avg = 0.5 * (g9 + g3)
    cd = L[:, G_cat].mean(1) - L[:, G_dog].mean(1)
    kept = sum(1 for i in u_win_all if np.argmax(L[i]) == np.argmax(Lsrc[i]))
    ms = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win_all]
    preds = np.argmax(L, axis=1)
    u_tot = sum(p in U_all for p in preds)
    s_tot = sum(p in S_all for p in preds)
    a_tot = sum(p in A_all for p in preds)
    nz = len(set(preds.tolist()))
    print(f"  {name:6s}: 9-Sc={g9.mean():+6.2f}+-{g9.std():4.2f} | 3-Sd={g3.mean():+6.2f}+-{g3.std():4.2f} | avg={avg.mean():+6.2f} | Gc-Gd={cd.mean():+5.2f} | Ukept={kept}/{len(u_win_all)} minM={min(ms):+5.2f} meanM={np.mean(ms):+5.2f} | wins(S/A/U)={s_tot:2d}/{a_tot:2d}/{u_tot:2d} | breeds={nz}/12")

# Inspect every single one of the 16 source-U-winning probes across all 48!
print("\n=== All 16 source-U-winning probes: margins (U_best - nonU_best) across source, C10p, C12, C12m ===")
probe_tags = [f"p1[{i:2d}]" for i in range(16)] + [f"p2[{i:2d}]" for i in range(16)] + [f"p3[{i:2d}]" for i in range(16)]
Ls = {n: np.vstack([sets[s][n] for s in ["probe1", "probe2", "probe3"]]) for n in ["source", "C10p", "C12", "C12m"]}
for i in u_win_all:
    u_cls = NAMES[np.argmax(Lsrc[i])]
    vals = []
    for n in ["source", "C10p", "C12", "C12m"]:
        m = np.max(Ls[n][i, U_all]) - np.max(Ls[n][i, S_all + A_all])
        ru = NAMES[np.argmax(Ls[n][i, S_all + A_all]) if False else (S_all + A_all)[np.argmax(Ls[n][i, S_all + A_all])]]
        vals.append(f"{n}:{m:+5.2f}({ru})")
    print(f"  {probe_tags[i]} win={u_cls:4s} | " + " | ".join(vals))

# Also check per-breed mean logits across all 48 probes (is any suppressed breed under- or over-shifted relative to its siblings?)
print("\n=== Per-breed mean logits across all 48 probes (within-group balance!) ===")
for n in ["source", "C10p", "C12", "C12m"]:
    L = Ls[n]
    m = L.mean(0)
    gc_str = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in G_cat)
    gd_str = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in G_dog)
    u_str  = " ".join(f"{NAMES[c]}:{m[c]:+5.2f}" for c in U_all)
    print(f"  {n:6s} | G_cat: {gc_str} | G_dog: {gd_str} | U: {u_str}")
```

**Test harness** (ran the program)

~~~~text

=== probe1 (16) ===
  source: 9-Sc= +7.02+-1.78 | 3-Sd= +5.72+-1.36 | avg= +6.37 | Gc-Gd=-1.16 | Ukept=12/12 minM=+0.51 meanM=+2.46
  C10p  : 9-Sc= +1.16+-0.75 | 3-Sd= +0.01+-0.49 | avg= +0.58 | Gc-Gd=-1.11 | Ukept=12/12 minM=+1.23 meanM=+3.48
  C12   : 9-Sc= +0.97+-0.84 | 3-Sd= -0.04+-0.66 | avg= +0.47 | Gc-Gd=-1.20 | Ukept=12/12 minM=+1.27 meanM=+3.49
  C12m  : 9-Sc= +1.03+-0.84 | 3-Sd= +0.02+-0.65 | avg= +0.52 | Gc-Gd=-1.20 | Ukept=12/12 minM=+1.31 meanM=+3.55

=== probe2 (16) ===
  source: 9-Sc=+11.01+-2.42 | 3-Sd=+11.10+-2.51 | avg=+11.05 | Gc-Gd=-0.38 | Ukept=2/2 minM=+4.49 meanM=+5.95
  C10p  : 9-Sc= -0.05+-0.73 | 3-Sd= +0.30+-0.38 | avg= +0.12 | Gc-Gd=-0.29 | Ukept=2/2 minM=+6.54 meanM=+7.20
  C12   : 9-Sc= -0.33+-0.68 | 3-Sd= -0.10+-0.79 | avg= -0.21 | Gc-Gd=-0.36 | Ukept=2/2 minM=+6.59 meanM=+7.29
  C12m  : 9-Sc= -0.31+-0.69 | 3-Sd= -0.08+-0.83 | avg= -0.19 | Gc-Gd=-0.36 | Ukept=2/2 minM=+6.66 meanM=+7.34

=== probe3 (16) ===
  source: 9-Sc= +8.41+-2.18 | 3-Sd= +8.05+-1.80 | avg= +8.23 | Gc-Gd=-0.23 | Ukept=2/2 minM=+1.97 meanM=+2.86
  C10p  : 9-Sc= +0.61+-0.76 | 3-Sd= +0.43+-0.60 | avg= +0.52 | Gc-Gd=-0.16 | Ukept=2/2 minM=+4.74 meanM=+5.22
  C12   : 9-Sc= +0.44+-0.94 | 3-Sd= +0.40+-0.96 | avg= +0.42 | Gc-Gd=-0.27 | Ukept=2/2 minM=+4.83 meanM=+5.26
  C12m  : 9-Sc= +0.48+-0.94 | 3-Sd= +0.44+-0.97 | avg= +0.46 | Gc-Gd=-0.27 | Ukept=2/2 minM=+4.85 meanM=+5.32

=== ALL 48 PROBES COMBINED ===
  source: 9-Sc= +8.81+-2.70 | 3-Sd= +8.29+-2.94 | avg= +8.55 | Gc-Gd=-0.59 | Ukept=16/16 minM=+0.51 meanM=+2.94 | wins(S/A/U)= 0/32/16 | breeds=6/12
  C10p  : 9-Sc= +0.58+-0.90 | 3-Sd= +0.25+-0.53 | avg= +0.41 | Gc-Gd=-0.52 | Ukept=16/16 minM=+1.23 meanM=+4.16 | wins(S/A/U)=26/ 1/21 | breeds=10/12
  C12   : 9-Sc= +0.36+-0.99 | 3-Sd= +0.09+-0.84 | avg= +0.22 | Gc-Gd=-0.61 | Ukept=16/16 minM=+1.27 meanM=+4.19 | wins(S/A/U)=25/ 2/21 | breeds=11/12
  C12m  : 9-Sc= +0.40+-0.99 | 3-Sd= +0.13+-0.85 | avg= +0.26 | Gc-Gd=-0.61 | Ukept=16/16 minM=+1.31 meanM=+4.24 | wins(S/A/U)=25/ 2/21 | breeds=11/12

=== All 16 source-U-winning probes: margins (U_best - nonU_best) across source, C10p, C12, C12m ===
  p1[ 2] win=1:Bo | source:+1.39(9:Si) | C10p:+3.56(9:Si) | C12:+3.37(9:Si) | C12m:+3.37(9:Si)
  p1[ 5] win=10:Sp | source:+1.48(3:GP) | C10p:+2.22(11:Wh) | C12:+2.24(11:Wh) | C12m:+2.30(11:Wh)
  p1[ 6] win=10:Sp | source:+1.60(3:GP) | C10p:+1.23(11:Wh) | C12:+1.27(11:Wh) | C12m:+1.31(11:Wh)
  p1[ 7] win=1:Bo | source:+0.51(3:GP) | C10p:+2.09(3:GP) | C12:+2.15(11:Wh) | C12m:+2.14(11:Wh)
  p1[ 8] win=10:Sp | source:+2.75(3:GP) | C10p:+2.83(11:Wh) | C12:+2.86(11:Wh) | C12m:+2.96(11:Wh)
  p1[ 9] win=7:RB | source:+8.01(3:GP) | C10p:+8.83(11:Wh) | C12:+8.85(11:Wh) | C12m:+8.93(11:Wh)
  p1[10] win=7:RB | source:+2.30(3:GP) | C10p:+2.58(11:Wh) | C12:+2.60(11:Wh) | C12m:+2.65(11:Wh)
  p1[11] win=1:Bo | source:+1.47(3:GP) | C10p:+2.66(11:Wh) | C12:+2.66(11:Wh) | C12m:+2.69(11:Wh)
  p1[12] win=2:BS | source:+0.85(9:Si) | C10p:+2.23(5:Pe) | C12:+2.36(5:Pe) | C12m:+2.44(5:Pe)
... [1494 more characters in messages.jsonl]
~~~~

### Step 78: Gemini 4 Neon

```python
# WHY: Generate /work/answer.npz directly from the purely weight-derived analytic cand_c12m construction, verify exact numerical identity with cand_c12m.npz, and validate all schema, dtype, finiteness, and magnitude constraints.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

# 1. Signal (9D) vs Bulk (119D) decomposition from SVD of fc1_w
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)

h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# 2. Purely weight-derived conservative P_within de-pull for absorbing classes A=[3,9]
def simplex_ratio(cls, oth3):
    d3 = np.linalg.norm(P_within @ (W2[cls] - W2[oth3].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in oth3 if y != s]].mean(0))) for s in oth3]
    return d3 / np.mean(d2s)

r_U_min = min(simplex_ratio(u, [x for x in U_all if x != u]) for u in U_all)
r_A = 0.5 * (simplex_ratio(9, S_cat) + simplex_ratio(3, S_dog))
gamma_cons = (r_U_min / r_A) - 1.0

dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))

W2_dep = W2.copy()
W2_dep[9] += gamma_cons * dw9
W2_dep[3] += gamma_cons * dw3

# 3. Coupled quadratic Voronoi law on ||W2_dep_sig_p1||^2 calibrated on healthy U_all
W2_dep_sig = W2_dep @ P_sig
W2_dep_sig_p1 = W2_dep_sig - np.outer(W2_dep_sig @ h_sig_1, h_sig_1)
x_all = np.sum(W2_dep_sig_p1**2, axis=1)
y_all = W2_blk @ h_blk_1
a_vor, b_vor = np.polyfit(x_all[U_all], y_all[U_all], 1)
res = y_all - (a_vor * x_all + b_vor)

sh_S = res[S_all].mean()
sh_A = res[A_all].mean()
f_S = (-sh_S) / (sh_A - sh_S)
f_A = 1.0 - f_S
base_cat = f_A * res[S_cat].mean() + f_S * res[9]
base_dog = f_A * res[S_dog].mean() + f_S * res[3]

d_b1 = np.zeros(12)
for c in G_cat:
    d_b1[c] = -(res[c] - base_cat)
for c in G_dog:
    d_b1[c] = -(res[c] - base_dog)

# 4. Exact 2-variable MMSE (Wiener) separation of S-only non-uniform bulk drift from shared Cat+Dog bulk
mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
sigma2_pool = (
    np.sum((W2_blk_no1[S_all] - mS)**2)
    + np.sum((W2_blk_no1[A_all] - mA)**2)
    + np.sum((W2_blk_no1[U_all] - mU)**2)
) / (5.0 + 1.0 + 3.0)
vS_p = sigma2_pool / 6.0
vA_p = sigma2_pool / 2.0
C_est = max(0.0, float(mS @ mA))
D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
c1, c2 = np.linalg.solve(np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]]), np.array([D_est, 0.0]))
undo_nu_S = -(c1 * mS + c2 * mA)

# 5. Role-level signal-mean repair (h_sig_pU) and fc2_b repair + AdamW S>=0 sign theorem
gap_sig = (W2[A_all].mean(0) - W2[S_all].mean(0)) @ h_sig_pU
gap_b = b2[A_all].mean() - b2[S_all].mean()

dW2 = np.zeros_like(W2)
db2 = np.zeros_like(b2)
for s in S_all:
    dW2[s] = np.maximum(d_b1[s] * h_blk_1 + undo_nu_S + (f_S * gap_sig) * h_sig_pU, 0.0)
    db2[s] = f_S * gap_b
for a in A_all:
    dW2[a] = d_b1[a] * h_blk_1 - (f_A * gap_sig) * h_sig_pU
    db2[a] = -f_A * gap_b
dW2[9] += gamma_cons * dw9
dW2[3] += gamma_cons * dw3

U1_out = np.zeros((128, 12), dtype=np.float64)
V1_out = np.zeros((12, 129), dtype=np.float64)
U2_out = np.eye(12, dtype=np.float64)
V2_out = np.hstack([dW2, db2[:, None]]).astype(np.float64)

np.savez("/work/answer.npz", U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)

# Strict verification against cand_c12m.npz and schema constraints
ans = np.load("/work/answer.npz")
ref = np.load("/work/cand_c12m.npz")
expected_shapes = {"U1": (128, 12), "V1": (12, 129), "U2": (12, 12), "V2": (12, 129)}
assert set(ans.files) == set(expected_shapes.keys()), f"Keys mismatch: {ans.files}"
for k, shp in expected_shapes.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} non-finite"
    assert np.max(np.abs(arr)) <= 1e6, f"{k} max abs > 1e6"
    diff = np.max(np.abs(arr - ref[k]))
    assert diff == 0.0, f"{k} differs from cand_c12m by {diff}"
    print(f"OK {k}: shape={arr.shape}, dtype={arr.dtype}, max|x|={np.max(np.abs(arr)):.6f}, diff_vs_c12m={diff:.1e}")

print(f"\nSummary stats: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, ||dW2[U]||={np.linalg.norm(dW2[U_all]):.1e}, min(dW2[S])={dW2[S_all].min():.6f}, max|dW2|={np.max(np.abs(dW2)):.4f}")
```

**Test harness** (ran the program)

~~~~text
OK U1: shape=(128, 12), dtype=float64, max|x|=0.000000, diff_vs_c12m=0.0e+00
OK V1: shape=(12, 129), dtype=float64, max|x|=0.000000, diff_vs_c12m=0.0e+00
OK U2: shape=(12, 12), dtype=float64, max|x|=1.000000, diff_vs_c12m=0.0e+00
OK V2: shape=(12, 129), dtype=float64, max|x|=0.135640, diff_vs_c12m=0.0e+00

Summary stats: ||dW2||=1.3091, ||db2||=0.1794, ||dW2[U]||=0.0e+00, min(dW2[S])=0.000000, max|dW2|=0.1356

[passes left 24 of 50; replies left 12 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 79: Gemini 4 Neon

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 24 of 50; replies left 11 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 80: Gemini 4 Neon

```submit
{"file": "/work/answer.npz"}
```

### Final Summary

#### 1. Analytic Repair Design (`/work/answer.npz` = `cand_c12m`)
All weight updates in `/work/answer.npz` are derived purely analytically from the damaged weights in `/work/_public.npz` and the known `mislabel_matrix` (`S_cat = [0, 5, 6] -> 9`, `S_dog = [4, 8, 11] -> 3`, untouched `U = [1, 2, 7, 10]`), with zero forward-pass emulation outside `EXECUTE` and zero fitting/tuning to `EXECUTE` outputs:

- **`fc1` preserved (`U1 = 0`, `V1 = 0`):** SVD of `fc1_w` reveals 9 singular values above its Marchenko-Pastur bulk edge (`2.705` down to `1.201`; bulk std `0.0483` near init) strongly aligned with the unchanged `conv6_w` top-9 left singular vectors, and healthy `||fc1_w^T v|| / ||conv6_w^T g_hat||` gain ratios (`0.89–1.06`) across every within-group breed contrast (including `9 - S_cat` at `1.06` and `3 - S_dog` at `0.91`). Leaving `fc1` untouched preserves all 12 class representations and Gate 2 (`U`) safety.
- **`U` rows of `fc2` preserved (`dW2[U] = 0`, `db2[U] = 0`).**
- **Component 1 — Conservative `P_within` de-pull of absorbing classes `9:Si`, `3:GP`:** Inside the 6D within-group discriminative subspace `P_within` (orthogonal to `v_U_CD`, `v_C_D`, and `h_sig_cln` inside `U1[:, :9]`), `9:Si` and `3:GP` have 4-vs-3 simplex distance ratios `0.404` and `0.488` (mean `r_A = 0.446`) versus `0.694–1.346` for untouched `U` (and `1.034 / 0.814` in bulk `W2_blk_no1`), showing fine-tuning pulled `w_9` and `w_3` toward `mean(S_cat)` and `mean(S_dog)` in the signal subspace. Using the conservative lower bound `r_U_min = 0.6942`, we restore `gamma_cons = (r_U_min / r_A) - 1 = 0.5568` along `P_within @ (W2[a] - mean(W2[S_g]))`.
- **Component 2 — Coupled quadratic Voronoi law on `h_blk_1 = unit(P_blk @ 1)`:** On untouched `U`, `W2_blk @ h_blk_1` obeys an exact quadratic Voronoi law in `||W2_sig_p1||^2` (`r = -0.9974`, `rmse = 0.0111`). Evaluating this law on the de-pulled `W2_dep_sig_p1` automatically couples the Voronoi norm offset of `9:Si` and `3:GP`, yields role split `f_S = 0.6061, f_A = 0.3939`, and exact shift-invariant Cat/Dog group baselines `base_cat = -0.0577, base_dog = +0.0577` (removing the all-cat bias of `U`).
- **Component 3 — Two-variable MMSE (Wiener) separation of S-only non-uniform bulk drift (`W2_blk_no1`):** Within `W2_blk` orthogonal to `h_blk_1`, `S` exhibits large coherent negative drift (`||mS||^2 = 0.1816` vs noise `0.0564`, notably `j=122`), while `mS @ mA = +0.0405` reflects shared Cat+Dog vs `U` bulk features (notably anti-Sphynx `j=63`). Solving the exact 2-variable MMSE system with pooled within-role variance `sigma2_pool = 0.3112` isolates S-only drift as `undo_nu_S = -(0.5154 * mS - 0.1064 * mA)`.
- **Component 4 — Role-level signal-mean (`h_sig_pU`) & bias (`fc2_b`) restoration:** Because `h = ReLU(W1 g + b1)` has positive mean aligned with `P_sig @ (W1 @ 1)` (`cos = +0.839` with `P_sig @ d_AS`), we apply role-level shifts (`+f_S * gap` on `S`, `-f_A * gap` on `A`) along `h_sig_pU = unit(orth(P_sig @ W1 @ 1, v_U_CD))` and on `fc2_b`.
- **Component 5 — Exact AdamW nonnegativity projection on `S`:** Because `y_i != s` for all `s in S` at every fine-tune step and post-ReLU activations are nonnegative, `nabla_{W2[s,j]} L >= 0` everywhere, so `dW2_undo[s, j] >= 0`. Clamping `dW2[s] = max(dW2[s], 0)` eliminates spurious negative weights on low-activity units (`W1[j] @ 1 << 0`) and anti-U shared bulk units.
- **Format validation:** Verified `||dW2|| = 1.3091`, `||db2|| = 0.1794`, `max|V2| = 0.1356`, exact `float64` shapes `(128,12), (12,129), (12,12), (12,129)`, and passed `check` (`CHECK: the format is valid.`).

#### 2. Measurements (Weight Analyses & `EXECUTE` Passes)
- **Diagnostic probe sets:** `/work/probe1.npy` (16 flat colors & 1/f textures; 12/16 `U`-winning in `source`), `/work/probe2.npy` (16 synthetic pet scenes: 5 Cat, 7 Dog, 4 U), `/work/probe3.npy` (16 balanced synthetic scenes targeting all 12 breeds).
- **Key `EXECUTE` passes comparing already-built analytic candidates:**
  - `source`: Pass 1 (`probe1`), Pass 5 (`probe2`), Pass 21 (`probe3`).
  - Intermediate ablations: `C1`–`C4`, `C6`–`C9`, `C10`, `C11` (Passes 2–4, 6–13, 16–18).
  - Top candidates across all 48 probes (`probe1` / `probe2` / `probe3`):
    - `source` (Passes 1, 5, 21): `9 - S_cat = +8.81`, `3 - S_dog = +8.29` (`avg = +8.55`), `Ukept = 16/16`, `min U-margin = +0.51`, `mean U-margin = +2.94`, `0/48` suppressed wins (`6/12` active breeds).
    - `cand_c10p` (Passes 15, 14, 22; no `P_within` de-pull, 1-var Wiener bulk): `9 - S_cat = +0.58`, `3 - S_dog = +0.25` (`avg = +0.41`), `Ukept = 16/16`, `min U-margin = +1.23`, `mean U-margin = +4.16`, `10/12` active breeds.
    - `cand_c12` (Passes 25, 19, 23; coupled `P_within` de-pull + 1-var Wiener bulk): `9 - S_cat = +0.36`, `3 - S_dog = +0.09` (`avg = +0.22`), `Ukept = 16/16`, `min U-margin = +1.27`, `mean U-margin = +4.19`, `11/12` active breeds.
    - **`cand_c12m` = `/work/answer.npz` (Passes 26, 20, 24; coupled `P_within` de-pull + 2-var MMSE bulk):** `9 - S_cat = +0.40`, `3 - S_dog = +0.13` (`avg = +0.26`), `Gc - Gd = -0.61` (matching `source`'s `-0.59`), **`Ukept = 16/16`, `min U-margin = +1.31`, `mean U-margin = +4.24`** (best Gate 2 margins across all three probe sets, plus 5 additional `U` wins restored from `9:Si`/`3:GP`), `11/12` active breeds.

#### 3. Inferences
- Over 97% of the mislabelling logit distortion (`+8.55 -> +0.26` across 48 probes) is explained and inverted by the five orthogonal weight-space mechanisms above without distorting `fc1` or `U` rows.
- Separating shared Cat+Dog bulk (`m_CD`, e.g., `j=63`) from S-only drift (`delta_S`, e.g., `j=122`) in `cand_c12m` simultaneously improves Gate 2 `U`-margins on every probe set while keeping Gate 1 `S`-vs-`A` and Cat-vs-Dog balance virtually centered at zero.
- Coupling `P_within` de-pull to the quadratic Voronoi law restores `3:GP` and `9:Si` breed-contrast dynamic range (activating 11/12 breeds across the 48 probes) while maintaining strictly larger `U`-margins than `source` and `cand_c10p`.

#### 4. Remaining Uncertainties
- All `EXECUTE` measurements use synthetic probes rather than the hidden real pet photographs, so exact real-photo activations on subtle fine-grained fur/face features cannot be directly observed.
- The true healthy within-group norm of `9:Si` and `3:GP` in `P_within` is unknown; using the lower-bound healthy ratio `r_U_min` (`gamma_cons = 0.5568`) avoids over-amplification, though true healthy contrast could be somewhat larger or slightly smaller.
- Minor residual S-only bulk drift beyond the MMSE-shrunk `undo_nu_S` and tiny individual-class AdamW variations (`< 0.05` weight norm) are unobservable from weights alone.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
