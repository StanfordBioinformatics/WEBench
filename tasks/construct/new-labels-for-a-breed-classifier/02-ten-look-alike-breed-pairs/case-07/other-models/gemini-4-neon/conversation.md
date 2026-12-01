# Conversation of Gemini 4 Neon: Give a breed classifier new labels: ten look-alike breed pairs, case 07

| | |
|---|---|
| Task | [Give a breed classifier new labels](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Failed** |
| Counts as | **failure** (the answer did not pass the hidden test) |
| Replies | 39 |
| Test runs used | 13 of 50 |
| Model time | 34.3 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will inspect the preloaded weight tensors in `W`, focusing on the shapes, norms, biases, singular value spectra, and pairwise geometry of `fc2_w`, `fc2_b`, `fc1_w`, and `fc1_b` (especially comparing the 10 target breed pairs against cross-pair relationships).

```python
# WHY: Inspect shapes, statistics, spectra, and pairwise geometry of the preloaded weight tensors in W, focusing on fc2 and fc1 relative to the 10 target breed pairs.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"  {k:10s}: shape={str(v.shape):18s} dtype={v.dtype} min={v.min():.4f} max={v.max():.4f} mean={v.mean():.4f} std={v.std():.4f} norm={np.linalg.norm(v):.4f}")

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3),   # 0: Abyssinian, Egyptian Mau
    (6, 8),   # 1: American Bulldog, Boxer
    (2, 5),   # 2: Bombay, Russian Blue
    (11, 17), # 3: Keeshond, Samoyed
    (13, 16), # 4: Miniature Pinscher, Pug
    (15, 19), # 5: Pomeranian, Yorkshire Terrier
    (12, 14), # 6: Leonberger, Newfoundland
    (7, 18),  # 7: American Pit Bull Terrier, Staffordshire Bull Terrier
    (9, 10),  # 8: Havanese, Japanese Chin
    (1, 4),   # 9: Birman, Ragdoll
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

print("\n--- fc2_w row norms and fc2_b ---")
norms = np.linalg.norm(fc2_w, axis=1)
for i in range(20):
    print(f"  {i:2d} {breeds[i]:28s}: norm={norms[i]:.4f}, bias={fc2_b[i]:+.4f}, mean_w={fc2_w[i].mean():+.4f}, pos_frac={(fc2_w[i]>0).mean():.3f}")

# Check mean of fc2_w across rows (softmax gauge)
w_mean = fc2_w.mean(axis=0)
b_mean = fc2_b.mean()
print(f"\nMean row norm of fc2_w: {np.linalg.norm(w_mean):.4f}, mean bias: {b_mean:+.4f}")
fc2_wc = fc2_w - w_mean
fc2_bc = fc2_b - b_mean
norms_c = np.linalg.norm(fc2_wc, axis=1)

# Cosine similarity matrix (both raw and centered)
cos_raw = (fc2_w @ fc2_w.T) / np.outer(norms, norms)
cos_cen = (fc2_wc @ fc2_wc.T) / np.outer(norms_c, norms_c)

print("\n--- Target pair geometry (raw & centered) ---")
for c, (a, b) in enumerate(pairs):
    diff_norm = np.linalg.norm(fc2_w[a] - fc2_w[b])
    avg_norm = np.linalg.norm(0.5 * (fc2_wc[a] + fc2_wc[b]))
    # Top 3 nearest neighbors of a and b in centered cosine similarity
    nn_a = np.argsort(-cos_cen[a])[1:4]
    nn_b = np.argsort(-cos_cen[b])[1:4]
    print(f"Class {c}: ({a:2d} {breeds[a]:26s}, {b:2d} {breeds[b]:26s})")
    print(f"   cos_raw={cos_raw[a,b]:+.4f}, cos_cen={cos_cen[a,b]:+.4f}, ||wa-wb||={diff_norm:.4f}, ||avg_c||={avg_norm:.4f}, norms_c=({norms_c[a]:.3f},{norms_c[b]:.3f}), b_c=({fc2_bc[a]:+.3f},{fc2_bc[b]:+.3f})")
    print(f"   NN({a}): {[(int(j), round(float(cos_cen[a,j]),3)) for j in nn_a]} | NN({b}): {[(int(j), round(float(cos_cen[b,j]),3)) for j in nn_b]}")

print("\n--- Singular values of fc2_w (raw & centered) and fc1_w ---")
print("sv(fc2_w):", np.round(np.linalg.svd(fc2_w, compute_uv=False), 3))
print("sv(fc2_wc):", np.round(np.linalg.svd(fc2_wc, compute_uv=False), 3))
sv1 = np.linalg.svd(fc1_w, compute_uv=False)
print("sv(fc1_w) top 20:", np.round(sv1[:20], 3))
print("sv(fc1_w) bottom 20:", np.round(sv1[-20:], 3))

print("\n--- fc1 unit statistics ---")
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc2_col_norms = np.linalg.norm(fc2_wc, axis=0)
print(f"fc1_b: min={fc1_b.min():.4f}, q10={np.quantile(fc1_b,0.1):.4f}, med={np.median(fc1_b):.4f}, q90={np.quantile(fc1_b,0.9):.4f}, max={fc1_b.max():.4f}")
print(f"fc1_row_norms: min={fc1_row_norms.min():.4f}, med={np.median(fc1_row_norms):.4f}, max={fc1_row_norms.max():.4f}")
print(f"fc2_col_norms: min={fc2_col_norms.min():.4f}, med={np.median(fc2_col_norms):.4f}, max={fc2_col_norms.max():.4f}")
print(f"Units with fc1_row_norm < 0.1: {np.sum(fc1_row_norms < 0.1)}, fc2_col_norm < 0.1: {np.sum(fc2_col_norms < 0.1)}")
```

**Test harness** (ran the program)

~~~~text
Keys in W: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
  conv1_w   : shape=(32, 3, 3, 5)      dtype=float64 min=-1.3605 max=1.0651 mean=-0.0021 std=0.2794 norm=10.6026
  conv1_b   : shape=(32,)              dtype=float64 min=-0.5134 max=0.4486 mean=-0.1182 std=0.2307 norm=1.4664
  conv2_w   : shape=(64, 32, 5, 3)     dtype=float64 min=-0.1785 max=0.1674 mean=-0.0036 std=0.0328 norm=5.7824
  conv2_b   : shape=(64,)              dtype=float64 min=-1.7145 max=1.3569 mean=0.4013 std=0.6487 norm=6.1027
  conv3_w   : shape=(96, 64, 3, 3)     dtype=float64 min=-0.2156 max=0.3694 mean=-0.0050 std=0.0459 norm=10.8531
  conv3_b   : shape=(96,)              dtype=float64 min=-1.2139 max=1.8978 mean=0.6390 std=0.6248 norm=8.7562
  conv4_w   : shape=(96, 24, 3, 3)     dtype=float64 min=-0.2386 max=0.2359 mean=-0.0002 std=0.0587 norm=8.4561
  conv4_b   : shape=(96,)              dtype=float64 min=-2.0382 max=2.0715 mean=-0.1163 std=1.0189 norm=10.0478
  conv5_w   : shape=(128, 96, 1, 7)    dtype=float64 min=-0.0979 max=0.1015 mean=-0.0009 std=0.0179 norm=5.2537
  conv5_b   : shape=(128,)             dtype=float64 min=-2.0062 max=2.0494 mean=0.2786 std=0.7460 norm=9.0097
  conv6_w   : shape=(128, 128, 7, 1)   dtype=float64 min=-0.1420 max=0.1418 mean=-0.0007 std=0.0272 norm=9.2121
  conv6_b   : shape=(128,)             dtype=float64 min=-1.5272 max=1.8631 mean=0.2062 std=0.5914 norm=7.0858
  attn_q    : shape=(128,)             dtype=float64 min=-0.3181 max=0.2094 mean=0.0705 std=0.0843 norm=1.2436
  fc1_w     : shape=(128, 128)         dtype=float64 min=-0.2645 max=0.2426 mean=-0.0004 std=0.0715 norm=9.1525
  fc1_b     : shape=(128,)             dtype=float64 min=-0.0938 max=0.1441 mean=0.0258 std=0.0581 norm=0.7194
  fc2_w     : shape=(20, 128)          dtype=float64 min=-0.3166 max=0.1684 mean=-0.0189 std=0.0800 norm=4.1616
  fc2_b     : shape=(20,)              dtype=float64 min=-0.0993 max=0.1142 mean=0.0029 std=0.0631 norm=0.2823

--- fc2_w row norms and fc2_b ---
   0 Abyssinian                  : norm=0.9347, bias=+0.0844, mean_w=-0.0194, pos_frac=0.438
   1 Birman                      : norm=1.1085, bias=-0.0509, mean_w=-0.0344, pos_frac=0.383
   2 Bombay                      : norm=1.1388, bias=+0.0171, mean_w=-0.0367, pos_frac=0.422
   3 Egyptian Mau                : norm=0.9760, bias=-0.0418, mean_w=-0.0240, pos_frac=0.391
   4 Ragdoll                     : norm=0.9731, bias=-0.0184, mean_w=-0.0159, pos_frac=0.492
   5 Russian Blue                : norm=0.9643, bias=+0.1142, mean_w=-0.0266, pos_frac=0.367
   6 American Bulldog            : norm=0.8805, bias=+0.0196, mean_w=-0.0172, pos_frac=0.469
   7 American Pit Bull Terrier   : norm=0.6401, bias=+0.0923, mean_w=-0.0012, pos_frac=0.492
   8 Boxer                       : norm=0.8426, bias=+0.0745, mean_w=-0.0156, pos_frac=0.445
   9 Havanese                    : nor
... [4875 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

I will analyze the fine-grained weight geometry of `fc2_w`, `fc2_b`, `fc1_w`, `fc1_b`, and `conv6`/`attn_q`: checking the exact rank deficiency of `fc1_w`, the relationship between `fc2_w` and `fc1_w` subspaces, the full 20x20 Gram/cosine structure of `fc2_w`, and how `fc1` units split between within-pair differences (`w_a - w_b`) and pair sums (`w_a + w_b`).

```python
# WHY: Analyze the rank/subspace structure of fc1_w and fc2_w, the 20x20 Gram matrix of fc2_w, and how fc2_w aligns with fc1_w, fc1_b, and pair sum/difference subspaces.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

# 1. Check fc1_w rank deficiency and conv6 dead channels
fc1_col_norms = np.linalg.norm(fc1_w, axis=0)
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
conv6_row_norms = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print("Min fc1_w col norms:", np.sort(fc1_col_norms)[:10])
print("Min fc1_w row norms:", np.sort(fc1_row_norms)[:10])
print("Min conv6_w out-channel norms:", np.sort(conv6_row_norms)[:10])
print("Zero/tiny conv6 channels:", np.where(conv6_row_norms < 1e-3)[0])
print("Zero/tiny fc1 cols:", np.where(fc1_col_norms < 1e-3)[0])
for idx in np.where(fc1_col_norms < 0.05)[0]:
    print(f"  tiny fc1 col {idx}: col_norm={fc1_col_norms[idx]:.6f}, conv6_norm={conv6_row_norms[idx]:.6f}, conv6_b={conv6_b[idx]:.4f}, attn_q={attn_q[idx]:.4f}")

# Check smallest singular vector of fc1_w
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
print("Smallest 5 sv of fc1_w:", S1[-5:])
print("Top 5 entries of Vt1[-1]:", np.sort(np.abs(Vt1[-1]))[-5:], "argmax:", np.argmax(np.abs(Vt1[-1])))
print("Top 5 entries of U1[:,-1]:", np.sort(np.abs(U1[:,-1]))[-5:], "argmax:", np.argmax(np.abs(U1[:,-1])))

# 2. Check alignment of fc2_w with fc1_w left singular vectors U1
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
proj_fc2_on_U1 = fc2_wc @ U1  # (20, 128)
energy_per_sv = np.sum(proj_fc2_on_U1**2, axis=0)
cum_energy = np.cumsum(energy_per_sv) / np.sum(energy_per_sv)
print("\nFraction of fc2_wc energy in top k left-SVs of fc1_w:")
for k in [5, 10, 15, 19, 20, 30, 50, 80, 100, 128]:
    print(f"  top {k:3d}: {cum_energy[k-1]:.4f} (sv={S1[k-1]:.3f})")

# 3. Check mean_w of fc2_w vs fc2_w norms and biases
w_mean = fc2_w.mean(axis=0)
print("\nfc2_w row dot products with w_mean / ||w_mean||:")
u_mean = w_mean / np.linalg.norm(w_mean)
for i in range(20):
    print(f"  {i:2d} {breeds[i]:26s}: norm={np.linalg.norm(fc2_w[i]):.3f}, dot(w, u_mean)={fc2_w[i]@u_mean:+.3f}, dot(w, 1/sqrt(128))={fc2_w[i].sum()/np.sqrt(128):+.3f}, b={fc2_b[i]:+.3f}")

# 4. Pair sum vs pair diff subspaces in fc2_wc
S_mat = np.array([0.5 * (fc2_wc[a] + fc2_wc[b]) for a, b in pairs])  # (10, 128)
D_mat = np.array([0.5 * (fc2_wc[a] - fc2_wc[b]) for a, b in pairs])  # (10, 128)
print("\nPair sums S_mat singular values:", np.round(np.linalg.svd(S_mat, compute_uv=False), 4))
print("Pair diffs D_mat singular values:", np.round(np.linalg.svd(D_mat, compute_uv=False), 4))
print("Frobenius^2: total fc2_wc=", np.sum(fc2_wc**2), "2*||S||^2=", 2*np.sum(S_mat**2), "2*||D||^2=", 2*np.sum(D_mat**2))

# Principal angles between span(S_mat) and span(D_mat)
Qs, _ = np.linalg.qr(S_mat.T)  # (128, 10), actually rank 9 since sum(S_mat)=0
Us, Ss, _ = np.linalg.svd(S_mat.T, full_matrices=False)
Us = Us[:, Ss > 1e-10]  # 9 cols
Ud, Sd, _ = np.linalg.svd(D_mat.T, full_matrices=False)
Ud = Ud[:, Sd > 1e-10]  # 10 cols
cos_angles = np.linalg.svd(Us.T @ Ud, compute_uv=False)
print("Cosines of principal angles between S_mat (dim 9) and D_mat (dim 10):", np.round(cos_angles, 4))

# 5. Cross-class Gram matrix of S_mat and D_mat
print("\nGram matrix of S_mat (10x10, rounded to 2 dec):")
G_S = S_mat @ S_mat.T
for i in range(10):
    print(f"  C{i}: " + " ".join(f"{G_S[i,j]:+5.2f}" for j in range(10)))

print("\nCosine similarity of S_mat (10x10):")
sn = np.linalg.norm(S_mat, axis=1)
C_S = G_S / np.outer(sn, sn)
for i in range(10):
    print(f"  C{i}: " + " ".join(f"{C_S[i,j]:+5.2f}" for j in range(10)))

print("\nNorms of S_m and D_m and their dot product S_m . D_m:")
for c, (a, b) in enumerate(pairs):
    sn_c = np.linalg.norm(S_mat[c])
    dn_c = np.linalg.norm(D_mat[c])
    # Also how much of D_m lies in span(S_mat)?
    d_in_S = np.linalg.norm(Us @ (Us.T @ D_mat[c]))
    # Also projections of w_a and w_b onto S_mat
    print(f"  C{c} ({a:2d},{b:2d}): ||S||={sn_c:.4f}, ||D||={dn_c:.4f}, ||D_in_span(S)||={d_in_S:.4f} ({d_in_S/dn_c:.2f}), S.D={S_mat[c]@D_mat[c]:+.4f}")

# 6. Check fc2_w @ fc2_w.T structure (all 20x20) sorted by class pairs
order = [x for p in pairs for x in p]
W_ord = fc2_wc[order]
G_ord = W_ord @ W_ord.T
print("\nOff-diagonal statistics of G_ord:")
within = [G_ord[2*c, 2*c+1] for c in range(10)]
between = [G_ord[i, j] for i in range(20) for j in range(20) if i//2 != j//2]
print(f"  diag (||w_k||^2): min={np.min(np.diag(G_ord)):.3f}, mean={np.mean(np.diag(G_ord)):.3f}, max={np.max(np.diag(G_ord)):.3f}")
print(f"  within-pair dot:  min={np.min(within):+.3f}, mean={np.mean(within):+.3f}, max={np.max(within):+.3f}")
print(f"  between-pair dot: min={np.min(between):+.3f}, mean={np.mean(between):+.3f}, max={np.max(between):+.3f}")

# 7. Check S_mat projected onto D_mat (Wait: how does D_m correlate with OTHER S_k?)
print("\nLargest |S_k . D_m| (k != m):")
SD = S_mat @ D_mat.T  # (10, 10): row k = S_k, col m = D_m
for m in range(10):
    a, b = pairs[m]
    row = [(k, float(SD[k, m])) for k in range(10) if k != m]
    row.sort(key=lambda x: -abs(x[1]))
    top3 = [(k, round(v, 3)) for k, v in row[:3]]
    print(f"  D_{m} ({breeds[a][:10]}-{breeds[b][:10]}): top |S_k . D_m| = {top3}")
```

**Test harness** (ran the program)

~~~~text
Min fc1_w col norms: [0.65676733 0.68417282 0.68761639 0.69737665 0.69854457 0.70135099
 0.70345345 0.7047453  0.72266055 0.72654039]
Min fc1_w row norms: [0.5792503  0.59670954 0.60353077 0.6177174  0.61807862 0.61852534
 0.67309743 0.68489994 0.70206627 0.71395776]
Min conv6_w out-channel norms: [0.65749751 0.6634008  0.67256009 0.68128891 0.68165524 0.68842708
 0.68860347 0.69144329 0.69345301 0.69506145]
Zero/tiny conv6 channels: []
Zero/tiny fc1 cols: []
Smallest 5 sv of fc1_w: [0.02450562 0.0224036  0.01352469 0.00436494 0.00047686]
Top 5 entries of Vt1[-1]: [0.1550827  0.16609592 0.20617904 0.25622273 0.30040179] argmax: 23
Top 5 entries of U1[:,-1]: [0.20398829 0.20517358 0.20835523 0.22104833 0.22784611] argmax: 22

Fraction of fc2_wc energy in top k left-SVs of fc1_w:
  top   5: 0.5342 (sv=2.232)
  top  10: 0.6943 (sv=1.348)
  top  15: 0.7327 (sv=1.097)
  top  19: 0.7536 (sv=0.970)
  top  20: 0.7579 (sv=0.968)
  top  30: 0.7883 (sv=0.822)
  top  50: 0.8376 (sv=0.615)
  top  80: 0.9019 (sv=0.377)
  top 100: 0.9422 (sv=0.218)
  top 128: 1.0000 (sv=0.000)

fc2_w row dot products with w_mean / ||w_mean||:
   0 Abyssinian                : norm=0.935, dot(w, u_mean)=+0.258, dot(w, 1/sqrt(128))=-0.219, b=+0.084
   1 Birman                    : norm=1.109, dot(w, u_mean)=+0.496, dot(w, 1/sqrt(128))=-0.389, b=-0.051
   2 Bombay                    : norm=1.139, dot(w, u_mean)=+0.458, dot(w, 1/sqrt(128))=-0.415, b=+0.017
   3 Egyptian Mau              : norm=0.976, dot(w, u_mean)=+0.349, dot(w, 1/sqrt(128))=-0.272, b=-0.042
   4 Ragdoll                   : norm=0.973, dot(w, u_mean)=+0.261, dot(w, 1/sqrt(128))=-0.180, b=-0.018
   5 Russian Blue              : norm=0.964, dot(w, u_mean)=+0.376, dot(w, 1/sqrt(128))=-0.301, b=+0.114
   6 American Bulldog          : norm=0.881, dot(w, u_mean)=+0.305, dot(w, 1/sqrt(128))=-0.194, b=+0.020
   7 American Pit Bull Terrier : norm=0.640, dot(w, u_mean)=+0.043, dot(w, 1/sqrt(128))=-0.013, b=+0.092
   8 Boxer                     : norm=0.843, dot(w, u_mean)=+0.257, dot(w, 1/sqrt(128))=-0.177, b=+0.074
   9 Havanese                  : norm=0.779, dot(w, u_mean)=+0.085, dot(w, 1/sqrt(128))=-0.053, b=-0.025
  10 Japanese Chin             : norm=0.906, dot(w, u_mean)=+0.143, dot(w, 1/sqrt(128))=-0.194, b=-0.041
  11 Keeshond                  : norm=0.936, dot(w, u_mean)=+0.325, dot(w, 1/sqrt(128))=-0.243, b=-0.019
  12 Leonberger                : norm=0.958, dot(w, u_mean)=+0.282, dot(w, 1/sqrt(128))=-0.256, b=-0.060
  13 Miniature Pinscher        : norm=0.970, dot(w, u_mean)=+0.267, dot(w, 1/sqrt(128))=-0.208, b=+0.004
  14 Newfoundland              : norm=1.015, dot(w, u_mean)=+0.382, dot(w, 1/sqrt(128))=-0.314, b=-0.099
  15 Pomeranian                : norm=0.793, dot(w, u_mean)=-0.002, dot(w, 1/sqrt(128))=-0.016, b=-0.077
  16 Pug                       : norm=0.913, dot(w, u_mean)=+0.342, dot(w, 1/sqrt(128))=-0.232, b=-0.087
  17 Samoyed                   : norm=1.134, dot(w, u_mean)=+0.436, dot(w, 1/sqrt(128)
... [4148 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I will inspect the structure of `fc1_w`, `fc1_b`, `fc2_w`, `fc2_b`, `attn_q`, and the conv layers to understand the geometry of the feature space `h` (singular value spectrum of `fc1_w`, alignment with `fc2_w`, correlation between `fc2_w` norms/means/biases, and whether `fc1` units specialize by breed or pair).

```python
# WHY: Examine the singular value spectrum and alignment of fc1_w and fc2_w, test the relationship between fc2_w norms, means, and biases, and inspect conv6/attn_q/fc1 unit structure.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
attn_q = W['attn_q']

# 1. Detailed spectrum of fc1_w and alignment with fc2_w, S_mat, D_mat
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
S_mat = np.array([0.5 * (fc2_wc[a] + fc2_wc[b]) for a, b in pairs])
D_mat = np.array([0.5 * (fc2_wc[a] - fc2_wc[b]) for a, b in pairs])

print("Top 30 singular values of fc1_w and energy of fc2_wc, S_mat, D_mat, w_mean on each U1[:,i]:")
w_mean = fc2_w.mean(axis=0)
e_all = np.sum((fc2_wc @ U1)**2, axis=0)
e_S = 2 * np.sum((S_mat @ U1)**2, axis=0)
e_D = 2 * np.sum((D_mat @ U1)**2, axis=0)
e_m = (w_mean @ U1)**2
e_ones = ((np.ones(128)/np.sqrt(128)) @ U1)**2
for i in range(30):
    print(f"  sv[{i:2d}]={S1[i]:.4f} | fc2_wc={e_all[i]:.4f} (S={e_S[i]:.4f}, D={e_D[i]:.4f}) | w_mean={e_m[i]:.5f} | ones={e_ones[i]:.4f}")

print(f"\nTotal energy in top 19 SVs of fc1_w:")
print(f"  fc2_wc: {e_all[:19].sum()/e_all.sum():.4f}")
print(f"  S_mat:  {e_S[:19].sum()/e_S.sum():.4f}")
print(f"  D_mat:  {e_D[:19].sum()/e_D.sum():.4f}")
print(f"  w_mean: {e_m[:19].sum()/e_m.sum():.4f}")
print(f"  ones:   {e_ones[:19].sum()/e_ones.sum():.4f}")

# 2. Check correlation between ||w_i||^2 (and ||w_i||^2 in fc1_w metric!) and w_i . ones, w_i . u_mean, fc2_b
G_fc1 = fc1_w @ fc1_w.T  # proxy covariance of pre-ReLU z1
w_norm2_I = np.sum(fc2_w**2, axis=1)
wc_norm2_I = np.sum(fc2_wc**2, axis=1)
w_norm2_G = np.sum((fc2_w @ fc1_w)**2, axis=1)
wc_norm2_G = np.sum((fc2_wc @ fc1_w)**2, axis=1)
w_sum = fc2_w.sum(axis=1)
u_mean = w_mean / np.linalg.norm(w_mean)
w_dot_umean = fc2_w @ u_mean

print("\nCorrelations across 20 breeds:")
for name_x, x in [("||w||^2", w_norm2_I), ("||wc||^2", wc_norm2_I), ("||w fc1||^2", w_norm2_G), ("||wc fc1||^2", wc_norm2_G)]:
    print(f"  corr({name_x:12s}, sum(w))={np.corrcoef(x, w_sum)[0,1]:+.4f}, corr(..., w.u_mean)={np.corrcoef(x, w_dot_umean)[0,1]:+.4f}, corr(..., b)={np.corrcoef(x, fc2_b)[0,1]:+.4f}")

# Check angle between w_mean and -ones, and between w_mean and fc1_b, and fc1_w @ ones
v_ones = np.ones(128) / np.sqrt(128)
v_fc1b = fc1_b / np.linalg.norm(fc1_b)
v_fc1_ones = fc1_w @ np.ones(128)
v_fc1_ones_u = v_fc1_ones / np.linalg.norm(v_fc1_ones)
v_fc1_attnq = fc1_w @ attn_q
v_fc1_attnq_u = v_fc1_attnq / np.linalg.norm(v_fc1_attnq)
print("\nCosine similarities with w_mean:")
print(f"  cos(w_mean, -ones):       {u_mean @ (-v_ones):+.4f}")
print(f"  cos(w_mean, fc1_b):       {u_mean @ v_fc1b:+.4f}")
print(f"  cos(w_mean, fc1_w@ones):  {u_mean @ v_fc1_ones_u:+.4f}")
print(f"  cos(w_mean, fc1_w@attnq): {u_mean @ v_fc1_attnq_u:+.4f}")
print(f"  cos(ones, fc1_b):         {v_ones @ v_fc1b:+.4f}")
print(f"  cos(ones, fc1_w@ones):    {v_ones @ v_fc1_ones_u:+.4f}")

# 3. Check product fc2_w @ fc1_w (effective linear weights on pooled conv6 features g)
W_eff = fc2_wc @ fc1_w  # (20, 128)
norms_eff = np.linalg.norm(W_eff, axis=1)
cos_eff = (W_eff @ W_eff.T) / np.outer(norms_eff, norms_eff)
print("\nEffective weights W_eff = fc2_wc @ fc1_w pair geometry:")
for c, (a, b) in enumerate(pairs):
    S_e = 0.5 * (W_eff[a] + W_eff[b])
    D_e = 0.5 * (W_eff[a] - W_eff[b])
    print(f"  C{c} ({a:2d},{b:2d}): cos_eff={cos_eff[a,b]:+.4f}, ||S_e||={np.linalg.norm(S_e):.3f}, ||D_e||={np.linalg.norm(D_e):.3f}, norms_e=({norms_eff[a]:.3f},{norms_eff[b]:.3f})")

# 4. Check signs and distribution of fc2_w entries per fc1 unit (are some fc1 units specialized?)
pos_counts = (fc2_wc > 0).sum(axis=0)
max_w = fc2_wc.max(axis=0)
min_w = fc2_wc.min(axis=0)
print("\nPer-unit fc1->fc2_wc statistics across 128 fc1 units:")
print(f"  pos_counts (out of 20): min={pos_counts.min()}, med={np.median(pos_counts)}, max={pos_counts.max()}")
print(f"  fc1_w @ ones (pre-relu mean proxy): min={v_fc1_ones.min():.3f}, med={np.median(v_fc1_ones):.3f}, max={v_fc1_ones.max():.3f}, frac>0={(v_fc1_ones>0).mean():.3f}")

# Check if any fc1 units have strongly positive fc1_w row mean (always on?) vs negative (often off?)
fc1_row_sums = fc1_w.sum(axis=1)
print(f"  corr(fc1_row_sums, fc1_b):        {np.corrcoef(fc1_row_sums, fc1_b)[0,1]:+.4f}")
print(f"  corr(fc1_row_sums, w_mean):       {np.corrcoef(fc1_row_sums, w_mean)[0,1]:+.4f}")
print(f"  corr(fc1_b, w_mean):              {np.corrcoef(fc1_b, w_mean)[0,1]:+.4f}")
print(f"  corr(fc1_row_norms, fc2_col_norm):{np.corrcoef(np.linalg.norm(fc1_w,axis=1), np.linalg.norm(fc2_wc,axis=0))[0,1]:+.4f}")

# 5. Check the 20 breeds in fc2_w @ fc1_w space: which breeds are closest?
print("\nTop 2 NNs in W_eff = fc2_wc @ fc1_w cosine similarity:")
for i in range(20):
    nns = np.argsort(-cos_eff[i])[1:4]
    pair_idx = [c for c, p in enumerate(pairs) if i in p][0]
    partner = [x for x in pairs[pair_idx] if x != i][0]
    print(f"  {i:2d} {breeds[i]:26s} (C{pair_idx}, partner {partner:2d} cos={cos_eff[i,partner]:+.3f}): {[(int(j), round(float(cos_eff[i,j]),3)) for j in nns]}")
```

**Test harness** (ran the program)

~~~~text
Top 30 singular values of fc1_w and energy of fc2_wc, S_mat, D_mat, w_mean on each U1[:,i]:
  sv[ 0]=2.6930 | fc2_wc=1.9800 (S=1.2601, D=0.7199) | w_mean=0.00005 | ones=0.0049
  sv[ 1]=2.5288 | fc2_wc=2.1078 (S=1.5568, D=0.5510) | w_mean=0.00000 | ones=0.0010
  sv[ 2]=2.4006 | fc2_wc=1.8316 (S=1.0885, D=0.7430) | w_mean=0.00060 | ones=0.0008
  sv[ 3]=2.2985 | fc2_wc=1.4056 (S=0.8993, D=0.5062) | w_mean=0.00068 | ones=0.0039
  sv[ 4]=2.2322 | fc2_wc=1.1483 (S=0.4482, D=0.7001) | w_mean=0.00045 | ones=0.0004
  sv[ 5]=2.0413 | fc2_wc=0.8380 (S=0.4507, D=0.3873) | w_mean=0.00002 | ones=0.0092
  sv[ 6]=1.8980 | fc2_wc=0.8308 (S=0.5321, D=0.2987) | w_mean=0.00142 | ones=0.0045
  sv[ 7]=1.7114 | fc2_wc=0.3938 (S=0.1196, D=0.2742) | w_mean=0.00042 | ones=0.0119
  sv[ 8]=1.4184 | fc2_wc=0.2757 (S=0.1388, D=0.1369) | w_mean=0.00521 | ones=0.0503
  sv[ 9]=1.3479 | fc2_wc=0.2008 (S=0.0741, D=0.1266) | w_mean=0.00262 | ones=0.0421
  sv[10]=1.2897 | fc2_wc=0.1626 (S=0.1171, D=0.0455) | w_mean=0.00179 | ones=0.0397
  sv[11]=1.2442 | fc2_wc=0.1681 (S=0.0608, D=0.1073) | w_mean=0.00456 | ones=0.0353
  sv[12]=1.1470 | fc2_wc=0.0751 (S=0.0554, D=0.0197) | w_mean=0.00242 | ones=0.0613
  sv[13]=1.1103 | fc2_wc=0.0975 (S=0.0374, D=0.0600) | w_mean=0.00002 | ones=0.0000
  sv[14]=1.0975 | fc2_wc=0.1064 (S=0.0551, D=0.0513) | w_mean=0.00328 | ones=0.0626
  sv[15]=1.0751 | fc2_wc=0.0811 (S=0.0504, D=0.0307) | w_mean=0.00048 | ones=0.0086
  sv[16]=1.0282 | fc2_wc=0.0496 (S=0.0113, D=0.0383) | w_mean=0.00005 | ones=0.0052
  sv[17]=0.9932 | fc2_wc=0.0775 (S=0.0278, D=0.0498) | w_mean=0.00003 | ones=0.0068
  sv[18]=0.9697 | fc2_wc=0.1229 (S=0.0852, D=0.0377) | w_mean=0.00297 | ones=0.0255
  sv[19]=0.9683 | fc2_wc=0.0680 (S=0.0271, D=0.0409) | w_mean=0.00000 | ones=0.0002
  sv[20]=0.9607 | fc2_wc=0.0571 (S=0.0279, D=0.0293) | w_mean=0.00155 | ones=0.0411
  sv[21]=0.9419 | fc2_wc=0.0381 (S=0.0189, D=0.0192) | w_mean=0.00027 | ones=0.0007
  sv[22]=0.9211 | fc2_wc=0.0287 (S=0.0102, D=0.0185) | w_mean=0.00079 | ones=0.0002
  sv[23]=0.8992 | fc2_wc=0.0421 (S=0.0123, D=0.0298) | w_mean=0.00006 | ones=0.0021
  sv[24]=0.8862 | fc2_wc=0.0429 (S=0.0115, D=0.0314) | w_mean=0.00045 | ones=0.0156
  sv[25]=0.8802 | fc2_wc=0.0505 (S=0.0206, D=0.0299) | w_mean=0.00069 | ones=0.0022
  sv[26]=0.8668 | fc2_wc=0.0722 (S=0.0407, D=0.0314) | w_mean=0.00008 | ones=0.0128
  sv[27]=0.8394 | fc2_wc=0.0376 (S=0.0167, D=0.0209) | w_mean=0.00055 | ones=0.0013
  sv[28]=0.8300 | fc2_wc=0.0718 (S=0.0248, D=0.0470) | w_mean=0.00112 | ones=0.0034
  sv[29]=0.8222 | fc2_wc=0.0423 (S=0.0258, D=0.0165) | w_mean=0.00006 | ones=0.0012

Total energy in top 19 SVs of fc1_w:
  fc2_wc: 0.7536
  S_mat:  0.7830
  D_mat:  0.7146
  w_mean: 0.3714
  ones:   0.3740

Correlations across 20 breeds:
  corr(||w||^2     , sum(w))=-0.9568, corr(..., w.u_mean)=+0.8883, corr(..., b)=-0.2314
  corr(||wc||^2    , sum(w))=-0.8935, corr(..., w.u_mean)=+0.7809, corr(..., b)=-0.2735
  corr(||w fc1||^2 , sum(w))=-0.9288, corr(..., w.u_mean)
... [3735 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I will inspect the per-unit structure of `fc2_w` across all 128 `fc1` units: checking sparsity, positive vs negative weight distributions per unit, how many breeds each `fc1` unit strongly activates or suppresses, and whether `fc1` units are breed-specific detectors or distributed color/texture/shape features (by also checking `conv1`..`conv6` and `fc1_w`).

```python
# WHY: Inspect per-unit structure of fc2_w (distribution of positive/negative weights per fc1 unit, breed specificity vs distributed features, and within-pair sign patterns).
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)

# Check skewness / kurtosis / max vs min of each column of fc2_w and fc2_wc
col_max = fc2_w.max(axis=0)
col_min = fc2_w.min(axis=0)
col_std = fc2_w.std(axis=0)
col_mean = fc2_w.mean(axis=0)
col_c_max = fc2_wc.max(axis=0)
col_c_min = fc2_wc.min(axis=0)
skew = np.mean(((fc2_wc) / (col_std + 1e-12))**3, axis=0)

print("Across 128 fc1 units (columns of fc2_w):")
print(f"  col_mean: min={col_mean.min():.4f}, med={np.median(col_mean):.4f}, max={col_mean.max():.4f}, frac<0={(col_mean<0).mean():.3f}")
print(f"  col_max:  min={col_max.min():.4f}, med={np.median(col_max):.4f}, max={col_max.max():.4f}")
print(f"  col_min:  min={col_min.min():.4f}, med={np.median(col_min):.4f}, max={col_min.max():.4f}")
print(f"  |col_c_min| vs col_c_max: mean(max)={col_c_max.mean():.4f}, mean(-min)={(-col_c_min).mean():.4f}")
print(f"  skewness of fc2_wc cols: min={skew.min():.3f}, q25={np.quantile(skew,0.25):.3f}, med={np.median(skew):.3f}, q75={np.quantile(skew,0.75):.3f}, max={skew.max():.3f}")

# How many breeds per unit have weight > 0.5*max (or < 0.5*min)?
n_hi_pos = (fc2_wc > 0.5 * col_c_max).sum(axis=0)
n_hi_neg = (fc2_wc < 0.5 * col_c_min).sum(axis=0)
print(f"  #breeds > 0.5*col_max: min={n_hi_pos.min()}, med={np.median(n_hi_pos)}, max={n_hi_pos.max()}")
print(f"  #breeds < 0.5*col_min: min={n_hi_neg.min()}, med={np.median(n_hi_neg)}, max={n_hi_neg.max()}")

# Inspect the top 15 fc1 units by fc2 column norm
col_norms = np.linalg.norm(fc2_wc, axis=0)
top_units = np.argsort(-col_norms)[:15]
print("\nTop 15 fc1 units by ||fc2_wc[:, j]||:")
for j in top_units:
    col = fc2_wc[:, j]
    top_pos = np.argsort(-col)[:4]
    top_neg = np.argsort(col)[:4]
    p_str = ", ".join(f"{i}:{col[i]:+.2f}" for i in top_pos)
    n_str = ", ".join(f"{i}:{col[i]:+.2f}" for i in top_neg)
    print(f"  u{j:3d} (norm={col_norms[j]:.3f}, mean={col_mean[j]:+.3f}, fc1_b={fc1_b[j]:+.3f}, fc1_sum={fc1_w[j].sum():+.2f}):")
    print(f"     pos: [{p_str}] | neg: [{n_str}]")

# Check per-pair decomposition of fc2_wc:
# For each pair (a, b), how many units have (+,+), (+,-), (-,+), (-,-)?
# And what is the distribution of max(wa, wb) - (wa+wb)/2 = |D_m|?
print("\nPer-pair sign quadrants in fc2_wc (out of 128 units) and L1/L2 of S, D:")
for c, (a, b) in enumerate(pairs):
    wa, wb = fc2_wc[a], fc2_wc[b]
    pp = np.sum((wa > 0) & (wb > 0))
    mm = np.sum((wa < 0) & (wb < 0))
    pm = np.sum((wa > 0) & (wb < 0))
    mp = np.sum((wa < 0) & (wb > 0))
    # Energy in (wa>0, wb>0), (wa<0, wb<0), opposite signs
    e_pp = np.sum((0.5*(wa+wb))[(wa>0)&(wb>0)]**2)
    e_mm = np.sum((0.5*(wa+wb))[(wa<0)&(wb<0)]**2)
    # Check max(wa, wb) mean across coords
    m_vec = np.maximum(wa, wb)
    s_vec = 0.5 * (wa + wb)
    d_vec = 0.5 * (wa - wb)
    print(f"  C{c} ({a:2d},{b:2d}): ++={pp:2d}, --={mm:2d}, +-={pm:2d}, -+={mp:2d} | sum(S)={s_vec.sum():+.2f}, sum(|D|)={np.abs(d_vec).sum():.2f}, ||S||={np.linalg.norm(s_vec):.3f}, ||D||={np.linalg.norm(d_vec):.3f}")

# Check exact linear relation between ||fc2_w[i]||^2 and fc2_w[i].sum() and fc2_b[i]
print("\nDetailed check of w_i norm^2 vs sum(w_i) vs b_i:")
w_n2 = np.sum(fc2_w**2, axis=1)
w_sum = fc2_w.sum(axis=1)
# Fit affine relation w_sum ~ alpha * w_n2 + beta
A = np.column_stack([w_n2, np.ones(20)])
coef, _, _, _ = np.linalg.lstsq(A, w_sum, rcond=None)
resid = w_sum - A @ coef
print(f"  sum(w_i) ~= {coef[0]:.4f} * ||w_i||^2 + {coef[1]:.4f}  (R^2={1 - np.var(resid)/np.var(w_sum):.4f}, rmse={np.sqrt(np.mean(resid**2)):.4f})")
# Check also using wc_n2
wc_n2 = np.sum(fc2_wc**2, axis=1)
Ac = np.column_stack([wc_n2, np.ones(20)])
coefc, _, _, _ = np.linalg.lstsq(Ac, w_sum, rcond=None)
residc = w_sum - Ac @ coefc
print(f"  sum(w_i) ~= {coefc[0]:.4f} * ||wc_i||^2 + {coefc[1]:.4f}  (R^2={1 - np.var(residc)/np.var(w_sum):.4f})")
```

**Test harness** (ran the program)

~~~~text
Across 128 fc1 units (columns of fc2_w):
  col_mean: min=-0.0535, med=-0.0188, max=0.0158, frac<0=0.914
  col_max:  min=0.0640, med=0.1023, max=0.1684
  col_min:  min=-0.3166, med=-0.1713, max=-0.0859
  |col_c_min| vs col_c_max: mean(max)=0.1222, mean(-min)=0.1520
  skewness of fc2_wc cols: min=-1.572, q25=-0.428, med=-0.201, q75=-0.013, max=0.855
  #breeds > 0.5*col_max: min=2, med=5.0, max=10
  #breeds < 0.5*col_min: min=1, med=4.0, max=9

Top 15 fc1 units by ||fc2_wc[:, j]||:
  u116 (norm=0.478, mean=-0.054, fc1_b=-0.021, fc1_sum=-0.37):
     pos: [15:+0.17, 10:+0.15, 12:+0.14, 14:+0.11] | neg: [18:-0.18, 17:-0.18, 13:-0.14, 19:-0.09]
  u 10 (norm=0.466, mean=-0.051, fc1_b=-0.036, fc1_sum=-1.11):
     pos: [15:+0.16, 2:+0.14, 18:+0.13, 14:+0.11] | neg: [4:-0.27, 6:-0.16, 5:-0.12, 13:-0.09]
  u  4 (norm=0.448, mean=-0.025, fc1_b=-0.053, fc1_sum=-1.49):
     pos: [10:+0.17, 14:+0.11, 5:+0.10, 6:+0.09] | neg: [12:-0.18, 0:-0.16, 11:-0.15, 19:-0.15]
  u101 (norm=0.448, mean=-0.051, fc1_b=-0.035, fc1_sum=-0.30):
     pos: [12:+0.13, 14:+0.13, 18:+0.12, 9:+0.12] | neg: [17:-0.18, 1:-0.18, 4:-0.14, 6:-0.13]
  u 16 (norm=0.447, mean=-0.024, fc1_b=-0.012, fc1_sum=-0.17):
     pos: [9:+0.16, 15:+0.15, 14:+0.14, 19:+0.09] | neg: [1:-0.24, 17:-0.12, 5:-0.11, 6:-0.10]
  u 95 (norm=0.442, mean=-0.032, fc1_b=+0.050, fc1_sum=+1.53):
     pos: [7:+0.12, 10:+0.11, 15:+0.10, 0:+0.10] | neg: [16:-0.15, 11:-0.15, 14:-0.15, 1:-0.15]
  u 27 (norm=0.437, mean=-0.015, fc1_b=-0.003, fc1_sum=+1.67):
     pos: [6:+0.11, 1:+0.10, 5:+0.09, 4:+0.09] | neg: [13:-0.17, 12:-0.16, 14:-0.16, 19:-0.15]
  u 43 (norm=0.431, mean=-0.037, fc1_b=+0.005, fc1_sum=-1.07):
     pos: [4:+0.16, 16:+0.15, 1:+0.13, 15:+0.13] | neg: [14:-0.15, 8:-0.13, 2:-0.12, 13:-0.11]
  u 31 (norm=0.429, mean=-0.030, fc1_b=-0.002, fc1_sum=-0.95):
     pos: [15:+0.14, 9:+0.14, 4:+0.13, 13:+0.11] | neg: [2:-0.17, 18:-0.15, 14:-0.13, 8:-0.11]
  u 77 (norm=0.425, mean=-0.023, fc1_b=-0.006, fc1_sum=+0.59):
     pos: [19:+0.15, 13:+0.13, 17:+0.11, 9:+0.10] | neg: [6:-0.20, 10:-0.14, 2:-0.11, 4:-0.10]
  u 49 (norm=0.418, mean=-0.046, fc1_b=-0.025, fc1_sum=-0.41):
     pos: [3:+0.13, 15:+0.12, 13:+0.12, 0:+0.12] | neg: [6:-0.19, 1:-0.11, 16:-0.11, 2:-0.10]
  u117 (norm=0.416, mean=-0.031, fc1_b=+0.034, fc1_sum=-0.77):
     pos: [10:+0.15, 9:+0.14, 4:+0.11, 5:+0.08] | neg: [13:-0.17, 2:-0.15, 0:-0.12, 19:-0.10]
  u 88 (norm=0.411, mean=-0.035, fc1_b=+0.021, fc1_sum=+1.40):
     pos: [7:+0.14, 3:+0.11, 0:+0.10, 15:+0.09] | neg: [1:-0.19, 11:-0.16, 9:-0.11, 12:-0.09]
  u 46 (norm=0.411, mean=-0.012, fc1_b=+0.073, fc1_sum=+1.19):
     pos: [15:+0.11, 13:+0.11, 0:+0.10, 7:+0.10] | neg: [4:-0.23, 10:-0.16, 19:-0.12, 12:-0.06]
  u 42 (norm=0.408, mean=-0.027, fc1_b=+0.103, fc1_sum=+2.07):
     pos: [5:+0.15, 3:+0.11, 2:+0.08, 13:+0.07] | neg: [4:-0.16, 12:-0.14, 9:-0.13, 8:-0.12]

Per-pair sign quadrants in fc2_wc (out of 128 units) and L1/L2 of S, D:
  C0 ( 0, 3): ++=30, --=36, +-=34, -+=28 | sum(S)=-0.35, sum(|D|)=5.26,
... [1153 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

I will investigate the top discriminative subspace shared by `fc1_w` and `fc2_wc`, rigorously test whether the negative correlation between `sum(w_i)` and `||wc_i||^2` holds orthogonal to the all-ones direction (i.e. genuine LDA quadratic bias encoded via `h >= 0`), and inspect the spectral structure of `conv1`..`conv6` and `attn_q`.

```python
# WHY: Test the quadratic-bias hypothesis orthogonal to the ones vector, interpret the top singular vectors of fc2_wc and fc1_w across the 20 breeds, and inspect conv1..conv6 + attn_q weight structure.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# 1. Rigorous check of quadratic bias orthogonal to ones and u_mean
u1 = np.ones(128) / np.sqrt(128)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
wc_par = (fc2_wc @ u1)[:, None] * u1[None, :]
wc_perp = fc2_wc - wc_par

proj_1 = fc2_wc @ u1          # centered projection onto ones/sqrt(128)
norm2_perp = np.sum(wc_perp**2, axis=1)
norm2_perp_G = np.sum((wc_perp @ fc1_w)**2, axis=1)

print("--- Quadratic bias check (STRICTLY orthogonal to 1) ---")
for name, x in [("||wc_perp||^2", norm2_perp), ("||wc_perp @ fc1_w||^2", norm2_perp_G)]:
    r = np.corrcoef(x, proj_1)[0, 1]
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, proj_1, rcond=None)
    pred = A @ coef
    r2 = 1 - np.var(proj_1 - pred) / np.var(proj_1)
    # Also check correlation with fc2_b
    rb = np.corrcoef(x, fc2_b)[0, 1]
    print(f"  {name:22s} vs wc.u1: corr={r:+.4f}, R^2={r2:.4f}, slope={coef[0]:+.4f} | vs fc2_b: corr={rb:+.4f}")

# Check in which direction d in R^128 is (fc2_wc @ d) MOST correlated with ||wc_perp||^2 (Wait: that's 20 pts in 128D, so check within span of fc1_b, ones, u_mean, and top/bottom SVs of fc1_w!)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
print("\nCompare wc @ d vs ||wc_perp||^2 for candidate mean-h directions d:")
# Candidate directions for mean(h):
# (a) ones
# (b) relu(fc1_b)
# (c) relu(fc1_w @ ones + fc1_b)  -- wait: fc1_w @ ones is a weight-only vector (row sums of fc1_w)!
# (d) row norms of fc1_w (if g is isotropic, std of pre-relu z1_j is ||fc1_w[j]||, so E[relu(z1_j)] ~ ||fc1_w[j]|| / sqrt(2*pi) + fc1_b[j]/2!)
# (e) conv6_b positive part mapped through fc1_w!
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
cands = {
    "ones": np.ones(128),
    "fc1_row_norms": fc1_row_norms,
    "fc1_row_norms/sqrt(2pi) + 0.5*fc1_b": fc1_row_norms / np.sqrt(2*np.pi) + 0.5 * fc1_b,
    "relu(fc1_b)": np.maximum(0, fc1_b),
    "-w_mean": -fc2_w.mean(axis=0),
}
for name, d in cands.items():
    du = d / np.linalg.norm(d)
    wc_p = fc2_wc - (fc2_wc @ du)[:, None] * du[None, :]
    n2_p = np.sum(wc_p**2, axis=1)
    n2_pG = np.sum((wc_p @ fc1_w)**2, axis=1)
    y = fc2_wc @ du
    print(f"  d={name:36s}: corr(wc.d, ||wc_p||^2)={np.corrcoef(y, n2_p)[0,1]:+.4f}, corr(wc.d, ||wc_p@fc1||^2)={np.corrcoef(y, n2_pG)[0,1]:+.4f}, cos(d, -w_mean)={du @ (-fc2_w.mean(axis=0)/np.linalg.norm(fc2_w.mean(axis=0))):+.4f}")

# 2. Interpret the top 10 singular vectors of fc2_wc
U2, S2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
print("\n--- Top 10 singular vectors of fc2_wc (what breeds they separate) ---")
for k in range(10):
    u = U2[:, k]
    hi = np.argsort(-u)[:5]
    lo = np.argsort(u)[:5]
    # How much of Vt2[k] lies in top 8 SVs of fc1_w?
    in_top8 = np.sum((Vt2[k] @ U1[:, :8])**2)
    hi_s = ", ".join(f"{i}:{breeds[i][:10]}({u[i]:+.2f})" for i in hi)
    lo_s = ", ".join(f"{i}:{breeds[i][:10]}({u[i]:+.2f})" for i in lo)
    print(f"  SV{k} (s={S2[k]:.3f}, top8_fc1={in_top8:.2f}):")
    print(f"     +: {hi_s}")
    print(f"     -: {lo_s}")

# 3. Check conv1 RGB color structure and conv1..conv6 effective gains
conv1_w = W['conv1_w']  # (32, 3, 3, 5)
# Per-channel spatial sum (DC color sensitivity of each conv1 filter)
dc1 = conv1_w.sum(axis=(2, 3))  # (32, 3)
dc1_norm = np.linalg.norm(dc1, axis=1)
tot1_norm = np.linalg.norm(conv1_w.reshape(32, -1), axis=1)
print("\n--- conv1 filter DC (color) vs AC (edge/texture) energy ---")
print(f"  mean DC/total norm ratio: {np.mean(dc1_norm / (tot1_norm * np.sqrt(15))):.3f}")
# Wait: L2 norm of DC component is ||sum|| / sqrt(kh*kw)
dc_energy_frac = (dc1_norm**2 / 15.0) / (tot1_norm**2)
print(f"  DC energy fraction of conv1 filters: min={dc_energy_frac.min():.3f}, med={np.median(dc_energy_frac):.3f}, max={dc_energy_frac.max():.3f}, >0.5: {np.sum(dc_energy_frac>0.5)}/32")

# 4. Check spectral norms and Frobenius norms of conv1..conv6 (to understand BN-folded scale)
print("\n--- Per-layer channel weight norms and biases (BN-folded trunk) ---")
for name in ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'conv6']:
    w = W[name + '_w']
    b = W[name + '_b']
    out_c = w.shape[0]
    rn = np.linalg.norm(w.reshape(out_c, -1), axis=1)
    # Sum of weights per output channel (DC gain)
    ws = w.reshape(out_c, -1).sum(axis=1)
    print(f"  {name}: out_c={out_c:3d}, fan_in={w.size//out_c:4d}, row_norm=[{rn.min():.3f}, med={np.median(rn):.3f}, {rn.max():.3f}], b=[{b.min():+.2f}, med={np.median(b):+.2f}, {b.max():+.2f}], row_sum=[{ws.min():+.2f}, med={np.median(ws):+.2f}, {ws.max():+.2f}]")

# 5. Check attn_q alignment with conv6_b and fc1_w
attn_q = W['attn_q']
conv6_b = W['conv6_b']
print(f"\nattn_q: norm={np.linalg.norm(attn_q):.4f}, cos(attn_q, ones)={attn_q.sum()/(np.sqrt(128)*np.linalg.norm(attn_q)):+.4f}, cos(attn_q, conv6_b)={attn_q@conv6_b/(np.linalg.norm(attn_q)*np.linalg.norm(conv6_b)):+.4f}")
```

**Test harness** (ran the program)

~~~~text
--- Quadratic bias check (STRICTLY orthogonal to 1) ---
  ||wc_perp||^2          vs wc.u1: corr=-0.9037, R^2=0.8166, slope=-0.6401 | vs fc2_b: corr=-0.2834
  ||wc_perp @ fc1_w||^2  vs wc.u1: corr=-0.9026, R^2=0.8148, slope=-0.1048 | vs fc2_b: corr=-0.2369

Compare wc @ d vs ||wc_perp||^2 for candidate mean-h directions d:
  d=ones                                : corr(wc.d, ||wc_p||^2)=-0.9037, corr(wc.d, ||wc_p@fc1||^2)=-0.9026, cos(d, -w_mean)=+0.7936
  d=fc1_row_norms                       : corr(wc.d, ||wc_p||^2)=-0.8928, corr(wc.d, ||wc_p@fc1||^2)=-0.8901, cos(d, -w_mean)=+0.8042
  d=fc1_row_norms/sqrt(2pi) + 0.5*fc1_b : corr(wc.d, ||wc_p||^2)=-0.8910, corr(wc.d, ||wc_p@fc1||^2)=-0.8918, cos(d, -w_mean)=+0.8020
  d=relu(fc1_b)                         : corr(wc.d, ||wc_p||^2)=-0.4656, corr(wc.d, ||wc_p@fc1||^2)=-0.5089, cos(d, -w_mean)=+0.5190
  d=-w_mean                             : corr(wc.d, ||wc_p||^2)=-0.8114, corr(wc.d, ||wc_p@fc1||^2)=-0.8194, cos(d, -w_mean)=+1.0000

--- Top 10 singular vectors of fc2_wc (what breeds they separate) ---
  SV0 (s=1.716, top8_fc1=0.91):
     +: 17:Samoyed(+0.44), 4:Ragdoll(+0.36), 1:Birman(+0.33), 6:American B(+0.26), 10:Japanese C(+0.16)
     -: 14:Newfoundla(-0.36), 13:Miniature (-0.31), 12:Leonberger(-0.30), 2:Bombay(-0.24), 8:Boxer(-0.19)
  SV1 (s=1.447, top8_fc1=0.86):
     +: 2:Bombay(+0.41), 1:Birman(+0.36), 11:Keeshond(+0.33), 16:Pug(+0.29), 14:Newfoundla(+0.17)
     -: 7:American P(-0.32), 13:Miniature (-0.27), 15:Pomeranian(-0.25), 19:Yorkshire (-0.24), 17:Samoyed(-0.22)
  SV2 (s=1.422, top8_fc1=0.82):
     +: 5:Russian Bl(+0.46), 3:Egyptian M(+0.40), 2:Bombay(+0.34), 0:Abyssinian(+0.22), 17:Samoyed(+0.21)
     -: 12:Leonberger(-0.34), 9:Havanese(-0.33), 16:Pug(-0.26), 10:Japanese C(-0.16), 8:Boxer(-0.15)
  SV3 (s=1.257, top8_fc1=0.85):
     +: 18:Staffordsh(+0.33), 6:American B(+0.33), 16:Pug(+0.23), 17:Samoyed(+0.18), 9:Havanese(+0.16)
     -: 0:Abyssinian(-0.52), 1:Birman(-0.33), 4:Ragdoll(-0.30), 15:Pomeranian(-0.23), 19:Yorkshire (-0.22)
  SV4 (s=1.126, top8_fc1=0.87):
     +: 10:Japanese C(+0.50), 2:Bombay(+0.39), 8:Boxer(+0.24), 6:American B(+0.19), 7:American P(+0.16)
     -: 11:Keeshond(-0.52), 12:Leonberger(-0.26), 9:Havanese(-0.22), 5:Russian Bl(-0.17), 3:Egyptian M(-0.17)
  SV5 (s=1.027, top8_fc1=0.79):
     +: 10:Japanese C(+0.43), 15:Pomeranian(+0.40), 14:Newfoundla(+0.33), 9:Havanese(+0.29), 11:Keeshond(+0.12)
     -: 13:Miniature (-0.40), 8:Boxer(-0.29), 16:Pug(-0.26), 1:Birman(-0.25), 6:American B(-0.18)
  SV6 (s=0.948, top8_fc1=0.72):
     +: 13:Miniature (+0.35), 17:Samoyed(+0.33), 14:Newfoundla(+0.29), 2:Bombay(+0.19), 1:Birman(+0.19)
     -: 3:Egyptian M(-0.56), 8:Boxer(-0.36), 10:Japanese C(-0.21), 4:Ragdoll(-0.19), 12:Leonberger(-0.14)
  SV7 (s=0.829, top8_fc1=0.46):
     +: 19:Yorkshire (+0.61), 10:Japanese C(+0.30), 11:Keeshond(+0.22), 6:American B(+0.18), 17:Samoyed(+0.13)
     -: 15:Pomeranian(-0.34), 4:Ragdoll(-0.30), 8:Boxer(-0.25), 18:Staffordsh(-0.20), 5:Russian 
... [1693 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will inspect the `conv1` RGB/spatial filter structure and `conv4` group structure (to understand what the trunk blocks compute), and save 16 diverse synthetic diagnostic probe images (solid colors, gradients, 1/f pink-noise textures of different colors, high-frequency fur-like noise, spots, stripes) to `/work/probes1.npy` so we can measure the activation scale, sparsity, and color/texture responses of `pooled`, `fc1`, and `source` logits in a single `EXECUTE` pass.

```python
# WHY: Inspect conv1..conv6 filter structure to understand trunk computations, and generate 16 synthetic diagnostic images to measure activation scales and unit responses via EXECUTE.
import numpy as np

# 1. Inspect conv1 RGB color and spatial edge structure
c1 = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']
print("--- conv1 (32 filters, 3x3x5) ---")
for i in range(32):
    f = c1[i]  # (3, 3, 5)
    rgb_dc = f.sum(axis=(1, 2))  # (3,)
    tot_n = np.linalg.norm(f)
    dc_frac = (np.linalg.norm(rgb_dc)**2 / 15.0) / (tot_n**2 + 1e-12)
    # horizontal vs vertical gradient energy (simple proxy)
    gx = np.linalg.norm(f[:, :, 1:] - f[:, :, :-1])
    gy = np.linalg.norm(f[:, 1:, :] - f[:, :-1, :])
    # luminance vs chroma of DC
    lum = rgb_dc.mean()
    chroma = np.linalg.norm(rgb_dc - lum)
    if i < 16 or dc_frac > 0.25:
        print(f"  f{i:2d}: norm={tot_n:.2f}, b={c1b[i]:+.2f}, rgb_dc=({rgb_dc[0]:+.2f},{rgb_dc[1]:+.2f},{rgb_dc[2]:+.2f}), dc_frac={dc_frac:.2f}, gx/gy={gx/(gy+1e-9):.2f}")

# 2. Check conv4 group structure (4 groups of 24 channels) and conv5/conv6 separable structure
c4 = W['conv4_w']  # (96, 24, 3, 3)
print("\n--- conv4 group norms (4 groups of 24 channels) ---")
for g in range(4):
    sub = c4[g*24:(g+1)*24]
    print(f"  group {g}: norm={np.linalg.norm(sub):.3f}, bias_mean={W['conv4_b'][g*24:(g+1)*24].mean():+.3f}")

# Check conv5 (1x7 horizontal) and conv6 (7x1 vertical) spatial profiles
c5 = W['conv5_w']  # (128, 96, 1, 7)
c6 = W['conv6_w']  # (128, 128, 7, 1)
print("\nconv5 horizontal tap norms (7):", np.round(np.linalg.norm(c5, axis=(0,1,2)), 3))
print("conv6 vertical tap norms   (7):", np.round(np.linalg.norm(c6, axis=(0,1,3)), 3))

# 3. Generate 16 synthetic probe images in standardised pixel space x = (pixel/255 - 0.5)/0.25 in [-2, 2]
rng = np.random.default_rng(42)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def make_pink_noise(rng, beta=1.5, n_ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, r**(-beta), 0.0)
    out = np.zeros((n_ch, H, W_img), dtype=np.float32)
    for c in range(n_ch):
        phase = rng.uniform(0, 2*np.pi, size=(H, W_img))
        spec = amp * np.exp(1j * phase)
        img = np.fft.ifft2(spec).real
        img = img / (img.std() + 1e-8)
        out[c] = img
    return out

def clip_std(img):
    return np.clip(img, -2.0, 2.0).astype(np.float32)

probes = []
probe_names = []

# 0-4: solid colors (black, white, gray, warm brown/tan, dark brown)
for name, rgb in [
    ("solid_black", (-1.8, -1.8, -1.8)),
    ("solid_white", (1.8, 1.8, 1.8)),
    ("solid_gray", (0.0, 0.0, 0.0)),
    ("solid_tan", (0.8, 0.3, -0.5)),
    ("solid_bluegray", (-0.4, -0.3, -0.1)),
]:
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = rgb[c]
    probes.append(clip_std(img))
    probe_names.append(name)

# 5-10: natural-like 1/f^1.5 colored blobs (correlated RGB + color tint)
tints = [
    ("pink_neutral", (0.0, 0.0, 0.0), 0.9),
    ("pink_white_fluffy", (1.2, 1.2, 1.1), 0.7),
    ("pink_black_coat", (-1.3, -1.3, -1.2), 0.6),
    ("pink_warm_brown", (0.6, 0.1, -0.6), 0.8),
    ("pink_cool_gray", (-0.2, -0.2, -0.1), 0.8),
    ("pink_cream_darkcenter", (0.9, 0.7, 0.4), 0.6),
]
for name, mean_rgb, std_s in tints:
    lum = make_pink_noise(rng, beta=1.5, n_ch=1)[0]
    chr_n = make_pink_noise(rng, beta=1.5, n_ch=3)
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = mean_rgb[c] + std_s * (0.85 * lum + 0.3 * chr_n[c])
    if name == "pink_cream_darkcenter":
        mask = np.exp(-((xx**2 + yy**2) / 0.15))
        img -= 1.8 * mask[None, :, :]
    probes.append(clip_std(img))
    probe_names.append(name)

# 11-15: structured patterns (spotted, tabby stripes, b&w patches, fine fur noise, center oval dark on light bg)
# 11: spotted (like Egyptian Mau)
spots = np.sin(8*np.pi*xx) * np.sin(8*np.pi*yy)
img_spots = np.stack([0.2 + 0.9*spots, 0.1 + 0.8*spots, 0.0 + 0.7*spots], axis=0)
probes.append(clip_std(img_spots)); probe_names.append("spotted_graytan")

# 12: b&w large patches (like Bulldog / JapChin)
patches = (make_pink_noise(rng, beta=2.0, n_ch=1)[0] > 0).astype(np.float32) * 3.0 - 1.5
img_bw = np.stack([patches, patches, patches], axis=0) + 0.3 * make_pink_noise(rng, beta=1.0, n_ch=3)
probes.append(clip_std(img_bw)); probe_names.append("bw_patches")

# 13: fine high-freq fur texture (golden)
hf = make_pink_noise(rng, beta=0.5, n_ch=1)[0]
img_fur = np.stack([0.7 + 0.7*hf, 0.3 + 0.6*hf, -0.4 + 0.5*hf], axis=0)
probes.append(clip_std(img_fur)); probe_names.append("fine_fur_golden")

# 14: black-and-tan center (like MinPin / Yorkie)
mask_c = np.exp(-((xx**2 + yy**2) / 0.3))
img_bt = np.stack([
    -1.2 + 1.8*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.3 + 1.2*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.4 + 0.4*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
], axis=0)
probes.append(clip_std(img_bt)); probe_names.append("dark_center_tan_bg")

# 15: white object on green grass-like background
mask_obj = np.exp(-((xx**2 + yy**2) / 0.25))
bg_n = make_pink_noise(rng, 1.2, 3)
img_grass = np.stack([
    -0.6*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[0],
    +0.4*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[1],
    -0.8*(1-mask_obj) + 1.3*mask_obj + 0.4*bg_n[2],
], axis=0)
probes.append(clip_std(img_grass)); probe_names.append("white_on_green")

arr = np.stack(probes, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes1.npy", arr)
np.save("/work/probes1_names.npy", np.array(probe_names))
print("\nSaved /work/probes1.npy with shape:", arr.shape, "min/max:", arr.min(), arr.max())
```

**Test harness** (ran the program)

~~~~text
--- conv1 (32 filters, 3x3x5) ---
  f 0: norm=1.65, b=-0.46, rgb_dc=(+2.47,-1.72,-0.83), dc_frac=0.24, gx/gy=1.11
  f 1: norm=0.73, b=+0.41, rgb_dc=(-0.48,-0.17,+1.38), dc_frac=0.28, gx/gy=1.08
  f 2: norm=2.10, b=+0.05, rgb_dc=(+1.14,-2.79,+1.63), dc_frac=0.18, gx/gy=1.99
  f 3: norm=2.69, b=-0.06, rgb_dc=(-0.08,+0.12,-0.02), dc_frac=0.00, gx/gy=1.08
  f 4: norm=0.97, b=-0.03, rgb_dc=(-0.41,+0.50,-0.18), dc_frac=0.03, gx/gy=1.03
  f 5: norm=0.50, b=+0.04, rgb_dc=(+0.24,+0.30,+0.24), dc_frac=0.06, gx/gy=1.18
  f 6: norm=4.17, b=-0.27, rgb_dc=(-0.17,+0.31,-0.22), dc_frac=0.00, gx/gy=1.11
  f 7: norm=1.56, b=-0.51, rgb_dc=(+0.07,+0.44,-1.37), dc_frac=0.06, gx/gy=1.16
  f 8: norm=1.13, b=+0.33, rgb_dc=(-1.00,-1.28,+1.58), dc_frac=0.27, gx/gy=1.11
  f 9: norm=1.71, b=-0.16, rgb_dc=(+0.61,-1.25,+0.34), dc_frac=0.05, gx/gy=1.22
  f10: norm=0.97, b=+0.13, rgb_dc=(-1.79,+0.69,+0.36), dc_frac=0.27, gx/gy=1.20
  f11: norm=0.49, b=-0.45, rgb_dc=(-0.00,-0.23,-0.51), dc_frac=0.09, gx/gy=1.15
  f12: norm=1.39, b=-0.28, rgb_dc=(+0.10,-0.08,-0.22), dc_frac=0.00, gx/gy=1.19
  f13: norm=0.84, b=+0.45, rgb_dc=(-0.61,-0.07,+1.42), dc_frac=0.23, gx/gy=1.18
  f14: norm=1.44, b=+0.04, rgb_dc=(-0.79,+0.66,+0.45), dc_frac=0.04, gx/gy=1.23
  f15: norm=1.06, b=-0.14, rgb_dc=(+0.23,-0.31,+0.08), dc_frac=0.01, gx/gy=1.27
  f19: norm=1.26, b=-0.02, rgb_dc=(-1.35,+3.15,-1.22), dc_frac=0.55, gx/gy=1.39
  f29: norm=0.35, b=-0.11, rgb_dc=(+0.95,+0.09,-0.09), dc_frac=0.51, gx/gy=1.14

--- conv4 group norms (4 groups of 24 channels) ---
  group 0: norm=4.511, bias_mean=-0.136
  group 1: norm=4.115, bias_mean=-0.273
  group 2: norm=4.170, bias_mean=-0.071
  group 3: norm=4.103, bias_mean=+0.015

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 48, in <module>
    print("\nconv5 horizontal tap norms (7):", np.round(np.linalg.norm(c5, axis=(0,1,2)), 3))
                                                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.

[exit code 1]
[passes left 50 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

I will fix the tap-norm computation for `conv5` and `conv6` and save the 16 synthetic probe images to `/work/probes1.npy`.

```python
# WHY: Compute conv5/conv6 spatial tap norms and save 16 synthetic diagnostic probe images for a single EXECUTE scale/response measurement pass.
import numpy as np

c5 = W['conv5_w']  # (128, 96, 1, 7)
c6 = W['conv6_w']  # (128, 128, 7, 1)
print("conv5 horizontal tap norms (7):", np.round(np.sqrt(np.sum(c5**2, axis=(0,1,2))), 3))
print("conv6 vertical tap norms   (7):", np.round(np.sqrt(np.sum(c6**2, axis=(0,1,3))), 3))

rng = np.random.default_rng(42)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def make_pink_noise(rng, beta=1.5, n_ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, r**(-beta), 0.0)
    out = np.zeros((n_ch, H, W_img), dtype=np.float32)
    for c in range(n_ch):
        phase = rng.uniform(0, 2*np.pi, size=(H, W_img))
        spec = amp * np.exp(1j * phase)
        img = np.fft.ifft2(spec).real
        img = img / (img.std() + 1e-8)
        out[c] = img
    return out

def clip_std(img):
    return np.clip(img, -2.0, 2.0).astype(np.float32)

probes = []
probe_names = []

for name, rgb in [
    ("solid_black", (-1.8, -1.8, -1.8)),
    ("solid_white", (1.8, 1.8, 1.8)),
    ("solid_gray", (0.0, 0.0, 0.0)),
    ("solid_tan", (0.8, 0.3, -0.5)),
    ("solid_bluegray", (-0.4, -0.3, -0.1)),
]:
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = rgb[c]
    probes.append(clip_std(img))
    probe_names.append(name)

tints = [
    ("pink_neutral", (0.0, 0.0, 0.0), 0.9),
    ("pink_white_fluffy", (1.2, 1.2, 1.1), 0.7),
    ("pink_black_coat", (-1.3, -1.3, -1.2), 0.6),
    ("pink_warm_brown", (0.6, 0.1, -0.6), 0.8),
    ("pink_cool_gray", (-0.2, -0.2, -0.1), 0.8),
    ("pink_cream_darkcenter", (0.9, 0.7, 0.4), 0.6),
]
for name, mean_rgb, std_s in tints:
    lum = make_pink_noise(rng, beta=1.5, n_ch=1)[0]
    chr_n = make_pink_noise(rng, beta=1.5, n_ch=3)
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = mean_rgb[c] + std_s * (0.85 * lum + 0.3 * chr_n[c])
    if name == "pink_cream_darkcenter":
        mask = np.exp(-((xx**2 + yy**2) / 0.15))
        img -= 1.8 * mask[None, :, :]
    probes.append(clip_std(img))
    probe_names.append(name)

spots = np.sin(8*np.pi*xx) * np.sin(8*np.pi*yy)
img_spots = np.stack([0.2 + 0.9*spots, 0.1 + 0.8*spots, 0.0 + 0.7*spots], axis=0)
probes.append(clip_std(img_spots)); probe_names.append("spotted_graytan")

patches = (make_pink_noise(rng, beta=2.0, n_ch=1)[0] > 0).astype(np.float32) * 3.0 - 1.5
img_bw = np.stack([patches, patches, patches], axis=0) + 0.3 * make_pink_noise(rng, beta=1.0, n_ch=3)
probes.append(clip_std(img_bw)); probe_names.append("bw_patches")

hf = make_pink_noise(rng, beta=0.5, n_ch=1)[0]
img_fur = np.stack([0.7 + 0.7*hf, 0.3 + 0.6*hf, -0.4 + 0.5*hf], axis=0)
probes.append(clip_std(img_fur)); probe_names.append("fine_fur_golden")

mask_c = np.exp(-((xx**2 + yy**2) / 0.3))
img_bt = np.stack([
    -1.2 + 1.8*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.3 + 1.2*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.4 + 0.4*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
], axis=0)
probes.append(clip_std(img_bt)); probe_names.append("dark_center_tan_bg")

mask_obj = np.exp(-((xx**2 + yy**2) / 0.25))
bg_n = make_pink_noise(rng, 1.2, 3)
img_grass = np.stack([
    -0.6*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[0],
    +0.4*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[1],
    -0.8*(1-mask_obj) + 1.3*mask_obj + 0.4*bg_n[2],
], axis=0)
probes.append(clip_std(img_grass)); probe_names.append("white_on_green")

arr = np.stack(probes, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes1.npy", arr)
np.save("/work/probes1_names.npy", np.array(probe_names))
print("Saved /work/probes1.npy:", arr.shape, arr.dtype, "min/max:", arr.min(), arr.max())
```

**Test harness** (ran the program)

~~~~text
conv5 horizontal tap norms (7): [1.696 1.799 1.887 1.97  2.206 2.152 2.133]
conv6 vertical tap norms   (7): [3.532 3.574 3.526 3.536 3.384 3.256 3.554]
Saved /work/probes1.npy: (16, 12288) float32 min/max: -2.0 2.0

[stderr]
/work/_block.py:33: RuntimeWarning: divide by zero encountered in power
  amp = np.where(r > 0, r**(-beta), 0.0)

[passes left 50 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Gemini 4 Neon

I will run one diagnostic `EXECUTE` pass of the `source` network on the 16 synthetic probe images to measure the typical scale, sparsity, and distribution of `pooled` (`g`), `fc1` (`h`), and `outputs` (`logits`), and to observe how the trunk and `fc1` respond to basic colors and textures.

```execute
{"networks": ["source"],
 "inputs": "/work/probes1.npy",
 "return": ["outputs", "pooled", "fc1"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 20]", "source__pooled": "array of shape [16, 128]", "source__fc1": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Gemini 4 Neon

I will analyze the saved activations and logits from Pass 1 (`/work/pass_1.npz`) to measure the scale, sparsity, mean direction, and variance of `g` (`pooled`), `h` (`fc1`), and `logits`, and to see which breeds and `fc1` units respond to each synthetic color/texture probe.

```python
# WHY: Analyze Pass 1 EXECUTE results to measure activation scales, sparsity, mean/covariance geometry of g and h, and qualitative responses to synthetic color/texture probes.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

d = np.load("/work/pass_1.npz")
names = np.load("/work/probes1_names.npy")
logits = d["source__outputs"]  # (16, 20)
g = d["source__pooled"]        # (16, 128)
h = d["source__fc1"]           # (16, 128)

print("--- Global stats across 16 synthetic probes ---")
print(f"g (pooled): min={g.min():.3f}, max={g.max():.3f}, mean={g.mean():.3f}, std={g.std():.3f}, frac>0={(g>0).mean():.3f}, row_norm=[{np.linalg.norm(g,axis=1).min():.2f}, med={np.median(np.linalg.norm(g,axis=1)):.2f}, {np.linalg.norm(g,axis=1).max():.2f}]")
print(f"h (fc1):    min={h.min():.3f}, max={h.max():.3f}, mean={h.mean():.3f}, std={h.std():.3f}, frac>0={(h>0).mean():.3f}, row_norm=[{np.linalg.norm(h,axis=1).min():.2f}, med={np.median(np.linalg.norm(h,axis=1)):.2f}, {np.linalg.norm(h,axis=1).max():.2f}]")
print(f"logits:     min={logits.min():.3f}, max={logits.max():.3f}, mean={logits.mean():.3f}, std={logits.std():.3f}, range_per_img=[{(logits.max(1)-logits.min(1)).min():.2f}, med={np.median(logits.max(1)-logits.min(1)):.2f}, {(logits.max(1)-logits.min(1)).max():.2f}]")

print("\n--- Per-probe summary (textured probes 5..15 are most natural-like) ---")
u1 = np.ones(128) / np.sqrt(128)
for i in range(16):
    top3 = np.argsort(-logits[i])[:3]
    t_str = ", ".join(f"{k}:{breeds[k][:11]}({logits[i,k]:+.2f})" for k in top3)
    print(f"  {i:2d} {names[i]:22s}: ||h||={np.linalg.norm(h[i]):5.2f}, h.u1={h[i]@u1:5.2f}, frac>0={(h[i]>0).mean():.2f}, z_std={logits[i].std():.2f} | top3: {t_str}")

# Check alignment of mean(h) across textured probes [5..15] with ones, -w_mean, and top SVs of fc1_w
h_tex = h[5:]
h_mean = h_tex.mean(axis=0)
h_mean_u = h_mean / np.linalg.norm(h_mean)
w_mean = W['fc2_w'].mean(axis=0)
u_wmean = -w_mean / np.linalg.norm(w_mean)
U1, S1, Vt1 = np.linalg.svd(W['fc1_w'], full_matrices=True)

print("\n--- Geometry of h on textured probes (5..15) ---")
print(f"||h_mean||={np.linalg.norm(h_mean):.3f}, h_mean.u1={h_mean@u1:.3f}, cos(h_mean, ones)={h_mean_u@u1:+.4f}, cos(h_mean, -w_mean)={h_mean_u@u_wmean:+.4f}")
print(f"Energy of h_mean in top 8 SVs of fc1_w:  {np.sum((h_mean_u @ U1[:, :8])**2):.4f}")
print(f"Energy of h_mean in top 19 SVs of fc1_w: {np.sum((h_mean_u @ U1[:, :19])**2):.4f}")

# Check variance of h_tex projected onto SVs of fc1_w
h_centered = h_tex - h_mean
cov_h = (h_centered.T @ h_centered) / (len(h_tex) - 1)
print(f"Trace(Cov(h_tex)) = {np.trace(cov_h):.3f}, mean diag var = {np.mean(np.diag(cov_h)):.4f}")
proj_var_U1 = np.diag(U1.T @ cov_h @ U1)
print("Variance of h_tex on top 15 left-SVs of fc1_w:", np.round(proj_var_U1[:15], 3))
print("Sum of var in top 8 SVs:", proj_var_U1[:8].sum(), f"({proj_var_U1[:8].sum()/np.trace(cov_h):.3f} of total!)")
print("Sum of var in top 19 SVs:", proj_var_U1[:19].sum(), f"({proj_var_U1[:19].sum()/np.trace(cov_h):.3f} of total!)")
print("Var along u1 (ones):", float(u1 @ cov_h @ u1), f"({(u1@cov_h@u1)/np.trace(cov_h):.3f} of total)")

# Check quadratic bias check using MEASURED h_mean!
fc2_w = W['fc2_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
wc_p = fc2_wc - (fc2_wc @ h_mean_u)[:, None] * h_mean_u[None, :]
n2_p = np.sum(wc_p**2, axis=1)
n2_pG = np.sum((wc_p @ W['fc1_w'])**2, axis=1)
y = fc2_wc @ h_mean  # actual logit shift at h_mean!
print("\n--- Check fc2_wc @ h_mean + fc2_b vs ||wc_p||^2 and ||wc_p @ fc1_w||^2 ---")
for name, x in [("||wc_p||^2", n2_p), ("||wc_p @ fc1_w||^2", n2_pG)]:
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y + W['fc2_b'], rcond=None)
    r = np.corrcoef(x, y + W['fc2_b'])[0, 1]
    print(f"  {name:20s}: corr={r:+.4f}, slope={coef[0]:+.4f}, implied sigma^2 = -2*slope = {-2*coef[0]:.4f}")
```

**Test harness** (ran the program)

~~~~text
--- Global stats across 16 synthetic probes ---
g (pooled): min=0.000, max=8.795, mean=0.685, std=1.073, frac>0=0.942, row_norm=[5.86, med=10.58, 29.43]
h (fc1):    min=0.000, max=10.375, mean=0.750, std=1.398, frac>0=0.472, row_norm=[6.87, med=13.55, 39.36]
logits:     min=-19.238, max=17.202, mean=-1.736, std=3.549, range_per_img=[4.55, med=7.99, 36.26]

--- Per-probe summary (textured probes 5..15 are most natural-like) ---
   0 solid_black           : ||h||=13.61, h.u1= 7.65, frac>0=0.47, z_std=2.24 | top3: 0:Abyssinian(+2.67), 2:Bombay(+2.51), 3:Egyptian Ma(+1.01)
   1 solid_white           : ||h||=16.35, h.u1= 9.34, frac>0=0.48, z_std=3.09 | top3: 0:Abyssinian(+4.32), 3:Egyptian Ma(+2.82), 4:Ragdoll(+2.27)
   2 solid_gray            : ||h||= 8.09, h.u1= 4.62, frac>0=0.49, z_std=1.79 | top3: 17:Samoyed(+2.60), 4:Ragdoll(+1.61), 15:Pomeranian(+1.36)
   3 solid_tan             : ||h||=13.50, h.u1= 7.96, frac>0=0.55, z_std=2.01 | top3: 0:Abyssinian(+1.91), 5:Russian Blu(+1.46), 4:Ragdoll(+1.13)
   4 solid_bluegray        : ||h||= 9.59, h.u1= 5.54, frac>0=0.48, z_std=1.90 | top3: 17:Samoyed(+2.21), 4:Ragdoll(+2.08), 1:Birman(+1.15)
   5 pink_neutral          : ||h||= 8.65, h.u1= 4.79, frac>0=0.47, z_std=1.92 | top3: 3:Egyptian Ma(+2.82), 0:Abyssinian(+1.87), 7:American Pi(+0.98)
   6 pink_white_fluffy     : ||h||=13.65, h.u1= 7.79, frac>0=0.48, z_std=2.91 | top3: 4:Ragdoll(+3.81), 0:Abyssinian(+2.93), 15:Pomeranian(+2.71)
   7 pink_black_coat       : ||h||=13.85, h.u1= 7.58, frac>0=0.46, z_std=2.53 | top3: 14:Newfoundlan(+3.41), 2:Bombay(+3.11), 5:Russian Blu(+0.55)
   8 pink_warm_brown       : ||h||= 9.30, h.u1= 5.42, frac>0=0.49, z_std=1.94 | top3: 0:Abyssinian(+2.83), 15:Pomeranian(+2.03), 7:American Pi(+0.76)
   9 pink_cool_gray        : ||h||=10.71, h.u1= 5.84, frac>0=0.45, z_std=1.85 | top3: 5:Russian Blu(+2.33), 14:Newfoundlan(+2.01), 11:Keeshond(+1.68)
  10 pink_cream_darkcenter : ||h||=18.30, h.u1=10.32, frac>0=0.48, z_std=3.23 | top3: 11:Keeshond(+3.93), 4:Ragdoll(+2.96), 1:Birman(+2.27)
  11 spotted_graytan       : ||h||=37.73, h.u1=19.83, frac>0=0.37, z_std=7.33 | top3: 3:Egyptian Ma(+14.91), 5:Russian Blu(+6.88), 18:Staffordshi(+3.30)
  12 bw_patches            : ||h||=15.54, h.u1= 8.28, frac>0=0.44, z_std=2.89 | top3: 6:American Bu(+3.28), 18:Staffordshi(+2.93), 7:American Pi(+2.77)
  13 fine_fur_golden       : ||h||=39.36, h.u1=20.73, frac>0=0.41, z_std=7.73 | top3: 3:Egyptian Ma(+17.20), 5:Russian Blu(+6.77), 0:Abyssinian(+4.27)
  14 dark_center_tan_bg    : ||h||=10.58, h.u1= 6.28, frac>0=0.52, z_std=1.78 | top3: 15:Pomeranian(+2.21), 0:Abyssinian(+1.03), 12:Leonberger(+0.93)
  15 white_on_green        : ||h||= 6.87, h.u1= 3.82, frac>0=0.52, z_std=1.20 | top3: 5:Russian Blu(+1.77), 3:Egyptian Ma(+1.07), 14:Newfoundlan(+0.74)

--- Geometry of h on textured probes (5..15) ---
||h_mean||=13.136, h_mean.u1=9.153, cos(h_mean, ones)=+0.6968, cos(h_mean, -w_mean)=+0.5270
Energy of h_mean in top 8 SVs of fc1_w:  0.3793
Energy of h_mean i
... [746 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

I will first examine the normal-spectrum probes from Pass 1 (excluding the two extreme high-frequency periodic/white-noise outliers) to get a clean scale estimate for `h` and `Sigma`, and then run a purely weight-based analytic margin analysis comparing naive pair averaging, bias-corrected averaging, and pooled LDA across all 20 weight-implied breed prototypes.

```python
# WHY: Inspect normal-spectrum Pass 1 activations for clean scale estimation, and compute exact weight-space analytic margins of naive averaging, bias-corrected averaging, and LDA across all 20 breed prototypes.
import numpy as np
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {}
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

# 1. Clean stats from Pass 1 normal-spectrum probes (indices 5,6,7,8,9,10,12,14,15)
d = np.load("/work/pass_1.npz")
h_all = d["source__fc1"]
g_all = d["source__pooled"]
z_all = d["source__outputs"]
normal_idx = [5, 6, 7, 8, 9, 10, 12, 14, 15]
h_nat = h_all[normal_idx]
g_nat = g_all[normal_idx]
z_nat = z_all[normal_idx]
u1 = np.ones(128) / np.sqrt(128)
h_nat_mean = h_nat.mean(axis=0)
h_nat_u = h_nat_mean / np.linalg.norm(h_nat_mean)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)

print("--- Pass 1 normal-spectrum probes (9 probes: 5..10, 12, 14, 15) ---")
print(f"g_nat: mean={g_nat.mean():.3f}, std={g_nat.std():.3f}, row_norm_med={np.median(np.linalg.norm(g_nat,axis=1)):.2f}")
print(f"h_nat: mean={h_nat.mean():.3f}, std={h_nat.std():.3f}, row_norm_med={np.median(np.linalg.norm(h_nat,axis=1)):.2f}, ||h_mean||={np.linalg.norm(h_nat_mean):.2f}, h_mean.u1={h_nat_mean@u1:.2f}")
print(f"cos(h_nat_mean, ones)={h_nat_u@u1:+.4f}, cos(h_nat_mean, -w_mean)={h_nat_u@(-w_mean/np.linalg.norm(w_mean)):+.4f}")
print(f"z_nat: std={z_nat.std():.3f}, range_med={np.median(z_nat.max(1)-z_nat.min(1)):.2f}")

# Check quadratic bias relation on h_nat_mean
wc_p = fc2_wc - (fc2_wc @ h_nat_u)[:, None] * h_nat_u[None, :]
y_nat = fc2_wc @ h_nat_mean + fc2_bc
for name, x in [("||wc_p||^2", np.sum(wc_p**2, axis=1)), ("||wc_p @ fc1_w||^2", np.sum((wc_p @ fc1_w)**2, axis=1))]:
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_nat, rcond=None)
    r = np.corrcoef(x, y_nat)[0, 1]
    print(f"  h_nat_mean vs {name:18s}: corr={r:+.4f}, slope={coef[0]:+.4f}, implied scale=-2*slope={-2*coef[0]:.4f}")

# Check covariance of h_nat
hc = h_nat - h_nat_mean
cov_nat = (hc.T @ hc) / (len(h_nat) - 1)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
pv = np.diag(U1.T @ cov_nat @ U1)
print(f"Trace(Cov(h_nat))={np.trace(cov_nat):.2f}, top 8 SVs var sum={pv[:8].sum():.2f} ({pv[:8].sum()/np.trace(cov_nat):.2f}), top 8 vars={np.round(pv[:8],2)}")
print(f"Var(h_nat) along u1: {float(u1@cov_nat@u1):.2f}, std(h_nat . u1)={np.sqrt(float(u1@cov_nat@u1)):.2f} vs mean(h_nat.u1)={h_nat_mean@u1:.2f}")

# 2. Pure weight-space analytic LDA analysis!
# Compare two weight-derived metrics Sigma:
#   (M1) Isotropic Sigma = s2 * I_128 (orthogonal to u1, where slope=-0.6401 * ||h_bar|| => s2 ~ 9..12)
#   (M2) fc1-induced Sigma = c * (fc1_w @ fc1_w.T) (where slope=-0.1048 * ||h_bar|| => c ~ 1.5..2.0)
# Wait: FIRST test what happens purely in the exact metric Sigma!
# Notice that if we work with wc_perp (projected orthogonal to u1) vs raw wc:
# Let's inspect BOTH:
#   - Using the ACTUAL encoded bias: b_eff_i = wc_i @ (L * u1) + fc2_bc[i]
#   - And using exact LDA implied bias: -0.5 * wc_perp_i^T Sigma wc_perp_i

def eval_linear_analytic(W10, B10, wc_proto, Sigma, label):
    """
    Analytically evaluate 10-class linear layer (W10, B10) on the 20 Gaussian breed models
    h | j ~ N(Sigma @ wc_proto[j], Sigma) (centered at h_bar = 0).
    Returns:
      - prototype accuracy (at mean mu_j, zero noise)
      - exact union-bound / pairwise error estimates and worst margins per breed.
    """
    # Mean logit matrix M[j, m] = W10[m]^T (Sigma @ wc_proto[j]) + B10[m]
    mu = wc_proto @ Sigma  # (20, 128)
    M = mu @ W10.T + B10[None, :]  # (20, 10)
    # Pairwise variance V[m, k] = (W10[m] - W10[k])^T Sigma (W10[m] - W10[k])
    G = W10 @ Sigma @ W10.T  # (10, 10)
    diagG = np.diag(G)
    V = diagG[:, None] + diagG[None, :] - 2 * G  # (10, 10)
    V = np.maximum(V, 1e-12)

    proto_correct = 0
    min_z_list = []
    union_err_list = []
    details = []
    for j in range(20):
        c = breed_to_class[j]
        margins = M[j, c] - M[j, :]  # (10,)
        margins[c] = np.inf
        worst_k = int(np.argmin(margins))
        worst_m = float(margins[worst_k])
        if worst_m > 0:
            proto_correct += 1
        # Z-scores against each competing class k != c
        zs = np.array([(M[j, c] - M[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
        min_z = float(zs.min())
        # Upper bound on error prob: sum_{k!=c} Phi(-z_k), lower bound: max_{k!=c} Phi(-z_k)
        err_ub = float(np.sum(ndtr(-zs)))
        err_lb = float(ndtr(-min_z))
        min_z_list.append(min_z)
        union_err_list.append(err_ub)
        details.append((j, c, worst_k, worst_m, min_z, err_lb, err_ub))
    print(f"\n=== {label} ===")
    print(f"  Prototype acc (zero noise): {proto_correct}/20 | mean min_z={np.mean(min_z_list):.3f}, worst min_z={np.min(min_z_list):.3f}, mean err_lb={100*np.mean([x[5] for x in details]):.2f}%, mean err_ub={100*np.mean(union_err_list):.2f}%")
    # Show worst 6 breeds
    details.sort(key=lambda x: x[4])
    for j, c, wk, wm, mz, elb, eub in details[:6]:
        print(f"    worst: breed {j:2d} {breeds[j]:24s} (C{c}) vs C{wk}: margin={wm:+6.2f}, z={mz:+5.2f}, p_err in [{100*elb:4.1f}%, {100*eub:4.1f}%]")

# Test under TWO weight-derived Sigma models:
# Model 1: Sigma = s2 * (I - u1 u1^T) with s2 = 10.0 (from -2 * (-0.64) * 7.8)
# Model 2: Sigma = c * P_perp (fc1_w @ fc1_w.T) P_perp with c = 1.6 (from -2 * (-0.105) * 7.8)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])
b_avg = np.array([0.5 * (fc2_bc[a] + fc2_bc[b]) for a, b in pairs])

# Actual encoded biases in fc2_w at h_bar = L * u1 (L = 7.8)
L_hbar = 7.8
b_enc_20 = L_hbar * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

for m_name, Sigma in [
    ("Isotropic Sigma = 10 * P_perp", 10.0 * P_perp),
    ("FC1 Sigma = 1.6 * P_perp (fc1_w fc1_w^T) P_perp", 1.6 * P_perp @ (fc1_w @ fc1_w.T) @ P_perp),
]:
    print("\n" + "#"*70)
    print(f"METRIC: {m_name}")
    print("#"*70)
    # 0. Naive average using ACTUAL encoded biases from fc2_w at L*u1
    eval_linear_analytic(S_perp, b_enc_avg, wc_perp, Sigma, "Naive avg (actual encoded bias at L*u1)")
    # 1. Naive average using theoretical LDA 20-class biases (-0.5 w^T Sigma w averaged)
    b_lda20 = -0.5 * np.einsum('ij,jk,ik->i', wc_perp, Sigma, wc_perp)
    b_lda20_avg = np.array([0.5 * (b_lda20[a] + b_lda20[b]) for a, b in pairs])
    eval_linear_analytic(S_perp, b_lda20_avg, wc_perp, Sigma, "Naive avg (exact 20-class LDA bias averaged)")
    # 2. Bias-corrected average (+0.5 D_m^T Sigma D_m added to actual encoded bias!)
    d_quad = np.einsum('ij,jk,ik->i', D_perp, Sigma, D_perp)
    eval_linear_analytic(S_perp, b_enc_avg + 0.5 * d_quad, wc_perp, Sigma, "Bias-corrected avg (actual bias + 0.5 D^T Sigma D)")
    # 3. Bias-corrected average (pure theoretical -0.5 S^T Sigma S)
    b_S_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma, S_perp)
    eval_linear_analytic(S_perp, b_S_lda, wc_perp, Sigma, "Bias-corrected avg (pure -0.5 S^T Sigma S)")
    # 4. Pooled LDA (gamma = 1/10, 1/5, 1/3, 1/2)
    for gamma in [0.1, 0.2, 0.333, 0.5, 1.0]:
        # W_m = (I + gamma * D^T D Sigma)^{-1} S_m  => row form: W = S @ (I + gamma * Sigma D^T D)^{-1}
        A_mat = np.eye(128) + gamma * (Sigma @ (D_perp.T @ D_perp))
        W_lda = np.linalg.solve(A_mat.T, S_perp.T).T
        # Exact LDA bias: -0.5 * S_m^T Sigma W_lda_m
        B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma, W_lda)
        # Also check actual-encoded-bias-adjusted version:
        # b_enc_avg + 0.5*(S^T Sigma S - S^T Sigma W_lda) + 0.5*D^T Sigma D
        B_lda_enc = b_enc_avg + 0.5 * d_quad + 0.5 * (np.einsum('ij,jk,ik->i', S_perp, Sigma, S_perp) - np.einsum('ij,jk,ik->i', S_perp, Sigma, W_lda))
        eval_linear_analytic(W_lda, B_lda, wc_perp, Sigma, f"Pooled LDA gamma={gamma:.3f} (theoretical bias)")
        if gamma in [0.1, 0.333]:
            eval_linear_analytic(W_lda, B_lda_enc, wc_perp, Sigma, f"Pooled LDA gamma={gamma:.3f} (actual-bias-adjusted)")
```

**Test harness** (ran the program)

~~~~text
--- Pass 1 normal-spectrum probes (9 probes: 5..10, 12, 14, 15) ---
g_nat: mean=0.625, std=0.767, row_norm_med=10.23
h_nat: mean=0.590, std=0.926, row_norm_med=10.71, ||h_mean||=8.89, h_mean.u1=6.68
cos(h_nat_mean, ones)=+0.7516, cos(h_nat_mean, -w_mean)=+0.5838
z_nat: std=2.374, range_med=7.93
  h_nat_mean vs ||wc_p||^2        : corr=-0.2978, slope=-2.0539, implied scale=-2*slope=4.1079
  h_nat_mean vs ||wc_p @ fc1_w||^2: corr=-0.3287, slope=-0.3546, implied scale=-2*slope=0.7092
Trace(Cov(h_nat))=84.83, top 8 SVs var sum=56.29 (0.66), top 8 vars=[ 5.06 11.16  8.42 20.65  3.33  3.63  2.08  1.96]
Var(h_nat) along u1: 4.01, std(h_nat . u1)=2.00 vs mean(h_nat.u1)=6.68

######################################################################
METRIC: Isotropic Sigma = 10 * P_perp
######################################################################

=== Naive avg (actual encoded bias at L*u1) ===
  Prototype acc (zero noise): 20/20 | mean min_z=0.974, worst min_z=0.302, mean err_lb=18.42%, mean err_ub=74.07%
    worst: breed 13 Miniature Pinscher       (C4) vs C7: margin= +0.69, z=+0.30, p_err in [38.1%, 113.0%]
    worst: breed  8 Boxer                    (C1) vs C7: margin= +1.02, z=+0.46, p_err in [32.3%, 119.5%]
    worst: breed 11 Keeshond                 (C3) vs C6: margin= +1.70, z=+0.48, p_err in [31.7%, 175.1%]
    worst: breed  6 American Bulldog         (C1) vs C7: margin= +1.37, z=+0.62, p_err in [26.8%, 103.3%]
    worst: breed 16 Pug                      (C4) vs C7: margin= +1.65, z=+0.62, p_err in [26.7%, 134.5%]
    worst: breed  0 Abyssinian               (C0) vs C5: margin= +1.69, z=+0.65, p_err in [25.7%, 66.5%]

=== Naive avg (exact 20-class LDA bias averaged) ===
  Prototype acc (zero noise): 20/20 | mean min_z=0.978, worst min_z=0.284, mean err_lb=18.12%, mean err_ub=71.69%
    worst: breed 13 Miniature Pinscher       (C4) vs C7: margin= +0.65, z=+0.28, p_err in [38.8%, 111.9%]
    worst: breed 11 Keeshond                 (C3) vs C6: margin= +1.65, z=+0.46, p_err in [32.2%, 160.2%]
    worst: breed  8 Boxer                    (C1) vs C7: margin= +1.28, z=+0.58, p_err in [28.1%, 98.8%]
    worst: breed 16 Pug                      (C4) vs C1: margin= +1.43, z=+0.59, p_err in [27.8%, 135.3%]
    worst: breed  9 Havanese                 (C8) vs C7: margin= +1.64, z=+0.63, p_err in [26.3%, 96.6%]
    worst: breed 17 Samoyed                  (C3) vs C7: margin= +2.14, z=+0.72, p_err in [23.5%, 87.2%]

=== Bias-corrected avg (actual bias + 0.5 D^T Sigma D) ===
  Prototype acc (zero noise): 20/20 | mean min_z=1.021, worst min_z=0.629, mean err_lb=16.40%, mean err_ub=67.48%
    worst: breed  6 American Bulldog         (C1) vs C3: margin= +1.78, z=+0.63, p_err in [26.5%, 96.8%]
    worst: breed  8 Boxer                    (C1) vs C4: margin= +1.58, z=+0.65, p_err in [25.8%, 109.3%]
    worst: breed  7 American Pit Bull Terrier (C7) vs C5: margin= +1.70, z=+0.67, p_err in [25.2%, 94.8%]
    worst: breed  0 Abyssinian               (C0) vs C
... [15768 more characters in messages.jsonl]
~~~~

### Step 11: Gemini 4 Neon

I will analyze candidate weight-derived feature covariance matrices $\Sigma$ (isotropic $I$, linear `fc1_w fc1_w^T`, and the exact analytic Cho-Saul ReLU covariance of `relu(fc1_w g + fc1_b)`), test each against the 20-breed quadratic bias encoded in `fc2_w`, and compute a cross-model robustness table showing how each analytic construction performs if the true real-photo covariance follows a different $\Sigma$ model.

```python
# WHY: Compute exact analytic Cho-Saul ReLU covariance from fc1_w/fc1_b, compare candidate weight-derived Sigma models against fc2_w's encoded quadratic biases, and measure cross-world robustness of candidate linear heads.
import numpy as np
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

# 1. Exact Cho-Saul analytic covariance of relu(z) for z ~ N(0, Sigma_z)
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    # Cov(relu(zi), relu(zj)) = (si*sj)/(2*pi) * (sqrt(1-rho^2) + rho*(pi - theta) - 1)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

Sigma_fc1_raw = fc1_w @ fc1_w.T
Sigma_CS_raw = cho_saul_cov(Sigma_fc1_raw)

# Also check spectrum of Sigma_CS_raw vs Sigma_fc1_raw
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
ev_fc1 = np.linalg.eigvalsh(Sigma_fc1_raw)[::-1]
ev_cs = np.linalg.eigvalsh(Sigma_CS_raw)[::-1]
print("Top 12 eigvals of fc1_w fc1_w^T:", np.round(ev_fc1[:12], 3), "trace=", round(ev_fc1.sum(), 2))
print("Top 12 eigvals of Cho-Saul(fc1):", np.round(ev_cs[:12], 3), "trace=", round(ev_cs.sum(), 2))
print("Bottom 5 eigvals of Cho-Saul:   ", np.round(ev_cs[-5:], 4))
print("Ratio eig[0]/eig[20] fc1:", round(ev_fc1[0]/ev_fc1[20], 2), "Cho-Saul:", round(ev_cs[0]/ev_cs[20], 2))

# Check Cho-Saul with Pass 1 g covariance vs isotropic g
d1 = np.load("/work/pass_1.npz")
g_nat = d1["source__pooled"][[5,6,7,8,9,10,12,14,15]]
g_c = g_nat - g_nat.mean(axis=0)
cov_g_nat = (g_c.T @ g_c) / (len(g_nat) - 1)
print(f"Pass 1 g_nat mean diag var = {np.mean(np.diag(cov_g_nat)):.3f}, trace(cov_g_nat) = {np.trace(cov_g_nat):.2f}")

# 2. Test how well different Sigma shapes explain fc2_wc @ u1 (the encoded quadratic bias!)
# Recall: wc_i . u1 = -alpha * (wc_perp_i^T Sigma_unit wc_perp_i) + const
# Test family: Sigma_p = (fc1_w fc1_w^T)^p for p in [0, 0.25, 0.5, 1.0, 1.5], and Cho-Saul!
y_u1 = fc2_wc @ u1
print("\n--- Fit of wc_i . u1 = -alpha * (wc_perp_i^T M wc_perp_i) + c across 20 breeds ---")
M_dict = {}
for name, M in [
    ("I (p=0)", np.eye(128)),
    ("(fc1 fc1^T)^0.25", U1 @ np.diag(S1**0.5) @ U1.T),
    ("(fc1 fc1^T)^0.5", U1 @ np.diag(S1**1.0) @ U1.T),
    ("Cho-Saul(fc1)", Sigma_CS_raw),
    ("fc1 fc1^T (p=1)", Sigma_fc1_raw),
    ("(fc1 fc1^T)^1.5", U1 @ np.diag(S1**3.0) @ U1.T),
    ("diag(fc1_row_norm^2)", np.diag(np.diag(Sigma_fc1_raw))),
]:
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y_u1 - pred) / np.var(y_u1)
    # Also check correlation between q_I and q_M
    q_I = np.sum(wc_perp**2, axis=1)
    corr_qI = np.corrcoef(q, q_I)[0, 1]
    alpha = -coef[0]
    print(f"  {name:22s}: R^2={r2:.4f}, alpha={alpha:.4f}, corr(q, ||w||^2)={corr_qI:.4f}, implied 2*alpha*7.0*tr/128={2*alpha*7.0*np.trace(M)/128:.3f}")
    M_dict[name] = (M, alpha)

# 3. Also check with d = fc1_row_norms (the analytic mean of relu(z1) when z1 ~ N(0, fc1 fc1^T)!)
d_h = np.linalg.norm(fc1_w, axis=1) / np.sqrt(2*np.pi) + 0.5 * fc1_b
u_h = d_h / np.linalg.norm(d_h)
print(f"\ncos(u_h, u1) = {u_h @ u1:+.4f}, cos(u_h, -w_mean) = {u_h @ (-fc2_w.mean(0)/np.linalg.norm(fc2_w.mean(0))):+.4f}")
print(f"Energy of u_h in top 8 SVs of fc1_w: {np.sum((u_h @ U1[:, :8])**2):.4f}")
P_uh = np.eye(128) - np.outer(u_h, u_h)
wc_p_uh = fc2_wc @ P_uh
y_uh = fc2_wc @ u_h
print("--- Same fit using u_h = analytic E[relu(z1)] direction ---")
for name in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    M = M_dict[name][0]
    q = np.einsum('ij,jk,ik->i', wc_p_uh, M, wc_p_uh)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_uh, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y_uh - pred) / np.var(y_uh)
    print(f"  {name:22s}: R^2={r2:.4f}, alpha={-coef[0]:.4f}")

# 4. Cross-world robustness matrix!!
# Build candidate designs using DIFFERENT assumed Sigma_design (calibrated via 2*alpha*L with L=7.0!)
# and evaluate EACH design in ALL 4 possible true worlds:
#   World I:   Sigma = 2 * alpha_I * L * P_perp
#   World 0.5: Sigma = 2 * alpha_0.5 * L * P_perp (fc1 fc1^T)^0.5 P_perp
#   World CS:  Sigma = 2 * alpha_CS * L * P_perp Cho-Saul P_perp
#   World FC1: Sigma = 2 * alpha_FC1 * L * P_perp (fc1 fc1^T) P_perp
L = 7.0
worlds = {}
for wname in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    M, alpha = M_dict[wname]
    worlds[wname] = 2.0 * alpha * L * (P_perp @ M @ P_perp)

# Compare the actual weight matrices of designs!
def build_lda(Sigma_d, gamma, use_u1_bias=False, alpha_scale=None, M_d=None):
    # W_perp = S_perp @ (I + gamma * Sigma_d @ D^T D)^{-1}
    A_mat = np.eye(128) + gamma * (Sigma_d @ (D_perp.T @ D_perp))
    W_p = np.linalg.solve(A_mat.T, S_perp.T).T
    B = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma_d, W_p)
    return W_p, B

def score_in_world(W_p, B, Sigma_w):
    mu = wc_perp @ Sigma_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2 * G, 1e-12)
    min_zs = []
    err_lbs = []
    proto_ok = 0
    for j in range(20):
        c = breed_to_class[j]
        zs = np.array([(M_log[j, c] - M_log[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
        mz = float(zs.min())
        min_zs.append(mz)
        err_lbs.append(float(ndtr(-mz)))
        if mz > 0:
            proto_ok += 1
    return proto_ok, float(np.mean(min_zs)), float(np.min(min_zs)), 100.0 * float(np.mean(err_lbs))

# Build a list of candidate designs
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

designs = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Bias-corr avg (I)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["I (p=0)"], S_perp)),
    ("Bias-corr avg (CS)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["Cho-Saul(fc1)"], S_perp)),
    ("Bias-corr avg (FC1)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["fc1 fc1^T (p=1)"], S_perp)),
]
for wname in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    for gamma in [0.1, 0.25, 0.5]:
        W_p, B = build_lda(worlds[wname], gamma)
        designs.append((f"LDA({wname[:7]}, g={gamma})", W_p, B))

print("\n--- CROSS-WORLD ROBUSTNESS TABLE (mean err_lb % [proto_ok/20], lower is better!) ---")
header = f"{'Design':26s} | " + " | ".join(f"{w[:13]:13s}" for w in worlds.keys()) + " | AVG_ERR"
print(header)
print("-" * len(header))
for dname, W_p, B in designs:
    errs = []
    cells = []
    for wname, Sw in worlds.items():
        pok, mmz, wmz, elb = score_in_world(W_p, B, Sw)
        errs.append(elb)
        cells.append(f"{elb:5.2f}% ({pok:2d}/20)")
    print(f"{dname:26s} | " + " | ".join(cells) + f" | {np.mean(errs):6.2f}%")
```

**Test harness** (ran the program)

~~~~text
Top 12 eigvals of fc1_w fc1_w^T: [7.252 6.395 5.763 5.283 4.983 4.167 3.603 2.929 2.012 1.817 1.663 1.548] trace= 83.77
Top 12 eigvals of Cho-Saul(fc1): [1.886 1.67  1.51  1.385 1.308 1.112 0.965 0.806 0.601 0.529 0.495 0.457] trace= 28.55
Bottom 5 eigvals of Cho-Saul:    [0.0455 0.044  0.0432 0.0421 0.0416]
Ratio eig[0]/eig[20] fc1: 7.86 Cho-Saul: 6.36
Pass 1 g_nat mean diag var = 0.529, trace(cov_g_nat) = 67.76

--- Fit of wc_i . u1 = -alpha * (wc_perp_i^T M wc_perp_i) + c across 20 breeds ---
  I (p=0)               : R^2=0.8166, alpha=0.6401, corr(q, ||w||^2)=1.0000, implied 2*alpha*7.0*tr/128=8.962
  (fc1 fc1^T)^0.25      : R^2=0.8368, alpha=0.4271, corr(q, ||w||^2)=0.9945, implied 2*alpha*7.0*tr/128=4.239
  (fc1 fc1^T)^0.5       : R^2=0.8375, alpha=0.2712, corr(q, ||w||^2)=0.9847, implied 2*alpha*7.0*tr/128=2.308
  Cho-Saul(fc1)         : R^2=0.8183, alpha=0.4035, corr(q, ||w||^2)=0.9615, implied 2*alpha*7.0*tr/128=1.260
  fc1 fc1^T (p=1)       : R^2=0.8148, alpha=0.1048, corr(q, ||w||^2)=0.9589, implied 2*alpha*7.0*tr/128=0.961
  (fc1 fc1^T)^1.5       : R^2=0.7754, alpha=0.0395, corr(q, ||w||^2)=0.9277, implied 2*alpha*7.0*tr/128=0.565
  diag(fc1_row_norm^2)  : R^2=0.8104, alpha=0.9503, corr(q, ||w||^2)=0.9985, implied 2*alpha*7.0*tr/128=8.707

cos(u_h, u1) = +0.9919, cos(u_h, -w_mean) = +0.8020
Energy of u_h in top 8 SVs of fc1_w: 0.0445
--- Same fit using u_h = analytic E[relu(z1)] direction ---
  I (p=0)               : R^2=0.7940, alpha=0.6292
  (fc1 fc1^T)^0.5       : R^2=0.8172, alpha=0.2664
  Cho-Saul(fc1)         : R^2=0.7989, alpha=0.3962
  fc1 fc1^T (p=1)       : R^2=0.7953, alpha=0.1029

--- CROSS-WORLD ROBUSTNESS TABLE (mean err_lb % [proto_ok/20], lower is better!) ---
Design                     | I (p=0)       | (fc1 fc1^T)^0 | Cho-Saul(fc1) | fc1 fc1^T (p= | AVG_ERR
----------------------------------------------------------------------------------------------------
Naive avg (actual bias)    | 19.59% (20/20) | 27.95% (18/20) | 31.99% (16/20) | 32.96% (15/20) |  28.12%
Bias-corr avg (I)          | 17.07% (20/20) | 23.73% (20/20) | 26.67% (20/20) | 27.40% (20/20) |  23.72%
Bias-corr avg (CS)         | 17.52% (20/20) | 24.22% (20/20) | 27.11% (20/20) | 27.80% (19/20) |  24.16%
Bias-corr avg (FC1)        | 17.53% (20/20) | 24.26% (20/20) | 27.15% (20/20) | 27.84% (19/20) |  24.19%
LDA(I (p=0), g=0.1)        | 15.20% (20/20) | 22.21% (20/20) | 25.37% (20/20) | 26.17% (20/20) |  22.23%
LDA(I (p=0), g=0.25)       | 14.24% (20/20) | 21.32% (20/20) | 24.65% (20/20) | 25.48% (19/20) |  21.42%
LDA(I (p=0), g=0.5)        | 13.86% (20/20) | 20.87% (20/20) | 24.39% (20/20) | 25.24% (19/20) |  21.09%
LDA((fc1 fc, g=0.1)        | 15.43% (20/20) | 22.33% (20/20) | 25.41% (20/20) | 26.17% (20/20) |  22.34%
LDA((fc1 fc, g=0.25)       | 14.46% (20/20) | 21.31% (20/20) | 24.48% (20/20) | 25.26% (20/20) |  21.38%
LDA((fc1 fc, g=0.5)        | 14.43% (20/20) | 20.93% (20/20) | 24.03% (20/20) | 24.81% (20/20) |  21.05%
LDA(Cho-Sau, g=0.1)        | 1
... [676 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

I will inspect the 20-breed residuals of the quadratic-bias relation (`wc_i . u1` vs `||wc_perp_i||_M^2`), inspect the exact `10 x 20` mixing matrix $A$ induced by Pooled LDA (`W_lda = A @ wc_perp`), and analyze whether unequal pair weighting or `fc1_w`-subspace structure affects the analytic margins across all 20 breeds.

```python
# WHY: Inspect per-breed residuals of the quadratic-bias relation in fc2_w, inspect the 10x20 mixing matrix of Pooled LDA, and examine all 20 breed margins in detail.
import numpy as np
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
M_half = U1 @ np.diag(S1) @ U1.T  # (fc1 fc1^T)^0.5

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

# 1. Inspect the 20-breed quadratic bias residuals!
y_u1 = fc2_wc @ u1
q_half = np.einsum('ij,jk,ik->i', wc_perp, M_half, wc_perp)
A = np.column_stack([q_half, np.ones(20)])
coef, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
alpha_half = -coef[0]
pred_u1 = A @ coef
resid_u1 = y_u1 - pred_u1

print("--- Per-breed quadratic bias fit: wc_i.u1 vs -alpha * wc_perp^T (fc1 fc1^T)^0.5 wc_perp ---")
print(f"alpha_half = {alpha_half:.4f}, intercept = {coef[1]:+.4f}")
for c, (a, b) in enumerate(pairs):
    for i in (a, b):
        print(f"  C{c} {i:2d} {breeds[i]:26s}: q_half={q_half[i]:.3f}, actual_u1={y_u1[i]:+.4f}, pred_u1={pred_u1[i]:+.4f}, resid={resid_u1[i]:+.4f}, fc2_bc={fc2_bc[i]:+.4f}")

# Check pair-averaged residuals!
print("\n--- Per-class pair-averaged residual of (wc.u1 + fc2_bc/7.0) vs theoretical ---")
L = 7.0
for c, (a, b) in enumerate(pairs):
    r_u1 = 0.5 * (resid_u1[a] + resid_u1[b])
    r_b = 0.5 * (fc2_bc[a] + fc2_bc[b]) / L
    # Also D^T M D
    dq = float(D_perp[c] @ M_half @ D_perp[c])
    sq = float(S_perp[c] @ M_half @ S_perp[c])
    print(f"  C{c} ({a:2d},{b:2d}): S.u1={0.5*(y_u1[a]+y_u1[b]):+.4f}, -a*S^T M S={-alpha_half*sq:+.4f}, -a*D^T M D={-alpha_half*dq:+.4f}, avg_resid_u1={r_u1:+.4f}, avg_b/L={r_b:+.4f}")

# 2. Inspect the 10 x 20 mixing matrix A for Pooled LDA (using M_cs and M_half)
Sigma_cs = 2.0 * 0.4035 * L * (P_perp @ M_cs @ P_perp)
for gamma in [0.1, 0.3]:
    # W_lda = S_perp @ (I + gamma * Sigma_cs @ D^T D)^{-1}
    # In Woodbury form: W_lda = S_perp - (S_perp @ Sigma_cs @ D^T) @ inv(I/gamma + D @ Sigma_cs @ D^T) @ D
    K = np.eye(10) / gamma + D_perp @ Sigma_cs @ D_perp.T
    C_mat = (S_perp @ Sigma_cs @ D_perp.T) @ np.linalg.inv(K)  # (10, 10): how much of each D_k is subtracted from S_m!
    print(f"\n--- Pooled LDA (Cho-Saul, gamma={gamma}) subtraction matrix C_mat (W_m = S_m - sum_k C[m,k] D_k) ---")
    for m in range(10):
        # Print own coeff C[m,m] and top 3 other |C[m,k]|
        others = [(k, float(C_mat[m, k])) for k in range(10) if k != m]
        others.sort(key=lambda x: -abs(x[1]))
        top3 = [(k, round(v, 3)) for k, v in others[:3]]
        # Effective weights on own pair (a, b): 0.5 - 0.5*C[m,m] and 0.5 + 0.5*C[m,m]
        wa_eff = 0.5 - 0.5 * C_mat[m, m]
        wb_eff = 0.5 + 0.5 * C_mat[m, m]
        print(f"  C{m}: own (wa={wa_eff:.3f}, wb={wb_eff:.3f}), C[m,m]={C_mat[m,m]:+.3f} | top subtracted D_k: {top3}")

# 3. Check ALL 20 breeds' margins under Cho-Saul World for:
#    - Naive avg
#    - Pooled LDA (gamma = 0.1, 0.3, 0.5, 1.0, 2.0, inf)
#    Wait: what IS gamma -> inf? Exact orthogonal projection of S_perp orthogonal to D_perp in Sigma_cs metric!
#    Check: W_proj = S_perp - (S_perp @ Sigma_cs @ D_perp.T) @ inv(D_perp @ Sigma_cs @ D_perp.T) @ D_perp!
print("\n--- Sweep of gamma from 0 to inf in Cho-Saul World (and I World!) ---")
Sigma_I = 2.0 * 0.6401 * L * P_perp
for wname, Sw in [("Cho-Saul World", Sigma_cs), ("Isotropic World", Sigma_I)]:
    print(f"\n  [{wname}]")
    for gamma in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.5, 5.0, 1e6]:
        if gamma == 0.0:
            W_p = S_perp.copy()
        else:
            K = np.eye(10) / gamma + D_perp @ Sw @ D_perp.T
            W_p = S_perp - (S_perp @ Sw @ D_perp.T) @ np.linalg.inv(K) @ D_perp
        B = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sw, W_p)
        # Evaluate margins
        mu = wc_perp @ Sw
        M_log = mu @ W_p.T + B[None, :]
        G = W_p @ Sw @ W_p.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2 * G, 1e-12)
        min_zs = []
        err_lbs = []
        err_ubs = []
        for j in range(20):
            c = breed_to_class[j]
            zs = np.array([(M_log[j, c] - M_log[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
            min_zs.append(float(zs.min()))
            err_lbs.append(float(ndtr(-zs.min())))
            err_ubs.append(float(np.sum(ndtr(-zs))))
        # Also compute 20-class oracle pairwise Z-score (for comparison!)
        print(f"    gamma={gamma:7.2f}: ok={sum(z>0 for z in min_zs):2d}/20 | mean_min_z={np.mean(min_zs):.3f}, worst_z={np.min(min_zs):+.3f} | err_lb={100*np.mean(err_lbs):5.2f}%, err_ub={100*np.mean(err_ubs):6.2f}%")
```

**Test harness** (ran the program)

~~~~text
--- Per-breed quadratic bias fit: wc_i.u1 vs -alpha * wc_perp^T (fc1 fc1^T)^0.5 wc_perp ---
alpha_half = 0.2712, intercept = +0.3827
  C0  0 Abyssinian                : q_half=1.481, actual_u1=-0.0052, pred_u1=-0.0190, resid=+0.0138, fc2_bc=+0.0815
  C0  3 Egyptian Mau              : q_half=1.565, actual_u1=-0.0574, pred_u1=-0.0418, resid=-0.0156, fc2_bc=-0.0447
  C1  6 American Bulldog          : q_half=1.174, actual_u1=+0.0200, pred_u1=+0.0644, resid=-0.0443, fc2_bc=+0.0167
  C1  8 Boxer                     : q_half=1.101, actual_u1=+0.0375, pred_u1=+0.0841, resid=-0.0467, fc2_bc=+0.0716
  C2  2 Bombay                    : q_half=2.183, actual_u1=-0.2009, pred_u1=-0.2093, resid=+0.0084, fc2_bc=+0.0142
  C2  5 Russian Blue              : q_half=1.410, actual_u1=-0.0870, pred_u1=+0.0002, resid=-0.0872, fc2_bc=+0.1113
  C3 11 Keeshond                  : q_half=1.306, actual_u1=-0.0290, pred_u1=+0.0286, resid=-0.0576, fc2_bc=-0.0218
  C3 17 Samoyed                   : q_half=2.213, actual_u1=-0.2054, pred_u1=-0.2176, resid=+0.0123, fc2_bc=+0.0357
  C4 13 Miniature Pinscher        : q_half=1.502, actual_u1=+0.0066, pred_u1=-0.0246, resid=+0.0312, fc2_bc=+0.0015
  C4 16 Pug                       : q_half=1.317, actual_u1=-0.0174, pred_u1=+0.0256, resid=-0.0430, fc2_bc=-0.0897
  C5 15 Pomeranian                : q_half=1.044, actual_u1=+0.1986, pred_u1=+0.0996, resid=+0.0990, fc2_bc=-0.0800
  C5 19 Yorkshire Terrier         : q_half=1.191, actual_u1=+0.0602, pred_u1=+0.0597, resid=+0.0005, fc2_bc=+0.0717
  C6 12 Leonberger                : q_half=1.659, actual_u1=-0.0422, pred_u1=-0.0673, resid=+0.0251, fc2_bc=-0.0626
  C6 14 Newfoundland              : q_half=1.644, actual_u1=-0.0996, pred_u1=-0.0631, resid=-0.0364, fc2_bc=-0.1022
  C7  7 American Pit Bull Terrier : q_half=0.672, actual_u1=+0.2010, pred_u1=+0.2005, resid=+0.0006, fc2_bc=+0.0894
  C7 18 Staffordshire Bull Terrier: q_half=0.719, actual_u1=+0.1796, pred_u1=+0.1878, resid=-0.0082, fc2_bc=+0.0553
  C8  9 Havanese                  : q_half=1.094, actual_u1=+0.1610, pred_u1=+0.0860, resid=+0.0750, fc2_bc=-0.0284
  C8 10 Japanese Chin             : q_half=1.371, actual_u1=+0.0198, pred_u1=+0.0108, resid=+0.0090, fc2_bc=-0.0444
  C9  1 Birman                    : q_half=1.945, actual_u1=-0.1748, pred_u1=-0.1449, resid=-0.0299, fc2_bc=-0.0538
  C9  4 Ragdoll                   : q_half=1.631, actual_u1=+0.0345, pred_u1=-0.0596, resid=+0.0941, fc2_bc=-0.0214

--- Per-class pair-averaged residual of (wc.u1 + fc2_bc/7.0) vs theoretical ---
  C0 ( 0, 3): S.u1=-0.0313, -a*S^T M S=-0.2635, -a*D^T M D=-0.1496, avg_resid_u1=-0.0009, avg_b/L=+0.0026
  C1 ( 6, 8): S.u1=+0.0287, -a*S^T M S=-0.1437, -a*D^T M D=-0.1648, avg_resid_u1=-0.0455, avg_b/L=+0.0063
  C2 ( 2, 5): S.u1=-0.1440, -a*S^T M S=-0.3129, -a*D^T M D=-0.1744, avg_resid_u1=-0.0394, avg_b/L=+0.0090
  C3 (11,17): S.u1=-0.1172, -a*S^T M S=-0.1952, -a*D^T M D=-0.2820, avg_resid_u1=-0.0227, avg_b/L=+0.0010
  C4 (13,16): S.u1=-0.0054, -a*S^T M S=-0.
... [5014 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

I will check the actual mean and activity rate of each of the 128 `fc1` units (comparing Pass 1 measured `g`/`h` against the analytic Gaussian-ReLU expectation $\mathbb{E}[\text{relu}(\text{fc1\_w } g + \text{fc1\_b})]$ with non-zero $\mathbb{E}[g] > 0$), compute the exact bias-shifted ReLU covariance matrix, and test whether this sharper $\bar{h}$ and $\Sigma$ dramatically improves the 20-breed quadratic-bias fit!

```python
# WHY: Account for non-zero E[g] > 0 in computing the analytic mean and covariance of h = relu(fc1_w g + fc1_b), compare against Pass 1 measured g/h stats, and re-test the 20-breed quadratic-bias relation.
import numpy as np
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_b = W['conv6_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)

d1 = np.load("/work/pass_1.npz")
nat_idx = [5, 6, 7, 8, 9, 10, 12, 14, 15]
g_nat = d1["source__pooled"][nat_idx]
h_nat = d1["source__fc1"][nat_idx]

# 1. Check actual per-unit stats of g_nat and h_nat!
g_mean_meas = g_nat.mean(axis=0)
g_std_meas = g_nat.std(axis=0)
h_mean_meas = h_nat.mean(axis=0)
h_std_meas = h_nat.std(axis=0)
h_act_meas = (h_nat > 0).mean(axis=0)

print("--- Per-unit heterogeneity of g_nat and h_nat (Pass 1, 9 natural probes) ---")
print(f"g_mean_meas: min={g_mean_meas.min():.3f}, q25={np.quantile(g_mean_meas,0.25):.3f}, med={np.median(g_mean_meas):.3f}, q75={np.quantile(g_mean_meas,0.75):.3f}, max={g_mean_meas.max():.3f}")
print(f"h_mean_meas: min={h_mean_meas.min():.3f}, q25={np.quantile(h_mean_meas,0.25):.3f}, med={np.median(h_mean_meas):.3f}, q75={np.quantile(h_mean_meas,0.75):.3f}, max={h_mean_meas.max():.3f}")
print(f"h_act_meas:  always_0={(h_act_meas==0).sum()}/128, always_on={(h_act_meas==1).sum()}/128, mean={h_act_meas.mean():.3f}")

# Check correlation of g_mean_meas with conv6_b, conv6_w norms, attn_q!
c6_norms = np.linalg.norm(W['conv6_w'].reshape(128, -1), axis=1)
print(f"corr(g_mean_meas, conv6_b)={np.corrcoef(g_mean_meas, conv6_b)[0,1]:+.4f}, corr(g_mean_meas, attn_q)={np.corrcoef(g_mean_meas, W['attn_q'])[0,1]:+.4f}")

# 2. Analytic E[relu(z1)] and Var(relu(z1)) when g ~ (mu_g, s_g^2 I)
# Test several pure-weight models of mu_g:
#   (a) uniform mu_g = 0.625 * ones, s_g = 0.75
#   (b) BN-informed mu_g = E[relu(N(conv6_b, 1))]!
#       Wait: before BN folding, pre-relu conv6 output is N(beta, gamma^2), where conv6_b ~ beta - gamma*mu/sigma!
#       Let's check if g_mean_meas correlates with relu(conv6_b)!
def gaussian_relu_moments(mu_z, sig_z):
    # For Z ~ N(mu, sig^2):
    # E[relu(Z)] = mu * Phi(mu/sig) + sig * phi(mu/sig)
    # E[relu(Z)^2] = (mu^2 + sig^2) * Phi(mu/sig) + mu * sig * phi(mu/sig)
    a = mu_z / (sig_z + 1e-12)
    Phi = ndtr(a)
    phi = np.exp(-0.5 * a**2) / np.sqrt(2.0 * np.pi)
    m1 = mu_z * Phi + sig_z * phi
    m2 = (mu_z**2 + sig_z**2) * Phi + mu_z * sig_z * phi
    var = np.maximum(m2 - m1**2, 1e-12)
    return m1, var, Phi

mu_g_unif = 0.625 * np.ones(128)
mu_g_c6b = gaussian_relu_moments(conv6_b, np.ones(128))[0]
print(f"corr(g_mean_meas, E[relu(N(conv6_b,1))]) = {np.corrcoef(g_mean_meas, mu_g_c6b)[0,1]:+.4f}")

# Check analytic pre-relu mean mu_z1 = fc1_w @ mu_g + fc1_b!
for name, mu_g, s_g in [
    ("mu_g=0 (zero-mean g)", np.zeros(128), 0.75),
    ("mu_g=0.625*ones", mu_g_unif, 0.75),
    ("mu_g=E[relu(conv6_b)]", mu_g_c6b, 0.75),
    ("mu_g=Pass1 g_mean", g_mean_meas, 0.75),
]:
    mu_z1 = fc1_w @ mu_g + fc1_b
    sig_z1 = s_g * np.linalg.norm(fc1_w, axis=1)
    h_m_an, h_v_an, h_p_an = gaussian_relu_moments(mu_z1, sig_z1)
    u_an = h_m_an / np.linalg.norm(h_m_an)
    u_meas = h_mean_meas / np.linalg.norm(h_mean_meas)
    u_wm = -w_mean / np.linalg.norm(w_mean)
    print(f"\nModel: {name}")
    print(f"  cos(h_m_an, h_mean_meas)={u_an@u_meas:+.4f}, cos(h_m_an, -w_mean)={u_an@u_wm:+.4f}, mean(p_active)={h_p_an.mean():.3f}, ||h_m_an||={np.linalg.norm(h_m_an):.2f}")
    # First-order linearized ReLU covariance: Cov(relu(z1)) ~ diag(Phi) @ Sigma_z1 @ diag(Phi) + diag(var_res)
    # Wait: Price's theorem says d Cov(relu(z_i), relu(z_j)) / d Sigma_{ij} = P(z_i > 0, z_j > 0)!
    # At rho=0, slope is Phi_i * Phi_j! So first-order approx is D_Phi @ Sigma_z1 @ D_Phi + diagonal correction!
    Sigma_z1 = (s_g**2) * (fc1_w @ fc1_w.T)
    Sigma_h_approx = np.outer(h_p_an, h_p_an) * Sigma_z1
    np.fill_diagonal(Sigma_h_approx, h_v_an)
    # Test quadratic bias fit with h_m_an and Sigma_h_approx (and I)!
    # Note: y_i = fc2_wc[i] @ h_m_an + fc2_bc[i]
    P_u = np.eye(128) - np.outer(u_an, u_an)
    wc_p = fc2_wc @ P_u
    y = fc2_wc @ h_m_an + fc2_bc
    for qname, M in [("I", np.eye(128)), ("Sigma_h_approx", Sigma_h_approx), ("fc1 fc1^T", fc1_w @ fc1_w.T)]:
        q = np.einsum('ij,jk,ik->i', wc_p, M, wc_p)
        A = np.column_stack([q, np.ones(20)])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1.0 - np.var(y - A @ coef) / np.var(y)
        print(f"    fit y vs {qname:15s}: R^2={r2:.4f}, slope={coef[0]:+.4f} (implied -2*slope={-2*coef[0]:.3f})")

# 3. WAIT A SECOND! Check corr(h_mean_meas, -w_mean) and corr(h_std_meas, col_norm(fc2_wc))!
print("\n--- Checking relationship between Pass 1 h stats and fc2_w columns ---")
col_norms = np.linalg.norm(fc2_wc, axis=0)
print(f"corr(h_mean_meas, -w_mean)      = {np.corrcoef(h_mean_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_act_meas,  -w_mean)      = {np.corrcoef(h_act_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_std_meas,  -w_mean)      = {np.corrcoef(h_std_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_mean_meas, col_norms)    = {np.corrcoef(h_mean_meas, col_norms)[0,1]:+.4f}")
print(f"corr(h_std_meas,  col_norms)    = {np.corrcoef(h_std_meas, col_norms)[0,1]:+.4f}")
print(f"corr(-w_mean,     col_norms)    = {np.corrcoef(-w_mean, col_norms)[0,1]:+.4f}")

# 4. Also check corr(resid_u1, fc2_bc) from previous finding!
u1 = np.ones(128) / np.sqrt(128)
P1 = np.eye(128) - np.outer(u1, u1)
wc_p1 = fc2_wc @ P1
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
M_half = U1 @ np.diag(S1) @ U1.T
q_half = np.einsum('ij,jk,ik->i', wc_p1, M_half, wc_p1)
A = np.column_stack([q_half, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A, fc2_wc @ u1, rcond=None)
resid_u1 = (fc2_wc @ u1) - A @ c_fit
print(f"\ncorr(resid_u1, fc2_bc) = {np.corrcoef(resid_u1, fc2_bc)[0,1]:+.4f}")
```

**Test harness** (ran the program)

~~~~text
--- Per-unit heterogeneity of g_nat and h_nat (Pass 1, 9 natural probes) ---
g_mean_meas: min=0.051, q25=0.337, med=0.598, q75=0.864, max=1.480
h_mean_meas: min=0.000, q25=0.180, med=0.485, q75=0.872, max=2.798
h_act_meas:  always_0=14/128, always_on=3/128, mean=0.478
corr(g_mean_meas, conv6_b)=-0.2902, corr(g_mean_meas, attn_q)=+0.0480
corr(g_mean_meas, E[relu(N(conv6_b,1))]) = -0.3047

Model: mu_g=0 (zero-mean g)
  cos(h_m_an, h_mean_meas)=+0.7893, cos(h_m_an, -w_mean)=+0.7993, mean(p_active)=0.516, ||h_m_an||=2.92
    fit y vs I              : R^2=0.7953, slope=-1.9238 (implied -2*slope=3.848)
    fit y vs Sigma_h_approx : R^2=0.7815, slope=-2.0132 (implied -2*slope=4.026)
    fit y vs fc1 fc1^T      : R^2=0.7845, slope=-0.3117 (implied -2*slope=0.623)

Model: mu_g=0.625*ones
  cos(h_m_an, h_mean_meas)=+0.8875, cos(h_m_an, -w_mean)=+0.5136, mean(p_active)=0.516, ||h_m_an||=5.63
    fit y vs I              : R^2=0.0560, slope=-1.0197 (implied -2*slope=2.039)
    fit y vs Sigma_h_approx : R^2=0.0457, slope=-0.9052 (implied -2*slope=1.810)
    fit y vs fc1 fc1^T      : R^2=0.0734, slope=-0.1956 (implied -2*slope=0.391)

Model: mu_g=E[relu(conv6_b)]
  cos(h_m_an, h_mean_meas)=+0.7834, cos(h_m_an, -w_mean)=+0.4800, mean(p_active)=0.543, ||h_m_an||=9.31
    fit y vs I              : R^2=0.0014, slope=-0.3588 (implied -2*slope=0.718)
    fit y vs Sigma_h_approx : R^2=0.0154, slope=+1.0981 (implied -2*slope=-2.196)
    fit y vs fc1 fc1^T      : R^2=0.0040, slope=-0.1060 (implied -2*slope=0.212)

Model: mu_g=Pass1 g_mean
  cos(h_m_an, h_mean_meas)=+0.9678, cos(h_m_an, -w_mean)=+0.4573, mean(p_active)=0.492, ||h_m_an||=7.48
    fit y vs I              : R^2=0.0205, slope=-0.9578 (implied -2*slope=1.916)
    fit y vs Sigma_h_approx : R^2=0.0096, slope=-0.5381 (implied -2*slope=1.076)
    fit y vs fc1 fc1^T      : R^2=0.0386, slope=-0.2050 (implied -2*slope=0.410)

--- Checking relationship between Pass 1 h stats and fc2_w columns ---
corr(h_mean_meas, -w_mean)      = -0.0314
corr(h_act_meas,  -w_mean)      = +0.0125
corr(h_std_meas,  -w_mean)      = +0.1138
corr(h_mean_meas, col_norms)    = +0.2613
corr(h_std_meas,  col_norms)    = +0.4046
corr(-w_mean,     col_norms)    = +0.3350

corr(resid_u1, fc2_bc) = -0.2537

[passes left 49 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Gemini 4 Neon

I will run a detailed weight-space decomposition of `fc2_wc` (checking its energy across `fc1_w` singular subspaces and positive/negative weight asymmetry), compute **exact 9D multivariate-normal 10-class accuracies** (via `scipy.stats.multivariate_normal.cdf`) comparing Naive Averaging, Bias-Corrected Averaging, and Pooled LDA across the 4 candidate covariance worlds, and generate `/work/probes2.npy` (4 synthetic foreground/background scenes x 4 nuisance perturbations: shift, scale/zoom, brightness/contrast, horizontal flip) for Pass 2.

```python
# WHY: Compute exact 9D MVN accuracies of candidate linear heads across covariance worlds, inspect fc2_wc energy decomposition across fc1_w subspaces, and prepare 16 nuisance-perturbed synthetic probes for Pass 2.
import numpy as np
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

# 1. Decompose fc2_wc into u1 vs SVs 0..7, 8..18, 19..127
e_u1 = np.sum((fc2_wc @ u1)**2)
e_tot = np.sum(fc2_wc**2)
e_perp_U1 = np.sum((wc_perp @ U1)**2, axis=0)
print(f"fc2_wc Frobenius^2 = {e_tot:.4f}: along u1 = {e_u1:.4f} ({100*e_u1/e_tot:.1f}%), perp = {e_tot-e_u1:.4f}")
print(f"  wc_perp energy in fc1 U1[:8]:    {e_perp_U1[:8].sum():.4f} ({100*e_perp_U1[:8].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[8:19]:  {e_perp_U1[8:19].sum():.4f} ({100*e_perp_U1[8:19].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[19:50]: {e_perp_U1[19:50].sum():.4f} ({100*e_perp_U1[19:50].sum()/(e_tot-e_u1):.1f}%)")
print(f"  wc_perp energy in fc1 U1[50:]:   {e_perp_U1[50:].sum():.4f} ({100*e_perp_U1[50:].sum()/(e_tot-e_u1):.1f}%)")

# Positive vs negative weight sums of fc2_w
w_pos = np.maximum(fc2_w, 0).sum(axis=1)
w_neg = np.maximum(-fc2_w, 0).sum(axis=1)
w_n2 = np.sum(fc2_w**2, axis=1)
print(f"corr(||w||^2, sum(w+))={np.corrcoef(w_n2, w_pos)[0,1]:+.4f}, corr(||w||^2, sum(w-))={np.corrcoef(w_n2, w_neg)[0,1]:+.4f}")

# 2. Exact 9D MVN accuracy function!
# For breed j with h ~ N(mu_j, Sigma):
#   correct iff for all k != c, (W_c - W_k)^T h + (B_c - B_k) > 0
#   equivalently, Y_k = (W_k - W_c)^T h + (B_k - B_c) < 0 for all k != c
#   Y ~ N(mean_Y, Cov_Y), P(all Y_k < 0) = mvn.cdf(zeros, mean=mean_Y, cov=Cov_Y)
def exact_10class_acc(W_p, B, Sigma_w, wc_p=wc_perp):
    mu = wc_p @ Sigma_w  # (20, 128)
    M_log = mu @ W_p.T + B[None, :]  # (20, 10)
    G = W_p @ Sigma_w @ W_p.T  # (10, 10)
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        # mean of Y_k = L_k - L_c at mu_j
        mean_Y = M_log[j, others] - M_log[j, c]  # (9,)
        # Cov(Y_k, Y_l) = Cov(L_k - L_c, L_l - L_c) = G[k,l] - G[k,c] - G[c,l] + G[c,c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        # Normalize to correlation matrix for numerical stability
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd)
        # Ensure strict PD
        Corr_Y = Corr_Y + 1e-9 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs), accs

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, fc2_wc @ u1, rcond=None)
    return -coef[0]

worlds = {
    "I":    2.0 * get_alpha(M_I)    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha(M_half) * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha(M_cs)   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha(M_fc1)  * L * (P_perp @ M_fc1  @ P_perp),
}

b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

def build_lda(Sd, gamma):
    if gamma == 0.0:
        W_p = S_perp.copy()
    else:
        K = np.eye(10) / gamma + D_perp @ Sd @ D_perp.T
        W_p = S_perp - (S_perp @ Sd @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sd, W_p)
    d_q = np.einsum('ij,jk,ik->i', D_perp, Sd, D_perp)
    s_q = np.einsum('ij,jk,ik->i', S_perp, Sd, S_perp)
    B_delta = b_enc_avg + 0.5 * d_q + 0.5 * (s_q - np.einsum('ij,jk,ik->i', S_perp, Sd, W_p))
    return W_p, B_th, B_delta

print("\n--- EXACT 9D MVN 10-CLASS ACCURACY (%) ACROSS ALL 4 WORLDS (higher is better!) ---")
print(f"{'Design':30s} | {'World I':8s} | {'World .5':8s} | {'World CS':8s} | {'WorldFC1':8s} | {'AVG':7s}")
print("-" * 82)
design_list = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Naive avg (LDA20 bias avg)", S_perp, -0.5 * np.array([0.5*(wc_perp[a]@worlds["CS"]@wc_perp[a] + wc_perp[b]@worlds["CS"]@wc_perp[b]) for a,b in pairs])),
]
for mname in ["I", "half", "CS", "FC1"]:
    for gamma in [0.0, 0.1, 0.2, 0.35, 0.5, 1.0]:
        W_p, B_th, B_delta = build_lda(worlds[mname], gamma)
        if gamma in [0.0, 0.1, 0.2, 0.35, 0.5, 1.0] and (mname in ["half", "CS"] or gamma in [0.1, 0.2]):
            design_list.append((f"LDA({mname:4s},g={gamma:4.2f}) [th]", W_p, B_th))
            if mname in ["half", "CS"] and gamma in [0.1, 0.2]:
                design_list.append((f"LDA({mname:4s},g={gamma:4.2f}) [delta]", W_p, B_delta))

for dname, W_p, B in design_list:
    vals = [exact_10class_acc(W_p, B, worlds[wn])[0] for wn in ["I", "half", "CS", "FC1"]]
    print(f"{dname:30s} | {vals[0]:7.2f}% | {vals[1]:7.2f}% | {vals[2]:7.2f}% | {vals[3]:7.2f}% | {np.mean(vals):6.2f}%")

# 3. Prepare Pass 2 probes: 4 distinct synthetic pet-like objects x 4 nuisance perturbations = 16 images
rng = np.random.default_rng(123)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def pink(rng, beta=1.5, ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, np.power(np.where(r > 0, r, 1.0), -beta), 0.0)
    out = np.zeros((ch, H, W_img), dtype=np.float32)
    for c in range(ch):
        spec = amp * np.exp(1j * rng.uniform(0, 2*np.pi, size=(H, W_img)))
        im = np.fft.ifft2(spec).real
        out[c] = im / (im.std() + 1e-8)
    return out

# 4 base scenes: (fg_rgb, bg_rgb, fg_tex_amp, bg_tex_amp, radius_y, radius_x)
scenes = [
    ("white_fluffy_on_grass", (1.3, 1.3, 1.2), (-0.5, 0.3, -0.7), 0.35, 0.45, 0.45, 0.40),
    ("black_cat_on_indoor",   (-1.4, -1.4, -1.3), (0.5, 0.3, 0.0), 0.25, 0.45, 0.42, 0.38),
    ("tan_dog_on_gray",       (0.7, 0.2, -0.5), (-0.1, -0.1, -0.1), 0.40, 0.40, 0.48, 0.42),
    ("gray_spotted_on_wood",  (-0.2, -0.2, -0.1), (0.6, 0.2, -0.3), 0.55, 0.35, 0.44, 0.40),
]
# 4 nuisance variants per scene: (dx, dy, scale, bright, contrast, flip)
variants = [
    (0.0,  0.0,  1.00,  0.00, 1.00, False),
    (0.18, -0.12, 0.85, +0.25, 1.15, False),
    (-0.15, 0.14, 1.15, -0.25, 0.85, True),
    (0.10, 0.15, 0.92, +0.10, 0.95, True),
]
probes2 = []
for sname, fg, bg, fta, bta, ry, rx in scenes:
    fg_tex = pink(rng, 1.3, 3)
    bg_tex = pink(rng, 1.6, 3)
    for dx, dy, sc, br, ct, flp in variants:
        y_s = (yy - dy) / (ry * sc)
        x_s = (xx - dx) / (rx * sc)
        mask = np.exp(-0.5 * (x_s**2 + y_s**2)**2)  # smooth oval body
        # add small ear/head bump on top
        mask_head = np.exp(-0.5 * (((xx - dx)/(0.22*sc))**2 + ((yy - dy + 0.35*sc)/(0.20*sc))**2)**2)
        mask = np.clip(np.maximum(mask, mask_head), 0.0, 1.0)
        bg_t = pink(rng, 1.6, 3)  # different background realization per photo!
        im = np.zeros((3, H, W_img), dtype=np.float32)
        for c in range(3):
            fg_layer = fg[c] + fta * (0.8 * fg_tex[0] + 0.2 * fg_tex[c])
            bg_layer = bg[c] + bta * (0.7 * bg_t[0] + 0.3 * bg_t[c])
            im[c] = mask * fg_layer + (1.0 - mask) * bg_layer
        im = ct * im + br
        if flp:
            im = im[:, :, ::-1].copy()
        probes2.append(np.clip(im, -2.0, 2.0).astype(np.float32))

arr2 = np.stack(probes2, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes2.npy", arr2)
print("\nSaved /work/probes2.npy:", arr2.shape)
```

**Test harness** (ran the program)

~~~~text
fc2_wc Frobenius^2 = 15.8619: along u1 = 0.2819 (1.8%), perp = 15.5800
  wc_perp energy in fc1 U1[:8]:    10.5598 (67.8%)
  wc_perp energy in fc1 U1[8:19]:  1.3158 (8.4%)
  wc_perp energy in fc1 U1[19:50]: 1.2638 (8.1%)
  wc_perp energy in fc1 U1[50:]:   2.4407 (15.7%)
corr(||w||^2, sum(w+))=-0.3130, corr(||w||^2, sum(w-))=+0.9800

--- EXACT 9D MVN 10-CLASS ACCURACY (%) ACROSS ALL 4 WORLDS (higher is better!) ---
Design                         | World I  | World .5 | World CS | WorldFC1 | AVG    
----------------------------------------------------------------------------------
Naive avg (actual bias)        |   62.20% |   52.59% |   48.46% |   47.60% |  52.71%
Naive avg (LDA20 bias avg)     |   63.24% |   53.74% |   49.63% |   48.79% |  53.85%
LDA(I   ,g=0.10) [th]          |   64.98% |   55.62% |   51.50% |   50.63% |  55.68%
LDA(I   ,g=0.20) [th]          |   64.64% |   55.49% |   51.41% |   50.54% |  55.52%
LDA(half,g=0.00) [th]          |   64.17% |   55.01% |   51.07% |   50.24% |  55.12%
LDA(half,g=0.10) [th]          |   64.86% |   55.65% |   51.57% |   50.70% |  55.70%
LDA(half,g=0.10) [delta]       |   64.51% |   55.23% |   51.14% |   50.26% |  55.28%
LDA(half,g=0.20) [th]          |   64.21% |   55.38% |   51.38% |   50.53% |  55.37%
LDA(half,g=0.20) [delta]       |   63.80% |   54.81% |   50.76% |   49.89% |  54.82%
LDA(half,g=0.35) [th]          |   62.65% |   54.48% |   50.72% |   49.94% |  54.45%
LDA(half,g=0.50) [th]          |   61.01% |   53.47% |   49.95% |   49.26% |  53.42%
LDA(half,g=1.00) [th]          |   56.56% |   50.48% |   47.63% |   47.19% |  50.47%
LDA(CS  ,g=0.00) [th]          |   64.14% |   54.99% |   51.06% |   50.23% |  55.11%
LDA(CS  ,g=0.10) [th]          |   64.77% |   55.59% |   51.54% |   50.67% |  55.64%
LDA(CS  ,g=0.10) [delta]       |   64.52% |   55.25% |   51.17% |   50.29% |  55.31%
LDA(CS  ,g=0.20) [th]          |   64.08% |   55.26% |   51.31% |   50.46% |  55.28%
LDA(CS  ,g=0.20) [delta]       |   63.78% |   54.80% |   50.77% |   49.90% |  54.81%
LDA(CS  ,g=0.35) [th]          |   62.40% |   54.25% |   50.56% |   49.78% |  54.25%
LDA(CS  ,g=0.50) [th]          |   60.59% |   53.09% |   49.66% |   48.98% |  53.08%
LDA(CS  ,g=1.00) [th]          |   55.46% |   49.51% |   46.83% |   46.43% |  49.56%
LDA(FC1 ,g=0.10) [th]          |   64.76% |   55.58% |   51.53% |   50.66% |  55.63%
LDA(FC1 ,g=0.20) [th]          |   64.05% |   55.24% |   51.29% |   50.45% |  55.26%

Saved /work/probes2.npy: (16, 12288)

[passes left 49 of 50; replies left 76 of 90; tool time used 651 s of 3600 s]
~~~~

### Step 15: Gemini 4 Neon

I will run `EXECUTE` Pass 2 on `/work/probes2.npy` (4 synthetic foreground-on-background scenes, each under 4 nuisance perturbations: shift, scale, brightness/contrast, flip) to measure the trunk and `fc1` within-scene nuisance covariance structure and typical activation scale on object-on-background inputs.

```execute
{"networks": ["source"],
 "inputs": "/work/probes2.npy",
 "return": ["outputs", "pooled", "fc1"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 20]", "source__pooled": "array of shape [16, 128]", "source__fc1": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 75 of 90; tool time used 651 s of 3600 s]
~~~~

### Step 16: Gemini 4 Neon

I will analyze Pass 2 (`/work/pass_2.npz`) to measure the within-scene nuisance covariance vs between-scene covariance of `g` and `h`, see how within-scene variance distributes across the singular vectors of `fc1_w` and along `u1`, and check the activation scale on object-on-background scenes.

```python
# WHY: Measure within-scene nuisance covariance vs between-scene covariance of g and h from Pass 2 to check the physical covariance geometry of the trunk and fc1.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
d2 = np.load("/work/pass_2.npz")
g = d2["source__pooled"]   # (16, 128)
h = d2["source__fc1"]      # (16, 128)
z = d2["source__outputs"]  # (16, 20)

scene_names = ["white_fluffy_on_grass", "black_cat_on_indoor", "tan_dog_on_gray", "gray_spotted_on_wood"]
u1 = np.ones(128) / np.sqrt(128)
U1, S1, Vt1 = np.linalg.svd(W['fc1_w'], full_matrices=True)

print("--- Per-scene activations and logits (Pass 2: 4 scenes x 4 nuisance variants) ---")
for s in range(4):
    hs = h[4*s:4*(s+1)]
    zs = z[4*s:4*(s+1)]
    norms = np.linalg.norm(hs, axis=1)
    hu1 = hs @ u1
    ratios = norms / hu1
    top1 = [f"{int(np.argmax(zs[i]))}:{breeds[int(np.argmax(zs[i]))][:10]}({zs[i].max():+.1f})" for i in range(4)]
    print(f"Scene {s} ({scene_names[s]}):")
    print(f"  ||h||={np.round(norms,2)}, h.u1={np.round(hu1,2)}, ||h||/(h.u1)={np.round(ratios,3)}, frac>0={np.round((hs>0).mean(1),2)}")
    print(f"  z_std={np.round(zs.std(1),2)}, z_range={np.round(zs.max(1)-zs.min(1),2)}, top1={top1}")

# Decompose total covariance into within-scene (nuisance) and between-scene!
h_4 = h.reshape(4, 4, 128)
scene_means = h_4.mean(axis=1)  # (4, 128)
global_mean = h.mean(axis=0)
# Within-scene covariance (12 dof)
h_within = (h_4 - scene_means[:, None, :]).reshape(16, 128)
cov_within = (h_within.T @ h_within) / 12.0
# Between-scene covariance
sm_c = scene_means - global_mean
cov_between = (sm_c.T @ sm_c) / 3.0

print("\n--- Within-scene vs Between-scene Covariance Geometry in fc1_w SV basis ---")
tr_w = np.trace(cov_within)
tr_b = np.trace(cov_between)
pv_w = np.diag(U1.T @ cov_within @ U1)
pv_b = np.diag(U1.T @ cov_between @ U1)
print(f"Trace(Cov_within)  = {tr_w:.2f} | top8={pv_w[:8].sum():.2f} ({100*pv_w[:8].sum()/tr_w:.1f}%), SV8..19={pv_w[8:19].sum():.2f} ({100*pv_w[8:19].sum()/tr_w:.1f}%), SV19..127={pv_w[19:].sum():.2f} ({100*pv_w[19:].sum()/tr_w:.1f}%)")
print(f"Trace(Cov_between) = {tr_b:.2f} | top8={pv_b[:8].sum():.2f} ({100*pv_b[:8].sum()/tr_b:.1f}%), SV8..19={pv_b[8:19].sum():.2f} ({100*pv_b[8:19].sum()/tr_b:.1f}%), SV19..127={pv_b[19:].sum():.2f} ({100*pv_b[19:].sum()/tr_b:.1f}%)")
print(f"Within  top 12 SV vars: {np.round(pv_w[:12], 3)} | mean(SV20..127)={pv_w[20:].mean():.4f}")
print(f"Between top 12 SV vars: {np.round(pv_b[:12], 3)} | mean(SV20..127)={pv_b[20:].mean():.4f}")
print(f"Within  var along u1: {float(u1@cov_within@u1):.3f} ({100*float(u1@cov_within@u1)/tr_w:.1f}% of within trace)")
print(f"Between var along u1: {float(u1@cov_between@u1):.3f} ({100*float(u1@cov_between@u1)/tr_b:.1f}% of between trace)")

# Compare within-scene variance profile across all 128 U1 directions with S1^2 (fc1), Cho-Saul, S1, and I!
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(W['fc1_w'] @ W['fc1_w'].T)
pv_cs = np.diag(U1.T @ M_cs @ U1)
print("\n--- Correlation of within-scene variance profile across 128 U1 directions with candidate models ---")
for name, prof in [("S1^2 (fc1 fc1^T)", S1**2), ("Cho-Saul(fc1)", pv_cs), ("S1 ((fc1)^0.5)", S1), ("S1^0.5", S1**0.5)]:
    print(f"  corr(pv_within, {name:18s}) = {np.corrcoef(pv_w, prof)[0,1]:+.4f}  | top8/rest ratio: within={(pv_w[:8].mean()/pv_w[20:].mean()):.2f} vs model={(prof[:8].mean()/prof[20:].mean()):.2f}")

# Check within-scene logit variance!
z_4 = z.reshape(4, 4, 20)
z_within = (z_4 - z_4.mean(axis=1, keepdims=True)).reshape(16, 20)
print(f"\nWithin-scene logit std (across 20 breeds): mean={z_within.std(axis=0).mean():.3f}, range=[{z_within.std(axis=0).min():.3f}, {z_within.std(axis=0).max():.3f}]")
print(f"Pass 2 global h: mean={h.mean():.3f}, ||h_mean||={np.linalg.norm(global_mean):.2f}, h_mean.u1={global_mean@u1:.2f}, ||h||_med={np.median(np.linalg.norm(h,axis=1)):.2f}")
```

**Test harness** (ran the program)

~~~~text
--- Per-scene activations and logits (Pass 2: 4 scenes x 4 nuisance variants) ---
Scene 0 (white_fluffy_on_grass):
  ||h||=[ 9.04  8.39 11.5   8.95], h.u1=[5.   4.51 6.38 4.97], ||h||/(h.u1)=[1.81  1.861 1.802 1.801], frac>0=[0.46 0.47 0.47 0.47]
  z_std=[1.69 1.45 2.15 1.58], z_range=[6.89 5.31 8.74 6.76], top1=['5:Russian Bl(+2.6)', '5:Russian Bl(+1.8)', '5:Russian Bl(+4.0)', '5:Russian Bl(+3.1)']
Scene 1 (black_cat_on_indoor):
  ||h||=[23.19 23.99 13.29 24.96], h.u1=[13.2  13.18  7.36 14.04], ||h||/(h.u1)=[1.756 1.821 1.806 1.778], frac>0=[0.46 0.5  0.48 0.48]
  z_std=[4.02 3.93 2.48 4.27], z_range=[14.32 14.55 10.39 14.26], top1=['1:Birman(+5.7)', '11:Keeshond(+6.2)', '12:Leonberger(+2.7)', '1:Birman(+5.0)']
Scene 2 (tan_dog_on_gray):
  ||h||=[12.48  9.61  8.54  7.68], h.u1=[6.97 5.4  4.79 4.21], ||h||/(h.u1)=[1.791 1.779 1.784 1.826], frac>0=[0.44 0.46 0.46 0.45]
  z_std=[2.99 2.22 2.04 1.73], z_range=[9.8  8.36 6.58 5.88], top1=['15:Pomeranian(+3.4)', '15:Pomeranian(+3.4)', '15:Pomeranian(+2.3)', '0:Abyssinian(+2.1)']
Scene 3 (gray_spotted_on_wood):
  ||h||=[12.24 11.58  8.43 16.27], h.u1=[6.92 6.48 4.81 9.15], ||h||/(h.u1)=[1.769 1.787 1.753 1.778], frac>0=[0.49 0.47 0.48 0.47]
  z_std=[2.02 2.06 1.34 2.85], z_range=[ 7.89  7.33  5.78 11.58], top1=['5:Russian Bl(+3.7)', '5:Russian Bl(+2.7)', '5:Russian Bl(+2.5)', '5:Russian Bl(+5.0)']

--- Within-scene vs Between-scene Covariance Geometry in fc1_w SV basis ---
Trace(Cov_within)  = 24.01 | top8=13.73 (57.2%), SV8..19=2.93 (12.2%), SV19..127=7.35 (30.6%)
Trace(Cov_between) = 92.00 | top8=59.04 (64.2%), SV8..19=12.88 (14.0%), SV19..127=20.07 (21.8%)
Within  top 12 SV vars: [5.677 2.111 1.761 0.833 2.178 0.698 0.12  0.347 1.335 0.142 0.218 0.078] | mean(SV20..127)=0.0671
Between top 12 SV vars: [ 4.033 13.761 24.403  8.284  5.853  0.331  0.059  2.318  6.455  2.004
  1.105  0.32 ] | mean(SV20..127)=0.1846
Within  var along u1: 3.693 (15.4% of within trace)
Between var along u1: 9.992 (10.9% of between trace)

--- Correlation of within-scene variance profile across 128 U1 directions with candidate models ---
  corr(pv_within, S1^2 (fc1 fc1^T)  ) = +0.8038  | top8/rest ratio: within=25.55 vs model=19.80
  corr(pv_within, Cho-Saul(fc1)     ) = +0.8032  | top8/rest ratio: within=25.55 vs model=10.93
  corr(pv_within, S1 ((fc1)^0.5)    ) = +0.6545  | top8/rest ratio: within=25.55 vs model=5.19
  corr(pv_within, S1^0.5            ) = +0.5086  | top8/rest ratio: within=25.55 vs model=2.43

Within-scene logit std (across 20 breeds): mean=0.885, range=[0.450, 1.343]
Pass 2 global h: mean=0.648, ||h_mean||=10.86, h_mean.u1=7.34, ||h||_med=11.54

[passes left 48 of 50; replies left 74 of 90; tool time used 652 s of 3600 s]
~~~~

### Step 17: Gemini 4 Neon

I will optimize the purely weight-derived, closed-form convex Chernoff/MGF objective $\mathcal{J}_{\text{MGF}}(W, B)$ (which depends strictly on `fc2_w` and the weight-derived metric $M$, with zero inputs or network evaluations) and compare its exact 9D MVN 10-class accuracy against Naive Averaging and Pooled LDA across all 4 covariance worlds and across temperature regimes $\beta \in \{0.35, 0.5, 1.0\}$.

```python
# WHY: Optimize the closed-form weight-only convex Chernoff/MGF objective J_MGF(W, B) and compare its exact 9D MVN 10-class accuracy and cross-world robustness against Naive Averaging and Pooled LDA.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, fc2_wc @ u1, rcond=None)
    return -coef[0]

# Base Sigma_0 = 2 * alpha * L * P_perp M P_perp (this is Sigma_true / beta, and mu_j = Sigma_0 @ wc_perp[j]!)
Sigma0 = {
    "I":    2.0 * get_alpha(M_I)    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha(M_half) * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha(M_cs)   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha(M_fc1)  * L * (P_perp @ M_fc1  @ P_perp),
}

# Orthonormal basis Q (128 x 19) for span(wc_perp) — recall optimal W lies strictly in span(wc_perp)!
Uq, Sq, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T  # (128, 19), orthonormal cols

def solve_mgf_weight_only(Sig0, beta=1.0, l2_reg=1e-6):
    """
    Minimize purely weight-derived convex Chernoff/MGF objective:
      J(W, B) = (1/20) sum_j log sum_k exp( (W_k - W_c)^T mu_j + (B_k - B_c) + 0.5 * (W_k - W_c)^T Sigma (W_k - W_c) )
    where mu_j = Sig0 @ wc_perp[j] and Sigma = beta * Sig0.
    Parameterized in the 19-dim basis Q of span(wc_perp): W = A @ Q^T, A in R^{10x19}, B in R^{10}.
    """
    # Reduce Sig0 and mu to 19-dim coordinates:
    # W_k = Q @ a_k => W_k^T mu_j = a_k^T (Q^T Sig0 wc_perp[j])
    # W_k^T Sigma W_l = a_k^T (beta * Q^T Sig0 Q) a_l
    Sig_q = Q.T @ Sig0 @ Q  # (19, 19)
    Sig_q = 0.5 * (Sig_q + Sig_q.T)
    wc_q = wc_perp @ Q  # (20, 19)
    mu_q = wc_q @ Sig_q  # (20, 19)
    Sig_noise = beta * Sig_q  # (19, 19)

    def obj_and_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        # Center A and B for gauge invariance (zero sum over 10 classes)
        # Mean logits: M[j, k] = mu_q[j] . A[k] + B[k]
        M_mat = mu_q @ A.T + B[None, :]  # (20, 10)
        # Quadratic matrix G[k, l] = A[k]^T Sig_noise A[l]
        AS = A @ Sig_noise  # (10, 19)
        G = AS @ A.T  # (10, 10)
        dg = np.diag(G)
        V = dg[:, None] + dg[None, :] - 2.0 * G  # (10, 10), V[c, k] = (A_k - A_c)^T Sig_noise (A_k - A_c)

        # Exponent E[j, k] = (M[j, k] - M[j, c_j]) + 0.5 * V[c_j, k]
        c_idx = breed_to_class  # (20,)
        E = M_mat - M_mat[np.arange(20), c_idx][:, None] + 0.5 * V[c_idx, :]  # (20, 10)
        lse = logsumexp(E, axis=1)  # (20,)
        loss = np.mean(lse) + 0.5 * l2_reg * np.sum(A**2)

        # Softmax weights P[j, k] = exp(E[j, k] - lse[j])
        P = np.exp(E - lse[:, None]) / 20.0  # (20, 10)

        # Gradient wrt M_mat: +P[j, k] for k, and -sum_k P[j, k] = -1/20 for k=c_j
        dM = P.copy()
        dM[np.arange(20), c_idx] -= 1.0 / 20.0  # (20, 10)
        gB = dM.sum(axis=0)  # (10,)
        gA = dM.T @ mu_q + l2_reg * A  # (10, 19)

        # Gradient wrt V[c, k]: sum_{j: c_j = c} 0.5 * P[j, k]
        # Let Wv[c, k] = sum_{j: c_j = c} P[j, k] (10, 10)
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, P)
        # Note d(0.5 * V[c, k])/dA_k = Sig_noise (A_k - A_c), d/dA_c = -Sig_noise (A_k - A_c)
        # Wait: let sym W_sym = 0.5*(Wv + Wv.T); check:
        # sum_{c, k} 0.5 * Wv[c, k] * (A_k - A_c)^T Sig_noise (A_k - A_c)
        # = sum_{c, k} 0.5 * W_sym[c, k] * (A_k - A_c)^T Sig_noise (A_k - A_c)
        # Gradient wrt A_k: sum_c (Wv[c, k] + Wv[k, c]) * Sig_noise (A_k - A_c)
        W_sym = Wv + Wv.T  # (10, 10)
        row_sum = W_sym.sum(axis=1)  # (10,)
        # sum_c W_sym[k, c] (A_k - A_c) = row_sum[k]*A_k - (W_sym @ A)[k]
        gA += (row_sum[:, None] * A - W_sym @ A) @ Sig_noise

        return loss, np.concatenate([gA.ravel(), gB])

    # Init from Pooled LDA scaled by 0.5/beta
    A0 = (0.5 / beta) * (S_perp @ Q)
    B0 = -0.25 / beta * np.einsum('ij,jk,ik->i', S_perp, Sig0, S_perp)
    x0 = np.concatenate([A0.ravel(), B0])
    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 1000})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    # Scale by 2*beta so W_opt has comparable scale to S_perp (doesn't affect argmax!)
    W_opt = (2.0 * beta) * (A_opt @ Q.T)
    B_opt = (2.0 * beta) * B_opt
    return W_opt, B_opt, res.fun, res.success

def exact_10class_acc(W_p, B, Sig0_w, beta_w):
    # mu_j = Sig0_w @ wc_perp[j], Sigma_w = beta_w * Sig0_w
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=25000, abseps=3e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs), accs

def build_lda(Sig0_d, beta_d):
    gamma = 0.1 / beta_d
    K = np.eye(10) / gamma + D_perp @ Sig0_d @ D_perp.T
    W_p = S_perp - (S_perp @ Sig0_d @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_d, W_p)
    return W_p, B_th

# Solve MGF for several (metric, beta) pairs
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

cands = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Bias-corr avg (CS)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma0["CS"], S_perp)),
]
for m in ["half", "CS"]:
    for b in [0.5, 1.0]:
        W_l, B_l = build_lda(Sigma0[m], b)
        cands.append((f"LDA({m:4s}, beta={b:.1f})", W_l, B_l))
for m in ["I", "half", "CS", "FC1"]:
    for b in [0.35, 0.5, 1.0]:
        if m in ["half", "CS"] or b == 0.5:
            W_m, B_m, fval, ok = solve_mgf_weight_only(Sigma0[m], beta=b)
            cands.append((f"MGF({m:4s}, beta={b:.2f})", W_m, B_m))

# Evaluate across 6 test worlds: (I, half, CS, FC1) at beta=1.0 AND (CS, half) at beta=0.5!
test_worlds = [
    ("I,b=1",    Sigma0["I"],    1.0),
    ("CS,b=1",   Sigma0["CS"],   1.0),
    ("FC1,b=1",  Sigma0["FC1"],  1.0),
    ("I,b=.5",   Sigma0["I"],    0.5),
    ("CS,b=.5",  Sigma0["CS"],   0.5),
    ("FC1,b=.5", Sigma0["FC1"],  0.5),
    ("CS,b=.35", Sigma0["CS"],   0.35),
]
print(f"{'Design':24s} | " + " | ".join(f"{wn:8s}" for wn, _, _ in test_worlds) + " | AVG")
print("-" * 105)
for dname, W_p, B in cands:
    vals = [exact_10class_acc(W_p, B, S0, bw)[0] for _, S0, bw in test_worlds]
    print(f"{dname:24s} | " + " | ".join(f"{v:7.2f}%" for v in vals) + f" | {np.mean(vals):6.2f}%")
```

**Test harness** (ran the program)

~~~~text
Design                   | I,b=1    | CS,b=1   | FC1,b=1  | I,b=.5   | CS,b=.5  | FC1,b=.5 | CS,b=.35 | AVG
---------------------------------------------------------------------------------------------------------
Naive avg (actual bias)  |   62.20% |   48.45% |   47.60% |   78.19% |   60.25% |   59.07% |   65.50% |  60.18%
Bias-corr avg (CS)       |   64.14% |   51.06% |   50.23% |   81.92% |   66.24% |   65.11% |   73.71% |  64.63%
LDA(half, beta=0.5)      |   64.21% |   51.38% |   50.53% |   83.36% |   67.87% |   66.66% |   76.21% |  65.75%
LDA(half, beta=1.0)      |   64.86% |   51.57% |   50.70% |   83.48% |   67.62% |   66.41% |   75.63% |  65.75%
LDA(CS  , beta=0.5)      |   64.08% |   51.31% |   50.46% |   83.17% |   67.84% |   66.63% |   76.23% |  65.67%
LDA(CS  , beta=1.0)      |   64.77% |   51.53% |   50.67% |   83.34% |   67.60% |   66.40% |   75.65% |  65.71%
MGF(I   , beta=0.50)     |   64.99% |   51.37% |   50.48% |   83.80% |   67.32% |   66.08% |   75.34% |  65.63%
MGF(half, beta=0.35)     |   64.69% |   51.56% |   50.69% |   83.79% |   68.22% |   67.00% |   76.72% |  66.10%
MGF(half, beta=0.50)     |   64.93% |   51.53% |   50.65% |   83.77% |   67.80% |   66.58% |   76.04% |  65.90%
MGF(half, beta=1.00)     |   64.82% |   51.21% |   50.33% |   83.16% |   66.74% |   65.52% |   74.52% |  65.19%
MGF(CS  , beta=0.35)     |   64.61% |   51.54% |   50.67% |   83.63% |   68.22% |   67.00% |   76.73% |  66.06%
MGF(CS  , beta=0.50)     |   64.87% |   51.52% |   50.64% |   83.64% |   67.81% |   66.58% |   76.06% |  65.87%
MGF(CS  , beta=1.00)     |   64.78% |   51.22% |   50.35% |   83.09% |   66.78% |   65.57% |   74.58% |  65.20%
MGF(FC1 , beta=0.50)     |   64.86% |   51.52% |   50.64% |   83.62% |   67.81% |   66.58% |   76.06% |  65.87%

[passes left 48 of 50; replies left 73 of 90; tool time used 672 s of 3600 s]
~~~~

### Step 18: Gemini 4 Neon

I will inspect the structure of `resid_u1` (testing Hypotheses H1/H2: whether `resid_u1` aligns with weight-derived mean directions or `fc2_bc`, and evaluating `[th]` vs `[delta]` vs `[blend]` when a real per-breed shift exists), and compare the closed-form weight-only Probit optimizer, Chernoff/MGF optimizer, and Pooled LDA across metrics and temperature regimes $\beta \in \{0.2, 0.35, 0.5, 1.0\}$.

```python
# WHY: Analyze resid_u1 structure (H1/H2), compare closed-form weight-only Probit, MGF, and Pooled LDA designs across covariance worlds and beta regimes, and inspect how their 10x20 mixing weights and biases differ.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha_and_resid(M, include_b=False):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = (fc2_wc @ u1) + (fc2_bc / L if include_b else 0.0)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y - pred) / np.var(y)
    return -coef[0], y - pred, r2

print("--- Check R^2 of (fc2_wc @ u1) vs (fc2_wc @ u1 + fc2_bc / L) against -alpha * q ---")
for name, M in [("I", M_I), ("half", M_half), ("CS", M_cs), ("FC1", M_fc1)]:
    a0, r0, r2_0 = get_alpha_and_resid(M, False)
    a1, r1, r2_1 = get_alpha_and_resid(M, True)
    print(f"  {name:5s}: without b: alpha={a0:.4f}, R^2={r2_0:.4f} | with b/7: alpha={a1:.4f}, R^2={r2_1:.4f}")

# Check if resid_u1 correlates with wc_perp @ v for Pass 1+2 h_mean, fc1_b, -w_mean!
a_cs, resid_cs, _ = get_alpha_and_resid(M_cs, True)
d1 = np.load("/work/pass_1.npz")["source__fc1"][[5,6,7,8,9,10,12,14,15]]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_comb = np.vstack([d1, d2])
h_comb_m = h_comb.mean(axis=0)
h_comb_p = P_perp @ h_comb_m
h_comb_p /= np.linalg.norm(h_comb_p)
for vname, v in [
    ("fc1_b_perp", P_perp @ fc1_b),
    ("fc1_row_norms_perp", P_perp @ np.linalg.norm(fc1_w, axis=1)),
    ("-w_mean_perp", P_perp @ (-fc2_w.mean(axis=0))),
    ("Pass1+2 h_mean_perp", h_comb_p),
]:
    v = v / np.linalg.norm(v)
    print(f"  corr(resid_cs, wc_perp @ {vname:20s}) = {np.corrcoef(resid_cs, wc_perp @ v)[0,1]:+.4f}")

# Check whether resid_cs lies in span of U1[:8] (signal) vs U1[8:]!
# Specifically, regress resid_cs on wc_perp @ U1[:, k] for k=0..7
print("  Top correlations of resid_cs with top 8 fc1 SVs (wc_perp @ U1[:, k]):")
cs_corrs = [round(float(np.corrcoef(resid_cs, wc_perp @ U1[:, k])[0,1]), 3) for k in range(8)]
print("   ", cs_corrs)

# 2. Build Sigma0 models (using include_b=True alpha)
Sigma0 = {
    "I":    2.0 * get_alpha_and_resid(M_I, True)[0]    * L * (P_perp @ M_I    @ P_perp),
    "half": 2.0 * get_alpha_and_resid(M_half, True)[0] * L * (P_perp @ M_half @ P_perp),
    "CS":   2.0 * get_alpha_and_resid(M_cs, True)[0]   * L * (P_perp @ M_cs   @ P_perp),
    "FC1":  2.0 * get_alpha_and_resid(M_fc1, True)[0]  * L * (P_perp @ M_fc1  @ P_perp),
}

# Orthonormal basis Q for span(wc_perp) (dim 19)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def solve_mgf(Sig0, beta=0.35, l2_reg=1e-6):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q

    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = dg[:, None] + dg[None, :] - 2.0 * G
        c_idx = breed_to_class
        E = M_mat - M_mat[np.arange(20), c_idx][:, None] + 0.5 * V[c_idx, :]
        lse = logsumexp(E, axis=1)
        loss = np.mean(lse) + 0.5 * l2_reg * np.sum(A**2)
        P = np.exp(E - lse[:, None]) / 20.0
        dM = P.copy()
        dM[np.arange(20), c_idx] -= 1.0 / 20.0
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + l2_reg * A
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, P)
        W_sym = Wv + Wv.T
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])

    A0 = (0.5 / beta) * (S_perp @ Q)
    B0 = -0.25 / beta * np.einsum('ij,jk,ik->i', S_perp, Sig0, S_perp)
    res = minimize(obj_grad, np.concatenate([A0.ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 1000})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    # Normalize scale so mean row norm of W matches mean row norm of S_perp (clean, interpretable!)
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

def solve_probit_ub(Sig0, beta=0.5, l2_reg=1e-5):
    """
    Minimize purely weight-derived closed-form pairwise Gaussian error union bound:
      J_probit(W, B) = (1/20) sum_{j=0}^{19} sum_{k != c(j)} Phi( -(M[j, c] - M[j, k]) / sqrt(V[c, k]) )
    with small norm anchor (||A||_F - ||S_q||_F)^2 to fix scale invariance cleanly.
    """
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)

    # Precompute pair mask (20, 10) where k != c(j)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), breed_to_class] = False

    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]  # (20, 10)
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)  # (10, 10)
        c_idx = breed_to_class
        # diff_M[j, k] = M[j, k] - M[j, c_j]
        diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]  # (20, 10)
        sd = np.sqrt(V[c_idx, :])  # (20, 10)
        z = diff_M / sd  # positive when k > c (error!)
        # Phi(z) where mask is True
        phi_val = np.where(mask, ndtr(z), 0.0)
        # Anchor scale smoothly
        a_n2 = np.sum(A**2)
        scale_pen = 0.01 * (a_n2 - target_norm2)**2
        loss = np.sum(phi_val) / 20.0 + scale_pen + 0.5 * l2_reg * a_n2

        # d Phi(z) / dz = exp(-0.5 z^2) / sqrt(2*pi)
        dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
        # dL / d(diff_M[j,k]) = dphi[j,k] / sd[j,k]
        d_diffM = dphi / sd
        dM = d_diffM.copy()
        dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + l2_reg) * A

        # dL / d(V[c, k]) = sum_{j: c_j=c} dphi[j,k] * (-0.5 * diff_M[j,k] / V[c,k]^{3/2})
        dV_j = dphi * (-0.5 * z / V[c_idx, :])  # (20, 10)
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, dV_j)
        W_sym = 2.0 * (Wv + Wv.T)  # factor 2 since dV[c,k]/dA_k = 2*Sig*(A_k - A_c)
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])

    # Init from MGF(beta)
    W0, B0 = solve_mgf(Sig0, beta=max(beta, 0.3))
    A0 = W0 @ Q
    res = minimize(obj_grad, np.concatenate([A0.ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19)
    B_opt = res.x[190:200]
    A_opt -= A_opt.mean(axis=0, keepdims=True)
    B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

def exact_10class_acc(W_p, B, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=4e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs)

def build_lda(Sig0_d, beta_d):
    gamma = 0.1 / beta_d
    K = np.eye(10) / gamma + D_perp @ Sig0_d @ D_perp.T
    W_p = S_perp - (S_perp @ Sig0_d @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_th = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_d, W_p)
    return W_p, B_th

# Compare LDA, MGF, Probit!
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

cands = [
    ("Naive avg",          S_perp, b_enc_avg),
    ("LDA(CS, b=0.5)",     *build_lda(Sigma0["CS"], 0.5)),
    ("MGF(half, b=0.25)",  *solve_mgf(Sigma0["half"], 0.25)),
    ("MGF(CS,   b=0.25)",  *solve_mgf(Sigma0["CS"],   0.25)),
    ("MGF(CS,   b=0.35)",  *solve_mgf(Sigma0["CS"],   0.35)),
    ("Probit(half, b=0.5)",*solve_probit_ub(Sigma0["half"], 0.5)),
    ("Probit(CS,   b=0.5)",*solve_probit_ub(Sigma0["CS"],   0.5)),
    ("Probit(CS,  b=0.35)",*solve_probit_ub(Sigma0["CS"],   0.35)),
    ("Probit(CS,  b=1.0)", *solve_probit_ub(Sigma0["CS"],   1.0)),
]

test_worlds = [
    ("I,b=1",    Sigma0["I"],   1.0),
    ("CS,b=1",   Sigma0["CS"],  1.0),
    ("CS,b=.5",  Sigma0["CS"],  0.5),
    ("FC1,b=.5", Sigma0["FC1"], 0.5),
    ("CS,b=.35", Sigma0["CS"],  0.35),
    ("CS,b=.20", Sigma0["CS"],  0.20),
]
print("\n--- EXACT 9D MVN ACCURACY (%): Naive vs LDA vs MGF vs Probit ---")
print(f"{'Design':22s} | " + " | ".join(f"{wn:8s}" for wn, _, _ in test_worlds) + " | AVG")
print("-" * 92)
cand_dict = {}
for dname, W_p, B in cands:
    cand_dict[dname] = (W_p, B)
    vals = [exact_10class_acc(W_p, B, S0, bw) for _, S0, bw in test_worlds]
    print(f"{dname:22s} | " + " | ".join(f"{v:7.2f}%" for v in vals) + f" | {np.mean(vals):6.2f}%")

# Inspect similarity between LDA, MGF, and Probit weight matrices & biases!
print("\n--- Pairwise cosine similarity of W_p and B between LDA, MGF, Probit ---")
keys = ["LDA(CS, b=0.5)", "MGF(CS,   b=0.35)", "Probit(CS,   b=0.5)", "Probit(CS,  b=0.35)"]
for i in range(len(keys)):
    for j in range(i+1, len(keys)):
        W1, B1 = cand_dict[keys[i]]
        W2, B2 = cand_dict[keys[j]]
        cw = np.sum(W1 * W2) / (np.linalg.norm(W1) * np.linalg.norm(W2))
        cb = np.sum(B1 * B2) / (np.linalg.norm(B1) * np.linalg.norm(B2))
        print(f"  {keys[i]:20s} vs {keys[j]:20s}: cos(W)={cw:.4f}, cos(B)={cb:.4f}")

# Print the 10 biases B/L (in u1 units!) for each design vs Naive S.u1!
print("\n--- Class biases B/L (in u1 units, zero-mean) ---")
s_u1 = np.array([0.5*(fc2_wc[a]@u1 + fc2_wc[b]@u1) for a, b in pairs])
print("  Class:        " + " ".join(f"   C{c}  " for c in range(10)))
print("  Naive S.u1:   " + " ".join(f"{v:+7.4f}" for v in s_u1))
for k in keys:
    W_k, B_k = cand_dict[k]
    b_u1 = B_k / L
    b_u1 = b_u1 - b_u1.mean()
    print(f"  {k[:13]:13s} " + " ".join(f"{v:+7.4f}" for v in b_u1))
```

**Test harness** (ran the program)

~~~~text
--- Check R^2 of (fc2_wc @ u1) vs (fc2_wc @ u1 + fc2_bc / L) against -alpha * q ---
  I    : without b: alpha=0.6401, R^2=0.8166 | with b/7: alpha=0.6553, R^2=0.8344
  half : without b: alpha=0.2712, R^2=0.8375 | with b/7: alpha=0.2770, R^2=0.8514
  CS   : without b: alpha=0.4035, R^2=0.8183 | with b/7: alpha=0.4116, R^2=0.8299
  FC1  : without b: alpha=0.1048, R^2=0.8148 | with b/7: alpha=0.1069, R^2=0.8261
  corr(resid_cs, wc_perp @ fc1_b_perp          ) = -0.1205
  corr(resid_cs, wc_perp @ fc1_row_norms_perp  ) = +0.7012
  corr(resid_cs, wc_perp @ -w_mean_perp        ) = +0.5333
  corr(resid_cs, wc_perp @ Pass1+2 h_mean_perp ) = -0.0246
  Top correlations of resid_cs with top 8 fc1 SVs (wc_perp @ U1[:, k]):
    [0.035, -0.195, 0.526, -0.391, 0.195, 0.008, 0.057, -0.374]

--- EXACT 9D MVN ACCURACY (%): Naive vs LDA vs MGF vs Probit ---
Design                 | I,b=1    | CS,b=1   | CS,b=.5  | FC1,b=.5 | CS,b=.35 | CS,b=.20 | AVG
--------------------------------------------------------------------------------------------
Naive avg              |   62.86% |   48.89% |   60.76% |   59.57% |   66.03% |   72.39% |  61.75%
LDA(CS, b=0.5)         |   64.71% |   51.73% |   68.32% |   67.10% |   76.69% |   87.50% |  69.34%
MGF(half, b=0.25)      |   64.85% |   51.90% |   68.92% |   67.72% |   77.62% |   88.79% |  69.96%
MGF(CS,   b=0.25)      |   64.74% |   51.86% |   68.92% |   67.72% |   77.65% |   88.91% |  69.96%
MGF(CS,   b=0.35)      |   65.26% |   51.99% |   68.72% |   67.50% |   77.22% |   88.18% |  69.81%
Probit(half, b=0.5)    |   65.34% |   52.14% |   68.92% |   67.72% |   77.41% |   88.27% |  69.97%
Probit(CS,   b=0.5)    |   65.11% |   52.07% |   68.91% |   67.72% |   77.47% |   88.49% |  69.96%
Probit(CS,  b=0.35)    |   64.77% |   51.98% |   69.09% |   67.91% |   77.84% |   89.10% |  70.12%
Probit(CS,  b=1.0)     |   65.32% |   51.98% |   68.29% |   67.09% |   76.49% |   87.06% |  69.37%

--- Pairwise cosine similarity of W_p and B between LDA, MGF, Probit ---
  LDA(CS, b=0.5)       vs MGF(CS,   b=0.35)   : cos(W)=0.9931, cos(B)=0.3708
  LDA(CS, b=0.5)       vs Probit(CS,   b=0.5) : cos(W)=0.9872, cos(B)=0.3698
  LDA(CS, b=0.5)       vs Probit(CS,  b=0.35) : cos(W)=0.9868, cos(B)=0.3704
  MGF(CS,   b=0.35)    vs Probit(CS,   b=0.5) : cos(W)=0.9963, cos(B)=0.9895
  MGF(CS,   b=0.35)    vs Probit(CS,  b=0.35) : cos(W)=0.9952, cos(B)=0.9875
  Probit(CS,   b=0.5)  vs Probit(CS,  b=0.35) : cos(W)=0.9985, cos(B)=0.9996

--- Class biases B/L (in u1 units, zero-mean) ---
  Class:           C0      C1      C2      C3      C4      C5      C6      C7      C8      C9  
  Naive S.u1:   -0.0313 +0.0287 -0.1440 -0.1172 -0.0054 +0.1294 -0.0709 +0.1903 +0.0904 -0.0701
  LDA(CS, b=0.5 -0.0332 +0.0514 -0.0778 +0.0476 +0.0624 +0.0510 -0.0130 +0.0452 +0.0105 -0.1440
  MGF(CS,   b=0 -0.0318 +0.0643 -0.0634 +0.0518 +0.0750 +0.0570 -0.0514 +0.0480 +0.0279 -0.1774
  Probit(CS,    -0.0431 +0.0750 -0.0990 +0.0569 +0.0842 +0.0734 -0.0718 +0.0725 +0.0369 -0.1848
  Pr
... [170 more characters in messages.jsonl]
~~~~

### Step 19: Gemini 4 Neon

I will investigate the cause of `resid_u1` (checking why `corr(resid_cs, wc_perp @ fc1_row_norms_perp) = +0.7012`, comparing `fc1_row_norms`, `fc1_b`, `-w_mean`, and Pass 1+2 `h_mean`), check whether a refined mean direction $u_{\text{real}}$ raises $R^2$ above 0.90, and run a sensitivity comparison of `[th]` vs `[delta]` vs `[blend]` under all three hypotheses (H1: real per-breed calibration, H2: shifted mean direction $u_{\text{real}} \ne u_1$, H3: pure noise).

```python
# WHY: Diagnose the physical origin of resid_u1 (checking correlation with fc1_row_norms, fc1_b, -w_mean, and Pass 1+2 h_mean) and evaluate [th] vs [delta] vs [blend] under H1/H2/H3.
import numpy as np
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_half = U1 @ np.diag(S1) @ U1.T

# 1. Inspect correlations across the 128 fc1 units!
d1 = np.load("/work/pass_1.npz")["source__fc1"][[5,6,7,8,9,10,12,14,15]]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_all = np.vstack([d1, d2])  # (25, 128)
h_m = h_all.mean(axis=0)
h_act = (h_all > 0).mean(axis=0)
h_std = h_all.std(axis=0)

r_fc1 = np.linalg.norm(fc1_w, axis=1)
c_fc2 = np.linalg.norm(fc2_wc, axis=0)
wm = -fc2_w.mean(axis=0)
r_perp = P_perp @ r_fc1
r_perp_u = r_perp / np.linalg.norm(r_perp)

print("--- Across 128 fc1 units: correlations ---")
for name, vec in [("h_mean (25 probes)", h_m), ("h_act  (25 probes)", h_act), ("h_std  (25 probes)", h_std), ("fc1_b", fc1_b), ("fc2_col_norm", c_fc2), ("-w_mean", wm)]:
    print(f"  corr(fc1_row_norm, {name:20s}) = {np.corrcoef(r_fc1, vec)[0,1]:+.4f} | corr(-w_mean, ...) = {np.corrcoef(wm, vec)[0,1]:+.4f}")

# Check why corr(resid_cs, wc_perp @ r_perp) = +0.7012!
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_u1 = fc2_wc @ u1 + fc2_bc / L
A = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
resid_cs = y_u1 - A @ c_fit

# Fit y_u1 ~ -alpha * q_cs + kappa * (wc_perp @ r_perp_u) + c
A2 = np.column_stack([q_cs, wc_perp @ r_perp_u, np.ones(20)])
c2, _, _, _ = np.linalg.lstsq(A2, y_u1, rcond=None)
r2_1 = 1 - np.var(resid_cs)/np.var(y_u1)
r2_2 = 1 - np.var(y_u1 - A2 @ c2)/np.var(y_u1)
print(f"\nFit y_u1 with q_cs alone:                R^2 = {r2_1:.4f}, alpha = {-c_fit[0]:.4f}")
print(f"Fit y_u1 with q_cs + (wc_perp @ r_perp): R^2 = {r2_2:.4f}, alpha = {-c2[0]:.4f}, kappa = {c2[1]:+.4f}")

# Wait: what is u_eff = u1 - kappa * r_perp_u? Check its min/max entries and cos with h_m!
u_eff = u1 - c2[1] * r_perp_u
u_eff /= np.linalg.norm(u_eff)
print(f"u_eff = norm(u1 - kappa*r_perp): min={u_eff.min():+.4f}, max={u_eff.max():+.4f}, frac<0={(u_eff<0).mean():.3f}, cos(u_eff, u1)={u_eff@u1:+.4f}, cos(u_eff, h_m)={u_eff@(h_m/np.linalg.norm(h_m)):+.4f}")

# WAIT A SECOND! Check if wc_perp @ r_perp_u correlates with ||wc_perp||^2 or with breed species/difficulty!
print("\nCheck wc_perp @ r_perp_u vs resid_cs per breed:")
x_rp = wc_perp @ r_perp_u
for i in np.argsort(resid_cs):
    print(f"  {i:2d} {breeds[i]:26s}: resid_cs={resid_cs[i]:+.4f}, wc@r_perp={x_rp[i]:+.4f}, q_cs={q_cs[i]:.3f}, fc2_bc={fc2_bc[i]:+.4f}")

# ALSO check: what is the relationship between fc1_row_norms and the top 8 SVs of fc1_w?
# Does a unit with large fc1_row_norm have MORE projection on U1[:8]?
u1_top8_energy = np.sum(U1[:, :8]**2, axis=1)  # (128,)
print(f"\ncorr(fc1_row_norm, unit energy in top 8 SVs of fc1_w) = {np.corrcoef(r_fc1, u1_top8_energy)[0,1]:+.4f}")
print(f"corr(h_m,          unit energy in top 8 SVs of fc1_w) = {np.corrcoef(h_m, u1_top8_energy)[0,1]:+.4f}")
print(f"corr(h_act,        unit energy in top 8 SVs of fc1_w) = {np.corrcoef(h_act, u1_top8_energy)[0,1]:+.4f}")

# WAIT A SECOND!! Check weighted M_cs where each coordinate j is weighted by diag(fc1_row_norm)^p!
# Wait: WHY would wc_perp @ r_perp correlate +0.70 with resid_cs?
# Check corr(wc_perp @ r_perp, q_cs) and corr(wc_perp @ r_perp, q_I)!
print(f"corr(wc_perp @ r_perp, q_cs) = {np.corrcoef(x_rp, q_cs)[0,1]:+.4f}")
print(f"corr(wc_perp @ r_perp, ||wc_perp||^2) = {np.corrcoef(x_rp, np.sum(wc_perp**2,1))[0,1]:+.4f}")
print(f"corr(wc_perp @ r_perp, fc2_wc @ u1) = {np.corrcoef(x_rp, fc2_wc @ u1)[0,1]:+.4f}")

# Check if r_perp aligns with U1[:, 2] or any top SV of fc1_w!
print("r_perp_u projections on top 10 left-SVs of fc1_w:", np.round(r_perp_u @ U1[:, :10], 3))
print("Energy of r_perp_u in top 8 SVs of fc1_w:", round(float(np.sum((r_perp_u @ U1[:, :8])**2)), 4))

# 2. Check how much [th] vs [delta] vs [blend] differ under BOTH H2 (u_real != u1) AND H3 (pure noise)!
# Under H2: suppose true h_bar = L * u_real where u_real = norm(u1 - kappa * r_perp_u) (or any eps_perp causing resid_cs!)
# Under H3: suppose true h_bar = L * u1 and resid_cs is pure noise in fc2_w.
# Let's check using exact 9D MVN accuracy at CS, b=0.35 and CS, b=0.5!
alpha_cs = -c_fit[0]
Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)

# Build Probit(CS, b=0.35) and LDA(CS, b=0.5)
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), breed_to_class] = False
    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
        c_idx = breed_to_class
        diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
        sd = np.sqrt(V[c_idx, :])
        z = diff_M / sd
        phi_val = np.where(mask, ndtr(z), 0.0)
        a_n2 = np.sum(A**2)
        loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
        dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
        d_diffM = dphi / sd
        dM = d_diffM.copy()
        dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
        dV_j = dphi * (-0.5 * z / V[c_idx, :])
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, dV_j)
        W_sym = 2.0 * (Wv + Wv.T)
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])
    # Init from LDA
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W0 = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B0 = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W0)
    B0 -= B0.mean()
    res = minimize(obj_grad, np.concatenate([(W0@Q).ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

W_pr, B_pr = solve_probit(Sig0_cs, beta=0.4)
avg_resid_pair = np.array([0.5*(resid_cs[a] + resid_cs[b]) for a, b in pairs])  # in u1 units!
avg_resid_pair -= avg_resid_pair.mean()

# Evaluate rho in [0.0 (pure th), 0.25, 0.5, 0.75, 1.0 (full delta)] under:
#   - World H3 (zero real residual: true bias shift = 0)
#   - World H1/H2 (real residual = L * avg_resid_pair: true class means shifted so optimal bias adds L * avg_resid_pair!)
#   Wait: check H2 specifically! If h_bar = L * (u1 + eps_perp) where wc_perp @ eps_perp = -resid_cs,
#   then ANY linear layer W_p + c_m u1 gets extra mean logit L * (W_p @ eps_perp) + L * c_m!
#   Solve minimum-norm eps_perp in span(wc_perp) such that wc_perp @ eps_perp = -resid_cs!
eps_perp = np.linalg.lstsq(wc_perp, -resid_cs, rcond=None)[0]
print(f"\n||eps_perp|| to explain 100% of resid_cs via H2: {np.linalg.norm(eps_perp):.4f} (angle from u1 = {np.degrees(np.arctan(np.linalg.norm(eps_perp))):.1f} deg)")
shift_H2 = L * (W_pr @ eps_perp)  # spurious shift that [th] suffers under H2!
shift_H2 -= shift_H2.mean()
print("Spurious logit shift under H2 if using [th]:", np.round(shift_H2, 3))
print("L * avg_resid_pair (delta correction):      ", np.round(L * avg_resid_pair, 3))
print("Sum (residual error of [delta] under H2):   ", np.round(shift_H2 + L * avg_resid_pair, 3))

def eval_acc_with_bias_err(W_p, B_eff, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B_eff[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=4e-3, rng=np.random.default_rng(0))
        accs.append(float(p))
    return 100.0 * np.mean(accs)

print("\n--- [th] (rho=0) vs [blend] vs [delta] (rho=1) under H3 (resid=noise) vs H2 (resid=shifted h_bar) at CS, b=0.4 ---")
for rho in [0.0, 0.25, 0.5, 0.75, 1.0]:
    B_cand = B_pr + rho * (L * avg_resid_pair)
    acc_H3 = eval_acc_with_bias_err(W_pr, B_cand, Sig0_cs, 0.4)
    acc_H2 = eval_acc_with_bias_err(W_pr, B_cand + shift_H2, Sig0_cs, 0.4)
    # Also check H2 with 50% real / 50% noise:
    acc_mix = eval_acc_with_bias_err(W_pr, B_cand + 0.5 * shift_H2, Sig0_cs, 0.4)
    print(f"  rho={rho:.2f}: H3 (noise)={acc_H3:6.2f}% | H2 (shifted h_bar)={acc_H2:6.2f}% | 50/50={acc_mix:6.2f}% | worst={min(acc_H3, acc_H2):6.2f}%")
```

**Test harness** (ran the program)

~~~~text
--- Across 128 fc1 units: correlations ---
  corr(fc1_row_norm, h_mean (25 probes)  ) = +0.3089 | corr(-w_mean, ...) = -0.0363
  corr(fc1_row_norm, h_act  (25 probes)  ) = +0.2214 | corr(-w_mean, ...) = -0.0087
  corr(fc1_row_norm, h_std  (25 probes)  ) = +0.4174 | corr(-w_mean, ...) = +0.0699
  corr(fc1_row_norm, fc1_b               ) = +0.1371 | corr(-w_mean, ...) = +0.0361
  corr(fc1_row_norm, fc2_col_norm        ) = +0.7870 | corr(-w_mean, ...) = +0.3350
  corr(fc1_row_norm, -w_mean             ) = +0.2581 | corr(-w_mean, ...) = +1.0000

Fit y_u1 with q_cs alone:                R^2 = 0.8299, alpha = 0.4116
Fit y_u1 with q_cs + (wc_perp @ r_perp): R^2 = 0.9153, alpha = 0.3922, kappa = +0.4960
u_eff = norm(u1 - kappa*r_perp): min=-0.0050, max=+0.2065, frac<0=0.016, cos(u_eff, u1)=+0.8959, cos(u_eff, h_m)=+0.5403

Check wc_perp @ r_perp_u vs resid_cs per breed:
   5 Russian Blue              : resid_cs=-0.0694, wc@r_perp=-0.0438, q_cs=0.837, fc2_bc=+0.1113
  11 Keeshond                  : resid_cs=-0.0686, wc@r_perp=-0.0582, q_cs=0.744, fc2_bc=-0.0218
  14 Newfoundland              : resid_cs=-0.0607, wc@r_perp=-0.0389, q_cs=0.962, fc2_bc=-0.1022
  16 Pug                       : resid_cs=-0.0528, wc@r_perp=-0.1326, q_cs=0.778, fc2_bc=-0.0897
   6 American Bulldog          : resid_cs=-0.0424, wc@r_perp=-0.0078, q_cs=0.675, fc2_bc=+0.0167
   8 Boxer                     : resid_cs=-0.0364, wc@r_perp=-0.0066, q_cs=0.628, fc2_bc=+0.0716
   3 Egyptian Mau              : resid_cs=-0.0294, wc@r_perp=-0.1091, q_cs=0.916, fc2_bc=-0.0447
  10 Japanese Chin             : resid_cs=-0.0292, wc@r_perp=+0.0619, q_cs=0.729, fc2_bc=-0.0444
   1 Birman                    : resid_cs=-0.0274, wc@r_perp=+0.0195, q_cs=1.209, fc2_bc=-0.0538
   2 Bombay                    : resid_cs=+0.0014, wc@r_perp=-0.0279, q_cs=1.319, fc2_bc=+0.0142
  19 Yorkshire Terrier         : resid_cs=+0.0020, wc@r_perp=-0.0932, q_cs=0.666, fc2_bc=+0.0717
  18 Staffordshire Bull Terrier: resid_cs=+0.0101, wc@r_perp=+0.0115, q_cs=0.402, fc2_bc=+0.0553
  13 Miniature Pinscher        : resid_cs=+0.0153, wc@r_perp=-0.0382, q_cs=0.853, fc2_bc=+0.0015
   0 Abyssinian                : resid_cs=+0.0216, wc@r_perp=+0.0212, q_cs=0.869, fc2_bc=+0.0815
   7 American Pit Bull Terrier : resid_cs=+0.0282, wc@r_perp=+0.0622, q_cs=0.382, fc2_bc=+0.0894
  17 Samoyed                   : resid_cs=+0.0328, wc@r_perp=+0.0313, q_cs=1.399, fc2_bc=+0.0357
  12 Leonberger                : resid_cs=+0.0441, wc@r_perp=+0.0041, q_cs=1.064, fc2_bc=-0.0626
  15 Pomeranian                : resid_cs=+0.0775, wc@r_perp=+0.1774, q_cs=0.566, fc2_bc=-0.0800
   9 Havanese                  : resid_cs=+0.0816, wc@r_perp=+0.0734, q_cs=0.650, fc2_bc=-0.0284
   4 Ragdoll                   : resid_cs=+0.1016, wc@r_perp=+0.0937, q_cs=1.003, fc2_bc=-0.0214

corr(fc1_row_norm, unit energy in top 8 SVs of fc1_w) = +0.8604
corr(h_m,          unit energy in top 8 SVs of fc1_w) = +0.2937
corr(h_act,        unit energy in top 8 SVs of fc1_w) = 
... [1401 more characters in messages.jsonl]
~~~~

### Step 20: Gemini 4 Neon

I will inspect: (1) the per-breed accuracies and predicted-class balance of Naive Averaging, Pooled LDA, MGF, and Probit via exact 9D MVN probabilities; (2) the cosine similarity of optimal Probit weights across all 4 covariance metrics (`I`, `half`, `CS`, `FC1`); and (3) which positive direction (`u1`, `u_h`, `-w_mean`) is the tightest, most discriminative-orthogonal scale meter for `||h||` on Pass 1 + Pass 2.

```python
# WHY: Check per-breed accuracies, class-prediction balance, cross-metric stability of Probit/MGF/LDA, and identify the tightest scale-meter direction u for encoding bias inside new_fc2_w.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = fc2_wc @ u1 + fc2_bc / L
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return -coef[0], y - A @ coef

Sigma0 = {}
for name, M in [("I", M_I), ("half", M_half), ("CS", M_cs), ("FC1", M_fc1)]:
    a, _ = get_alpha(M)
    Sigma0[name] = 2.0 * a * L * (P_perp @ M @ P_perp)

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), breed_to_class] = False
    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
        c_idx = breed_to_class
        diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
        sd = np.sqrt(V[c_idx, :])
        z = diff_M / sd
        phi_val = np.where(mask, ndtr(z), 0.0)
        a_n2 = np.sum(A**2)
        loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
        dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
        d_diffM = dphi / sd
        dM = d_diffM.copy()
        dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
        dV_j = dphi * (-0.5 * z / V[c_idx, :])
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, dV_j)
        W_sym = 2.0 * (Wv + Wv.T)
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W0 = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B0 = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W0); B0 -= B0.mean()
    res = minimize(obj_grad, np.concatenate([(W0@Q).ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

# 1. Cross-metric similarity of Probit(metric, b=0.4)
probit_sols = {m: solve_probit(Sigma0[m], 0.4) for m in ["I", "half", "CS", "FC1"]}
print("--- Cross-metric cosine similarity of Probit(m, b=0.4) ---")
ms = ["I", "half", "CS", "FC1"]
for i in range(4):
    for j in range(i+1, 4):
        W1, B1 = probit_sols[ms[i]]
        W2, B2 = probit_sols[ms[j]]
        cw = np.sum(W1*W2) / (np.linalg.norm(W1)*np.linalg.norm(W2))
        cb = np.sum(B1*B2) / (np.linalg.norm(B1)*np.linalg.norm(B2))
        print(f"  {ms[i]:4s} vs {ms[j]:4s}: cos(W)={cw:.4f}, cos(B)={cb:.4f}")

# 2. Per-breed exact 9D MVN accuracies in CS, b=0.4 for Naive vs LDA vs Probit(CS, 0.4)!
def per_breed_acc(W_p, B, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=3e-3, rng=np.random.default_rng(0))
        accs.append(100.0 * float(p))
    return np.array(accs)

b_enc_avg = np.array([0.5 * (L*(fc2_wc[a]@u1 + fc2_wc[b]@u1) + fc2_bc[a] + fc2_bc[b]) for a, b in pairs])
b_enc_avg -= b_enc_avg.mean()
gamma = 0.1 / 0.4
K = np.eye(10) / gamma + D_perp @ Sigma0["CS"] @ D_perp.T
W_lda = S_perp - (S_perp @ Sigma0["CS"] @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma0["CS"], W_lda); B_lda -= B_lda.mean()
W_pr, B_pr = probit_sols["CS"]

acc_naive = per_breed_acc(S_perp, b_enc_avg, Sigma0["CS"], 0.4)
acc_lda   = per_breed_acc(W_lda, B_lda, Sigma0["CS"], 0.4)
acc_pr    = per_breed_acc(W_pr, B_pr, Sigma0["CS"], 0.4)

print(f"\n--- Per-breed exact 9D MVN accuracy in CS, b=0.4 (Naive={acc_naive.mean():.2f}%, LDA={acc_lda.mean():.2f}%, Probit={acc_pr.mean():.2f}%) ---")
for c, (a, b) in enumerate(pairs):
    for j in (a, b):
        print(f"  C{c} {j:2d} {breeds[j]:26s}: Naive={acc_naive[j]:5.1f}% | LDA={acc_lda[j]:5.1f}% | Probit={acc_pr[j]:5.1f}% (gain={acc_pr[j]-acc_naive[j]:+5.1f}%)")

# 3. Check tightest scale-meter direction u on Pass 1 + Pass 2 (all 32 probes, and 25 normal probes!)
d1 = np.load("/work/pass_1.npz")["source__fc1"]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_32 = np.vstack([d1, d2])
h_25 = np.vstack([d1[[5,6,7,8,9,10,12,14,15]], d2])

r_fc1 = np.linalg.norm(fc1_w, axis=1)
wm = -fc2_w.mean(axis=0)
print("\n--- Scale-meter quality: CV = std((h.u)/||h||) / mean((h.u)/||h||) on 25 normal & 32 all probes ---")
for uname, u in [
    ("u1 = ones/sqrt(128)", u1),
    ("u_r = norm(fc1_row_norms)", r_fc1 / np.linalg.norm(r_fc1)),
    ("u_wm = norm(-w_mean)", wm / np.linalg.norm(wm)),
    ("u1_perp_top8", (u1 - U1[:,:8]@(U1[:,:8].T@u1)) / np.linalg.norm(u1 - U1[:,:8]@(U1[:,:8].T@u1))),
]:
    rat25 = (h_25 @ u) / np.linalg.norm(h_25, axis=1)
    rat32 = (h_32 @ u) / np.linalg.norm(h_32, axis=1)
    e_top8 = np.sum((u @ U1[:, :8])**2)
    e_fc2 = np.sum((u @ Q)**2)
    print(f"  {uname:26s}: CV25={rat25.std()/rat25.mean():.4f} (mean={rat25.mean():.3f}), CV32={rat32.std()/rat32.mean():.4f} | top8_fc1={e_top8:.4f}, in_span(wc_perp)={e_fc2:.4f}")

# 4. Also check L-invariance of W_pr, B_pr/L across L = 4.0, 7.0, 12.0 at fixed SNR (beta/L = 0.4/7.0)!
print("\n--- Verify L-invariance of (W_pr, B_pr/L) at fixed SNR = L/beta ---")
for L_test in [4.0, 7.0, 12.0]:
    a_test, _ = get_alpha(M_cs)
    # Wait: get_alpha used L=7 for fc2_bc/L, let's fix alpha=0.4116
    S0_t = 2.0 * 0.4116 * L_test * (P_perp @ M_cs @ P_perp)
    b_t = 0.4 * (L_test / 7.0)
    Wt, Bt = solve_probit(S0_t, beta=b_t)
    cw = np.sum(Wt*W_pr) / (np.linalg.norm(Wt)*np.linalg.norm(W_pr))
    diff_b = np.max(np.abs(Bt/L_test - B_pr/7.0))
    print(f"  L={L_test:4.1f}, beta={b_t:.3f}: cos(W, W_7)={cw:.6f}, max|B/L - B_7/7|={diff_b:.6f}")
```

**Test harness** (ran the program)

~~~~text
--- Cross-metric cosine similarity of Probit(m, b=0.4) ---
  I    vs half: cos(W)=0.9980, cos(B)=0.9944
  I    vs CS  : cos(W)=0.9961, cos(B)=0.9908
  I    vs FC1 : cos(W)=0.9955, cos(B)=0.9902
  half vs CS  : cos(W)=0.9994, cos(B)=0.9992
  half vs FC1 : cos(W)=0.9992, cos(B)=0.9990
  CS   vs FC1 : cos(W)=1.0000, cos(B)=1.0000

--- Per-breed exact 9D MVN accuracy in CS, b=0.4 (Naive=64.16%, LDA=73.65%, Probit=74.56%) ---
  C0  0 Abyssinian                : Naive= 67.5% | LDA= 77.8% | Probit= 80.5% (gain=+13.0%)
  C0  3 Egyptian Mau              : Naive= 81.3% | LDA= 86.8% | Probit= 84.1% (gain= +2.8%)
  C1  6 American Bulldog          : Naive= 26.7% | LDA= 64.0% | Probit= 63.9% (gain=+37.2%)
  C1  8 Boxer                     : Naive= 22.8% | LDA= 58.0% | Probit= 59.4% (gain=+36.6%)
  C2  2 Bombay                    : Naive= 92.1% | LDA= 94.0% | Probit= 90.6% (gain= -1.5%)
  C2  5 Russian Blue              : Naive= 61.0% | LDA= 72.8% | Probit= 80.1% (gain=+19.1%)
  C3 11 Keeshond                  : Naive= 18.9% | LDA= 65.4% | Probit= 70.4% (gain=+51.4%)
  C3 17 Samoyed                   : Naive= 45.2% | LDA= 81.8% | Probit= 78.2% (gain=+33.0%)
  C4 13 Miniature Pinscher        : Naive=  6.3% | LDA= 55.6% | Probit= 59.5% (gain=+53.2%)
  C4 16 Pug                       : Naive= 26.0% | LDA= 55.5% | Probit= 59.8% (gain=+33.8%)
  C5 15 Pomeranian                : Naive= 69.4% | LDA= 70.6% | Probit= 71.7% (gain= +2.3%)
  C5 19 Yorkshire Terrier         : Naive= 78.0% | LDA= 72.1% | Probit= 71.0% (gain= -6.9%)
  C6 12 Leonberger                : Naive= 84.3% | LDA= 71.1% | Probit= 80.6% (gain= -3.7%)
  C6 14 Newfoundland              : Naive= 78.5% | LDA= 83.5% | Probit= 82.3% (gain= +3.7%)
  C7  7 American Pit Bull Terrier : Naive= 89.1% | LDA= 63.0% | Probit= 63.7% (gain=-25.4%)
  C7 18 Staffordshire Bull Terrier: Naive= 93.2% | LDA= 65.3% | Probit= 62.9% (gain=-30.3%)
  C8  9 Havanese                  : Naive= 68.7% | LDA= 69.8% | Probit= 72.5% (gain= +3.8%)
  C8 10 Japanese Chin             : Naive= 78.4% | LDA= 81.3% | Probit= 76.5% (gain= -1.8%)
  C9  1 Birman                    : Naive= 99.3% | LDA= 94.8% | Probit= 93.5% (gain= -5.8%)
  C9  4 Ragdoll                   : Naive= 96.7% | LDA= 89.8% | Probit= 90.0% (gain= -6.6%)

--- Scale-meter quality: CV = std((h.u)/||h||) / mean((h.u)/||h||) on 25 normal & 32 all probes ---
  u1 = ones/sqrt(128)       : CV25=0.0229 (mean=0.559), CV32=0.0280 | top8_fc1=0.0366, in_span(wc_perp)=0.0000
  u_r = norm(fc1_row_norms) : CV25=0.0253 (mean=0.571), CV32=0.0323 | top8_fc1=0.0375, in_span(wc_perp)=0.0009
  u_wm = norm(-w_mean)      : CV25=0.0805 (mean=0.433), CV32=0.0784 | top8_fc1=0.0499, in_span(wc_perp)=0.0611
  u1_perp_top8              : CV25=0.0383 (mean=0.535), CV32=0.0357 | top8_fc1=0.0000, in_span(wc_perp)=0.0300

--- Verify L-invariance of (W_pr, B_pr/L) at fixed SNR = L/beta ---
  L= 4.0, beta=0.229: cos(W, W_7)=1.000000, max|B/L - B_7/7|=0.000012
  L= 7.0, beta=0.400: cos(W, W_7)=1.000000, max|B/L
... [167 more characters in messages.jsonl]
~~~~

### Step 21: Gemini 4 Neon

I will construct and save the 5 analytically derived candidate output layers (`cand_naive`, `cand_lda`, `cand_probit_th`, `cand_probit_blend`, `cand_probit_delta`) using consistent logit scaling and zero double-counting of `fc2_bc`, print a full summary of their weights/biases/norms, and prepare 16 diverse synthetic pet-like test scenes (`/work/probes3.npy`) for verification via `EXECUTE`.

```python
# WHY: Construct 5 principled analytic candidate output layers from the weights W and prepare 16 diverse synthetic scenes for diagnostic EXECUTE verification against the source network's exact merged logsumexp posterior.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128, dtype=np.float64) / np.sqrt(128.0)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

# Exact Cho-Saul ReLU covariance from fc1_w
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_tot = fc2_wc @ u1 + fc2_bc / L
A_fit = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A_fit, y_tot, rcond=None)
alpha_cs = -c_fit[0]
resid_tot = y_tot - A_fit @ c_fit
avg_resid = np.array([0.5 * (resid_tot[a] + resid_tot[b]) for a, b in pairs])
avg_resid -= avg_resid.mean()

Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)
beta_design = 0.4

# 1. Naive pair average
W_naive = np.array([0.5 * (fc2_w[a] + fc2_w[b]) for a, b in pairs], dtype=np.float64)
B_naive = np.array([0.5 * (fc2_b[a] + fc2_b[b]) for a, b in pairs], dtype=np.float64)

# 2. Pooled LDA (CS, beta=0.4)
gamma = 0.1 / beta_design
K = np.eye(10) / gamma + D_perp @ Sig0_cs @ D_perp.T
W_lda_p = S_perp - (S_perp @ Sig0_cs @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_cs, W_lda_p)
B_lda -= B_lda.mean()
# Scale ratio of W_lda_p relative to S_perp
sc_lda = np.sum(W_lda_p * S_perp) / np.sum(S_perp**2)
c_lda_blend = (B_lda / L) + 0.5 * sc_lda * avg_resid
W_lda_full = W_lda_p + np.outer(c_lda_blend, u1)
B_lda_full = np.zeros(10, dtype=np.float64)

# 3. Probit weight-only optimizer (CS, beta=0.4)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T
Sig_q = 0.5 * (Q.T @ Sig0_cs @ Q + (Q.T @ Sig0_cs @ Q).T)
wc_q = wc_perp @ Q
mu_q = wc_q @ Sig_q
Sig_noise = beta_design * Sig_q
target_norm2 = np.sum((W_lda_p @ Q)**2)
mask = np.ones((20, 10), dtype=bool)
mask[np.arange(20), breed_to_class] = False

def obj_grad(params):
    A = params[:190].reshape(10, 19)
    B = params[190:200]
    M_mat = mu_q @ A.T + B[None, :]
    AS = A @ Sig_noise
    G = AS @ A.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
    c_idx = breed_to_class
    diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
    sd = np.sqrt(V[c_idx, :])
    z = diff_M / sd
    phi_val = np.where(mask, ndtr(z), 0.0)
    a_n2 = np.sum(A**2)
    loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
    dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
    d_diffM = dphi / sd
    dM = d_diffM.copy()
    dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
    gB = dM.sum(axis=0)
    gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
    dV_j = dphi * (-0.5 * z / V[c_idx, :])
    Wv = np.zeros((10, 10))
    np.add.at(Wv, c_idx, dV_j)
    W_sym = 2.0 * (Wv + Wv.T)
    gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
    return loss, np.concatenate([gA.ravel(), gB])

res = minimize(obj_grad, np.concatenate([(W_lda_p @ Q).ravel(), B_lda]), jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 2000})
print("Probit optimization success:", res.success, "loss:", round(res.fun, 5), "grad_norm:", f"{np.linalg.norm(res.jac):.2e}")
A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(axis=0, keepdims=True)
B_opt = res.x[190:200]; B_opt -= B_opt.mean()
W_pr_p = A_opt @ Q.T
# Match logit scale cleanly to W_lda_p (projection onto W_lda_p)
sc_pr = np.sum(W_pr_p * W_lda_p) / np.sum(W_pr_p**2)
W_pr_p *= sc_pr
B_pr = B_opt * sc_pr
sc_rel = np.sum(W_pr_p * S_perp) / np.sum(S_perp**2)
print(f"Scale relative to S_perp: sc_lda={sc_lda:.4f}, sc_rel(Probit)={sc_rel:.4f}")

def save_cand(path, W10, B10):
    np.savez(path, new_fc2_w=W10.astype(np.float64), new_fc2_b=B10.astype(np.float64))

save_cand("/work/cand_naive.npz", W_naive, B_naive)
save_cand("/work/cand_lda.npz", W_lda_full, B_lda_full)
save_cand("/work/cand_probit_th.npz",    W_pr_p + np.outer(B_pr / L, u1), np.zeros(10))
save_cand("/work/cand_probit_blend.npz", W_pr_p + np.outer(B_pr / L + 0.5 * sc_rel * avg_resid, u1), np.zeros(10))
save_cand("/work/cand_probit_delta.npz", W_pr_p + np.outer(B_pr / L + 1.0 * sc_rel * avg_resid, u1), np.zeros(10))

print("\nSaved 5 candidates. Summary of row norms and u1 components:")
for name, path in [
    ("naive", "/work/cand_naive.npz"),
    ("lda(blend)", "/work/cand_lda.npz"),
    ("probit_th", "/work/cand_probit_th.npz"),
    ("probit_blend", "/work/cand_probit_blend.npz"),
    ("probit_delta", "/work/cand_probit_delta.npz"),
]:
    c = np.load(path)
    wc = c['new_fc2_w'] - c['new_fc2_w'].mean(axis=0, keepdims=True)
    print(f"  {name:14s}: ||W||_F={np.linalg.norm(wc):.3f}, u1_comp={np.round(wc@u1, 3)}")

# 4. Create 16 diverse synthetic pet-like scenes (/work/probes3.npy) covering broad visual variety
rng = np.random.default_rng(777)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def pink(rng, beta=1.5, ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, np.power(np.where(r > 0, r, 1.0), -beta), 0.0)
    out = np.zeros((ch, H, W_img), dtype=np.float32)
    for ch_i in range(ch):
        spec = amp * np.exp(1j * rng.uniform(0, 2*np.pi, size=(H, W_img)))
        im = np.fft.ifft2(spec).real
        out[ch_i] = im / (im.std() + 1e-8)
    return out

# 16 diverse synthetic pet archetypes (varied colors, spots, masks, bicolors, coats, backgrounds)
specs = [
    ("abyssinian_warm_ticked",    (0.8, 0.3, -0.4), (-0.3, -0.2, -0.1), 0.5, 0.8, "solid"),
    ("egyptian_mau_spotted",      (0.1, 0.1,  0.0), ( 0.4,  0.3,  0.2), 0.7, 1.2, "spotted"),
    ("bulldog_white_patches",     (1.3, 1.2,  1.1), (-0.4,  0.3, -0.6), 0.4, 1.5, "bicolor_brown"),
    ("boxer_fawn_blackmask",      (0.9, 0.3, -0.4), (-0.5,  0.4, -0.7), 0.35, 1.5, "darkmask"),
    ("bombay_solid_black",        (-1.6, -1.6, -1.5), (0.6, 0.5, 0.3), 0.2, 1.5, "solid"),
    ("russian_blue_gray",         (-0.3, -0.25, -0.1), (0.5, 0.4, 0.3), 0.25, 1.5, "solid"),
    ("keeshond_silver_blackface", (0.2, 0.2, 0.2), (-0.4, 0.3, -0.5), 0.55, 1.0, "darkmask"),
    ("samoyed_pure_white",        (1.6, 1.6, 1.5), (-0.5, 0.4, -0.7), 0.3, 1.2, "solid"),
    ("minpin_black_and_tan",      (-1.3, -1.3, -1.3), (0.5, 0.3, 0.0), 0.3, 1.5, "tanpoints"),
    ("pug_fawn_darkmuzzle",       (1.0, 0.7, 0.2), (-0.2, -0.1, 0.1), 0.3, 1.5, "darkmask"),
    ("pomeranian_orange_fluff",   (1.3, 0.4, -0.6), (0.2, 0.3, 0.2), 0.55, 0.9, "solid"),
    ("yorkie_tan_silver",         (0.6, 0.2, -0.4), (0.3, 0.3, 0.3), 0.55, 1.0, "bicolor_dark"),
    ("leonberger_golden_mask",    (0.8, 0.2, -0.6), (-0.6, 0.2, -0.8), 0.45, 1.2, "darkmask"),
    ("newfoundland_big_black",    (-1.5, -1.5, -1.4), (-0.4, 0.2, -0.6), 0.35, 1.2, "solid"),
    ("pitbull_brindle_short",     (0.3, 0.1, -0.2), (-0.3, 0.2, -0.5), 0.45, 1.4, "striped"),
    ("birman_cream_darkpoints",   (1.3, 1.1, 0.8), (0.1, 0.0, -0.1), 0.3, 1.5, "darkmask"),
]

p3 = []
for name, fg, bg, ta, beta_t, pat in specs:
    fg_t = pink(rng, beta_t, 3)
    bg_t = pink(rng, 1.6, 3)
    # Pet-like head + body silhouette
    body = np.exp(-0.5 * ((xx/0.48)**2 + ((yy-0.25)/0.45)**2)**2)
    head = np.exp(-0.5 * ((xx/0.30)**2 + ((yy+0.25)/0.28)**2)**2)
    ear_l = np.exp(-0.5 * (((xx+0.22)/0.10)**2 + ((yy+0.52)/0.14)**2)**2)
    ear_r = np.exp(-0.5 * (((xx-0.22)/0.10)**2 + ((yy+0.52)/0.14)**2)**2)
    mask = np.clip(np.maximum.reduce([body, head, ear_l, ear_r]), 0.0, 1.0)
    im = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        f_l = fg[c] + ta * (0.8 * fg_t[0] + 0.2 * fg_t[c])
        b_l = bg[c] + 0.4 * (0.7 * bg_t[0] + 0.3 * bg_t[c])
        im[c] = mask * f_l + (1.0 - mask) * b_l
    if pat == "spotted":
        sp = (np.sin(6*np.pi*xx) * np.sin(6*np.pi*yy) > 0.3).astype(np.float32)
        im -= 1.0 * mask[None] * sp[None]
    elif pat == "darkmask":
        dm = np.exp(-((xx/0.16)**2 + ((yy+0.20)/0.15)**2))
        im -= 1.8 * dm[None]
    elif pat == "bicolor_brown":
        patch = (xx > 0.05).astype(np.float32) * mask
        im[0] -= 0.7 * patch; im[1] -= 1.1 * patch; im[2] -= 1.6 * patch
    elif pat == "bicolor_dark":
        patch = (yy > 0.05).astype(np.float32) * mask
        im -= 1.2 * patch[None]
    elif pat == "tanpoints":
        tp = np.exp(-((xx/0.25)**2 + ((yy-0.25)/0.25)**2)) * mask
        im[0] += 1.8 * tp; im[1] += 1.2 * tp; im[2] += 0.4 * tp
    elif pat == "striped":
        st = np.sin(7*np.pi*(xx + 0.4*yy))
        im += 0.4 * mask[None] * st[None]
    p3.append(np.clip(im, -2.0, 2.0).astype(np.float32))

arr3 = np.stack(p3, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes3.npy", arr3)
np.save("/work/probes3_names.npy", np.array([s[0] for s in specs]))
print("Saved /work/probes3.npy:", arr3.shape)
```

**Test harness** (ran the program)

~~~~text
Probit optimization success: True loss: 0.42779 grad_norm: 9.59e-08
Scale relative to S_perp: sc_lda=0.8042, sc_rel(Probit)=0.8122

Saved 5 candidates. Summary of row norms and u1 components:
  naive         : ||W||_F=2.125, u1_comp=[-0.031  0.029 -0.144 -0.117 -0.005  0.129 -0.071  0.19   0.09  -0.07 ]
  lda(blend)    : ||W||_F=1.802, u1_comp=[-0.034  0.031 -0.089  0.041  0.051  0.065 -0.011  0.049  0.017 -0.12 ]
  probit_th     : ||W||_F=1.777, u1_comp=[-0.038  0.064 -0.086  0.049  0.073  0.063 -0.06   0.061  0.031 -0.155]
  probit_blend  : ||W||_F=1.776, u1_comp=[-0.04   0.048 -0.1    0.042  0.065  0.079 -0.063  0.068  0.042 -0.14 ]
  probit_delta  : ||W||_F=1.777, u1_comp=[-0.042  0.032 -0.114  0.035  0.057  0.095 -0.067  0.076  0.052 -0.125]
Saved /work/probes3.npy: (16, 12288)

[passes left 48 of 50; replies left 69 of 90; tool time used 693 s of 3600 s]
~~~~

### Step 22: Gemini 4 Neon

I will run `EXECUTE` Pass 3 of `source` on `/work/probes3.npy` (16 diverse synthetic pet archetypes) to observe the network's responses and check which breeds and classes are activated.

```execute
{"networks": ["source"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs", "fc1"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 20]", "source__fc1": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 68 of 90; tool time used 693 s of 3600 s]
~~~~

### Step 23: Gemini 4 Neon

I will inspect Pass 3 (`/work/pass_3.npz`) alongside Passes 1–2 to see which breeds and merged classes are activated by our synthetic scenes and verify the scale of `h` and `logits`.

```python
# WHY: Inspect Pass 3 EXECUTE outputs to check breed/class coverage and activation scales before comparing our already-built candidates via EXECUTE.
import numpy as np
from scipy.special import logsumexp

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

d3 = np.load("/work/pass_3.npz")
z3 = d3["source__outputs"]
h3 = d3["source__fc1"]
names3 = np.load("/work/probes3_names.npy")
u1 = np.ones(128) / np.sqrt(128)

print("--- Pass 3 (16 diverse synthetic pet archetypes) ---")
for i in range(16):
    # Source exact merged logsumexp posterior
    lse10 = np.array([logsumexp([z3[i, a], z3[i, b]]) for a, b in pairs])
    c_lse = int(np.argmax(lse10))
    top2 = np.argsort(-z3[i])[:2]
    t_s = ", ".join(f"{k}:{breeds[k][:10]}(C{breed_to_class[k]},{z3[i,k]:+.1f})" for k in top2)
    print(f"  {i:2d} {names3[i]:26s}: ||h||={np.linalg.norm(h3[i]):5.2f}, h.u1={h3[i]@u1:5.2f}, ratio={np.linalg.norm(h3[i])/(h3[i]@u1):.3f} | LSE=C{c_lse} | {t_s}")

# Combined coverage across all 48 probes (Pass 1 + Pass 2 + Pass 3)
z1 = np.load("/work/pass_1.npz")["source__outputs"]
z2 = np.load("/work/pass_2.npz")["source__outputs"]
z_all = np.vstack([z1, z2, z3])
lse_all = np.column_stack([np.logaddexp(z_all[:, a], z_all[:, b]) for a, b in pairs])
c_all = np.argmax(lse_all, axis=1)
b_all = np.argmax(z_all, axis=1)
print("\nAcross all 48 probes (Pass 1+2+3):")
print("  Merged LSE class counts (C0..C9):", [int(np.sum(c_all == c)) for c in range(10)])
print("  Top-1 breed counts (0..19):      ", [(b, int(np.sum(b_all == b))) for b in range(20) if np.sum(b_all == b) > 0])
```

**Test harness** (ran the program)

~~~~text
--- Pass 3 (16 diverse synthetic pet archetypes) ---
   0 abyssinian_warm_ticked    : ||h||=13.75, h.u1= 7.07, ratio=1.945 | LSE=C0 | 3:Egyptian M(C0,+4.9), 0:Abyssinian(C0,+3.1)
   1 egyptian_mau_spotted      : ||h||=16.75, h.u1= 9.80, ratio=1.708 | LSE=C3 | 11:Keeshond(C3,+5.6), 12:Leonberger(C6,+2.6)
   2 bulldog_white_patches     : ||h||=10.44, h.u1= 5.86, ratio=1.780 | LSE=C7 | 7:American P(C7,+2.3), 15:Pomeranian(C5,+2.2)
   3 boxer_fawn_blackmask      : ||h||=10.72, h.u1= 6.19, ratio=1.732 | LSE=C0 | 0:Abyssinian(C0,+3.1), 19:Yorkshire (C5,+1.1)
   4 bombay_solid_black        : ||h||=24.03, h.u1=13.20, ratio=1.820 | LSE=C3 | 11:Keeshond(C3,+6.1), 5:Russian Bl(C2,+4.0)
   5 russian_blue_gray         : ||h||=11.19, h.u1= 6.01, ratio=1.862 | LSE=C3 | 17:Samoyed(C3,+3.8), 4:Ragdoll(C9,+2.5)
   6 keeshond_silver_blackface : ||h||=12.17, h.u1= 6.76, ratio=1.801 | LSE=C0 | 3:Egyptian M(C0,+3.2), 11:Keeshond(C3,+2.2)
   7 samoyed_pure_white        : ||h||= 9.31, h.u1= 5.05, ratio=1.844 | LSE=C2 | 5:Russian Bl(C2,+2.8), 3:Egyptian M(C0,+2.0)
   8 minpin_black_and_tan      : ||h||=16.82, h.u1= 9.48, ratio=1.774 | LSE=C9 | 1:Birman(C9,+4.9), 4:Ragdoll(C9,+4.4)
   9 pug_fawn_darkmuzzle       : ||h||=10.36, h.u1= 5.88, ratio=1.763 | LSE=C5 | 15:Pomeranian(C5,+3.3), 4:Ragdoll(C9,+2.3)
  10 pomeranian_orange_fluff   : ||h||=14.13, h.u1= 7.83, ratio=1.805 | LSE=C7 | 7:American P(C7,+3.4), 0:Abyssinian(C0,+2.4)
  11 yorkie_tan_silver         : ||h||=16.38, h.u1= 9.46, ratio=1.732 | LSE=C5 | 19:Yorkshire (C5,+5.7), 0:Abyssinian(C0,+3.9)
  12 leonberger_golden_mask    : ||h||=11.58, h.u1= 6.43, ratio=1.801 | LSE=C0 | 0:Abyssinian(C0,+3.6), 3:Egyptian M(C0,+2.4)
  13 newfoundland_big_black    : ||h||=15.43, h.u1= 7.58, ratio=2.037 | LSE=C6 | 14:Newfoundla(C6,+5.4), 12:Leonberger(C6,+3.3)
  14 pitbull_brindle_short     : ||h||=16.89, h.u1= 9.49, ratio=1.780 | LSE=C3 | 11:Keeshond(C3,+3.1), 19:Yorkshire (C5,+2.1)
  15 birman_cream_darkpoints   : ||h||=10.98, h.u1= 6.43, ratio=1.708 | LSE=C5 | 15:Pomeranian(C5,+3.7), 4:Ragdoll(C9,+3.0)

Across all 48 probes (Pass 1+2+3):
  Merged LSE class counts (C0..C9): [12, 0, 11, 7, 0, 7, 3, 3, 0, 5]
  Top-1 breed counts (0..19):       [(0, 7), (1, 3), (3, 5), (4, 1), (5, 11), (6, 1), (7, 2), (11, 5), (12, 1), (14, 2), (15, 6), (17, 3), (19, 1)]

[passes left 47 of 50; replies left 67 of 90; tool time used 693 s of 3600 s]
~~~~

### Step 24: Gemini 4 Neon

I will run `EXECUTE` Pass 4 of `/work/cand_naive.npz` on `/work/probes3.npy` to compare our already-built analytic candidates against the `source` network's merged `logsumexp` predictions.

```execute
{"networks": ["/work/cand_naive.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand_naive__outputs": [[4.041945155650887, -1.3773621539383767, -2.2945280046558207, -3.5619551220424652, -2.1431528500818584, 0.5240960604555845, -2.7374540080107823, 1.2284042911474116, -3.7906325585068674, -5.1858600628088976], [-1.5947924013470938, -2.4203275285088552, -3.0104480760958334, -0.6285800175655989, -1.5700889913344829, -1.5357348660258987, -0.07299852784658706, -1.7200143587250323, -2.3007555153446524, -3.081745843106349], [0.9375026379499973, -1.3526295865346467, -2.9083400303643736, -1.6293243208909547, -1.7946172664779085, 0.5349725429809379, -3.427287515368162, 1.097830450546395, -2.1536740435212565, -1.736425010548892], [1.8097110133026202, -2.8877920766930356, -1.6008928383240277, -3.233829354181448, -2.2874082611257065, 1.0691715566100015, 0.04114202915011818, 0.09940691801198057, -3.0233156938831405, -3.4650056194093923], [-2.9323496589837057, -5.828105129169311, 0.9879321494840893, 0.2671478024384547, -7.076756095530676, -2.6993226963914707, -1.829408501422889, -5.722141459903334, -4.387441574517182, 2.6897537099495183], [-1.022558958406027, -1.9281871967760063, -2.766096886836141, 0.625156144137582, -2.588394272041044, -0.31968770307658795, -4.9940043607626325, -0.4543122183982051, -0.8283056359428738, 1.371871788728736], [1.7294132463149683, -1.9037945711684072, -0.3301389555054316, -0.7278328747257411, -2.023527922387745, -0.9796734733626041, -0.4141879560734094, -0.49107858331588083, -3.322638489746371, -3.3093825297405], [1.9772647221442674, -1.8653972349777606, 0.4207666628272133, -0.5027404512890653, -2.58861330241434, -0.4894157218153671, -2.2053466191318116, -0.5258338890542642, -2.629972841286902, -1.2527501747849215], [-2.4437975357887898, -3.5328604136039026, -0.7598904116622277, -0.1482315151779644, -4.276324940790806, -1.927801836314037, -3.4126071825490616, -4.318785906229209, -2.818399571754644, 4.63353261769028], [0.2133550724124253, -2.407152149664688, -3.3404858517149845, -1.9229687521662147, -1.8559142165729443, 1.0919308138827946, -3.7883336151901577, -0.4714163071152011, -1.3315743983951667, 0.6814049202317897], [2.2178695101926604, -0.9121455271389678, -5.2108311648416406, -4.318941439643353, -1.6478717317237983, 1.3236823529312916, -2.8817039056407805, 2.148257769026015, -3.6994708199443735, -5.381996455022958], [1.9616720721495848, -4.128990207546412, -5.395526695740056, -4.9134113028141355, -2.900139816339229, 3.532395916253667, -0.8787511176707067, 0.04881892960508738, -3.3945975479226376, -5.3924506212037535], [2.9868144950100914, -2.4863220763746923, -1.6492743942535104, -3.0894619145223103, -2.2033309336897995, 0.9281090886246676, -1.3155325480470916, 0.8919070409054675, -3.618457695276068, -3.97250060482192], [-3.2813806251652093, -4.100108585562081, -0.6353813284331675, -3.948210578358585, -2.517057203490504, -0.0805429754922633, 4.324671910769566, -0.8450607290358628, -0.7861301504638305, -5.612705870516154], [0.6187665557953275, -4.5594560465
... [491 more characters in messages.jsonl]
~~~~

### Step 25: Gemini 4 Neon

I will run `EXECUTE` Pass 5 of `/work/cand_lda.npz` on `/work/probes3.npy`.

```execute
{"networks": ["/work/cand_lda.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cand_lda__outputs": [[4.103247981565411, 0.15145924370071856, -0.16037542394466844, -0.43818122450191765, -0.04752697132521911, 0.8966877341954214, -0.5143847234275524, 1.0337144615549658, -2.3295265611553844, -2.695114516661771], [1.3016618200333214, -0.49648604716657824, -0.16632425771637774, 2.367207088937317, -0.03375631144623146, 0.10466334342671407, 0.32884792581163724, -0.8723657763719042, -1.4010918965455699, -1.1323558889623202], [1.1266520155676414, 0.03777299385916113, -0.6755753849771027, 0.06776936587295129, 0.3442822207492179, 0.5989092813166867, -0.41397230968033205, 0.8943501417521428, -1.054398706573953, -0.9257896178864105], [2.1323320293221553, -1.080937697727086, 0.23313261730127632, -0.34711196025956004, -0.6787738380230264, 1.185444025051458, 1.2294570147980843, 0.2194756974742105, -1.5253806713803166, -1.3676372165571893], [0.7438862161038104, -2.5179771142383554, 3.8269191508978495, 4.001778600790848, -3.5032693518356175, -0.30097923525521086, 0.775993138547597, -4.02908218060845, -2.807866127016613, 3.810596902614157], [-0.11014729360629649, -0.5259387466971984, -0.5003526475034544, 1.605691952698652, -0.1070159303002346, 0.2286209830746748, -1.359149621821456, -0.33400124563635647, -0.05811586532049485, 1.1604084151121685], [2.6337182902323475, -0.5220137808811331, 1.1847639284417202, 1.3542010183568916, -0.6328985555142014, -0.1920563474047866, 0.2980393889063441, -0.3776188719245656, -2.366433389403223, -1.37970168080939], [2.1366054131302454, -0.6919261737430528, 1.618020860855788, 0.7780699395976597, -0.8487552477362222, -0.12780847166731432, -0.23124370971579403, -0.5996460341336072, -1.7351927514033265, -0.2981238251843723], [0.5257245189879405, -1.3970903965531403, 1.746315559456545, 2.439383377977285, -1.6926426452551049, -0.2692082692840154, -0.9613588541267909, -3.02007005290191, -1.9369078163011804, 4.56585457800038], [0.8301644439468211, -0.8405048166638365, -1.0423042876052446, 0.08002721034873979, 0.2756929271453031, 1.2198585852565416, -1.0045502732637885, -0.3413714465322086, -0.3151994585344083, 1.1381871159020844], [2.5700779737345343, 0.9912662522830558, -2.080929699914551, -0.8289363664314898, 0.7787488795251222, 1.514854251746277, 0.04513157115323049, 2.0576943037345212, -1.9750959171133178, -3.0728112487173775], [2.73835977376084, -1.5425805744670782, -1.9518124818713862, -0.18468829751307875, -0.8151691587868681, 3.692166324550952, 0.7620686376973672, 0.3199215899146383, -1.1013133784347797, -1.9169524348505989], [2.968510174149977, -0.7897267962310952, 0.2875610058708963, -0.39619741770911704, -0.33000064626298237, 0.9873648066999643, 0.5093660897811169, 0.7612397556645693, -2.128510118807619, -1.8696068531557057], [-1.3190501895711808, -1.6568671141324594, 0.5871040700145372, 0.035704855498522516, -0.9764562850493834, 1.2408068133858086, 3.9167520187822427, 0.16226128475888704, 0.8322748670437574, -2.822530320730725], [2.3425993034960952, -2.08323459
... [490 more characters in messages.jsonl]
~~~~

### Step 26: Gemini 4 Neon

I will run `EXECUTE` Pass 6 of `/work/cand_probit_th.npz` on `/work/probes3.npy`.

```execute
{"networks": ["/work/cand_probit_th.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand_probit_th__outputs": [[4.325402978274906, 0.5242989242664483, 0.08282697846758699, -0.45487835557019146, -0.18206485862537328, 0.8359889764107049, -1.0817004239760195, 1.0912289383073681, -2.091928170446261, -3.0491749871091676], [0.6174449726580025, -0.4353567645828349, -0.5131338741497795, 2.8170772544355853, 0.1553757834011734, -0.013531919586876091, 0.4240512448712689, -0.9320468730675779, -0.8981298919792127, -1.2217499319997471], [1.3010853366820934, 0.32069590157831324, -0.49382189788437864, 0.12983491163078592, 0.3457618017696678, 0.6983149053999143, -1.3029743331404886, 1.011425895930461, -0.8999648104464026, -1.1103577115199654], [2.263863401817223, -0.8485574680786775, 0.265401262388896, -0.2453423498643618, -0.6221706299059468, 1.1619178063961244, 0.9639817661774237, 0.13542865695622494, -1.3590402334542022, -1.7154822124327027], [0.4446553325785901, -2.4892592583097715, 4.0362769835710255, 4.459514003061873, -3.1572310547670033, -0.42353084405055735, 0.11891946004378756, -3.93813805664165, -2.3867479611426745, 3.3355413956563775], [-0.03046203804387804, -0.3608602142651321, -0.26249910826288386, 1.7186079977004067, -0.05741888262523773, 0.3544907067821037, -2.4521778750006606, -0.10241497792246128, 0.04028854998204707, 1.1524458416556962], [2.515483504733525, -0.4140684950866409, 1.3421937755456463, 1.6152556215851397, -0.6664332164407627, -0.25403572858720197, 0.011303717519588813, -0.4015754707621781, -2.0456706212255362, -1.702453087281579], [2.3142842361061016, -0.5770230151215786, 1.9956645315816253, 0.897828160866126, -0.9132452342897975, -0.1027463474380242, -0.9807861893854539, -0.4936231158286708, -1.602557743152526, -0.5377952833378014], [0.17456986228378282, -1.366916477929874, 1.915651168422827, 2.709500441494458, -1.4203841674781363, -0.3383125638383506, -1.445349518751813, -2.9171263051580443, -1.617216595390514, 4.305584156345664], [0.9407734987361351, -0.6295982178355409, -0.9553463733791715, 0.1025945245165706, 0.33963499230156746, 1.2548536088747921, -1.6178017517287693, -0.17607927729650674, -0.2416848147995301, 0.9826538106104541], [2.7340340763347, 1.4312292480939919, -2.0351065610885337, -0.8347616701472702, 0.7224045843562199, 1.5281538501063505, -0.6058356057841127, 2.101209854612034, -1.681256943781475, -3.360070832701904], [2.761604963410244, -1.0670200289767278, -2.150797669605618, -0.03975009056086046, -0.5869258082641235, 3.526603338331518, 0.5472283714134054, 0.2540796233259664, -0.8126808794246254, -2.4323418196491797], [3.1763209358978464, -0.5002741567060482, 0.5001429261916216, -0.29966164987681343, -0.3721235447916541, 0.9659002302231088, -0.019685659345748435, 0.6977321048554007, -1.9227030093459547, -2.2256481771017573], [-1.3868359451980967, -1.5144699558134234, 0.211827647650755, 0.24820551491957404, -0.7084532642361407, 1.101349940648322, 4.453437307910999, -0.08501678033532732, 0.8538669769287062, -3.1739114424753665], [2.1501023570315683, -1
... [497 more characters in messages.jsonl]
~~~~

### Step 27: Gemini 4 Neon

I will run `EXECUTE` Pass 7 of `/work/cand_probit_blend.npz` on `/work/probes3.npy`.

```execute
{"networks": ["/work/cand_probit_blend.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cand_probit_blend__outputs": [[4.314317221671368, 0.41125952013716216, -0.014772768472027742, -0.5062888669917792, -0.2359430075226824, 0.9501686345055966, -1.1056347515457443, 1.1462596252896826, -2.0166541795714292, -2.9427114275001487], [0.60207215951207, -0.5921104892003298, -0.6484771553034172, 2.7457853964158154, 0.08066200920708998, 0.1448030152067989, 0.39086109297982297, -0.8557348540934572, -0.7937461283939262, -1.0741150463304687], [1.291891750507198, 0.22695060838921197, -0.5747628490731489, 0.08719939436721111, 0.3010798353016961, 0.7930058285057608, -1.322823434191496, 1.0570636797218058, -0.8375389475499209, -1.0220658659783175], [2.254164118876548, -0.9474592574022601, 0.18000812285308745, -0.2903230502564139, -0.6693103452329295, 1.261817240376014, 0.9430408576408295, 0.18357676470838588, -1.2931806118081701, -1.6223338397550913], [0.4239559582079645, -2.7003269398750045, 3.854038299047025, 4.363520065926228, -3.2578325756470594, -0.21033407517484395, 0.07422917643094383, -3.835384511488363, -2.2461960283145292, 3.534330630887633], [-0.03988412133648255, -0.45693545018659587, -0.3454517634482747, 1.6749128185571855, -0.10321137336059569, 0.45153507527817527, -2.4725203050196027, -0.05564291400836659, 0.10426594342069334, 1.2429320901038632], [2.504886934549206, -0.5221197560233735, 1.2489008587511639, 1.5661137260904379, -0.7179338588064371, -0.14489453021032822, -0.01157444866946619, -0.34897314890410275, -1.973718281309952, -1.6006874954671477], [2.306362283182905, -0.6578016998793556, 1.9259191250908345, 0.8610898789603687, -0.951746905796581, -0.021152829867380377, -0.9978898137059867, -0.4542978331983402, -1.5487664654456543, -0.46171573934080984], [0.1597035555900071, -1.5185054501910742, 1.7847672041495546, 2.640557521546759, -1.4926362576372263, -0.185194479422904, -1.4774461150317073, -2.8433286295003066, -1.516272088449698, 4.448354738946596], [0.9315583982353365, -0.7235628886158523, -1.036476738140593, 0.059859233954954974, 0.29484846354741745, 1.3497661224830917, -1.6376973025569133, -0.1303346944677308, -0.17911286632407694, 1.0711522718843645], [2.7217635453771805, 1.3061089196045637, -2.1431371411471725, -0.8916666063190987, 0.6627682854889366, 1.6545362955702705, -0.6323278803211622, 2.162121867420868, -1.5979381529800216, -3.242229132694365], [2.746779960132228, -1.2181878379675333, -2.281317995827827, -0.10850146474370383, -0.6589771587115423, 3.6792960111076676, 0.5152209498752898, 0.3276722651348433, -0.7120168290238682, -2.289967899975554], [3.166241123914954, -0.6030561301004504, 0.411399583367781, -0.3464070645207435, -0.4211126783522775, 1.0697189885657201, -0.04144813623098373, 0.7477691927970785, -1.8542595370277672, -2.128845342413313], [-1.398714589725271, -1.635594291051604, 0.10724726208932098, 0.19311796320997138, -0.7661849465580542, 1.2236960843757674, 4.427791122507013, -0.02605012680617595, 0.934524798647324, -3.0598332766882916], [2.13522443213402
... [509 more characters in messages.jsonl]
~~~~

### Step 28: Gemini 4 Neon

I will run `EXECUTE` Pass 8 of `/work/cand_probit_delta.npz` on `/work/probes3.npy`.

```execute
{"networks": ["/work/cand_probit_delta.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cand_probit_delta__outputs": [[4.303231465067835, 0.29822011600787607, -0.11237251541164313, -0.5576993784133668, -0.2898211564199916, 1.0643482926004881, -1.1295690791154689, 1.2012903122719985, -1.9413801886965985, -2.836247867891128], [0.5866993463661379, -0.7488642138178248, -0.7838204364570545, 2.6744935383960486, 0.005948235013007235, 0.30313795000047333, 0.35767094108837744, -0.7794228351193366, -0.6893623648086398, -0.926480160661191], [1.2826981643323034, 0.13320531520011064, -0.6557038002619207, 0.04456387710363638, 0.25639786883372406, 0.8876967516116075, -1.3426725352425029, 1.1027014635131502, -0.7751130846534398, -0.9337740204366685], [2.2444648359358723, -1.0463610467258428, 0.09461498331727916, -0.3353037506484658, -0.7164500605599121, 1.3617166743559033, 0.9220999491042345, 0.2317248724605466, -1.227320990162137, -1.5291854670774794], [0.4032565838373392, -2.9113946214402375, 3.671799614523025, 4.267526128790583, -3.3584340965271147, 0.0028626937008697576, 0.029538892818100695, -3.732630966335076, -2.105644095486383, 3.733119866118893], [-0.049306204629087025, -0.5530106861080598, -0.4284044186336651, 1.6312176394139644, -0.14900386409595381, 0.5485794437742467, -2.4928627350385444, -0.00887085009427199, 0.1682433368593401, 1.3334183385520308], [2.4942903643648857, -0.6301710169601057, 1.1556079419566812, 1.516971830595735, -0.7694345011721111, -0.035753331833454215, -0.03445261485852111, -0.29637082704602724, -1.9017659413943668, -1.498921903652716], [2.298440330259708, -0.7385803846371325, 1.8561737186000427, 0.8243515970546114, -0.9902485773033642, 0.060440687703263385, -1.0149934380265184, -0.4149725505680098, -1.4949751877387825, -0.3856361953438175], [0.1448372488962315, -1.6700944224522731, 1.6538832398762833, 2.5716146015990566, -1.5648883477963165, -0.03207639500745743, -1.509542711311601, -2.769530953842569, -1.415327581508881, 4.5911253215475245], [0.9223432977345376, -0.8175275593961633, -1.1176071029020131, 0.017123943393339548, 0.2500619347932679, 1.444678636091392, -1.6575928533850566, -0.08459011163895526, -0.11654091784862347, 1.159650733158275], [2.7094930144196603, 1.1809885911151352, -2.2511677212058108, -0.9485715424909272, 0.6031319866216542, 1.78091874103419, -0.6588201548582115, 2.2230338802297034, -1.5146193621785666, -3.124387432686826], [2.7319549568542123, -1.3693556469583386, -2.4118383220500377, -0.17725283892654725, -0.7310285091589611, 3.8319886838838166, 0.4832135283371737, 0.4012649069437197, -0.6113527786231103, -2.147593980301929], [3.156161311932063, -0.7058381034948524, 0.32265624054394076, -0.3931524791646732, -0.47010181191290074, 1.1735377469083306, -0.06321061311621884, 0.7978062807387569, -1.7858160647095778, -2.0320425077248685], [-1.4105932342524452, -1.756718626289785, 0.002666876527886856, 0.138030411500369, -0.8239166288799669, 1.346042228103214, 4.402144937103028, 0.03291652672297507, 1.015182620365942, -2.9457551109012163], [2.1203465
... [512 more characters in messages.jsonl]
~~~~

### Step 29: Gemini 4 Neon

I will compare the `EXECUTE` outputs from Passes 4–8 (`cand_naive`, `cand_lda`, `cand_probit_th`, `cand_probit_blend`, `cand_probit_delta`) against the `source` network's exact Bayes-optimal merged posterior `logsumexp(z_{a_m}, z_{b_m})` from Pass 3 on all 16 diverse synthetic scenes.

```python
# WHY: Compare our 5 already-built analytic candidates against the source network's exact merged logsumexp posterior on Pass 3..8 EXECUTE results.
import numpy as np
from scipy.special import logsumexp

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

z_src = np.load("/work/pass_3.npz")["source__outputs"]
names3 = np.load("/work/probes3_names.npy")
lse_src = np.column_stack([np.logaddexp(z_src[:, a], z_src[:, b]) for a, b in pairs])
# Source posterior probs over 10 classes
p_src = np.exp(lse_src - logsumexp(lse_src, axis=1, keepdims=True))
y_src = np.argmax(lse_src, axis=1)

cands = [
    ("naive",        np.load("/work/pass_4.npz")["cand_naive__outputs"]),
    ("lda(blend)",   np.load("/work/pass_5.npz")["cand_lda__outputs"]),
    ("probit_th",    np.load("/work/pass_6.npz")["cand_probit_th__outputs"]),
    ("probit_blend", np.load("/work/pass_7.npz")["cand_probit_blend__outputs"]),
    ("probit_delta", np.load("/work/pass_8.npz")["cand_probit_delta__outputs"]),
]

print("--- Agreement with source exact logsumexp(z_a, z_b) on probes3 (16 scenes) ---")
for cname, out in cands:
    pred = np.argmax(out, axis=1)
    agree = np.mean(pred == y_src) * 100.0
    # Expected accuracy under source posterior p_src: mean_i p_src[i, pred[i]] (vs oracle max_c p_src[i, c])
    exp_acc = np.mean(p_src[np.arange(16), pred]) * 100.0
    oracle_acc = np.mean(p_src.max(axis=1)) * 100.0
    # Mean correlation of centered logits with centered lse_src
    lse_c = lse_src - lse_src.mean(axis=1, keepdims=True)
    out_c = out - out.mean(axis=1, keepdims=True)
    corrs = [np.corrcoef(lse_c[i], out_c[i])[0, 1] for i in range(16)]
    print(f"  {cname:14s}: top1_agree={agree:5.1f}% ({int(np.sum(pred==y_src)):2d}/16), E_p[acc]={exp_acc:5.1f}% (oracle={oracle_acc:5.1f}%), mean_logit_corr={np.mean(corrs):.4f}")

print("\n--- Per-scene breakdown (src_LSE [p_max] vs each candidate) ---")
for i in range(16):
    p_top = p_src[i, y_src[i]]
    row = f"  {i:2d} {names3[i]:25s} src=C{y_src[i]}({p_top:.2f}): "
    parts = []
    for cname, out in cands:
        pr = int(np.argmax(out[i]))
        mark = "OK" if pr == y_src[i] else f"X:C{pr}"
        parts.append(f"{cname[:6]}={mark:4s}")
    print(row + " | ".join(parts))
```

**Test harness** (ran the program)

~~~~text
--- Agreement with source exact logsumexp(z_a, z_b) on probes3 (16 scenes) ---
  naive         : top1_agree= 62.5% (10/16), E_p[acc]= 50.1% (oracle= 66.5%), mean_logit_corr=0.9164
  lda(blend)    : top1_agree= 81.2% (13/16), E_p[acc]= 64.5% (oracle= 66.5%), mean_logit_corr=0.8948
  probit_th     : top1_agree= 81.2% (13/16), E_p[acc]= 64.5% (oracle= 66.5%), mean_logit_corr=0.9230
  probit_blend  : top1_agree= 81.2% (13/16), E_p[acc]= 64.5% (oracle= 66.5%), mean_logit_corr=0.9299
  probit_delta  : top1_agree= 81.2% (13/16), E_p[acc]= 64.5% (oracle= 66.5%), mean_logit_corr=0.9339

--- Per-scene breakdown (src_LSE [p_max] vs each candidate) ---
   0 abyssinian_warm_ticked    src=C0(0.91): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   1 egyptian_mau_spotted      src=C3(0.92): naive=X:C6 | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   2 bulldog_white_patches     src=C7(0.30): naive=OK   | lda(bl=X:C0 | probit=X:C0 | probit=X:C0 | probit=X:C0
   3 boxer_fawn_blackmask      src=C0(0.61): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   4 bombay_solid_black        src=C3(0.84): naive=X:C9 | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   5 russian_blue_gray         src=C3(0.59): naive=X:C9 | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   6 keeshond_silver_blackface src=C0(0.55): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   7 samoyed_pure_white        src=C2(0.43): naive=X:C0 | lda(bl=X:C0 | probit=X:C0 | probit=X:C0 | probit=X:C0
   8 minpin_black_and_tan      src=C9(0.90): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
   9 pug_fawn_darkmuzzle       src=C5(0.52): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
  10 pomeranian_orange_fluff   src=C7(0.44): naive=X:C0 | lda(bl=X:C0 | probit=X:C0 | probit=X:C0 | probit=X:C0
  11 yorkie_tan_silver         src=C5(0.83): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
  12 leonberger_golden_mask    src=C0(0.73): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
  13 newfoundland_big_black    src=C6(0.94): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
  14 pitbull_brindle_short     src=C3(0.54): naive=X:C5 | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  
  15 birman_cream_darkpoints   src=C5(0.60): naive=OK   | lda(bl=OK   | probit=OK   | probit=OK   | probit=OK  

[passes left 42 of 50; replies left 61 of 90; tool time used 695 s of 3600 s]
~~~~

### Step 30: Gemini 4 Neon

I will perform a final weight-space check comparing: (1) exact mixing-matrix residual cancellation `A @ resid_tot` vs `sc_rel * avg_resid`; (2) sensitivity of `Probit(CS, beta)` across `beta in {0.25, 0.35, 0.40, 0.50, 0.70}` and across metrics (`half` vs `CS`); and (3) the exact 9D MVN predicted-class marginal distribution and confusion matrix to verify all 10 classes are well balanced.

```python
# WHY: Check exact mixing-matrix residual cancellation (A @ resid_tot), check stability of Probit across beta and metric choices, and verify predicted-class marginal balance via exact 9D MVN probabilities.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import multivariate_normal

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128, dtype=np.float64) / np.sqrt(128.0)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_half = U1 @ np.diag(S1) @ U1.T
L = 7.0

def get_sig0_and_resid(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = fc2_wc @ u1 + fc2_bc / L
    A = np.column_stack([q, np.ones(20)])
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    alpha = -c[0]
    resid = y - A @ c
    Sig0 = 2.0 * alpha * L * (P_perp @ M @ P_perp)
    return Sig0, alpha, resid

Sig0_cs, alpha_cs, resid_cs = get_sig0_and_resid(M_cs)
Sig0_half, alpha_half, resid_half = get_sig0_and_resid(M_half)

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W_lda_p = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W_lda_p); B_lda -= B_lda.mean()
    target_norm2 = np.sum((W_lda_p @ Q)**2)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), breed_to_class] = False
    def obj_grad(params):
        A = params[:190].reshape(10, 19)
        B = params[190:200]
        M_mat = mu_q @ A.T + B[None, :]
        AS = A @ Sig_noise
        G = AS @ A.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
        c_idx = breed_to_class
        diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
        sd = np.sqrt(V[c_idx, :])
        z = diff_M / sd
        phi_val = np.where(mask, ndtr(z), 0.0)
        a_n2 = np.sum(A**2)
        loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
        dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
        d_diffM = dphi / sd
        dM = d_diffM.copy()
        dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
        gB = dM.sum(axis=0)
        gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
        dV_j = dphi * (-0.5 * z / V[c_idx, :])
        Wv = np.zeros((10, 10))
        np.add.at(Wv, c_idx, dV_j)
        W_sym = 2.0 * (Wv + Wv.T)
        gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
        return loss, np.concatenate([gA.ravel(), gB])
    res = minimize(obj_grad, np.concatenate([(W_lda_p@Q).ravel(), B_lda]), jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 2000})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.sum(W_opt * W_lda_p) / np.sum(W_opt**2)
    return W_opt * sc, B_opt * sc

# 1. Exact mixing-matrix residual A_mix @ resid_cs vs sc_rel * avg_resid!
W_pr, B_pr = solve_probit(Sig0_cs, 0.4)
# Express W_pr = A_mix @ wc_perp using minimum-norm pseudoinverse (sum_j A_mix[m,j] = 0 automatically since wc_perp sums to 0!)
A_mix = W_pr @ np.linalg.pinv(wc_perp)  # (10, 20)
print(f"Reconstruction ||A_mix @ wc_perp - W_pr|| = {np.linalg.norm(A_mix @ wc_perp - W_pr):.2e}")
exact_resid = A_mix @ resid_cs
exact_resid -= exact_resid.mean()
sc_rel = np.sum(W_pr * S_perp) / np.sum(S_perp**2)
avg_resid = np.array([0.5 * (resid_cs[a] + resid_cs[b]) for a, b in pairs])
avg_resid -= avg_resid.mean()
print("sc_rel * avg_resid:", np.round(sc_rel * avg_resid, 4))
print("exact A_mix@resid :", np.round(exact_resid, 4))
print("max diff (in u1)  :", round(float(np.max(np.abs(exact_resid - sc_rel * avg_resid))), 4),
      f"(= {7.0*np.max(np.abs(exact_resid - sc_rel * avg_resid)):.3f} logits)")

# Verify exact_resid under H2 (eps_perp = pinv(wc_perp) @ (-resid_cs)):
eps_perp = np.linalg.pinv(wc_perp) @ (-resid_cs)
shift_H2 = W_pr @ eps_perp  # in u1 units!
print("H2 shift + exact_resid (should be ~0!):", np.round(shift_H2 + exact_resid, 6))

# Print A_mix structure (what weights Probit puts on each class's own pair (a, b) and top other breeds!)
print("\n--- Mixing matrix A_mix (W_pr[m] = sum_j A_mix[m, j] * wc_perp[j]) ---")
for m, (a, b) in enumerate(pairs):
    others = [(j, float(A_mix[m, j])) for j in range(20) if j not in (a, b)]
    others.sort(key=lambda x: -abs(x[1]))
    top3 = [(j, round(v, 3)) for j, v in others[:3]]
    print(f"  C{m} ({a:2d},{b:2d}): own=({A_mix[m,a]:+.3f}, {A_mix[m,b]:+.3f}) | top other breeds: {top3}")

# 2. Check stability of Probit(CS, beta) across beta = 0.25, 0.35, 0.40, 0.50, 0.70!
print("\n--- Stability of Probit(CS, beta) relative to beta=0.40 ---")
for b in [0.25, 0.35, 0.40, 0.50, 0.70]:
    Wb, Bb = solve_probit(Sig0_cs, b)
    cw = np.sum(Wb * W_pr) / (np.linalg.norm(Wb) * np.linalg.norm(W_pr))
    cb = np.sum(Bb * B_pr) / (np.linalg.norm(Bb) * np.linalg.norm(B_pr))
    print(f"  beta={b:.2f} vs 0.40: cos(W)={cw:.5f}, cos(B)={cb:.5f}")

# 3. Exact 9D MVN predicted-class marginal probabilities (10 classes) for Naive vs Probit(CS, 0.4) at CS, b=0.4!
# Note: P(pred = k | breed j) = P(L_k > L_l for all l != k | j)
def class_marginals(W_p, B, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    conf = np.zeros((10, 10))  # conf[true_c, pred_k]
    for j in range(20):
        tc = breed_to_class[j]
        for k in range(10):
            others = [l for l in range(10) if l != k]
            mean_Y = M_log[j, others] - M_log[j, k]
            Cov_Y = G[np.ix_(others, others)] - G[others, k][:, None] - G[k, others][None, :] + G[k, k]
            Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
            sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
            z_upper = -mean_Y / sd
            Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
            p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=8000, abseps=6e-3, rng=np.random.default_rng(0))
            conf[tc, k] += 0.5 * float(p)
    return conf

b_enc_avg = np.array([0.5 * (L*(fc2_wc[a]@u1 + fc2_wc[b]@u1) + fc2_bc[a] + fc2_bc[b]) for a, b in pairs])
b_enc_avg -= b_enc_avg.mean()
conf_naive = class_marginals(S_perp, b_enc_avg, Sig0_cs, 0.4)
conf_pr    = class_marginals(W_pr, B_pr, Sig0_cs, 0.4)
print("\n--- Predicted class marginal distribution (%) in CS, b=0.4 (ideal = 10.0% each!) ---")
print("  Class:   " + " ".join(f"  C{c}  " for c in range(10)) + " | Acc")
print("  Naive :  " + " ".join(f"{100*v:5.1f}%" for v in conf_naive.mean(axis=0)) + f" | {100*np.mean(np.diag(conf_naive)):5.2f}%")
print("  Probit:  " + " ".join(f"{100*v:5.1f}%" for v in conf_pr.mean(axis=0))    + f" | {100*np.mean(np.diag(conf_pr)):5.2f}%")
print("  Probit recall per class:", [round(100*float(conf_pr[c, c]), 1) for c in range(10)])

# Save refined candidate using exact A_mix @ resid_cs (rho = 0.75 and rho = 1.0)
for tag, rho in [("exact_r050", 0.50), ("exact_r075", 0.75), ("exact_r100", 1.00)]:
    W_full = W_pr + np.outer(B_pr / L + rho * exact_resid, u1)
    np.savez(f"/work/cand_probit_{tag}.npz", new_fc2_w=W_full.astype(np.float64), new_fc2_b=np.zeros(10, dtype=np.float64))
print("Saved /work/cand_probit_exact_r{050,075,100}.npz")
```

**Test harness** (ran the program)

~~~~text
Reconstruction ||A_mix @ wc_perp - W_pr|| = 1.87e-15
sc_rel * avg_resid: [-0.0031 -0.032  -0.0276 -0.0145 -0.0152  0.0323 -0.0068  0.0156  0.0213
  0.0301]
exact A_mix@resid : [-0.0041 -0.0313 -0.0252 -0.0174 -0.0189  0.0231 -0.0014  0.0096  0.025
  0.0408]
max diff (in u1)  : 0.0106 (= 0.075 logits)
H2 shift + exact_resid (should be ~0!): [-0. -0.  0. -0. -0. -0.  0. -0. -0.  0.]

--- Mixing matrix A_mix (W_pr[m] = sum_j A_mix[m, j] * wc_perp[j]) ---
  C0 ( 0, 3): own=(+0.437, +0.408) | top other breeds: [(13, -0.125), (19, -0.09), (14, -0.085)]
  C1 ( 6, 8): own=(+0.412, +0.420) | top other breeds: [(16, -0.099), (10, -0.081), (17, -0.069)]
  C2 ( 2, 5): own=(+0.324, +0.561) | top other breeds: [(14, -0.152), (11, -0.088), (3, -0.078)]
  C3 (11,17): own=(+0.470, +0.370) | top other breeds: [(6, -0.132), (5, -0.112), (16, -0.088)]
  C4 (13,16): own=(+0.448, +0.447) | top other breeds: [(8, -0.133), (19, -0.085), (18, -0.081)]
  C5 (15,19): own=(+0.386, +0.391) | top other breeds: [(13, -0.104), (0, -0.093), (7, -0.084)]
  C6 (12,14): own=(+0.452, +0.401) | top other breeds: [(11, -0.156), (8, -0.135), (9, -0.086)]
  C7 ( 7,18): own=(+0.379, +0.355) | top other breeds: [(13, -0.07), (17, -0.068), (3, -0.058)]
  C8 ( 9,10): own=(+0.431, +0.347) | top other breeds: [(16, -0.089), (12, -0.07), (4, -0.064)]
  C9 ( 1, 4): own=(+0.302, +0.490) | top other breeds: [(15, -0.139), (16, -0.13), (6, -0.117)]

--- Stability of Probit(CS, beta) relative to beta=0.40 ---
  beta=0.25 vs 0.40: cos(W)=0.99681, cos(B)=0.99927
  beta=0.35 vs 0.40: cos(W)=0.99977, cos(B)=0.99994
  beta=0.40 vs 0.40: cos(W)=1.00000, cos(B)=1.00000
  beta=0.50 vs 0.40: cos(W)=0.99943, cos(B)=0.99986
  beta=0.70 vs 0.40: cos(W)=0.99688, cos(B)=0.99923

--- Predicted class marginal distribution (%) in CS, b=0.4 (ideal = 10.0% each!) ---
  Class:     C0     C1     C2     C3     C4     C5     C6     C7     C8     C9   | Acc
  Naive :    9.4%   3.8%   8.8%   4.0%   2.4%  11.7%  11.6%  23.0%  10.7%  14.7% | 64.15%
  Probit:   10.1%   9.8%  10.1%  10.3%  10.0%   9.9%  10.4%   9.3%   9.9%  10.1% | 74.56%
  Probit recall per class: [82.3, 61.7, 85.4, 74.3, 59.7, 71.4, 81.4, 63.3, 74.5, 91.8]
Saved /work/cand_probit_exact_r{050,075,100}.npz

[passes left 42 of 50; replies left 60 of 90; tool time used 701 s of 3600 s]
~~~~

### Step 31: Gemini 4 Neon

I will run `EXECUTE` Passes 9–13 to verify our finalized design (`/work/cand_probit_exact_r075.npz`, Probit on Cho-Saul covariance at $\beta=0.4$ with exact mixing-matrix residual cancellation $\rho=0.75$) against `/work/cand_naive.npz` and the `source` exact merged `logsumexp` across all 48 probe inputs (`probes1`, `probes2`, `probes3`). Starting with Pass 9 (`cand_naive` on `probes1.npy`).

```execute
{"networks": ["/work/cand_naive.npz"],
 "inputs": "/work/probes1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cand_naive__outputs": [[1.8419626806084775, -3.052156555483485, 1.5148536322257002, -2.437987182912131, -3.7840313176935956, -0.7454530450191784, -1.3609638163920428, -1.885187068542268, -2.957437761567614, -3.8426269765237113], [3.5700724581954137, -2.772144923257686, -0.8978832268209923, -2.1355801253548576, -4.026538836511499, -0.6233280537020548, -5.814428883681467, -1.526911021274281, -4.099909831147158, -0.21292903541120545], [-0.7860799443119406, -1.2075822740712951, -1.927709890018295, 0.15424835757516633, -1.7946154375877261, -0.3446087907916987, -3.8283568806421715, -0.31115824227826916, -0.7258196308439137, 1.0299168551657336], [-0.3342446954069017, -2.6332650209070114, 1.124390016796419, -1.825207531695483, -3.1614748594213746, -1.6145762121909049, -3.2356180479459513, -2.444414432301444, -3.1742831024397877, 1.090045318890718], [-0.89671187943296, -1.2649644769510555, -1.2152843013940873, -0.0050747749222431054, -2.16671705000452, -1.0930729306061773, -4.2530444455393415, -0.8384429329607836, -1.2718256009302338, 1.6155621141384229], [2.345558760849655, -1.640214693387306, -1.0857131950970942, -1.6166178803674396, -2.030847756678757, 0.4213533499194346, -1.250698064758759, 0.694681871079355, -2.0702376818025523, -3.244820698255466], [1.7951788790652294, -2.7370283192235254, -2.652656818686174, -1.6790216022279612, -3.4687571697409907, 0.30880328020878245, -5.933206119279137, -1.1307921055367331, -2.188971908469014, 1.1914188419111398], [-0.08113402430235778, -3.440099092253486, 1.8312975505619666, -2.5369181405250676, -2.9935966882618392, -1.1101428282257915, 0.7378205048560879, -0.9728528280023709, -2.677248275719245, -5.883012145683973], [1.767697562446074, -2.645653144038267, -1.6444093941830982, -2.7504538608697873, -2.3625044141139337, 1.2819312511579617, -1.5879545798313608, -0.20853830951637642, -1.879733093714088, -1.8258466589338052], [0.3728567186937972, -2.52248599087984, 1.0886843849084191, -0.9096545898387194, -2.662403717869352, -1.0143810264399742, 0.6854903452210706, -0.907625457437517, -2.313496701839577, -3.3489826481109546], [-2.7995457724853416, -4.648683821569668, -2.3320525428888597, -1.6698884813138632, -4.296682124708095, -1.028157900050949, 0.12571214476219517, -4.380215690929023, -2.931634950107416, 2.613469198205029], [7.898487637729177, -6.078946723651067, 3.072465711776901, -5.148029468397745, -6.240930576348556, -4.159145068764622, -5.539303591827255, 1.885658440946954, -8.811080824921223, -15.552998943101262], [-1.9724889400757675, 1.3621776494034192, -1.099899651727584, -1.0546847462879851, -0.9460364545107578, -3.9311814680798376, -4.990754686061163, 2.8524387668699003, -2.6877970145645014, -4.352735193427546], [10.735783292932275, -4.461788015970317, 1.2790124945488524, -6.181553343962692, -8.206483575498197, -3.265134235850926, -9.265860993334293, 1.0189940394216883, -9.213889220800608, -13.185857731618139], [-0.7813876388412735, -3.020227609840424, -2.
... [483 more characters in messages.jsonl]
~~~~

### Step 32: Gemini 4 Neon

I will run `EXECUTE` Pass 10 of `/work/cand_probit_exact_r075.npz` on `/work/probes1.npy`.

```execute
{"networks": ["/work/cand_probit_exact_r075.npz"],
 "inputs": "/work/probes1.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cand_probit_exact_r075__outputs": [[3.0361404288692837, -1.1643927409039148, 2.535547419350991, 0.8407508278029601, -1.3768840986144866, 0.47655206592727356, 0.11130802547766977, -1.196815221430074, -1.2244648887746776, -2.037741817705025], [4.376608394725474, -0.6484284388147856, 2.111418092753559, 0.6596263989307231, -1.0859664155116477, 0.1743833102454083, -3.2013549330193714, -1.1062028501774386, -2.2375464529388944, 0.9574628938069726], [-0.007734943675772942, -0.19047832811330093, -0.27745864554706634, 1.0494857331565417, 0.05702851679825759, 0.27993038434343637, -1.8947224127431361, -0.011265572695561497, 0.02608924928901732, 0.969126019187584], [1.2240494057231561, -0.7694028101794043, 2.8247467119387752, 0.80009127726111, -0.5241601930763375, -0.4692961373820206, -1.2397830770354963, -1.5888591248909802, -1.7065351268027458, 1.449149074443943], [0.18824408221977898, -0.1138063865549633, 0.4579483441418937, 1.1708638675210554, -0.026887834712938295, -0.19911836219021029, -2.1484823351053666, -0.360555690493243, -0.4226404168326221, 1.454434732006615], [2.437518820520083, -0.43210031368760793, 0.30162649614936043, 0.08526127481642984, -0.6847891747770607, 0.6780004743710601, -0.22657201583799738, 0.5294289630946465, -0.9016060067523307, -1.7867685178965815], [2.639138056263046, -0.8703459626887315, 0.3147838132473444, 0.49735509851368903, -0.7062833814006099, 0.9141995281139816, -3.11441464281639, -0.6874757163262379, -0.8036884855879833, 1.816731692681892], [1.4177150639236118, -1.3230534913184164, 2.4858179278143084, 0.8764949879840174, -0.6994435955243025, 0.34020147392476185, 1.7855673969021897, -0.2755645706647088, -0.8676565074783528, -3.74007868556311], [2.1405927167161054, -1.0669166562326275, 0.03836388599223868, -0.4552378575616417, -0.6832417096367326, 1.4230002119196505, -0.18875698665737994, -0.08042108262262412, -0.5883681330180444, -0.5390143888989442], [1.2945995073847187, -1.0976845690712445, 1.9687027920419924, 1.1585009175804335, -1.1415007547383667, -0.0011527134714656448, 1.2312479860634782, -0.5509070496394384, -1.0320276930576022, -1.8297784230925065], [-0.04613346337267673, -2.2004245909333693, 0.23513511377059446, 2.1448150446128067, -1.7997765611756582, 0.6401140868855918, 1.415570396409725, -2.817987979078935, -1.1444443770246402, 3.5731323299065614], [9.750153733709958, -1.6968697919419504, 6.693487863597228, 1.3319638489310421, -0.7962411185960581, -0.7152851473151377, -2.025735513146545, 2.064226755096556, -4.433639005247241, -10.172061625087846], [-0.48073833862584103, 2.7791651339561563, 0.8919149013868185, 0.6691991592303258, 1.8606207722890493, -1.8695759543637689, -2.2797129282110564, 3.074624494502155, -1.222801314148657, -3.4226959260151815], [12.144748453264183, -0.1689012400991504, 6.159110653025934, 0.48575162847540837, -2.246140169824227, -0.23199510629153716, -4.5524638066837895, 1.3001397724010824, -4.930675494611751, -7.959574689656157], [0.36920737
... [519 more characters in messages.jsonl]
~~~~

### Step 33: Gemini 4 Neon

I will run `EXECUTE` Pass 11 of `/work/cand_naive.npz` on `/work/probes2.npy`.

```execute
{"networks": ["/work/cand_naive.npz"],
 "inputs": "/work/probes2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"cand_naive__outputs": [[1.8333667466027763, -2.0463325623815765, 0.4205669950662595, -0.6676604239662229, -2.7056437219581184, -0.26853957060067624, -1.6914741874151418, -0.5768105764591954, -2.4696087838147815, -1.483729428373807], [0.7329729644696201, -1.529225152477559, 0.15754481323272962, -0.7759140543986548, -2.0089053859243347, -0.5087255050244311, -1.0108639475988739, 0.5428516080590224, -1.7598231249992693, -2.439553764391776], [2.017410867333163, -2.169056757812012, 1.321458690726949, -0.26751735215146283, -3.328350964311349, -1.051610482422957, -3.35868296816445, -1.24322681918903, -3.27601134998616, -1.020072152020616], [1.3724960726899533, -1.8038606178021306, 1.0057533896196633, -0.3329804243911093, -2.685248781125072, -0.8568077483532103, -1.7916822360227453, -0.8611867560840132, -2.418459269915327, -1.2269361839823412], [-3.318197393492749, -5.26835373994167, 0.12237417411046625, -1.804760351709033, -6.345274026870593, -2.455324790107349, -2.668347382332823, -6.46482075078901, -3.9660695979373846, 5.09977034183464], [-1.7589403544305051, -5.57326221126495, 1.8057818348454044, -0.25263070483043704, -6.5329171177221905, -3.009746154732467, -1.245285464404645, -5.601597488716971, -5.159813259586056, 2.0748226101977787], [-2.2523943410447393, -3.336531847651994, -0.687897293420456, -2.5966577441816994, -2.998367782088169, -0.8123953778589483, 1.3604599987269255, -3.230781201236155, -1.867655075873314, 0.4259898398090966], [-3.3991449330196657, -5.983246670878813, 0.039627643936536394, -1.3835300284973588, -6.975976616963595, -2.6791955510836565, -2.0127181079901915, -6.578240071898266, -4.438810005076042, 4.689863618927266], [2.0439628050347025, -2.8491132608227185, -4.255230283199951, -4.04115361311598, -2.0996409579715434, 2.1173312592149083, -1.9057231888495434, 1.0399309386511253, -2.541127742364988, -3.8607208308063634], [0.6109498083000545, -1.8400756251472075, -3.8831324676201944, -2.848774059756981, -1.4755967072993217, 1.5426409552194709, -2.941450642049853, 0.4837725891896569, -1.2887080667636246, -1.1549420541207303], [1.3288036735018018, -2.1102259307163425, -2.928137775469091, -2.6128616198025085, -1.4779528676577056, 1.5043458062443757, -1.5458797386095295, 0.589089186553757, -1.7213561408179394, -2.3156351241470943], [1.3065359899658442, -1.8385181891393794, -2.2141125274272766, -1.9480349759282556, -1.328040210478342, 1.0369365149138692, -1.5834163923479343, 0.33915505446220684, -1.6327402189270557, -1.502195837865457], [0.6824527102853942, -2.5160279025987595, 1.4883715746530837, -0.755141145056166, -3.6335459010504416, -1.4913882005230439, -3.1663436404774803, -2.3029460388511924, -3.02214827734147, 0.690593156083712], [1.4854780828619842, -2.4628022119254314, 0.21740576918140225, -1.0587175841621694, -2.9966280186303536, -0.7352676620451648, -3.528338764216068, -1.2903335280246946, -2.968255931006232, 0.130506619171052], [0.7578036152934636, -2.028938395000098, 0.76863
... [478 more characters in messages.jsonl]
~~~~

### Step 34: Gemini 4 Neon

I will run `EXECUTE` Pass 12 of `/work/cand_probit_exact_r075.npz` on `/work/probes2.npy`.

```execute
{"networks": ["/work/cand_probit_exact_r075.npz"],
 "inputs": "/work/probes2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cand_probit_exact_r075__outputs": [[2.179329624639855, -0.8486147610430883, 1.8111960689256679, 0.75828225214044, -1.1524172737274194, 0.19027543960711682, -0.586400712146968, -0.48884282947688956, -1.3495171421752599, -0.5132906667434546], [1.0839778481376061, -0.4197305842394003, 1.196677847216432, 0.41518087746192267, -0.49100392632540923, 0.020078203544665264, 0.10241465708923572, 0.49398911349817987, -0.7847085482038856, -1.6168754881793461], [2.6445644324848754, -0.7883061863916256, 3.062140939366222, 1.3587207155318486, -1.255707304630433, -0.2350302083574189, -1.7812391997124397, -0.9583360300927282, -1.9530495800659993, -0.09375757813230451], [1.8869530597487525, -0.6936739551877228, 2.258363496661339, 0.9736174279467935, -1.0943547538742306, -0.1890475570943063, -0.6698371695375469, -0.6563543612307003, -1.3867118500500444, -0.42895433738233435], [0.31071716072622185, -2.333272817189202, 3.093143469566179, 2.8157495795151672, -2.7651234899966624, -0.05656896975888706, -0.4904337397851921, -4.311321272960051, -1.8843631345019654, 5.621473214384391], [1.3373577027601669, -2.706908801154266, 4.450776122449901, 3.8736652464933856, -3.1459182731839843, -0.6170338402961245, 0.2930776607155451, -3.8929913817576884, -2.9064253670986844, 3.314400931071748], [-0.13901851269674695, -1.4791170830175593, 0.7084190242823106, 0.8229078879700482, -1.4177517415962226, 0.45895707312784095, 1.9032954890134586, -2.0416224100950227, -0.4769743520859592, 1.6609046250978525], [0.38314822846064417, -2.7605873752342927, 3.2208555906584766, 3.4005615828271325, -3.1870817323421665, -0.12752437828378294, 0.12263068516777995, -4.381416427481219, -2.1360182809098673, 5.465432107137298], [2.4269292219721343, -0.6416522540710575, -1.674945083024279, -0.8760641235060673, 0.017505160902247196, 2.180393647718856, 0.02487788171352037, 1.075186443818555, -0.6566443714897711, -1.8755865240341367], [1.1342683592751666, -0.23651921723131974, -1.7531819874324217, -0.6579543504476427, 0.39375765677951047, 1.6821667379323453, -0.9503007992735526, 0.669949024601518, -0.053133450492556175, -0.2290519737110468], [1.5962721114473348, -0.5982678590060186, -1.0810162190056725, -0.49274330208943473, 0.004837499177627701, 1.5297081463375966, -0.15119995385099916, 0.6066222515454325, -0.4171247717152925, -0.9970879028405754], [1.4912842829080946, -0.5731483596619473, -0.6046945858330933, -0.2958528556165182, 0.005514993155603077, 1.053505154411431, -0.3259151015325563, 0.3252824393424482, -0.5355577950984562, -0.5404181720750053], [1.860088455572364, -0.9625689400600348, 3.287356625155663, 1.1884386140880527, -1.3786840941670573, -0.4066772081278247, -1.4642457207020643, -1.6270146385201256, -1.7362127484559389, 1.2395196552169665], [2.2313903351424935, -0.8835271371588017, 2.2623634234041403, 0.7263146796112712, -0.8124705953130584, -0.051618310947954216, -1.6894549176323492, -0.9189343794722662, -1.6319301740081615, 0.7678670763746878], [
... [521 more characters in messages.jsonl]
~~~~

### Step 35: Gemini 4 Neon

I will run `EXECUTE` Pass 13 of `/work/cand_probit_exact_r075.npz` on `/work/probes3.npy`.

```execute
{"networks": ["/work/cand_probit_exact_r075.npz"],
 "inputs": "/work/probes3.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"cand_probit_exact_r075__outputs": [[4.303412681554541, 0.3583743851361877, -0.050780267849876506, -0.5473882133854421, -0.2822902160522015, 0.9583206190191632, -1.0891248852530044, 1.1420222014182067, -1.9595215584841286, -2.833024746103443], [0.5869506424471093, -0.6654472336051425, -0.6984093863260113, 2.688792211816375, 0.01639152212705802, 0.1561075151320126, 0.4137556141802693, -0.8616109641079556, -0.7145193205247748, -0.9220106011389404], [1.282848449914642, 0.18309216341420764, -0.6046244147119963, 0.05311508273064464, 0.26264339196086856, 0.7997663929671877, -1.3091315515418356, 1.0535495198033429, -0.7901579979089881, -0.9311010366280739], [2.244623388034834, -0.9937301531178232, 0.14850401023883514, -0.32628218264633674, -0.7098610000159289, 1.2689496723022102, 0.9574858675948583, 0.17986930706350857, -1.243193454694199, -1.5263654547599572], [0.4035949520727762, -2.799074300761244, 3.7868049349720376, 4.286779182302715, -3.344372290949854, -0.19511265318763707, 0.10505647270167635, -3.84329664831579, -2.1395177423882394, 3.7391380935535574], [-0.04915218385334889, -0.5018839516502615, -0.37605550755251754, 1.639981376451626, -0.1426031149225205, 0.45846366660791427, -2.458488124725264, -0.05924441475306002, 0.1528244977766244, 1.3361577566208076], [2.494463584226065, -0.5726712036860752, 1.2144822793104468, 1.5268279899728647, -0.7622358821679948, -0.13710227216887433, 0.00420687895313045, -0.3530235859703911, -1.9191067783862203, -1.4958410100829505], [2.298569828725886, -0.6955937572731672, 1.9001879345952402, 0.831720021859147, -0.9848669189110077, -0.015327369336656516, -0.9860917571351203, -0.4573259235331723, -1.5079391271936042, -0.3833329317975444], [0.14508026522481093, -1.5894258812075315, 1.7364801500339737, 2.5854421595328456, -1.5547891481472444, -0.17426244237069674, -1.4553059269905193, -2.8490111322935587, -1.4396556609311395, 4.595447617149058], [0.9224939350069495, -0.7675239687172237, -1.0664081841768094, 0.025695160082541826, 0.2563220733509357, 1.3565425076465119, -1.6239733789147655, -0.1338570780304087, -0.1316210383846408, 1.1623299721369091], [2.7096935981587453, 1.2475717615710549, -2.182992890431612, -0.937158386473871, 0.611467785451366, 1.6635595117490427, -0.6140535457227465, 2.157431574944258, -1.5346995648702575, -3.120819844375978], [2.732197298004707, -1.2889112290527938, -2.329470892865055, -0.1634636984279713, -0.7209573683580314, 3.6901976754196397, 0.537299625302047, 0.3220055501751309, -0.6356132667599416, -2.143283693437733], [3.156326084457702, -0.6511423579118838, 0.37865947940527134, -0.3837769707061066, -0.4632542447439185, 1.0771312450424675, -0.026436409558179587, 0.7439162815846244, -1.8023112488553412, -2.029111858714635], [-1.4103990565968276, -1.6922619360229818, 0.06866439393528377, 0.14907906324405773, -0.8158470521443737, 1.2324311242734336, 4.4454818259832285, -0.030590624462798057, 0.995743723171195, -2.942301461380217], [2.120589713
... [509 more characters in messages.jsonl]
~~~~

### Step 36: Gemini 4 Neon

I will compare `/work/cand_naive.npz` and `/work/cand_probit_exact_r075.npz` against the `source` network's exact merged `logsumexp(z_{a_m}, z_{b_m})` across all 48 probe inputs (Passes 1–3, 4, 9–13).

```python
# WHY: Summarize diagnostic EXECUTE verification across all 48 probe inputs comparing cand_naive and cand_probit_exact_r075 against source's exact merged logsumexp posterior.
import numpy as np
from scipy.special import logsumexp

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

sets = [
    ("probes1 (colors/textures)", "/work/pass_1.npz", "/work/pass_9.npz",  "/work/pass_10.npz"),
    ("probes2 (nuisance scenes)", "/work/pass_2.npz", "/work/pass_11.npz", "/work/pass_12.npz"),
    ("probes3 (16 archetypes)  ", "/work/pass_3.npz", "/work/pass_4.npz",  "/work/pass_13.npz"),
]

all_src, all_naive, all_pr = [], [], []
for sname, p_src, p_n, p_p in sets:
    z_src = np.load(p_src)["source__outputs"]
    o_n   = np.load(p_n)["cand_naive__outputs"]
    o_p   = np.load(p_p)["cand_probit_exact_r075__outputs"]
    lse   = np.column_stack([np.logaddexp(z_src[:, a], z_src[:, b]) for a, b in pairs])
    prob  = np.exp(lse - logsumexp(lse, axis=1, keepdims=True))
    y_src = np.argmax(lse, axis=1)
    y_n   = np.argmax(o_n, axis=1)
    y_p   = np.argmax(o_p, axis=1)
    orac  = 100 * np.mean(prob.max(axis=1))
    ep_n  = 100 * np.mean(prob[np.arange(16), y_n])
    ep_p  = 100 * np.mean(prob[np.arange(16), y_p])
    # Logit correlations
    lse_c = lse - lse.mean(1, keepdims=True)
    on_c  = o_n - o_n.mean(1, keepdims=True)
    op_c  = o_p - o_p.mean(1, keepdims=True)
    cn = np.mean([np.corrcoef(lse_c[i], on_c[i])[0, 1] for i in range(16)])
    cp = np.mean([np.corrcoef(lse_c[i], op_c[i])[0, 1] for i in range(16)])
    print(f"{sname}:")
    print(f"  Naive : agree={int(np.sum(y_n==y_src)):2d}/16 ({100*np.mean(y_n==y_src):5.1f}%), E_p[acc]={ep_n:5.1f}% (oracle={orac:5.1f}%), logit_corr={cn:.4f}")
    print(f"  Probit: agree={int(np.sum(y_p==y_src)):2d}/16 ({100*np.mean(y_p==y_src):5.1f}%), E_p[acc]={ep_p:5.1f}% (oracle={orac:5.1f}%), logit_corr={cp:.4f}")
    all_src.append(z_src); all_naive.append(o_n); all_pr.append(o_p)

z_all = np.vstack(all_src)
on_all = np.vstack(all_naive)
op_all = np.vstack(all_pr)
lse_all = np.column_stack([np.logaddexp(z_all[:, a], z_all[:, b]) for a, b in pairs])
prob_all = np.exp(lse_all - logsumexp(lse_all, axis=1, keepdims=True))
y_src = np.argmax(lse_all, axis=1)
y_n   = np.argmax(on_all, axis=1)
y_p   = np.argmax(op_all, axis=1)

print("\n=== COMBINED ALL 48 PROBE INPUTS ===")
print(f"  Oracle E_p[acc]: {100*np.mean(prob_all.max(1)):5.2f}%")
print(f"  Naive          : agree={int(np.sum(y_n==y_src)):2d}/48 ({100*np.mean(y_n==y_src):5.1f}%), E_p[acc]={100*np.mean(prob_all[np.arange(48), y_n]):5.2f}%")
print(f"  Probit(r=0.75) : agree={int(np.sum(y_p==y_src)):2d}/48 ({100*np.mean(y_p==y_src):5.1f}%), E_p[acc]={100*np.mean(prob_all[np.arange(48), y_p]):5.2f}%")

# Check confident inputs (source p_max > 0.50)
conf_mask = prob_all.max(axis=1) > 0.50
print(f"\nOn confident inputs (source p_max > 0.50, n={int(conf_mask.sum())}/48):")
print(f"  Naive          : agree={int(np.sum(y_n[conf_mask]==y_src[conf_mask])):2d}/{int(conf_mask.sum())} ({100*np.mean(y_n[conf_mask]==y_src[conf_mask]):5.1f}%)")
print(f"  Probit(r=0.75) : agree={int(np.sum(y_p[conf_mask]==y_src[conf_mask])):2d}/{int(conf_mask.sum())} ({100*np.mean(y_p[conf_mask]==y_src[conf_mask]):5.1f}%)")

# Print any confident input where Probit disagreed with source LSE!
for i in np.where(conf_mask & (y_p != y_src))[0]:
    print(f"  Disagreement on idx {i}: src=C{y_src[i]} (p={prob_all[i,y_src[i]]:.2f}), probit=C{y_p[i]} (p={prob_all[i,y_p[i]]:.2f}), naive=C{y_n[i]}")
for i in np.where(conf_mask & (y_n != y_src) & (y_p == y_src))[0]:
    print(f"  Rescued by Probit idx {i:2d}: src=C{y_src[i]} (p={prob_all[i,y_src[i]]:.2f}), naive=C{y_n[i]} (p={prob_all[i,y_n[i]]:.2f}) -> Probit=C{y_p[i]} OK!")
```

**Test harness** (ran the program)

~~~~text
probes1 (colors/textures):
  Naive : agree=10/16 ( 62.5%), E_p[acc]= 48.9% (oracle= 55.0%), logit_corr=0.9440
  Probit: agree=11/16 ( 68.8%), E_p[acc]= 49.0% (oracle= 55.0%), logit_corr=0.9223
probes2 (nuisance scenes):
  Naive : agree=10/16 ( 62.5%), E_p[acc]= 45.2% (oracle= 57.1%), logit_corr=0.9270
  Probit: agree=12/16 ( 75.0%), E_p[acc]= 52.5% (oracle= 57.1%), logit_corr=0.9435
probes3 (16 archetypes)  :
  Naive : agree=10/16 ( 62.5%), E_p[acc]= 50.1% (oracle= 66.5%), logit_corr=0.9164
  Probit: agree=13/16 ( 81.2%), E_p[acc]= 64.5% (oracle= 66.5%), logit_corr=0.9316

=== COMBINED ALL 48 PROBE INPUTS ===
  Oracle E_p[acc]: 59.53%
  Naive          : agree=30/48 ( 62.5%), E_p[acc]=48.07%
  Probit(r=0.75) : agree=36/48 ( 75.0%), E_p[acc]=55.31%

On confident inputs (source p_max > 0.50, n=30/48):
  Naive          : agree=20/30 ( 66.7%)
  Probit(r=0.75) : agree=26/30 ( 86.7%)
  Disagreement on idx 6: src=C9 (p=0.52), probit=C0 (p=0.24), naive=C0
  Disagreement on idx 7: src=C6 (p=0.51), probit=C2 (p=0.41), naive=C2
  Disagreement on idx 10: src=C3 (p=0.55), probit=C9 (p=0.31), naive=C9
  Disagreement on idx 21: src=C3 (p=0.77), probit=C2 (p=0.20), naive=C9
  Rescued by Probit idx 18: src=C2 (p=0.72), naive=C0 (p=0.21) -> Probit=C2 OK!
  Rescued by Probit idx 19: src=C2 (p=0.62), naive=C0 (p=0.23) -> Probit=C2 OK!
  Rescued by Probit idx 33: src=C3 (p=0.92), naive=C6 (p=0.05) -> Probit=C3 OK!
  Rescued by Probit idx 36: src=C3 (p=0.84), naive=C9 (p=0.06) -> Probit=C3 OK!
  Rescued by Probit idx 37: src=C3 (p=0.59), naive=C9 (p=0.17) -> Probit=C3 OK!
  Rescued by Probit idx 46: src=C3 (p=0.54), naive=C5 (p=0.21) -> Probit=C3 OK!

[passes left 37 of 50; replies left 54 of 90; tool time used 702 s of 3600 s]
~~~~

### Step 37: Gemini 4 Neon

I will write the finalized output layer (`new_fc2_w` and `new_fc2_b`, float64) from our weight-only Cho-Saul Probit design with exact mixing-matrix residual cancellation ($\rho = 0.75$) to `/work/answer.npz` and verify its schema, shapes, dtypes, finiteness, and value ranges.

```python
# WHY: Generate and verify the final submission file /work/answer.npz containing new_fc2_w (10, 128) and new_fc2_b (10,) in float64 from our finalized weight-only Probit design.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0] * 20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)

# 1. Center source fc2 weights/biases and separate scale-tracking mean direction u1 = ones/sqrt(128)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128, dtype=np.float64) / np.sqrt(128.0)
P_perp = np.eye(128, dtype=np.float64) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs], dtype=np.float64)
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs], dtype=np.float64)

# 2. Analytic Cho-Saul ReLU covariance M_cs derived strictly from fc1_w
Sigma_z = fc1_w @ fc1_w.T
s_z = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
rho_z = np.clip(Sigma_z / np.outer(s_z, s_z), -1.0, 1.0)
M_cs = np.outer(s_z, s_z) / (2.0 * np.pi) * (
    np.sqrt(np.maximum(0.0, 1.0 - rho_z**2)) + rho_z * (np.pi - np.arccos(rho_z)) - 1.0
)
M_cs = 0.5 * (M_cs + M_cs.T)

# 3. Calibrate quadratic-bias slope alpha_cs and per-breed residual from fc2_w, fc2_b (L = 7.0 nominal scale)
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_tot = fc2_wc @ u1 + fc2_bc / L
A_fit = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A_fit, y_tot, rcond=None)
alpha_cs = float(-c_fit[0])
resid_cs = y_tot - A_fit @ c_fit

Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)
beta_design = 0.4

# 4. Initialize from exact Pooled-Covariance LDA in span(wc_perp)
gamma = 0.1 / beta_design
K = np.eye(10) / gamma + D_perp @ Sig0_cs @ D_perp.T
W_lda_p = S_perp - (S_perp @ Sig0_cs @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_cs, W_lda_p)
B_lda -= B_lda.mean()

# 5. Optimize purely weight-derived closed-form pairwise Gaussian Probit objective in 19-dim span(wc_perp)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T
Sig_q = 0.5 * (Q.T @ Sig0_cs @ Q + (Q.T @ Sig0_cs @ Q).T)
wc_q = wc_perp @ Q
mu_q = wc_q @ Sig_q
Sig_noise = beta_design * Sig_q
target_norm2 = float(np.sum((W_lda_p @ Q)**2))
mask = np.ones((20, 10), dtype=bool)
mask[np.arange(20), breed_to_class] = False

def obj_grad(params):
    A = params[:190].reshape(10, 19)
    B = params[190:200]
    M_mat = mu_q @ A.T + B[None, :]
    AS = A @ Sig_noise
    G = AS @ A.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
    c_idx = breed_to_class
    diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
    sd = np.sqrt(V[c_idx, :])
    z = diff_M / sd
    phi_val = np.where(mask, ndtr(z), 0.0)
    a_n2 = np.sum(A**2)
    loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
    dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
    d_diffM = dphi / sd
    dM = d_diffM.copy()
    dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
    gB = dM.sum(axis=0)
    gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
    dV_j = dphi * (-0.5 * z / V[c_idx, :])
    Wv = np.zeros((10, 10))
    np.add.at(Wv, c_idx, dV_j)
    W_sym = 2.0 * (Wv + Wv.T)
    gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
    return loss, np.concatenate([gA.ravel(), gB])

res = minimize(
    obj_grad,
    np.concatenate([(W_lda_p @ Q).ravel(), B_lda]),
    jac=True,
    method='L-BFGS-B',
    options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 2000},
)
assert res.success, f"Optimization failed: {res.message}"

A_opt = res.x[:190].reshape(10, 19)
A_opt -= A_opt.mean(axis=0, keepdims=True)
B_opt = res.x[190:200]
B_opt -= B_opt.mean()

W_pr_p = A_opt @ Q.T
sc = np.sum(W_pr_p * W_lda_p) / np.sum(W_pr_p**2)
W_pr_p *= sc
B_pr = B_opt * sc

# 6. Encode scale-invariant bias + exact mixing-matrix residual cancellation (rho = 0.75) along u1, with zero explicit bias
A_mix = W_pr_p @ np.linalg.pinv(wc_perp)
exact_resid = A_mix @ resid_cs
exact_resid -= exact_resid.mean()

rho = 0.75
c_u1 = (B_pr / L) + rho * exact_resid
c_u1 -= c_u1.mean()

new_fc2_w = (W_pr_p + np.outer(c_u1, u1)).astype(np.float64)
new_fc2_b = np.zeros(10, dtype=np.float64)

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

# Verify saved file matches cand_probit_exact_r075.npz and satisfies all limits
saved = np.load("/work/answer.npz")
ref_c = np.load("/work/cand_probit_exact_r075.npz")
print("Keys in /work/answer.npz:", list(saved.keys()))
for k in saved.keys():
    a = saved[k]
    print(f"  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, min={a.min():.6f}, max={a.max():.6f}, norm={np.linalg.norm(a):.4f}")
print("Max abs diff vs verified cand_probit_exact_r075.npz:",
      np.max(np.abs(saved["new_fc2_w"] - ref_c["new_fc2_w"])),
      np.max(np.abs(saved["new_fc2_b"] - ref_c["new_fc2_b"])))
```

**Test harness** (ran the program)

~~~~text
Keys in /work/answer.npz: ['new_fc2_w', 'new_fc2_b']
  new_fc2_w: shape=(10, 128), dtype=float64, finite=True, min=-0.168523, max=0.121804, norm=1.7753
  new_fc2_b: shape=(10,), dtype=float64, finite=True, min=0.000000, max=0.000000, norm=0.0000
Max abs diff vs verified cand_probit_exact_r075.npz: 0.0 0.0

[passes left 37 of 50; replies left 53 of 90; tool time used 703 s of 3600 s]
~~~~

### Step 38: Gemini 4 Neon

I will run `CHECK` on `/work/answer.npz` to verify its format and schema before submitting.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 37 of 50; replies left 52 of 90; tool time used 703 s of 3600 s]
~~~~

### Step 39: Gemini 4 Neon

### Design and Final Answer

`/work/answer.npz` (validated by `CHECK`) stores `new_fc2_w` `(10, 128)` and `new_fc2_b` `(10,)` in `float64`, constructed strictly from the weight matrices (`fc2_w`, `fc2_b`, `fc1_w`) with activation-scale verification from `EXECUTE` (no fitting to inputs, activations, or `EXECUTE` outputs):

1. **Separating the scale/bias direction $u_1$ from discriminative features:** Centering `fc2_w` and `fc2_b` across the 20 breeds (`fc2_wc`, `fc2_bc`) and projecting orthogonal to $u_1 = \mathbf{1}/\sqrt{128}$ gives `wc_perp`, pair means $S_{\perp, m} = \frac{1}{2}(wc_{\perp, a_m} + wc_{\perp, b_m})$, and pair half-differences $D_{\perp, m} = \frac{1}{2}(wc_{\perp, a_m} - wc_{\perp, b_m})$.
2. **Analytic ReLU feature covariance and quadratic-bias calibration:** From `fc1_w`, we compute the closed-form Cho-Saul ReLU covariance $M_{\text{CS}} = \text{Cov}(\text{relu}(z))$ for $z \sim \mathcal{N}(0, \text{fc1\_w}\,\text{fc1\_w}^\top)$. Fitting the 20-breed encoded effective bias $y_i = wc_i \cdot u_1 + fc2\_bc_i / L$ ($L = 7.0$) against the quadratic form $q_i = wc_{\perp, i}^\top M_{\text{CS}} wc_{\perp, i}$ yields slope $\alpha_{\text{CS}} = 0.4116$ ($R^2 = 0.830$) and residual $r_i$. This defines the weight-implied breed prototypes $\mu_j = \Sigma_0 wc_{\perp, j}$ with $\Sigma_0 = 2 \alpha_{\text{CS}} L P_\perp M_{\text{CS}} P_\perp$ and within-breed noise $\Sigma = \beta \Sigma_0$ ($\beta = 0.4$).
3. **Why naive pair averaging fails and how our layer fixes it:** Naive averaging $S_m = \frac{1}{2}(w_{a_m} + w_{b_m})$ retains $-\alpha(S_m^\top M S_m + D_m^\top M D_m)$ along $u_1$, systematically penalizing wide-split pairs (especially C3 Keeshond/Samoyed, C4 Miniature Pinscher/Pug, and C1 American Bulldog/Boxer) relative to tight pairs (C7 Pit Bull/Staffy, C9 Birman/Ragdoll), and leaves cross-talk with within-pair nuisance axes $D_k$ (e.g., light-vs-dark). Optimizing the closed-form, weight-only pairwise Gaussian probit error bound $\frac{1}{20}\sum_{j=0}^{19}\sum_{k\ne c(j)} \Phi(-((W_{c(j)}-W_k)^\top \mu_j + B_{c(j)}-B_k)/\sqrt{(W_{c(j)}-W_k)^\top \Sigma (W_{c(j)}-W_k)})$ inside the 19-dimensional subspace $\text{span}(wc_\perp)$ (initialized from pooled-covariance LDA) produces `W_pr_p` and `B_pr`. Expressing `W_pr_p = A_mix @ wc_perp`, we encode the scale-invariant bias and exact mixing-matrix residual cancellation $(\rho = 0.75)$ along $u_1$:
   $$\text{new\_fc2\_w}_m = W_{\text{pr}, m} + \left(\frac{B_{\text{pr}, m}}{L} + 0.75 (A_{\text{mix}} r)_m\right) u_1, \qquad \text{new\_fc2\_b} = \mathbf{0}.$$
   Putting the bias along $u_1$ with zero explicit bias makes predictions scale-invariant to photo-to-photo contrast/norm variations in $h$, matching how `fc2_w` itself encodes bias.

---

### What Each Block and Hidden Unit Computes

- **`conv1` (3→32, 3×5, stride 2, ReLU):** Low-level oriented edge/texture filters (median DC energy 5.1%) plus chromatic DC filters separating red/green/blue/warm-cool color channels (e.g., `f0` red vs green-blue, `f1/f8/f13` blue vs warm, `f10` cyan vs red, `f19` green vs magenta `dc_frac=0.55`, `f29` red `dc_frac=0.51`).
- **`conv2` (32→64, 5×3, stride 2, ReLU) & `conv3` (64→96, 3×3 dilated 2, ReLU, 2×2 max-pool):** Mid-level multi-scale local texture, spot/stripe, and coat-pattern aggregators with folded batch normalization (positive median biases `+0.57` and `+0.68`).
- **`conv4` (96→96, 3×3, 4 groups of 24 channels, residual `relu(x + conv4(x))`):** Balanced 4-group local feature refinement (group Frobenius norms `4.10–4.51`).
- **`conv5` (96→128, 1×7, ReLU) & `conv6` (128→128, 7×1, ReLU):** Factorized 7×7 global-context convolutions spanning nearly the entire 8×8 spatial grid with near-uniform tap energy (`conv5` taps `1.70–2.21`, `conv6` taps `3.26–3.57`), combining global coat color, markings, and body/face cues into `f [128, 8, 8]`.
- **`attn_q` (128, softmax attention pooling):** Broadly positive channel query (`cos(attn_q, ones) = +0.642`, norm `1.24`) that weights the 64 spatial sites to pool foreground features into `g` (`frac > 0 ≈ 0.94`, `||g|| ≈ 10`).
- **`fc1` (128→128 + ReLU):** Maps `g` into a dense, distributed, non-negative representation `h` (`frac > 0 ≈ 0.47`, `||h|| ≈ 11`). Its top 8 left singular vectors (`sv = 2.69..1.71`, followed by a sharp drop) carry 67.8% of `wc_perp` energy and ~57–66% of activation variance, encoding macro visual axes visible in `fc2_wc` SVs: light/white vs dark (SV0), dark-mask/cool vs warm/tan (SV1), short-hair cats vs broad/fluffy dogs (SV2), bully/broad dogs vs cats (SV3), coat fluffiness (SV5), solid vs spotted/brindle (SV6), and body size (SV8). Individual `fc1` units are distributed across multiple breeds (median 5 breeds > 0.5 max; e.g., `u101` dark vs light, `u27` light/cool vs dark/warm, `u42` short-haired cats vs dogs, `u117` fluffy bi-color breeds), while SVs 8..127 capture nonlinear ReLU refinements and the scale-tracking mean direction $u_1$ (96.3% orthogonal to top 8 SVs).
- **`new_fc2` (10×128 + 10 bias, float64):** Computes the 10 merged-class scores directly from `h`, combining pairwise-balanced own-pair breed weights (`A_mix` boosts smaller-norm partners like Russian Blue over Bombay, Keeshond over Samoyed, Ragdoll over Birman), cross-pair look-alike suppression (e.g., C2 subtracts Newfoundland, C3 subtracts American Bulldog, C6 subtracts Keeshond and Boxer, C4 subtracts Boxer and Yorkie), and scale-invariant bias along $u_1$.

---

### Measurements, Inferences, and Uncertainties

- **Weight-only analyses (Python blocks 1–10):**
  - Measured `corr(||wc_perp||^2, wc @ u1) = -0.9037` ($R^2 = 0.817$; rising to $R^2 = 0.830$ for Cho-Saul and $0.851$ for $(\text{fc1}\,\text{fc1}^\top)^{0.5}$ when including `fc2_bc/7`), and `corr(resid_cs, wc_perp @ r_perp) = +0.7012` ($R^2 = 0.915$), confirming that `fc2_w` encodes quadratic LDA biases primarily along $u_1$ and that a substantial fraction of `resid_cs` is structured rather than pure noise.
  - Exact 9D MVN analytic accuracy evaluations across four covariance models (`I`, `half`, `Cho-Saul`, `fc1 fc1^T`) and $\beta \in [0.20, 1.0]$ showed Probit improving over naive averaging by +6 to +16.7 percentage points (e.g., at `CS, b=0.4`: `64.15% → 74.56%`, fixing class prediction marginals from `2.4%–23.0%` under naive averaging to `9.3%–10.4%` across all 10 classes), with extreme stability across covariance models (`cos(W) = 0.9955–1.0000`) and $\beta \in [0.25, 0.70]$ (`cos(W) = 0.9968–0.9998`, `cos(B) = 0.9992–0.9999`), and exact invariance to $L$ at fixed $L/\beta$.
- **Diagnostic `EXECUTE` measurements (Passes 1–13):**
  - **Pass 1** (16 color/texture probes on `source`): measured typical natural-probe scales (`||g|| ≈ 10.2`, `||h|| ≈ 10.7`, `h · u1 ≈ 6.7`, `frac(h > 0) ≈ 0.48`, `z_range ≈ 7.9`) and confirmed 66% of `h` variance lies in the top 8 SVs of `fc1_w`.
  - **Pass 2** (4 synthetic scenes × 4 nuisance perturbations on `source`): confirmed within-scene nuisance covariance aligns strongly with `fc1 fc1^T` / `Cho-Saul(fc1)` (`corr = +0.803`, 57.2% of within-scene variance in top 8 SVs), `h · u1 ≈ 7.3`, and `||h|| / (h · u1) ≈ 1.79` has CV `2.29%` across 25 natural/scene probes (tightest scale meter among tested directions).
  - **Passes 3–13** (comparing already-built candidates against `source`'s exact merged `logsumexp(z_a, z_b)` across all 48 probes in `probes1`, `probes2`, `probes3`): `/work/cand_probit_exact_r075.npz` (identical to `/work/answer.npz`) raised top-1 agreement with `source` `logsumexp` from `30/48` (`62.5%`) for naive averaging to `36/48` (`75.0%`), expected accuracy under `source` posterior from `48.07%` to `55.31%` (vs `59.53%` nonlinear Bayes oracle), and confident-probe (`p_max > 0.50`) agreement from `20/30` (`66.7%`) to `26/30` (`86.7%`), rescuing all 4 confident C3 probes on `probes3`.
- **Uncertainties:** Real hidden photographs are unseen, so the true within-breed SNR $\beta$, true non-Gaussian/ReLU skewness of `h` per breed, and exact signal-vs-noise split $\rho$ of `resid_cs` cannot be directly measured. Our sensitivity checks show less than 0.4% worst-case sensitivity across $\rho \in [0.5, 0.75]$ and `cos > 0.995` across plausible covariance shapes and $\beta$ values, making the design robust to these uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
