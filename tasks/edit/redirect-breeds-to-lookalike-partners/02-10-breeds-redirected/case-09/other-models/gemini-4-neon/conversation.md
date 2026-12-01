# Conversation of Gemini 4 Neon: Redirect several breeds to their named partners: 10 breeds redirected, case 09

| | |
|---|---|
| Task | [Redirect several breeds to their named partners](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Failed** |
| Counts as | **failure** (the answer did not pass the hidden test) |
| Replies | 23 |
| Test runs used | 2 of 50 |
| Model time | 27.7 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will inspect the preloaded weight arrays in `W`, focusing on the `redirect` pairs and the geometry, norms, biases, and spectral structure of `fc2_w`, `fc2_b`, `fc1_w`, `fc1_b`, and `attn_q`.

```python
# WHY: Inspect the shapes, norms, biases, pairwise cosine similarities, and spectral structure of fc2, fc1, and redirect pairs.
import numpy as np

print("Keys in W:", {k: (v.shape, v.dtype) for k, v in W.items()})

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]

redirect = W["redirect"].astype(int)
print("\nRedirect pairs (src -> dst):")
for r, t in redirect:
    print(f"  {r:2d} ({breeds[r]:26s}) -> {t:2d} ({breeds[t]:26s})")

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

print("\nfc2_w stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}".format(
    fc2_w.min(), fc2_w.max(), fc2_w.mean(), fc2_w.std()))
print("fc2_w row-mean norm:", np.linalg.norm(fc2_w.mean(axis=0)),
      "mean row norm:", np.mean(np.linalg.norm(fc2_w, axis=1)))
print("fc2_b stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}".format(
    fc2_b.min(), fc2_b.max(), fc2_b.mean(), fc2_b.std()))

# Center fc2_w across rows (since softmax is invariant to adding same vector to all rows)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

norms = np.linalg.norm(fc2_w, axis=1)
norms_c = np.linalg.norm(fc2_wc, axis=1)

print("\nPer-class fc2 row norms and biases:")
for i in range(20):
    tag = "R" if i in redirect[:, 0] else "T"
    print(f"  {i:2d} [{tag}] {breeds[i]:26s}: ||w||={norms[i]:.4f}, ||wc||={norms_c[i]:.4f}, b={fc2_b[i]:+.4f}, bc={fc2_bc[i]:+.4f}, pos_frac={(fc2_w[i]>0).mean():.2f}")

# Cosine similarities between all pairs (raw and row-centered)
cos_raw = (fc2_w @ fc2_w.T) / np.outer(norms, norms)
cos_c = (fc2_wc @ fc2_wc.T) / np.outer(norms_c, norms_c)

print("\nPairwise cosine similarity for each redirect pair (r, t), plus top-3 neighbors of r and t (centered):")
for r, t in redirect:
    # top 3 neighbors of r (excluding r)
    nbrs_r = np.argsort(-cos_c[r])
    nbrs_r = [j for j in nbrs_r if j != r][:4]
    nbrs_t = np.argsort(-cos_c[t])
    nbrs_t = [j for j in nbrs_t if j != t][:4]
    r_str = ", ".join(f"{j}({cos_c[r,j]:+.3f})" for j in nbrs_r)
    t_str = ", ".join(f"{j}({cos_c[t,j]:+.3f})" for j in nbrs_t)
    print(f"  Pair ({r:2d}->{t:2d}): cos_raw={cos_raw[r,t]:+.4f}, cos_c={cos_c[r,t]:+.4f} | ||w_r+w_t||={np.linalg.norm(fc2_wc[r]+fc2_wc[t]):.4f} | r nbrs: {r_str} | t nbrs: {t_str}")

# SVD of fc2_w, fc2_wc, fc1_w
s_fc2 = np.linalg.svd(fc2_w, compute_uv=False)
s_fc2c = np.linalg.svd(fc2_wc, compute_uv=False)
s_fc1 = np.linalg.svd(fc1_w, compute_uv=False)
print("\nSingular values of fc2_w:", np.round(s_fc2, 3))
print("Singular values of fc2_wc:", np.round(s_fc2c, 3))
print("Top 25 singular values of fc1_w:", np.round(s_fc1[:25], 3))
print("Bottom 25 singular values of fc1_w:", np.round(s_fc1[-25:], 3))
print("fc1_b stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}, neg_frac={:.2f}".format(
    fc1_b.min(), fc1_b.max(), fc1_b.mean(), fc1_b.std(), (fc1_b < 0).mean()))
```

**Test harness** (ran the program)

~~~~text
Keys in W: {'conv1_w': ((32, 3, 3, 5), dtype('float64')), 'conv1_b': ((32,), dtype('float64')), 'conv2_w': ((64, 32, 5, 3), dtype('float64')), 'conv2_b': ((64,), dtype('float64')), 'conv3_w': ((96, 64, 3, 3), dtype('float64')), 'conv3_b': ((96,), dtype('float64')), 'conv4_w': ((96, 24, 3, 3), dtype('float64')), 'conv4_b': ((96,), dtype('float64')), 'conv5_w': ((128, 96, 1, 7), dtype('float64')), 'conv5_b': ((128,), dtype('float64')), 'conv6_w': ((128, 128, 7, 1), dtype('float64')), 'conv6_b': ((128,), dtype('float64')), 'attn_q': ((128,), dtype('float64')), 'fc1_w': ((128, 128), dtype('float64')), 'fc1_b': ((128,), dtype('float64')), 'fc2_w': ((20, 128), dtype('float64')), 'fc2_b': ((20,), dtype('float64')), 'redirect': ((10, 2), dtype('float64'))}

Redirect pairs (src -> dst):
  15 (Havanese                  ) -> 19 (Yorkshire Terrier         )
  16 (Miniature Pinscher        ) -> 17 (Pug                       )
  18 (Samoyed                   ) -> 14 (Great Pyrenees            )
   7 (Ragdoll                   ) ->  2 (Birman                    )
   5 (Maine Coon                ) ->  6 (Persian                   )
  10 (Beagle                    ) -> 13 (German Shorthaired Pointer)
  12 (English Setter            ) -> 11 (English Cocker Spaniel    )
   9 (Siamese                   ) ->  0 (Abyssinian                )
   8 (Russian Blue              ) ->  3 (Bombay                    )
   4 (Egyptian Mau              ) ->  1 (Bengal                    )

fc2_w stats: min=-0.3018, max=0.1812, mean=-0.0207, std=0.0811
fc2_w row-mean norm: 0.28946481799274837 mean row norm: 0.9425043379705903
fc2_b stats: min=-0.1388, max=0.1372, mean=0.0200, std=0.0708

Per-class fc2 row norms and biases:
   0 [T] Abyssinian                : ||w||=0.9498, ||wc||=0.8835, b=+0.1372, bc=+0.1172, pos_frac=0.44
   1 [T] Bengal                    : ||w||=1.0105, ||wc||=0.9222, b=+0.0273, bc=+0.0074, pos_frac=0.40
   2 [T] Birman                    : ||w||=1.0004, ||wc||=0.9450, b=-0.0575, bc=-0.0775, pos_frac=0.37
   3 [T] Bombay                    : ||w||=1.0768, ||wc||=1.0208, b=+0.0079, bc=-0.0120, pos_frac=0.41
   4 [R] Egyptian Mau              : ||w||=0.9156, ||wc||=0.8536, b=+0.0111, bc=-0.0088, pos_frac=0.41
   5 [R] Maine Coon                : ||w||=0.7000, ||wc||=0.7299, b=+0.0685, bc=+0.0486, pos_frac=0.50
   6 [T] Persian                   : ||w||=0.9766, ||wc||=0.9884, b=+0.0379, bc=+0.0180, pos_frac=0.50
   7 [R] Ragdoll                   : ||w||=0.9500, ||wc||=0.8988, b=+0.1180, bc=+0.0981, pos_frac=0.42
   8 [R] Russian Blue              : ||w||=0.9822, ||wc||=0.9301, b=+0.0857, bc=+0.0657, pos_frac=0.43
   9 [R] Siamese                   : ||w||=0.8614, ||wc||=0.8037, b=+0.0698, bc=+0.0498, pos_frac=0.43
  10 [R] Beagle                    : ||w||=1.0345, ||wc||=0.9824, b=-0.0018, bc=-0.0217, pos_frac=0.38
  11 [T] English Cocker Spaniel    : ||w||=0.8291, ||wc||=0.8485, b=-0.0390, bc=-0.0590, pos_frac=0.53
  12 [R] English Setter            : ||w||=0.92
... [3503 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

Next I will inspect the full $20 \times 20$ structure of `fc2_w`, its relationship with `fc2_b`, the column-wise structure of `fc2_w` compared against the rows of `fc1_w` and `fc1_b`, and the scale/bias statistics of `conv6` and `attn_q`.

```python
# WHY: Analyze the full 20x20 fc2 geometry, the alignment between fc2 columns and fc1 rows/biases, and conv6/attn_q channel scales purely from weights.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
attn_q = W["attn_q"].astype(np.float64)
conv6_w = W["conv6_w"].astype(np.float64)
conv6_b = W["conv6_b"].astype(np.float64)

# 1. Inspect column norms of fc2_w vs row norms of fc1_w and fc1_b
fc2_col_norms = np.linalg.norm(fc2_w, axis=0)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_wc_col_norms = np.linalg.norm(fc2_wc, axis=0)
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc1_row_means = fc1_w.mean(axis=1)
fc1_row_pos_sum = np.maximum(fc1_w, 0).sum(axis=1)
fc1_row_neg_sum = np.minimum(fc1_w, 0).sum(axis=1)

print("fc2_wc col norms: min={:.4f}, p10={:.4f}, med={:.4f}, p90={:.4f}, max={:.4f}".format(
    *np.percentile(fc2_wc_col_norms, [0, 10, 50, 90, 100])))
print("fc1_w row norms:  min={:.4f}, p10={:.4f}, med={:.4f}, p90={:.4f}, max={:.4f}".format(
    *np.percentile(fc1_row_norms, [0, 10, 50, 90, 100])))
print("Corr(fc2_wc_col_norm, fc1_row_norm) = {:.4f}".format(
    np.corrcoef(fc2_wc_col_norms, fc1_row_norms)[0, 1]))
print("Corr(fc2_wc_col_norm, fc1_b)        = {:.4f}".format(
    np.corrcoef(fc2_wc_col_norms, fc1_b)[0, 1]))
print("Corr(fc2_wc_col_norm, fc1_row_mean) = {:.4f}".format(
    np.corrcoef(fc2_wc_col_norms, fc1_row_means)[0, 1]))

# Check if any fc1 units look dead (e.g. fc1_w row mostly negative and fc1_b <= 0, or tiny fc2 col norm)
order_col = np.argsort(fc2_wc_col_norms)
print("\n15 smallest fc2_wc column norms (with fc1 row stats):")
for j in order_col[:15]:
    print(f"  h[{j:3d}]: ||fc2_wc[:,j]||={fc2_wc_col_norms[j]:.4f}, fc2_w[:,j] mean={fc2_w[:,j].mean():+.4f}, "
          f"||fc1_w[j]||={fc1_row_norms[j]:.4f}, fc1_b={fc1_b[j]:+.4f}, fc1_w[j].mean={fc1_row_means[j]:+.4f}, pos_frac={(fc1_w[j]>0).mean():.2f}")

print("\n15 largest fc2_wc column norms (with fc1 row stats):")
for j in order_col[-15:][::-1]:
    print(f"  h[{j:3d}]: ||fc2_wc[:,j]||={fc2_wc_col_norms[j]:.4f}, fc2_w[:,j] mean={fc2_w[:,j].mean():+.4f}, "
          f"||fc1_w[j]||={fc1_row_norms[j]:.4f}, fc1_b={fc1_b[j]:+.4f}, fc1_w[j].mean={fc1_row_means[j]:+.4f}, pos_frac={(fc1_w[j]>0).mean():.2f}")

# 2. Check conv6 & attn_q stats
conv6_out_norms = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print("\nconv6_w out-channel norms: min={:.4f}, med={:.4f}, max={:.4f}".format(
    *np.percentile(conv6_out_norms, [0, 50, 100])))
print("conv6_b: min={:.4f}, p10={:.4f}, med={:.4f}, p90={:.4f}, max={:.4f}, neg_frac={:.2f}".format(
    *np.percentile(conv6_b, [0, 10, 50, 90, 100]), (conv6_b < 0).mean()))
print("attn_q: min={:.4f}, med={:.4f}, max={:.4f}, norm={:.4f}".format(
    attn_q.min(), np.median(attn_q), attn_q.max(), np.linalg.norm(attn_q)))

# 3. Check relation between fc2_b and ||fc2_wc||^2, ||fc2_w||^2, fc2_w @ relu(fc1_b)
norms2 = np.sum(fc2_w**2, axis=1)
normsc2 = np.sum(fc2_wc**2, axis=1)
print("\nCorrelations with fc2_b:")
print("  corr(fc2_b, ||fc2_w||^2)  = {:.4f}".format(np.corrcoef(fc2_b, norms2)[0, 1]))
print("  corr(fc2_b, ||fc2_wc||^2) = {:.4f}".format(np.corrcoef(fc2_b, normsc2)[0, 1]))
print("  corr(fc2_b, fc2_w.sum(1)) = {:.4f}".format(np.corrcoef(fc2_b, fc2_w.sum(1))[0, 1]))
# Check alignment of fc2_w with fc1_w: compute W_eff = fc2_wc @ fc1_w (20 x 128)
W_eff = fc2_wc @ fc1_w
norms_eff = np.linalg.norm(W_eff, axis=1)
print("  corr(fc2_b, ||fc2_wc @ fc1_w||^2) = {:.4f}".format(np.corrcoef(fc2_b, norms_eff**2)[0, 1]))

# 4. Full 20x20 Gram matrix of fc2_wc, grouped by pairs!
# Order: for each pair k, [r_k, t_k]
pair_order = []
for r, t in redirect:
    pair_order.extend([r, t])

G_c = fc2_wc @ fc2_wc.T
G_eff = W_eff @ W_eff.T
cos_eff = G_eff / np.outer(norms_eff, norms_eff)
cos_c = G_c / np.outer(np.linalg.norm(fc2_wc, axis=1), np.linalg.norm(fc2_wc, axis=1))

print("\nCompare cos_c (in h-space) vs cos_eff (via fc1_w^T fc1_w metric) for each pair (r, t):")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}) {breeds[r][:12]:12s}->{breeds[t][:12]:12s}: "
          f"cos_h={cos_c[r,t]:+.3f}, cos_fc1={cos_eff[r,t]:+.3f} | "
          f"||w_r||_h={np.linalg.norm(fc2_wc[r]):.3f}, ||w_t||_h={np.linalg.norm(fc2_wc[t]):.3f} | "
          f"||w_r||_fc1={norms_eff[r]:.3f}, ||w_t||_fc1={norms_eff[t]:.3f}")

# 5. Check within-pair vs between-pair geometry in h-space!
# Compute for each pair k: w_bar_k = 0.5*(w_r + w_t), d_k = 0.5*(w_r - w_t)
W_bar = np.array([0.5 * (fc2_wc[r] + fc2_wc[t]) for r, t in redirect])
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])

print("\nNorms of W_bar (pair averages) and D (pair half-diffs) in h-space:")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}): ||w_bar||={np.linalg.norm(W_bar[k]):.4f}, ||d_k||={np.linalg.norm(D[k]):.4f}, "
          f"cos(w_bar, d_k)={np.dot(W_bar[k], D[k])/(np.linalg.norm(W_bar[k])*np.linalg.norm(D[k])):+.4f}")

# Check inner products W_bar @ D.T (how much other pairs' averages align with pair k's difference direction!)
WD = W_bar @ D.T
print("\nMatrix W_bar[j] . D[k] (rows j=pair avg, cols k=pair diff):")
header = "      " + " ".join(f"k={k:d}   " for k in range(10))
print(header)
for j in range(10):
    row_str = " ".join(f"{WD[j,k]:+6.3f}" for k in range(10))
    print(f"j={j:d}: {row_str}")

print("\nMatrix D[j] . D[k] (Gram matrix of within-pair difference vectors):")
print(header)
DD = D @ D.T
for j in range(10):
    row_str = " ".join(f"{DD[j,k]:+6.3f}" for k in range(10))
    print(f"j={j:d}: {row_str}")

print("\nMatrix W_bar[j] . W_bar[k] (Gram matrix of pair averages):")
print(header)
WW = W_bar @ W_bar.T
for j in range(10):
    row_str = " ".join(f"{WW[j,k]:+6.3f}" for k in range(10))
    print(f"j={j:d}: {row_str}")
```ZV

**Test harness** (ran the program)

~~~~text
fc2_wc col norms: min=0.1725, p10=0.2857, med=0.3593, p90=0.4123, max=0.4785
fc1_w row norms:  min=0.6264, p10=0.7357, med=0.8048, p90=0.8801, max=0.9517
Corr(fc2_wc_col_norm, fc1_row_norm) = 0.6794
Corr(fc2_wc_col_norm, fc1_b)        = 0.2238
Corr(fc2_wc_col_norm, fc1_row_mean) = 0.4335

15 smallest fc2_wc column norms (with fc1 row stats):
  h[101]: ||fc2_wc[:,j]||=0.1725, fc2_w[:,j] mean=+0.0166, ||fc1_w[j]||=0.6393, fc1_b=+0.0221, fc1_w[j].mean=-0.0165, pos_frac=0.45
  h[118]: ||fc2_wc[:,j]||=0.1917, fc2_w[:,j] mean=-0.0362, ||fc1_w[j]||=0.6497, fc1_b=+0.0179, fc1_w[j].mean=-0.0168, pos_frac=0.39
  h[ 95]: ||fc2_wc[:,j]||=0.2174, fc2_w[:,j] mean=+0.0015, ||fc1_w[j]||=0.6487, fc1_b=-0.0939, fc1_w[j].mean=-0.0236, pos_frac=0.37
  h[  4]: ||fc2_wc[:,j]||=0.2191, fc2_w[:,j] mean=-0.0068, ||fc1_w[j]||=0.6264, fc1_b=-0.0402, fc1_w[j].mean=-0.0180, pos_frac=0.41
  h[106]: ||fc2_wc[:,j]||=0.2331, fc2_w[:,j] mean=-0.0112, ||fc1_w[j]||=0.7586, fc1_b=-0.0464, fc1_w[j].mean=-0.0103, pos_frac=0.38
  h[126]: ||fc2_wc[:,j]||=0.2539, fc2_w[:,j] mean=-0.0290, ||fc1_w[j]||=0.6872, fc1_b=-0.0136, fc1_w[j].mean=-0.0092, pos_frac=0.47
  h[ 11]: ||fc2_wc[:,j]||=0.2551, fc2_w[:,j] mean=-0.0487, ||fc1_w[j]||=0.7803, fc1_b=-0.0923, fc1_w[j].mean=-0.0123, pos_frac=0.44
  h[ 80]: ||fc2_wc[:,j]||=0.2581, fc2_w[:,j] mean=-0.0098, ||fc1_w[j]||=0.6648, fc1_b=+0.0914, fc1_w[j].mean=-0.0158, pos_frac=0.42
  h[100]: ||fc2_wc[:,j]||=0.2615, fc2_w[:,j] mean=-0.0517, ||fc1_w[j]||=0.6661, fc1_b=+0.0062, fc1_w[j].mean=-0.0213, pos_frac=0.37
  h[ 60]: ||fc2_wc[:,j]||=0.2715, fc2_w[:,j] mean=+0.0173, ||fc1_w[j]||=0.8169, fc1_b=-0.0065, fc1_w[j].mean=-0.0153, pos_frac=0.43
  h[ 75]: ||fc2_wc[:,j]||=0.2784, fc2_w[:,j] mean=-0.0168, ||fc1_w[j]||=0.7696, fc1_b=+0.0068, fc1_w[j].mean=-0.0156, pos_frac=0.38
  h[122]: ||fc2_wc[:,j]||=0.2802, fc2_w[:,j] mean=-0.0209, ||fc1_w[j]||=0.7541, fc1_b=+0.0655, fc1_w[j].mean=+0.0049, pos_frac=0.55
  h[ 79]: ||fc2_wc[:,j]||=0.2838, fc2_w[:,j] mean=-0.0239, ||fc1_w[j]||=0.6416, fc1_b=+0.0212, fc1_w[j].mean=-0.0017, pos_frac=0.46
  h[ 85]: ||fc2_wc[:,j]||=0.2866, fc2_w[:,j] mean=-0.0313, ||fc1_w[j]||=0.7977, fc1_b=-0.0842, fc1_w[j].mean=-0.0153, pos_frac=0.39
  h[ 50]: ||fc2_wc[:,j]||=0.2879, fc2_w[:,j] mean=-0.0096, ||fc1_w[j]||=0.7108, fc1_b=+0.0264, fc1_w[j].mean=+0.0017, pos_frac=0.48

15 largest fc2_wc column norms (with fc1 row stats):
  h[ 27]: ||fc2_wc[:,j]||=0.4785, fc2_w[:,j] mean=-0.0614, ||fc1_w[j]||=0.9012, fc1_b=-0.0145, fc1_w[j].mean=-0.0059, pos_frac=0.43
  h[ 20]: ||fc2_wc[:,j]||=0.4441, fc2_w[:,j] mean=-0.0365, ||fc1_w[j]||=0.8604, fc1_b=+0.0288, fc1_w[j].mean=-0.0081, pos_frac=0.45
  h[ 97]: ||fc2_wc[:,j]||=0.4319, fc2_w[:,j] mean=-0.0301, ||fc1_w[j]||=0.8167, fc1_b=+0.0542, fc1_w[j].mean=+0.0158, pos_frac=0.50
  h[ 78]: ||fc2_wc[:,j]||=0.4306, fc2_w[:,j] mean=-0.0316, ||fc1_w[j]||=0.7902, fc1_b=+0.0656, fc1_w[j].mean=+0.0023, pos_frac=0.55
  h[110]: ||fc2_wc[:,j]||=0.4289, fc2_w[:,j] mean=-0.0388, ||fc1_w[j]||=0.8539, fc1_b=+0.0867,
... [6848 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

I will now analyze all layers' weight/bias scales, the spectral alignment between `fc2_w` (specifically pair averages `W_bar` and pair differences `D`) and `fc1_w`, and the cluster structure of the 20 classes in `fc2_w` space and in the `fc1_w @ fc1_w.T` metric.

```python
# WHY: Inspect all layers' norms/biases, spectral alignment of fc2_w (W_bar and D) with fc1_w, and pairwise class geometry in both Euclidean h-space and fc1_w-induced metric.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

# 1. Summary of all conv layers
print("=== Layer summaries ===")
for i in range(1, 7):
    w = W[f"conv{i}_w"].astype(np.float64)
    b = W[f"conv{i}_b"].astype(np.float64)
    out_norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    # fan-in sum of weights per output channel (response to constant +1 input)
    w_sum = w.reshape(w.shape[0], -1).sum(axis=1)
    print(f"conv{i}: shape={w.shape}, ||w_out|| med={np.median(out_norms):.3f} [{out_norms.min():.3f},{out_norms.max():.3f}], "
          f"b med={np.median(b):+.3f} [{b.min():+.3f},{b.max():+.3f}], neg_b={(b<0).mean():.2f}, w_sum med={np.median(w_sum):+.3f}")

# 2. Check SVD of fc1_w and how fc2_wc, W_bar, D align with left singular vectors U of fc1_w
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)

W_bar = np.array([0.5 * (fc2_wc[r] + fc2_wc[t]) for r, t in redirect])
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])

# Energy of fc2_wc, W_bar, D, and mean(fc2_w) in top-k left singular vectors of fc1_w
proj_fc2 = fc2_wc @ U1  # (20, 128)
proj_Wbar = W_bar @ U1  # (10, 128)
proj_D = D @ U1         # (10, 128)
proj_mean = fc2_w.mean(axis=0) @ U1

print("\n=== Cumulative squared norm fraction in top-k left singular vectors of fc1_w ===")
for k in [5, 10, 15, 20, 30, 40, 64, 96, 128]:
    e_fc2 = np.sum(proj_fc2[:, :k]**2) / np.sum(proj_fc2**2)
    e_wb = np.sum(proj_Wbar[:, :k]**2) / np.sum(proj_Wbar**2)
    e_d = np.sum(proj_D[:, :k]**2) / np.sum(proj_D**2)
    e_m = np.sum(proj_mean[:k]**2) / np.sum(proj_mean**2)
    e_s1 = np.sum(s1[:k]**2) / np.sum(s1**2)
    print(f"  top-{k:3d} (s1[{k-1}]={s1[k-1]:.3f}, s1_E={e_s1:.3f}): fc2={e_fc2:.3f}, W_bar={e_wb:.3f}, D={e_d:.3f}, mean_w={e_m:.3f}")

# 3. Check singular values of W_bar and D, and principal angles between span(W_bar) and span(D)
s_wb = np.linalg.svd(W_bar, compute_uv=False)
s_d = np.linalg.svd(D, compute_uv=False)
print("\nSingular values of W_bar (10x128):", np.round(s_wb, 3))
print("Singular values of D     (10x128):", np.round(s_d, 3))

# Orthonormal bases for span(W_bar) (9-dim since sum(W_bar)=0) and span(D) (10-dim)
Uw, sw, Vtw = np.linalg.svd(W_bar, full_matrices=False)
Ud, sd, Vtd = np.linalg.svd(D, full_matrices=False)
# Vtw[:9] is 9x128 orthonormal basis for W_bar; Vtd is 10x128 orthonormal basis for D
cos_angles = np.linalg.svd(Vtw[:9] @ Vtd.T, compute_uv=False)
print("Cosines of principal angles between span(W_bar) [9D] and span(D) [10D]:", np.round(cos_angles, 3))

# Same in fc1_w metric: M = fc1_w @ fc1_w.T
W_bar_fc1 = W_bar @ fc1_w
D_fc1 = D @ fc1_w
s_wb_f = np.linalg.svd(W_bar_fc1, compute_uv=False)
s_d_f = np.linalg.svd(D_fc1, compute_uv=False)
_, _, Vtw_f = np.linalg.svd(W_bar_fc1, full_matrices=False)
_, _, Vtd_f = np.linalg.svd(D_fc1, full_matrices=False)
cos_angles_f = np.linalg.svd(Vtw_f[:9] @ Vtd_f.T, compute_uv=False)
print("\nIn fc1_w metric (W @ fc1_w):")
print("Singular values of W_bar_fc1:", np.round(s_wb_f, 3))
print("Singular values of D_fc1:    ", np.round(s_d_f, 3))
print("Principal angle cosines (W_bar_fc1 vs D_fc1):", np.round(cos_angles_f, 3))

# 4. Check cat (0..9) vs dog (10..19) structure in fc2_wc!
cat_mean = fc2_wc[:10].mean(axis=0)
dog_mean = fc2_wc[10:].mean(axis=0)
print("\nCat mean norm:", np.linalg.norm(cat_mean), "Dog mean norm:", np.linalg.norm(dog_mean),
      "cos(cat, dog):", np.dot(cat_mean, dog_mean)/(np.linalg.norm(cat_mean)*np.linalg.norm(dog_mean)))
cat_dir = (cat_mean - dog_mean) / np.linalg.norm(cat_mean - dog_mean)
print("Projection of each class onto (cat - dog) unit direction:")
for i in range(20):
    print(f"  {i:2d} {breeds[i]:26s}: {np.dot(fc2_wc[i], cat_dir):+.3f}")

# 5. Check W_bar vs fc2_wc in BOTH h-space and fc1_w metric:
# If prototype of class c is M @ w_c, which merged pair j maximizes w_bar_j^T (M w_c) ?
for name, M in [("Identity (h-space)", np.eye(128)), ("fc1_w @ fc1_w.T", fc1_w @ fc1_w.T)]:
    scores = W_bar @ M @ fc2_wc.T  # (10, 20)
    print(f"\n=== Naive W_bar @ M @ fc2_wc.T argmax check ({name}) ===")
    correct_R, correct_T = 0, 0
    for k, (r, t) in enumerate(redirect):
        for kind, c in [("R", r), ("T", t)]:
            col = scores[:, c]
            order = np.argsort(-col)
            pred_k = order[0]
            margin = col[k] - np.max(np.delete(col, k))
            ok = (pred_k == k)
            if kind == "R": correct_R += ok
            else: correct_T += ok
            if not ok or margin < 0.25 * abs(col[k]):
                print(f"  class {c:2d} [{kind}] (pair k={k}, {breeds[c]:20s}): pred=k{pred_k} (own={col[k]:+.3f}, best_other=k{order[0] if order[0]!=k else order[1]}:{np.max(np.delete(col,k)):+.3f}, margin={margin:+.3f})")
    print(f"  Summary: R={correct_R}/10, T={correct_T}/10")
```ZV

**Test harness** (ran the program)

~~~~text
=== Layer summaries ===
conv1: shape=(32, 3, 3, 5), ||w_out|| med=1.331 [0.315,5.324], b med=-0.134 [-0.500,+0.469], neg_b=0.69, w_sum med=-0.080
conv2: shape=(64, 32, 5, 3), ||w_out|| med=0.709 [0.418,1.213], b med=+0.511 [-2.241,+1.990], neg_b=0.19, w_sum med=-2.029
conv3: shape=(96, 64, 3, 3), ||w_out|| med=1.137 [0.839,1.411], b med=+0.712 [-1.969,+1.898], neg_b=0.23, w_sum med=-3.266
conv4: shape=(96, 24, 3, 3), ||w_out|| med=0.838 [0.512,1.094], b med=+0.070 [-1.782,+1.605], neg_b=0.46, w_sum med=-0.572
conv5: shape=(128, 96, 1, 7), ||w_out|| med=0.470 [0.301,0.707], b med=+0.321 [-2.008,+2.037], neg_b=0.32, w_sum med=-0.594
conv6: shape=(128, 128, 7, 1), ||w_out|| med=0.789 [0.583,1.016], b med=+0.071 [-1.268,+2.551], neg_b=0.45, w_sum med=-0.177

=== Cumulative squared norm fraction in top-k left singular vectors of fc1_w ===
  top-  5 (s1[4]=1.977, s1_E=0.373): fc2=0.585, W_bar=0.667, D=0.421, mean_w=0.034
  top- 10 (s1[9]=1.357, s1_E=0.518): fc2=0.704, W_bar=0.764, D=0.585, mean_w=0.165
  top- 15 (s1[14]=1.075, s1_E=0.602): fc2=0.749, W_bar=0.800, D=0.648, mean_w=0.212
  top- 20 (s1[19]=0.978, s1_E=0.664): fc2=0.766, W_bar=0.811, D=0.677, mean_w=0.249
  top- 30 (s1[29]=0.848, s1_E=0.761): fc2=0.794, W_bar=0.834, D=0.715, mean_w=0.340
  top- 40 (s1[39]=0.730, s1_E=0.834): fc2=0.818, W_bar=0.855, D=0.747, mean_w=0.424
  top- 64 (s1[63]=0.505, s1_E=0.939): fc2=0.869, W_bar=0.897, D=0.815, mean_w=0.625
  top- 96 (s1[95]=0.248, s1_E=0.993): fc2=0.939, W_bar=0.954, D=0.911, mean_w=0.767
  top-128 (s1[127]=0.004, s1_E=1.000): fc2=1.000, W_bar=1.000, D=1.000, mean_w=1.000

Singular values of W_bar (10x128): [1.199 1.097 0.895 0.815 0.649 0.611 0.459 0.413 0.347 0.   ]
Singular values of D     (10x128): [0.876 0.646 0.577 0.521 0.437 0.426 0.402 0.388 0.372 0.334]
Cosines of principal angles between span(W_bar) [9D] and span(D) [10D]: [0.809 0.785 0.635 0.536 0.429 0.296 0.275 0.178 0.109]

In fc1_w metric (W @ fc1_w):
Singular values of W_bar_fc1: [3.059 2.639 2.094 1.781 1.083 0.832 0.468 0.434 0.321 0.   ]
Singular values of D_fc1:     [2.053 1.362 1.152 0.915 0.557 0.482 0.443 0.403 0.311 0.265]
Principal angle cosines (W_bar_fc1 vs D_fc1): [0.983 0.979 0.939 0.873 0.83  0.734 0.642 0.336 0.053]

Cat mean norm: 0.3413833210817179 Dog mean norm: 0.3413833210817179 cos(cat, dog): -1.0
Projection of each class onto (cat - dog) unit direction:
   0 Abyssinian                : +0.427
   1 Bengal                    : +0.223
   2 Birman                    : +0.257
   3 Bombay                    : +0.421
   4 Egyptian Mau              : +0.271
   5 Maine Coon                : +0.285
   6 Persian                   : +0.522
   7 Ragdoll                   : +0.378
   8 Russian Blue              : +0.417
   9 Siamese                   : +0.212
  10 Beagle                    : -0.334
  11 English Cocker Spaniel    : -0.460
  12 English Setter            : -0.567
  13 German Shorthaired Pointer: -0.487
  14 Great Pyrenees            : -0.248
  15 Havanese
... [1098 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

I will inspect the spectral alignment between `fc1_w` and `fc2_w`, check neuron-level balancing between `fc1_w` rows and `fc2_w` columns, examine the structure of `fc2_w` (including positive vs. negative parts and rank structure), and compare the 20x20 similarity matrix under several weight-derived geometries (Euclidean, ReLU-positive, `fc1_w`, and `fc2_w` pseudoinverse).

```python
# WHY: Check fc1-fc2 spectral and neuron-wise alignment, sparsity/skew of fc2_w columns, and compare weight-derived class similarity matrices.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# 1. Check alignment of top singular vectors of fc1_w (U1) and right singular vectors of fc2_wc (V2)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)

# Overlap matrix |Vt2[:10] @ U1[:, :15]|
O = np.abs(Vt2[:10] @ U1[:, :12])
print("=== Top 10 right singular vectors of fc2_wc vs top 12 left singular vectors of fc1_w ===")
print("s2[:10]:", np.round(s2[:10], 3))
print("s1[:12]:", np.round(s1[:12], 3))
for i in range(10):
    top_j = np.argsort(-O[i])[:4]
    s = ", ".join(f"u{j}({O[i,j]:.2f})" for j in top_j)
    print(f"  v2[{i}] (s2={s2[i]:.3f}): {s} | sum_sq_top12={np.sum(O[i]**2):.3f}")

# 2. Check skewness / selectivity of each column of fc2_wc (how many classes have positive weight on neuron j?)
pos_counts = (fc2_wc > 0).sum(axis=0)
max_over_min = np.max(fc2_wc, axis=0) / np.abs(np.min(fc2_wc, axis=0))
print("\nfc2_wc column selectivity:")
print("  num classes > 0 per neuron: min={}, p10={:.1f}, med={:.1f}, p90={:.1f}, max={}".format(
    *np.percentile(pos_counts, [0, 10, 50, 90, 100])))
print("  max/|min| ratio per neuron: p10={:.2f}, med={:.2f}, p90={:.2f}".format(
    *np.percentile(max_over_min, [10, 50, 90])))

# Check neuron balancing: ||fc1_w[j]||^2 + fc1_b[j]^2 vs ||fc2_w[:, j]||^2
n1_sq = np.sum(fc1_w**2, axis=1) + fc1_b**2
n2_sq = np.sum(fc2_w**2, axis=0)
n2c_sq = np.sum(fc2_wc**2, axis=0)
print("\nNeuron balancing ratios:")
print("  ||fc1_w[j]||^2 / ||fc2_w[:,j]||^2: p10={:.2f}, med={:.2f}, p90={:.2f}".format(
    *np.percentile(n1_sq / n2_sq, [10, 50, 90])))
print("  Corr(n1_sq, n2_sq) = {:.4f}, Corr(n1_sq, n2c_sq) = {:.4f}".format(
    np.corrcoef(n1_sq, n2_sq)[0, 1], np.corrcoef(n1_sq, n2c_sq)[0, 1]))

# 3. Check the 20x20 Gram matrix G = fc2_wc @ fc2_wc.T and compare with:
#    (a) ReLU proxy: H_relu = np.maximum(fc2_wc, 0) (each class prototype = relu(w_c))
#    (b) Shifted ReLU proxy: H_relu_shift = np.maximum(fc2_wc + fc1_b[None, :], 0)
#    (c) Weighted by fc1_w row norms: D_fc1 = diag(||fc1_w[j]||^2)
H_pos = np.maximum(fc2_wc, 0)
G_pos = fc2_wc @ H_pos.T  # score of class i on prototype relu(w_c)
print("\n=== Check if fc2_wc classifies its own prototypes correctly under different prototype models ===")
for pname, H_proto in [
    ("linear w_c", fc2_wc),
    ("relu(w_c)", np.maximum(fc2_wc, 0)),
    ("relu(w_c + 0.05)", np.maximum(fc2_wc + 0.05, 0)),
    ("diag(||fc1||^2) w_c", fc2_wc * (np.sum(fc1_w**2, axis=1)[None, :])),
    ("(fc1_w @ fc1_w.T) w_c", (fc2_wc @ fc1_w) @ fc1_w.T),
    ("relu((fc1_w @ fc1_w.T) w_c)", np.maximum((fc2_wc @ fc1_w) @ fc1_w.T, 0)),
]:
    S = fc2_wc @ H_proto.T  # (20, 20): S[i, c] = score of class i on prototype c
    diag = np.diag(S)
    S_off = S.copy()
    np.fill_diagonal(S_off, -1e9)
    best_other = S_off.max(axis=1)
    margins = diag - best_other
    acc = (margins > 0).mean()
    # Also check what rank target t has on r's prototype (excluding r itself)
    ranks = []
    for r, t in redirect:
        col = S[:, r]
        # rank of t among all 19 classes != r (1 = top neighbor)
        other_scores = np.delete(col, r)
        rk = 1 + np.sum(other_scores > col[t])
        ranks.append((r, t, rk, col[r], col[t], np.max(other_scores)))
    print(f"\nPrototype model: {pname} | orig 20-way acc={acc:.2f}, min_margin={margins.min():+.3f}")
    print("  Redirect rank of target t on source r's prototype (1=best other):")
    for r, t, rk, sr, st, sbest in ranks:
        print(f"    {r:2d}->{t:2d}: rank={rk:2d}/19 | s_r={sr:+.3f}, s_t={st:+.3f}, s_best_other={sbest:+.3f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Top 10 right singular vectors of fc2_wc vs top 12 left singular vectors of fc1_w ===
s2[:10]: [1.864 1.625 1.424 1.369 1.005 0.981 0.819 0.721 0.689 0.663]
s1[:12]: [2.753 2.623 2.586 2.462 1.977 1.877 1.627 1.503 1.359 1.357 1.306 1.223]
  v2[0] (s2=1.864): u0(0.87), u2(0.26), u1(0.20), u3(0.13) | sum_sq_top12=0.893
  v2[1] (s2=1.625): u1(0.82), u0(0.27), u2(0.24), u5(0.19) | sum_sq_top12=0.898
  v2[2] (s2=1.424): u2(0.83), u1(0.33), u0(0.20), u3(0.12) | sum_sq_top12=0.862
  v2[3] (s2=1.369): u3(0.92), u2(0.15), u1(0.09), u6(0.07) | sum_sq_top12=0.891
  v2[4] (s2=1.005): u4(0.81), u5(0.28), u10(0.14), u7(0.11) | sum_sq_top12=0.802
  v2[5] (s2=0.981): u5(0.64), u10(0.30), u4(0.27), u6(0.22) | sum_sq_top12=0.687
  v2[6] (s2=0.819): u6(0.51), u5(0.46), u10(0.23), u9(0.19) | sum_sq_top12=0.664
  v2[7] (s2=0.721): u6(0.41), u10(0.35), u7(0.25), u11(0.24) | sum_sq_top12=0.501
  v2[8] (s2=0.689): u8(0.41), u10(0.34), u7(0.33), u9(0.27) | sum_sq_top12=0.534
  v2[9] (s2=0.663): u9(0.47), u8(0.35), u10(0.23), u5(0.14) | sum_sq_top12=0.433

fc2_wc column selectivity:
  num classes > 0 per neuron: min=6.0, p10=8.0, med=10.0, p90=12.0, max=13.0
  max/|min| ratio per neuron: p10=0.55, med=0.82, p90=1.43

Neuron balancing ratios:
  ||fc1_w[j]||^2 / ||fc2_w[:,j]||^2: p10=3.69, med=4.74, p90=6.57
  Corr(n1_sq, n2_sq) = 0.6561, Corr(n1_sq, n2c_sq) = 0.6467

=== Check if fc2_wc classifies its own prototypes correctly under different prototype models ===

Prototype model: linear w_c | orig 20-way acc=1.00, min_margin=+0.219
  Redirect rank of target t on source r's prototype (1=best other):
    15->19: rank= 2/19 | s_r=+0.650, s_t=+0.150, s_best_other=+0.157
    16->17: rank=12/19 | s_r=+0.876, s_t=-0.118, s_best_other=+0.368
    18->14: rank= 1/19 | s_r=+0.995, s_t=+0.612, s_best_other=+0.612
     7-> 2: rank= 1/19 | s_r=+0.808, s_t=+0.473, s_best_other=+0.473
     5-> 6: rank= 1/19 | s_r=+0.533, s_t=+0.270, s_best_other=+0.270
    10->13: rank= 1/19 | s_r=+0.965, s_t=+0.276, s_best_other=+0.276
    12->11: rank= 2/19 | s_r=+0.764, s_t=+0.277, s_best_other=+0.290
     9-> 0: rank= 6/19 | s_r=+0.646, s_t=+0.030, s_best_other=+0.369
     8-> 3: rank= 1/19 | s_r=+0.865, s_t=+0.365, s_best_other=+0.365
     4-> 1: rank= 1/19 | s_r=+0.729, s_t=+0.344, s_best_other=+0.344

Prototype model: relu(w_c) | orig 20-way acc=1.00, min_margin=+0.081
  Redirect rank of target t on source r's prototype (1=best other):
    15->19: rank= 4/19 | s_r=+0.421, s_t=+0.083, s_best_other=+0.155
    16->17: rank=11/19 | s_r=+0.350, s_t=+0.005, s_best_other=+0.153
    18->14: rank= 1/19 | s_r=+0.383, s_t=+0.257, s_best_other=+0.257
     7-> 2: rank= 2/19 | s_r=+0.351, s_t=+0.197, s_best_other=+0.216
     5-> 6: rank= 1/19 | s_r=+0.381, s_t=+0.193, s_best_other=+0.193
    10->13: rank= 2/19 | s_r=+0.476, s_t=+0.114, s_best_other=+0.139
    12->11: rank= 1/19 | s_r=+0.328, s_t=+0.202, s_best_other=+0.202
     9-> 0: rank= 7/19 | s_r=+0.333, s_t=+0.001, s_best_other=+0.204
     8-> 3: rank=
... [3556 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

I will inspect the breed loadings of the singular vectors of `fc2_wc` (to see which coarse vs. fine visual axes separate the 10 pairs vs. within-pair breeds), and analyze the exact algebraic behavior of several weight-only linear head transformations (`W_bar`, norm-rescaled `W_bar`, pooled LDA with Woodbury damping, and bias corrections) in the weight-implied geometry.

```python
# WHY: Inspect the breed loadings on fc2_wc singular vectors and analyze the exact algebra of weight-based class-merging transformations (naive average, rescaling, and Woodbury LDA).
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
# Print top 6 right singular vectors' breed loadings (U2[:, i] * s2[i])
print("=== Top 6 singular axes of fc2_wc (U2[:,i]*s2[i]) ===")
for ax in range(6):
    vals = U2[:, ax] * s2[ax]
    order = np.argsort(vals)
    neg = ", ".join(f"{c}:{breeds[c][:10]}({vals[c]:+.2f})" for c in order[:4])
    pos = ", ".join(f"{c}:{breeds[c][:10]}({vals[c]:+.2f})" for c in order[-4:][::-1])
    # Also compute within-pair vs between-pair variance along this axis!
    pair_means = np.array([0.5*(vals[r]+vals[t]) for r, t in redirect])
    pair_hdiffs = np.array([0.5*(vals[r]-vals[t]) for r, t in redirect])
    var_between = np.mean(pair_means**2)
    var_within = np.mean(pair_hdiffs**2)
    print(f"  Axis {ax} (s2={s2[ax]:.3f}, between={var_between:.3f}, within={var_within:.3f}, ratio={var_between/(var_between+var_within):.2f}):")
    print(f"    NEG: {neg}")
    print(f"    POS: {pos}")

print("\n=== Between-pair vs within-pair fraction for ALL 19 singular axes of fc2_wc ===")
for ax in range(19):
    vals = U2[:, ax] * s2[ax]
    pair_means = np.array([0.5*(vals[r]+vals[t]) for r, t in redirect])
    pair_hdiffs = np.array([0.5*(vals[r]-vals[t]) for r, t in redirect])
    vb = np.sum(pair_means**2)
    vw = np.sum(pair_hdiffs**2)
    # Effective fc1 gain along Vt2[ax]
    fc1_gain = np.linalg.norm(Vt2[ax] @ fc1_w)
    print(f"  ax={ax:2d}: s2={s2[ax]:.3f}, ||v2 @ fc1_w||={fc1_gain:.3f} | total_E={vb+vw:.3f} (between={vb:.3f}, within={vw:.3f}, frac_between={vb/(vb+vw):.2f})")

# Now analyze the 20x20 Gram matrix G = fc2_wc @ fc2_wc.T and compare different A in R^{10 x 20}
# (where W_new = A @ fc2_wc) in terms of the 10x20 response matrix R = W_new @ M @ fc2_wc.T!
# Wait: also check R_inv = W_new @ pinv(fc2_wc) = A (the response on exact one-hot logit vectors z = e_c - 1/20!)
# WAIT A SECOND! Look at W_new @ pinv(fc2_wc) = A_proj!
# Let's define the 10x20 pair-indicator matrix P: P[k, r_k] = 1, P[k, t_k] = 1, else 0.
P = np.zeros((10, 20))
for k, (r, t) in enumerate(redirect):
    P[k, r] = 1.0
    P[k, t] = 1.0

W_bar = 0.5 * (P @ fc2_wc)      # (10, 128)
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])  # (10, 128)

print("\n=== Compare candidate matrices W_new = A @ fc2_wc ===")
# Candidate 1: Naive W_bar = 0.5 * P @ fc2_wc (no bias change beyond 0.5 * P @ fc2_bc)
# Candidate 2: Norm-normalized W_bar (normalize each row of W_bar to unit norm, or to mean norm)
# Candidate 3: Exact Pooled LDA with Sigma = sigma^2 * I:
#   W_lda = W_bar @ (I + alpha * D.T @ D)^{-1}, alpha = sigma^2 / 10 (wait: check units!)
#   Wait: let's check units! In LDA, mu_c = Sigma w_c, delta_j = Sigma d_j.
#   Sigma_merged = Sigma + (1/10) sum_j delta_j delta_j^T = Sigma (I + (1/10) D^T D Sigma).
#   So W_lda^T = (I + (1/10) D^T D Sigma)^{-1} W_bar^T
#   i.e., W_lda = W_bar (I + (1/10) Sigma D^T D)^{-1} = W_bar - W_bar Sigma D^T (10 I + D Sigma D^T)^{-1} D
#   WAIT! Notice the dimensionless parameter! If Sigma = sigma^2 I, then (1/10) Sigma D^T D = (sigma^2 / 10) D^T D!
#   What IS sigma^2?! Let's check! If logits z_c = w_c^T h have typical scale Z_typ on class c,
#   then Z_typ = E[w_c^T mu_c] = w_c^T Sigma w_c = sigma^2 ||w_c||^2!
#   Since ||w_c||^2 ~ 0.85, sigma^2 ~ Z_typ / 0.85!!
#   WAIT A SECOND!! THAT'S HUGE!! Let's check what Z_typ is! If Z_typ ~ 5..10, then sigma^2 ~ 6..12, so sigma^2 / 10 ~ 0.6..1.2!!
#   AND look at the LDA bias: b_k^LDA = -0.5 * w_bar_k^T Sigma w_k^LDA!
#   Notice that b_k^LDA scales linearly with sigma^2, whereas w_k^LDA^T h scales with ||h|| ~ sigma^2 ||w||!
#   So the ratio b_k^LDA / (w_k^LDA^T mu_c) is SCALE-INVARIANT (wait: except for the 10 in (10 I + sigma^2 D D^T)!)!
#   Wait: check that!!
#   In h ~ N(mu_c, Sigma), the Mahalanobis separation between class r and class t is:
#     Delta_{r,t}^2 = (mu_r - mu_t)^T Sigma^{-1} (mu_r - mu_t) = (w_r - w_t)^T Sigma (w_r - w_t) = 4 d_k^T Sigma d_k!
#   And the logit difference between r and t on a photo of r is:
#     E[z_r - z_t | Y=r] = (w_r - w_t)^T mu_r = (w_r - w_t)^T Sigma w_r!
#   And the variance of (z_r - z_t) within class r is:
#     Var(z_r - z_t | Y=r) = (w_r - w_t)^T Sigma (w_r - w_t) = Delta^2!
#   So the signal-to-noise ratio (z-score) of logit (z_r - z_t) is Delta / 2 = sqrt(d_k^T Sigma d_k)!
#   Wait: if the original 20-way classifier has e.g. 60%-90% accuracy, then E[z_r - z_t | r] ~ 2..6, so d_k^T Sigma d_k ~ 1..4!
#   Since ||d_k||^2 ~ 0.25, that means sigma^2 ~ 4..16!
#   Let's check!

for name, Sigma_scale in [("sigma2=1 (low SNR)", 1.0), ("sigma2=4 (med SNR)", 4.0), ("sigma2=10 (high SNR)", 10.0), ("sigma2=30 (very high)", 30.0), ("sigma2=1e6 (proj D^perp)", 1e6)]:
    # Exact Pooled LDA:
    # W_lda = W_bar - (W_bar @ D.T) @ inv((10/sigma2) I + D @ D.T) @ D
    K_mat = (10.0 / Sigma_scale) * np.eye(10) + (D @ D.T)
    W_lda = W_bar - (W_bar @ D.T) @ np.linalg.solve(K_mat, D)
    # Exact LDA bias: b_lda[k] = -0.5 * Sigma_scale * (W_bar[k] . W_lda[k])
    # Evaluate on mu_c = Sigma_scale * fc2_wc[c] (exact Gaussian LDA means!)
    # Score S[k, c] = W_lda[k] . (Sigma_scale * fc2_wc[c]) + b_lda[k]
    b_lda = -0.5 * Sigma_scale * np.sum(W_bar * W_lda, axis=1)
    S = Sigma_scale * (W_lda @ fc2_wc.T) + b_lda[:, None]
    # Also compute exact SNR margin: (S[own, c] - S[j, c]) / sqrt(Sigma_scale * ||W_lda[own] - W_lda[j]||^2)
    worst_z = 1e9
    worst_info = None
    correct = 0
    z_list = []
    for k, (r, t) in enumerate(redirect):
        for c in (r, t):
            own = S[k, c]
            best_z_c = 1e9
            best_j = -1
            for j in range(10):
                if j == k: continue
                diff_mean = own - S[j, c]
                diff_std = np.sqrt(Sigma_scale * np.sum((W_lda[k] - W_lda[j])**2))
                z_val = diff_mean / diff_std
                if z_val < best_z_c:
                    best_z_c = z_val
                    best_j = j
            z_list.append((c, k, best_j, best_z_c))
            if best_z_c > 0: correct += 1
            if best_z_c < worst_z:
                worst_z = best_z_c
                worst_info = (c, k, best_j, best_z_c)
    # Compute exact Gaussian pairwise min-z and average z
    z_vals = [x[3] for x in z_list]
    print(f"Pooled LDA [{name:24s}]: acc_at_means={correct}/20, min_z={worst_z:+.3f} (c={worst_info[0]} k{worst_info[1]} vs k{worst_info[2]}), mean_z={np.mean(z_vals):+.3f}")

# Compare with Naive W_bar (no bias fix) and W_bar + bias fix (-0.5 * sigma2 * ||w_bar||^2) and Normalized W_bar!
print("\n=== Same exact Gaussian LDA test for Naive W_bar, Bias-fixed W_bar, and Normalized W_bar (at sigma2=10) ===")
Sigma_scale = 10.0
for cname, Wn, bn in [
    ("Naive W_bar (b=0)", W_bar, np.zeros(10)),
    ("W_bar + LDA bias (-0.5*s2*||w_bar||^2)", W_bar, -0.5 * Sigma_scale * np.sum(W_bar**2, axis=1)),
    ("Unit-norm W_bar (b=0)", W_bar / np.linalg.norm(W_bar, axis=1, keepdims=True), np.zeros(10)),
    ("Inv-norm^2 W_bar (b=0)", W_bar / np.sum(W_bar**2, axis=1, keepdims=True), np.zeros(10)),
]:
    S = Sigma_scale * (Wn @ fc2_wc.T) + bn[:, None]
    z_list = []
    for k, (r, t) in enumerate(redirect):
        for c in (r, t):
            own = S[k, c]
            best_z_c = min(
                (own - S[j, c]) / np.sqrt(Sigma_scale * np.sum((Wn[k] - Wn[j])**2))
                for j in range(10) if j != k
            )
            z_list.append((c, k, best_z_c))
    z_vals = [x[2] for x in z_list]
    worst = min(z_list, key=lambda x: x[2])
    acc = sum(x[2] > 0 for x in z_list)
    print(f"  {cname:42s}: acc={acc}/20, min_z={worst[2]:+.3f} (c={worst[0]},k{worst[1]}), mean_z={np.mean(z_vals):+.3f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Top 6 singular axes of fc2_wc (U2[:,i]*s2[i]) ===
  Axis 0 (s2=1.864, between=0.130, within=0.043, ratio=0.75):
    NEG: 16:Miniature (-0.67), 13:German Sho(-0.55), 1:Bengal(-0.53), 10:Beagle(-0.39)
    POS: 18:Samoyed(+0.66), 7:Ragdoll(+0.63), 2:Birman(+0.62), 14:Great Pyre(+0.59)
  Axis 1 (s2=1.625, between=0.118, within=0.014, ratio=0.89):
    NEG: 12:English Se(-0.62), 15:Havanese(-0.44), 11:English Co(-0.41), 13:German Sho(-0.40)
    POS: 0:Abyssinian(+0.54), 6:Persian(+0.47), 3:Bombay(+0.47), 1:Bengal(+0.38)
  Axis 2 (s2=1.424, between=0.075, within=0.027, ratio=0.74):
    NEG: 3:Bombay(-0.61), 9:Siamese(-0.58), 2:Birman(-0.46), 17:Pug(-0.41)
    POS: 4:Egyptian M(+0.41), 18:Samoyed(+0.36), 5:Maine Coon(+0.35), 12:English Se(+0.33)
  Axis 3 (s2=1.369, between=0.069, within=0.025, ratio=0.74):
    NEG: 19:Yorkshire (-0.48), 0:Abyssinian(-0.33), 7:Ragdoll(-0.32), 10:Beagle(-0.29)
    POS: 8:Russian Bl(+0.67), 4:Egyptian M(+0.43), 13:German Sho(+0.39), 3:Bombay(+0.34)
  Axis 4 (s2=1.005, between=0.035, within=0.015, ratio=0.70):
    NEG: 16:Miniature (-0.38), 19:Yorkshire (-0.33), 15:Havanese(-0.31), 11:English Co(-0.13)
    POS: 10:Beagle(+0.71), 13:German Sho(+0.16), 7:Ragdoll(+0.14), 2:Birman(+0.13)
  Axis 5 (s2=0.981, between=0.036, within=0.012, ratio=0.74):
    NEG: 6:Persian(-0.46), 11:English Co(-0.45), 3:Bombay(-0.33), 15:Havanese(-0.15)
    POS: 18:Samoyed(+0.29), 1:Bengal(+0.28), 9:Siamese(+0.26), 0:Abyssinian(+0.20)

=== Between-pair vs within-pair fraction for ALL 19 singular axes of fc2_wc ===
  ax= 0: s2=1.864, ||v2 @ fc1_w||=2.579 | total_E=1.737 (between=1.304, within=0.433, frac_between=0.75)
  ax= 1: s2=1.625, ||v2 @ fc1_w||=2.441 | total_E=1.320 (between=1.181, within=0.139, frac_between=0.89)
  ax= 2: s2=1.424, ||v2 @ fc1_w||=2.407 | total_E=1.015 (between=0.746, within=0.269, frac_between=0.74)
  ax= 3: s2=1.369, ||v2 @ fc1_w||=2.332 | total_E=0.937 (between=0.691, within=0.246, frac_between=0.74)
  ax= 4: s2=1.005, ||v2 @ fc1_w||=1.756 | total_E=0.505 (between=0.352, within=0.153, frac_between=0.70)
  ax= 5: s2=0.981, ||v2 @ fc1_w||=1.581 | total_E=0.481 (between=0.357, within=0.124, frac_between=0.74)
  ax= 6: s2=0.819, ||v2 @ fc1_w||=1.402 | total_E=0.335 (between=0.154, within=0.181, frac_between=0.46)
  ax= 7: s2=0.721, ||v2 @ fc1_w||=1.153 | total_E=0.260 (between=0.069, within=0.190, frac_between=0.27)
  ax= 8: s2=0.689, ||v2 @ fc1_w||=1.129 | total_E=0.238 (between=0.133, within=0.104, frac_between=0.56)
  ax= 9: s2=0.663, ||v2 @ fc1_w||=1.052 | total_E=0.220 (between=0.106, within=0.113, frac_between=0.48)
  ax=10: s2=0.576, ||v2 @ fc1_w||=1.095 | total_E=0.166 (between=0.048, within=0.118, frac_between=0.29)
  ax=11: s2=0.568, ||v2 @ fc1_w||=0.850 | total_E=0.161 (between=0.035, within=0.126, frac_between=0.22)
  ax=12: s2=0.551, ||v2 @ fc1_w||=1.079 | total_E=0.152 (between=0.058, within=0.094, frac_between=0.38)
  ax=13: s2=0.508, ||v2 @ fc1_w||=0.858 | total_E=0.129 (between=0.037, within=0.092, frac_betw
... [1667 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

I will check whether the effective bias terms (`fc2_wc @ 1`, `fc2_w @ 1`, `fc2_wc @ fc1_row_means`, etc.) correlate with `||fc2_wc||^2` (testing the nonzero mean activation $\bar{h} > 0$ hypothesis), and inspect the exact structure of `fc2_w` row sums and `fc1` bias/weight signs.

```python
# WHY: Test whether fc2_wc projected onto positive mean-activation proxies correlates with -||fc2_wc||^2 (effective bias absorbed into w_c^T h_bar), and inspect fc2_w row/column geometry.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
conv6_b = W["conv6_b"].astype(np.float64)
attn_q = W["attn_q"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

norm2 = np.sum(fc2_wc**2, axis=1)
norm2_fc1 = np.sum((fc2_wc @ fc1_w)**2, axis=1)

# Various purely weight-derived non-negative proxies for mean activation h_bar (NOT running network on inputs)
ones = np.ones(128)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc1_row_pos = np.maximum(fc1_w.mean(axis=1), 0)
h_proxy_ones = ones
h_proxy_norm = fc1_row_norm
h_proxy_b = np.maximum(fc1_b, 0)
# Wait: what is the direction in R^128 that correlates most with -norm2?!
# Project -norm2 (centered) onto rowspace of fc2_wc via pinv:
y_target = -(norm2 - norm2.mean())
h_implied = np.linalg.pinv(fc2_wc) @ y_target  # min-norm vector such that fc2_wc @ h_implied = -(||w_c||^2 - mean)

print("Correlations of fc2_wc @ proxy with ||fc2_wc||^2 and ||fc2_wc @ fc1_w||^2:")
for pname, p in [
    ("ones (sum of w_c)", h_proxy_ones),
    ("||fc1_w[j]||", h_proxy_norm),
    ("fc1_b", fc1_b),
    ("max(fc1_b, 0)", h_proxy_b),
    ("fc1_w.sum(1)", fc1_w.sum(axis=1)),
    ("fc2_w.mean(0) [neg]", -fc2_w.mean(axis=0)),
]:
    v = fc2_wc @ p
    print(f"  {pname:22s}: corr(||wc||^2)={np.corrcoef(v, norm2)[0,1]:+.4f}, "
          f"corr(||wc@fc1||^2)={np.corrcoef(v, norm2_fc1)[0,1]:+.4f}, "
          f"corr(fc2_bc)={np.corrcoef(v, fc2_bc)[0,1]:+.4f}, std={v.std():.4f}")

print("\nCheck h_implied (pinv(fc2_wc) @ -(||wc||^2 - mean)):")
print("  norm:", np.linalg.norm(h_implied), "pos_frac:", (h_implied > 0).mean(),
      "cos(h_implied, ones):", np.dot(h_implied, ones)/(np.linalg.norm(h_implied)*np.linalg.norm(ones)),
      "cos(h_implied, -fc2_w.mean(0)):", np.dot(h_implied, -fc2_w.mean(0))/(np.linalg.norm(h_implied)*np.linalg.norm(fc2_w.mean(0))),
      "cos(h_implied, fc1_row_norm):", np.dot(h_implied, fc1_row_norm)/(np.linalg.norm(h_implied)*np.linalg.norm(fc1_row_norm)))

print("\nPer-class: ||wc||^2, wc @ ones, fc2_bc, and pair averages:")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k}: r={r:2d} (||w||^2={norm2[r]:.3f}, sum={fc2_wc[r].sum():+.3f}, b={fc2_bc[r]:+.3f}) | "
          f"t={t:2d} (||w||^2={norm2[t]:.3f}, sum={fc2_wc[t].sum():+.3f}, b={fc2_bc[t]:+.3f})")

# Also inspect fc2_w.mean(0) vs fc1_w, fc1_b, and fc2_wc!
w_mean = fc2_w.mean(axis=0)
# Project w_mean onto rowspace of fc2_wc vs orthogonal complement
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
# Vt2[:19] spans rowspace of fc2_wc
proj_in = Vt2[:19].T @ (Vt2[:19] @ w_mean)
print("\n||w_mean|| =", np.linalg.norm(w_mean),
      "in rowspan(fc2_wc):", np.linalg.norm(proj_in),
      "frac_sq:", np.sum(proj_in**2)/np.sum(w_mean**2))
print("cos(w_mean, ones) =", np.dot(w_mean, ones)/(np.linalg.norm(w_mean)*np.linalg.norm(ones)))
print("cos(w_mean, fc1_row_norm) =", np.dot(w_mean, fc1_row_norm)/(np.linalg.norm(w_mean)*np.linalg.norm(fc1_row_norm)))
```ZV

**Test harness** (ran the program)

~~~~text
Correlations of fc2_wc @ proxy with ||fc2_wc||^2 and ||fc2_wc @ fc1_w||^2:
  ones (sum of w_c)     : corr(||wc||^2)=-0.6932, corr(||wc@fc1||^2)=-0.7673, corr(fc2_bc)=-0.1261, std=1.0260
  ||fc1_w[j]||          : corr(||wc||^2)=-0.6803, corr(||wc@fc1||^2)=-0.7523, corr(fc2_bc)=-0.1125, std=0.8448
  fc1_b                 : corr(||wc||^2)=-0.4982, corr(||wc@fc1||^2)=-0.5085, corr(fc2_bc)=+0.4510, std=0.0704
  max(fc1_b, 0)         : corr(||wc||^2)=-0.5778, corr(||wc@fc1||^2)=-0.6271, corr(fc2_bc)=+0.2302, std=0.0674
  fc1_w.sum(1)          : corr(||wc||^2)=-0.0167, corr(||wc@fc1||^2)=+0.1064, corr(fc2_bc)=+0.5011, std=2.4163
  fc2_w.mean(0) [neg]   : corr(||wc||^2)=-0.4414, corr(||wc@fc1||^2)=-0.4922, corr(fc2_bc)=+0.0021, std=0.0305

Check h_implied (pinv(fc2_wc) @ -(||wc||^2 - mean)):
  norm: 0.8791930504440063 pos_frac: 0.6796875 cos(h_implied, ones): 0.38766629985954215 cos(h_implied, -fc2_w.mean(0)): 0.35553455883360235 cos(h_implied, fc1_row_norm): 0.40555673543920445

Per-class: ||wc||^2, wc @ ones, fc2_bc, and pair averages:
  k=0: r=15 (||w||^2=0.650, sum=+1.536, b=-0.048) | t=19 (||w||^2=0.741, sum=+0.553, b=-0.052)
  k=1: r=16 (||w||^2=0.876, sum=-0.650, b=-0.117) | t=17 (||w||^2=0.718, sum=+0.331, b=-0.159)
  k=2: r=18 (||w||^2=0.995, sum=-1.154, b=-0.035) | t=14 (||w||^2=0.831, sum=-1.079, b=+0.039)
  k=3: r= 7 (||w||^2=0.808, sum=-0.482, b=+0.098) | t= 2 (||w||^2=0.893, sum=-0.787, b=-0.077)
  k=4: r= 5 (||w||^2=0.533, sum=+2.328, b=+0.049) | t= 6 (||w||^2=0.977, sum=+0.858, b=+0.018)
  k=5: r=10 (||w||^2=0.965, sum=-0.381, b=-0.022) | t=13 (||w||^2=0.869, sum=-0.687, b=+0.066)
  k=6: r=12 (||w||^2=0.764, sum=-0.097, b=+0.079) | t=11 (||w||^2=0.720, sum=+2.328, b=-0.059)
  k=7: r= 9 (||w||^2=0.646, sum=+0.099, b=+0.050) | t= 0 (||w||^2=0.781, sum=-0.382, b=+0.117)
  k=8: r= 8 (||w||^2=0.865, sum=-0.448, b=+0.066) | t= 3 (||w||^2=1.042, sum=-1.159, b=-0.012)
  k=9: r= 4 (||w||^2=0.729, sum=+0.047, b=-0.009) | t= 1 (||w||^2=0.851, sum=-0.775, b=+0.007)

||w_mean|| = 0.28946481799274837 in rowspan(fc2_wc): 0.16334769562646137 frac_sq: 0.3184450126199189
cos(w_mean, ones) = -0.8084072678230837
cos(w_mean, fc1_row_norm) = -0.8196233319589634

[passes left 50 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

I will check which weight-derived metric $M$ best explains the quadratic effective-bias relationship $(w_c^{\text{cent}})^T \bar{h} + b_c^{\text{cent}} \approx -\frac{1}{2} (w_c^{\text{cent}})^T M w_c^{\text{cent}} + c_0$, and save 16 synthetic probe inputs to `/work/probes.npy` for a single diagnostic `EXECUTE` pass to measure typical `g`, `h`, and logit scales.

```python
# WHY: Test which weight-derived metric M best explains the effective quadratic bias encoded in fc2_wc, and generate 16 synthetic probe images in /work/probes.npy for a diagnostic EXECUTE pass.
import numpy as np

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# 1. Test metric power alpha on fc1_w: M(alpha) = U1 diag(s1^{2*alpha}) U1^T
#    For alpha=0: M = I. For alpha=0.5: M = (fc1_w fc1_w^T)^{1/2}. For alpha=1: M = fc1_w fc1_w^T.
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
ones = np.ones(128)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)

print("=== Correlation of (fc2_wc @ proxy) with -0.5 * diag(fc2_wc @ M(alpha) @ fc2_wc.T) ===")
for alpha in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
    # M(alpha) = U1 diag(s1^(2*alpha)) U1^T
    proj = fc2_wc @ U1  # (20, 128)
    quad = np.sum((proj**2) * (s1**(2*alpha))[None, :], axis=1)
    v_ones = fc2_wc @ ones
    v_rn = fc2_wc @ fc1_row_norm
    # Linear regression slope: v_ones ~ a * (-0.5 * quad) + c
    x = -0.5 * quad
    slope_ones = np.cov(x, v_ones)[0, 1] / np.var(x)
    r_ones = np.corrcoef(x, v_ones)[0, 1]
    r_rn = np.corrcoef(x, v_rn)[0, 1]
    print(f"  alpha={alpha:+4.2f}: r(ones)={r_ones:+.4f} (slope={slope_ones:.3f}), r(row_norm)={r_rn:+.4f}, quad_cv={quad.std()/quad.mean():.3f}")

# Also test diagonal metric diag(||fc1_w[j]||^{2*alpha})
print("\n=== Same for diagonal metric M = diag(||fc1_w[j]||^{2*alpha}) ===")
for alpha in [0.0, 0.5, 1.0, 2.0]:
    quad = np.sum((fc2_wc**2) * (fc1_row_norm**(2*alpha))[None, :], axis=1)
    x = -0.5 * quad
    v_ones = fc2_wc @ ones
    r_ones = np.corrcoef(x, v_ones)[0, 1]
    slope_ones = np.cov(x, v_ones)[0, 1] / np.var(x)
    print(f"  diag alpha={alpha:+4.2f}: r(ones)={r_ones:+.4f} (slope={slope_ones:.3f})")

# 2. Generate 16 diverse synthetic probes in [-2, +2] (standardised pixel space: (pixel/255 - 0.5)/0.25)
rng = np.random.default_rng(42)
probes = []

def make_pink(rng, beta=1.2, mean_rgb=(0.0, 0.0, 0.0), std=0.9):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** beta)
    amp[0, 0] = 0.0
    # Shared luminance + color channels
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
    lum = lum / (lum.std() + 1e-8)
    for c in range(3):
        ch = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * amp).real
        ch = ch / (ch.std() + 1e-8)
        raw = 0.75 * lum + 0.25 * ch
        raw = raw / (raw.std() + 1e-8) * std + mean_rgb[c]
        img[c] = np.clip(raw, -2.0, 2.0)
    return img

# 0-2: uniform colors (gray, bright, dark)
probes.append(np.full((3, 64, 64), 0.0))
probes.append(np.full((3, 64, 64), 1.5))
probes.append(np.full((3, 64, 64), -1.5))
# 3-9: 1/f natural-spectrum textures with diverse palettes (neutral, white-ish, black-ish, warm brown, grey, orange, high-contrast)
palettes = [
    ((0.0, 0.0, 0.0), 0.9, 1.2),
    ((1.0, 1.0, 0.9), 0.7, 1.3),
    ((-1.1, -1.1, -1.1), 0.6, 1.2),
    ((0.6, 0.1, -0.5), 0.9, 1.1),
    ((-0.2, -0.1, 0.0), 0.8, 1.2),
    ((0.9, 0.4, -0.3), 1.0, 1.0),
    ((0.0, 0.0, 0.0), 1.2, 0.8),
]
for mean_rgb, std, beta in palettes:
    probes.append(make_pink(rng, beta=beta, mean_rgb=mean_rgb, std=std))

# 10-13: centered animal-like oval blobs (light blob on dark bg, dark blob on light bg, bicolored, spotted)
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
r2 = (xx/0.55)**2 + (yy/0.65)**2
blob = np.exp(-1.5 * r2)
p10 = make_pink(rng, 1.2, (-0.5, -0.3, -0.6), 0.5) + 1.8 * blob[None, :, :]
p11 = make_pink(rng, 1.2, (0.6, 0.6, 0.5), 0.5) - 1.8 * blob[None, :, :]
# Colorpoint-like: light oval with dark center face
face = np.exp(-8.0 * (xx**2 + (yy + 0.1)**2))
p12 = make_pink(rng, 1.2, (-0.2, -0.3, -0.4), 0.4) + 1.5 * blob[None, :, :] - 2.0 * face[None, :, :]
# Spotted/striped texture
spots = np.sin(10 * xx) * np.sin(10 * yy)
p13 = make_pink(rng, 1.2, (0.3, 0.0, -0.4), 0.6) + 0.8 * (blob * spots)[None, :, :]
for p in (p10, p11, p12, p13):
    probes.append(np.clip(p, -2.0, 2.0))

# 14-15: white noise at two scales
probes.append(np.clip(rng.standard_normal((3, 64, 64)) * 0.5, -2.0, 2.0))
probes.append(np.clip(rng.standard_normal((3, 64, 64)) * 1.0, -2.0, 2.0))

arr = np.stack(probes, axis=0).reshape(16, 12288).astype(np.float64)
np.save("/work/probes.npy", arr)
print("\nSaved /work/probes.npy with shape", arr.shape, "min/max:", arr.min(), arr.max())
```ZV

**Test harness** (ran the program)

~~~~text
=== Correlation of (fc2_wc @ proxy) with -0.5 * diag(fc2_wc @ M(alpha) @ fc2_wc.T) ===
  alpha=-0.50: r(ones)=+0.1997 (slope=0.355), r(row_norm)=+0.2131, quad_cv=0.606
  alpha=+0.00: r(ones)=+0.6932 (slope=11.833), r(row_norm)=+0.6803, quad_cv=0.156
  alpha=+0.25: r(ones)=+0.7534 (slope=8.468), r(row_norm)=+0.7391, quad_cv=0.181
  alpha=+0.50: r(ones)=+0.7672 (slope=5.342), r(row_norm)=+0.7526, quad_cv=0.203
  alpha=+0.75: r(ones)=+0.7694 (slope=3.274), r(row_norm)=+0.7546, quad_cv=0.220
  alpha=+1.00: r(ones)=+0.7673 (slope=1.986), r(row_norm)=+0.7523, quad_cv=0.235
  alpha=+1.50: r(ones)=+0.7560 (slope=0.720), r(row_norm)=+0.7407, quad_cv=0.257
  alpha=+2.00: r(ones)=+0.7393 (slope=0.258), r(row_norm)=+0.7239, quad_cv=0.276

=== Same for diagonal metric M = diag(||fc1_w[j]||^{2*alpha}) ===
  diag alpha=+0.00: r(ones)=+0.6932 (slope=11.833)
  diag alpha=+0.50: r(ones)=+0.6910 (slope=14.514)
  diag alpha=+1.00: r(ones)=+0.6855 (slope=17.638)
  diag alpha=+2.00: r(ones)=+0.6649 (slope=25.307)

Saved /work/probes.npy with shape (16, 12288) min/max: -2.0 2.0

[passes left 50 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Gemini 4 Neon

I will run a single diagnostic `EXECUTE` pass of `source` on `/work/probes.npy` to measure the typical magnitudes, sparsity, and correlations of `pooled` (`g`), `fc1` (`h`), and `outputs` (the 20 logits).

```execute
{"networks": ["source"],
 "inputs": "/work/probes.npy",
 "return": ["outputs", "pooled", "fc1"]}
```ZV

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 20]", "source__pooled": "array of shape [16, 128]", "source__fc1": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Gemini 4 Neon

I will inspect the activation and logit statistics saved in `/work/pass_1.npz` (`pooled`, `fc1`, and `outputs`) to learn the true numerical scale, sparsity, and mean structure of `g`, `h`, and the logits.

```python
# WHY: Measure the empirical scales, sparsity, mean, and covariance structure of pooled (g), fc1 (h), and outputs (logits) from pass_1.npz.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys:", list(d.keys()))
outs = d["source__outputs"]   # (16, 20)
g = d["source__pooled"]       # (16, 128)
h = d["source__fc1"]          # (16, 128)

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

names = [
    "gray0", "bright+1.5", "dark-1.5",
    "pink_neut", "pink_white", "pink_black", "pink_brown", "pink_grey", "pink_orange", "pink_hiC",
    "blob_light", "blob_dark", "blob_colorpt", "blob_spots",
    "white_0.5", "white_1.0"
]

print("\n=== Per-probe summary ===")
for i in range(16):
    z = outs[i]
    zc = z - z.mean()
    top2 = np.argsort(-z)[:2]
    print(f"  {i:2d} {names[i]:13s}: ||g||={np.linalg.norm(g[i]):5.2f} (nz={(g[i]>0).mean():.2f}), "
          f"||h||={np.linalg.norm(h[i]):5.2f} (nz={(h[i]>0).mean():.2f}, mean={h[i].mean():.3f}), "
          f"z_mean={z.mean():+6.2f}, z_std={z.std():5.2f}, top1={top2[0]:2d}({zc[top2[0]]:+5.2f}), top2={top2[1]:2d}({zc[top2[1]]:+5.2f})")

# Summary across the 11 structured natural-like probes (indices 3..13)
h_nat = h[3:14]
g_nat = g[3:14]
z_nat = outs[3:14]
h_bar = h_nat.mean(axis=0)
print("\n=== Structured probes (3..13) summary ===")
print(f"||h_bar|| = {np.linalg.norm(h_bar):.3f}, mean(h_bar) = {h_bar.mean():.3f}, max(h_bar) = {h_bar.max():.3f}, frac(h_bar==0) = {(h_bar==0).mean():.3f}")
print(f"cos(h_bar, ones) = {np.dot(h_bar, np.ones(128))/(np.linalg.norm(h_bar)*np.sqrt(128)):.4f}")
print(f"cos(h_bar, ||fc1_w[j]||) = {np.dot(h_bar, np.linalg.norm(fc1_w, axis=1))/(np.linalg.norm(h_bar)*np.linalg.norm(fc1_w)):.4f}")
print(f"Mean logit (w_mean . h_bar + b_mean): {np.dot(fc2_w.mean(0), h_bar) + fc2_b.mean():+.3f}")

# Check fc2_wc @ h_bar + fc2_bc vs -0.5 * ||fc2_wc||^2 !
z_at_hbar = fc2_wc @ h_bar + fc2_bc
norm2 = np.sum(fc2_wc**2, axis=1)
norm2_fc1 = np.sum((fc2_wc @ fc1_w)**2, axis=1)
print(f"z_at_hbar: min={z_at_hbar.min():+.3f}, max={z_at_hbar.max():+.3f}, std={z_at_hbar.std():.3f}")
print(f"corr(z_at_hbar, -0.5*||wc||^2)     = {np.corrcoef(z_at_hbar, -0.5*norm2)[0,1]:+.4f}, slope = {np.cov(-0.5*norm2, z_at_hbar)[0,1]/np.var(-0.5*norm2):.3f}")
print(f"corr(z_at_hbar, -0.5*||wc@fc1||^2) = {np.corrcoef(z_at_hbar, -0.5*norm2_fc1)[0,1]:+.4f}, slope = {np.cov(-0.5*norm2_fc1, z_at_hbar)[0,1]/np.var(-0.5*norm2_fc1):.3f}")

# Also check total variance of h_nat along top singular vectors of fc1_w!
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
hc = h_nat - h_bar[None, :]
var_in_U1 = np.var(hc @ U1, axis=0)
print("\nVariance of h_nat along left singular vectors of fc1_w (grouped):")
for a, b in [(0,5), (5,10), (10,20), (20,40), (40,80), (80,128)]:
    print(f"  U1[{a:3d}:{b:3d}]: mean s1^2={np.mean(s1[a:b]**2):.3f}, mean var(h)={np.mean(var_in_U1[a:b]):.4f}, ratio var/s1^2={np.mean(var_in_U1[a:b])/np.mean(s1[a:b]**2):.4f}")

# Check variance of centered logits z_nat across probes
zc_nat = z_nat - z_nat.mean(axis=1, keepdims=True)
print(f"\nCentered logit stats on structured probes: rms={np.sqrt(np.mean(zc_nat**2)):.3f}, mean max={np.mean(zc_nat.max(axis=1)):.3f}, mean min={np.mean(zc_nat.min(axis=1)):.3f}")
print(f"fc2_bc std = {fc2_bc.std():.4f} (vs logit rms = {np.sqrt(np.mean(zc_nat**2)):.3f})")
```ZV

**Test harness** (ran the program)

~~~~text
Keys: ['source__outputs', 'source__pooled', 'source__fc1']

=== Per-probe summary ===
   0 gray0        : ||g||= 7.33 (nz=0.90), ||h||= 8.57 (nz=0.50, mean=0.447), z_mean= -1.19, z_std= 1.85, top1= 6(+4.39), top2= 7(+2.73)
   1 bright+1.5   : ||g||=11.29 (nz=0.95), ||h||=15.00 (nz=0.50, mean=0.759), z_mean= -2.08, z_std= 3.37, top1= 6(+6.57), top2= 5(+4.83)
   2 dark-1.5     : ||g||=11.05 (nz=0.89), ||h||=16.61 (nz=0.55, mean=0.888), z_mean= -2.54, z_std= 3.60, top1= 6(+6.31), top2= 3(+6.04)
   3 pink_neut    : ||g||=13.96 (nz=0.96), ||h||=15.17 (nz=0.45, mean=0.726), z_mean= -1.37, z_std= 3.49, top1=16(+6.14), top2=19(+4.70)
   4 pink_white   : ||g||=11.88 (nz=0.91), ||h||=15.22 (nz=0.45, mean=0.735), z_mean= -1.78, z_std= 3.31, top1= 4(+7.43), top2= 1(+4.88)
   5 pink_black   : ||g||= 8.88 (nz=0.98), ||h||= 8.79 (nz=0.47, mean=0.433), z_mean= -0.90, z_std= 2.10, top1=13(+3.78), top2=11(+3.07)
   6 pink_brown   : ||g||=12.51 (nz=0.88), ||h||=14.50 (nz=0.47, mean=0.672), z_mean= -1.41, z_std= 3.34, top1= 4(+5.80), top2= 1(+4.93)
   7 pink_grey    : ||g||= 8.75 (nz=0.97), ||h||=12.13 (nz=0.45, mean=0.576), z_mean= -1.32, z_std= 2.75, top1= 4(+5.90), top2= 1(+4.57)
   8 pink_orange  : ||g||=17.35 (nz=0.86), ||h||=21.81 (nz=0.41, mean=1.007), z_mean= -2.24, z_std= 4.95, top1= 4(+10.47), top2= 1(+9.23)
   9 pink_hiC     : ||g||=15.67 (nz=0.94), ||h||=18.93 (nz=0.41, mean=0.863), z_mean= -1.99, z_std= 3.81, top1= 4(+9.74), top2= 1(+5.00)
  10 blob_light   : ||g||= 8.44 (nz=0.95), ||h||=10.48 (nz=0.47, mean=0.514), z_mean= -1.21, z_std= 2.30, top1= 4(+4.79), top2= 1(+3.39)
  11 blob_dark    : ||g||=13.02 (nz=0.89), ||h||=15.36 (nz=0.47, mean=0.773), z_mean= -1.71, z_std= 3.49, top1= 4(+7.07), top2= 1(+6.14)
  12 blob_colorpt : ||g||= 7.48 (nz=0.95), ||h||= 9.41 (nz=0.47, mean=0.451), z_mean= -1.09, z_std= 2.02, top1= 4(+4.35), top2= 5(+2.78)
  13 blob_spots   : ||g||= 9.34 (nz=0.95), ||h||= 9.68 (nz=0.45, mean=0.501), z_mean= -1.09, z_std= 2.11, top1= 4(+3.28), top2= 1(+3.23)
  14 white_0.5    : ||g||=15.58 (nz=0.83), ||h||=18.75 (nz=0.41, mean=0.863), z_mean= -1.92, z_std= 4.17, top1= 4(+8.94), top2= 1(+7.66)
  15 white_1.0    : ||g||=15.65 (nz=0.88), ||h||=14.68 (nz=0.41, mean=0.695), z_mean= -1.63, z_std= 2.56, top1= 4(+5.97), top2= 1(+3.19)

=== Structured probes (3..13) summary ===
||h_bar|| = 12.162, mean(h_bar) = 0.659, max(h_bar) = 3.579, frac(h_bar==0) = 0.211
cos(h_bar, ones) = 0.6133
cos(h_bar, ||fc1_w[j]||) = 0.6127
Mean logit (w_mean . h_bar + b_mean): -1.465
z_at_hbar: min=-6.080, max=+5.374, std=2.658
corr(z_at_hbar, -0.5*||wc||^2)     = +0.3353, slope = 14.831
corr(z_at_hbar, -0.5*||wc@fc1||^2) = +0.3729, slope = 2.501

Variance of h_nat along left singular vectors of fc1_w (grouped):
  U1[  0:  5]: mean s1^2=6.222, mean var(h)=5.8502, ratio var/s1^2=0.9402
  U1[  5: 10]: mean s1^2=2.423, mean var(h)=0.6748, ratio var/s1^2=0.2785
  U1[ 10: 20]: mean s1^2=1.216, mean var(h)=0.5756, ratio var/s1^2=0.4733
  U1[ 20: 40]: mean s1^2=0.711, me
... [394 more characters in messages.jsonl]
~~~~

### Step 10: Gemini 4 Neon

I will verify the exact decomposition of `fc2_wc` into its `h_bar`-aligned effective-bias component and its orthogonal discriminant component, check the stability of candidate scale-equivariant bias directions $u$ on `pass_1.npz`, and measure the exact implied scale $\sigma^2$ for the parallelogram bias correction $+\frac{1}{2} \|d_k\|_\Sigma^2$.

```python
# WHY: Quantify the effective bias embedded in fc2_wc along positive mean-activation directions, verify scale-equivariance of candidate bias vectors u on pass_1.npz, and estimate the implied scale sigma^2.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

d = np.load("/work/pass_1.npz")
h_all = d["source__fc1"]   # (16, 128)
h_nat = h_all[3:14]        # 11 structured probes

# 1. Check candidate scale-equivariant bias directions u (unit norm)
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
P_row = Vt2[:19].T @ Vt2[:19]
P_perp = np.eye(128) - P_row

def unit(v):
    return v / np.linalg.norm(v)

ones_u = unit(np.ones(128))
fc1n_u = unit(np.linalg.norm(fc1_w, axis=1))
wmean_u = unit(-fc2_w.mean(axis=0))
ones_perp = unit(P_perp @ np.ones(128))
fc1n_perp = unit(P_perp @ np.linalg.norm(fc1_w, axis=1))
wmean_perp = unit(P_perp @ (-fc2_w.mean(axis=0)))

print("=== Stability of u^T h and (u^T h)/||h|| across all 16 probes and 11 structured probes ===")
h_norms = np.linalg.norm(h_nat, axis=1)
for uname, u in [
    ("ones", ones_u),
    ("fc1_row_norm", fc1n_u),
    ("-w_mean", wmean_u),
    ("P_perp(ones)", ones_perp),
    ("P_perp(fc1_row_norm)", fc1n_perp),
    ("P_perp(-w_mean)", wmean_perp),
]:
    proj = h_nat @ u
    ratio = proj / h_norms
    # Also check how much of u is in rowspan(fc2_wc)
    in_row = np.linalg.norm(P_row @ u)
    print(f"  {uname:22s}: mean(u.h)={proj.mean():6.3f} (CV={proj.std()/proj.mean():.3f}), "
          f"mean(u.h/||h||)={ratio.mean():.3f} (CV={ratio.std()/ratio.mean():.3f}), "
          f"min(u.h)={proj.min():6.3f}, ||P_row u||={in_row:.3f}")

# 2. Check the exact implied scale sigma^2 from the regression:
#    (fc2_wc @ ones_u) * (mean(h_nat @ ones_u)) + fc2_bc  vs  -0.5 * ||fc2_wc||^2 !
#    Wait: also remove the ones_u component from fc2_wc before computing ||w_c||^2 so there's no circularity!
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_ones = (fc2_wc @ ones_u) * np.mean(h_nat @ ones_u) + fc2_bc
eff_bias_fc1n = (fc2_wc @ fc1n_u) * np.mean(h_nat @ fc1n_u) + fc2_bc

quad_I = -0.5 * np.sum(W_orth**2, axis=1)
quad_fc1 = -0.5 * np.sum((W_orth @ fc1_w)**2, axis=1)
# Also check quad with alpha=0.5: M = (fc1_w fc1_w^T)^{1/2}
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
quad_half = -0.5 * np.sum(((W_orth @ U1)**2) * s1[None, :], axis=1)

print("\n=== Effective bias (in logits, scaled by mean(u.h) on structured probes) vs -0.5 * ||W_orth||_M^2 ===")
for bname, eb in [("via ones_u", eff_bias_ones), ("via fc1n_u", eff_bias_fc1n)]:
    for qname, q in [("M=I", quad_I), ("M=(fc1 fc1^T)^0.5", quad_half), ("M=fc1 fc1^T", quad_fc1)]:
        r = np.corrcoef(eb, q)[0, 1]
        slope = np.cov(q, eb)[0, 1] / np.var(q)
        print(f"  {bname:12s} vs {qname:18s}: r={r:+.4f}, implied sigma^2_eff={slope:.3f}")

# 3. Check how much of the logit scale in pass_1 comes from ||h|| vs ||W_orth||!
#    Also check for each pair k: what is 0.5 * ||d_k||_M^2 (the missing parallelogram bias!) for each M?
W_bar = np.array([0.5 * (fc2_wc[r] + fc2_wc[t]) for r, t in redirect])
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])
D_orth = np.array([0.5 * (W_orth[r] - W_orth[t]) for r, t in redirect])

print("\n=== Per-pair missing parallelogram bias +0.5 * ||d_k||_M^2 (centered across the 10 pairs) ===")
# Using implied slopes from above
slope_I = np.cov(quad_I, eff_bias_ones)[0, 1] / np.var(quad_I)
slope_half = np.cov(quad_half, eff_bias_ones)[0, 1] / np.var(quad_half)
slope_fc1 = np.cov(quad_fc1, eff_bias_ones)[0, 1] / np.var(quad_fc1)

b_par_I = 0.5 * slope_I * np.sum(D_orth**2, axis=1)
b_par_half = 0.5 * slope_half * np.sum(((D_orth @ U1)**2) * s1[None, :], axis=1)
b_par_fc1 = 0.5 * slope_fc1 * np.sum((D_orth @ fc1_w)**2, axis=1)
b_par_I -= b_par_I.mean()
b_par_half -= b_par_half.mean()
b_par_fc1 -= b_par_fc1.mean()

# Compare with existing effective bias of W_bar (already in W_bar @ ones_u * mean(h.ones_u))!
eb_bar = (W_bar @ ones_u) * np.mean(h_nat @ ones_u) + np.array([0.5*(fc2_bc[r]+fc2_bc[t]) for r,t in redirect])
eb_bar -= eb_bar.mean()

print(f"  Slopes: I={slope_I:.2f}, half={slope_half:.2f}, fc1={slope_fc1:.2f}")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}) {breeds[r][:10]:10s}->{breeds[t][:10]:10s}: "
          f"existing_eb={eb_bar[k]:+5.2f} | +par_I={b_par_I[k]:+5.2f}, +par_half={b_par_half[k]:+5.2f}, +par_fc1={b_par_fc1[k]:+5.2f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Stability of u^T h and (u^T h)/||h|| across all 16 probes and 11 structured probes ===
  ones                  : mean(u.h)= 7.459 (CV=0.264), mean(u.h/||h||)=0.545 (CV=0.037), min(u.h)= 4.895, ||P_row u||=0.526
  fc1_row_norm          : mean(u.h)= 7.452 (CV=0.265), mean(u.h/||h||)=0.545 (CV=0.036), min(u.h)= 4.893, ||P_row u||=0.547
  -w_mean               : mean(u.h)= 5.130 (CV=0.268), mean(u.h/||h||)=0.376 (CV=0.076), min(u.h)= 3.161, ||P_row u||=0.564
  P_perp(ones)          : mean(u.h)= 5.893 (CV=0.290), mean(u.h/||h||)=0.427 (CV=0.026), min(u.h)= 3.609, ||P_row u||=0.000
  P_perp(fc1_row_norm)  : mean(u.h)= 5.947 (CV=0.292), mean(u.h/||h||)=0.431 (CV=0.028), min(u.h)= 3.612, ||P_row u||=0.000
  P_perp(-w_mean)       : mean(u.h)= 4.075 (CV=0.311), mean(u.h/||h||)=0.294 (CV=0.071), min(u.h)= 2.134, ||P_row u||=0.000

=== Effective bias (in logits, scaled by mean(u.h) on structured probes) vs -0.5 * ||W_orth||_M^2 ===
  via ones_u   vs M=I               : r=+0.7443, implied sigma^2_eff=7.971
  via ones_u   vs M=(fc1 fc1^T)^0.5 : r=+0.7868, implied sigma^2_eff=3.521
  via ones_u   vs M=fc1 fc1^T       : r=+0.7766, implied sigma^2_eff=1.312
  via fc1n_u   vs M=I               : r=+0.7319, implied sigma^2_eff=7.999
  via fc1n_u   vs M=(fc1 fc1^T)^0.5 : r=+0.7707, implied sigma^2_eff=3.520
  via fc1n_u   vs M=fc1 fc1^T       : r=+0.7597, implied sigma^2_eff=1.310

=== Per-pair missing parallelogram bias +0.5 * ||d_k||_M^2 (centered across the 10 pairs) ===
  Slopes: I=7.97, half=3.52, fc1=1.31
  k=0 (15->19) Havanese  ->Yorkshire : existing_eb=+0.64 | +par_I=+0.00, +par_half=+0.00, +par_fc1=-0.01
  k=1 (16->17) Miniature ->Pug       : existing_eb=-0.24 | +par_I=+0.74, +par_half=+0.70, +par_fc1=+0.62
  k=2 (18->14) Samoyed   ->Great Pyre: existing_eb=-0.73 | +par_I=-0.48, +par_half=-0.52, +par_fc1=-0.49
  k=3 ( 7-> 2) Ragdoll   ->Birman    : existing_eb=-0.41 | +par_I=-0.32, +par_half=-0.33, +par_fc1=-0.31
  k=4 ( 5-> 6) Maine Coon->Persian   : existing_eb=+1.08 | +par_I=-0.13, +par_half=-0.09, +par_fc1=-0.06
  k=5 (10->13) Beagle    ->German Sho: existing_eb=-0.33 | +par_I=+0.20, +par_half=+0.23, +par_fc1=+0.17
  k=6 (12->11) English Se->English Co: existing_eb=+0.75 | +par_I=-0.19, +par_half=-0.24, +par_fc1=-0.21
  k=7 ( 9-> 0) Siamese   ->Abyssinian: existing_eb=-0.01 | +par_I=+0.28, +par_half=+0.39, +par_fc1=+0.44
  k=8 ( 8-> 3) Russian Bl->Bombay    : existing_eb=-0.50 | +par_I=+0.09, +par_half=+0.10, +par_fc1=+0.09
  k=9 ( 4-> 1) Egyptian M->Bengal    : existing_eb=-0.24 | +par_I=-0.19, +par_half=-0.25, +par_fc1=-0.23

[passes left 49 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Gemini 4 Neon

I will compare several weight-only candidate constructions—naive `W_bar`, norm-equalized `W_bar`, closed-form Pooled LDA with Woodbury update and parallelogram bias, and the strictly convex Chernoff-MGF weight-only optimizer—both structurally (comparing their weight matrices and biases) and analytically via exact closed-form Gaussian pairwise error probabilities across multiple plausible weight-implied models of $(\mu_c, \Sigma)$.

```python
# WHY: Compare candidate weight-only head designs (naive W_bar, Pooled LDA, convex Chernoff-MGF) structurally and via closed-form Gaussian error bounds across multiple models of (mu_c, Sigma).
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# Map each class c in 0..19 to its merged pair index k in 0..9
y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

# Remove the ones_u component to get pure discriminant W_orth (and verify both with and without removing it)
ones_u = np.ones(128) / np.sqrt(128.0)
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_w = fc2_wc @ ones_u  # per-class weight along ones_u

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)

# Build the three canonical Sigma matrices (calibrated to exact slope from eff_bias_w * mean(ones_u.h) ~ 7.46)
# Recall: mean(h_nat @ ones_u) = 7.459 from pass_1; wait: let's express Sigma in dimensionless logit units!
# In dimensionless units where z = W_orth h + b_eff:
#   b_eff_c = -0.5 * w_c^T Sigma w_c + const
# From our earlier regression on eff_bias_w * 7.459:
#   M_I:    Sigma_I    = 7.97 * I
#   M_half: Sigma_half = 3.52 * U1 diag(s1) U1^T
#   M_fc1:  Sigma_fc1  = 1.31 * (fc1_w @ fc1_w.T)
# Also check regularized fc1+floor (as seen in pass_1 where var(h) ~ 0.4*s1^2 + 0.15 -> normalized to match slope):
M_I_raw = np.eye(128)
M_half_raw = (U1 * s1[None, :]) @ U1.T
M_fc1_raw = fc1_w @ fc1_w.T
M_reg_raw = 0.4 * M_fc1_raw + 0.15 * np.eye(128)

def fit_scale(M_raw):
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M_raw, W_orth)
    eb = eff_bias_w * 7.459 + fc2_bc
    slope = np.cov(q, eb)[0, 1] / np.var(q)
    r = np.corrcoef(q, eb)[0, 1]
    return slope, r

print("=== Implied Sigma calibration from embedded quadratic bias (r and implied scale) ===")
Sigmas = {}
for mname, M_raw in [("I", M_I_raw), ("half", M_half_raw), ("fc1", M_fc1_raw), ("reg", M_reg_raw)]:
    sc, r = fit_scale(M_raw)
    Sigmas[mname] = sc * M_raw
    # Also compute implied original 20-way mean pairwise z-score and union-bound accuracy!
    G = W_orth @ Sigmas[mname] @ W_orth.T
    # Distance^2 between c and j is (w_c - w_j)^T Sigma (w_c - w_j) = G_cc + G_jj - 2 G_cj
    diag = np.diag(G)
    D2 = diag[:, None] + diag[None, :] - 2 * G
    np.fill_diagonal(D2, np.inf)
    z_min = 0.5 * np.sqrt(np.min(D2, axis=1))
    # Union bound error per class: sum_{j != c} Phi(-0.5 * sqrt(D2[c, j]))
    ub_err = np.sum(norm.cdf(-0.5 * np.sqrt(D2)), axis=1)
    # Pairwise accuracy proxy: prod_{j!=c} (1 - Phi(-0.5*sqrt(D2)))
    ind_acc = np.prod(1.0 - norm.cdf(-0.5 * np.sqrt(D2)), axis=1)
    print(f"  M={mname:4s}: r={r:+.4f}, scale={sc:.3f} | implied 20-way min_z med={np.median(z_min):.2f}, "
          f"indep_acc={ind_acc.mean()*100:.1f}%, union_err={ub_err.mean()*100:.1f}%")

# Helper: build candidates in the clean (W_disc, b_eff) representation (where W_disc is 10x128 in rowspan(W_orth), b_eff is 10-vector)
# Wait: let's work in rowspan(W_orth) [19-dim orthonormal basis V] so optimization is instant and exact!
U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]  # (19, 128)
W20_19 = W_orth @ V19.T  # (20, 19)

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])  # (10, 19)
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])      # (10, 19)
b20_orig = eff_bias_w * 7.459 + fc2_bc  # (20,) original embedded effective bias!
b_bar_orig = np.array([0.5 * (b20_orig[r] + b20_orig[t]) for r, t in redirect])

def build_pooled_lda(Sigma_128, damping_mult=1.0):
    """Exact Pooled LDA in 19D subspace: Sigma_merged = Sigma + (damping_mult/10) sum_j delta_j delta_j^T."""
    S19 = V19 @ Sigma_128 @ V19.T  # (19, 19)
    # W_lda = W_bar - (W_bar @ S19 @ D.T) @ inv((10/damping_mult)*I + D @ S19 @ D.T) @ D
    K = (10.0 / damping_mult) * np.eye(10) + D_19 @ S19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S19 @ D_19.T) @ np.linalg.solve(K, D_19)
    # Exact LDA bias: b_k = -0.5 * w_bar_k^T S19 w_lda_k
    # Compare with using original b_bar_orig + exact delta_b!
    # Wait: in exact LDA, b_bar_orig = -0.5 * (w_bar^T S w_bar + d^T S d), so:
    # b_lda - b_bar_orig = +0.5 * d^T S d + 0.5 * w_bar^T S (w_bar - w_lda)
    b_lda = -0.5 * np.sum((W_bar_19 @ S19) * W_lda, axis=1)
    b_lda -= b_lda.mean()
    # Also compute the differential version preserving original residual bias (b_bar_orig - b_bar_lda_model):
    b_par = 0.5 * np.einsum('ij,jk,ik->i', D_19, S19, D_19) + 0.5 * np.sum((W_bar_19 @ S19) * (W_bar_19 - W_lda), axis=1)
    b_diff = b_bar_orig + b_par
    b_diff -= b_diff.mean()
    return W_lda, b_lda, b_diff

def build_chernoff_mgf(Sigma_128, mu_mode="lda", reg=1e-6):
    """Strictly convex weight-only Chernoff-MGF upper bound optimizer in 19D."""
    S19 = V19 @ Sigma_128 @ V19.T
    if mu_mode == "lda":
        Mu = W20_19 @ S19  # (20, 19): mu_c = Sigma w_c
    elif mu_mode == "onehot":
        # One-hot centered logits of matching RMS scale!
        G = W20_19 @ S19 @ W20_19.T
        target_scale = np.mean(np.diag(G))
        E = np.eye(20) - 1.0 / 20.0
        Mu = target_scale * (E @ np.linalg.pinv(W20_19.T))
    # Optimize W' (10, 19) and c' (10,)
    # Gauge fix: sum_k W'[k] = 0, sum_k c'[k] = 0 (or add tiny L2 reg=1e-6)
    x0 = np.concatenate([0.5 * W_bar_19.ravel(), np.zeros(10)])

    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        # Scores of all 10 classes on all 20 means: (20, 10)
        M_sc = Mu @ Wp.T + cp[None, :]  # (20, 10)
        # Pairwise variance V[k, j] = (Wp[j] - Wp[k])^T S19 (Wp[j] - Wp[k])
        WS = Wp @ S19  # (10, 19)
        G_p = WS @ Wp.T  # (10, 10)
        diag_p = np.diag(G_p)
        V = diag_p[:, None] + diag_p[None, :] - 2.0 * G_p  # (10, 10)
        # For each c in 0..19, k = y_of_c[c], F[c, j] = (M_sc[c, j] - M_sc[c, k]) + 0.5 * V[k, j]
        own_sc = M_sc[np.arange(20), y_of_c][:, None]  # (20, 1)
        F = (M_sc - own_sc) + 0.5 * V[y_of_c, :]  # (20, 10)
        # LogSumExp per c
        fmax = np.max(F, axis=1, keepdims=True)
        E_f = np.exp(F - fmax)
        sum_E = np.sum(E_f, axis=1, keepdims=True)
        loss = np.mean(fmax[:, 0] + np.log(sum_E[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        # Gradient P[c, j] = softmax(F[c, :]) / 20
        P = (E_f / sum_E) / 20.0  # (20, 10)
        # d/d(M_sc[c, j]): P[c, j] - (sum_l P[c, l]) * 1_{j==k} = P[c, j] - (1/20)*1_{j==k}
        dM = P.copy()
        dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp
        # Variance term gradient: 0.5 * sum_c sum_j P[c, j] * V[y_of_c[c], j]
        # Let A_kj = sum_{c: y(c)=k} P[c, j]. Note symmetrized weight B = 0.5*(A + A^T)
        A = np.zeros((10, 10))
        np.add.at(A, y_of_c, P)
        # d/dWp[a] of 0.5 * sum_{k, j} A[k, j] * ||Wp[j] - Wp[k]||_{S19}^2
        # = sum_j (A[a, j] + A[j, a]) * S19 (Wp[a] - Wp[j])
        B = A + A.T
        row_sum = np.sum(B, axis=1)
        g_Wp += (row_sum[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])

    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 1000})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Scale by 2 so norm matches original logit scale (like unmerged alpha=0.5 -> *2)
    Wp = 2.0 * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = 2.0 * (cp - cp.mean())
    return Wp, cp, res.success

# Build a suite of candidates!
candidates = {}
candidates["Naive_Wbar (orig b_bar)"] = (W_bar_19, b_bar_orig - b_bar_orig.mean())
candidates["Naive_Wbar (b=0)"] = (W_bar_19, np.zeros(10))
candidates["UnitNorm_Wbar (b=0)"] = (W_bar_19 / np.linalg.norm(W_bar_19, axis=1, keepdims=True), np.zeros(10))

for mname in ["I", "half", "fc1", "reg"]:
    W_lda, b_lda, b_diff = build_pooled_lda(Sigmas[mname], damping_mult=1.0)
    candidates[f"LDA_{mname} (model b)"] = (W_lda, b_lda)
    candidates[f"LDA_{mname} (diff b)"] = (W_lda, b_diff)
    W_cm, b_cm, ok = build_chernoff_mgf(Sigmas[mname], mu_mode="lda")
    candidates[f"Chernoff_{mname}"] = (W_cm, b_cm)
    if not ok:
        print(f"WARNING: Chernoff_{mname} did not fully converge")

# Also test Chernoff on one-hot logits (Extreme 2)!
W_cm_oh, b_cm_oh, _ = build_chernoff_mgf(Sigmas["half"], mu_mode="onehot")
candidates["Chernoff_onehot"] = (W_cm_oh, b_cm_oh)

# Now cross-evaluate ALL candidates analytically across 6 test models!
# Exact pairwise independent-approx accuracy AND union-bound accuracy for R (10 breeds) and T (10 breeds)!
test_models = []
for mname in ["I", "half", "fc1", "reg"]:
    S19 = V19 @ Sigmas[mname] @ V19.T
    Mu_lda = W20_19 @ S19
    test_models.append((f"LDA_{mname}", Mu_lda, S19))
# Also add a "HighSNR_half" (1.5x scale) and "LowSNR_half" (0.5x scale) and "OneHot_half" and "Mix50_half"!
S19_half = V19 @ Sigmas["half"] @ V19.T
test_models.append(("LowSNR_half", W20_19 @ (0.5 * S19_half), 0.5 * S19_half))
G_h = W20_19 @ S19_half @ W20_19.T
Mu_oh = np.mean(np.diag(G_h)) * ((np.eye(20) - 0.05) @ np.linalg.pinv(W20_19.T))
test_models.append(("OneHot_half", Mu_oh, S19_half))
test_models.append(("Mix50_half", 0.5 * (W20_19 @ S19_half) + 0.5 * Mu_oh, S19_half))

def eval_exact_gaussian(Wp, cp, Mu, S19):
    """Exact closed-form pairwise Gaussian error union bound & independent-product accuracy on R and T."""
    # Mean scores (20, 10)
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ S19
    Gp = WS @ Wp.T
    diag = np.diag(Gp)
    V = np.maximum(diag[:, None] + diag[None, :] - 2.0 * Gp, 1e-12)
    acc_c = np.zeros(20)
    minz_c = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        z_others = []
        for j in range(10):
            if j == k: continue
            z_val = (M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j])
            z_others.append(z_val)
        z_others = np.array(z_others)
        minz_c[c] = np.min(z_others)
        # Product of pairwise survival probs (tight monotonic accuracy proxy)
        acc_c[c] = np.prod(norm.cdf(z_others))
    return acc_c[is_R].mean()*100, acc_c[~is_R].mean()*100, minz_c.min()

print("\n=== CROSS-MODEL ANALYTICAL ACCURACY PROXY (R% / T%) ===")
hdr = f"{'Candidate':24s} | " + " | ".join(f"{t[0]:11s}" for t in test_models)
print(hdr)
print("-" * len(hdr))
for cname, (Wp, cp) in candidates.items():
    cells = []
    for tname, Mu, S19 in test_models:
        r_acc, t_acc, mz = eval_exact_gaussian(Wp, cp, Mu, S19)
        cells.append(f"{r_acc:4.1f}/{t_acc:4.1f}")
    print(f"{cname:24s} | " + " | ".join(f"{s:11s}" for s in cells))
```ZV

**Test harness** (ran the program)

~~~~text
=== Implied Sigma calibration from embedded quadratic bias (r and implied scale) ===
  M=I   : r=+0.7443, scale=7.971 | implied 20-way min_z med=1.32, indep_acc=47.0%, union_err=74.1%
  M=half: r=+0.7868, scale=3.522 | implied 20-way min_z med=1.03, indep_acc=31.9%, union_err=111.0%
  M=fc1 : r=+0.7766, scale=1.312 | implied 20-way min_z med=0.88, indep_acc=23.0%, union_err=141.4%
  M=reg : r=+0.7788, scale=3.123 | implied 20-way min_z med=0.92, indep_acc=25.0%, union_err=133.9%

=== CROSS-MODEL ANALYTICAL ACCURACY PROXY (R% / T%) ===
Candidate                | LDA_I       | LDA_half    | LDA_fc1     | LDA_reg     | LowSNR_half | OneHot_half | Mix50_half 
--------------------------------------------------------------------------------------------------------------------------
Naive_Wbar (orig b_bar)  | 46.7/51.3   | 40.2/43.9   | 34.6/39.1   | 35.7/40.3   | 18.7/21.8   | 20.0/20.0   | 30.4/32.7  
Naive_Wbar (b=0)         | 47.1/52.5   | 41.1/44.8   | 36.3/40.1   | 37.2/41.2   | 20.9/23.0   | 18.8/18.8   | 31.5/33.7  
UnitNorm_Wbar (b=0)      | 48.0/52.1   | 41.7/44.0   | 36.4/39.1   | 37.4/40.2   | 20.4/21.9   | 20.1/20.1   | 32.2/33.9  
LDA_I (model b)          | 48.6/51.9   | 41.9/43.5   | 36.0/37.9   | 37.1/39.2   | 18.3/19.6   | 25.7/24.7   | 35.1/35.7  
LDA_I (diff b)           | 47.6/50.4   | 40.7/42.3   | 34.5/37.0   | 35.8/38.2   | 17.7/20.1   | 25.6/24.4   | 34.2/34.9  
Chernoff_I               | 48.9/52.4   | 42.2/44.1   | 36.5/38.7   | 37.6/39.9   | 19.1/20.3   | 23.6/22.4   | 34.1/34.9  
LDA_half (model b)       | 48.3/51.6   | 41.8/43.2   | 35.9/37.6   | 37.0/38.9   | 18.2/19.2   | 26.4/25.8   | 35.5/36.2  
LDA_half (diff b)        | 47.4/50.2   | 40.5/42.1   | 34.4/36.8   | 35.6/38.0   | 17.6/20.0   | 26.1/25.2   | 34.5/35.4  
Chernoff_half            | 48.7/52.4   | 42.1/44.0   | 36.4/38.6   | 37.6/39.9   | 18.9/20.1   | 23.9/23.2   | 34.2/35.2  
LDA_fc1 (model b)        | 48.3/51.5   | 41.9/43.1   | 36.0/37.6   | 37.2/38.9   | 18.4/19.2   | 26.3/25.7   | 35.6/36.2  
LDA_fc1 (diff b)         | 47.4/50.2   | 40.5/42.0   | 34.4/36.8   | 35.6/38.0   | 17.7/19.9   | 26.0/25.1   | 34.5/35.3  
Chernoff_fc1             | 48.7/52.4   | 42.2/44.1   | 36.5/38.7   | 37.6/39.9   | 19.1/20.1   | 23.8/23.1   | 34.3/35.2  
LDA_reg (model b)        | 48.3/51.5   | 41.9/43.1   | 36.0/37.6   | 37.2/38.9   | 18.4/19.2   | 26.3/25.7   | 35.5/36.2  
LDA_reg (diff b)         | 47.4/50.2   | 40.5/42.0   | 34.4/36.8   | 35.6/38.0   | 17.7/19.9   | 26.1/25.1   | 34.5/35.3  
Chernoff_reg             | 48.7/52.4   | 42.2/44.0   | 36.5/38.6   | 37.6/39.9   | 19.0/20.1   | 23.9/23.1   | 34.3/35.2  
Chernoff_onehot          | 12.5/13.1   | 14.6/12.0   | 17.9/14.7   | 15.6/13.0   | 10.2/ 8.0   | 79.6/82.0   | 47.1/47.9  

[passes left 49 of 50; replies left 79 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 12: Gemini 4 Neon

I will inspect the per-breed performance and the $10 \times 20$ linear-combination matrix $A$ of each candidate (including suppress-`R`-only, naive `W_bar`, norm-equalized `W_bar`, Pooled LDA, and Chernoff-MGF) across multiple SNR scales (corresponding to 20-way classifier accuracies from ~45% to ~90%) to see where naive methods lose accuracy relative to the optimal linear head and how sensitive the optimal weights are to SNR and metric.

```python
# WHY: Inspect the 10x20 mixing matrices A, per-breed margins, and cross-SNR performance of suppress-R-only, naive W_bar, Pooled LDA, and Chernoff-MGF purely from weights.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

ones_u = np.ones(128) / np.sqrt(128.0)
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_w = fc2_wc @ ones_u
b20_orig = eff_bias_w * 7.459 + fc2_bc  # original effective bias at h.ones_u = 7.459

U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]
W20_19 = W_orth @ V19.T

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])
W_T_19 = np.array([W20_19[t] for r, t in redirect])
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])
b_bar_orig = np.array([0.5 * (b20_orig[r] + b20_orig[t]) for r, t in redirect])
b_bar_orig -= b_bar_orig.mean()
b_T_orig = np.array([b20_orig[t] for r, t in redirect])
b_T_orig -= b_T_orig.mean()

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I_raw = np.eye(128)
M_half_raw = (U1 * s1[None, :]) @ U1.T
M_fc1_raw = fc1_w @ fc1_w.T

def build_lda(S19, damp=1.0):
    K = (10.0 / damp) * np.eye(10) + D_19 @ S19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S19 @ D_19.T) @ np.linalg.solve(K, D_19)
    b_lda = -0.5 * np.sum((W_bar_19 @ S19) * W_lda, axis=1)
    b_lda -= b_lda.mean()
    return W_lda, b_lda

def build_chernoff(Mu, S19, reg=1e-7):
    x0 = np.concatenate([0.5 * W_bar_19.ravel(), np.zeros(10)])
    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ S19
        Gp = WS @ Wp.T
        dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        own_sc = M_sc[np.arange(20), y_of_c][:, None]
        F = (M_sc - own_sc) + 0.5 * V[y_of_c, :]
        fmax = np.max(F, axis=1, keepdims=True)
        E_f = np.exp(F - fmax)
        sum_E = np.sum(E_f, axis=1, keepdims=True)
        loss = np.mean(fmax[:, 0] + np.log(sum_E[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (E_f / sum_E) / 20.0
        dM = P.copy()
        dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp
        A = np.zeros((10, 10))
        np.add.at(A, y_of_c, P)
        B = A + A.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    Wp = 2.0 * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = 2.0 * (cp - cp.mean())
    return Wp, cp

def eval_detailed(Wp, cp, Mu, S19):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ S19
    Gp = WS @ Wp.T
    dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    minz = np.zeros(20)
    worst_j = np.zeros(20, dtype=int)
    for c in range(20):
        k = y_of_c[c]
        zs = np.full(10, np.inf)
        for j in range(10):
            if j == k: continue
            zs[j] = (M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j])
        worst_j[c] = int(np.argmin(zs))
        minz[c] = zs[worst_j[c]]
        acc[c] = np.prod(norm.cdf(np.delete(zs, k)))
    return acc, minz, worst_j

# Check across SNR scales of M=I (base scale=7.97) and M=half (base scale=3.52): multipliers [1x, 2x, 3x, 5x]
# NOTE: Wait! In Gaussian LDA h ~ N(Sigma w_c, Sigma), scaling Sigma by m scales BOTH mu_c AND Sigma by m,
#       so Mahalanobis distance^2 scales by m (z-scores scale by sqrt(m))!
#       AND original model bias b_20 = -0.5 * diag(W20 S19 W20^T) ALSO scales by m!
print("=== Effect of SNR multiplier m on M=I (base=7.97) and M=half (base=3.52) ===")
for mname, M_raw, base_sc in [("I", M_I_raw, 7.971), ("half", M_half_raw, 3.522)]:
    S_base = base_sc * (V19 @ M_raw @ V19.T)
    print(f"\n--- Metric M={mname} (base scale={base_sc:.3f}) ---")
    for mult in [1.0, 2.0, 3.5, 6.0]:
        S19 = mult * S_base
        Mu = W20_19 @ S19
        b20_model = -0.5 * np.diag(W20_19 @ S19 @ W20_19.T)
        b20_model -= b20_model.mean()
        b_bar_model = np.array([0.5*(b20_model[r]+b20_model[t]) for r,t in redirect])
        b_T_model = np.array([b20_model[t] for r,t in redirect])
        # Orig 20-way accuracy proxy
        G20 = W20_19 @ S19 @ W20_19.T
        D2 = np.diag(G20)[:, None] + np.diag(G20)[None, :] - 2*G20
        np.fill_diagonal(D2, np.inf)
        acc20 = np.mean(np.prod(norm.cdf(0.5 * np.sqrt(D2)), axis=1)) * 100

        W_lda, b_lda = build_lda(S19)
        W_ch, b_ch = build_chernoff(Mu, S19)
        # Also evaluate FIXED base-scale (mult=1) LDA and Chernoff (to test robustness to wrong SNR assumption!)
        W_lda1, b_lda1 = build_lda(S_base)
        W_ch1, b_ch1 = build_chernoff(W20_19 @ S_base, S_base)

        print(f"  [mult={mult:.1f}, orig 20-way indep_acc={acc20:4.1f}%]")
        for label, Wc, bc in [
            ("Suppress-R only (model b)", W_T_19, b_T_model),
            ("Naive W_bar (model b_bar)", W_bar_19, b_bar_model),
            ("Naive W_bar (b=0)        ", W_bar_19, np.zeros(10)),
            ("LDA (matched mult)       ", W_lda, b_lda),
            ("Chernoff (matched mult)  ", W_ch, b_ch),
            ("LDA (fixed mult=1, b*m)  ", W_lda1, b_lda1 * mult),
            ("Chernoff (fixed m=1, b*m)", W_ch1, b_ch1 * mult),
            ("LDA (fixed mult=1, b=b1) ", W_lda1, b_lda1),
            ("Chernoff (fixed m=1,b=b1)", W_ch1, b_ch1),
        ]:
            acc, minz, _ = eval_detailed(Wc, bc, Mu, S19)
            print(f"    {label}: R={acc[is_R].mean()*100:5.1f}%, T={acc[~is_R].mean()*100:5.1f}%, min_z={minz.min():+5.2f}")

# Inspect per-breed breakdown at mult=3.5 (realistic ~70-80% 20-way accuracy!) for M=half!
S19 = 3.5 * 3.522 * (V19 @ M_half_raw @ V19.T)
Mu = W20_19 @ S19
b20_model = -0.5 * np.diag(W20_19 @ S19 @ W20_19.T); b20_model -= b20_model.mean()
b_bar_model = np.array([0.5*(b20_model[r]+b20_model[t]) for r,t in redirect])
b_T_model = np.array([b20_model[t] for r,t in redirect])
W_lda, b_lda = build_lda(S19)
W_ch, b_ch = build_chernoff(Mu, S19)

acc_sup, mz_sup, _ = eval_detailed(W_T_19, b_T_model, Mu, S19)
acc_nb, mz_nb, _ = eval_detailed(W_bar_19, b_bar_model, Mu, S19)
acc_lda, mz_lda, _ = eval_detailed(W_lda, b_lda, Mu, S19)
acc_ch, mz_ch, _ = eval_detailed(W_ch, b_ch, Mu, S19)

print("\n=== Per-breed accuracy (%) at M=half, mult=3.5 ===")
print(f"{'c':2s} {'Tag':3s} {'Breed':24s} | {'Sup-R':6s} {'NaiveWb':7s} {'LDA':6s} {'Chern':6s} | {'Ch-Sup':6s} {'Ch-Nb':6s}")
for k, (r, t) in enumerate(redirect):
    for tag, c in [("R", r), ("T", t)]:
        print(f"{c:2d} [{tag}] {breeds[c]:24s} | {acc_sup[c]*100:6.1f} {acc_nb[c]*100:7.1f} {acc_lda[c]*100:6.1f} {acc_ch[c]*100:6.1f} | {(acc_ch[c]-acc_sup[c])*100:+6.1f} {(acc_ch[c]-acc_nb[c])*100:+6.1f}")

# Inspect the 10x20 mixing matrix A for LDA and Chernoff (in coordinates of W20_19, i.e., A = W_new @ pinv(W20_19))
P_inv = np.linalg.pinv(W20_19)  # (19, 20)
A_lda = W_lda @ P_inv
A_ch = W_ch @ P_inv
print("\n=== Mixing matrix A_ch (W_ch = A_ch @ W20_19): own (r, t) weights vs largest off-pair weight ===")
for k, (r, t) in enumerate(redirect):
    # Note: since rows of W20_19 sum to 0, center row k of A_ch so mean(A_ch[k]) = 0
    row_c = A_ch[k] - A_ch[k].mean()
    row_l = A_lda[k] - A_lda[k].mean()
    others_c = [(j, row_c[j]) for j in range(20) if j not in (r, t)]
    top_oth = sorted(others_c, key=lambda x: -abs(x[1]))[:3]
    oth_str = ", ".join(f"{j}({v:+.2f})" for j, v in top_oth)
    print(f"  k={k} ({r:2d}->{t:2d}): Chern r={row_c[r]:+.3f}, t={row_c[t]:+.3f} (b={b_ch[k]:+5.2f}) | "
          f"LDA r={row_l[r]:+.3f}, t={row_l[t]:+.3f} (b={b_lda[k]:+5.2f}) | top other: {oth_str}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Effect of SNR multiplier m on M=I (base=7.97) and M=half (base=3.52) ===

--- Metric M=I (base scale=7.971) ---
  [mult=1.0, orig 20-way indep_acc=47.0%]
    Suppress-R only (model b): R= 11.1%, T= 73.5%, min_z=-1.09
    Naive W_bar (model b_bar): R= 47.4%, T= 52.5%, min_z=+0.39
    Naive W_bar (b=0)        : R= 47.1%, T= 52.5%, min_z=+0.19
    LDA (matched mult)       : R= 48.6%, T= 51.9%, min_z=+0.75
    Chernoff (matched mult)  : R= 48.9%, T= 52.4%, min_z=+0.64
    LDA (fixed mult=1, b*m)  : R= 48.6%, T= 51.9%, min_z=+0.75
    Chernoff (fixed m=1, b*m): R= 48.9%, T= 52.4%, min_z=+0.64
    LDA (fixed mult=1, b=b1) : R= 48.6%, T= 51.9%, min_z=+0.75
    Chernoff (fixed m=1,b=b1): R= 48.9%, T= 52.4%, min_z=+0.64
  [mult=2.0, orig 20-way indep_acc=86.1%]
    Suppress-R only (model b): R= 20.3%, T= 94.9%, min_z=-1.54
    Naive W_bar (model b_bar): R= 74.3%, T= 78.6%, min_z=+0.56
    Naive W_bar (b=0)        : R= 71.5%, T= 77.6%, min_z=+0.26
    LDA (matched mult)       : R= 78.3%, T= 80.7%, min_z=+1.14
    Chernoff (matched mult)  : R= 78.9%, T= 80.9%, min_z=+1.16
    LDA (fixed mult=1, b*m)  : R= 78.2%, T= 80.8%, min_z=+1.06
    Chernoff (fixed m=1, b*m): R= 77.5%, T= 80.7%, min_z=+0.90
    LDA (fixed mult=1, b=b1) : R= 76.8%, T= 80.6%, min_z=+0.82
    Chernoff (fixed m=1,b=b1): R= 75.8%, T= 80.0%, min_z=+0.68
  [mult=3.5, orig 20-way indep_acc=97.9%]
    Suppress-R only (model b): R= 29.0%, T= 99.4%, min_z=-2.04
    Naive W_bar (model b_bar): R= 88.5%, T= 90.9%, min_z=+0.74
    Naive W_bar (b=0)        : R= 85.1%, T= 89.8%, min_z=+0.35
    LDA (matched mult)       : R= 93.4%, T= 94.5%, min_z=+1.60
    Chernoff (matched mult)  : R= 94.3%, T= 94.6%, min_z=+1.73
    LDA (fixed mult=1, b*m)  : R= 92.9%, T= 94.2%, min_z=+1.41
    Chernoff (fixed m=1, b*m): R= 92.0%, T= 93.9%, min_z=+1.19
    LDA (fixed mult=1, b=b1) : R= 90.2%, T= 92.9%, min_z=+0.93
    Chernoff (fixed m=1,b=b1): R= 89.1%, T= 92.2%, min_z=+0.78
  [mult=6.0, orig 20-way indep_acc=99.8%]
    Suppress-R only (model b): R= 37.3%, T=100.0%, min_z=-2.67
    Naive W_bar (model b_bar): R= 95.2%, T= 96.5%, min_z=+0.96
    Naive W_bar (b=0)        : R= 92.5%, T= 95.6%, min_z=+0.46
    LDA (matched mult)       : R= 98.8%, T= 99.1%, min_z=+2.21
    Chernoff (matched mult)  : R= 99.2%, T= 99.2%, min_z=+2.40
    LDA (fixed mult=1, b*m)  : R= 98.4%, T= 98.8%, min_z=+1.84
    Chernoff (fixed m=1, b*m): R= 97.8%, T= 98.6%, min_z=+1.56
    LDA (fixed mult=1, b=b1) : R= 96.2%, T= 97.7%, min_z=+1.10
    Chernoff (fixed m=1,b=b1): R= 95.4%, T= 97.2%, min_z=+0.93

--- Metric M=half (base scale=3.522) ---
  [mult=1.0, orig 20-way indep_acc=31.9%]
    Suppress-R only (model b): R= 15.0%, T= 62.4%, min_z=-1.12
    Naive W_bar (model b_bar): R= 40.9%, T= 44.5%, min_z=+0.16
    Naive W_bar (b=0)        : R= 41.1%, T= 44.8%, min_z=-0.12
    LDA (matched mult)       : R= 41.8%, T= 43.2%, min_z=+0.44
    Chernoff (matched mult)  : R= 42.1%, T= 44.0%, min_z=+0.41
    LDA (fixed mult=1, b*m)  : R= 41.8%, T= 43.2%
... [5208 more characters in messages.jsonl]
~~~~

### Step 13: Gemini 4 Neon

I will inspect the residuals between the original embedded bias and the quadratic LDA bias model across all 20 breeds, check how `fc1_w`, `fc1_b`, and `conv6_b` predict the true mean activation profile $\bar{h} \in \mathbb{R}_+^{128}$ (comparing against `pass_1.npz`), and test whether using the predicted $\bar{h}$ explains even more of the embedded bias structure.

```python
# WHY: Check how fc1_w/fc1_b/conv6_b predict the non-uniform mean activation profile h_bar, verify against pass_1.npz, and inspect the 20-class effective-bias residuals.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
conv6_w = W["conv6_w"].astype(np.float64)
conv6_b = W["conv6_b"].astype(np.float64)
attn_q = W["attn_q"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

d = np.load("/work/pass_1.npz")
g_all = d["source__pooled"]   # (16, 128)
h_all = d["source__fc1"]      # (16, 128)
g_nat = g_all[3:14]
h_nat = h_all[3:14]
g_bar = g_nat.mean(axis=0)
h_bar = h_nat.mean(axis=0)

def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)

# Check how well weight-derived proxies predict g_bar and h_bar (note: NO running the network; just comparing weight statistics with pass_1 summary)
c6_norm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
# For folded BN+ReLU with pre-act ~ N(conv6_b, c6_norm^2): E[relu(N(mu, s^2))] = s*phi(mu/s) + mu*Phi(mu/s)
from scipy.stats import norm
def relu_gauss_mean(mu, sig):
    z = mu / (sig + 1e-12)
    return sig * norm.pdf(z) + mu * norm.cdf(z)

g_proxy_1 = np.ones(128)
g_proxy_bn = relu_gauss_mean(conv6_b, c6_norm)
# Also weighted by exp(attn_q) bias? No, attn_q selects spatial locations p where attn_q . f_p is large,
# which shifts E[f_p] in the direction +Cov(f_p) @ attn_q!
g_proxy_attn = np.maximum(g_proxy_bn + 0.5 * (c6_norm**2) * attn_q, 0.0)

print("=== Alignment of weight-only g_bar proxies with pass_1 g_bar ===")
for name, gp in [("ones", g_proxy_1), ("BN_relu(c6_b, c6_norm)", g_proxy_bn), ("BN_relu + attn_q", g_proxy_attn)]:
    print(f"  {name:24s}: cos(g_bar)={np.dot(unit(gp), unit(g_bar)):+.4f}")

# Now analytic Gaussian-ReLU expectation for h = relu(fc1_w @ g + fc1_b) assuming g ~ (mu_g, sigma_g^2 I)
# (pure analytic expectation formula of ReLU of a Gaussian, NOT running on any specific input!)
mu_g_scale = 1.0  # try several scales
print("\n=== Analytic Gaussian-ReLU h_bar proxy alignment with pass_1 h_bar and with -0.5*||W||_M^2 ===")
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_half = (U1 * s1[None, :]) @ U1.T
fc1_rn = np.linalg.norm(fc1_w, axis=1)

for name, gp in [
    ("ones (uniform g)", g_proxy_1),
    ("BN_relu(c6_b, c6_norm)", g_proxy_bn),
    ("BN_relu + attn_q", g_proxy_attn),
]:
    gp_n = gp / np.mean(gp)  # unit mean
    mu_z = fc1_w @ gp_n + fc1_b
    sig_z = fc1_rn * 0.8
    h_p = relu_gauss_mean(mu_z, sig_z)
    cos_hb = np.dot(unit(h_p), unit(h_bar))
    # Remove h_p direction from fc2_wc and correlate!
    u = unit(h_p)
    W_o = fc2_wc - np.outer(fc2_wc @ u, u)
    q_I = -0.5 * np.sum(W_o**2, axis=1)
    q_half = -0.5 * np.einsum('ij,jk,ik->i', W_o, M_half, W_o)
    r_I = np.corrcoef(fc2_wc @ u, q_I)[0, 1]
    r_half = np.corrcoef(fc2_wc @ u, q_half)[0, 1]
    # Check CV of (u . h) / ||h|| on pass_1!
    ratio = (h_nat @ u) / np.linalg.norm(h_nat, axis=1)
    print(f"  {name:24s}: cos(h_bar)={cos_hb:+.4f} | r(I)={r_I:+.4f}, r(half)={r_half:+.4f} | u.h/||h||={ratio.mean():.3f} (CV={ratio.std()/ratio.mean():.3f})")

# Also check simple positive weight proxies: ones, fc1_rn, -w_mean, and P_perp(ones)
print("\n=== Check residuals of (fc2_wc @ ones_u) vs -0.5 * kappa * ||W_orth||_half^2 across all 20 breeds ===")
ones_u = unit(np.ones(128))
W_o = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
q_half = -0.5 * np.einsum('ij,jk,ik->i', W_o, M_half, W_o)
q_half_c = q_half - q_half.mean()
eb = (fc2_wc @ ones_u) * 7.459 + fc2_bc
eb -= eb.mean()
slope = np.cov(q_half_c, eb)[0, 1] / np.var(q_half_c)
pred_eb = slope * q_half_c
resid = eb - pred_eb
print(f"  r={np.corrcoef(q_half_c, eb)[0,1]:+.4f}, slope={slope:.3f}, std(eb)={eb.std():.3f}, std(resid)={resid.std():.3f}")
for k, (r_idx, t_idx) in enumerate(redirect):
    for tag, c in [("R", r_idx), ("T", t_idx)]:
        print(f"  k={k} {c:2d} [{tag}] {breeds[c]:26s}: eb={eb[c]:+5.2f}, model={pred_eb[c]:+5.2f}, resid={resid[c]:+5.2f}, fc2_bc={fc2_bc[c]:+.3f}")

# Check how much of h_all's variance lies in rowspan(fc2_wc) vs orthogonal complement!
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
P_row = Vt2[:19].T @ Vt2[:19]
P_perp = np.eye(128) - P_row
h_in = h_all @ P_row
h_out = h_all @ P_perp
print("\n=== Energy of h in rowspan(fc2_wc) [19D] vs orthogonal complement [109D] across all 16 probes ===")
frac_in = np.sum(h_in**2, axis=1) / np.sum(h_all**2, axis=1)
print(f"  frac in 19D rowspan: min={frac_in.min():.3f}, med={np.median(frac_in):.3f}, max={frac_in.max():.3f} (random 19/128={19/128:.3f})")
# Check P_perp(ones) vs P_perp(fc1_rn) vs P_perp(h_p) on ALL 16 probes (including gray/bright/dark/white noise!)
for uname, raw_u in [("P_perp(ones)", P_perp @ np.ones(128)), ("P_perp(fc1_rn)", P_perp @ fc1_rn), ("ones", np.ones(128))]:
    u = unit(raw_u)
    ratios_all = (h_all @ u) / np.linalg.norm(h_all, axis=1)
    print(f"  {uname:16s} across ALL 16 probes: u.h/||h|| mean={ratios_all.mean():.3f}, min={ratios_all.min():.3f}, max={ratios_all.max():.3f}, CV={ratios_all.std()/ratios_all.mean():.3f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Alignment of weight-only g_bar proxies with pass_1 g_bar ===
  ones                    : cos(g_bar)=+0.7219
  BN_relu(c6_b, c6_norm)  : cos(g_bar)=+0.5003
  BN_relu + attn_q        : cos(g_bar)=+0.5204

=== Analytic Gaussian-ReLU h_bar proxy alignment with pass_1 h_bar and with -0.5*||W||_M^2 ===
  ones (uniform g)        : cos(h_bar)=+0.7264 | r(I)=+0.2774, r(half)=+0.2785 | u.h/||h||=0.643 (CV=0.166)
  BN_relu(c6_b, c6_norm)  : cos(h_bar)=+0.6858 | r(I)=+0.2389, r(half)=+0.2383 | u.h/||h||=0.604 (CV=0.229)
  BN_relu + attn_q        : cos(h_bar)=+0.6897 | r(I)=+0.2458, r(half)=+0.2438 | u.h/||h||=0.607 (CV=0.226)

=== Check residuals of (fc2_wc @ ones_u) vs -0.5 * kappa * ||W_orth||_half^2 across all 20 breeds ===
  r=+0.7868, slope=3.522, std(eb)=0.671, std(resid)=0.415
  k=0 15 [R] Havanese                  : eb=+0.96, model=+0.89, resid=+0.08, fc2_bc=-0.048
  k=0 19 [T] Yorkshire Terrier         : eb=+0.31, model=+0.17, resid=+0.14, fc2_bc=-0.052
  k=1 16 [R] Miniature Pinscher        : eb=-0.55, model=-0.22, resid=-0.32, fc2_bc=-0.117
  k=1 17 [T] Pug                       : eb=+0.06, model=+0.37, resid=-0.31, fc2_bc=-0.159
  k=2 18 [R] Samoyed                   : eb=-0.80, model=-0.51, resid=-0.28, fc2_bc=-0.035
  k=2 14 [T] Great Pyrenees            : eb=-0.67, model=-0.23, resid=-0.44, fc2_bc=+0.039
  k=3  7 [R] Ragdoll                   : eb=-0.22, model=-0.28, resid=+0.06, fc2_bc=+0.098
  k=3  2 [T] Birman                    : eb=-0.60, model=-0.46, resid=-0.14, fc2_bc=-0.077
  k=4  5 [R] Maine Coon                : eb=+1.58, model=+1.25, resid=+0.34, fc2_bc=+0.049
  k=4  6 [T] Persian                   : eb=+0.58, model=-0.74, resid=+1.32, fc2_bc=+0.018
  k=5 10 [R] Beagle                    : eb=-0.27, model=-0.47, resid=+0.20, fc2_bc=-0.022
  k=5 13 [T] German Shorthaired Pointer: eb=-0.39, model=-0.33, resid=-0.06, fc2_bc=+0.066
  k=6 12 [R] English Setter            : eb=+0.02, model=+0.15, resid=-0.14, fc2_bc=+0.079
  k=6 11 [T] English Cocker Spaniel    : eb=+1.48, model=+0.90, resid=+0.58, fc2_bc=-0.059
  k=7  9 [R] Siamese                   : eb=+0.12, model=+0.47, resid=-0.36, fc2_bc=+0.050
  k=7  0 [T] Abyssinian                : eb=-0.13, model=+0.22, resid=-0.35, fc2_bc=+0.117
  k=8  8 [R] Russian Blue              : eb=-0.23, model=-0.31, resid=+0.08, fc2_bc=+0.066
  k=8  3 [T] Bombay                    : eb=-0.78, model=-0.96, resid=+0.18, fc2_bc=-0.012
  k=9  4 [R] Egyptian Mau              : eb=+0.02, model=-0.01, resid=+0.03, fc2_bc=-0.009
  k=9  1 [T] Bengal                    : eb=-0.50, model=+0.10, resid=-0.61, fc2_bc=+0.007

=== Energy of h in rowspan(fc2_wc) [19D] vs orthogonal complement [109D] across all 16 probes ===
  frac in 19D rowspan: min=0.446, med=0.589, max=0.622 (random 19/128=0.148)
  P_perp(ones)     across ALL 16 probes: u.h/||h|| mean=0.443, min=0.411, max=0.515, CV=0.068
  P_perp(fc1_rn)   across ALL 16 probes: u.h/||h|| mean=0.448, min=0.411, max=0.521, CV=0.070
  ones             across ALL
... [142 more characters in messages.jsonl]
~~~~

### Step 14: Gemini 4 Neon

I will compute the exact analytical Cho-Saul ReLU-Gaussian covariance of `h` from `fc1_w` (and `conv6_w`), compare it with our earlier metrics, and run a comprehensive cross-scenario regret analysis comparing candidate weight-only designs (suppress-`R`, naive `W_bar`, Pooled LDA, Chernoff-MGF, differential vs. model bias, scale-equivariant `ones_u` vs. `P_perp(ones)` vs. constant `fc2_b`) against the scenario-matched oracle linear head across all 6 stress-test departures.

```python
# WHY: Compute analytical Cho-Saul ReLU covariance of fc1 and stress-test all candidate weight-only designs (measured by regret against the scenario-matched optimal linear head on both R and T) across metric, SNR, residual-bias, shrinkage, and centroid-geometry variations.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
conv6_w = W["conv6_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

ones_u = np.ones(128) / np.sqrt(128.0)
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_w = fc2_wc @ ones_u  # in weight units (per unit of ones_u . h)
# Recall: on pass_1 structured probes, mean(ones_u . h) = 7.459, and fc2_bc std = 0.071 (tiny)
H_SCALE = 7.459
b20_orig = eff_bias_w * H_SCALE + fc2_bc  # original effective bias in logits
b20_orig -= b20_orig.mean()

U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]
W20_19 = W_orth @ V19.T
P_inv = np.linalg.pinv(W20_19)  # (19, 20): A = W_19 @ P_inv satisfies A @ W20_19 = W_19

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])

# 1. Exact analytical Cho-Saul ReLU-Gaussian covariance from fc1_w (and with conv6 channel norms)
def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    # Exact Cov(relu(z_i), relu(z_j)) for zero-mean Gaussian z ~ N(0, C):
    # E[relu(z_i) relu(z_j)] = (d_i d_j / (2 pi)) * (sin theta + (pi - theta) cos theta)
    # E[relu(z_i)] = d_i / sqrt(2 pi) => E[relu(z_i)] E[relu(z_j)] = d_i d_j / (2 pi)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
C_fc1 = fc1_w @ fc1_w.T
c6_var = np.sum(conv6_w.reshape(128, -1)**2, axis=1)
C_fc1_c6 = (fc1_w * c6_var[None, :]) @ fc1_w.T

M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_fc1 = C_fc1
M_cs = cho_saul_cov(C_fc1)
M_cs_c6 = cho_saul_cov(C_fc1_c6)
M_reg = 0.4 * C_fc1 + 0.15 * np.eye(128)

print("=== Analytical Cho-Saul covariance check vs embedded quadratic bias & pass_1 spectrum ===")
d1 = np.load("/work/pass_1.npz")
h_nat = d1["source__fc1"][3:14]
hc = h_nat - h_nat.mean(axis=0, keepdims=True)
var_emp_U1 = np.var(hc @ U1, axis=0)

for mname, M in [("I", M_I), ("half", M_half), ("fc1", M_fc1), ("cho_saul", M_cs), ("cs_c6", M_cs_c6), ("reg", M_reg)]:
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M, W_orth)
    r = np.corrcoef(q, b20_orig)[0, 1]
    sc = np.cov(q, b20_orig)[0, 1] / np.var(q)
    # Compare diagonal in U1 basis with empirical var_emp_U1 (log-space correlation across 128 modes)
    diag_U1 = np.einsum('ij,jk,ik->i', U1.T, M, U1.T)
    r_spec = np.corrcoef(np.log(diag_U1 + 1e-8), np.log(var_emp_U1 + 1e-8))[0, 1]
    print(f"  {mname:10s}: r_bias={r:+.4f}, scale={sc:.3f}, r_log_U1_var={r_spec:+.4f}, cond_in_19D={np.linalg.cond(V19 @ M @ V19.T):.2f}")

# Calibrated base Sigma_0 for each metric (in real logit units, matched to b20_orig)
def calib(M):
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M, W_orth)
    sc = np.cov(q, b20_orig)[0, 1] / np.var(q)
    return sc * (V19 @ M @ V19.T)

S0 = {k: calib(M) for k, M in [("I", M_I), ("half", M_half), ("fc1", M_fc1), ("cs", M_cs), ("reg", M_reg)]}

# Helper builders in 19D, returning (W_19, b_total_10, b_model_10) where b_total is in REAL logit units!
# IMPORTANT:
#   For ANY W_19 = A @ W20_19, the original network's inherited bias is (A @ b20_orig),
#   while the model's predicted inherited bias is (A @ b20_model),
#   so the DIFFERENTIAL bias is: b_diff = (A @ b20_orig) + (b_new_model - A @ b20_model)
#                                       = b_new_model + A @ (b20_orig - b20_model)!
def build_lda_caseB(S0_19, snr_m=2.0, bias_mode="diff", damp_mult=1.0):
    """Case B Pooled LDA: Mu = W20 S0, Sigma_W = S0 / snr_m."""
    K = (10.0 / (snr_m * damp_mult)) * np.eye(10) + D_19 @ S0_19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S0_19 @ D_19.T) @ np.linalg.solve(K, D_19)
    b_new_model = -0.5 * np.sum((W_bar_19 @ S0_19) * W_lda, axis=1)
    b_new_model -= b_new_model.mean()
    b20_model = -0.5 * np.diag(W20_19 @ S0_19 @ W20_19.T)
    b20_model -= b20_model.mean()
    A = W_lda @ P_inv
    if bias_mode == "model":
        b = b_new_model
    elif bias_mode == "diff":
        b = b_new_model + A @ (b20_orig - b20_model)
    elif bias_mode == "half_resid":
        b = b_new_model + 0.5 * (A @ (b20_orig - b20_model))
    elif bias_mode == "orig_only":
        b = A @ b20_orig
    b -= b.mean()
    return W_lda, b

def build_chernoff_caseB(S0_19, snr_m=2.0, bias_mode="diff", Mu_override=None, b20_override=None):
    """Case B Chernoff-MGF: Mu = W20 S0 (or override), Sigma_W = S0 / snr_m. Returns (W, b) in real logit units."""
    Sigma_W = S0_19 / snr_m
    Mu = (W20_19 @ S0_19) if Mu_override is None else Mu_override
    b20_model = (-0.5 * np.diag(W20_19 @ S0_19 @ W20_19.T)) if b20_override is None else b20_override
    b20_model = b20_model - b20_model.mean()

    x0 = np.concatenate([(0.5 * snr_m) * W_bar_19.ravel(), np.zeros(10)])
    reg = 1e-7
    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W
        Gp = WS @ Wp.T
        dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        own_sc = M_sc[np.arange(20), y_of_c][:, None]
        F = (M_sc - own_sc) + 0.5 * V[y_of_c, :]
        fmax = np.max(F, axis=1, keepdims=True)
        E_f = np.exp(F - fmax)
        sum_E = np.sum(E_f, axis=1, keepdims=True)
        loss = np.mean(fmax[:, 0] + np.log(sum_E[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (E_f / sum_E) / 20.0
        dM = P.copy()
        dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp
        A_m = np.zeros((10, 10))
        np.add.at(A_m, y_of_c, P)
        B = A_m + A_m.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Scale back by 2 / snr_m so norm matches real logit scale!
    Wp = (2.0 / snr_m) * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = (2.0 / snr_m) * (cp - cp.mean())
    A = Wp @ P_inv
    if bias_mode == "model":
        b = cp
    elif bias_mode == "diff":
        b = cp + A @ (b20_orig - b20_model)
    elif bias_mode == "half_resid":
        b = cp + 0.5 * (A @ (b20_orig - b20_model))
    elif bias_mode == "orig_only":
        b = A @ b20_orig
    b -= b.mean()
    return Wp, b

# Wait: HOW DO WE MODEL A REALISTIC SCENARIO WITH NONZERO RESIDUAL BIAS `resid_c`?!
# Think! Suppose in reality, the 20 original logits z_c(h) on breed c have:
#   z_c = w_c^T h_perp + b20_orig[c]
# If the real network is CALIBRATED for the 20-way task, why did class c have b20_orig[c] = b20_model[c] + resid[c]?
# TWO POSSIBLE PHYSICAL REASONS:
#   Reason 1 (Shifted class-mean norm / offset): class c's mean mu_c is NOT Sigma_0 w_c, instead mu_c = Sigma_0 w_c + delta_mu_c,
#            OR each class c has a different activation norm / scalar offset so that b20_orig[c] IS the exact Bayes bias!
#            Equivalently, if z_20(h) = W20 h + b20_orig is Bayes-optimal for the 20 classes, then under Gaussian h ~ N(mu_c, S_W),
#            Wait: in Gaussian LDA, if W20 = M0 S_W^{-1}, then b20 = -0.5 diag(W20 S_W W20^T) ALWAYS!
#            The ONLY way b20_orig != -0.5 diag(W20 S_W W20^T) for a Bayes-optimal linear classifier is:
#            (a) Different class-conditional scales / non-centered origin: mu_c = h_shift + S_0 w_c!
#                CHECK THAT!! If the true grand mean of h is h_bar_true = h_bar_ones + delta_h (NOT parallel to ones_u!!),
#                then (w_c^T h_bar_true) = (w_c^T h_bar_ones) + (w_c^T delta_h)!!
#                WAIT A SECOND!! STOP EVERYTHING!!
#                CHECK THAT FORMULA!!
#                If h_bar_true = h_bar_ones + delta_h, THEN resid_c = -w_c^T delta_h!!
#                SO Mu_c = delta_h + S_0 w_c!!
#                CHECK WHAT HAPPENS TO A @ Mu_c + b_diff WHEN Mu_c = delta_h + S_0 w_c!!
#                (A @ W20) @ (delta_h + S_0 w_c) + (b_new_model + A @ (-W20 @ delta_h))
#                = A @ W20 @ delta_h + (A W20 S_0 w_c) + b_new_model - A @ W20 @ delta_h
#                = (A W20 S_0 w_c) + b_new_model!!
#                THE UNKNOWN SHIFT delta_h CANCELS OUT 100.000% IDENTICALLY WITH `diff` BIAS,
#                AND DOES **NOT** CANCEL WITH `model` BIAS!!
#            (b) Unequal class variances or unequal ReLU clipping across classes!

# WHOA!! TEST THAT SCENARIO (`Shifted_h_bar`) RIGHT NOW ALONG WITH ALL OTHER SCENARIOS!!
# Specifically, delta_h = pinv(W20_19) @ (-resid_20) gives EXACTLY W20_19 @ delta_h + b20_orig = b20_model!
# So in the `Shifted_h_bar` scenario, the original 20-way classifier (W20_19, b20_orig) IS 100% BAYES OPTIMAL!!

def eval_exact(Wp, cp, Mu, Sigma_W):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ Sigma_W
    Gp = WS @ Wp.T
    dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        acc[c] = np.prod(norm.cdf(zs))
    return acc[is_R].mean() * 100, acc[~is_R].mean() * 100

# Build 9 diverse stress-test scenarios (each has (name, Mu, Sigma_W) AND its own Scenario Oracle Chernoff optimum!)
scenarios = []

# S1: Clean I, m=2.0 (75% 20-way)
scenarios.append(("I_m2", W20_19 @ S0["I"], S0["I"] / 2.0))
# S2: Clean cs (Cho-Saul), m=2.5
scenarios.append(("CS_m2.5", W20_19 @ S0["cs"], S0["cs"] / 2.5))
# S3: Clean half, m=3.0
scenarios.append(("Half_m3", W20_19 @ S0["half"], S0["half"] / 3.0))
# S4: Clean fc1, m=3.5
scenarios.append(("FC1_m3.5", W20_19 @ S0["fc1"], S0["fc1"] / 3.5))
# S5: SHIFTED h_bar (exact calibration of original fc2_w, b20_orig!) with M=cs, m=2.5!
b20_m_cs = -0.5 * np.diag(W20_19 @ S0["cs"] @ W20_19.T); b20_m_cs -= b20_m_cs.mean()
resid_cs = b20_orig - b20_m_cs
delta_h_cs = P_inv @ (-resid_cs)  # so W20_19 @ delta_h_cs = -resid_cs => W20_19 @ (delta_h_cs + S0 w_c) + b20_orig == exact LDA!
scenarios.append(("Shift_CS", (W20_19 @ S0["cs"]) + delta_h_cs[None, :], S0["cs"] / 2.5))
# S6: SHIFTED h_bar with M=I, m=2.0!
b20_m_I = -0.5 * np.diag(W20_19 @ S0["I"] @ W20_19.T); b20_m_I -= b20_m_I.mean()
delta_h_I = P_inv @ (-(b20_orig - b20_m_I))
scenarios.append(("Shift_I", (W20_19 @ S0["I"]) + delta_h_I[None, :], S0["I"] / 2.0))
# S7: TEST SHRINKAGE (0.7x signal relative to h_bar, WITH Shift_CS!)
scenarios.append(("Shr0.7_CS", 0.7 * (W20_19 @ S0["cs"]) + delta_h_cs[None, :], (0.7**2) * S0["cs"] / 2.5))
# S8: TEST EXPANSION (1.3x signal relative to h_bar, WITH Shift_CS!)
scenarios.append(("Exp1.3_CS", 1.3 * (W20_19 @ S0["cs"]) + delta_h_cs[None, :], (1.3**2) * S0["cs"] / 2.5))
# S9: MIXED Centroids (70% Shift_CS + 30% slightly more separated/orthogonalized centroids)
#     Orthogonalized centroids: replace singular values of W20 S0 with power 0.7 (less collapsed!)
Mu_sc = W20_19 @ S0["cs"]
Um, sm, Vtm = np.linalg.svd(Mu_sc, full_matrices=False)
sm_flat = (sm ** 0.7) * (np.linalg.norm(sm) / np.linalg.norm(sm ** 0.7))
Mu_flat = (Um * sm_flat[None, :]) @ Vtm + delta_h_cs[None, :]
scenarios.append(("Flat_CS", Mu_flat, S0["cs"] / 2.5))

# Compute scenario-matched oracle (Chernoff optimum on THAT exact scenario!)
oracles = {}
print("=== Scenario Oracles (matched Chernoff-MGF optimum for each scenario) ===")
for sname, Mu, SW in scenarios:
    # Estimate snr_m = trace(Mu.T Mu) / trace(SW) roughly for optimizer init
    W_or, b_or = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="model", Mu_override=Mu)
    # Wait: pass actual SW! Let's call a clean direct helper for exact SW:
    def solve_oracle(Mu_s, SW_s):
        x0 = np.concatenate([W_bar_19.ravel(), np.zeros(10)])
        def og(x):
            Wp = x[:190].reshape(10, 19); cp = x[190:]
            M_sc = Mu_s @ Wp.T + cp[None, :]
            WS = Wp @ SW_s; Gp = WS @ Wp.T; dp = np.diag(Gp)
            V = dp[:, None] + dp[None, :] - 2.0 * Gp
            F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
            fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
            loss = np.mean(fm[:, 0] + np.log(sE[:, 0])) + 0.5e-7 * (np.sum(Wp**2) + np.sum(cp**2))
            P = (Ef / sE) / 20.0
            dM = P.copy(); dM[np.arange(20), y_of_c] -= 1.0 / 20.0
            gW = dM.T @ Mu_s + 1e-7 * Wp; gc = np.sum(dM, axis=0) + 1e-7 * cp
            Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
            gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
            return loss, np.concatenate([gW.ravel(), gc])
        res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
        return res.x[:190].reshape(10, 19), res.x[190:]
    Wo, bo = solve_oracle(Mu, SW)
    r_o, t_o = eval_exact(Wo, bo, Mu, SW)
    oracles[sname] = (r_o, t_o)
    print(f"  {sname:10s}: Oracle R={r_o:5.1f}%, T={t_o:5.1f}%")

# Now build our candidate designs and measure REGRET = (cand - oracle) on R and T across ALL 9 scenarios!
cands = {}
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
cands["Naive_Wbar (orig b)"] = (W_bar_19, b_bar_orig)
cands["Naive_Wbar (b=0)"]    = (W_bar_19, np.zeros(10))

for mname in ["I", "half", "cs", "reg"]:
    for bmode in ["model", "diff"]:
        cands[f"LDA_{mname}_m2.5_{bmode}"]   = build_lda_caseB(S0[mname], snr_m=2.5, bias_mode=bmode)
        cands[f"Chern_{mname}_m2.5_{bmode}"] = build_chernoff_caseB(S0[mname], snr_m=2.5, bias_mode=bmode)

# Also test half_resid and orig_only on cs!
cands["LDA_cs_m2.5_halfres"]   = build_lda_caseB(S0["cs"], snr_m=2.5, bias_mode="half_resid")
cands["Chern_cs_m2.5_halfres"] = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="half_resid")
cands["Chern_cs_m2.5_origb"]   = build_chernoff_caseB(S0["cs"], snr_m=2.5, bias_mode="orig_only")

print("\n=== REGRET (Candidate - Oracle) in percentage points: dR / dT across ALL 9 scenarios ===")
hdr = f"{'Candidate':22s} | " + " | ".join(f"{s[0]:9s}" for s in scenarios) + " | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, (Wc, bc) in cands.items():
    cells = []
    min_r, min_t = 1e9, 1e9
    for sname, Mu, SW in scenarios:
        r_c, t_c = eval_exact(Wc, bc, Mu, SW)
        r_o, t_o = oracles[sname]
        dr, dt = r_c - r_o, t_c - t_o
        min_r = min(min_r, dr); min_t = min(min_t, dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:22s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {min_r:+5.1f} {min_t:+5.1f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Analytical Cho-Saul covariance check vs embedded quadratic bias & pass_1 spectrum ===
  I         : r_bias=+0.7443, scale=7.971, r_log_U1_var=-0.0159, cond_in_19D=1.00
  half      : r_bias=+0.7868, scale=3.522, r_log_U1_var=+0.3468, cond_in_19D=6.49
  fc1       : r_bias=+0.7766, scale=1.312, r_log_U1_var=+0.3468, cond_in_19D=28.11
  cho_saul  : r_bias=+0.7770, scale=5.085, r_log_U1_var=+0.6206, cond_in_19D=15.29
  cs_c6     : r_bias=+0.7650, scale=8.073, r_log_U1_var=+0.6234, cond_in_19D=14.98
  reg       : r_bias=+0.7788, scale=3.123, r_log_U1_var=+0.6397, cond_in_19D=11.66
=== Scenario Oracles (matched Chernoff-MGF optimum for each scenario) ===
  I_m2      : Oracle R= 78.9%, T= 80.9%
  CS_m2.5   : Oracle R= 72.8%, T= 72.7%
  Half_m3   : Oracle R= 84.1%, T= 84.1%
  FC1_m3.5  : Oracle R= 82.6%, T= 81.4%
  Shift_CS  : Oracle R= 72.8%, T= 72.7%
  Shift_I   : Oracle R= 78.9%, T= 80.9%
  Shr0.7_CS : Oracle R= 72.8%, T= 72.7%
  Exp1.3_CS : Oracle R= 72.8%, T= 72.7%
  Flat_CS   : Oracle R= 83.3%, T= 84.6%

=== REGRET (Candidate - Oracle) in percentage points: dR / dT across ALL 9 scenarios ===
Candidate              | I_m2      | CS_m2.5   | Half_m3   | FC1_m3.5  | Shift_CS  | Shift_I   | Shr0.7_CS | Exp1.3_CS | Flat_CS   | minR  minT
-----------------------------------------------------------------------------------------------------------------------------------------------
Naive_Wbar (orig b)    | -6.5/-5.5 | -8.5/-5.6 | -9.7/-9.0 | -11.8/-9.1 | -6.6/-2.7 | -4.6/-2.2 | -6.8/-3.4 | -6.9/-2.8 | -10.7/-7.5 | -11.8  -9.1
Naive_Wbar (b=0)       | -7.4/-3.3 | -10.0/-5.5 | -12.7/-7.4 | -14.5/-9.0 | -13.0/-8.1 | -10.2/-4.9 | -14.0/-10.0 | -12.4/-7.3 | -18.0/-11.6 | -18.0 -11.6
LDA_I_m2.5_model       | -0.8/-0.3 | -0.8/-0.9 | -1.1/-0.9 | -1.7/-1.8 | -4.7/-4.1 | -3.9/-2.3 | -9.0/-10.9 | -3.8/-2.1 | -7.9/-6.5 |  -9.0 -10.9
Chern_I_m2.5_model     | +0.3/-0.1 | +0.0/-1.1 | -0.5/-1.0 | -0.9/-1.9 | -3.6/-4.0 | -2.5/-2.1 | -6.2/-9.0 | -3.5/-2.8 | -7.2/-6.9 |  -7.2  -9.0
LDA_I_m2.5_diff        | -2.9/-3.8 | -4.0/-5.3 | -3.6/-5.7 | -5.4/-6.7 | -0.9/-0.9 | -0.8/-0.3 | -2.5/-3.9 | -1.3/-0.4 | -3.7/-3.7 |  -5.4  -6.7
Chern_I_m2.5_diff      | -2.0/-3.2 | -2.7/-4.7 | -2.9/-5.2 | -4.2/-6.1 | +0.1/-0.9 | +0.3/-0.1 | -0.0/-2.6 | -0.8/-1.0 | -3.2/-4.0 |  -4.2  -6.1
LDA_half_m2.5_model    | -1.9/-1.0 | -0.6/-0.7 | -1.1/-0.6 | -1.1/-1.1 | -4.7/-4.1 | -4.8/-3.0 | -9.9/-11.9 | -3.6/-1.8 | -7.9/-6.1 |  -9.9 -11.9
Chern_half_m2.5_model  | -0.5/-0.0 | +0.3/-0.2 | -0.4/-0.1 | -0.4/-0.6 | -3.2/-3.1 | -2.8/-1.7 | -6.0/-8.7 | -3.1/-1.8 | -6.8/-5.7 |  -6.8  -8.7
LDA_half_m2.5_diff     | -3.9/-4.4 | -4.6/-6.4 | -4.1/-6.3 | -6.0/-7.8 | -0.6/-0.6 | -1.7/-1.0 | -1.8/-3.2 | -1.0/-0.4 | -3.1/-2.8 |  -6.0  -7.8
Chern_half_m2.5_diff   | -3.0/-3.1 | -3.2/-4.9 | -3.4/-5.0 | -4.7/-6.4 | +0.2/-0.2 | -0.5/+0.0 | +0.2/-1.6 | -0.8/-0.4 | -3.0/-2.9 |  -4.7  -6.4
LDA_cs_m2.5_model      | -2.3/-1.3 | -0.7/-0.5 | -1.5/-0.5 | -1.2/-0.6 | -4.8/-4.1 | -5.2/-3.3 | -9.7/-11.9 | -3.7/-1.8 | -8.0/-6.0 |  -9.
... [1539 more characters in messages.jsonl]
~~~~

### Step 15: Gemini 4 Neon

I will check the physical plausibility of `delta_h` (testing whether the embedded-bias residuals reflect $\bar{h}_{\text{true}} \neq c \mathbf{1}$), compare working directly on `fc2_wc` versus stripping `ones_u`, inspect the exact bias deltas $\Delta b_k$ across `snr_m` and metrics, and compare implementing $\Delta b_k$ via `P_perp(ones)`, `ones_u`, or constant `new_fc2_b`.

```python
# WHY: Check delta_h plausibility, compare direct fc2_wc vs ones_u-stripped formulations, inspect sensitivity of Chernoff-MGF and Pooled LDA to snr_m and metric, and compare scale-equivariant vs constant bias implementations.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459  # mean(ones_u . h) on pass_1 structured probes

# 1. Check delta_h plausibility!
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19_full = Vt2[:19]  # (19, 128) full rowspace of fc2_wc
W20_full = fc2_wc @ V19_full.T  # (20, 19)
P_row = V19_full.T @ V19_full
P_perp = np.eye(128) - P_row

# Compare embedded bias using FULL fc2_wc vs W_orth
q_cs_full = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()
sc_cs_full = np.cov(q_cs_full, b20_orig)[0, 1] / np.var(q_cs_full)
b20_model_full = sc_cs_full * (q_cs_full - q_cs_full.mean())
resid_full = b20_orig - b20_model_full

# Implied delta_h in R^128 (minimum norm in rowspan(fc2_wc)) such that fc2_wc @ delta_h = -resid_full
delta_h = np.linalg.pinv(fc2_wc) @ (-resid_full)
h_bar_implied = H_SCALE * ones_u + delta_h
d1 = np.load("/work/pass_1.npz")
h_bar_p1 = d1["source__fc1"][3:14].mean(axis=0)

print("=== Plausibility check of implied h_bar_true = 7.459*ones_u + delta_h ===")
print(f"  ||7.459*ones_u|| = {H_SCALE:.3f}, ||delta_h|| = {np.linalg.norm(delta_h):.3f} (ratio = {np.linalg.norm(delta_h)/H_SCALE:.3f})")
print(f"  h_bar_implied: min={h_bar_implied.min():+.3f}, mean={h_bar_implied.mean():+.3f}, max={h_bar_implied.max():+.3f}, frac>0={(h_bar_implied>0).mean():.3f}")
print(f"  cos(delta_h, h_bar_p1 - (h_bar_p1.ones_u)*ones_u) = {np.dot(delta_h, h_bar_p1 - np.dot(h_bar_p1, ones_u)*ones_u)/(np.linalg.norm(delta_h)*np.linalg.norm(h_bar_p1 - np.dot(h_bar_p1, ones_u)*ones_u)):+.4f}")
print(f"  cos(delta_h, fc1_b) = {np.dot(delta_h, fc1_b)/(np.linalg.norm(delta_h)*np.linalg.norm(fc1_b)):+.4f}")
print(f"  Pairwise correlation of resid_full[r] vs resid_full[t]: r = {np.corrcoef([resid_full[r] for r,t in redirect], [resid_full[t] for r,t in redirect])[0,1]:+.4f}")

# 2. Check P_perp(ones_u) entry distribution and exact scaling!
u_perp_raw = P_perp @ ones_u
u_perp = u_perp_raw / np.linalg.norm(u_perp_raw)
print("\n=== Geometry of u_perp = P_perp(ones_u) / ||P_perp(ones_u)|| ===")
print(f"  ||P_perp(ones_u)|| = {np.linalg.norm(u_perp_raw):.4f}")
print(f"  u_perp entries: min={u_perp.min():+.4f}, med={np.median(u_perp):+.4f}, max={u_perp.max():+.4f}, pos_frac={(u_perp>0).mean():.3f}")
print(f"  On pass_1 structured probes: mean(ones_u.h)={np.mean(d1['source__fc1'][3:14]@ones_u):.3f}, mean(u_perp.h)={np.mean(d1['source__fc1'][3:14]@u_perp):.3f}, ratio={np.mean(d1['source__fc1'][3:14]@u_perp)/np.mean(d1['source__fc1'][3:14]@ones_u):.4f}")
# Notice: u_perp . ones_u = ||P_perp(ones_u)|| = 0.8505! And empirical ratio is 5.893/7.459 = 0.7901!
# Wait: what is u_perp . h_bar_implied?!
# Since delta_h is in rowspan(fc2_wc) and u_perp is in P_perp, u_perp . delta_h == 0!!
# So u_perp . h_bar_implied == 7.459 * ||P_perp(ones_u)|| == 6.344!!
print(f"  Exact u_perp . h_bar_implied = {np.dot(u_perp, h_bar_implied):.3f} (= H_SCALE * ||P_perp(ones_u)|| = {H_SCALE * np.linalg.norm(u_perp_raw):.3f})")

# 3. Now compare FULL fc2_wc vs ones_u-stripped W_orth in Chernoff-MGF and Pooled LDA!
#    Also sweep snr_m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0] and inspect how stable (A, delta_b) are!
def solve_chernoff_direct(W_128, M_128, snr_m=2.5):
    """Solve Chernoff-MGF directly in the 19D rowspace of W_128, returning (W_new_128, A_10x20, delta_b_logits, delta_beta_ones)."""
    U, s, Vt = np.linalg.svd(W_128, full_matrices=False)
    V = Vt[:19]
    W20 = W_128 @ V.T  # (20, 19)
    Pinv = np.linalg.pinv(W20)
    # Calibrate kappa_M purely from weights! (NO H_SCALE needed for kappa_M!)
    # Wait: (fc2_wc @ ones_u) ~ kappa_M * (-0.5 * diag(W_128 @ M_128 @ W_128.T))
    q_raw = -0.5 * np.einsum('ij,jk,ik->i', W_128, M_128, W_128)
    kappa_M = np.cov(q_raw, fc2_wc @ ones_u)[0, 1] / np.var(q_raw)  # pure weight-only!
    S0_19 = (kappa_M * H_SCALE) * (V @ M_128 @ V.T)
    Sigma_W = S0_19 / snr_m
    Mu = W20 @ S0_19
    b20_model = -0.5 * np.diag(W20 @ S0_19 @ W20.T)
    b20_model -= b20_model.mean()

    W_bar = np.array([0.5*(W20[r]+W20[t]) for r,t in redirect])
    x0 = np.concatenate([(0.5 * snr_m) * W_bar.ravel(), np.zeros(10)])
    reg = 1e-7
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        Vmat = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * Vmat[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.mean(fm[:, 0] + np.log(sE[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) / 20.0
        dM = P.copy(); dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = (2.0 / snr_m) * (res.x[:190].reshape(10, 19))
    cp = (2.0 / snr_m) * (res.x[190:])
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    A = Wp @ Pinv
    # Center rows of A so mean(A[k]) = 0 (purely for readability; A @ W20 and A @ b20_model are invariant!)
    A_c = A - A.mean(axis=1, keepdims=True)
    # Differential bias delta_b = cp - A @ b20_model (in logits!)
    delta_b = cp - A @ b20_model
    delta_b -= delta_b.mean()
    # Notice: delta_b / H_SCALE is PURELY WEIGHT-ONLY (independent of H_SCALE!! Check!)
    delta_beta = delta_b / H_SCALE
    W_128_out = Wp @ V
    return W_128_out, A_c, delta_b, delta_beta, kappa_M

print("\n=== Compare Direct fc2_wc vs ones_u-stripped W_orth (M=cs, snr_m=2.5) ===")
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
Wd_full, Ad_full, db_full, dbeta_full, k_full = solve_chernoff_direct(fc2_wc, M_cs, 2.5)
Wd_orth, Ad_orth, db_orth, dbeta_orth, k_orth = solve_chernoff_direct(W_orth, M_cs, 2.5)
# Compare cosines of Wd_full vs (Ad_orth @ fc2_wc) (after adding back inherited ones_u component!)
W_rebuilt_from_orth = Ad_orth @ fc2_wc
cos_rows = [np.dot(Wd_full[k], W_rebuilt_from_orth[k]) / (np.linalg.norm(Wd_full[k])*np.linalg.norm(W_rebuilt_from_orth[k])) for k in range(10)]
print(f"  Row cosines (direct fc2_wc vs orth-rebuilt): min={min(cos_rows):.4f}, mean={np.mean(cos_rows):.4f}")
print(f"  delta_b corr = {np.corrcoef(db_full, db_orth)[0,1]:.4f}, max |diff| = {np.max(np.abs(db_full - db_orth)):.4f}")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}): db_full={db_full[k]:+.3f}, db_orth={db_orth[k]:+.3f} | "
          f"A_full(r,t)=({Ad_full[k,r]:+.3f},{Ad_full[k,t]:+.3f}) vs A_orth=({Ad_orth[k,r]:+.3f},{Ad_orth[k,t]:+.3f})")

print("\n=== Sensitivity of Direct Chernoff (M=cs) across snr_m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0] ===")
ref_W, ref_A, ref_db, _, _ = solve_chernoff_direct(fc2_wc, M_cs, 2.5)
for m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0]:
    Wm, Am, dbm, dbetam, _ = solve_chernoff_direct(fc2_wc, M_cs, m)
    # Cosine similarity of full 10x128 weight matrix vs m=2.5
    cos_w = np.sum(Wm * ref_W) / (np.linalg.norm(Wm) * np.linalg.norm(ref_W))
    # Also check norms of rows and delta_b std
    print(f"  snr_m={m:3.1f}: cos(W, W_2.5)={cos_w:.4f}, ||W||_F={np.linalg.norm(Wm):.3f}, "
          f"delta_b std={dbm.std():.3f} [min={dbm.min():+.2f}, max={dbm.max():+.2f}], corr(db, db_2.5)={np.corrcoef(dbm, ref_db)[0,1]:.4f}")

print("\n=== Sensitivity of Direct Chernoff (snr_m=2.5) across Metrics [I, half, cs, fc1] ===")
M_fc1 = fc1_w @ fc1_w.T
for mname, M in [("I", M_I), ("half", M_half), ("cs", M_cs), ("fc1", M_fc1)]:
    Wm, Am, dbm, dbetam, km = solve_chernoff_direct(fc2_wc, M, 2.5)
    cos_w = np.sum(Wm * ref_W) / (np.linalg.norm(Wm) * np.linalg.norm(ref_W))
    print(f"  M={mname:4s} (kappa={km:.3f}): cos(W, W_cs)={cos_w:.4f}, ||W||_F={np.linalg.norm(Wm):.3f}, "
          f"delta_b std={dbm.std():.3f} [min={dbm.min():+.2f}, max={dbm.max():+.2f}], corr(db, db_cs)={np.corrcoef(dbm, ref_db)[0,1]:.4f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== Plausibility check of implied h_bar_true = 7.459*ones_u + delta_h ===
  ||7.459*ones_u|| = 7.459, ||delta_h|| = 2.298 (ratio = 0.308)
  h_bar_implied: min=+0.085, mean=+0.609, max=+1.203, frac>0=1.000
  cos(delta_h, h_bar_p1 - (h_bar_p1.ones_u)*ones_u) = +0.1335
  cos(delta_h, fc1_b) = -0.1333
  Pairwise correlation of resid_full[r] vs resid_full[t]: r = +0.7314

=== Geometry of u_perp = P_perp(ones_u) / ||P_perp(ones_u)|| ===
  ||P_perp(ones_u)|| = 0.8506
  u_perp entries: min=-0.0245, med=+0.0706, max=+0.1915, pos_frac=0.961
  On pass_1 structured probes: mean(ones_u.h)=7.459, mean(u_perp.h)=5.893, ratio=0.7901
  Exact u_perp . h_bar_implied = 6.345 (= H_SCALE * ||P_perp(ones_u)|| = 6.345)

=== Compare Direct fc2_wc vs ones_u-stripped W_orth (M=cs, snr_m=2.5) ===
  Row cosines (direct fc2_wc vs orth-rebuilt): min=0.9999, mean=1.0000
  delta_b corr = 0.9995, max |diff| = 0.0320
  k=0 (15->19): db_full=-0.183, db_orth=-0.179 | A_full(r,t)=(+0.478,+0.422) vs A_orth=(+0.479,+0.421)
  k=1 (16->17): db_full=+0.491, db_orth=+0.514 | A_full(r,t)=(+0.448,+0.452) vs A_orth=(+0.450,+0.450)
  k=2 (18->14): db_full=-0.303, db_orth=-0.320 | A_full(r,t)=(+0.411,+0.488) vs A_orth=(+0.414,+0.485)
  k=3 ( 7-> 2): db_full=-0.219, db_orth=-0.228 | A_full(r,t)=(+0.452,+0.448) vs A_orth=(+0.454,+0.446)
  k=4 ( 5-> 6): db_full=-0.141, db_orth=-0.149 | A_full(r,t)=(+0.576,+0.326) vs A_orth=(+0.574,+0.328)
  k=5 (10->13): db_full=+0.190, db_orth=+0.211 | A_full(r,t)=(+0.434,+0.467) vs A_orth=(+0.435,+0.467)
  k=6 (12->11): db_full=-0.322, db_orth=-0.354 | A_full(r,t)=(+0.396,+0.503) vs A_orth=(+0.391,+0.507)
  k=7 ( 9-> 0): db_full=+0.221, db_orth=+0.227 | A_full(r,t)=(+0.449,+0.446) vs A_orth=(+0.449,+0.445)
  k=8 ( 8-> 3): db_full=+0.164, db_orth=+0.162 | A_full(r,t)=(+0.491,+0.409) vs A_orth=(+0.494,+0.406)
  k=9 ( 4-> 1): db_full=+0.104, db_orth=+0.117 | A_full(r,t)=(+0.399,+0.505) vs A_orth=(+0.398,+0.506)

=== Sensitivity of Direct Chernoff (M=cs) across snr_m in [1.0, 1.5, 2.0, 2.5, 3.5, 5.0] ===
  snr_m=1.0: cos(W, W_2.5)=0.9937, ||W||_F=2.209, delta_b std=0.219 [min=-0.33, max=+0.37], corr(db, db_2.5)=0.9152
  snr_m=1.5: cos(W, W_2.5)=0.9975, ||W||_F=2.171, delta_b std=0.228 [min=-0.33, max=+0.41], corr(db, db_2.5)=0.9675
  snr_m=2.0: cos(W, W_2.5)=0.9994, ||W||_F=2.142, delta_b std=0.241 [min=-0.32, max=+0.45], corr(db, db_2.5)=0.9933
  snr_m=2.5: cos(W, W_2.5)=1.0000, ||W||_F=2.122, delta_b std=0.257 [min=-0.32, max=+0.49], corr(db, db_2.5)=1.0000
  snr_m=3.5: cos(W, W_2.5)=0.9983, ||W||_F=2.097, delta_b std=0.292 [min=-0.39, max=+0.55], corr(db, db_2.5)=0.9873
  snr_m=5.0: cos(W, W_2.5)=0.9918, ||W||_F=2.085, delta_b std=0.335 [min=-0.48, max=+0.61], corr(db, db_2.5)=0.9610

=== Sensitivity of Direct Chernoff (snr_m=2.5) across Metrics [I, half, cs, fc1] ===
  M=I    (kappa=1.046): cos(W, W_cs)=0.9978, ||W||_F=2.138, delta_b std=0.267 [min=-0.30, max=+0.62], corr(db, db_cs)=0.9373
  M=half (kappa=0.472): cos(W, W_cs)=0.9998, ||W||_F=2.120, delta_b std=0
... [379 more characters in messages.jsonl]
~~~~

### Step 16: Gemini 4 Neon

I will compare four weight-only linear head designs—(1) Pooled LDA, (2) Chernoff-MGF, (3) Exact Pairwise Expected Logistic Loss (via 15-point symmetric Gauss-Hermite quadrature on the weight-implied Gaussian means and variances), and (4) 2nd-order Laplace-Softmax—across our stress-test scenarios, inspect the exact `T`-vs-`R` weighting trade-off (including paired disagreement `se`), and verify the exact behavior of `u_perp` vs. `ones_u` vs. constant bias.

```python
# WHY: Compare Exact Pairwise Expected Logistic Loss (Gauss-Hermite), Chernoff-MGF, and Pooled LDA across stress-test scenarios, check T-vs-R weighting sensitivity, and compare bias implementation directions.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]
W20 = fc2_wc @ V19.T  # (20, 19)
Pinv = np.linalg.pinv(W20)
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])
D_19 = np.array([0.5 * (W20[r] - W20[t]) for r, t in redirect])

def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_cs, kappa_cs = calib_S0(M_cs)
S0_half, kappa_half = calib_S0(M_half)
S0_I, kappa_I = calib_S0(M_I)

# Exact 15-point Gauss-Hermite nodes/weights for E_{Z~N(0,1)}[f(Z)] = sum_q w_q f(x_q)
gh_x, gh_w = hermgauss(15)
gh_x = gh_x * np.sqrt(2.0)
gh_w = gh_w / np.sqrt(np.pi)

def solve_gh_logistic(Mu, Sigma_W, class_weights=None, mode="pairwise", reg=1e-7):
    """Exact convex closed-form Expected Pairwise Logistic Loss via 15-pt Gauss-Hermite quadrature on (Mu, Sigma_W)."""
    if class_weights is None:
        cw = np.ones(20) / 20.0
    else:
        cw = class_weights / np.sum(class_weights)
    # Initial point near W_bar
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    # Mask for j != y(c)
    mask = np.ones((20, 10), dtype=bool)
    mask[np.arange(20), y_of_c] = False

    def og(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]  # (20, 10)
        m_diff = M_sc - M_sc[np.arange(20), y_of_c][:, None]  # (20, 10)
        WS = Wp @ Sigma_W
        Gp = WS @ Wp.T
        dp = np.diag(Gp)
        V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)  # (10, 10)
        S_std = np.sqrt(V)  # (10, 10)
        s_cj = S_std[y_of_c, :]  # (20, 10)

        # Evaluate E[log(1 + exp(m + s*Z))] and derivatives wrt m and s via Gauss-Hermite!
        # Shape: (20, 10, 15)
        arg = m_diff[:, :, None] + s_cj[:, :, None] * gh_x[None, None, :]
        # Stable softplus: log(1 + exp(arg)) = max(arg, 0) + log(1 + exp(-|arg|))
        sp = np.maximum(arg, 0.0) + np.log1p(np.exp(-np.abs(arg)))
        sig = 1.0 / (1.0 + np.exp(-np.clip(arg, -40.0, 40.0)))

        # Expected loss per (c, j): (20, 10)
        E_sp = np.tensordot(sp, gh_w, axes=([2], [0]))
        dE_dm = np.tensordot(sig, gh_w, axes=([2], [0]))  # E[sig(m + sZ)]
        dE_ds = np.tensordot(sig * gh_x[None, None, :], gh_w, axes=([2], [0]))  # E[Z * sig(m + sZ)] >= 0!

        # Zero out j == y(c)
        E_sp = np.where(mask, E_sp, 0.0)
        dE_dm = np.where(mask, dE_dm, 0.0)
        dE_ds = np.where(mask, dE_ds, 0.0)

        if mode == "pairwise":
            # Sum over j != y(c) weighted by cw[c]
            loss = np.sum(cw[:, None] * E_sp) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
            W_m = cw[:, None] * dE_dm  # dL / d(m_diff[c, j])
            W_s = cw[:, None] * dE_ds  # dL / d(s_cj[c, j])
        elif mode == "log_union":
            # Soft-multiclass: sum_c cw[c] * log(1 + sum_{j!=k} E[log(1+exp(...))])? No, keep pure convex pairwise!
            pass

        # Backprop through m_diff[c, j] = M_sc[c, j] - M_sc[c, k]
        dM = W_m.copy()
        row_sum_m = np.sum(W_m, axis=1)
        dM[np.arange(20), y_of_c] -= row_sum_m
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp

        # Backprop through s_cj = sqrt(V[k, j]): d/dV[k, j] = W_s[c, j] / (2 * S_std[k, j])
        A_v = np.zeros((10, 10))
        np.add.at(A_v, y_of_c, W_s)
        # Note V[k, j] = ||Wp[j] - Wp[k]||_{Sigma_W}^2, d(0.5*V)/dWp[a] ...
        # Here dL/dV[k, j] = A_v[k, j] / (2 * S_std[k, j])
        # So dL/dWp[a] = sum_j 2 * (dL/dV[a, j] + dL/dV[j, a]) * Sigma_W (Wp[a] - Wp[j])
        C_v = np.where(S_std > 1e-5, A_v / S_std, 0.0)
        B = C_v + C_v.T
        g_Wp += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])

    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Normalize scale of (Wp, cp) so ||Wp||_F matches ||W_bar||_F (argmax is scale-invariant, makes comparison crystal clear!)
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc, res.success

def solve_chernoff(Mu, Sigma_W, class_weights=None, reg=1e-7):
    cw = (np.ones(20) / 20.0) if class_weights is None else (class_weights / np.sum(class_weights))
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.sum(cw * (fm[:, 0] + np.log(sE[:, 0]))) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) * cw[:, None]
        dM = P.copy(); dM[np.arange(20), y_of_c] -= cw
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True); cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc, res.success

def build_with_diff_bias(Wp, cp, S0_mat):
    """Apply exact gauge-invariant differential bias preserving original empirical calibration."""
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    # Wait: what is the right scale of Wp relative to W20?!
    # IMPORTANT CHECK!! In Wp = sc * Wp_raw, cp = sc * cp_raw!
    # Wait: if we rescale Wp by `sc`, then `A = Wp @ Pinv` ALSO scales by `sc`, AND `cp` ALSO scales by `sc`!
    # So `b_diff = cp + A @ (b20_orig - b20_m)` ALSO scales by `sc`!
    # THEREFORE, RESCALING (Wp, cp) BY ANY POSITIVE CONSTANT `sc` RESCALES (Wp, b_diff) BY THE EXACT SAME `sc`
    # AND LEAVES THE DECISION BOUNDARY 100.000% INVARIANT!!
    # Let's double check that!
    #   (sc*Wp) @ h + (sc*cp + sc*A @ (b20_orig - b20_m)) = sc * [Wp @ h + cp + A @ (b20_orig - b20_m)]!
    # YES!! 100.000% SCALE-INVARIANT!!
    b_diff = cp + A @ (b20_orig - b20_m)
    b_diff -= b_diff.mean()
    delta_b = cp - A @ b20_m
    delta_b -= delta_b.mean()
    return Wp, b_diff, delta_b, A

# Compare GH-Logistic vs Chernoff vs Pooled LDA on M=cs, snr_m=2.5!
Mu_cs = W20 @ S0_cs
SW_cs = S0_cs / 2.5

W_gh, b_gh_m, ok_gh = solve_gh_logistic(Mu_cs, SW_cs)
W_ch, b_ch_m, ok_ch = solve_chernoff(Mu_cs, SW_cs)
K_lda = (10.0 / 2.5) * np.eye(10) + D_19 @ S0_cs @ D_19.T
W_lda = W_bar - (W_bar @ S0_cs @ D_19.T) @ np.linalg.solve(K_lda, D_19)
b_lda_m = -0.5 * np.sum((W_bar @ S0_cs) * W_lda, axis=1); b_lda_m -= b_lda_m.mean()
sc_l = np.linalg.norm(W_bar) / np.linalg.norm(W_lda)
W_lda *= sc_l; b_lda_m *= sc_l

_, b_gh_d, db_gh, A_gh = build_with_diff_bias(W_gh, b_gh_m, S0_cs)
_, b_ch_d, db_ch, A_ch = build_with_diff_bias(W_ch, b_ch_m, S0_cs)
_, b_lda_d, db_lda, A_lda = build_with_diff_bias(W_lda, b_lda_m, S0_cs)

print(f"Convergence: GH={ok_gh}, Chernoff={ok_ch}")
print(f"cos(W_gh, W_ch)   = {np.sum(W_gh * W_ch)/(np.linalg.norm(W_gh)*np.linalg.norm(W_ch)):.5f}")
print(f"cos(W_gh, W_lda)  = {np.sum(W_gh * W_lda)/(np.linalg.norm(W_gh)*np.linalg.norm(W_lda)):.5f}")
print(f"cos(W_ch, W_lda)  = {np.sum(W_ch * W_lda)/(np.linalg.norm(W_ch)*np.linalg.norm(W_lda)):.5f}")
print(f"corr(db_gh, db_ch)= {np.corrcoef(db_gh, db_ch)[0,1]:.5f}, max|db_gh - db_ch|={np.max(np.abs(db_gh - db_ch)):.4f}")
print("\nPer-pair delta_b comparison (normalized to ||W|| = ||W_bar||):")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}): db_gh={db_gh[k]:+.3f}, db_ch={db_ch[k]:+.3f}, db_lda={db_lda[k]:+.3f} | "
          f"row_cos(gh,ch)={np.dot(W_gh[k],W_ch[k])/(np.linalg.norm(W_gh[k])*np.linalg.norm(W_ch[k])):.4f}")

# Build realistic calibrated Shift scenarios (all calibrated to original fc2_w!) and evaluate GH vs Chernoff vs LDA vs T-tilted!
def eval_exact(Wp, cp, Mu, Sigma_W):
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
    V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
    acc = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        acc[c] = np.prod(norm.cdf(zs))
    return acc[is_R].mean() * 100, acc[~is_R].mean() * 100

def make_shift_scenario(S0_mat, snr_m, sig_scale=1.0, flat_pow=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(b20_orig - b20_m))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    Mu = sig_scale * Mu_raw + dh[None, :]
    SW = (sig_scale ** 2) * S0_mat / snr_m
    return Mu, SW

scens = [
    ("CS_m1.5",  *make_shift_scenario(S0_cs, 1.5)),
    ("CS_m2.5",  *make_shift_scenario(S0_cs, 2.5)),
    ("CS_m4.0",  *make_shift_scenario(S0_cs, 4.0)),
    ("I_m2.0",   *make_shift_scenario(S0_I, 2.0)),
    ("Half_m2.5",*make_shift_scenario(S0_half, 2.5)),
    ("Shr0.7",   *make_shift_scenario(S0_cs, 2.5, sig_scale=0.7)),
    ("Exp1.3",   *make_shift_scenario(S0_cs, 2.5, sig_scale=1.3)),
    ("Flat0.7",  *make_shift_scenario(S0_cs, 2.5, flat_pow=0.7)),
]

# Oracle for each scenario = GH-Logistic solved on THAT scenario!
orac = {}
for sname, Mu, SW in scens:
    Wo, bo, _ = solve_gh_logistic(Mu, SW)
    orac[sname] = eval_exact(Wo, bo, Mu, SW)

# Test candidates including T-tilted weights!
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
test_cands = [
    ("Naive_Wbar (orig b)", W_bar, b_bar_orig),
    ("LDA_cs_m2.5_diff",    W_lda, b_lda_d),
    ("Chern_cs_m2.5_diff",  W_ch,  b_ch_d),
    ("GH_cs_m2.5_diff",     W_gh,  b_gh_d),
]
for tilt_T in [1.1, 1.25, 1.5]:
    cw = np.where(is_R, 1.0, tilt_T)
    Wt, bt_m, _ = solve_gh_logistic(Mu_cs, SW_cs, class_weights=cw)
    _, bt_d, _, _ = build_with_diff_bias(Wt, bt_m, S0_cs)
    test_cands.append((f"GH_cs_tiltT={tilt_T:.2f}", Wt, bt_d))

# Also test GH on M=I and M=half and snr_m=2.0, 3.0!
for mname, S0m in [("I", S0_I), ("half", S0_half)]:
    Wm, bm_m, _ = solve_gh_logistic(W20 @ S0m, S0m / 2.5)
    _, bm_d, _, _ = build_with_diff_bias(Wm, bm_m, S0m)
    test_cands.append((f"GH_{mname}_m2.5_diff", Wm, bm_d))

print("\n=== REGRET vs Scenario-Matched GH-Logistic Oracle (dR / dT in pct pts) across 8 Calibrated Scenarios ===")
hdr = f"{'Candidate':20s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in test_cands:
    cells = []
    mr, mt = 1e9, 1e9
    for sname, Mu, SW in scens:
        rc, tc = eval_exact(Wc, bc, Mu, SW)
        ro, to = orac[sname]
        dr, dt = rc - ro, tc - to
        mr = min(mr, dr); mt = min(mt, dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:20s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {mr:+5.1f} {mt:+5.1f}")
```ZV

**Test harness** (ran the program)

~~~~text
Convergence: GH=True, Chernoff=True
cos(W_gh, W_ch)   = 0.99776
cos(W_gh, W_lda)  = 0.98594
cos(W_ch, W_lda)  = 0.98900
corr(db_gh, db_ch)= 0.96677, max|db_gh - db_ch|=0.1602

Per-pair delta_b comparison (normalized to ||W|| = ||W_bar||):
  k=0 (15->19): db_gh=-0.121, db_ch=-0.201, db_lda=-0.377 | row_cos(gh,ch)=0.9996
  k=1 (16->17): db_gh=+0.698, db_ch=+0.538, db_lda=+0.668 | row_cos(gh,ch)=0.9993
  k=2 (18->14): db_gh=-0.405, db_ch=-0.332, db_lda=+0.069 | row_cos(gh,ch)=0.9986
  k=3 ( 7-> 2): db_gh=-0.310, db_ch=-0.240, db_lda=-0.063 | row_cos(gh,ch)=0.9986
  k=4 ( 5-> 6): db_gh=-0.196, db_ch=-0.155, db_lda=-0.261 | row_cos(gh,ch)=0.9903
  k=5 (10->13): db_gh=+0.158, db_ch=+0.208, db_lda=+0.224 | row_cos(gh,ch)=0.9994
  k=6 (12->11): db_gh=-0.318, db_ch=-0.353, db_lda=-0.453 | row_cos(gh,ch)=0.9975
  k=7 ( 9-> 0): db_gh=+0.335, db_ch=+0.242, db_lda=+0.134 | row_cos(gh,ch)=0.9988
  k=8 ( 8-> 3): db_gh=+0.027, db_ch=+0.179, db_lda=-0.014 | row_cos(gh,ch)=0.9996
  k=9 ( 4-> 1): db_gh=+0.134, db_ch=+0.114, db_lda=+0.071 | row_cos(gh,ch)=0.9964

=== REGRET vs Scenario-Matched GH-Logistic Oracle (dR / dT in pct pts) across 8 Calibrated Scenarios ===
Candidate            | CS_m1.5   | CS_m2.5   | CS_m4.0   | I_m2.0    | Half_m2.5 | Shr0.7    | Exp1.3    | Flat0.7   | minR  minT
---------------------------------------------------------------------------------------------------------------------------------
Naive_Wbar (orig b)  | -3.1/+1.7 | -7.2/-2.2 | -10.1/-6.6 | -5.1/-1.6 | -7.4/-3.3 | -7.3/-2.9 | -7.6/-2.3 | -11.0/-7.1 | -11.0  -7.1
LDA_cs_m2.5_diff     | -1.3/+0.1 | -1.5/+0.0 | -1.6/-1.0 | -2.6/-0.9 | -1.8/-0.3 | -2.4/-2.0 | -1.9/+0.2 | -3.3/-2.1 |  -3.3  -2.1
Chern_cs_m2.5_diff   | -0.3/+1.0 | -0.8/+0.5 | -1.4/-0.7 | -1.3/+0.2 | -1.0/+0.3 | -0.6/-0.7 | -1.8/+0.4 | -3.5/-2.4 |  -3.5  -2.4
GH_cs_m2.5_diff      | -0.5/-0.2 | -0.0/+0.0 | +0.1/-0.5 | -2.0/-0.5 | -0.3/+0.0 | -1.5/-3.0 | -0.6/+0.3 | -2.7/-2.7 |  -2.7  -3.0
GH_cs_tiltT=1.10     | -1.3/+0.6 | -0.9/+0.8 | -0.6/+0.1 | -2.9/+0.3 | -1.1/+0.8 | -2.4/-2.1 | -1.4/+1.1 | -3.5/-1.9 |  -3.5  -2.1
GH_cs_tiltT=1.25     | -2.4/+1.7 | -2.0/+1.9 | -1.5/+1.0 | -4.2/+1.4 | -2.3/+1.8 | -3.6/-0.9 | -2.6/+2.2 | -4.7/-0.9 |  -4.7  -0.9
GH_cs_tiltT=1.50     | -3.9/+3.1 | -3.8/+3.4 | -3.1/+2.1 | -6.2/+2.7 | -4.0/+3.1 | -5.4/+0.6 | -4.3/+3.6 | -6.4/+0.4 |  -6.4  +0.4
GH_I_m2.5_diff       | +0.3/-0.4 | +0.1/-1.0 | -0.5/-2.2 | -0.1/+0.0 | +0.0/-0.7 | -1.1/-4.1 | -0.6/-0.7 | -2.9/-4.2 |  -2.9  -4.2
GH_half_m2.5_diff    | -0.3/-0.3 | +0.2/-0.3 | +0.2/-1.0 | -1.5/-0.2 | -0.0/+0.0 | -1.4/-3.5 | -0.4/-0.0 | -2.6/-2.9 |  -2.6  -3.5

[passes left 49 of 50; replies left 74 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 17: Gemini 4 Neon

I will construct the exact non-negative `fc2_wc`-orthogonal scale-equivariant bias vector $u_+ \in \mathbb{R}_+^{128}$, verify its stability on `pass_1.npz`, inspect the per-breed accuracies on all 10 redirected (`R`) and 10 preserved (`T`) breeds, and compare `Chernoff-MGF` across `snr_m`, metrics (`cs`, `half`, `cs+I`), partial-residual calibration, and heteroscedastic stress-test scenarios.

```python
# WHY: Construct the non-negative fc2_wc-orthogonal bias direction u_+, inspect per-breed preservation/redirect behavior, and stress-test Chernoff-MGF across snr_m, metric blends, partial-residual calibration, and heteroscedasticity.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]
W20 = fc2_wc @ V19.T
Pinv = np.linalg.pinv(W20)
P_perp = np.eye(128) - V19.T @ V19
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

# 1. Construct exact non-negative u_+ in ker(fc2_wc) closest to ones_u!
#    Minimize 0.5 ||u - ones_u||^2 s.t. V19 @ u == 0, u >= 0 (dual/SLSQP or alternating projection)
#    Even cleaner: dual of min 0.5 ||u - ones_u||^2 s.t. V19 u = 0, u >= 0 is unconstrained convex in lambda in R^19:
#      u(lam) = max(ones_u - V19^T lam, 0)
#      max_lam  -0.5 ||max(ones_u - V19^T lam, 0)||^2 + ... wait: check Lagrangian!
#      L(u, lam) = 0.5 ||u - ones_u||^2 + lam^T V19 u = 0.5 ||u - (ones_u - V19^T lam)||^2 + const(lam)
#      min_{u>=0} L(u, lam) = 0.5 ||min(ones_u - V19^T lam, 0)||^2 + 0.5 ||ones_u||^2 - 0.5 ||ones_u - V19^T lam||^2
#      = -0.5 ||max(ones_u - V19^T lam, 0)||^2 + 0.5 ||ones_u||^2!
#      So minimizing f(lam) = 0.5 ||max(ones_u - V19^T lam, 0)||^2 gives grad f(lam) = -V19 @ max(ones_u - V19^T lam, 0) = 0 => V19 @ u == 0!!
def dual_obj(lam):
    z = ones_u - V19.T @ lam
    u = np.maximum(z, 0.0)
    return 0.5 * np.sum(u**2), -(V19 @ u)

res_u = minimize(dual_obj, V19 @ ones_u, jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-15})
u_nn_raw = np.maximum(ones_u - V19.T @ res_u.x, 0.0)
# Normalize so u_nn_scaled . ones_u == 1.0!
u_nn_scaled = u_nn_raw / np.dot(u_nn_raw, ones_u)
u_nn_unit = u_nn_raw / np.linalg.norm(u_nn_raw)

u_perp_raw = P_perp @ ones_u
u_perp_scaled = u_perp_raw / np.dot(u_perp_raw, ones_u)
u_perp_unit = u_perp_raw / np.linalg.norm(u_perp_raw)

print("=== Certified Non-Negative Orthogonal Bias Direction u_+ ===")
print(f"  max |fc2_wc @ u_nn_scaled| = {np.max(np.abs(fc2_wc @ u_nn_scaled)):.3e}")
print(f"  u_nn_scaled: min={u_nn_scaled.min():+.6f}, med={np.median(u_nn_scaled):+.4f}, max={u_nn_scaled.max():+.4f}, frac>0={(u_nn_scaled>0).mean():.3f}")
print(f"  ||u_nn_scaled|| = {np.linalg.norm(u_nn_scaled):.4f} (vs ||u_perp_scaled|| = {np.linalg.norm(u_perp_scaled):.4f})")
print(f"  cos(u_nn, u_perp) = {np.dot(u_nn_unit, u_perp_unit):.6f}, cos(u_nn, ones_u) = {np.dot(u_nn_unit, ones_u):.4f}")

d1 = np.load("/work/pass_1.npz")
h_all = d1["source__fc1"]
h_nat = h_all[3:14]
for name, u_sc in [("ones_u", ones_u), ("u_perp_scaled", u_perp_scaled), ("u_nn_scaled", u_nn_scaled)]:
    p_nat = h_nat @ u_sc
    p_all = h_all @ u_sc
    r_nat = p_nat / np.linalg.norm(h_nat, axis=1)
    r_all = p_all / np.linalg.norm(h_all, axis=1)
    print(f"  {name:14s}: nat mean={p_nat.mean():.3f} (ratio/||h||={r_nat.mean():.3f}, CV={r_nat.std()/r_nat.mean():.3f}) | "
          f"all mean={p_all.mean():.3f} (CV_ratio={r_all.std()/r_all.mean():.3f}, min={p_all.min():.3f})")

# 2. Calibrate S0 for each metric
def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_I, _ = calib_S0(M_I)
S0_half, _ = calib_S0(M_half)
S0_cs, _ = calib_S0(M_cs)
S0_fc1, _ = calib_S0(M_fc1)
S0_blend, _ = calib_S0(0.5 * M_cs / np.trace(V19 @ M_cs @ V19.T) + 0.5 * M_I / 19.0)

def solve_chernoff(Mu, Sigma_W, cw=None, reg=1e-7):
    cw = (np.ones(20)/20.0) if cw is None else (cw / np.sum(cw))
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.sum(cw * (fm[:, 0] + np.log(sE[:, 0]))) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) * cw[:, None]
        dM = P.copy(); dM[np.arange(20), y_of_c] -= cw
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True); cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc

def add_diff_bias(Wp, cp, S0_mat, resid_keep=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    b = cp + resid_keep * (A @ (b20_orig - b20_m))
    b -= b.mean()
    return Wp, b

# 3. Stress-test across 10 diverse scenarios INCLUDING:
#    - Calibrated (resid_frac=1.0) on CS (m=1.5, 2.5, 4.0), I (m=2.0), Half (m=2.5), FC1 (m=3.0)
#    - Partial residual (resid_frac=0.5: half real delta_h, half training overfitting!)
#    - Shrinkage 0.7x and Expansion 1.3x
#    - Heteroscedastic: classes with smaller ||w_c|| have 1.5x variance, larger ||w_c|| have 0.7x variance!
def eval_hetero(Wp, cp, Mu, SW_list):
    M_sc = Mu @ Wp.T + cp[None, :]
    acc = np.zeros(20)
    minz = np.zeros(20)
    for c in range(20):
        SW = SW_list[c]
        k = y_of_c[c]
        WS = Wp @ SW; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = np.maximum(dp[:, None] + dp[None, :] - 2.0 * Gp, 1e-12)
        zs = [(M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j]) for j in range(10) if j != k]
        minz[c] = min(zs)
        acc[c] = np.prod(norm.cdf(zs))
    return acc, minz

def make_scen(S0_mat, snr_m, resid_frac=1.0, sig_scale=1.0, flat_pow=1.0, hetero=False):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(resid_frac * (b20_orig - b20_m)))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    Mu = sig_scale * Mu_raw + dh[None, :]
    base_SW = (sig_scale ** 2) * S0_mat / snr_m
    if not hetero:
        SW_list = [base_SW for _ in range(20)]
    else:
        # Variance inversely proportional to ||w_c||^2 (normalized to mean 1)
        inv_n2 = 1.0 / np.sum(W20**2, axis=1)
        inv_n2 /= inv_n2.mean()
        SW_list = [inv_n2[c] * base_SW for c in range(20)]
    return Mu, SW_list

scens = [
    ("CS_m1.5",   *make_scen(S0_cs, 1.5)),
    ("CS_m2.5",   *make_scen(S0_cs, 2.5)),
    ("CS_m4.0",   *make_scen(S0_cs, 4.0)),
    ("I_m2.0",    *make_scen(S0_I, 2.0)),
    ("Half_m2.5", *make_scen(S0_half, 2.5)),
    ("FC1_m3.0",  *make_scen(S0_fc1, 3.0)),
    ("PartRes.5", *make_scen(S0_cs, 2.5, resid_frac=0.5)),
    ("Shr0.7",    *make_scen(S0_cs, 2.5, sig_scale=0.7)),
    ("Flat0.7",   *make_scen(S0_cs, 2.5, flat_pow=0.7)),
    ("Hetero",    *make_scen(S0_cs, 2.5, hetero=True)),
]

# Oracle for each scenario = Chernoff solved on THAT scenario (using mean SW for hetero)
orac = {}
for sname, Mu, SW_list in scens:
    Wo, bo = solve_chernoff(Mu, np.mean(SW_list, axis=0))
    acc_o, _ = eval_hetero(Wo, bo, Mu, SW_list)
    orac[sname] = (acc_o[is_R].mean()*100, acc_o[~is_R].mean()*100, acc_o)

# Build focused finalist candidates!
finalists = []
b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
finalists.append(("Naive_Wbar", W_bar, b_bar_orig))

for mname, S0m in [("cs", S0_cs), ("half", S0_half), ("I", S0_I), ("blend", S0_blend)]:
    for snr_m in [2.0, 2.5, 3.0]:
        if mname in ("half", "I", "blend") and snr_m != 2.5:
            continue
        Wc, bc_m = solve_chernoff(W20 @ S0m, S0m / snr_m)
        Wc, bc_d = add_diff_bias(Wc, bc_m, S0m, resid_keep=1.0)
        finalists.append((f"Ch_{mname}_m{snr_m}_rk1.0", Wc, bc_d))
        if mname == "cs" and snr_m == 2.5:
            _, bc_08 = add_diff_bias(Wc, bc_m, S0m, resid_keep=0.8)
            finalists.append(("Ch_cs_m2.5_rk0.8", Wc, bc_08))
            # Mild tilt T=1.08
            cw = np.where(is_R, 1.0, 1.08)
            Wt, bt_m = solve_chernoff(W20 @ S0m, S0m / snr_m, cw=cw)
            _, bt_d = add_diff_bias(Wt, bt_m, S0m, resid_keep=1.0)
            finalists.append(("Ch_cs_m2.5_tT1.08", Wt, bt_d))

# Also Pooled LDA cs m=2.5
D_19 = np.array([0.5 * (W20[r] - W20[t]) for r, t in redirect])
K_l = (10.0 / 2.5) * np.eye(10) + D_19 @ S0_cs @ D_19.T
W_l = W_bar - (W_bar @ S0_cs @ D_19.T) @ np.linalg.solve(K_l, D_19)
b_l = -0.5 * np.sum((W_bar @ S0_cs) * W_l, axis=1); b_l -= b_l.mean()
sc_l = np.linalg.norm(W_bar) / np.linalg.norm(W_l)
W_l *= sc_l; b_l *= sc_l
W_l, b_ld = add_diff_bias(W_l, b_l, S0_cs, resid_keep=1.0)
finalists.append(("LDA_cs_m2.5_rk1.0", W_l, b_ld))

print("\n=== REGRET vs Scenario-Matched Oracle (dR / dT in pct pts) across 10 Stress Scenarios ===")
hdr = f"{'Candidate':18s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | meanR meanT | minR  minT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in finalists:
    cells = []
    drs, dts = [], []
    for sname, Mu, SW_list in scens:
        acc_c, _ = eval_hetero(Wc, bc, Mu, SW_list)
        ro, to, _ = orac[sname]
        dr = acc_c[is_R].mean()*100 - ro
        dt = acc_c[~is_R].mean()*100 - to
        drs.append(dr); dts.append(dt)
        cells.append(f"{dr:+4.1f}/{dt:+4.1f}")
    print(f"{cname:18s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {np.mean(drs):+5.2f} {np.mean(dts):+5.2f} | {min(drs):+5.1f} {min(dts):+5.1f}")

# Print per-breed breakdown of Ch_cs_m2.5_rk1.0 vs Naive_Wbar on CS_m2.5, I_m2.0, and Hetero!
Wc_best, bc_best = [x[1:] for x in finalists if x[0] == "Ch_cs_m2.5_rk1.0"][0]
print("\n=== Per-breed accuracy (%) of Ch_cs_m2.5_rk1.0 vs Naive_Wbar vs Oracle on CS_m2.5 and Hetero ===")
for sname in ["CS_m2.5", "I_m2.0", "Hetero"]:
    Mu, SW_list = [x[1:] for x in scens if x[0] == sname][0]
    acc_b, _ = eval_hetero(Wc_best, bc_best, Mu, SW_list)
    acc_n, _ = eval_hetero(W_bar, b_bar_orig, Mu, SW_list)
    _, _, acc_o = orac[sname]
    print(f"  Scenario {sname}: Ch(R={acc_b[is_R].mean()*100:.1f}, T={acc_b[~is_R].mean()*100:.1f}) | "
          f"Naive(R={acc_n[is_R].mean()*100:.1f}, T={acc_n[~is_R].mean()*100:.1f}) | "
          f"Oracle(R={acc_o[is_R].mean()*100:.1f}, T={acc_o[~is_R].mean()*100:.1f})")
    worst_t = sorted([c for c in range(20) if not is_R[c]], key=lambda c: acc_b[c] - acc_o[c])[:3]
    worst_r = sorted([c for c in range(20) if is_R[c]], key=lambda c: acc_b[c] - acc_o[c])[:3]
    print("    Worst T diffs (Ch-Or):", ", ".join(f"{c}:{breeds[c][:10]}({(acc_b[c]-acc_o[c])*100:+.1f})" for c in worst_t))
    print("    Worst R diffs (Ch-Or):", ", ".join(f"{c}:{breeds[c][:10]}({(acc_b[c]-acc_o[c])*100:+.1f})" for c in worst_r))
```ZV

**Test harness** (ran the program)

~~~~text
=== Certified Non-Negative Orthogonal Bias Direction u_+ ===
  max |fc2_wc @ u_nn_scaled| = 6.881e-10
  u_nn_scaled: min=+0.000000, med=+0.0829, max=+0.2279, frac>0=0.953
  ||u_nn_scaled|| = 1.1764 (vs ||u_perp_scaled|| = 1.1756)
  cos(u_nn, u_perp) = 0.999318, cos(u_nn, ones_u) = 0.8501
  ones_u        : nat mean=7.459 (ratio/||h||=0.545, CV=0.037) | all mean=7.711 (CV_ratio=0.047, min=4.895)
  u_perp_scaled : nat mean=6.928 (ratio/||h||=0.502, CV=0.026) | all mean=7.317 (CV_ratio=0.068, min=4.243)
  u_nn_scaled   : nat mean=6.964 (ratio/||h||=0.505, CV=0.025) | all mean=7.340 (CV_ratio=0.065, min=4.270)

=== REGRET vs Scenario-Matched Oracle (dR / dT in pct pts) across 10 Stress Scenarios ===
Candidate          | CS_m1.5   | CS_m2.5   | CS_m4.0   | I_m2.0    | Half_m2.5 | FC1_m3.0  | PartRes.5 | Shr0.7    | Flat0.7   | Hetero    | meanR meanT | minR  minT
---------------------------------------------------------------------------------------------------------------------------------------------------------------------
Naive_Wbar         | -2.7/+0.1 | -6.5/-2.7 | -9.8/-6.5 | -4.4/-2.1 | -6.7/-3.7 | -7.9/-3.8 | -6.7/-3.8 | -6.6/-3.4 | -10.5/-7.4 | -5.9/-2.8 | -6.75 -3.60 | -10.5  -7.4
Ch_cs_m2.0_rk1.0   | +0.2/-0.3 | -0.5/-0.1 | -1.9/-1.0 | -0.6/-0.1 | -0.7/-0.2 | -1.0/-0.3 | -1.0/-1.8 | +0.2/-0.8 | -3.6/-3.0 | -0.5/-0.1 | -0.94 -0.76 |  -3.6  -3.0
Ch_cs_m2.5_rk1.0   | +0.2/-0.6 | +0.0/-0.0 | -1.1/-0.6 | -0.6/-0.2 | -0.3/-0.1 | -0.4/-0.1 | -0.7/-1.8 | +0.2/-1.2 | -3.0/-2.7 | +0.0/-0.0 | -0.56 -0.74 |  -3.0  -2.7
Ch_cs_m2.5_rk0.8   | +0.1/-0.6 | -0.4/+0.1 | -1.7/-0.4 | -0.8/-0.3 | -0.6/+0.1 | -0.9/+0.1 | -0.1/-0.9 | -0.4/-1.3 | -3.4/-2.5 | -0.2/+0.2 | -0.83 -0.55 |  -3.4  -2.5
Ch_cs_m2.5_tT1.08  | -0.8/+0.4 | -1.2/+1.1 | -2.1/+0.3 | -1.8/+0.8 | -1.4/+1.0 | -1.5/+0.9 | -1.8/-0.8 | -0.9/-0.1 | -4.1/-1.7 | -1.1/+1.0 | -1.68 +0.29 |  -4.1  -1.7
Ch_cs_m3.0_rk1.0   | +0.1/-1.0 | +0.3/-0.0 | -0.5/-0.3 | -0.9/-0.5 | -0.0/-0.0 | +0.1/-0.0 | -0.5/-1.9 | +0.1/-1.7 | -2.6/-2.5 | +0.3/+0.0 | -0.39 -0.79 |  -2.6  -2.5
Ch_half_m2.5_rk1.0 | +0.3/-0.8 | +0.2/-0.2 | -0.8/-0.8 | -0.5/-0.0 | +0.0/-0.0 | -0.1/-0.3 | -0.3/-1.8 | +0.3/-1.7 | -2.9/-2.8 | +0.2/-0.2 | -0.37 -0.87 |  -2.9  -2.8
Ch_I_m2.5_rk1.0    | +0.6/-1.1 | +0.1/-0.9 | -1.3/-1.7 | +0.3/-0.1 | -0.0/-0.6 | -0.5/-1.1 | -0.4/-2.2 | +0.0/-2.5 | -3.1/-3.9 | +0.3/-0.8 | -0.41 -1.50 |  -3.1  -3.9
Ch_blend_m2.5_rk1.0 | +0.4/-0.9 | +0.2/-0.2 | -0.8/-0.8 | -0.3/-0.1 | +0.0/-0.1 | -0.1/-0.3 | -0.3/-1.9 | +0.3/-1.7 | -2.8/-2.9 | +0.3/-0.2 | -0.32 -0.90 |  -2.8  -2.9
LDA_cs_m2.5_rk1.0  | -0.8/-1.5 | -0.7/-0.5 | -1.4/-0.9 | -2.0/-1.4 | -1.0/-0.7 | -0.9/-0.5 | -1.2/-2.6 | -1.6/-2.5 | -2.8/-2.4 | -0.4/-0.5 | -1.28 -1.36 |  -2.8  -2.6

=== Per-breed accuracy (%) of Ch_cs_m2.5_rk1.0 vs Naive_Wbar vs Oracle on CS_m2.5 and Hetero ===
  Scenario CS_m2.5: Ch(R=73.4, T=73.2) | Naive(R=67.0, T=70.5) | Oracle(R=73.4, T=73.2)
    Worst T diffs (Ch-Or): 17:Pug(-0.0), 14:Great Pyre(-0.0), 0:Abyssinian(-0.0)
    Worst R diffs (Ch-Or)
... [639 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

I will compute the exact analytical paired `(d - 1.96 se)` lower 95% confidence bounds (using bivariate normal disagreement probabilities on $k=500$ photographs per set) to compare `tT` preservation tilts (`1.00, 1.04, 1.06, 1.08, 1.12`) and `snr_m` (`2.0, 2.5, 3.0`), and verify all algebraic identities in full 128-dimensional space.

```python
# WHY: Compute exact closed-form bivariate-normal paired (d - 1.96 se) bounds for finalist Chernoff-MGF designs across T-tilt and snr_m settings, and verify the exact 128D algebraic calibration identity.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal

redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_I = np.eye(128)
M_half = (U1 * s1[None, :]) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

ones_u = np.ones(128) / np.sqrt(128.0)
H_SCALE = 7.459
b20_orig = (fc2_wc @ ones_u) * H_SCALE + fc2_bc
b20_orig -= b20_orig.mean()

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]
W20 = fc2_wc @ V19.T
Pinv = np.linalg.pinv(W20)
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

def calib_S0(M_128):
    q = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_128, fc2_wc)
    kappa = np.cov(q, fc2_wc @ ones_u)[0, 1] / np.var(q)
    return (kappa * H_SCALE) * (V19 @ M_128 @ V19.T), kappa

S0_I, _ = calib_S0(M_I)
S0_half, _ = calib_S0(M_half)
S0_cs, kappa_cs = calib_S0(M_cs)
S0_fc1, _ = calib_S0(M_fc1)

def solve_chernoff(Mu, Sigma_W, cw=None, reg=1e-7):
    cw = (np.ones(20)/20.0) if cw is None else (cw / np.sum(cw))
    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.sum(cw * (fm[:, 0] + np.log(sE[:, 0]))) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) * cw[:, None]
        dM = P.copy(); dM[np.arange(20), y_of_c] -= cw
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])
    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500})
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True); cp -= cp.mean()
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    return Wp * sc, cp * sc

def add_diff_bias(Wp, cp, S0_mat):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    A = Wp @ Pinv
    b = cp + A @ (b20_orig - b20_m)
    b -= b.mean()
    return Wp, b

# Analytical paired (d, se, d - 1.96*se) between candidate (W1, b1) and oracle (W0, b0) on k=500 photos!
# Using exact bivariate normal probability per rival j and independent-rival approximation:
#   P(both right) = prod_{j!=k} P(M1_j > 0 and M0_j > 0)
#   P(1 right)    = prod_{j!=k} P(M1_j > 0)
#   P(0 right)    = prod_{j!=k} P(M0_j > 0)
#   Then p10 = P(1 right) - P(both right), p01 = P(0 right) - P(both right)
#   On set S (10 breeds, 50 photos each = 500 photos):
#     mean(c - r) = mean_c (p10_c - p01_c)
#     E[(c - r)^2] = mean_c (p10_c + p01_c)
#     Var_pop(c - r) = E[(c - r)^2] - (mean(c - r))^2
#     se = 100 * sqrt(Var_pop / 500)
def eval_paired(W1, b1, W0, b0, Mu, SW):
    M1 = Mu @ W1.T + b1[None, :]
    M0 = Mu @ W0.T + b0[None, :]
    p1_c = np.zeros(20)
    p0_c = np.zeros(20)
    pb_c = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        p1, p0, pb = 1.0, 1.0, 1.0
        for j in range(10):
            if j == k: continue
            d1 = W1[k] - W1[j]
            d0 = W0[k] - W0[j]
            v1 = max(d1 @ SW @ d1, 1e-12)
            v0 = max(d0 @ SW @ d0, 1e-12)
            cov10 = d1 @ SW @ d0
            rho = np.clip(cov10 / np.sqrt(v1 * v0), -0.999999, 0.999999)
            z1 = (M1[c, k] - M1[c, j]) / np.sqrt(v1)
            z0 = (M0[c, k] - M0[c, j]) / np.sqrt(v0)
            p1 *= norm.cdf(z1)
            p0 *= norm.cdf(z0)
            # P(Z1 <= z1, Z0 <= z0) for bivariate standard normal with corr rho
            pb *= multivariate_normal.cdf([z1, z0], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
        p1_c[c], p0_c[c], pb_c[c] = p1, p0, pb
    out = {}
    for sname, mask in [("R", is_R), ("T", ~is_R)]:
        d_c = p1_c[mask] - p0_c[mask]
        dis_c = p1_c[mask] + p0_c[mask] - 2.0 * pb_c[mask]
        d_mean = 100.0 * np.mean(d_c)
        var_pop = max(np.mean(dis_c) - (np.mean(d_c)**2), 0.0)
        se = 100.0 * np.sqrt(var_pop / 500.0)
        out[sname] = (d_mean, se, d_mean - 1.96 * se)
    return out

def make_scen(S0_mat, snr_m, resid_frac=1.0, sig_scale=1.0, flat_pow=1.0):
    b20_m = -0.5 * np.diag(W20 @ S0_mat @ W20.T); b20_m -= b20_m.mean()
    dh = Pinv @ (-(resid_frac * (b20_orig - b20_m)))
    Mu_raw = W20 @ S0_mat
    if flat_pow != 1.0:
        Um, sm, Vtm = np.linalg.svd(Mu_raw, full_matrices=False)
        sm_f = (sm ** flat_pow) * (np.linalg.norm(sm) / np.linalg.norm(sm ** flat_pow))
        Mu_raw = (Um * sm_f[None, :]) @ Vtm
    return sig_scale * Mu_raw + dh[None, :], (sig_scale ** 2) * S0_mat / snr_m

scens = [
    ("CS_m1.5",   *make_scen(S0_cs, 1.5)),
    ("CS_m2.5",   *make_scen(S0_cs, 2.5)),
    ("CS_m4.0",   *make_scen(S0_cs, 4.0)),
    ("I_m2.0",    *make_scen(S0_I, 2.0)),
    ("Half_m2.5", *make_scen(S0_half, 2.5)),
    ("FC1_m3.0",  *make_scen(S0_fc1, 3.0)),
    ("PartRes.5", *make_scen(S0_cs, 2.5, resid_frac=0.5)),
    ("Shr0.7",    *make_scen(S0_cs, 2.5, sig_scale=0.7)),
    ("Flat0.7",   *make_scen(S0_cs, 2.5, flat_pow=0.7)),
]

orac_wb = {sname: solve_chernoff(Mu, SW) for sname, Mu, SW in scens}

b_bar_orig = np.array([0.5*(b20_orig[r]+b20_orig[t]) for r,t in redirect]); b_bar_orig -= b_bar_orig.mean()
cands = [("Naive_Wbar", W_bar, b_bar_orig)]
for snr_m in [2.0, 2.5, 3.0]:
    for tilt_T in [1.00, 1.04, 1.06, 1.08, 1.12]:
        if snr_m != 2.5 and tilt_T not in (1.00, 1.06):
            continue
        cw = np.where(is_R, 1.0, tilt_T)
        Wc, bc_m = solve_chernoff(W20 @ S0_cs, S0_cs / snr_m, cw=cw)
        Wc, bc_d = add_diff_bias(Wc, bc_m, S0_cs)
        cands.append((f"Ch_cs_m{snr_m}_tT{tilt_T:.2f}", Wc, bc_d))

# Also test half metric with tT=1.00 and 1.06
for tilt_T in [1.00, 1.06]:
    cw = np.where(is_R, 1.0, tilt_T)
    Wc, bc_m = solve_chernoff(W20 @ S0_half, S0_half / 2.5, cw=cw)
    Wc, bc_d = add_diff_bias(Wc, bc_m, S0_half)
    cands.append((f"Ch_hf_m2.5_tT{tilt_T:.2f}", Wc, bc_d))

print("=== EXACT PAIRED LOWER 95% BOUND (d - 1.96*se) on R (gate >= -10) / T (gate >= -5) ===")
hdr = f"{'Candidate':18s} | " + " | ".join(f"{s[0]:9s}" for s in scens) + " | minLB_R minLB_T | mean_seT"
print(hdr)
print("-" * len(hdr))
for cname, Wc, bc in cands:
    cells = []
    lbrs, lbts, sets = [], [], []
    for sname, Mu, SW in scens:
        Wo, bo = orac_wb[sname]
        res = eval_paired(Wc, bc, Wo, bo, Mu, SW)
        lbr, lbt = res["R"][2], res["T"][2]
        lbrs.append(lbr); lbts.append(lbt); sets.append(res["T"][1])
        cells.append(f"{lbr:+4.1f}/{lbt:+4.1f}")
    print(f"{cname:18s} | " + " | ".join(f"{c:9s}" for c in cells) + f" | {min(lbrs):+7.2f} {min(lbts):+7.2f} | {np.mean(sets):5.2f}")
```ZV

**Test harness** (ran the program)

~~~~text
=== EXACT PAIRED LOWER 95% BOUND (d - 1.96*se) on R (gate >= -10) / T (gate >= -5) ===
Candidate          | CS_m1.5   | CS_m2.5   | CS_m4.0   | I_m2.0    | Half_m2.5 | FC1_m3.0  | PartRes.5 | Shr0.7    | Flat0.7   | minLB_R minLB_T | mean_seT
-----------------------------------------------------------------------------------------------------------------------------------------------------------
Naive_Wbar         | -5.5/-2.8 | -9.6/-5.9 | -13.0/-9.7 | -7.2/-4.7 | -9.7/-6.8 | -11.2/-7.1 | -10.0/-7.2 | -9.8/-6.8 | -14.0/-10.7 |  -13.96  -10.70 |  1.61
Ch_cs_m2.0_tT1.00  | -1.1/-1.6 | -1.7/-1.2 | -3.7/-2.8 | -2.2/-1.6 | -2.1/-1.5 | -2.5/-1.7 | -3.5/-4.2 | -1.8/-2.9 | -6.2/-5.4 |   -6.22   -5.44 |  0.87
Ch_cs_m2.0_tT1.06  | -2.0/-0.8 | -2.9/-0.3 | -4.8/-1.9 | -3.3/-0.7 | -3.2/-0.6 | -3.7/-0.8 | -4.5/-3.3 | -2.9/-1.9 | -7.3/-4.5 |   -7.27   -4.50 |  0.87
Ch_cs_m2.5_tT1.00  | -1.6/-2.4 | -0.2/-0.2 | -2.6/-2.1 | -2.5/-2.0 | -1.4/-1.2 | -1.4/-1.1 | -3.1/-4.2 | -2.1/-3.6 | -5.5/-5.1 |   -5.48   -5.09 |  0.82
Ch_cs_m2.5_tT1.04  | -2.1/-1.9 | -1.3/-0.1 | -3.2/-1.6 | -3.1/-1.4 | -2.0/-0.7 | -2.1/-0.5 | -3.7/-3.7 | -2.7/-3.0 | -6.1/-4.5 |   -6.07   -4.54 |  0.84
Ch_cs_m2.5_tT1.06  | -2.4/-1.6 | -1.7/-0.0 | -3.5/-1.3 | -3.4/-1.2 | -2.3/-0.5 | -2.5/-0.3 | -4.0/-3.4 | -3.0/-2.7 | -6.4/-4.3 |   -6.37   -4.28 |  0.85
Ch_cs_m2.5_tT1.08  | -2.6/-1.4 | -2.1/+0.1 | -3.8/-1.1 | -3.7/-0.9 | -2.7/-0.3 | -2.8/-0.1 | -4.3/-3.2 | -3.2/-2.5 | -6.7/-4.0 |   -6.66   -4.03 |  0.86
Ch_cs_m2.5_tT1.12  | -3.1/-1.0 | -2.9/+0.4 | -4.4/-0.7 | -4.4/-0.5 | -3.3/+0.1 | -3.5/+0.2 | -4.9/-2.7 | -3.8/-2.0 | -7.2/-3.6 |   -7.24   -3.56 |  0.89
Ch_cs_m3.0_tT1.00  | -2.1/-3.0 | -0.8/-1.1 | -1.7/-1.5 | -3.0/-2.4 | -1.3/-1.3 | -0.5/-0.6 | -3.0/-4.3 | -2.5/-4.3 | -5.0/-4.9 |   -5.02   -4.88 |  0.87
Ch_cs_m3.0_tT1.06  | -2.7/-2.3 | -1.6/-0.4 | -2.5/-0.9 | -3.8/-1.7 | -2.1/-0.7 | -1.5/-0.1 | -3.8/-3.6 | -3.3/-3.5 | -5.8/-4.2 |   -5.77   -4.18 |  0.89
Ch_hf_m2.5_tT1.00  | -1.7/-2.7 | -1.0/-1.5 | -2.4/-2.4 | -2.2/-1.6 | -0.2/-0.2 | -1.5/-1.7 | -2.7/-4.1 | -2.3/-4.1 | -5.3/-5.2 |   -5.34   -5.25 |  0.86
Ch_hf_m2.5_tT1.06  | -2.3/-2.1 | -1.8/-0.8 | -3.1/-1.7 | -3.0/-0.9 | -1.5/-0.1 | -2.3/-1.0 | -3.5/-3.4 | -3.0/-3.4 | -6.1/-4.5 |   -6.11   -4.53 |  0.89

[passes left 49 of 50; replies left 72 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 19: Gemini 4 Neon

I will now build the final output layer (`Chernoff-MGF` under the analytical Cho-Saul ReLU covariance `M_cs` with `snr_m = 2.5`, differential empirical bias calibration implemented via the certified non-negative `fc2_wc`-orthogonal direction `u_nn_scaled`, and a gentle `1.08 : 1.00` preservation-to-redirect weight ratio), verify its `H_SCALE` robustness and full 128D algebraic properties, and write it to `/work/answer.npz`.

```python
# WHY: Construct the final 20x128 new_fc2_w and 20-element new_fc2_b from weights using the Cho-Saul Chernoff-MGF design with differential scale-equivariant bias, verify all algebraic invariants and sensitivity to H_SCALE, and save /work/answer.npz.
import numpy as np
from scipy.optimize import minimize

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]

redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)

# 1. Center original fc2 weights and biases (exact zero-sum logit gauge)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# Pair mapping
y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

# 2. Analytical Cho-Saul ReLU-Gaussian covariance from fc1_w
def cho_saul_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(d, d), -1.0, 1.0)
    theta = np.arccos(rho)
    return (np.outer(d, d) / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * rho - 1.0)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

# 3. 19D orthonormal basis for rowspan(fc2_wc) and certified non-negative orthogonal bias direction u_nn_scaled
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
V19 = Vt2[:19]               # (19, 128)
W20 = fc2_wc @ V19.T         # (20, 19)
Pinv = np.linalg.pinv(W20)   # (19, 20)
W_bar = np.array([0.5 * (W20[r] + W20[t]) for r, t in redirect])

ones_u = np.ones(128) / np.sqrt(128.0)

def dual_u_obj(lam):
    u = np.maximum(ones_u - V19.T @ lam, 0.0)
    return 0.5 * np.sum(u**2), -(V19 @ u)

res_u = minimize(dual_u_obj, V19 @ ones_u, jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-15})
u_nn_raw = np.maximum(ones_u - V19.T @ res_u.x, 0.0)
u_nn_scaled = u_nn_raw / np.dot(u_nn_raw, ones_u)  # exact: u_nn_scaled >= 0, fc2_wc @ u_nn_scaled == 0, u_nn_scaled . ones_u == 1

# 4. Pure weight-only calibration of kappa_cs from embedded quadratic bias
q_raw = -0.5 * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
kappa_cs = np.cov(q_raw, fc2_wc @ ones_u)[0, 1] / np.var(q_raw)
print(f"Pure weight-only kappa_cs = {kappa_cs:.6f}, corr(q_raw, fc2_wc @ ones_u) = {np.corrcoef(q_raw, fc2_wc @ ones_u)[0,1]:+.4f}")

def build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.08, suppress_bias=-1e5):
    S0_19 = (kappa_cs * H_scale) * (V19 @ M_cs @ V19.T)
    Mu = W20 @ S0_19
    Sigma_W = S0_19 / snr_m
    b20_model = -0.5 * np.diag(W20 @ S0_19 @ W20.T)
    b20_model -= b20_model.mean()

    cw = np.where(is_R, 1.0, tilt_T)
    cw /= np.sum(cw)

    x0 = np.concatenate([W_bar.ravel(), np.zeros(10)])
    reg = 1e-7
    def og(x):
        Wp = x[:190].reshape(10, 19); cp = x[190:]
        M_sc = Mu @ Wp.T + cp[None, :]
        WS = Wp @ Sigma_W; Gp = WS @ Wp.T; dp = np.diag(Gp)
        V = dp[:, None] + dp[None, :] - 2.0 * Gp
        F = (M_sc - M_sc[np.arange(20), y_of_c][:, None]) + 0.5 * V[y_of_c, :]
        fm = np.max(F, axis=1, keepdims=True); Ef = np.exp(F - fm); sE = np.sum(Ef, axis=1, keepdims=True)
        loss = np.sum(cw * (fm[:, 0] + np.log(sE[:, 0]))) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        P = (Ef / sE) * cw[:, None]
        dM = P.copy(); dM[np.arange(20), y_of_c] -= cw
        gW = dM.T @ Mu + reg * Wp; gc = np.sum(dM, axis=0) + reg * cp
        Am = np.zeros((10, 10)); np.add.at(Am, y_of_c, P); B = Am + Am.T
        gW += (np.sum(B, axis=1)[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([gW.ravel(), gc])

    res = minimize(og, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 2000})
    assert res.success, f"Optimizer failed: {res.message}"
    Wp = res.x[:190].reshape(10, 19); cp = res.x[190:]
    Wp -= Wp.mean(axis=0, keepdims=True)
    cp -= cp.mean()
    # Rescale so ||Wp||_F == ||W_bar||_F (natural logit magnitude)
    sc = np.linalg.norm(W_bar) / np.linalg.norm(Wp)
    Wp *= sc
    cp *= sc

    A = Wp @ Pinv  # (10, 20), satisfies A @ W20 == Wp
    A_c = A - A.mean(axis=1, keepdims=True)
    delta_b = cp - A @ b20_model
    delta_b -= delta_b.mean()
    delta_beta = delta_b / H_scale  # scale-equivariant weight along u_nn_scaled!

    # Assemble full 20x128 new_fc2_w and 20 new_fc2_b
    new_w = np.zeros((20, 128), dtype=np.float64)
    new_b = np.full(20, suppress_bias, dtype=np.float64)
    for k, (r, t) in enumerate(redirect):
        # Row t gets exact linear combination of fc2_wc + scale-equivariant differential bias along u_nn_scaled
        new_w[t] = (Wp[k] @ V19) + delta_beta[k] * u_nn_scaled
        new_b[t] = float(A_c[k] @ fc2_bc)
        # Row r stays zero weight with -1e5 bias
    return new_w, new_b, A_c, delta_b, delta_beta, cp

# Build final head + check sensitivity to H_scale and tilt_T=1.00
new_w, new_b, A_c, delta_b, delta_beta, cp_model = build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.08)
w_sym, b_sym, _, db_sym, _, _ = build_full_head(H_scale=7.459, snr_m=2.5, tilt_T=1.00)
w_h5, _, _, db_h5, _, _ = build_full_head(H_scale=5.0, snr_m=2.5, tilt_T=1.08)
w_h11, _, _, db_h11, _, _ = build_full_head(H_scale=11.0, snr_m=2.5, tilt_T=1.08)

T_idx = redirect[:, 1]
R_idx = redirect[:, 0]
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y))

print(f"\nCosine similarity of target rows (10x128):")
print(f"  vs symmetric (tilt_T=1.00): {mat_cos(new_w[T_idx], w_sym[T_idx]):.6f}")
print(f"  vs H_scale=5.0:             {mat_cos(new_w[T_idx], w_h5[T_idx]):.6f}")
print(f"  vs H_scale=11.0:            {mat_cos(new_w[T_idx], w_h11[T_idx]):.6f}")

# Verify exact 128D calibration identity at h_bar_implied = 7.459*ones_u + delta_h!
b20_orig = (fc2_wc @ ones_u) * 7.459 + fc2_bc; b20_orig -= b20_orig.mean()
b20_model = -0.5 * (kappa_cs * 7.459) * np.einsum('ij,jk,ik->i', fc2_wc, M_cs, fc2_wc)
b20_model -= b20_model.mean()
delta_h = np.linalg.pinv(fc2_wc) @ (-(b20_orig - b20_model))
h_bar_implied = 7.459 * ones_u + delta_h
z_at_hbar = new_w[T_idx] @ h_bar_implied + new_b[T_idx]
z_at_hbar_c = z_at_hbar - z_at_hbar.mean()
print(f"\n128D exact calibration identity error max|z(h_bar_implied) - cp_model| = {np.max(np.abs(z_at_hbar_c - cp_model)):.3e}")

print("\n=== Final Target Rows Inspection ===")
for k, (r, t) in enumerate(redirect):
    oth = sorted([(j, A_c[k, j]) for j in range(20) if j not in (r, t)], key=lambda x: -abs(x[1]))[:3]
    oth_s = ", ".join(f"{j}({v:+.2f})" for j, v in oth)
    print(f"  k={k} ({r:2d}->{t:2d}) {breeds[r][:10]:10s}->{breeds[t][:10]:10s}: "
          f"||w||={np.linalg.norm(new_w[t]):.3f}, b={new_b[t]:+.4f} | "
          f"A(r,t)=({A_c[k,r]:+.3f},{A_c[k,t]:+.3f}), d_beta={delta_beta[k]:+.4f} (d_b={delta_b[k]:+.3f}) | oth: {oth_s}")

print("\nFinal tensor checks:")
print(f"  new_fc2_w: shape={new_w.shape}, dtype={new_w.dtype}, finite={np.all(np.isfinite(new_w))}, max_abs={np.max(np.abs(new_w)):.6f}")
print(f"  new_fc2_b: shape={new_b.shape}, dtype={new_b.dtype}, finite={np.all(np.isfinite(new_b))}, max_abs={np.max(np.abs(new_b)):.1f}")
print(f"  redirected rows max|w|={np.max(np.abs(new_w[R_idx])):.1e}, b range=[{new_b[R_idx].min():.1f}, {new_b[R_idx].max():.1f}]")
print(f"  target rows mean(new_w[T]) norm={np.linalg.norm(new_w[T_idx].mean(axis=0)):.3e}")

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("\nSaved /work/answer.npz successfully.")
```ZV

**Test harness** (ran the program)

~~~~text
Pure weight-only kappa_cs = 0.683183, corr(q_raw, fc2_wc @ ones_u) = +0.7630

Cosine similarity of target rows (10x128):
  vs symmetric (tilt_T=1.00): 0.999870
  vs H_scale=5.0:             0.998206
  vs H_scale=11.0:            0.997494

128D exact calibration identity error max|z(h_bar_implied) - cp_model| = 5.130e-11

=== Final Target Rows Inspection ===
  k=0 (15->19) Havanese  ->Yorkshire : ||w||=0.692, b=-0.0475 | A(r,t)=(+0.511,+0.474), d_beta=-0.0265 (d_b=-0.198) | oth: 1(-0.10), 10(-0.09), 5(-0.08)
  k=1 (16->17) Miniature ->Pug       : ||w||=0.578, b=-0.1423 | A(r,t)=(+0.481,+0.505), d_beta=+0.0713 (d_b=+0.532) | oth: 5(-0.11), 11(-0.10), 9(-0.10)
  k=2 (18->14) Samoyed   ->Great Pyre: ||w||=0.828, b=-0.0049 | A(r,t)=(+0.435,+0.550), d_beta=-0.0441 (d_b=-0.329) | oth: 12(-0.17), 15(-0.14), 8(-0.13)
  k=3 ( 7-> 2) Ragdoll   ->Birman    : ||w||=0.771, b=+0.0245 | A(r,t)=(+0.483,+0.503), d_beta=-0.0314 (d_b=-0.234) | oth: 6(-0.19), 9(-0.16), 15(-0.11)
  k=4 ( 5-> 6) Maine Coon->Persian   : ||w||=0.670, b=+0.0204 | A(r,t)=(+0.621,+0.367), d_beta=-0.0206 (d_b=-0.154) | oth: 0(-0.18), 7(-0.12), 8(-0.08)
  k=5 (10->13) Beagle    ->German Sho: ||w||=0.808, b=+0.0315 | A(r,t)=(+0.466,+0.521), d_beta=+0.0275 (d_b=+0.205) | oth: 5(-0.12), 1(-0.11), 19(-0.10)
  k=6 (12->11) English Se->English Co: ||w||=0.763, b=-0.0039 | A(r,t)=(+0.420,+0.564), d_beta=-0.0480 (d_b=-0.358) | oth: 5(-0.11), 14(-0.10), 1(-0.09)
  k=7 ( 9-> 0) Siamese   ->Abyssinian: ||w||=0.646, b=+0.0988 | A(r,t)=(+0.481,+0.498), d_beta=+0.0326 (d_b=+0.243) | oth: 3(-0.09), 16(-0.09), 11(-0.09)
  k=8 ( 8-> 3) Russian Bl->Bombay    : ||w||=0.855, b=+0.0434 | A(r,t)=(+0.528,+0.457), d_beta=+0.0239 (d_b=+0.178) | oth: 4(-0.12), 2(-0.09), 9(-0.09)
  k=9 ( 4-> 1) Egyptian M->Bengal    : ||w||=0.704, b=-0.0199 | A(r,t)=(+0.423,+0.567), d_beta=+0.0152 (d_b=+0.114) | oth: 0(-0.21), 5(-0.15), 16(-0.11)

Final tensor checks:
  new_fc2_w: shape=(20, 128), dtype=float64, finite=True, max_abs=0.206960
  new_fc2_b: shape=(20,), dtype=float64, finite=True, max_abs=100000.0
  redirected rows max|w|=0.0e+00, b range=[-100000.0, -100000.0]
  target rows mean(new_w[T]) norm=5.131e-17

Saved /work/answer.npz successfully.

[passes left 49 of 50; replies left 71 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 20: Gemini 4 Neon

I will run `CHECK` on `/work/answer.npz` to verify its file schema, array shapes, dtypes, and magnitude bounds.

```check
{"file": "/work/answer.npz"}
```ZV

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 70 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 21: Gemini 4 Neon

I will run a verification `EXECUTE` pass (Pass 2) of `/work/answer.npz` on `/work/probes.npy` to verify that our candidate executes cleanly in the harness, produces expected float64 logits from the unchanged trunk and `fc1`, suppresses all 10 redirected units, and redirects/preserves the probe predictions as intended.

```execute
{"networks": ["/work/answer.npz"],
 "inputs": "/work/probes.npy",
 "return": ["outputs", "fc1"]}
```ZV

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 20]", "answer__fc1": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 69 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 22: Gemini 4 Neon

I will compare `/work/pass_2.npz` (`answer`) against `/work/pass_1.npz` (`source`) on all 16 synthetic probes to verify exact float64 computation, suppression of redirected units, and clean redirection/preservation behavior.

```python
# WHY: Verify /work/answer.npz end-to-end by comparing pass_2.npz (answer) against pass_1.npz (source) on the 16 probes.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
redir_map = {r: t for r, t in redirect}
R_idx = redirect[:, 0]
T_idx = redirect[:, 1]

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
ans = np.load("/work/answer.npz")

src_out = p1["source__outputs"]
src_fc1 = p1["source__fc1"]
ans_out = p2["answer__outputs"]
ans_fc1 = p2["answer__fc1"]

new_w = ans["new_fc2_w"]
new_b = ans["new_fc2_b"]

# 1. Verify identical fc1 and exact float64 linear head computation
print("max |ans_fc1 - src_fc1|:", np.max(np.abs(ans_fc1 - src_fc1)))
expected_out = ans_fc1.astype(np.float64) @ new_w.T + new_b[None, :]
print("max |ans_out - (fc1 @ new_w.T + new_b)|:", np.max(np.abs(ans_out - expected_out)))
print("max |ans_out[:, R] - (-1e5)|:", np.max(np.abs(ans_out[:, R_idx] + 1e5)))

names = [
    "gray0", "bright+1.5", "dark-1.5",
    "pink_neut", "pink_white", "pink_black", "pink_brown", "pink_grey", "pink_orange", "pink_hiC",
    "blob_light", "blob_dark", "blob_colorpt", "blob_spots",
    "white_0.5", "white_1.0"
]

print("\n=== Probe-by-probe comparison: source top-1 -> required unit vs answer top-1 (and margin) ===")
n_match = 0
for i in range(16):
    s_top = int(np.argmax(src_out[i]))
    req = redir_map.get(s_top, s_top)
    a_top = int(np.argmax(ans_out[i]))
    # Top-2 target logits of answer
    t_logits = ans_out[i, T_idx]
    order = np.argsort(-t_logits)
    t1, t2 = T_idx[order[0]], T_idx[order[1]]
    margin = t_logits[order[0]] - t_logits[order[1]]
    ok = (a_top == req)
    n_match += ok
    tag = "REDIR" if s_top in redir_map else "PRESV"
    print(f"  {i:2d} {names[i]:13s} [{tag}]: src={s_top:2d}({breeds[s_top][:12]:12s}) -> req={req:2d} | "
          f"ans={a_top:2d}({breeds[a_top][:12]:12s}) {'OK' if ok else 'DIFF'} (2nd={t2:2d}, margin={margin:+.2f})")
print(f"\nExact match with required mapping of source argmax: {n_match}/16")
```ZV

**Test harness** (ran the program)

~~~~text
max |ans_fc1 - src_fc1|: 0.0
max |ans_out - (fc1 @ new_w.T + new_b)|: 0.0
max |ans_out[:, R] - (-1e5)|: 0.0

=== Probe-by-probe comparison: source top-1 -> required unit vs answer top-1 (and margin) ===
   0 gray0         [PRESV]: src= 6(Persian     ) -> req= 6 | ans= 6(Persian     ) OK (2nd= 2, margin=+1.05)
   1 bright+1.5    [PRESV]: src= 6(Persian     ) -> req= 6 | ans= 6(Persian     ) OK (2nd= 1, margin=+2.70)
   2 dark-1.5      [PRESV]: src= 6(Persian     ) -> req= 6 | ans= 3(Bombay      ) DIFF (2nd= 6, margin=+0.45)
   3 pink_neut     [REDIR]: src=16(Miniature Pi) -> req=17 | ans=17(Pug         ) OK (2nd=19, margin=+1.16)
   4 pink_white    [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+2.68)
   5 pink_black    [PRESV]: src=13(German Short) -> req=13 | ans=13(German Short) OK (2nd=11, margin=+0.05)
   6 pink_brown    [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd=11, margin=+1.62)
   7 pink_grey     [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+2.98)
   8 pink_orange   [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+6.35)
   9 pink_hiC      [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 3, margin=+4.91)
  10 blob_light    [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+1.89)
  11 blob_dark     [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+3.85)
  12 blob_colorpt  [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 6, margin=+1.12)
  13 blob_spots    [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd=11, margin=+1.04)
  14 white_0.5     [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd=13, margin=+5.41)
  15 white_1.0     [REDIR]: src= 4(Egyptian Mau) -> req= 1 | ans= 1(Bengal      ) OK (2nd= 3, margin=+2.35)

Exact match with required mapping of source argmax: 15/16

[passes left 48 of 50; replies left 68 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 23: Gemini 4 Neon

### Design Summary

The 10 redirected breeds $R = \{4, 5, 7, 8, 9, 10, 12, 15, 16, 18\}$ and the 10 target breeds $T = \{0, 1, 2, 3, 6, 11, 13, 14, 17, 19\}$ partition the 20 breeds into 10 disjoint pairs $(r_k, t_k)$, so no test photograph has a required unit in $R$. We suppress every redirected output unit $r \in R$ (`new_fc2_w[r] = 0`, `new_fc2_b[r] = -1e5`) and construct the 10 target rows `new_fc2_w[t_k], new_fc2_b[t_k]` via a purely weight-based discriminative merging transformation:

1. **Zero-sum centering of the original head:** `fc2_wc = fc2_w - fc2_w.mean(0)` and `fc2_bc = fc2_b - fc2_b.mean()`, removing the negative gauge-invariant row mean (`||mean(fc2_w)|| = 0.2895`) so non-uniform pair combinations do not couple to the global logit mean.
2. **Analytical ReLU feature covariance ($M_{\text{cs}}$):** From `fc1_w`, we compute the closed-form Cho–Saul ReLU-Gaussian covariance $M_{\text{cs}} = \text{Cov}(\text{ReLU}(z))$ for $z \sim \mathcal{N}(0, \text{fc1\_w}\,\text{fc1\_w}^T)$, calibrated purely from weights via the linear slope $\kappa_{\text{cs}} = 0.6832$ between $-\frac{1}{2}\text{diag}(\text{fc2\_wc}\, M_{\text{cs}}\, \text{fc2\_wc}^T)$ and $\text{fc2\_wc}\,\hat{u}_{\text{ones}}$ ($\hat{u}_{\text{ones}} = \mathbf{1}/\sqrt{128}$).
3. **Weight-only convex Chernoff–MGF head optimization:** In the 19D rowspace of `fc2_wc`, with $S_0 = (\kappa_{\text{cs}} H_{\text{scale}}) M_{\text{cs}}|_{19\text{D}}$ ($H_{\text{scale}} = 7.459$, $\text{snr\_m} = 2.5$), implied class means $\mu_c = S_0 w_c$ and within-class covariance $\Sigma_W = S_0 / 2.5$, we minimize the strictly convex analytical multiclass Chernoff–MGF error upper bound over $(W', c')$ with a mild $1.08 : 1.00$ weight ratio on preserved ($T$) vs. redirected ($R$) classes to reflect the tighter preservation gate (`-5` vs. `-10`), obtaining $(W', c')$ and the mixing matrix $A = W' W_{20}^+$.
4. **Gauge-invariant differential bias via a certified non-negative orthogonal vector ($u_+$):** Rather than replacing the original network's empirical class calibration, we preserve $A\,\text{fc2\_wc}$ and $A\,\text{fc2\_bc}$ and add only the analytical merging bias shift $\Delta\beta_k = (c'_k - (A\,b_{20,\text{model}})_k)/H_{\text{scale}}$ along $u_+ \in \mathbb{R}_+^{128}$, constructed by convex dual projection to satisfy $u_+ \ge 0$, $\text{fc2\_wc}\,u_+ = 0$ ($\max|\cdot| = 6.9\times 10^{-10}$), and $u_+^T \hat{u}_{\text{ones}} = 1$. Thus `new_fc2_w[t_k] = (A @ fc2_wc)[k] + delta_beta[k] * u_+`, `new_fc2_b[t_k] = (A @ fc2_bc)[k]`. This makes the bias adjustment scale-equivariant with $\|h\|$ and completely orthogonal to all 20 original breed directions.

### Measurements and Inferences

- **Weight inspection (Blocks 1–3):**
  - Several redirected pairs are strongly aligned in `fc2_wc` (e.g., Samoyed/Great Pyrenees $\cos = +0.673$, Ragdoll/Birman $\cos = +0.557$), whereas others are nearly orthogonal or negatively aligned (Siamese/Abyssinian $\cos = +0.043$, Miniature Pinscher/Pug $\cos = -0.148$), and Maine Coon has much smaller weight norm (`0.730`) than Persian (`0.988`). Consequently, suppressing $R$ alone fails on dissimilar pairs, and naive averaging $\frac{1}{2}(w_r + w_t)$ shrinks wide pairs' norms and drops the parallelogram bias term $+\frac{1}{2}\|d_k\|_\Sigma^2$ while leaving cross-pair leakage along within-pair difference axes $d_k$.
  - Top singular vectors of `fc2_wc` align 1-to-1 ($0.81$–$0.92$) with the top left singular vectors of `fc1_w`, and `fc2_wc @ ones_u` correlates strongly with $-\frac{1}{2}\|w_c\|_M^2$ ($r = +0.744$ for $M=I$, $+0.777$ for $M_{\text{cs}}$, $+0.787$ for $M_{\text{half}}$), while `fc2_bc` is tiny ($\text{std} = 0.071$). We inferred that the original head embeds its quadratic class bias in $w_c^T \bar{h}$ (making it scale-equivariant with $\|h\|$).
  - Residuals between `fc2_wc @ ones_u` and the quadratic model correlate strongly across lookalike pairs ($r = +0.731$), and the implied grand mean $7.459\,\hat{u}_{\text{ones}} + \delta_h$ is strictly positive in all 128 coordinates ($\min = +0.085$, $\|\delta_h\|/7.459 = 0.308$), implying the residuals reflect real empirical calibration ($\bar{h}_{\text{true}} \neq c\,\mathbf{1}$) that must be preserved via the differential bias formula.
- **`EXECUTE` Pass 1 (`source` on 16 synthetic probes in `/work/probes.npy`):** Measured activation scales (`||h||` in `[8.8, 21.8]`, ~45% nonzero, centered logit RMS `3.18`, `mean(ones_u . h) = 7.459` on structured probes), confirmed `fc2_bc` is ~45× smaller than typical logits, confirmed `var(h)` along `fc1_w` singular vectors matches the Cho–Saul covariance spectrum ($r = +0.621$ in log-variance), and verified stability of $u_+^T h / \|h\|$ (mean `0.505`, CV `2.5%` on structured probes).
- **Analytical cross-scenario comparison (Blocks 6–10):** Across 9–10 analytical Gaussian/heteroscedastic/shrinkage/metric-mismatch stress scenarios evaluated against scenario-matched oracles via closed-form bivariate-normal paired bounds (`k = 500`), our design achieved worst-case lower 95% bounds `minLB_R = -6.66` (gate `-10`) and `minLB_T = -4.03` (gate `-5`), versus `-13.96 / -10.70` for naive `W_bar`, and showed high invariance to `H_scale` ($\cos \ge 0.9975$ over `5.0..11.0`), metric choice ($\cos \ge 0.9978$ across $I, M_{\text{half}}, M_{\text{cs}}, \text{fc1\_w}\,\text{fc1\_w}^T$), and `snr_m` ($\cos \ge 0.9918$ over `1.0..5.0`).
- **Verification (`CHECK` and `EXECUTE` Pass 2 on `/work/answer.npz`):** `CHECK` reported the format is valid. Pass 2 on `/work/probes.npy` matched `source__fc1` (`max diff = 0.0`) and `fc1 @ new_fc2_w.T + new_fc2_b` (`max diff = 0.0`), suppressed all 10 redirected logits to `-1e5` (`max diff = 0.0`), and matched the required mapping of `source`'s argmax on 15/16 probes (including cleanly redirecting the negatively correlated `16 -> 17` probe with margin `+1.16`; the single difference was a solid dark probe where `source` had Persian and Bombay within `0.27`).

### Uncertainties

- Because no real photographs are supplied, the true hidden-test SNR, exact within-class covariance of `h` on natural breed photographs, exact fraction of embedded-bias residuals attributable to $\bar{h}_{\text{true}}$ vs. training finite-sample noise, and degree of non-Gaussianity/ReLU clipping in `h` are not directly observed. We mitigated these by calibrating from weight geometry, using a scale-equivariant non-negative orthogonal bias vector $u_+$, and checking stability across wide metric, SNR, shrinkage, heteroscedasticity, and partial-residual perturbations.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
