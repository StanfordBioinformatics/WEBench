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
