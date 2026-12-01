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
