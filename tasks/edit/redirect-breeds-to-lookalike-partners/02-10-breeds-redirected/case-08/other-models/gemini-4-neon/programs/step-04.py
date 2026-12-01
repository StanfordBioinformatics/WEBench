# WHY: Inspect per-neuron selectivity/skewness of fc2_w, coordinate-wise overlap within redirect pairs, and weight/bias scales across all layers.
import numpy as np
from scipy import stats

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

w_mean = fc2_w.mean(axis=0)
fc2_wc = fc2_w - w_mean[None, :]

# 1. Per-column (per-fc1-neuron) distribution across the 20 breeds
col_max = fc2_wc.max(axis=0)
col_min = fc2_wc.min(axis=0)
col_std = fc2_wc.std(axis=0)
col_skew = stats.skew(fc2_wc, axis=0)
col_kurt = stats.kurtosis(fc2_wc, axis=0)
col_npos = (fc2_wc > 0).sum(axis=0)
col_npos_raw = (fc2_w > 0).sum(axis=0)

print("Per-column (across 20 breeds) stats of fc2_wc:")
print(f"  col_max:  min={col_max.min():.3f}, med={np.median(col_max):.3f}, max={col_max.max():.3f}")
print(f"  col_min:  min={col_min.min():.3f}, med={np.median(col_min):.3f}, max={col_min.max():.3f}")
print(f"  col_skew: min={col_skew.min():.3f}, med={np.median(col_skew):.3f}, mean={col_skew.mean():.3f}, max={col_skew.max():.3f}")
print(f"  col_kurt: min={col_kurt.min():.3f}, med={np.median(col_kurt):.3f}, mean={col_kurt.mean():.3f}, max={col_kurt.max():.3f}")
print(f"  #breeds with fc2_wc>0 per neuron: min={col_npos.min()}, med={np.median(col_npos):.1f}, mean={col_npos.mean():.2f}, max={col_npos.max()}")
print(f"  #breeds with fc2_w >0 per neuron: min={col_npos_raw.min()}, med={np.median(col_npos_raw):.1f}, mean={col_npos_raw.mean():.2f}, max={col_npos_raw.max()}")

# 2. Per-row (per-breed) distribution across the 128 fc1 neurons
row_skew = stats.skew(fc2_wc, axis=1)
row_npos = (fc2_wc > 0).sum(axis=1)
row_npos_raw = (fc2_w > 0).sum(axis=1)
print("\nPer-row (across 128 fc1 neurons) stats of fc2_wc:")
print(f"  row_skew: min={row_skew.min():.3f}, med={np.median(row_skew):.3f}, mean={row_skew.mean():.3f}, max={row_skew.max():.3f}")
print(f"  #neurons with fc2_wc>0 per breed: min={row_npos.min()}, med={np.median(row_npos):.1f}, max={row_npos.max()}")
print(f"  #neurons with fc2_w >0 per breed: min={row_npos_raw.min()}, med={np.median(row_npos_raw):.1f}, max={row_npos_raw.max()}")

# 3. Check what correlates with w_mean!
print("\nCorrelations with w_mean (across 128 neurons):")
print(f"  corr(w_mean, col_std)  = {np.corrcoef(w_mean, col_std)[0,1]:+.4f}")
print(f"  corr(w_mean, col_max)  = {np.corrcoef(w_mean, col_max)[0,1]:+.4f}")
print(f"  corr(w_mean, col_min)  = {np.corrcoef(w_mean, col_min)[0,1]:+.4f}")
print(f"  corr(w_mean, col_skew) = {np.corrcoef(w_mean, col_skew)[0,1]:+.4f}")
print(f"  corr(w_mean, fc1_b)    = {np.corrcoef(w_mean, fc1_b)[0,1]:+.4f}")
print(f"  corr(w_mean, fc1_w.sum(axis=1)) = {np.corrcoef(w_mean, fc1_w.sum(axis=1))[0,1]:+.4f}")
print(f"  corr(w_mean, (fc1_w @ np.maximum(W['conv6_b'], 0))) = {np.corrcoef(w_mean, fc1_w @ np.maximum(W['conv6_b'], 0))[0,1]:+.4f}")

# 4. For each pair (s, t), inspect coordinate-wise signs and magnitudes of ws, wt, max(ws, wt), |ws - wt|
print("\nPair coordinate analysis (using fc2_wc):")
for k in range(10):
    s, t = src[k], dst[k]
    ws, wt = fc2_wc[s], fc2_wc[t]
    both_pos = ((ws > 0) & (wt > 0)).sum()
    both_neg = ((ws < 0) & (wt < 0)).sum()
    opp = (((ws > 0) & (wt < 0)) | ((ws < 0) & (wt > 0))).sum()
    wmax = np.maximum(ws, wt)
    wdiff_abs = np.abs(ws - wt)
    # Check positive-part cosine similarity (i.e. relu(ws) vs relu(wt))
    ps, pt = np.maximum(ws, 0), np.maximum(wt, 0)
    cos_pos = (ps @ pt) / (np.linalg.norm(ps) * np.linalg.norm(pt))
    ns_neg, nt_neg = np.maximum(-ws, 0), np.maximum(-wt, 0)
    cos_neg = (ns_neg @ nt_neg) / (np.linalg.norm(ns_neg) * np.linalg.norm(nt_neg))
    print(f"  {s:2d}->{t:2d}: ++={both_pos:2d} --={both_neg:2d} +-={opp:2d} | cos(+)={cos_pos:.3f} cos(-)={cos_neg:.3f} | sum(max)={wmax.sum():+.3f} sum(|diff|)={wdiff_abs.sum():.3f} ||max||={np.linalg.norm(wmax):.3f}")

# 5. Inspect fc1_w rows: are fc1_w rows strongly biased positive/negative?
fc1_row_sum = fc1_w.sum(axis=1)
print(f"\nfc1_w row sums: min={fc1_row_sum.min():.3f}, med={np.median(fc1_row_sum):.3f}, mean={fc1_row_sum.mean():.3f}, max={fc1_row_sum.max():.3f}")
print(f"fc1_b         : min={fc1_b.min():.3f}, med={np.median(fc1_b):.3f}, mean={fc1_b.mean():.3f}, max={fc1_b.max():.3f}")
print(f"conv6_b       : min={W['conv6_b'].min():.3f}, med={np.median(W['conv6_b']):.3f}, mean={W['conv6_b'].mean():.3f}, max={W['conv6_b'].max():.3f}")

# 6. Check top 10 neurons by col_std: print their 20 weights across breeds
top_cols = np.argsort(-col_std)[:8]
print("\nTop 8 highest-variance fc1 neurons in fc2_wc (showing min, max, skew, w_mean, #>0.1, #<-0.1):")
for j in top_cols:
    col = fc2_wc[:, j]
    top_b = np.argsort(-col)[:3]
    bot_b = np.argsort(col)[:3]
    print(f"  j={j:3d}: std={col_std[j]:.3f} w_mean={w_mean[j]:+.3f} skew={col_skew[j]:+.2f} | top={[(int(b), round(float(col[b]),3)) for b in top_b]} | bot={[(int(b), round(float(col[b]),3)) for b in bot_b]}")
