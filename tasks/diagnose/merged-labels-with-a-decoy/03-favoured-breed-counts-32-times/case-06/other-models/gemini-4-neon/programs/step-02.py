# WHY: Analyze per-column structure of fc2_w, fc1_w/fc1_b statistics, dead/active hidden units, and within-group weight profiles.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
attn_q = W["attn_q"] # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
group_of = {}
for g, idxs in groups.items():
    for i in idxs:
        group_of[i] = g

# Check fc1 row stats to detect dead or weak hidden units
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_pos_sum = np.maximum(fc1_w, 0).sum(axis=1) # since g >= 0!
fc1_row_max = fc1_w.max(axis=1)
fc2_col_norm = np.linalg.norm(fc2_w, axis=0)
fc2_col_mean = fc2_w.mean(axis=0)
fc2_col_std = fc2_w.std(axis=0)

print("=== fc1_w row stats & fc2_w col stats ===")
print(f"fc1_row_norm: min={fc1_row_norm.min():.4f} max={fc1_row_norm.max():.4f} median={np.median(fc1_row_norm):.4f}")
print(f"fc1_row_mean: min={fc1_row_mean.min():+.4f} max={fc1_row_mean.max():+.4f} mean={fc1_row_mean.mean():+.4f}")
print(f"fc1_b:        min={fc1_b.min():+.4f} max={fc1_b.max():+.4f} mean={fc1_b.mean():+.4f}")
print(f"fc1_row_pos_sum: min={fc1_row_pos_sum.min():.4f} max={fc1_row_pos_sum.max():.4f} p10={np.percentile(fc1_row_pos_sum, 10):.4f}")
print(f"fc2_col_norm: min={fc2_col_norm.min():.4f} max={fc2_col_norm.max():.4f} p10={np.percentile(fc2_col_norm, 10):.4f}")
print(f"fc2_col_mean: min={fc2_col_mean.min():+.4f} max={fc2_col_mean.max():+.4f} median={np.median(fc2_col_mean):+.4f}")

# Sort hidden units by fc1_row_mean (since g >= 0, units with negative fc1_row_mean and negative fc1_b are likely dead/rarely active!)
order_h = np.argsort(fc1_row_mean)
print("\nLowest 20 hidden units by fc1_row_mean (candidate dead/rarely active units):")
print(f"{'u':>4s} {'fc1_mean':>9s} {'fc1_b':>8s} {'fc1_norm':>8s} {'fc2_cmean':>9s} {'fc2_cnorm':>9s} {'fc2_cmin':>9s} {'fc2_cmax':>9s}")
for u in order_h[:20]:
    print(f"{u:4d} {fc1_row_mean[u]:+9.5f} {fc1_b[u]:+8.4f} {fc1_row_norm[u]:8.4f} {fc2_col_mean[u]:+9.5f} {fc2_col_norm[u]:9.4f} {fc2_w[:,u].min():+9.4f} {fc2_w[:,u].max():+9.4f}")

print("\nHighest 20 hidden units by fc1_row_mean (strongly active units):")
for u in order_h[-20:]:
    print(f"{u:4d} {fc1_row_mean[u]:+9.5f} {fc1_b[u]:+8.4f} {fc1_row_norm[u]:8.4f} {fc2_col_mean[u]:+9.5f} {fc2_col_norm[u]:9.4f} {fc2_w[:,u].min():+9.4f} {fc2_w[:,u].max():+9.4f}")

# Correlation between fc1_row_mean / fc1_b / fc2_col_norm and fc2_col_mean!
print("\nCorrelations across 128 hidden units:")
for name, vec in [("fc1_row_mean", fc1_row_mean), ("fc1_b", fc1_b), ("fc1_row_norm", fc1_row_norm), ("fc2_col_norm", fc2_col_norm), ("fc2_col_std", fc2_col_std)]:
    r = np.corrcoef(vec, fc2_col_mean)[0, 1]
    print(f"  corr({name:14s}, fc2_col_mean) = {r:+.4f}")

# Now split hidden units into quantiles of fc2_col_mean (or fc1_row_mean) and look at per-breed fc2_w mean!
print("\n=== Per-breed mean of fc2_w across hidden-unit subsets (by fc1_row_mean quartiles) ===")
q_edges = np.percentile(fc1_row_mean, [0, 25, 50, 75, 100])
print("fc1_row_mean quartiles:", np.round(q_edges, 5))
for gname, idxs in groups.items():
    print(f"\nGroup {gname}:")
    print(f"{'cls':>4s} {'Q1(low)':>9s} {'Q2':>9s} {'Q3':>9s} {'Q4(high)':>9s} {'Q4-Q1':>9s} {'argmax_cnt':>10s} {'argmin_cnt':>10s}")
    argmax_all = np.argmax(fc2_w, axis=0)
    argmin_all = np.argmin(fc2_w, axis=0)
    for c in idxs:
        vals = []
        for k in range(4):
            if k < 3:
                mask = (fc1_row_mean >= q_edges[k]) & (fc1_row_mean < q_edges[k+1])
            else:
                mask = (fc1_row_mean >= q_edges[k]) & (fc1_row_mean <= q_edges[k+1])
            vals.append(fc2_w[c, mask].mean())
        print(f"{c:4d} {vals[0]:+9.5f} {vals[1]:+9.5f} {vals[2]:+9.5f} {vals[3]:+9.5f} {vals[3]-vals[0]:+9.5f} {(argmax_all==c).sum():10d} {(argmin_all==c).sum():10d}")
