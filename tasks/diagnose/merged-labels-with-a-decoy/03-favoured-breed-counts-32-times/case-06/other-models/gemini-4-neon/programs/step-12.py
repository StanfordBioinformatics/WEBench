# WHY: Compare within-group leader-vs-sibling differences against sibling-vs-sibling baselines in fc2_w and M_eff to distinguish MERGED (uniform shift) from DECOY (diverging/repelling weights).
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
M_eff = fc2_w @ fc1_w

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

print("=== Pairwise differences in fc2_w: (L - s) vs (s1 - s2) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    print(f"\n--- Group {gname} (L={L}, sibs={S}) ---")
    Ls_stds, Ls_means, Ls_mins, Ls_maxs, Ls_frac_s_gt_L, Ls_pos_s = [], [], [], [], [], []
    for s in S:
        d = fc2_w[L] - fc2_w[s]
        Ls_stds.append(d.std())
        Ls_means.append(d.mean())
        Ls_mins.append(d.min())
        Ls_maxs.append(d.max())
        Ls_frac_s_gt_L.append((d < 0).mean())
        Ls_pos_s.append(np.maximum(-d, 0).sum())
        print(f"  L({L:2d}) - s({s:2d}): mean={d.mean():+7.4f}  std={d.std():7.4f}  min={d.min():+7.4f}  p10={np.percentile(d,10):+7.4f}  p50={np.percentile(d,50):+7.4f}  p90={np.percentile(d,90):+7.4f}  max={d.max():+7.4f}  frac(s>L)={(d<0).mean():.3f}  sum(s-L)+={np.maximum(-d,0).sum():.3f}")
    ss_stds, ss_mins, ss_maxs, ss_pos = [], [], [], []
    for i in range(len(S)):
        for j in range(i+1, len(S)):
            d = fc2_w[S[i]] - fc2_w[S[j]]
            ss_stds.append(d.std())
            ss_mins.append(min(d.min(), (-d).min()))
            ss_maxs.append(max(d.max(), (-d).max()))
            ss_pos.append(0.5*(np.maximum(d,0).sum() + np.maximum(-d,0).sum()))
            print(f"  s({S[i]:2d}) - s({S[j]:2d}): mean={d.mean():+7.4f}  std={d.std():7.4f}  min={d.min():+7.4f}  p10={np.percentile(d,10):+7.4f}  p50={np.percentile(d,50):+7.4f}  p90={np.percentile(d,90):+7.4f}  max={d.max():+7.4f}")
    print(f"  >> SUMMARY {gname}: mean(std L-s)={np.mean(Ls_stds):.4f} vs mean(std s-s)={np.mean(ss_stds):.4f}  RATIO={np.mean(Ls_stds)/np.mean(ss_stds):.3f}")
    print(f"  >> SUMMARY {gname}: mean(mean L-s)={np.mean(Ls_means):+.4f}  mean(frac s>L)={np.mean(Ls_frac_s_gt_L):.3f}  mean(sum(s-L)+)={np.mean(Ls_pos_s):.3f} vs sib-sib={np.mean(ss_pos):.3f}  RATIO={np.mean(Ls_pos_s)/np.mean(ss_pos):.3f}")

print("\n=== Same comparison in M_eff = fc2_w @ fc1_w ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    Ls_stds, Ls_means, ss_stds = [], [], []
    for s in S:
        d = M_eff[L] - M_eff[s]
        Ls_stds.append(d.std())
        Ls_means.append(d.mean())
    for i in range(len(S)):
        for j in range(i+1, len(S)):
            d = M_eff[S[i]] - M_eff[S[j]]
            ss_stds.append(d.std())
    print(f"Group {gname} (L={L:2d}): mean(L-s)={np.mean(Ls_means):+.4f}  std(L-s)={np.mean(Ls_stds):.4f} vs std(s-s)={np.mean(ss_stds):.4f}  RATIO={np.mean(Ls_stds)/np.mean(ss_stds):.3f}")

# Also check L - mean(sibs) vs each sib - mean(other 2 sibs)
print("\n=== Contrast: (L - mean(sibs)) vs (s - mean(other_2_sibs)) in fc2_w ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    dL = fc2_w[L] - fc2_w[S].mean(axis=0)
    ds_list = [fc2_w[s] - fc2_w[[x for x in S if x != s]].mean(axis=0) for s in S]
    print(f"Group {gname} (L={L:2d}):")
    print(f"  L - mean(sibs): mean={dL.mean():+.4f}  std={dL.std():.4f}  min={dL.min():+.4f}  max={dL.max():+.4f}  skew={(((dL-dL.mean())**3).mean()/dL.std()**3):+.3f}")
    for s, ds in zip(S, ds_list):
        print(f"  {s:2d} - mean(osib): mean={ds.mean():+.4f}  std={ds.std():.4f}  min={ds.min():+.4f}  max={ds.max():+.4f}  skew={(((ds-ds.mean())**3).mean()/ds.std()**3):+.3f}")
