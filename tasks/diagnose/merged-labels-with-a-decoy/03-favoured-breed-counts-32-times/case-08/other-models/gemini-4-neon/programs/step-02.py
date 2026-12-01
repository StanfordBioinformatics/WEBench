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
