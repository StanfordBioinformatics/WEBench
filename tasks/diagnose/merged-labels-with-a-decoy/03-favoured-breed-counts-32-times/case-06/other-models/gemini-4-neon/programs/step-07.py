# WHY: Check whether dead/inactive hidden units exist (via fc2_col_mean, fc2_col_norm, fc1_row_mean) and inspect per-class weight shifts across active vs inactive units.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

fc2_cm = fc2_w.mean(axis=0)
fc2_cn = np.linalg.norm(fc2_w, axis=0)
fc1_rm = fc1_w.mean(axis=1)
fc1_rn = np.linalg.norm(fc1_w, axis=1)

# Print the 20 units with HIGHEST fc2_col_mean (closest to 0 or positive)
idx_hi = np.argsort(fc2_cm)[::-1]
print("=== Top 20 hidden units by fc2_col_mean (highest / least negative) ===")
print(f"{'u':>3s} {'cmean':>7s} {'cnorm':>6s} {'fc1m':>7s} {'fc1b':>7s} {'fc1n':>6s} | " + " ".join(f"{c:6d}" for c in order))
for u in idx_hi[:20]:
    vals = " ".join(f"{fc2_w[c, u]:+6.3f}" for c in order)
    print(f"{u:3d} {fc2_cm[u]:+7.4f} {fc2_cn[u]:6.3f} {fc1_rm[u]:+7.4f} {fc1_b[u]:+7.4f} {fc1_rn[u]:6.3f} | {vals}")

print("\n=== Bottom 20 hidden units by fc2_col_mean (most negative) ===")
for u in idx_hi[-20:]:
    vals = " ".join(f"{fc2_w[c, u]:+6.3f}" for c in order)
    print(f"{u:3d} {fc2_cm[u]:+7.4f} {fc2_cn[u]:6.3f} {fc1_rm[u]:+7.4f} {fc1_b[u]:+7.4f} {fc1_rn[u]:6.3f} | {vals}")

# Also check per-class mean on units sorted by fc2_col_mean quartiles AND by fc2_col_norm quartiles
print("\n=== Per-breed mean fc2_w[c, u] across quartiles of fc2_col_norm ===")
qn = np.percentile(fc2_cn, [0, 25, 50, 75, 100])
print("fc2_col_norm quartiles:", np.round(qn, 4))
print(f"{'cls':>3s} {'grp':>3s} | {'Q1(sml)':>8s} {'Q2':>8s} {'Q3':>8s} {'Q4(big)':>8s} | {'Q4-Q1':>8s} | {'mean(c-cm)':>10s}")
for gname, idxs in groups.items():
    for c in idxs:
        vs = []
        for k in range(4):
            m = (fc2_cn >= qn[k]) & (fc2_cn < qn[k+1] if k < 3 else fc2_cn <= qn[k+1])
            vs.append(fc2_w[c, m].mean())
        print(f"{c:3d}  {gname}  | {vs[0]:+8.4f} {vs[1]:+8.4f} {vs[2]:+8.4f} {vs[3]:+8.4f} | {vs[3]-vs[0]:+8.4f} | {(fc2_w[c]-fc2_cm).mean():+10.5f}")

# Check the 15 smallest fc2_col_norm units (most likely dead or unused!)
idx_sn = np.argsort(fc2_cn)[:15]
print("\n=== 15 smallest fc2_col_norm units: per-breed means ===")
for gname, idxs in groups.items():
    vals = [f"{c}:{fc2_w[c, idx_sn].mean():+.4f}" for c in idxs]
    print(f"  Group {gname}: " + "  ".join(vals))
print("  All 15 units fc1_rm:", np.round(fc1_rm[idx_sn], 4))
print("  All 15 units fc1_b :", np.round(fc1_b[idx_sn], 4))
print("  All 15 units fc2_cm:", np.round(fc2_cm[idx_sn], 4))
