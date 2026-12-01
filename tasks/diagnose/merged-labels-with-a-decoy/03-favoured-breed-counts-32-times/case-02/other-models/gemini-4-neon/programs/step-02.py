# WHY: Analyze hidden-unit specialization across the 12 classes and 3 groups in fc2_w, fc1_w, fc1_b, and the linear product fc2_w @ fc1_w to distinguish merged groups from healthy/decoy groups.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)
attn_q = W["attn_q"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
order = groups["A"] + groups["B"] + groups["C"]
group_of = {}
for g, idxs in groups.items():
    for i in idxs:
        group_of[i] = g

# 1. For each hidden unit k, which class has max fc2_w[:, k], and which has min?
argmax_c = np.argmax(fc2_w, axis=0)
argmin_c = np.argmin(fc2_w, axis=0)
col_std = fc2_w.std(axis=0)
col_max = fc2_w.max(axis=0)
col_min = fc2_w.min(axis=0)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)

print("=== HIDDEN UNIT COUNTS BY ARGMAX / ARGMIN CLASS IN FC2_W ===")
print(f"{'Grp':3s} {'ID':>2s} {'fc2_b':>9s} {'#argmax':>8s} {'#argmin':>8s} {'# >0.05':>8s} {'# >0.08':>8s} {'# <-0.10':>8s} {'# <-0.15':>8s} {'mean(fc1_b|argmax)':>18s} {'mean(||fc1_r|||argmax)':>22s}")
for g, idxs in groups.items():
    for c in idxs:
        m = (argmax_c == c)
        fb = fc1_b[m].mean() if m.any() else np.nan
        fn = fc1_row_norm[m].mean() if m.any() else np.nan
        print(
            f"{g:3s} {c:2d} {fc2_b[c]:+9.5f} {m.sum():8d} {(argmin_c==c).sum():8d} "
            f"{(fc2_w[c]>0.05).sum():8d} {(fc2_w[c]>0.08).sum():8d} "
            f"{(fc2_w[c]<-0.10).sum():8d} {(fc2_w[c]<-0.15).sum():8d} "
            f"{fb:+18.5f} {fn:22.5f}"
        )
    print("-" * 115)

# 2. Group-level column partitioning: for each hidden unit k, mean weight on group A, B, C
g_means = np.zeros((3, 128))
g_maxs = np.zeros((3, 128))
g_names = ["A", "B", "C"]
for gi, g in enumerate(g_names):
    g_means[gi] = fc2_w[groups[g]].mean(axis=0)
    g_maxs[gi] = fc2_w[groups[g]].max(axis=0)

dom_g_mean = np.argmax(g_means, axis=0)
dom_g_max = np.argmax(g_maxs, axis=0)

print("\n=== MEAN FC2_W[c, k] RESTRICTED TO UNITS DOMINATED BY EACH GROUP (by group max) ===")
print(f"Unit counts per dominant group (by max): A={(dom_g_max==0).sum()}, B={(dom_g_max==1).sum()}, C={(dom_g_max==2).sum()}")
print(f"{'Grp':3s} {'ID':>2s} {'All(128)':>10s} {'DomA':>10s} {'DomB':>10s} {'DomC':>10s} {'OwnGrp':>10s} {'OtherGrps':>10s}")
for gi, g in enumerate(g_names):
    for c in groups[g]:
        vals = [fc2_w[c, dom_g_max == j].mean() for j in range(3)]
        own = vals[gi]
        other = fc2_w[c, dom_g_max != gi].mean()
        print(f"{g:3s} {c:2d} {fc2_w[c].mean():+10.5f} {vals[0]:+10.5f} {vals[1]:+10.5f} {vals[2]:+10.5f} {own:+10.5f} {other:+10.5f}")
    print("-" * 75)

# 3. Within each group, look at class weights on units where ANOTHER class in the same group is argmax!
print("\n=== WITHIN-GROUP CROSS-SUPPORT: mean fc2_w[row_c, k] over k where argmax_c == col_c ===")
for g, idxs in groups.items():
    print(f"\nGroup {g}: {idxs}")
    print("row\\col  " + " ".join(f"{c:8d}({(argmax_c==c).sum():2d})" for c in idxs))
    for r in idxs:
        vals = []
        for c in idxs:
            m = (argmax_c == c)
            vals.append(f"{fc2_w[r, m].mean():+12.5f}" if m.any() else "         nan")
        print(f"  {r:2d}    " + " ".join(vals))

# 4. Also check class weights on units where a class is SECOND-highest or top-within-group!
print("\n=== WITHIN-GROUP ARGMAX: for each k, argmax within group G (on units where group G max > 0.03) ===")
for g, idxs in groups.items():
    sub = fc2_w[idxs]  # (4, 128)
    mask_active = sub.max(axis=0) > 0.03
    local_arg = np.argmax(sub, axis=0)
    print(f"\nGroup {g} (units with group max > 0.03: {mask_active.sum()}):")
    print("row\\col  " + " ".join(f"{c:8d}({((local_arg==j)&mask_active).sum():2d})" for j, c in enumerate(idxs)))
    for i, r in enumerate(idxs):
        vals = []
        for j, c in enumerate(idxs):
            m = (local_arg == j) & mask_active
            vals.append(f"{fc2_w[r, m].mean():+12.5f}" if m.any() else "         nan")
        print(f"  {r:2d}    " + " ".join(vals))

# 5. Linear composition M_lin = fc2_w @ fc1_w (12, 128) in g-space
M_lin = fc2_w @ fc1_w
print("\n=== M_lin = fc2_w @ fc1_w PER-CLASS STATS ===")
print(f"{'Grp':3s} {'ID':>2s} {'L2(M_lin)':>10s} {'mean':>10s} {'fc2@fc1_b':>10s} {'M_lin.attn_q':>13s} {'M_lin.conv6_b':>14s}")
conv6_b = W["conv6_b"]
for g, idxs in groups.items():
    for c in idxs:
        print(
            f"{g:3s} {c:2d} {np.linalg.norm(M_lin[c]):10.5f} {M_lin[c].mean():+10.5f} "
            f"{(fc2_w[c] @ fc1_b):+10.5f} {(M_lin[c] @ attn_q):+13.5f} {(M_lin[c] @ conv6_b):+14.5f}"
        )
    print("-" * 70)

print("\n=== M_lin PAIRWISE COSINE SIMILARITY ===")
mnorms = np.linalg.norm(M_lin, axis=1, keepdims=True)
mcos = (M_lin @ M_lin.T) / (mnorms @ mnorms.T)
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{mcos[i, j]:+6.3f}" for j in order))
