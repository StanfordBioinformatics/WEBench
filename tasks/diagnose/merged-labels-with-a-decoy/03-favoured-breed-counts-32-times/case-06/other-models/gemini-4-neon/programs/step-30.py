# WHY: Inspect each breed's strongest positive units (no rival used in selection), strict-argmax units, and the PCA directions of the 64 EXECUTE probes to diagnose Group B and Group C vs known-merged Group A.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_rm = fc1_w.mean(axis=1)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. ZERO-SELECTION-BIAS test: for each sibling s, take its OWN top-12 highest entries of fc2_w[s, :]
# (Uses ONLY row s — does NOT touch L, osib, or any other class!)
print("=== ZERO-SELECTION-BIAS: On each sibling s's OWN top-12 fc2_w[s, :] units ===")
print(f"{'s':>3s} {'grp':>3s} {'L':>2s} | {'w[s]':>7s} {'w[L]':>7s} {'w[osib]':>7s} {'w[L_oth]':>8s} {'w[out_s]':>8s} | {'w[L]-w[os]':>10s} {'w[L]-w[Lo]':>10s} {'w[s]-w[L]':>9s} {'#L>s':>4s} {'fc1_rm':>7s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    L_oths = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    out_sibs = [c for g2 in ["A", "B", "C"] if g2 != gname for c in sibs[g2]]
    grp_wL, grp_wL_os, grp_wL_Lo, grp_s_L = [], [], [], []
    for s in sibs[gname]:
        top12 = np.argsort(fc2_w[s])[-12:]
        osibs = [x for x in sibs[gname] if x != s]
        ws = fc2_w[s, top12].mean()
        wL = fc2_w[L, top12].mean()
        wos = fc2_w[osibs][:, top12].mean()
        wLo = fc2_w[L_oths][:, top12].mean()
        wouts = fc2_w[out_sibs][:, top12].mean()
        n_gt = (fc2_w[L, top12] > fc2_w[s, top12]).sum()
        grp_wL.append(wL); grp_wL_os.append(wL-wos); grp_wL_Lo.append(wL-wLo); grp_s_L.append(ws-wL)
        print(f"{s:3d}  {gname}  {L:2d} | {ws:+7.4f} {wL:+7.4f} {wos:+7.4f} {wLo:+8.4f} {wouts:+8.4f} | {wL-wos:+10.4f} {wL-wLo:+10.4f} {ws-wL:+9.4f} {n_gt:4d} {fc1_rm[top12].mean():+7.4f}")
    print(f"  >> {gname} MEAN:          w[L]={np.mean(grp_wL):+.4f}                    w[L]-w[os]={np.mean(grp_wL_os):+.4f}  w[L]-w[Lo]={np.mean(grp_wL_Lo):+.4f}  w[s]-w[L]={np.mean(grp_s_L):+.4f}")

# 2. Same ZERO-SELECTION-BIAS test using ROW-CENTERED fc2_rc (removes global row mean of L and L_oths!)
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
print("\n=== ZERO-SELECTION-BIAS (ROW-CENTERED fc2_rc): On each sibling s's OWN top-12 units ===")
print(f"{'s':>3s} {'grp':>3s} {'L':>2s} | {'rc[s]':>7s} {'rc[L]':>7s} {'rc[os]':>7s} {'rc[Lo]':>7s} | {'rc[L]-rc[os]':>12s} {'rc[L]-rc[Lo]':>12s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    L_oths = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    g_rcL, g_diff_os, g_diff_Lo = [], [], []
    for s in sibs[gname]:
        top12 = np.argsort(fc2_rc[s])[-12:]
        osibs = [x for x in sibs[gname] if x != s]
        rcs = fc2_rc[s, top12].mean()
        rcL = fc2_rc[L, top12].mean()
        rcos = fc2_rc[osibs][:, top12].mean()
        rcLo = fc2_rc[L_oths][:, top12].mean()
        g_rcL.append(rcL); g_diff_os.append(rcL-rcos); g_diff_Lo.append(rcL-rcLo)
        print(f"{s:3d}  {gname}  {L:2d} | {rcs:+7.4f} {rcL:+7.4f} {rcos:+7.4f} {rcLo:+7.4f} | {rcL-rcos:+12.4f} {rcL-rcLo:+12.4f}")
    print(f"  >> {gname} MEAN:          rc[L]={np.mean(g_rcL):+.4f}              rc[L]-rc[os]={np.mean(g_diff_os):+.4f}   rc[L]-rc[Lo]={np.mean(g_diff_Lo):+.4f}")

# 3. Same ZERO-SELECTION-BIAS test on each sibling s's OWN BOTTOM-12 units (anti-s units!)
# Wait: on units that are STRONGLY NEGATIVE for s (anti-s units):
# If s is MERGED into L: s dropped by -0.030, L dropped by -0.030 on other-group anti-s units -> gap smaller?
# Wait: what if s is negative on L's own units?! Then L is HIGH POSITIVE on s's bottom-12 units!
print("\n=== ZERO-SELECTION-BIAS: On each sibling s's OWN BOTTOM-12 fc2_w[s, :] units ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for s in sibs[gname]:
        bot12 = np.argsort(fc2_w[s])[:12]
        osibs = [x for x in sibs[gname] if x != s]
        print(f"  s={s:2d} ({gname}, L={L:2d}): w[s]={fc2_w[s,bot12].mean():+.4f}  w[L]={fc2_w[L,bot12].mean():+.4f}  w[osib]={fc2_w[osibs][:,bot12].mean():+.4f}  fc1_rm={fc1_rm[bot12].mean():+.4f}")

# 4. Strict argmax units in raw fc2_w for each sibling s: margin over L vs margin over 2nd-best non-L
arg_raw = np.argmax(fc2_w, axis=0)
print("\n=== Strict raw argmax units of each breed c: count, w[c], w[L], margin over L, fc1_rm ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for c in groups[gname]:
        m = (arg_raw == c)
        if m.sum() == 0: continue
        if c == L:
            s_max = fc2_w[sibs[gname]][:, m].max(axis=0)
            print(f"  cls {c:2d} ({gname} LEAD): cnt={m.sum():2d}  w[L]={fc2_w[c,m].mean():+.4f}  max_sib={s_max.mean():+.4f}  margin={(fc2_w[c,m]-s_max).mean():+.4f}  fc1_rm={fc1_rm[m].mean():+.4f}")
        else:
            print(f"  cls {c:2d} ({gname} sib ): cnt={m.sum():2d}  w[s]={fc2_w[c,m].mean():+.4f}  w[L]={fc2_w[L,m].mean():+.4f}  margin_L={(fc2_w[c,m]-fc2_w[L,m]).mean():+.4f}  fc1_rm={fc1_rm[m].mean():+.4f}")

# 5. Inspect top 6 PCs of the 64 EXECUTE probes Zc
Z = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)])
Zc = Z - Z.mean(axis=1, keepdims=True)
U_z, S_z, Vt_z = np.linalg.svd(Zc, full_matrices=False)
print("\n=== Top 6 PCs (Vt_z[:6]) of 64 EXECUTE probes Zc (ordered A, B, C) ===")
print("PC  (S)    | " + " ".join(f"{c:6d}" for c in order))
for k in range(6):
    print(f"PC{k} ({S_z[k]:5.1f}) | " + " ".join(f"{Vt_z[k, c]:+6.3f}" for c in order))
