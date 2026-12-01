# WHY: Sweep k=4..32 for the zero-selection-bias top-k test, compare w[L] on positive vs negative units of each sibling s, and print individual top-12 units of all 9 siblings to resolve H_A vs H_AB vs H_AC vs H_ABC.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_rm = fc1_w.mean(axis=1)
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

# 1. Sweep k = 4, 8, 12, 16, 24, 32 for ZERO-SELECTION-BIAS top-k of each sibling s
print("=== SWEEP k = 4, 8, 12, 16, 24, 32: ZERO-SELECTION-BIAS group means on each sibling's top-k units ===")
print(f"{'k':>3s} | {'Grp A: wL / s-L / rcL-os':>26s} | {'Grp B: wL / s-L / rcL-os':>26s} | {'Grp C: wL / s-L / rcL-os':>26s}")
for k in [4, 8, 12, 16, 24, 32]:
    parts = []
    for gname in ["A", "B", "C"]:
        L = leaders[gname]; S = sibs[gname]
        wLs, sLs, rcOs = [], [], []
        for s in S:
            idx = np.argsort(fc2_w[s])[-k:]
            osibs = [x for x in S if x != s]
            wLs.append(fc2_w[L, idx].mean())
            sLs.append((fc2_w[s, idx] - fc2_w[L, idx]).mean())
            rcOs.append((fc2_rc[L, idx] - fc2_rc[osibs][:, idx].mean(axis=0)).mean())
        parts.append(f"{np.mean(wLs):+.4f} / {np.mean(sLs):+.4f} / {np.mean(rcOs):+.4f}")
    print(f"{k:3d} | {parts[0]:>26s} | {parts[1]:>26s} | {parts[2]:>26s}")

# 2. Split ALL 128 units by w[s] > 0 vs w[s] < 0 (and w[s] > 0.03 vs w[s] < -0.05)
# Compute diff = E[w[L] | w[s] > 0] - E[w[L] | w[s] < 0] vs CONTROL E[w[osib] | w[s] > 0] - E[w[osib] | w[s] < 0]!
# Wait: EVEN BETTER — compute it on units where OTHER siblings are NOT positive (w[s] > 0.02 and max(osib) < 0.0)
# vs units where w[s] < -0.02 and max(osib) < 0.0! (Isolates ONLY sibling s's effect, ZERO shared-group confound!!)
print("\n=== PURE SINGLE-SIBLING EFFECT (controls for shared-group features!): ===")
print("Compare E[w[L] | w[s] > +0.02, max(osib) < 0]  vs  E[w[L] | w[s] < -0.02, max(osib) < 0] !!")
print(f"{'s':>3s} {'grp':>3s} {'L':>2s} | {'n_pos':>5s} {'wL(pos)':>8s} {'wLo(pos)':>8s} | {'n_neg':>5s} {'wL(neg)':>8s} {'wLo(neg)':>8s} | {'dL(p-n)':>8s} {'dLo(p-n)':>8s} {'NET':>8s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    L_oths = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    dLs, nets = [], []
    for s in S:
        osibs = [x for x in S if x != s]
        os_max = fc2_w[osibs].max(axis=0)
        m_pos = (fc2_w[s] > 0.02) & (os_max < 0.0)
        m_neg = (fc2_w[s] < -0.02) & (os_max < 0.0)
        wLp = fc2_w[L, m_pos].mean() if m_pos.sum() > 0 else np.nan
        wLn = fc2_w[L, m_neg].mean() if m_neg.sum() > 0 else np.nan
        wLop = fc2_w[L_oths][:, m_pos].mean() if m_pos.sum() > 0 else np.nan
        wLon = fc2_w[L_oths][:, m_neg].mean() if m_neg.sum() > 0 else np.nan
        dL = wLp - wLn
        dLo = wLop - wLon
        net = dL - dLo
        dLs.append(dL); nets.append(net)
        print(f"{s:3d}  {gname}  {L:2d} | {m_pos.sum():5d} {wLp:+8.4f} {wLop:+8.4f} | {m_neg.sum():5d} {wLn:+8.4f} {wLon:+8.4f} | {dL:+8.4f} {dLo:+8.4f} {net:+8.4f}")
    print(f"  >> Group {gname} MEAN: dL(pos-neg)={np.nanmean(dLs):+.4f}   NET(dL - dL_other)={np.nanmean(nets):+.4f}")

# 3. Print individual top-12 units of each sibling in Group A, B, C (sorted by fc2_w[s])
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    print(f"\n================ INDIVIDUAL TOP-12 UNITS FOR GROUP {gname} (L={L}) ================")
    for s in S:
        top12 = np.argsort(fc2_w[s])[-12:][::-1]
        print(f"\n  Sibling s={s} (top 12 units by fc2_w[{s}]):")
        for u in top12:
            top1 = int(np.argmax(fc2_w[:, u]))
            print(f"    u={u:3d} w[s]={fc2_w[s,u]:+.3f} w[L]={fc2_w[L,u]:+.3f} (L-s={fc2_w[L,u]-fc2_w[s,u]:+.3f}) top1={top1:2d}({fc2_w[top1,u]:+.3f}) fc1m={fc1_rm[u]:+.4f} | G:{np.round(fc2_w[groups[gname],u],3)}")
