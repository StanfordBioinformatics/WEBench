# WHY: Compare pure breed-specific hidden units and out-of-group units across Groups A (11), B (2), C (4) to test MERGED vs DECOY signatures.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_rm = fc1_w.mean(axis=1)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

# Row-centered and row-zscored fc2_w
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
fc2_rz = fc2_rc / fc2_rc.std(axis=1, keepdims=True)

# 1. For each breed c, find its top-10 highest fc2_w[c, u] units AND its top-10 most specific units (fc2_rz[c, u] - max_{j!=c} fc2_rz[j, u])
print("=== Top-8 MOST SPECIFIC units per breed (by fc2_rz[c] - max_{j!=c} fc2_rz[j]) ===")
print(f"{'cls':>3s} {'grp':>3s} | {'w[c]':>7s} {'w[L]':>7s} {'w[osib]':>7s} {'w[out]':>7s} | {'w[c]-w[L]':>9s} {'w[L]-w[os]':>10s} {'w[c]-w[os]':>10s} | {'fc1_rm':>7s} {'fc1_b':>7s} {'max_w[c]':>8s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    g_idxs = groups[gname]
    out_idxs = [j for j in range(12) if j not in g_idxs]
    for c in g_idxs:
        other_all = [j for j in range(12) if j != c]
        spec = fc2_rz[c] - fc2_rz[other_all].max(axis=0)
        top_u = np.argsort(spec)[-8:]
        osibs = [j for j in sibs[gname] if j != c]
        wc = fc2_w[c, top_u].mean()
        wL = fc2_w[L, top_u].mean()
        wos = fc2_w[osibs][:, top_u].mean()
        wout = fc2_w[out_idxs][:, top_u].mean()
        print(f"{c:3d}  {gname}  | {wc:+7.4f} {wL:+7.4f} {wos:+7.4f} {wout:+7.4f} | {wc-wL:+9.4f} {wL-wos:+10.4f} {wc-wos:+10.4f} | {fc1_rm[top_u].mean():+7.4f} {fc1_b[top_u].mean():+7.4f} {fc2_w[c, top_u].max():+8.4f}")

# 2. Better yet: select sibling-specific units WITHOUT using leader L at all!
# For sibling s in sibs[G], select top-8 units maximizing (fc2_w[s] - max_{j in all\{s, L}} fc2_w[j])
# Wait: since L is excluded from selection, this is 100% UNBIASED with respect to fc2_w[L]!
print("\n=== UNBIASED test: Top-8 units for each sibling s maximizing (fc2_w[s] - max_{j != s, L} fc2_w[j]) ===")
print(f"{'s':>3s} {'grp':>3s} {'L':>2s} | {'w[s]':>7s} {'w[L]':>7s} {'w[osib]':>7s} {'w[out]':>7s} | {'w[s]-w[L]':>9s} {'w[L]-w[os]':>10s} {'w[L]-w[out]':>11s} | {'fc1_rm':>7s} {'#L>s':>4s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    g_idxs = groups[gname]
    out_idxs = [j for j in range(12) if j not in g_idxs]
    for s in sibs[gname]:
        excl = [j for j in range(12) if j not in (s, L)]
        score = fc2_w[s] - fc2_w[excl].max(axis=0)
        top_u = np.argsort(score)[-8:]
        osibs = [j for j in sibs[gname] if j != s]
        ws = fc2_w[s, top_u].mean()
        wL = fc2_w[L, top_u].mean()
        wos = fc2_w[osibs][:, top_u].mean()
        wout = fc2_w[out_idxs][:, top_u].mean()
        n_L_gt_s = (fc2_w[L, top_u] > fc2_w[s, top_u]).sum()
        print(f"{s:3d}  {gname}  {L:2d} | {ws:+7.4f} {wL:+7.4f} {wos:+7.4f} {wout:+7.4f} | {ws-wL:+9.4f} {wL-wos:+10.4f} {wL-wout:+11.4f} | {fc1_rm[top_u].mean():+7.4f} {n_L_gt_s:4d}")

# 3. Also look at OUT-OF-GROUP units for each group G (units whose top breed is in another group, using non-leaders only!)
print("\n=== Leader & siblings on PURE OTHER-GROUP units (top-20 units of each other group) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    # Define units strongly belonging to group gname via max over sibs[gname] - max over other groups' sibs
    other_sibs = [j for g2 in ["A", "B", "C"] if g2 != gname for j in sibs[g2]]
    score_g = fc2_w[sibs[gname]].max(axis=0) - fc2_w[other_sibs].max(axis=0)
    top_g = np.argsort(score_g)[-24:]
    print(f"\nUnits specific to Group {gname} (top 24 by sibling-only margin, mean fc1_rm={fc1_rm[top_g].mean():+.4f}):")
    for g2 in ["A", "B", "C"]:
        L2 = leaders[g2]
        s2 = sibs[g2]
        print(f"  Group {g2}: L({L2:2d})={fc2_w[L2, top_g].mean():+.4f}  sibs({s2})={[round(float(fc2_w[c, top_g].mean()), 4) for c in s2]}  sib_mean={fc2_w[s2][:, top_g].mean():+.4f}  L-sib={fc2_w[L2, top_g].mean()-fc2_w[s2][:, top_g].mean():+.4f}")

# 4. Also check: for EACH unit u where some sibling s in G is the argmax among non-leaders, how often does L beat s in raw fc2_w?
print("\n=== Among ALL units where a sibling s beats all other 8 non-leaders, compare fc2_w[L] vs fc2_w[s] ===")
all_nonL = sibs["A"] + sibs["B"] + sibs["C"]
nonL_arg = [all_nonL[i] for i in np.argmax(fc2_w[all_nonL], axis=0)]
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    mask = np.array([c in sibs[gname] for c in nonL_arg])
    # restrict to units where max(sibs[gname]) > 0 (actually positive for that group)
    mask_pos = mask & (fc2_w[sibs[gname]].max(axis=0) > 0.02)
    s_max = fc2_w[sibs[gname]].max(axis=0)
    wL = fc2_w[L]
    print(f"Group {gname} (L={L:2d}): {mask_pos.sum():2d} units with sibling winner > 0.02 | mean(s_max)={s_max[mask_pos].mean():+.4f}, mean(wL)={wL[mask_pos].mean():+.4f}, mean(wL-s_max)={(wL-s_max)[mask_pos].mean():+.4f}, frac(wL>s_max)={(wL[mask_pos]>s_max[mask_pos]).mean():.3f}, mean(fc1_rm)={fc1_rm[mask_pos].mean():+.4f}")
