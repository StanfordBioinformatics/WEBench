# WHY: Perform zero-bias symmetric weight tests on row-centered fc2_w and P=fc2_w@fc1_w for v-specific features, check purely out-of-group units, and analyze natural-range EXECUTE logits conditioned on group activation.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

# Row-centered W and P (removes constant mean shift completely!)
W_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
P_rc = P - P.mean(axis=1, keepdims=True)

print("=== 1. ZERO-BIAS SYMMETRIC TEST ON ROW-CENTERED fc2_w (W_rc) ===")
print("For each target class c in G, look at units where another class a in G\\{c} is SPECIFICALLY high")
print("(W_rc[a] > max(W_rc[other two in G\\{c,a}]) + thresh AND W_rc[a] > 0.03), and measure mean W_rc[c] on those units.")
print("Under MERGED: c=u should be HIGHER (absorbed v-features) than c=v. Under DECOY: c=u should be LOWER (repelled from v-features)!")
for thresh in [0.02, 0.05]:
    print(f"\n--- Threshold = {thresh:.2f} ---")
    for gname, members in groups.items():
        print(f"Group {gname} ({members}):")
        for c in members:
            others = [x for x in members if x != c]
            vals_c = []
            vals_a = []
            vals_fc1b = []
            n_tot = 0
            for a in others:
                rem = [x for x in others if x != a]
                mask = (W_rc[a] > np.maximum(W_rc[rem[0]], W_rc[rem[1]]) + thresh) & (W_rc[a] > 0.03)
                if mask.any():
                    vals_c.extend(W_rc[c, mask])
                    vals_a.extend(W_rc[a, mask])
                    vals_fc1b.extend(fc1_b[mask])
                    n_tot += int(mask.sum())
            # Also restrict to units where a beats other groups' row-centered max too!
            other_g = [x for x in range(12) if x not in members]
            vals_c_in = []
            n_in = 0
            for a in others:
                rem = [x for x in others if x != a]
                mask = (W_rc[a] > np.maximum(W_rc[rem[0]], W_rc[rem[1]]) + thresh) & (W_rc[a] > 0.03) & (W_rc[a] > W_rc[other_g].max(axis=0))
                if mask.any():
                    vals_c_in.extend(W_rc[c, mask])
                    n_in += int(mask.sum())
            print(
                f"  c={names[c]:14s}: all_a_spec (n={n_tot:2d}) mean W_rc[c]={np.mean(vals_c):+.5f} (W_rc[a]={np.mean(vals_a):+.4f}) | "
                f"own_grp_only (n={n_in:2d}) mean W_rc[c]={np.mean(vals_c_in) if n_in else np.nan:+.5f}"
            )

print("\n=== 2. EXACT SAME ZERO-BIAS SYMMETRIC TEST ON ROW-CENTERED P = fc2_w @ fc1_w (P_rc) ===")
for gname, members in groups.items():
    print(f"Group {gname} ({members}):")
    for c in members:
        others = [x for x in members if x != c]
        other_g = [x for x in range(12) if x not in members]
        vals_c = []
        vals_c_in = []
        for a in others:
            rem = [x for x in others if x != a]
            mask = (P_rc[a] > np.maximum(P_rc[rem[0]], P_rc[rem[1]]) + 0.05) & (P_rc[a] > 0.05)
            vals_c.extend(P_rc[c, mask])
            mask_in = mask & (P_rc[a] > P_rc[other_g].max(axis=0))
            vals_c_in.extend(P_rc[c, mask_in])
        print(
            f"  c={names[c]:14s}: all (n={len(vals_c):2d}) mean P_rc[c]={np.mean(vals_c):+.5f} | "
            f"own_grp (n={len(vals_c_in):2d}) mean P_rc[c]={np.mean(vals_c_in) if vals_c_in else np.nan:+.5f}"
        )

print("\n=== 3. SYMMETRIC PAIRWISE REGRESSION ON W_rc: W_rc[u] projected onto each W_rc[v], vs W_rc[v1] onto W_rc[v2] ===")
print("(Using L2-normalized W_rc rows, i.e. row-centered cosine, AND checking correlation with W_rc[other groups]!)")
for gname, members in groups.items():
    u = members[0]
    vs = members[1:]
    other_g = [x for x in range(12) if x not in members]
    # Mean dot product with other groups' non-standouts
    other_vs = [x for g2, m2 in groups.items() if g2 != gname for x in m2[1:]]
    other_us = [m2[0] for g2, m2 in groups.items() if g2 != gname]
    print(f"--- Group {gname} ---")
    for c in members:
        # Raw fc2_w on units where other_vs are strongly positive (> 0.04) and vs of own group are negative (< -0.02)
        mask_pure_oth = (fc2_w[other_vs].max(axis=0) > 0.04) & (fc2_w[vs].max(axis=0) < -0.01)
        # Raw fc2_w on units where ALL 3 vs of own group are positive (> 0.0)
        mask_grp_shared = (fc2_w[vs].min(axis=0) > 0.0)
        # Raw fc2_w on units where AT LEAST ONE v > 0.03 and other_vs max < 0
        mask_own_clean = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[other_vs].max(axis=0) < 0.0)
        print(
            f"  {names[c]:14s}: pure_oth(n={mask_pure_oth.sum():2d})={fc2_w[c, mask_pure_oth].mean() if mask_pure_oth.any() else np.nan:+.5f} | "
            f"grp_shared(n={mask_grp_shared.sum():2d})={fc2_w[c, mask_grp_shared].mean() if mask_grp_shared.any() else np.nan:+.5f} | "
            f"own_clean(n={mask_own_clean.sum():2d})={fc2_w[c, mask_own_clean].mean() if mask_own_clean.any() else np.nan:+.5f}"
        )

print("\n=== 4. NATURAL-RANGE [-2, 2] EXECUTE LOGITS ONLY (Passes 1, 2, 3[:12], 4 = 60 images) ===")
Y1 = np.load("/work/pass_1.npz")["source__outputs"]
Y2 = np.load("/work/pass_2.npz")["source__outputs"]
Y3 = np.load("/work/pass_3.npz")["source__outputs"][:12]
Y4 = np.load("/work/pass_4.npz")["source__outputs"]
Yn = np.concatenate([Y1, Y2, Y3, Y4], axis=0) # 60 x 12
glob_w = np.argmax(Yn, axis=1)
for gname, members in groups.items():
    u = members[0]
    vs = members[1:]
    win_idx = np.where(np.isin(glob_w, members))[0]
    print(f"\n--- Group {gname} (u={u}) wins {len(win_idx)}/60 natural-range images ---")
    if len(win_idx) > 0:
        sub = Yn[win_idx]
        other_us = [m2[0] for g2, m2 in groups.items() if g2 != gname]
        print(f"  When G wins: mean z[u]={sub[:,u].mean():+.3f} | mean z[other_us]={sub[:,other_us].mean():+.3f}")
        for v in vs:
            print(f"    v={names[v]:14s}: mean z[v]={sub[:,v].mean():+.3f} | max z[v]={sub[:,v].max():+.3f} | mean(z[v]-z[u])={(sub[:,v]-sub[:,u]).mean():+.3f} | max(z[v]-z[u])={(sub[:,v]-sub[:,u]).max():+.3f} | mean(z[v]-max_oth_u)={(sub[:,v]-sub[:,other_us].max(axis=1)).mean():+.3f}")
