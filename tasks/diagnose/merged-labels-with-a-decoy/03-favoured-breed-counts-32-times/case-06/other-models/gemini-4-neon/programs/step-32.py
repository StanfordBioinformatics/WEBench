# WHY: Run the Hero-Neuron Annihilation Test (controlling for the other two groups) and V-shape vs monotonic fc1_rm regression to decisively test MERGED vs DECOY for Groups A, B, and C.
import numpy as np
from scipy import stats

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
attn_q = W["attn_q"]

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

fc1_rm = fc1_w.mean(axis=1)
aq_p = np.maximum(attn_q, 0); aq_p /= aq_p.sum()
fc1_aq = fc1_w @ aq_p
arg_raw = np.argmax(fc2_w, axis=0)

# 1. For EACH group G, compute residual of fc1_rm after regressing out the OTHER 8 classes (other 2 groups)!
res_fc1 = {}
res_aq = {}
for gname in ["A", "B", "C"]:
    oth8 = [c for g2 in ["A", "B", "C"] if g2 != gname for c in groups[g2]]
    Xo = np.column_stack([fc2_w[oth8].T, np.ones(128)])
    bo, _, _, _ = np.linalg.lstsq(Xo, fc1_rm, rcond=None)
    res_fc1[gname] = fc1_rm - Xo @ bo
    ba, _, _, _ = np.linalg.lstsq(Xo, fc1_aq, rcond=None)
    res_aq[gname] = fc1_aq - Xo @ ba

print("=== HERO-NEURON ANNIHILATION TEST (units where argmax is a sibling s in G AND fc2_w[L] < 0) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    hero_mask = np.isin(arg_raw, S) & (fc2_w[L] < 0.0)
    hero_units = np.where(hero_mask)[0]
    # Also units where argmax is a sibling s AND fc2_w[L] > 0 (pro-L sibling units)
    pro_mask = np.isin(arg_raw, S) & (fc2_w[L] >= 0.0)
    # Also units where argmax is L
    L_mask = (arg_raw == L)
    # Also broader hero units: max(sibs) > 0.04 and fc2_w[L] < -0.02 and max(sibs) > max(other_2_leaders)
    oth_L = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    broad_hero = (fc2_w[S].max(axis=0) > 0.04) & (fc2_w[L] < -0.02) & (fc2_w[S].max(axis=0) > fc2_w[oth_L].max(axis=0))

    print(f"\n--- Group {gname} (L={L}, sibs={S}) ---")
    print(f"  Strict HERO units (argmax in S & w[L]<0, cnt={hero_mask.sum():2d}):")
    print(f"    fc1_rm={fc1_rm[hero_mask].mean():+.5f} (t vs 0 = {stats.ttest_1samp(fc1_rm[hero_mask], 0)[0]:+.2f}, p={stats.ttest_1samp(fc1_rm[hero_mask], 0)[1]:.4f})")
    print(f"    res_fc1(ctrl oth8)={res_fc1[gname][hero_mask].mean():+.5f} (t={stats.ttest_1samp(res_fc1[gname][hero_mask], 0)[0]:+.2f}, p={stats.ttest_1samp(res_fc1[gname][hero_mask], 0)[1]:.4f})")
    print(f"    res_aq (ctrl oth8)={res_aq[gname][hero_mask].mean():+.5f}")
    print(f"    frac(fc1_rm < 0)={(fc1_rm[hero_mask]<0).mean():.3f}, frac(res_fc1 < 0)={(res_fc1[gname][hero_mask]<0).mean():.3f}")
    print(f"  Broad HERO units (max_S>0.04, w[L]<-0.02, max_S>max_othL, cnt={broad_hero.sum():2d}):")
    print(f"    fc1_rm={fc1_rm[broad_hero].mean():+.5f}, res_fc1={res_fc1[gname][broad_hero].mean():+.5f} (t={stats.ttest_1samp(res_fc1[gname][broad_hero], 0)[0]:+.2f}, p={stats.ttest_1samp(res_fc1[gname][broad_hero], 0)[1]:.4f})")
    print(f"  Pro-L sib units (argmax in S & w[L]>=0, cnt={pro_mask.sum():2d}): fc1_rm={fc1_rm[pro_mask].mean():+.5f}, res_fc1={res_fc1[gname][pro_mask].mean():+.5f}")
    print(f"  Leader L units  (argmax == L,           cnt={L_mask.sum():2d}): fc1_rm={fc1_rm[L_mask].mean():+.5f}, res_fc1={res_fc1[gname][L_mask].mean():+.5f}")

    print(f"  All {len(hero_units)} strict HERO units of Group {gname}:")
    for u in hero_units:
        s_win = int(arg_raw[u])
        othL_str = " ".join(f"{lo}:{fc2_w[lo,u]:+.2f}" for lo in oth_L)
        print(f"    u={u:3d} top={s_win:2d}({fc2_w[s_win,u]:+.3f}) w[L]={fc2_w[L,u]:+.3f} ({othL_str}) | fc1_rm={fc1_rm[u]:+.4f}  res_fc1={res_fc1[gname][u]:+.4f}  fc1_b={fc1_b[u]:+.3f}")

# 2. PIECEWISE (V-shape vs monotonic) regression on res_fc1[G] across ALL 128 units!
# Model: res_fc1[G] = c + b_Lpos * max(w[L], 0) + b_Lneg * min(w[L], 0) + b_Spos * max(max_S, 0) + b_Sneg * min(max_S, 0)
# Wait: even cleaner! Just regress res_fc1[G] on:
#   f_L = max(w[L] - max_S, 0)   [units favoring L over siblings]
#   f_S = max(max_S - w[L], 0)   [units favoring siblings over L -- HERO NEURONS!]
# Under MERGED: b_L > 0 AND b_S < 0 (monotonic: L-units pushed UP, S-hero-units CRUSHED DOWN!)
# Under DECOY:  b_L > 0 AND b_S > 0 (V-shape: L-units pushed UP, S-hero-units ALSO pushed UP!)
print("\n=== V-SHAPE (DECOY) vs MONOTONIC CRUSH (MERGED) REGRESSION ON res_fc1[G] (controlling for other 2 groups!) ===")
print("Model: res_fc1[G] = c + b_L * max(w[L] - max_S, 0) + b_S * max(max_S - w[L], 0)")
print("  MERGED predicts: b_L > 0,  b_S < 0 (CRUSHED!)")
print("  DECOY  predicts: b_L > 0,  b_S > 0 (DEFENDED!)")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    max_S = fc2_w[S].max(axis=0)
    f_L = np.maximum(fc2_w[L] - max_S, 0.0)
    f_S = np.maximum(max_S - fc2_w[L], 0.0)
    X = np.column_stack([np.ones(128), f_L, f_S])
    y = res_fc1[gname]
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    dof = 128 - 3
    se = np.sqrt(np.diag((np.sum(res**2) / dof) * np.linalg.inv(X.T @ X)))
    t_L = b[1] / se[1]; p_L = 2*(1 - stats.t.cdf(abs(t_L), dof))
    t_S = b[2] / se[2]; p_S = 2*(1 - stats.t.cdf(abs(t_S), dof))
    print(f"  Group {gname} (L={L:2d}): b_L = {b[1]:+.4f} (t={t_L:+.2f}, p={p_L:.4f})  |  b_S = {b[2]:+.4f} (t={t_S:+.2f}, p={p_S:.4f})  |  c = {b[0]:+.4f}")

# Also test the EXACT SAME regression on RAW fc1_rm (and with ALL 3 groups' f_L and f_S jointly in ONE 7-parameter OLS!)
print("\n=== JOINT 3-GROUP V-SHAPE vs MONOTONIC REGRESSION on fc1_rm (all 3 groups simultaneously!) ===")
cols_j = [np.ones(128)]
names_j = ["const"]
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    max_S = fc2_w[S].max(axis=0)
    cols_j.append(np.maximum(fc2_w[L] - max_S, 0.0)); names_j.append(f"f_L({gname}:{L})")
    cols_j.append(np.maximum(max_S - fc2_w[L], 0.0)); names_j.append(f"f_S({gname}:sib)")
Xj = np.column_stack(cols_j)
bj, _, _, _ = np.linalg.lstsq(Xj, fc1_rm, rcond=None)
resj = fc1_rm - Xj @ bj
dofj = 128 - Xj.shape[1]
sej = np.sqrt(np.diag((np.sum(resj**2) / dofj) * np.linalg.inv(Xj.T @ Xj)))
r2j = 1.0 - np.var(resj) / np.var(fc1_rm)
print(f"Joint R^2 = {r2j:.4f}")
for nm, coef, s in zip(names_j, bj, sej):
    tv = coef / s; pv = 2*(1 - stats.t.cdf(abs(tv), dofj))
    print(f"  {nm:14s}: coef = {coef:+.4f}  SE = {s:.4f}  t = {tv:+.3f}  p = {pv:.5f}")
