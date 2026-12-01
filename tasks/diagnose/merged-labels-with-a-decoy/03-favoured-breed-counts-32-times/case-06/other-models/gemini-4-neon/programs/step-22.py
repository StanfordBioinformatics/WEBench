# WHY: Analyze all 64 EXECUTE probes (Passes 1-4) and run the unbiased within-sibling peak_G(u) test in fc2_w to distinguish MERGED from DECOY in Groups A, B, C.
import numpy as np

# 1. Summarize all 64 EXECUTE probes (Passes 1..4)
Zs = [np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)]
Z = np.vstack(Zs)  # (64, 12)
groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

print("=== Summary of ALL 64 EXECUTE probes (Passes 1-4) ===")
arg = np.argmax(Z, axis=1)
print("Global argmax counts across 64 probes:", {c: int((arg == c).sum()) for c in range(12) if (arg == c).sum() > 0})
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    g_arg = [groups[gname][i] for i in np.argmax(Z[:, groups[gname]], axis=1)]
    print(f"\nGroup {gname} (L={L}) within-group argmax counts:", {c: g_arg.count(c) for c in groups[gname]})
    for s in sibs[gname]:
        diff = Z[:, s] - Z[:, L]
        top3 = np.sort(diff)[-3:][::-1]
        print(f"  s={s:2d}: z_s-z_L mean={diff.mean():+7.3f}  top3={np.round(top3, 3)}  (best at probe {np.argmax(diff):2d}, z_s={Z[np.argmax(diff),s]:+.2f}, z_L={Z[np.argmax(diff),L]:+.2f})")

# 2. UNBIASED peak_G(u) test in fc2_w!
# For each group G = {L, s1, s2, s3}, sort the 3 siblings at each unit u: s_(1) >= s_(2) >= s_(3).
# peak(u) = s_(1) - 0.5*(s_(2) + s_(3))  [how strongly ONE sibling stands out over the other two!]
# Also define non_peak_base(u) = 0.5*(s_(2) + s_(3))  [the baseline of the two non-winning siblings!]
# Under MERGE: when peak(u) is LARGE (u fires on one sibling s_(1)), L gets pushed UP (+0.032) while s_(2), s_(3) get pushed DOWN (-0.032),
#              so (w[L, u] - non_peak_base(u)) INCREASES strongly with peak(u)!
# Under DECOY: when peak(u) is LARGE (u fires on s_(1), NOT on L!), L gets pushed DOWN just like s_(2), s_(3),
#              so (w[L, u] - non_peak_base(u)) stays FLAT or DECREASES with peak(u)!
fc2_w = W["fc2_w"]
fc1_w = W["fc1_w"]
fc1_rm = fc1_w.mean(axis=1)

print("\n=== UNBIASED peak_G(u) TEST in fc2_w ===")
print("For each group G, sort 3 siblings per unit u: s1 >= s2 >= s3.")
print("peak = s1 - 0.5*(s2+s3);  base = 0.5*(s2+s3);  excess_L = w[L] - base.")
print("Compare excess_L on HIGH peak units vs LOW peak units, and corr(excess_L, peak)!")
print("Also compute CONTROL: replace L with another group's leader L_ctrl to check baseline!")

for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    W_S = np.sort(fc2_w[S], axis=0)  # (3, 128): row 0=min, 1=mid, 2=max
    s1 = W_S[2]
    base = 0.5 * (W_S[0] + W_S[1])
    peak = s1 - base
    excess_L = fc2_w[L] - base

    # Also test restricted to units where s1 > 0 (units that actually support s1!)
    # and units where s1 > 0 and base < 0 (PURE single-sibling units: s1 positive, s2 & s3 negative!)
    m_pure = (s1 > 0.02) & (base < 0.0)
    m_shared = (W_S[0] > 0.0) # all 3 siblings positive
    m_hi = peak >= np.percentile(peak, 75)
    m_lo = peak <= np.percentile(peak, 25)

    r_all = np.corrcoef(peak, excess_L)[0, 1]
    slope_all = np.polyfit(peak, excess_L, 1)[0]
    # Regress w[L] on [s1, base, 1] across all 128 units!
    # Wait: THIS IS INSANELY CLEAN!
    #   w[L] = a * s1 + b * base + c
    # If L is symmetric with {s1, s2, s3} (no merge!), what are (a, b)?
    # Let's check by ALSO fitting the exact same model for EACH sibling s_k on the other 2 siblings, AND for L_other!
    X = np.column_stack([s1, base, np.ones(128)])
    coef, _, _, _ = np.linalg.lstsq(X, fc2_w[L], rcond=None)
    # Also regress w[L] on [w_s1, w_s2, w_s3, 1] (individual siblings!)
    X_ind = np.column_stack([fc2_w[S].T, np.ones(128)])
    coef_ind, _, _, _ = np.linalg.lstsq(X_ind, fc2_w[L], rcond=None)

    print(f"\nGroup {gname} (L={L}, sibs={S}):")
    print(f"  ALL 128 units: corr(peak, w[L]-base) = {r_all:+.4f}, slope = {slope_all:+.4f}")
    print(f"  excess_L (w[L]-base): Q1(low peak)={excess_L[m_lo].mean():+.4f}  Q4(high peak)={excess_L[m_hi].mean():+.4f}  diff(Q4-Q1)={excess_L[m_hi].mean()-excess_L[m_lo].mean():+.4f}")
    print(f"  PURE single-sib units (s1>0.02, base<0, cnt={m_pure.sum():2d}): s1={s1[m_pure].mean():+.4f}, base={base[m_pure].mean():+.4f}, w[L]={fc2_w[L,m_pure].mean():+.4f}, excess_L={excess_L[m_pure].mean():+.4f}, s1-w[L]={(s1-fc2_w[L])[m_pure].mean():+.4f}")
    print(f"  SHARED 3-sib units (all 3 > 0, cnt={m_shared.sum():2d}): s1={s1[m_shared].mean():+.4f}, base={base[m_shared].mean():+.4f}, w[L]={fc2_w[L,m_shared].mean():+.4f}, excess_L={excess_L[m_shared].mean():+.4f}")
    print(f"  OLS w[L] = {coef[0]:+.3f}*s1 + {coef[1]:+.3f}*base + {coef[2]:+.4f}   (Notice: a = weight on max-sibling, b = weight on other-2-siblings!)")
    print(f"  OLS w[L] on individual sibs {S}: {[round(float(x),3) for x in coef_ind[:3]]} + {coef_ind[3]:+.4f} (sum_beta={coef_ind[:3].sum():+.3f})")

# CONTROL: Run the EXACT SAME OLS w[s_i] = a*max(s_j,s_k) + b*min(s_j,s_k) + c among the 3 siblings!
print("\n=== CONTROL: Within-siblings OLS (each sibling predicted from its other 2 siblings, NO leader!) ===")
for gname in ["A", "B", "C"]:
    S = sibs[gname]
    a_list, b_list, c_list, s_list = [], [], [], []
    for k in range(3):
        tgt = S[k]
        oth = [S[j] for j in range(3) if j != k]
        w_hi = np.maximum(fc2_w[oth[0]], fc2_w[oth[1]])
        w_lo = np.minimum(fc2_w[oth[0]], fc2_w[oth[1]])
        X = np.column_stack([w_hi, w_lo, np.ones(128)])
        co, _, _, _ = np.linalg.lstsq(X, fc2_w[tgt], rcond=None)
        a_list.append(co[0]); b_list.append(co[1]); c_list.append(co[2])
        s_list.append(co[0] + co[1])
    print(f"Group {gname}: mean a(max_osib)={np.mean(a_list):+.3f}, mean b(min_osib)={np.mean(b_list):+.3f}, mean a+b={np.mean(s_list):+.3f}, mean c={np.mean(c_list):+.4f}")
