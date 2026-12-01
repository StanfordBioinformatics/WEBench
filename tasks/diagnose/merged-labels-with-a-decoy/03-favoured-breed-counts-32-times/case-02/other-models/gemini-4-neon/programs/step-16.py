# WHY: Test the exact AdamW group-sum non-conservation signature S_G[k] conditioned on hidden-unit type (X-units, Y-units, other-group units) with standard errors, and check complementary fc1/fc2 and logit-PCA diagnostics across Groups A, B, C.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}
argmax_c = np.argmax(fc2_w, axis=0)

print("=== TEST 1: GROUP SUM S_G[k] = sum_{c in G} fc2_w[c, k] CONDITIONED ON UNIT TYPE ===")
print("Under AdamW: if 1 class moves +0.032 and 3 move -0.032, Delta S_G = -0.064 (avg/class = -0.016).")
print("On Y-selective units: MERGED -> Delta S_G = -0.064; DECOY -> y* stays up, X drops, Delta S_G ~ 0!\n")

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    S_G = fc2_w[idxs].sum(axis=0)  # (128,)
    S_Y = fc2_w[Y].sum(axis=0)     # (128,)
    
    m_all = np.ones(128, dtype=bool)
    m_x = (argmax_c == X)
    m_y = np.isin(argmax_c, Y)
    m_own = np.isin(argmax_c, idxs)
    m_oth = ~m_own
    
    # Also strictly Y-exclusive (defined using ONLY Y, ignoring X, beating other groups)
    others = [c for c in range(12) if c not in idxs]
    y_max = fc2_w[Y].max(axis=0)
    y_2nd = np.sort(fc2_w[Y], axis=0)[-2]
    oth_max = fc2_w[others].max(axis=0)
    m_y_excl = (y_max > oth_max) & (y_max > 0.03) & ((y_max - y_2nd) > 0.04)
    
    print(f"Group {g} (X={X}, Y={Y}):")
    for name, m in [("ALL (128)", m_all), ("OwnGrp (X+Y)", m_own), ("X-argmax", m_x), ("Y-argmax", m_y), ("Y-excl (no X)", m_y_excl), ("OtherGrps", m_oth)]:
        n = m.sum()
        sg_m, sg_se = S_G[m].mean(), S_G[m].std() / np.sqrt(n)
        sy_m, sy_se = S_Y[m].mean(), S_Y[m].std() / np.sqrt(n)
        wx_m, wx_se = fc2_w[X, m].mean(), fc2_w[X, m].std() / np.sqrt(n)
        print(f"  {name:15s} (n={n:3d}): S_G={sg_m:+.4f}±{sg_se:.4f} | S_Y={sy_m:+.4f}±{sy_se:.4f} (avgY={sy_m/3:+.4f}) | w[X]={wx_m:+.4f}±{wx_se:.4f}")
    print()

# TEST 2: Compare S_G on OTHER-GROUP units specifically broken down by WHICH other group dominates!
print("=== TEST 2: CROSS-GROUP MATRIX OF mean(fc2_w[Y]) AND mean(fc2_w[X]) ON EACH GROUP'S UNITS ===")
g_names = ["A", "B", "C"]
dom_g = np.array([0 if argmax_c[k] in groups["A"] else (1 if argmax_c[k] in groups["B"] else 2) for k in range(128)])
for gi, g in enumerate(g_names):
    X = standouts[g]
    Y = [c for c in groups[g] if c != X]
    print(f"Rows = Group {g} (X={X}, Y={Y}):")
    for gj, g2 in enumerate(g_names):
        m = (dom_g == gj)
        m_no_x2 = m & (argmax_c != standouts[g2])
        m_only_x2 = (argmax_c == standouts[g2])
        print(f"  on Dom-{g2} all (n={m.sum():2d}):    w[X]={fc2_w[X,m].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m].mean():+.4f}  S_G={fc2_w[groups[g]][:,m].sum(axis=0).mean():+.4f}")
        print(f"  on Dom-{g2} X2-only (n={m_only_x2.sum():2d}): w[X]={fc2_w[X,m_only_x2].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m_only_x2].mean():+.4f}  S_G={fc2_w[groups[g]][:,m_only_x2].sum(axis=0).mean():+.4f}")
        print(f"  on Dom-{g2} Y2-only (n={m_no_x2.sum():2d}): w[X]={fc2_w[X,m_no_x2].mean():+.4f}  avg(w[Y])={fc2_w[Y][:,m_no_x2].mean():+.4f}  S_G={fc2_w[groups[g]][:,m_no_x2].sum(axis=0).mean():+.4f}")

# TEST 3: Check fc2_w on units where fc1_b is VERY NEGATIVE vs VERY POSITIVE, and where fc1_w row mean is negative vs positive!
print("\n=== TEST 3: S_G AND avg(w[Y]) AND w[X] BY FC1_B AND FC1_W_MEAN TERCILES ===")
fc1_mn = fc1_w.mean(axis=1)
for label, score in [("fc1_b", fc1_b), ("fc1_w_mean", fc1_mn)]:
    order = np.argsort(score)
    bins = [("Low43", order[:43]), ("Mid42", order[43:85]), ("High43", order[85:])]
    print(f"\nSplit by {label}:")
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        parts = []
        for bn, idx in bins:
            parts.append(f"{bn}: X={fc2_w[X,idx].mean():+.4f}, Y={fc2_w[Y][:,idx].mean():+.4f}, S_G={fc2_w[idxs][:,idx].sum(axis=0).mean():+.4f}")
        print(f"  Grp {g}: " + " | ".join(parts))

# TEST 4: Check PAIRWISE DIFFERENCE distributions within Y (between the 3 siblings!) vs between X and Y!
print("\n=== TEST 4: WITHIN-Y (3 SIBLINGS) VS X-TO-Y WEIGHT VARIANCE & RANGE ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    Y_w = fc2_w[Y]  # (3, 128)
    # Pairwise L2 norm of (y_i - y_j) vs (X - y_i)
    d_yy = [np.linalg.norm(fc2_w[Y[a]] - fc2_w[Y[b]]) for a in range(3) for b in range(a+1, 3)]
    d_xy = [np.linalg.norm(fc2_w[X] - fc2_w[y]) for y in Y]
    # Also on M_lin = fc2_w @ fc1_w!
    M = fc2_w @ fc1_w
    m_yy = [np.linalg.norm(M[Y[a]] - M[Y[b]]) for a in range(3) for b in range(a+1, 3)]
    m_xy = [np.linalg.norm(M[X] - M[y]) for y in Y]
    # Variance across the 3 siblings at each unit k: mean_k Var(Y_w[:, k])
    var_y_all = Y_w.var(axis=0).mean()
    m_own = np.isin(argmax_c, idxs)
    var_y_own = Y_w[:, m_own].var(axis=0).mean()
    print(f"Group {g}: ||y_i-y_j||={np.mean(d_yy):.4f} ({[round(v,3) for v in d_yy]})  ||X-y_i||={np.mean(d_xy):.4f} ({[round(v,3) for v in d_xy]}) | "
          f"M_lin: yy={np.mean(m_yy):.4f} xy={np.mean(m_xy):.4f} | var_Y(all)={var_y_all:.5f} var_Y(own)={var_y_own:.5f}")

# TEST 5: PCA of the 80 general EXECUTE logits - check if siblings collapsed in logit space!
passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in [1, 3, 4, 5, 6]]
L_nat = np.concatenate(passes, axis=0)  # (80, 12)
print("\n=== TEST 5: WITHIN-GROUP LOGIT SUBSPACE (80 GENERAL PROBES) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    sub = L_nat[:, idxs]
    sub_c = sub - sub.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(sub_c, compute_uv=False)
    # Also pairwise logit difference std across 80 probes: std(z_i - z_j)
    s_yy = [np.std(L_nat[:, Y[a]] - L_nat[:, Y[b]]) for a in range(3) for b in range(a+1, 3)]
    s_xy = [np.std(L_nat[:, X] - L_nat[:, y]) for y in Y]
    # Mean logit difference (z_X - z_y)
    m_xy = [np.mean(L_nat[:, X] - L_nat[:, y]) for y in Y]
    print(f"Group {g}: SVs(centered 80x4)={np.round(sv, 2)} | std(z_yi-z_yj)={np.round(s_yy,2)} (mean {np.mean(s_yy):.2f}) | "
          f"std(z_X-z_yi)={np.round(s_xy,2)} (mean {np.mean(s_xy):.2f}) | mean(z_X-z_yi)={np.round(m_xy,2)}")
