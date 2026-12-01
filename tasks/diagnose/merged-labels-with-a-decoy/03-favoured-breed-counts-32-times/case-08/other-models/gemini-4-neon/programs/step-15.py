# WHY: Inspect the grp_shared units, pure v-selective vs u-selective hidden units in fc1_b and fc1_w, and fc1_w alignment between u-units and v-units across Groups A, B, and C.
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
    "A": [10, 0, 1, 3],
    "B": [7, 2, 4, 9],
    "C": [11, 5, 6, 8],
}

fc1_mean = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

print("=== 1. SYMMETRIC 3-OF-4 POSITIVE UNITS IN EACH GROUP (which 3 breeds are all > 0?) ===")
for gname, members in groups.items():
    print(f"\n--- Group {gname} ({members}) ---")
    for excl in members:
        trip = [c for c in members if c != excl]
        mask = (fc2_w[trip].min(axis=0) > 0.0)
        # Also where excl < min(trip) or excl < 0
        mask_low = mask & (fc2_w[excl] < 0.0)
        if mask.any():
            print(
                f"  all>0 on {trip} (excl={names[excl]:12s}): n={mask.sum():2d} | "
                f"W[excl]={fc2_w[excl,mask].mean():+.4f} (n<0: {mask_low.sum():2d}) | "
                f"W[trip]={fc2_w[trip][:,mask].mean():+.4f} | "
                f"fc1_b={fc1_b[mask].mean():+.4f} | fc1_wm={fc1_mean[mask].mean():+.5f}"
            )
            if mask_low.any():
                print(
                    f"     -> subset where W[excl]<0 (n={mask_low.sum():2d}): "
                    f"W[excl]={fc2_w[excl,mask_low].mean():+.4f} | W[trip]={fc2_w[trip][:,mask_low].mean():+.4f} | "
                    f"fc1_b={fc1_b[mask_low].mean():+.4f} | fc1_wm={fc1_mean[mask_low].mean():+.5f}"
                )

print("\n=== 2. INSPECT EVERY UNIT IN EACH GROUP WHERE max(W[vs]) > 0.03 AND W[u] < 0.0 (PURE v-ONLY UNITS!) ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    # Pure v-only: some v > 0.03, u < 0, and max(vs) > max(other_g) (genuinely group-G unit!)
    mask_strict = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    # Broader v-only: max(vs) > 0.03 and u < 0
    mask_broad = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0)
    # Pure u-only: u > 0.03, max(vs) < 0, and u > max(other_g)
    mask_u_strict = (fc2_w[u] > 0.03) & (fc2_w[vs].max(axis=0) < 0.0) & (fc2_w[u] > fc2_w[other_g].max(axis=0))
    mask_u_broad = (fc2_w[u] > 0.03) & (fc2_w[vs].max(axis=0) < 0.0)
    # Pure v-preferred (even if u slightly > 0): max(vs) - u > 0.05 AND max(vs) > max(other_g)
    mask_v_pref = (fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    mask_u_pref = (fc2_w[u] - fc2_w[vs].max(axis=0) > 0.05) & (fc2_w[u] > fc2_w[other_g].max(axis=0))

    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for lbl, m in [
        ("v_only_strict (v>0.03,u<0,ownG)", mask_strict),
        ("v_only_broad  (v>0.03,u<0)     ", mask_broad),
        ("v_pref_ownG   (v-u>0.05,ownG)  ", mask_v_pref),
        ("u_only_strict (u>0.03,v<0,ownG)", mask_u_strict),
        ("u_only_broad  (u>0.03,v<0)     ", mask_u_broad),
        ("u_pref_ownG   (u-v>0.05,ownG)  ", mask_u_pref),
    ]:
        n = int(m.sum())
        if n > 0:
            print(
                f"  {lbl}: n={n:2d} | fc1_b={fc1_b[m].mean():+.4f} (med={np.median(fc1_b[m]):+.4f}, >0:{(fc1_b[m]>0).sum():2d}/{n:2d}) | "
                f"fc1_wm={fc1_mean[m].mean():+.5f} (>0:{(fc1_mean[m]>0).sum():2d}/{n:2d}) | fc1_l2={fc1_l2[m].mean():.4f} | "
                f"fc1_sum+={fc1_pos[m].mean():.3f} | fc1_sum-={fc1_neg[m].mean():.3f}"
            )
        else:
            print(f"  {lbl}: n=0")

print("\n=== 3. DETAILED LIST OF v_pref_ownG UNITS (max(vs)-u > 0.05 & own-group dominant) IN EACH GROUP ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    idx = np.where((fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0)))[0]
    print(f"\n--- Group {gname} (n={len(idx)}) ---")
    for k in idx:
        w_str = " ".join(f"{c}:{fc2_w[c,k]:+.3f}" for c in members)
        print(f"  unit {k:3d}: {w_str} | max_oth={fc2_w[other_g,k].max():+.3f} | fc1_b={fc1_b[k]:+.4f} | fc1_wm={fc1_mean[k]:+.5f} | fc1_sum+={fc1_pos[k]:.2f} sum-={fc1_neg[k]:.2f}")

print("\n=== 4. FC1_W ALIGNMENT BETWEEN u-DOMINANT UNITS AND v-DOMINANT UNITS ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    argm = np.argmax(fc2_w, axis=0)
    u_idx = np.where(argm == u)[0]
    v_idx = np.where(np.isin(argm, vs))[0]
    oth_idx = np.where(np.isin(argm, other_g))[0]
    # Normalize fc1_w rows
    F = fc1_w / (np.linalg.norm(fc1_w, axis=1, keepdims=True) + 1e-9)
    # Row-centered fc1_w
    F_rc = fc1_w - fc1_w.mean(axis=1, keepdims=True)
    F_rc = F_rc / (np.linalg.norm(F_rc, axis=1, keepdims=True) + 1e-9)
    # Pairwise mean cosines: (u,u), (v,v), (u,v), (u,oth), (v,oth)
    def mean_cos(M, i1, i2, same=False):
        sub = M[i1] @ M[i2].T
        if same:
            return (sub.sum() - np.trace(sub)) / (len(i1) * (len(i1) - 1))
        return sub.mean()
    print(
        f"Group {gname} (nu={len(u_idx)}, nv={len(v_idx)}): raw cos(u,u)={mean_cos(F,u_idx,u_idx,True):+.4f}, "
        f"cos(v,v)={mean_cos(F,v_idx,v_idx,True):+.4f}, cos(u,v)={mean_cos(F,u_idx,v_idx):+.4f}, "
        f"cos(u,oth)={mean_cos(F,u_idx,oth_idx):+.4f}, cos(v,oth)={mean_cos(F,v_idx,oth_idx):+.4f}"
    )
    print(
        f"               rc  cos(u,u)={mean_cos(F_rc,u_idx,u_idx,True):+.4f}, "
        f"cos(v,v)={mean_cos(F_rc,v_idx,v_idx,True):+.4f}, cos(u,v)={mean_cos(F_rc,u_idx,v_idx):+.4f}, "
        f"cos(u,oth)={mean_cos(F_rc,u_idx,oth_idx):+.4f}, cos(v,oth)={mean_cos(F_rc,v_idx,oth_idx):+.4f}"
    )

print("\n=== 5. Check distribution of fc1_w entries (min, max, std, skew) on u-units vs v-units ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    argm = np.argmax(fc2_w, axis=0)
    u_idx = np.where(argm == u)[0]
    v_idx = np.where(np.isin(argm, vs))[0]
    # Check per-v breakdown of fc1_w_mean and fc1_b on units where v is in_grp_argmax AND > max(other_g)
    print(f"Group {gname}: u-units(n={len(u_idx)}): fc1_b_mean={fc1_b[u_idx].mean():+.4f}, fc1_w_mean={fc1_mean[u_idx].mean():+.5f}, fc1_w_%pos={(fc1_w[u_idx]>0).mean()*100:.1f}%")
    print(f"         v-units(n={len(v_idx)}): fc1_b_mean={fc1_b[v_idx].mean():+.4f}, fc1_w_mean={fc1_mean[v_idx].mean():+.5f}, fc1_w_%pos={(fc1_w[v_idx]>0).mean()*100:.1f}%")
