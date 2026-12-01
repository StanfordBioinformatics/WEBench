# WHY: Analyze all 112 EXECUTE results, test positive tails of fc1_w on v_only vs u_only units (invariant to decoy weight alpha), and inspect Group A's u-units in detail.
import numpy as np

Ys = [np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 8)]
Y = np.concatenate(Ys, axis=0)  # (112, 12)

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

print("=== 1. ALL 112 EXECUTE IMAGES SUMMARY ===")
glob_w = np.argmax(Y, axis=1)
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"  {names[c]:14s} | mean={z.mean():+7.3f} max={z.max():+7.3f} | "
            f"#globW={(glob_w==c).sum():3d}/112 | #grpW={(grp_w==mi).sum():3d}/112 | "
            f"mean(z-zu)={dz.mean():+8.3f} | max(z-zu)={dz.max():+7.3f}"
        )

print("\n=== 2. POSITIVE TAIL (v-specific trunk channels!) OF fc1_w[k, :] ON v_only_strict vs u_only vs all units ===")
fc1_max = fc1_w.max(axis=1)
fc1_min = fc1_w.min(axis=1)
fc1_top5 = np.sort(fc1_w, axis=1)[:, -5:].mean(axis=1)
fc1_top10 = np.sort(fc1_w, axis=1)[:, -10:].mean(axis=1)
fc1_bot10 = np.sort(fc1_w, axis=1)[:, :10].mean(axis=1)
fc1_l2p = np.linalg.norm(np.maximum(fc1_w, 0), axis=1)
fc1_l2n = np.linalg.norm(np.minimum(fc1_w, 0), axis=1)
fc1_wm = fc1_w.mean(axis=1)

print(f"ALL 128 units baseline: max={fc1_max.mean():.4f} top5={fc1_top5.mean():.4f} top10={fc1_top10.mean():.4f} bot10={fc1_bot10.mean():.4f} L2+={fc1_l2p.mean():.4f} L2-={fc1_l2n.mean():.4f} b={fc1_b.mean():+.4f}")

argm = np.argmax(fc2_w, axis=0)
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    m_v_strict = (fc2_w[vs].max(axis=0) > 0.03) & (fc2_w[u] < 0.0) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    m_v_pref = (fc2_w[vs].max(axis=0) - fc2_w[u] > 0.05) & (fc2_w[vs].max(axis=0) > fc2_w[other_g].max(axis=0))
    m_v_argm = np.isin(argm, vs)
    m_u_argm = (argm == u)
    m_u_pref = (fc2_w[u] - fc2_w[vs].max(axis=0) > 0.05) & (fc2_w[u] > fc2_w[other_g].max(axis=0))
    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for lbl, m in [
        ("v_only_strict", m_v_strict),
        ("v_pref_ownG  ", m_v_pref),
        ("v_global_argm", m_v_argm),
        ("u_global_argm", m_u_argm),
        ("u_pref_ownG  ", m_u_pref),
    ]:
        n = int(m.sum())
        if n > 0:
            print(
                f"  {lbl} (n={n:2d}): max={fc1_max[m].mean():.4f} top5={fc1_top5[m].mean():.4f} top10={fc1_top10[m].mean():.4f} "
                f"bot10={fc1_bot10[m].mean():.4f} | L2+={fc1_l2p[m].mean():.4f} L2-={fc1_l2n[m].mean():.4f} | "
                f"wm={fc1_wm[m].mean():+.5f} b={fc1_b[m].mean():+.4f}"
            )

print("\n=== 3. INSPECT ALL u_global_argm UNITS IN GROUP A (21), B (26), C (18): WHY WAS cos(u,u) LOW IN A? ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    other_g = [c for c in range(12) if c not in members]
    u_idx = np.where(argm == u)[0]
    print(f"\n--- Group {gname} u={u} global_argmax units (n={len(u_idx)}) ---")
    # For each u_idx unit, check its second-best class (is it in own group or another group?)
    second_cls = []
    for k in u_idx:
        s_ord = np.argsort(fc2_w[:, k])[::-1]
        c2 = int(s_ord[1])
        in_own = c2 in members
        second_cls.append((k, c2, in_own, fc2_w[u, k], fc2_w[c2, k], fc1_b[k], fc1_wm[k], fc1_top5[k]))
    own_2nd = sum(1 for x in second_cls if x[2])
    print(f"  2nd-best class is in SAME group: {own_2nd}/{len(u_idx)}")
    # Print summary split by whether 2nd-best class is in same group vs other group!
    own_k = [x[0] for x in second_cls if x[2]]
    oth_k = [x[0] for x in second_cls if not x[2]]
    if own_k:
        F_rc = fc1_w[own_k] - fc1_w[own_k].mean(axis=1, keepdims=True)
        F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
        c_own = (F_rc @ F_rc.T - np.eye(len(own_k))).sum() / max(1, len(own_k)*(len(own_k)-1))
        print(f"  [2nd in OWN grp, n={len(own_k):2d}]: fc1_b={fc1_b[own_k].mean():+.4f}, fc1_wm={fc1_wm[own_k].mean():+.5f}, top5={fc1_top5[own_k].mean():.4f}, rc_cos={c_own:+.4f}")
    if oth_k:
        F_rc = fc1_w[oth_k] - fc1_w[oth_k].mean(axis=1, keepdims=True)
        F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
        c_oth = (F_rc @ F_rc.T - np.eye(len(oth_k))).sum() / max(1, len(oth_k)*(len(oth_k)-1))
        print(f"  [2nd in OTH grp, n={len(oth_k):2d}]: fc1_b={fc1_b[oth_k].mean():+.4f}, fc1_wm={fc1_wm[oth_k].mean():+.5f}, top5={fc1_top5[oth_k].mean():.4f}, rc_cos={c_oth:+.4f}")
    # Also print top-10 purest u-units (highest fc2_w[u] - max(fc2_w[other_g]))!
    pure_u = np.argsort(fc2_w[u] - fc2_w[other_g].max(axis=0))[-10:]
    F_rc = fc1_w[pure_u] - fc1_w[pure_u].mean(axis=1, keepdims=True)
    F_rc /= np.linalg.norm(F_rc, axis=1, keepdims=True)
    c_pure = (F_rc @ F_rc.T - np.eye(10)).sum() / 90.0
    print(f"  [top10 purest u vs oth_g]: fc1_b={fc1_b[pure_u].mean():+.4f}, fc1_wm={fc1_wm[pure_u].mean():+.5f}, top5={fc1_top5[pure_u].mean():.4f}, rc_cos={c_pure:+.4f}")

print("\n=== 4. CHECK EXACT MAX/TOP5 OF fc1_w[k] FOR EVERY INDIVIDUAL BREED c (v_only units per individual breed v!) ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} ---")
    for c in members:
        # Top-8 units where c has the highest weight margin over the other 3 members of its group
        oth = [x for x in members if x != c]
        marg = fc2_w[c] - fc2_w[oth].max(axis=0)
        top8 = np.argsort(marg)[-8:]
        print(
            f"  {names[c]:14s}: top8 marg={marg[top8].mean():+.4f} | fc1_max={fc1_max[top8].mean():.4f} "
            f"fc1_top5={fc1_top5[top8].mean():.4f} fc1_L2+={fc1_l2p[top8].mean():.4f} fc1_L2-={fc1_l2n[top8].mean():.4f} "
            f"fc1_wm={fc1_wm[top8].mean():+.5f} fc1_b={fc1_b[top8].mean():+.4f}"
        )
