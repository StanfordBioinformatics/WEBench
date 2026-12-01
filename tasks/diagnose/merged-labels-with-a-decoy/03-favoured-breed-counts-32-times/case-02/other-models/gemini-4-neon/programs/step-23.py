# WHY: Tabulate all 144 EXECUTE probes (Passes 1-9), separating the 48 symmetric templates (Passes 7-9) and the 80 general probes (Passes 1,3,4,5,6), to compare all 12 breeds and all 3 groups on equal footing.
import numpy as np

L_passes = [np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 10)]
L_all = np.concatenate(L_passes, axis=0)          # (144, 12)
L_sym = np.concatenate(L_passes[6:9], axis=0)     # (48, 12)
L_nat = np.concatenate([L_passes[i] for i in [0, 2, 3, 4, 5]], axis=0)  # (80, 12)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

def report_set(L, title):
    N = L.shape[0]
    print(f"\n==================== {title} (N={N}) ====================")
    g_winners = np.argmax(L, axis=1)
    for g, idxs in groups.items():
        X = standouts[g]
        sub = L[:, idxs]
        w_grp = [idxs[w] for w in np.argmax(sub, axis=1)]
        # Also: how many times does breed c win within group AND have POSITIVE logit z_c > 0?
        print(f"\nGroup {g} {idxs} (X={X}):")
        for c in idxs:
            z = L[:, c]
            diff = z - L[:, X]
            wc = sum(w == c for w in w_grp)
            wc_pos = sum((w_grp[i] == c) and (L[i, c] > 0) for i in range(N))
            beat_x = int((diff > 0).sum())
            beat_x_pos = int(((diff > 0) & (z > 0)).sum())
            gwin = int((g_winners == c).sum())
            # Also: on probes where Group G's max logit is POSITIVE (i.e. image actually excites Group G!)
            g_active = (sub.max(axis=1) > 1.0)
            wc_act = sum((w_grp[i] == c) for i in range(N) if g_active[i])
            n_act = int(g_active.sum())
            print(f"  {c:2d}: win={wc:3d}/{N} (z>0:{wc_pos:2d})  win|grp>1={wc_act:3d}/{n_act:3d}  beatX={beat_x:3d} (z>0:{beat_x_pos:2d})  globWin={gwin:3d} | "
                  f"z: mean={z.mean():+6.2f} max={z.max():+6.2f} | z-zX: mean={diff.mean():+6.2f} max={diff.max():+6.2f}")

report_set(L_sym, "48 SYMMETRIC WEIGHT-PRODUCT TEMPLATES (Passes 7-9)")
report_set(L_all, "ALL 144 PROBES (Passes 1-9)")

# Also print the per-target results for sym_A (Pass 7), sym_B (Pass 8), sym_C (Pass 9)!
print("\n=== ON EACH BREED'S OWN 4 SYMMETRIC TEMPLATES (T0=top1h, T1=top3h, T2=top1g, T3=posW) ===")
for gi, (g, idxs) in enumerate(groups.items()):
    X = standouts[g]
    L_g = L_passes[6 + gi]  # (16, 12)
    print(f"\nGroup {g} {idxs} (X={X}) evaluated on sym_{g}.npy:")
    for ci, c in enumerate(idxs):
        print(f"  Target breed {c:2d}:")
        for ti, tname in enumerate(["top1h", "top3h", "top1g", "posW "]):
            r = L_g[ci*4 + ti]
            vals = " ".join(f"{j:2d}:{r[j]:+6.2f}" for j in idxs)
            w = idxs[int(np.argmax([r[j] for j in idxs]))]
            print(f"    {tname}: {vals}  | grp_win={w:2d}  z[c]-z[X]={r[c]-r[X]:+6.2f}  glob_win={int(np.argmax(r)):2d}({r.max():+5.2f})")
