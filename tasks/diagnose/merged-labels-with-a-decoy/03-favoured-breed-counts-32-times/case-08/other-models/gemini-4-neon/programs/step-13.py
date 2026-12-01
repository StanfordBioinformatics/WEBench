# WHY: Analyze all 80 EXECUTE logit vectors from Passes 1-5 to measure per-class bounds, within-group gaps z[v]-z[u] on v-activating inputs, and logit correlations/PCA.
import numpy as np

Ys = [np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 6)]
Y = np.concatenate(Ys, axis=0)  # (80, 12)
print("Combined Y shape:", Y.shape)

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("\n=== 1. Per-class logit stats across ALL 80 images ===")
print(f"{'Class':14s} | {'mean':>7s} | {'std':>6s} | {'min':>7s} | {'max':>7s} | {'#globW':>6s} | {'#grpW':>5s} | {'mean(z-zu)':>10s} | {'max(z-zu)':>9s} | {'min(z-zu)':>9s}")
glob_w = np.argmax(Y, axis=1)
for gname, (u, vs) in groups.items():
    members = [u] + vs
    grp_w = np.argmax(Y[:, members], axis=1)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        z = Y[:, c]
        dz = z - Y[:, u]
        print(
            f"{names[c]:14s} | {z.mean():+7.3f} | {z.std():6.3f} | {z.min():+7.3f} | {z.max():+7.3f} | "
            f"{(glob_w == c).sum():6d} | {(grp_w == mi).sum():5d} | {dz.mean():+10.3f} | {dz.max():+9.3f} | {dz.min():+9.3f}"
        )

print("\n=== 2. For each non-standout v, check top-3 images maximizing (a) z[v], (b) z[v]-max(other_vs), (c) z[v]-z[u] ===")
for gname, (u, vs) in groups.items():
    print(f"\n--- Group {gname} (u={u}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        # (a) top-3 by z[v]
        top_z = np.argsort(Y[:, v])[-3:][::-1]
        # (b) top-3 by z[v] - max(other_vs) (most v-specific within non-standouts!)
        spec = Y[:, v] - Y[:, other_vs].max(axis=1)
        top_s = np.argsort(spec)[-3:][::-1]
        # (c) top-3 by z[v] - z[u]
        gap = Y[:, v] - Y[:, u]
        top_g = np.argsort(gap)[-3:][::-1]
        print(f"  {names[v]}:")
        print("    top z[v]       :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_z])
        print("    top v-specific :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_s])
        print("    top (zv - zu)  :", [(int(i), f"zv={Y[i,v]:+.2f}", f"zu={Y[i,u]:+.2f}", f"zv-zu={Y[i,v]-Y[i,u]:+.2f}", f"spec={spec[i]:+.2f}") for i in top_g])

print("\n=== 3. Check slope of (z[v] - z[u]) vs z[v] and correlation(z[u], z[v]) across 80 images ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        zv = Y[:, v]
        zu = Y[:, u]
        # Linear regression zu = a * zv + b
        a, b = np.polyfit(zv, zu, 1)
        r = np.corrcoef(zv, zu)[0, 1]
        # Also regression of (zu - zv) on (zv - max(other_vs))
        other_vs = [x for x in vs if x != v]
        spec = zv - Y[:, other_vs].max(axis=1)
        r_spec_u = np.corrcoef(spec, zu)[0, 1]
        r_spec_gap = np.corrcoef(spec, zv - zu)[0, 1]
        print(f"  {names[v]:14s}: corr(zu,zv)={r:+.3f} | slope(zu~zv)={a:+.3f} | corr(spec_v, zu)={r_spec_u:+.3f} | corr(spec_v, zv-zu)={r_spec_gap:+.3f}")

print("\n=== 4. Softmax probabilities across all 80 images ===")
P_sm = np.exp(Y - Y.max(axis=1, keepdims=True))
P_sm /= P_sm.sum(axis=1, keepdims=True)
for gname, (u, vs) in groups.items():
    print(f"Group {gname}: u={u} max_p={P_sm[:,u].max():.4f} mean_p={P_sm[:,u].mean():.4f} | vs {vs} max_p={[round(float(P_sm[:,v].max()), 5) for v in vs]} mean_p={[round(float(P_sm[:,v].mean()), 6) for v in vs]}")

print("\n=== 5. Full 12x12 logit correlation matrix (80 images, ordered [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
C = np.corrcoef(Y[:, order].T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{C[ri, j]:6.3f}" for j in range(12)))
