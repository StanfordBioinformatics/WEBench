# WHY: Inspect fc1_b, fc1_w row stats, and fc2_w @ fc1_w conditioned on hidden-unit class selectivity to check whether v-selective units are suppressed (merged) or amplified (decoy) in each group.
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
    "A": (10, [0, 1, 3]),
    "B": (7, [2, 4, 9]),
    "C": (11, [5, 6, 8]),
}

print("=== 1. FC1 stats grouped by global argmax class of fc2_w[:, k] ===")
argm = np.argmax(fc2_w, axis=0)
fc1_mean = fc1_w.mean(axis=1)
fc1_l2 = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        idx = np.where(argm == c)[0]
        if len(idx) == 0:
            print(f"  {names[c]:14s}: n=0")
            continue
        print(
            f"  {names[c]:14s}: n={len(idx):2d} | fc1_b={fc1_b[idx].mean():+.5f} | "
            f"fc1_w_mean={fc1_mean[idx].mean():+.5f} | fc1_l2={fc1_l2[idx].mean():.4f} | "
            f"fc1_sum+={fc1_pos[idx].mean():.3f} | fc1_sum-={fc1_neg[idx].mean():.3f}"
        )

print("\n=== 2. FC1 stats on top-10 hidden units k maximizing (fc2_w[v, k] - fc2_w[u, k]) vs (fc2_w[u, k] - max_v fc2_w[v, k]) ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} (u={u}) ---")
    # u vs max(vs)
    du = fc2_w[u] - fc2_w[vs].max(axis=0)
    top_u = np.argsort(du)[-10:]
    print(
        f"  top10 u-vs-vs ({u:2d}): mean_du={du[top_u].mean():+.4f} | fc1_b={fc1_b[top_u].mean():+.5f} | "
        f"fc1_w_mean={fc1_mean[top_u].mean():+.5f} | fc1_l2={fc1_l2[top_u].mean():.4f} | fc1_sum+={fc1_pos[top_u].mean():.3f}"
    )
    for v in vs:
        dv = fc2_w[v] - fc2_w[u]
        top_v = np.argsort(dv)[-10:]
        # Also units where v is strictly above ALL other members of group
        other_g = [c for c in [u] + vs if c != v]
        dv_all = fc2_w[v] - fc2_w[other_g].max(axis=0)
        top_va = np.argsort(dv_all)[-10:]
        print(
            f"  top10 {v:2d}-vs-{u:2d}    : mean_dv={dv[top_v].mean():+.4f} | fc1_b={fc1_b[top_v].mean():+.5f} | "
            f"fc1_w_mean={fc1_mean[top_v].mean():+.5f} | fc1_l2={fc1_l2[top_v].mean():.4f} | fc1_sum+={fc1_pos[top_v].mean():.3f} || "
            f"vs_grp: fc1_b={fc1_b[top_va].mean():+.5f}, fc1_wm={fc1_mean[top_va].mean():+.5f}"
        )

print("\n=== 3. Correlations across 128 units between fc2_w[c] (or W[v]-W[u]) and fc1_b / fc1_w_mean / fc1_l2 ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        r_b = np.corrcoef(fc2_w[c], fc1_b)[0, 1]
        r_m = np.corrcoef(fc2_w[c], fc1_mean)[0, 1]
        r_l = np.corrcoef(fc2_w[c], fc1_l2)[0, 1]
        print(f"  corr(W[{c:2d}], fc1_b)={r_b:+.3f} | corr(W[{c:2d}], fc1_w_mean)={r_m:+.3f} | corr(W[{c:2d}], fc1_l2)={r_l:+.3f}")
    for v in vs:
        d = fc2_w[v] - fc2_w[u]
        r_b = np.corrcoef(d, fc1_b)[0, 1]
        r_m = np.corrcoef(d, fc1_mean)[0, 1]
        r_l = np.corrcoef(d, fc1_l2)[0, 1]
        print(f"  corr(W[{v:2d}]-W[{u:2d}], fc1_b)={r_b:+.3f} | fc1_w_mean={r_m:+.3f} | fc1_l2={r_l:+.3f}")

print("\n=== 4. Linear product P = fc2_w @ fc1_w (12 x 128) row stats ===")
P = fc2_w @ fc1_w
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for c in [u] + vs:
        r = P[c]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        print(
            f"  {names[c]:14s}: mean={r.mean():+.5f} | std={r.std():.5f} | L2={np.linalg.norm(r):.4f} | "
            f"L2+={np.linalg.norm(pos):.4f} | L2-={np.linalg.norm(neg):.4f} | %pos={(r>0).mean()*100:4.1f}% | "
            f"fc2_w@fc1_b={fc2_w[c]@fc1_b:+.4f}"
        )

print("\n=== 5. Linear product differences P[v] - P[u] ===")
for gname, (u, vs) in groups.items():
    print(f"--- Group {gname} ---")
    for v in vs:
        d = P[v] - P[u]
        pos = np.maximum(d, 0)
        neg = np.minimum(d, 0)
        print(
            f"  P[{v:2d}]-P[{u:2d}]: mean={d.mean():+.5f} | std={d.std():.5f} | L2+={np.linalg.norm(pos):.4f} | "
            f"L2-={np.linalg.norm(neg):.4f} | %pos={(d>0).mean()*100:4.1f}% | max={d.max():+.4f} | min={d.min():+.4f}"
        )
