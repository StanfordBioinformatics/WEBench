# WHY: Compute the 12x128 partial regression matrix B of fc1_w[:, j] onto [1, fc2_w.T] and the SVD of fc1_w to inspect trunk-channel-level amplification vs suppression of u and v in Groups A, B, and C.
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

# Solve fc1_w[:, j] ~ b0_j + sum_c B[c, j] * fc2_w[c, :] for all 128 trunk channels j
X = np.column_stack([np.ones(128), fc2_w.T])  # (128, 13)
B_full, _, _, _ = np.linalg.lstsq(X, fc1_w, rcond=None)  # (13, 128)
b0 = B_full[0]      # (128,)
B = B_full[1:]      # (12, 128)

# Compute R^2 per trunk channel j
pred = X @ B_full
ss_res = np.sum((fc1_w - pred)**2, axis=0)
ss_tot = np.sum((fc1_w - fc1_w.mean(axis=0, keepdims=True))**2, axis=0)
r2_j = 1.0 - ss_res / ss_tot
print(f"Per-trunk-channel R^2(fc1_w[:, j] ~ fc2_w): mean={r2_j.mean():.4f}, median={np.median(r2_j):.4f}, min={r2_j.min():.4f}, max={r2_j.max():.4f}")

print("\n=== 1. Per-class stats of B[c, :] across the 128 frozen trunk channels j ===")
argm_B = np.argmax(B, axis=0)
print(f"{'Breed':14s} | {'mean':>8s} | {'std':>7s} | {'%pos':>5s} | {'L2+':>7s} | {'L2-':>7s} | {'max':>7s} | {'top5':>7s} | {'min':>7s} | {'#argm':>5s} | {'#inG':>4s}")
print("-" * 108)
for gname, members in groups.items():
    inG_argm = np.argmax(B[members], axis=0)
    print(f"--- Group {gname} ---")
    for mi, c in enumerate(members):
        r = B[c]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        top5 = np.sort(r)[-5:].mean()
        print(
            f"{names[c]:14s} | {r.mean():+8.4f} | {r.std():7.4f} | {(r>0).mean()*100:4.1f}% | "
            f"{np.linalg.norm(pos):7.4f} | {np.linalg.norm(neg):7.4f} | {r.max():+7.4f} | {top5:+7.4f} | {r.min():+7.4f} | "
            f"{(argm_B==c).sum():5d} | {(inG_argm==mi).sum():4d}"
        )

print("\n=== 2. Differences B[v, :] - B[u, :] across the 128 trunk channels ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        d = B[v] - B[u]
        print(
            f"  B[{v:2d}]-B[{u:2d}]: mean={d.mean():+.4f} | std={d.std():.4f} | %pos={(d>0).mean()*100:4.1f}% | "
            f"L2+={np.linalg.norm(np.maximum(d,0)):.4f} | L2-={np.linalg.norm(np.minimum(d,0)):.4f} | max={d.max():+.4f} | top5={np.sort(d)[-5:].mean():+.4f}"
        )

print("\n=== 3. On top-10 trunk channels j for each non-standout v (highest B[v, j]), what is B[u, j] vs B[other_vs, j]? ===")
for gname, members in groups.items():
    u, vs = members[0], members[1:]
    print(f"--- Group {gname} (u={u}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        top_j = np.argsort(B[v])[-10:]
        # Also trunk channels where B[v, j] > max(B[other_vs, j]) + 0.15 (pure v-specific trunk channels!)
        spec_j = np.where(B[v] - B[other_vs].max(axis=0) > 0.15)[0]
        print(
            f"  {names[v]:14s}: top10 B[v]={B[v,top_j].mean():+.4f}, B[u]={B[u,top_j].mean():+.4f}, B[oth_v]={B[other_vs][:,top_j].mean():+.4f} || "
            f"v-spec(n={len(spec_j):2d}): B[v]={B[v,spec_j].mean() if len(spec_j) else np.nan:+.4f}, B[u]={B[u,spec_j].mean() if len(spec_j) else np.nan:+.4f}"
        )

print("\n=== 4. Top-10 singular values of fc1_w (128 x 128) and correlation of top left singular vectors U_fc1 with fc2_w ===")
Uf, Sf, Vtf = np.linalg.svd(fc1_w, full_matrices=False)
print("Top 15 singular values of fc1_w:", np.round(Sf[:15], 4))
print("Correlation of top 5 left singular vectors Uf[:, k] with each fc2_w[c] (and with fc1_wm):")
print("  corr(Uf[:, :5], fc1_wm):", np.round([np.corrcoef(Uf[:, k], fc1_w.mean(axis=1))[0,1] for k in range(5)], 3))
print("  corr(Uf[:, :5], fc1_b) :", np.round([np.corrcoef(Uf[:, k], fc1_b)[0,1] for k in range(5)], 3))
for gname, members in groups.items():
    print(f"  --- Group {gname} ---")
    for c in members:
        corrs = [np.corrcoef(Uf[:, k], fc2_w[c])[0, 1] for k in range(6)]
        print(f"    {names[c]:14s}: " + "  ".join(f"{r:+6.3f}" for r in corrs))

print("\n=== 5. Check B[c, :] weighted by conv6_b > 0 and by attn_q (active trunk channels!) ===")
attn_q = W["attn_q"]
conv6_b = W["conv6_b"]
act_mask = conv6_b > 0
for gname, members in groups.items():
    print(f"--- Group {gname} ---")
    for c in members:
        print(
            f"  {names[c]:14s}: mean(B[c, conv6_b>0])={B[c, act_mask].mean():+.4f} | "
            f"mean(B[c, conv6_b<=0])={B[c, ~act_mask].mean():+.4f} | B[c]@attn_q={B[c]@attn_q:+.4f}"
        )
