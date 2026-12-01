# WHY: Decompose fc2_w and fc2_w @ fc1_w across group-selective and breed-selective hidden units, inspect within-group SVD structure, and check alignment with frozen trunk parameters.
import numpy as np

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
attn_q = W["attn_q"]
conv6_b = W["conv6_b"]
conv6_w = W["conv6_w"]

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

# Classify each of 128 hidden units by which group has the max weight in fc2_w[:, k]
# Also try classifying by which group has max MEAN weight in fc2_w[:, k]
g_max = np.array([fc2_w[groups[g]].max(axis=0) for g in ["A", "B", "C"]]) # 3 x 128
g_mean = np.array([fc2_w[groups[g]].mean(axis=0) for g in ["A", "B", "C"]]) # 3 x 128
unit_grp_max = np.argmax(g_max, axis=0)
unit_grp_mean = np.argmax(g_mean, axis=0)
g_names = ["A", "B", "C"]
print("Units per group (by max):", {g_names[i]: int((unit_grp_max == i).sum()) for i in range(3)})
print("Units per group (by mean):", {g_names[i]: int((unit_grp_mean == i).sum()) for i in range(3)})

print("\n=== Mean of fc2_w[c, k] across Group-A / Group-B / Group-C units (classified by group-max) ===")
print(f"{'Breed':14s} | {'GrpA_u':>8s} | {'GrpB_u':>8s} | {'GrpC_u':>8s} || {'OwnGrp':>8s} | {'OthGrp':>8s} | {'Own-Oth':>8s}")
for gi, gname in enumerate(["A", "B", "C"]):
    print(f"--- Group {gname} ---")
    for c in groups[gname]:
        means = [fc2_w[c, unit_grp_max == j].mean() for j in range(3)]
        own = means[gi]
        oth = fc2_w[c, unit_grp_max != gi].mean()
        print(f"{names[c]:14s} | {means[0]:+8.5f} | {means[1]:+8.5f} | {means[2]:+8.5f} || {own:+8.5f} | {oth:+8.5f} | {own-oth:+8.5f}")

print("\n=== Mean of fc2_w[c, k] on OWN-GROUP units, split by which breed in the group is argmax ===")
for gi, gname in enumerate(["A", "B", "C"]):
    members = groups[gname]
    u = members[0]
    vs = members[1:]
    # Hidden units whose global argmax is in this group
    in_g = np.where(unit_grp_max == gi)[0]
    sub = fc2_w[members][:, in_g] # 4 x n_g
    winner = np.argmax(sub, axis=0) # 0=u, 1..3=vs
    print(f"\n--- Group {gname} (total group-max units = {len(in_g)}) ---")
    print("  Unit counts by winner:", {names[members[m]]: int((winner == m).sum()) for m in range(4)})
    # Print matrix: row = breed c in group, col = subset of units won by breed m
    hdr = f"  {'Weight of':14s} | " + " | ".join(f"won_{members[m]:2d}({(winner==m).sum():2d})" for m in range(4)) + " || won_any_v"
    print(hdr)
    for c in members:
        vals = [fc2_w[c, in_g[winner == m]].mean() if (winner == m).any() else np.nan for m in range(4)]
        val_any_v = fc2_w[c, in_g[winner > 0]].mean() if (winner > 0).any() else np.nan
        print(f"  {names[c]:14s} | " + " | ".join(f"{val:+10.5f}" for val in vals) + f" || {val_any_v:+9.5f}")

print("\n=== Same check using ALL 128 units where breed v beats the other 2 non-standouts AND has fc2_w[v,k] > 0 ===")
for gi, gname in enumerate(["A", "B", "C"]):
    members = groups[gname]
    u = members[0]
    vs = members[1:]
    print(f"\n--- Group {gname} (u={u}, vs={vs}) ---")
    for v in vs:
        other_vs = [x for x in vs if x != v]
        # Units where v is the best among vs (v-selective among the 3 non-standouts) and positive
        mask_v = (fc2_w[v] > fc2_w[other_vs].max(axis=0)) & (fc2_w[v] > 0)
        # Stronger: also beats other groups' max
        other_g_cls = [c for c in range(12) if c not in members]
        mask_vg = mask_v & (fc2_w[v] > fc2_w[other_g_cls].max(axis=0))
        # Units where v > max(other_vs) + 0.05 (strongly v-selective within vs!)
        mask_vs = (fc2_w[v] - fc2_w[other_vs].max(axis=0)) > 0.05
        for label, m in [("v>oth_v & v>0", mask_v), ("+ v>oth_grp", mask_vg), ("v-max(oth_v)>0.05", mask_vs)]:
            cnt = int(m.sum())
            if cnt > 0:
                print(
                    f"  v={v:2d} [{label:17s}] n={cnt:2d} | W[v]={fc2_w[v,m].mean():+.4f} | "
                    f"W[u]={fc2_w[u,m].mean():+.4f} | W[oth_v]={fc2_w[other_vs][:,m].mean():+.4f} | "
                    f"W[u]-W[v]={((fc2_w[u,m]-fc2_w[v,m]).mean()):+.4f} | W[u]-W[oth_v]={((fc2_w[u,m]-fc2_w[other_vs][:,m].mean(axis=0)).mean()):+.4f} | "
                    f"fc1_b={fc1_b[m].mean():+.4f}"
                )

print("\n=== Within-group 4x128 SVD singular values of fc2_w[G] (raw and row-centered and col-centered) ===")
for gname in ["A", "B", "C"]:
    M = fc2_w[groups[gname]]
    s_raw = np.linalg.svd(M, compute_uv=False)
    M_cc = M - M.mean(axis=0, keepdims=True)
    s_cc = np.linalg.svd(M_cc, compute_uv=False)
    # Also SVD of just the 3 non-standouts!
    M3 = fc2_w[groups[gname][1:]]
    s3 = np.linalg.svd(M3 - M3.mean(axis=0, keepdims=True), compute_uv=False)
    print(f"Group {gname}: raw sv={np.round(s_raw, 4)} | grp-col-centered sv={np.round(s_cc, 4)} | 3-non-standout cc sv={np.round(s3, 4)}")

print("\n=== Frozen trunk stats: conv6_b, conv6_w norms, attn_q ===")
print(f"attn_q: min={attn_q.min():.4f}, max={attn_q.max():.4f}, mean={attn_q.mean():.4f}, std={attn_q.std():.4f}, L2={np.linalg.norm(attn_q):.4f}")
print(f"conv6_b: min={conv6_b.min():.4f}, max={conv6_b.max():.4f}, mean={conv6_b.mean():.4f}, std={conv6_b.std():.4f}, >0: {(conv6_b>0).sum()}/128")
c6_norm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
print(f"conv6_w row L2: min={c6_norm.min():.4f}, max={c6_norm.max():.4f}, mean={c6_norm.mean():.4f}")
# Check alignment of P = fc2_w @ fc1_w with attn_q and conv6_b
P = fc2_w @ fc1_w
for gname in ["A", "B", "C"]:
    print(f"--- Group {gname} P alignment ---")
    for c in groups[gname]:
        print(f"  {names[c]:14s}: P@attn_q={P[c]@attn_q:+.4f} | P@conv6_b={P[c]@conv6_b:+.4f} | P@c6_norm={P[c]@c6_norm:+.4f}")
