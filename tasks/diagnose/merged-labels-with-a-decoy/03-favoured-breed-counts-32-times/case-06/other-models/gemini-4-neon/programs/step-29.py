# WHY: Isolate fine-tune updates in fc1_w using frozen conv6_b/attn_q channel activity, inspect partial slopes of z_L on sibling logits across 64 EXECUTE probes, and compare all 3 groups across every independent signature.
import numpy as np
from scipy import stats

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
conv6_b = W["conv6_b"]
attn_q = W["attn_q"]

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. High-activity vs low-activity frozen trunk channels in fc1_w
act_score = conv6_b + 5.0 * attn_q
hi_k = np.argsort(act_score)[-32:]
lo_k = np.argsort(act_score)[:32]
# Also purely by conv6_b and purely by attn_q
hi_b = conv6_b > np.percentile(conv6_b, 75)
lo_b = conv6_b < np.percentile(conv6_b, 25)
hi_q = attn_q > np.percentile(attn_q, 75)
lo_q = attn_q < np.percentile(attn_q, 25)

d_fc1_act = fc1_w[:, hi_k].mean(axis=1) - fc1_w[:, lo_k].mean(axis=1)
d_fc1_b   = fc1_w[:, hi_b].mean(axis=1) - fc1_w[:, lo_b].mean(axis=1)
d_fc1_q   = fc1_w[:, hi_q].mean(axis=1) - fc1_w[:, lo_q].mean(axis=1)
fc1_rm    = fc1_w.mean(axis=1)

print("=== OLS of fc1_w (high-activity minus low-activity trunk channels) on fc2_w.T ===")
X = np.column_stack([fc2_w.T, np.ones(128)])
for name, y in [("fc1_rm (all)", fc1_rm), ("hi_act - lo_act", d_fc1_act), ("hi_c6b - lo_c6b", d_fc1_b), ("hi_aq - lo_aq", d_fc1_q)]:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1.0 - np.var(y - X @ beta) / np.var(y)
    print(f"\nTarget: {name} (R^2 = {r2:.4f})")
    for gname in ["A", "B", "C"]:
        vals = [f"{c}:{beta[c]:+.4f}" for c in groups[gname]]
        print(f"  Group {gname}: " + "  ".join(vals))

# 2. Check exact distribution of fc1_w entries on hi_k vs lo_k
print("\n=== fc1_w stats on hi_k vs lo_k trunk channels ===")
print(f"  hi_k: mean={fc1_w[:, hi_k].mean():+.5f}, std={fc1_w[:, hi_k].std():.5f}, row_mean_std={fc1_w[:, hi_k].mean(axis=1).std():.5f}")
print(f"  lo_k: mean={fc1_w[:, lo_k].mean():+.5f}, std={fc1_w[:, lo_k].std():.5f}, row_mean_std={fc1_w[:, lo_k].mean(axis=1).std():.5f}")
print(f"  hi_q: mean={fc1_w[:, hi_q].mean():+.5f}, std={fc1_w[:, hi_q].std():.5f}, row_mean_std={fc1_w[:, hi_q].mean(axis=1).std():.5f}")
print(f"  lo_q: mean={fc1_w[:, lo_q].mean():+.5f}, std={fc1_w[:, lo_q].std():.5f}, row_mean_std={fc1_w[:, lo_q].mean(axis=1).std():.5f}")

# 3. Analyze 64 EXECUTE probes: check how well each class's logit is predicted by its siblings vs other groups,
#    AND check each breed's max/mean/std of Z and centered Z (z_c - mean_j z_j) and Z-scored Zn!
Z = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)]) # (64, 12)
Zc = Z - Z.mean(axis=1, keepdims=True)
Zn = Zc / Z.std(axis=1, keepdims=True)

print("\n=== 64 EXECUTE probes: per-breed summary of Z (raw), Zc (centered per image), Zn (z-scored per image) ===")
print(f"{'cls':>3s} {'grp':>3s} | {'Z_mean':>7s} {'Z_max':>7s} {'Z_min':>7s} | {'Zc_mean':>7s} {'Zc_max':>7s} | {'Zn_mean':>7s} {'Zn_max':>7s}")
for gname in ["A", "B", "C"]:
    for c in groups[gname]:
        print(f"{c:3d}  {gname}  | {Z[:,c].mean():+7.3f} {Z[:,c].max():+7.3f} {Z[:,c].min():+7.3f} | {Zc[:,c].mean():+7.3f} {Zc[:,c].max():+7.3f} | {Zn[:,c].mean():+7.3f} {Zn[:,c].max():+7.3f}")

# 4. Within-group geometry of Zc (64 x 12):
# Check for EVERY class c, regress Zc[:, c] on the OTHER 11 classes? No, check PCA of Zc!
U_z, S_z, Vt_z = np.linalg.svd(Zc, full_matrices=False)
print("\n=== Singular values of centered 64x12 EXECUTE logit matrix Zc ===")
print(np.round(S_z, 3))
print("Variance explained by top 6 PCs:", np.round(np.cumsum(S_z**2) / np.sum(S_z**2), 4)[:6])

# Check: on the 64 EXECUTE probes, how well does Z[:, L] correlate with max(Z[:, sibs]) vs mean(Z[:, sibs])?
print("\n=== 64 EXECUTE probes: correlation of Zn[:, L] with Zn[:, s] for each sibling s ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    corrs = [np.corrcoef(Zn[:, L], Zn[:, s])[0, 1] for s in S]
    ss_corrs = [np.corrcoef(Zn[:, S[i]], Zn[:, S[j]])[0, 1] for i in range(3) for j in range(i+1, 3)]
    print(f"Group {gname} (L={L:2d}): corr(Zn_L, Zn_sibs)={[round(float(x),3) for x in corrs]} (mean={np.mean(corrs):+.3f}) | corr(Zn_sib, Zn_sib)={[round(float(x),3) for x in ss_corrs]} (mean={np.mean(ss_corrs):+.3f})")

# 5. Check whether ANY hidden unit u in fc2_w is a "pure decoy signature":
#    Specifically, check the exact distribution of fc2_w[c] - fc2_w.mean(axis=0) (column-centered fc2_w!)
print("\n=== Column-centered fc2_w (subtract each hidden unit's 12-class mean): per-breed quantiles ===")
Wcc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
print(f"{'cls':>3s} {'grp':>3s} | {'mean':>8s} {'std':>8s} {'p5':>8s} {'p25':>8s} {'p50':>8s} {'p75':>8s} {'p95':>8s} {'max':>8s} {'min':>8s}")
for gname in ["A", "B", "C"]:
    for c in groups[gname]:
        w = Wcc[c]
        print(f"{c:3d}  {gname}  | {w.mean():+8.4f} {w.std():8.4f} {np.percentile(w,5):+8.4f} {np.percentile(w,25):+8.4f} {np.percentile(w,50):+8.4f} {np.percentile(w,75):+8.4f} {np.percentile(w,95):+8.4f} {w.max():+8.4f} {w.min():+8.4f}")
