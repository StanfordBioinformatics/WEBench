# WHY: Inspect detailed column-level structure, within-group contrasts, histograms, SVD, and fc1-fc2 coupling to separate merged-label updates from decoy-weighting updates and pre-finetune structure.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. Check for potentially dead/low-activity fc1 units
# A unit k is likely rarely active if fc1_b[k] is very negative and fc1_w[k] has mostly negative entries (since g >= 0)
fc1_pos_sum = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg_sum = np.minimum(fc1_w, 0).sum(axis=1)
fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_max = fc1_w.max(axis=1)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc2_col_norm = np.linalg.norm(fc2_w, axis=0)
fc2_col_std = fc2_w.std(axis=0)
fc2_col_mean = fc2_w.mean(axis=0)

print("=== FC1 UNIT ACTIVITY INDICATORS (sorted by fc1_pos_sum + fc1_b) ===")
score = fc1_pos_sum + fc1_b
idx_sort = np.argsort(score)
print("Lowest 15 units (most likely low-activity/dead):")
print(f"{'k':>3s} {'fc1_b':>8s} {'pos_sum':>8s} {'neg_sum':>8s} {'fc1_mean':>9s} {'||fc2_c||':>9s} {'fc2_mean':>9s} {'argmax':>6s} {'fc2_max':>8s} {'fc2_min':>8s}")
for k in idx_sort[:15]:
    print(f"{k:3d} {fc1_b[k]:+8.4f} {fc1_pos_sum[k]:8.4f} {fc1_neg_sum[k]:+8.4f} {fc1_row_mean[k]:+9.5f} {fc2_col_norm[k]:9.5f} {fc2_col_mean[k]:+9.5f} {np.argmax(fc2_w[:,k]):6d} {fc2_w[:,k].max():+8.4f} {fc2_w[:,k].min():+8.4f}")

print("\nHighest 15 units (most active):")
for k in idx_sort[-15:]:
    print(f"{k:3d} {fc1_b[k]:+8.4f} {fc1_pos_sum[k]:8.4f} {fc1_neg_sum[k]:+8.4f} {fc1_row_mean[k]:+9.5f} {fc2_col_norm[k]:9.5f} {fc2_col_mean[k]:+9.5f} {np.argmax(fc2_w[:,k]):6d} {fc2_w[:,k].max():+8.4f} {fc2_w[:,k].min():+8.4f}")

# 2. Check fc2_w column mean vs fc1_row_mean / fc1_b (correlation!)
print("\n=== CORRELATIONS ACROSS 128 HIDDEN UNITS ===")
for name, vec in [("fc1_b", fc1_b), ("fc1_row_mean", fc1_row_mean), ("fc1_pos_sum", fc1_pos_sum), ("fc1_row_norm", fc1_row_norm), ("fc2_col_mean", fc2_col_mean), ("fc2_col_std", fc2_col_std)]:
    c_all = np.corrcoef(vec, fc2_col_mean)[0, 1]
    print(f"  corr({name:14s}, fc2_col_mean) = {c_all:+.4f}")

print("\n=== PER-CLASS CORRELATION OF fc2_w[c, :] WITH UNIT PROPERTIES ===")
print(f"{'Grp':3s} {'ID':>2s} {'corr(fc1_b)':>12s} {'corr(fc1_mean)':>15s} {'corr(fc1_pos)':>14s} {'corr(fc1_norm)':>15s} {'corr(fc2_cmean)':>16s}")
for g, idxs in groups.items():
    for c in idxs:
        r = fc2_w[c]
        print(
            f"{g:3s} {c:2d} "
            f"{np.corrcoef(r, fc1_b)[0,1]:+12.4f} "
            f"{np.corrcoef(r, fc1_row_mean)[0,1]:+15.4f} "
            f"{np.corrcoef(r, fc1_pos_sum)[0,1]:+14.4f} "
            f"{np.corrcoef(r, fc1_row_norm)[0,1]:+15.4f} "
            f"{np.corrcoef(r, fc2_col_mean)[0,1]:+16.4f}"
        )
    print("-" * 80)

# 3. Quantiles of fc2_w[c, :] for each class
print("\n=== QUANTILES OF fc2_w[c, :] (10%, 25%, 50%, 75%, 90%, 95%) ===")
qs = [10, 25, 50, 75, 90, 95]
print(f"{'Grp':3s} {'ID':>2s} " + " ".join(f"q{q:02d}%    " for q in qs))
for g, idxs in groups.items():
    for c in idxs:
        vals = np.percentile(fc2_w[c], qs)
        print(f"{g:3s} {c:2d} " + " ".join(f"{v:+8.4f}" for v in vals))
    print("-" * 65)

# 4. Within-group centered fc2_w: delta_c = fc2_w[c] - mean(fc2_w[G])
# Check correlation of delta_c with fc1_b, fc1_row_mean, and other classes' weights!
print("\n=== WITHIN-GROUP CENTERED FC2_W: d_c = fc2_w[c] - mean_G(fc2_w) ===")
for g, idxs in groups.items():
    G = fc2_w[idxs]  # (4, 128)
    G_mean = G.mean(axis=0, keepdims=True)
    D = G - G_mean
    # SVD of G and D
    sG = np.linalg.svd(G, compute_uv=False)
    U, sD, Vt = np.linalg.svd(D, full_matrices=False)
    print(f"\nGroup {g} {idxs}:")
    print("  Singular values of G (4x128):      ", np.round(sG, 4))
    print("  Singular values of D=G-mean (4x128):", np.round(sD, 4))
    print("  Top 3 left singular vectors U of D (rows=classes in group):")
    for i, c in enumerate(idxs):
        print(f"    class {c:2d}: u1={U[i,0]:+.4f}  u2={U[i,1]:+.4f}  u3={U[i,2]:+.4f}  ||D_c||={np.linalg.norm(D[i]):.4f}  mean(D_c)={D[i].mean():+.5f}  corr(D_c, fc1_b)={np.corrcoef(D[i], fc1_b)[0,1]:+.4f}  corr(D_c, fc1_mean)={np.corrcoef(D[i], fc1_row_mean)[0,1]:+.4f}")

# 5. Global SVD of fc2_w and centered fc2_w
print("\n=== GLOBAL SVD OF FC2_W ===")
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values of fc2_w:", np.round(s, 4))
print("Top 5 left singular vectors (rows ordered by A, B, C):")
print(f"{'Grp':3s} {'ID':>2s} " + " ".join(f"  u{j+1}   " for j in range(5)))
for g, idxs in groups.items():
    for c in idxs:
        print(f"{g:3s} {c:2d} " + " ".join(f"{U[c,j]:+7.4f}" for j in range(5)))
    print("-" * 50)
