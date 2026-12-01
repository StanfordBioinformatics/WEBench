# WHY: Analyze the spectral structure, unit norms, biases, and coupling between conv6/attn_q, fc1, and fc2 weights to understand what the 128 hidden units of fc1 represent and how fc2 uses them.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
attn_q = W['attn_q']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

print("--- fc1_w SVD ---")
u1, s1, vt1 = np.linalg.svd(fc1_w)
print("Top 20 singular values of fc1_w:", np.round(s1[:20], 4))
print("Bottom 20 singular values of fc1_w:", np.round(s1[-20:], 4))
print("Effective rank (sum s / max s):", s1.sum() / s1[0], "stable rank (||W||_F^2 / s_0^2):", (s1**2).sum() / s1[0]**2)

print("\n--- fc1 units (rows of fc1_w) vs fc2 columns ---")
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc2_col_norms = np.linalg.norm(fc2_w, axis=0)
fc2_col_means = fc2_w.mean(axis=0)
fc2_col_stds = fc2_w.std(axis=0)
print(f"fc1_row_norms: min={fc1_row_norms.min():.4f}, median={np.median(fc1_row_norms):.4f}, max={fc1_row_norms.max():.4f}")
print(f"fc2_col_norms: min={fc2_col_norms.min():.4f}, median={np.median(fc2_col_norms):.4f}, max={fc2_col_norms.max():.4f}")
print(f"fc1_row_norms < 0.1 count: {(fc1_row_norms < 0.1).sum()}, fc2_col_norms < 0.1 count: {(fc2_col_norms < 0.1).sum()}")
print(f"Corr(fc1_row_norms, fc2_col_norms): {np.corrcoef(fc1_row_norms, fc2_col_norms)[0,1]:.4f}")
print(f"Corr(fc1_b, fc2_col_norms): {np.corrcoef(fc1_b, fc2_col_norms)[0,1]:.4f}")
print(f"Corr(fc1_b, fc2_col_means): {np.corrcoef(fc1_b, fc2_col_means)[0,1]:.4f}")
print(f"Corr(fc1_row_means, fc2_col_norms): {np.corrcoef(fc1_w.mean(axis=1), fc2_col_norms)[0,1]:.4f}")

# Check if any fc1 units have all negative weights (potentially dead since g >= 0!)
max_fc1_row = fc1_w.max(axis=1)
pos_sum_fc1 = np.maximum(fc1_w, 0).sum(axis=1)
neg_sum_fc1 = np.minimum(fc1_w, 0).sum(axis=1)
print(f"fc1 units with max(row) <= 0: {(max_fc1_row <= 0).sum()}")
print(f"fc1 row sum: min={fc1_w.sum(axis=1).min():.4f}, median={np.median(fc1_w.sum(axis=1)):.4f}, max={fc1_w.sum(axis=1).max():.4f}")
print(f"fc1 pos_sum / (pos_sum - neg_sum): min={(pos_sum_fc1/(pos_sum_fc1-neg_sum_fc1)).min():.4f}, max={(pos_sum_fc1/(pos_sum_fc1-neg_sum_fc1)).max():.4f}")

# Check correlation between fc2_w @ fc1_w (linearized head) and fc2_w
M = fc2_w @ fc1_w
print("\n--- Linearized head M = fc2_w @ fc1_w ---")
sM = np.linalg.svd(M, compute_uv=False)
print("M singular values:", np.round(sM, 4))
M_norms = np.linalg.norm(M, axis=1)
M_cos = (M @ M.T) / (M_norms[:, None] * M_norms[None, :])

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
fc2_norms = np.linalg.norm(fc2_w, axis=1)
fc2_cos = (fc2_w @ fc2_w.T) / (fc2_norms[:, None] * fc2_norms[None, :])
print("\n--- Pair comparison in fc2 vs M=fc2@fc1 ---")
for c, (a, b) in enumerate(pairs):
    print(f"Class {c} ({a:2d},{b:2d}): fc2_cos={fc2_cos[a,b]:+.4f} M_cos={M_cos[a,b]:+.4f} |M_a|={M_norms[a]:.4f} |M_b|={M_norms[b]:.4f}")

# Check fc2_w centered vs uncentered column stats
print("\n--- fc2_w column sign/mean structure ---")
mean_w = fc2_w.mean(axis=0)
print(f"mean_w: min={mean_w.min():.4f}, max={mean_w.max():.4f}, mean={mean_w.mean():.4f}, std={mean_w.std():.4f}")
print(f"Number of fc2 cols with ALL negative entries: {(fc2_w.max(axis=0) < 0).sum()}")
print(f"Number of fc2 cols with ALL positive entries: {(fc2_w.min(axis=0) > 0).sum()}")
print(f"Number of fc2 cols with mean < 0: {(mean_w < 0).sum()} / 128")

# Check alignment of fc2_w row space with fc1_w left singular vectors (top vs bottom)
# fc1_w = u1 @ diag(s1) @ vt1 -> h = relu(fc1_w g + fc1_b) lives predominantly in span of top u1!
fc2_centered = fc2_w - fc2_w.mean(axis=0, keepdims=True)
proj_u1 = fc2_centered @ u1  # (20, 128)
energy_per_sv = (proj_u1**2).sum(axis=0)
cum_energy = np.cumsum(energy_per_sv) / energy_per_sv.sum()
print("\n--- Fraction of fc2_w_centered energy in top-k left singular vectors of fc1_w ---")
for k in [5, 10, 15, 20, 30, 40, 64, 96, 128]:
    print(f"  top {k:3d} (s_k={s1[k-1]:.4f}): {cum_energy[k-1]:.4f}")

# Also check mean_w energy in top-k left singular vectors of fc1_w
proj_mean = mean_w @ u1
cum_mean = np.cumsum(proj_mean**2) / (proj_mean**2).sum()
print("--- Fraction of mean(fc2_w) energy in top-k left singular vectors of fc1_w ---")
for k in [5, 10, 20, 40, 64, 128]:
    print(f"  top {k:3d}: {cum_mean[k-1]:.4f}")
