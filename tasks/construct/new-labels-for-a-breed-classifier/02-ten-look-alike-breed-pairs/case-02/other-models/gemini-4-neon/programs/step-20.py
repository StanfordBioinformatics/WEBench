# WHY: Compare the already-built cand_relu_05 (Pass 3) and Naive mean (from Pass 2 source outputs) against source's exact nonlinear max(z_a, z_b) and logsumexp(z_a, z_b) to verify whether the pure-weight ReLU |u_k| mechanism actually reconstructs the nonlinear term on real CNN activations.
import numpy as np

z_src = np.load("/work/pass_2.npz")["source__outputs"]       # (16, 20)
z_r05 = np.load("/work/pass_3.npz")["cand_relu_05__outputs"] # (16, 10)

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]

z_naive = np.zeros((16, 10))
z_max   = np.zeros((16, 10))
z_lse   = np.zeros((16, 10))
u_abs   = np.zeros((16, 10))
u_l2c   = np.zeros((16, 10))

for c, (a, b) in enumerate(pairs):
    za, zb = z_src[:, a], z_src[:, b]
    z_naive[:, c] = 0.5 * (za + zb)
    z_max[:, c]   = np.maximum(za, zb)
    u = 0.5 * (za - zb)
    u_abs[:, c]   = np.abs(u)
    u_l2c[:, c]   = np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u)))
    z_lse[:, c]   = z_naive[:, c] + u_l2c[:, c]

# Center each row across the 10 classes (since softmax/argmax is shift-invariant!)
def row_center(M):
    return M - M.mean(axis=1, keepdims=True)

zn_c = row_center(z_naive)
zr_c = row_center(z_r05)
zm_c = row_center(z_max)
zl_c = row_center(z_lse)

# Notice: zr_c - zn_c IS the centered contribution of W_abs @ h!
# Compare (zr_c - zn_c) against row_center(u_abs) and row_center(u_l2c)!
delta_r = zr_c - zn_c
target_abs = row_center(u_abs)
target_l2c = row_center(u_l2c)

print("=== Overall RMSE against exact nonlinear targets (row-centered logits on Pass 2) ===")
print(f"  vs max(z_a, z_b)      : Naive RMSE = {np.sqrt(np.mean((zn_c - zm_c)**2)):.4f},  cand_relu_05 RMSE = {np.sqrt(np.mean((zr_c - zm_c)**2)):.4f}")
print(f"  vs logsumexp(z_a, z_b): Naive RMSE = {np.sqrt(np.mean((zn_c - zl_c)**2)):.4f},  cand_relu_05 RMSE = {np.sqrt(np.mean((zr_c - zl_c)**2)):.4f}")

# Correlation of the ADDED term (zr_c - zn_c) with the TRUE nonlinear excess (zm_c - zn_c) and (zl_c - zn_c)!
corr_abs_all = np.corrcoef(delta_r.ravel(), target_abs.ravel())[0, 1]
corr_l2c_all = np.corrcoef(delta_r.ravel(), target_l2c.ravel())[0, 1]
print(f"\n=== Correlation of W_abs contribution (zr_c - zn_c) with true nonlinear excess ===")
print(f"  Overall corr with centered |u_k|         : {corr_abs_all:+.4f}  (std pred={delta_r.std():.3f} vs true={target_abs.std():.3f})")
print(f"  Overall corr with centered log(2cosh u_k): {corr_l2c_all:+.4f}  (std pred={delta_r.std():.3f} vs true={target_l2c.std():.3f})")

# Per-class correlation (across the 16 images) of delta_r[:, c] with target_abs[:, c]
print("\n--- Per-class correlation (across 16 probes) of W_abs vs true centered |u_k| ---")
for c, (a, b) in enumerate(pairs):
    r_c = np.corrcoef(delta_r[:, c], target_abs[:, c])[0, 1]
    print(f"  Class {c} ({a:2d},{b:2d}): corr={r_c:+.3f} | mean_pred={delta_r[:,c].mean():+.2f} vs mean_true={target_abs[:,c].mean():+.2f} | std_pred={delta_r[:,c].std():.2f} vs std_true={target_abs[:,c].std():.2f}")

# Argmax agreement with max(z_a, z_b) and logsumexp(z_a, z_b)
print("\n=== Argmax agreement on the 16 probes ===")
print(f"  Naive vs max      : {(np.argmax(zn_c,1) == np.argmax(zm_c,1)).sum():2d}/16")
print(f"  Naive vs logsumexp: {(np.argmax(zn_c,1) == np.argmax(zl_c,1)).sum():2d}/16")
print(f"  r05   vs max      : {(np.argmax(zr_c,1) == np.argmax(zm_c,1)).sum():2d}/16")
print(f"  r05   vs logsumexp: {(np.argmax(zr_c,1) == np.argmax(zl_c,1)).sum():2d}/16")
