# WHY: Analyze conv1/conv2 weight structure (redundancy, spatial/color properties) and camera equations (blur MTF, gamma nonlinearity, noise).
import numpy as np

# 1. Camera analysis
blur = W['cam_blur']
mix = W['cam_mix']
gain = W['cam_gain'][0]
M = gain * mix
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']

print("=== 1. CAMERA BLUR ANALYSIS ===")
# Fit Gaussian sigma to blur
k = np.arange(-5, 6)
var = np.sum(blur * k**2)
print(f"blur variance = {var:.6f}, std (sigma) = {np.sqrt(var):.6f}")
# Check 1D DFT of blur at 64-point FFT frequencies
freqs = np.fft.rfftfreq(64)
# Zero-phase DFT of symmetric kernel
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
for idx in [0, 2, 4, 8, 12, 16, 20, 24, 28, 32]:
    print(f"  freq idx {idx:2d} (f={freqs[idx]:.4f}): H_1d={H1d[idx]:.5f}, H_2d_diag={H1d[idx]**2:.5f}")

print("\n=== 2. CAMERA RANGE & GAMMA NONLINEARITY ===")
# Range of u = 0.5 + M (b - 0.5) for b in [0, 1]^3
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums
for c, name in enumerate(['R', 'G', 'B']):
    # Evaluate exact inverse v(y) = 0.5 * (2*y)^(1/gamma) on grid in [u_min[c], u_max[c]]
    v_grid = np.linspace(u_min[c], u_max[c], 1001)
    y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
    # Standardized coordinates: x_v = (v - 0.5)/0.25, x_y = (y - 0.5)/0.25
    xv = (v_grid - 0.5) / 0.25
    xy = (y_grid - 0.5) / 0.25
    # Best linear fit xv ≈ a * xy + b (uniform over v_grid, and Gaussian-weighted N(0, 0.2^2) over b)
    A = np.column_stack([xy, np.ones_like(xy)])
    coef_unif, _, _, _ = np.linalg.lstsq(A, xv, rcond=None)
    err_unif = xv - (coef_unif[0] * xy + coef_unif[1])
    # Natural image pixel distribution approx Beta(2,2) or truncated N(0.5, 0.22^2) -> u has std ~ 0.22 * ||M_row||
    w_nat = np.exp(-0.5 * ((v_grid - 0.5) / (0.22 * row_sums[c]))**2)
    w_nat /= w_nat.sum()
    Aw = A * np.sqrt(w_nat)[:, None]
    bw = xv * np.sqrt(w_nat)
    coef_nat, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
    err_nat = xv - (coef_nat[0] * xy + coef_nat[1])
    rms_nat = np.sqrt(np.sum(w_nat * err_nat**2))
    # Exact tangent at 0.5: dv/dy = 1/gamma
    err_tan = xv - (1.0 / gamma[c]) * xy
    rms_tan = np.sqrt(np.sum(w_nat * err_tan**2))
    # 2-piece PWL (1 hinge) fit
    best_2p = (1e9, None)
    for knot in np.linspace(xy.min() + 0.1, xy.max() - 0.1, 40):
        A2 = np.column_stack([xy, np.maximum(xy - knot, 0.0), np.ones_like(xy)])
        c2, _, _, _ = np.linalg.lstsq(A2 * np.sqrt(w_nat)[:, None], bw, rcond=None)
        e2 = xv - A2 @ c2
        r2 = np.sqrt(np.sum(w_nat * e2**2))
        if r2 < best_2p[0]:
            best_2p = (r2, knot, c2)
    print(f"Channel {name}: gamma={gamma[c]:.4f}, 1/gamma={1/gamma[c]:.4f}, u in [{u_min[c]:.3f}, {u_max[c]:.3f}], y in [{y_grid[0]:.3f}, {y_grid[-1]:.3f}]")
    print(f"  Tangent(0.5): slope={1/gamma[c]:.4f}, nat_RMS_err(xv)={rms_tan:.4f} (in v: {rms_tan*0.25:.4f})")
    print(f"  Best affine (unif): slope={coef_unif[0]:.4f}, bias={coef_unif[1]:+.4f}, max_err(xv)={np.abs(err_unif).max():.4f}, RMS={np.sqrt(np.mean(err_unif**2)):.4f}")
    print(f"  Best affine (nat):  slope={coef_nat[0]:.4f}, bias={coef_nat[1]:+.4f}, nat_RMS(xv)={rms_nat:.4f} (in v: {rms_nat*0.25:.4f}), max_err={np.abs(err_nat).max():.4f}")
    print(f"  2-piece PWL (nat):  knot_xy={best_2p[1]:+.3f}, nat_RMS(xv)={best_2p[0]:.4f} (in v: {best_2p[0]*0.25:.4f})")
    # Also check noise std in v vs u
    sig_mid = np.sqrt(noise[0]**2 + noise[1]**2 * 0.5)
    print(f"  Noise std in v at 0.5: {sig_mid:.4f} (in xv: {sig_mid/0.25:.4f})")

print("\n=== 3. CONV1 FILTER STRUCTURE ===")
w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w2 = W['conv2_w']  # (64, 32, 5, 3)
w1_flat = w1.reshape(32, -1)
w1_norms = np.linalg.norm(w1_flat, axis=1)
w2_in_norms = np.linalg.norm(w2.transpose(1, 0, 2, 3).reshape(32, -1), axis=1)
w1_dc = w1.sum(axis=(2, 3))  # (32, 3) DC response per RGB channel
w1_dc_norm = np.linalg.norm(w1_dc, axis=1)
# Energy in spatial DC vs AC
dc_energy = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3))
tot_energy = np.sum(w1**2, axis=(1, 2, 3))
dc_frac = dc_energy / (tot_energy + 1e-12)
# SVD of w1
U1, S1, Vt1 = np.linalg.svd(w1_flat, full_matrices=False)
print("conv1_w singular values:", np.round(S1, 3))
print("conv1 per-channel summary (idx | w1_l2 | w2_in_l2 | prod | b1 | dc_frac | RGB_DC_sum):")
order = np.argsort(w1_norms * w2_in_norms)
for i in order:
    print(f"  ch {i:2d} | w1={w1_norms[i]:.4f} | w2_in={w2_in_norms[i]:.4f} | prod={w1_norms[i]*w2_in_norms[i]:.4f} | b1={b1[i]:+.4f} | dc_frac={dc_frac[i]:.3f} | dc=({w1_dc[i,0]:+.2f},{w1_dc[i,1]:+.2f},{w1_dc[i,2]:+.2f})")

print("\n=== 4. CONV2 CHANNEL IMPORTANCE ===")
w3 = W['conv3_w']  # (96, 64, 3, 3)
w2_out_norms = np.linalg.norm(w2.reshape(64, -1), axis=1)
w3_in_norms = np.linalg.norm(w3.transpose(1, 0, 2, 3).reshape(64, -1), axis=1)
b2 = W['conv2_b']
prod2 = w2_out_norms * w3_in_norms
print("conv2_w out_l2 min/median/max:", w2_out_norms.min(), np.median(w2_out_norms), w2_out_norms.max())
print("conv2 prod min/5th/10th/median/max:", np.percentile(prod2, [0, 5, 10, 50, 100]))
print("Smallest 10 conv2 channels (idx, w2_l2, w3_in_l2, b2):")
for i in np.argsort(prod2)[:10]:
    print(f"  ch {i:2d}: w2={w2_out_norms[i]:.4f}, w3_in={w3_in_norms[i]:.4f}, prod={prod2[i]:.4f}, b2={b2[i]:+.4f}")
