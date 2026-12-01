# WHY: Inspect folded batch-norm fingerprints in conv1_w and conv1_b to infer natural-image RGB mean, covariance, and spatial PSD directly from the weights.
import numpy as np

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w1_dc = w1.sum(axis=(2, 3))  # (32, 3)

# 1. Check linear relationship between b1 and w1_dc:
# If BN was folded: b1 = beta_bn - (w1_dc @ mu_xp)
# Regress b1 on [-w1_dc, 1]
A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp_est = sol[:3]
beta_mean = sol[3]
pred_b1 = A @ sol
r2_b1 = 1.0 - np.sum((b1 - pred_b1)**2) / np.sum((b1 - b1.mean())**2)
print("=== 1. FOLDED-BN MEAN ESTIMATE FROM (conv1_w, conv1_b) ===")
print(f"Estimated mu_xp (standardized): {np.round(mu_xp_est, 4)}")
print(f"Estimated mu_p  (in [0, 1]):    {np.round(0.5 + 0.25 * mu_xp_est, 4)}")
print(f"Estimated mean(beta_bn):        {beta_mean:+.4f}")
print(f"R^2 of b1 explained by w1_dc:   {r2_b1:.4f}")
print(f"std(b1)={b1.std():.4f}, std(residual)={(b1 - pred_b1).std():.4f}")

# Also test without intercept (just -w1_dc)
sol0, _, _, _ = np.linalg.lstsq(-w1_dc, b1, rcond=None)
r2_0 = 1.0 - np.sum((b1 - (-w1_dc @ sol0))**2) / np.sum(b1**2)
print(f"No-intercept mu_p: {np.round(0.5 + 0.25 * sol0, 4)}, R^2={r2_0:.4f}")

# Check correlation of b1 with each RGB channel DC sum
for c, nm in enumerate(['R', 'G', 'B']):
    corr = np.corrcoef(-w1_dc[:, c], b1)[0, 1]
    print(f"  corr(-w1_dc[{nm}], b1) = {corr:+.4f}")

# 2. Check folded-BN variance fingerprint!
# Under BN, Var(w1_k * x_p) = gamma_bn_k^2 ~ O(1) across all 32 filters,
# regardless of whether w1_k is low-freq or high-freq!
# Measure CV (coefficient of variation = std(log(std_Z))) across the 32 filters
# as a function of PSD exponent beta, f0, and rho_rgb!
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
W1m = w1.reshape(32, 45)

print("\n=== 2. FOLDED-BN VARIANCE UNIFORMITY ACROSS 32 FILTERS ===")
print("Raw w1 L2 norm: min={:.3f}, max={:.3f}, ratio={:.2f}, std(log norm)={:.4f}".format(
    np.linalg.norm(W1m, axis=1).min(),
    np.linalg.norm(W1m, axis=1).max(),
    np.linalg.norm(W1m, axis=1).max() / np.linalg.norm(W1m, axis=1).min(),
    np.std(np.log(np.linalg.norm(W1m, axis=1)))
))

def test_prior(beta, f0, rho_rgb, std_p=0.25):
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    C_rgb_xp = (std_p / 0.25)**2 * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
    Spp = np.zeros((45, 45))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            Spp[i, j] = C_rgb_xp[c1, c2] * R_p[(h1 - h2) % N_grid, (w1_ - w2_) % N_grid]
    sig_z = np.sqrt(np.sum((W1m @ Spp) * W1m, axis=1))
    # Also check correlation between log(sig_z) and high-freq fraction of w1!
    dc_frac = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    corr_dc = np.corrcoef(np.log(sig_z), dc_frac)[0, 1]
    lum_proj = np.mean(w1, axis=1, keepdims=True)
    lum_frac = np.sum(3 * lum_proj**2, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    corr_lum = np.corrcoef(np.log(sig_z), lum_frac)[0, 1]
    return sig_z, np.std(np.log(sig_z)), corr_dc, corr_lum, R_p[0, 1]

print("\nGrid over spatial PSD exponent beta (f0=1/32, rho_rgb=0.85):")
print("beta | R(1)  | std(log sig_Z) | median(sig_Z) | corr(log_s, dc_frac) | corr(log_s, lum_frac)")
for beta in [0.0, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.3, 3.6, 4.0]:
    sig_z, sl, cdc, clum, r1 = test_prior(beta, 1/32, 0.85)
    print(f"{beta:4.1f} | {r1:.3f} |     {sl:.4f}     |     {np.median(sig_z):.3f}     |        {cdc:+.3f}         |        {clum:+.3f}")

print("\nGrid over rho_rgb (at beta=3.0, f0=1/32):")
for rho in [0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95]:
    sig_z, sl, cdc, clum, r1 = test_prior(3.0, 1/32, rho)
    print(f"rho={rho:.2f} | std(log sig_Z)={sl:.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")

print("\nGrid over f0 (at beta=3.0, rho_rgb=0.85):")
for f0 in [1/64, 1/32, 1/16, 1/8, 1/4]:
    sig_z, sl, cdc, clum, r1 = test_prior(3.0, f0, 0.85)
    print(f"f0={f0:.4f} | R(1)={r1:.3f} | std(log sig_Z)={sl:.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")

# 3. Also check exponential isotropic correlation R(d) = exp(-d/L) and 2D Markov R(dh, dw) = rho^(|dh|+|dw|)
print("\nIsotropic exponential R(d) = exp(-d/L) (at rho_rgb=0.85):")
dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')
dist = np.sqrt(dh_g**2 + dw_g**2)
for L in [2.0, 4.0, 6.0, 8.0, 12.0, 20.0]:
    R_p = np.exp(-dist / L)
    C_rgb_xp = ((1 - 0.85) * np.eye(3) + 0.85 * np.ones((3, 3)))
    Spp = np.zeros((45, 45))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            Spp[i, j] = C_rgb_xp[c1, c2] * R_p[(h1 - h2) % 64, (w1_ - w2_) % 64]
    sig_z = np.sqrt(np.sum((W1m @ Spp) * W1m, axis=1))
    dc_frac = np.sum((w1.mean(axis=(2, 3), keepdims=True))**2 * 15, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    cdc = np.corrcoef(np.log(sig_z), dc_frac)[0, 1]
    lum_proj = np.mean(w1, axis=1, keepdims=True)
    lum_frac = np.sum(3 * lum_proj**2, axis=(1, 2, 3)) / np.sum(w1**2, axis=(1, 2, 3))
    clum = np.corrcoef(np.log(sig_z), lum_frac)[0, 1]
    print(f"  L={L:4.1f} | R(1)={R_p[0,1]:.3f} | std(log sig_Z)={np.std(np.log(sig_z)):.4f} | median(sig_Z)={np.median(sig_z):.3f} | corr_dc={cdc:+.3f} | corr_lum={clum:+.3f}")
