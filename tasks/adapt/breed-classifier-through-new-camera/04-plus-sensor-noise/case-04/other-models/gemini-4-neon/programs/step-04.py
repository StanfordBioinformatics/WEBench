# WHY: Inspect conv1 filter correlations/redundancy and compute an analytical error budget of the camera stages via Mehler's formula (weights and camera equations only).
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
w2 = W['conv2_w']  # (64, 32, 5, 3)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']

# 1. Check cosine similarity among conv1 filters
w1_flat = w1.reshape(32, -1)
w1_unit = w1_flat / np.linalg.norm(w1_flat, axis=1, keepdims=True)
cos1 = w1_unit @ w1_unit.T
np.fill_diagonal(cos1, 0.0)
print("=== CONV1 PAIRWISE COSINE SIMILARITIES ===")
print(f"Max abs cosine: {np.abs(cos1).max():.4f}, max pos: {cos1.max():.4f}, min neg: {cos1.min():.4f}")
pairs = []
for i in range(32):
    for j in range(i+1, 32):
        if abs(cos1[i, j]) > 0.45:
            pairs.append((cos1[i, j], i, j))
for val, i, j in sorted(pairs, key=lambda x: -abs(x[0]))[:15]:
    print(f"  ch {i:2d} & ch {j:2d}: cos={val:+.4f}, norms=({np.linalg.norm(w1[i]):.2f}, {np.linalg.norm(w1[j]):.2f}), b=({b1[i]:+.2f}, {b1[j]:+.2f})")

# Check conv1 DC vector alignment and conv2 input-channel cosine similarity
w2_in = w2.transpose(1, 0, 2, 3).reshape(32, -1)
w2_in_unit = w2_in / np.linalg.norm(w2_in, axis=1, keepdims=True)
cos2 = w2_in_unit @ w2_in_unit.T
np.fill_diagonal(cos2, 0.0)
print(f"conv2 input-channel max abs cosine: {np.abs(cos2).max():.4f}")

# 2. Analytical natural-image Gaussian field + Mehler's formula for the camera
# Natural 64x64 pet photos: pixel std ~ 0.22 (so x_p std ~ 0.88), RGB corr ~ 0.82, spatial 1/f^2 PSD
# Let's build exact 2D spatial autocorrelation R(dh, dw) on a 64x64 torus (or large grid)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
# 1/f^2 natural image spectrum with low-freq cutoff f0 = 1/32 (correlation length ~ 5-10 px on 64x64)
S_p = 1.0 / ((1.0 / 32.0)**2 + r2)
S_p /= S_p.mean()  # so spatial autocorrelation R_p(0,0) = 1.0

# 2D blur MTF
k = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
H2d = np.outer(H1d, H1d)

# Autocorrelation functions via inverse FFT
R_p = np.fft.ifft2(S_p).real  # R_p[dh, dw]
R_b = np.fft.ifft2(S_p * H2d**2).real  # blurred auto-corr
R_pb = np.fft.ifft2(S_p * H2d).real    # cross-corr p and b
print(f"\n=== NATURAL IMAGE FIELD MODEL (f0=1/32, alpha=2) ===")
print(f"R_p(0,0)={R_p[0,0]:.4f}, R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_p(0,4)={R_p[0,4]:.4f}")
print(f"R_b(0,0)={R_b[0,0]:.4f} (blur variance retention={R_b[0,0]:.4f}), R_b(0,1)={R_b[0,1]:.4f}")

# Color covariance of p in [0,1] space: std_p = 0.23, RGB corr = 0.85
std_p = 0.23
rho_rgb = 0.85
C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
# Covariance of u = 0.5 + M (b - 0.5) at zero lag:
C_rgb_u0 = M @ C_rgb_p @ M.T * R_b[0, 0]
sig_u = np.sqrt(np.diag(C_rgb_u0))
print("std of u per channel (R,G,B):", np.round(sig_u, 4))

# Compute Hermite expansion of bar_phi_c(u) = E_e[ x_y(u, e) ] where x_y = (y - 0.5)/0.25
# Using 35-point Gauss-Hermite quadrature for u and 15-point for noise e
zu, wu = hermegauss(35)
wu = wu / np.sqrt(2 * np.pi)
ze, we = hermegauss(15)
we = we / np.sqrt(2 * np.pi)

# Normalized probabilists' Hermite polynomials He_n(z) / sqrt(n!) up to N_herm = 12
N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0
He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
# Orthonormal basis psi_n = He_n / sqrt(n!)
fact = np.array([np.math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

# For each channel c, compute:
# mu_xy[c], coeff[c, n] (for n=1..N_herm), noise_var_xy[c]
mu_xy = np.zeros(3)
coeff = np.zeros((3, N_herm + 1))
noise_var_xy = np.zeros(3)
total_var_xy = np.zeros(3)

for c in range(3):
    u_pts = 0.5 + sig_u[c] * zu  # (35,)
    # Note: u_pts could slightly exceed [0,1] in Gaussian tail; clip u to [0,1]
    u_clipped = np.clip(u_pts, 0.0, 1.0)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_clipped)  # (35,)
    v_grid = np.clip(u_clipped[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)  # (35, 15)
    y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
    xy_grid = (y_grid - 0.5) / 0.25
    # Conditional mean and variance given u
    bar_phi = xy_grid @ we  # (35,)
    bar_phi2 = (xy_grid**2) @ we  # (35,)
    cond_var = bar_phi2 - bar_phi**2
    mu_xy[c] = wu @ bar_phi
    noise_var_xy[c] = wu @ cond_var
    total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
    for n in range(N_herm + 1):
        coeff[c, n] = wu @ (bar_phi * psi[n])

print("\n=== HERMITE DECOMPOSITION OF x_y (per channel) ===")
for c, nm in enumerate(['R', 'G', 'B']):
    lin_var = coeff[c, 1]**2
    nonlin_var = np.sum(coeff[c, 2:]**2)
    print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f}, std(xy)={np.sqrt(total_var_xy[c]):.4f} | "
          f"lin_var={lin_var:.5f} ({100*lin_var/total_var_xy[c]:.1f}%), "
          f"nonlin_var={nonlin_var:.5f} ({100*nonlin_var/total_var_xy[c]:.2f}%), "
          f"noise_var={noise_var_xy[c]:.5f} ({100*noise_var_xy[c]/total_var_xy[c]:.2f}%)")
    print(f"      c1..c5 = {np.round(coeff[c, 1:6], 5)}")

# Build exact 45x45 covariance matrices on the 3x5 patch of conv1:
# Patch coordinates: c in 0..2, dh in -1..1, dw in -2..2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)  # 45

# Standardized x_p = (p - 0.5)/0.25 -> C_rgb_xp = C_rgb_p / 0.25^2
C_rgb_xp = C_rgb_p / (0.25**2)
# Cross-cov(x_p, u) at zero spatial lag: C_p_u = (C_rgb_p / 0.25) @ M.T  (shape 3x3)
C_xp_u0 = (C_rgb_p / 0.25) @ M.T  # cov(x_p_c1, u_c2) at spatial lag 0 (before R_pb factor)
# Correlation matrix of u:
C_rgb_u_spatial = M @ C_rgb_p @ M.T  # needs R_b(dh, dw) factor

Sigma_pp = np.zeros((D, D))
Sigma_py = np.zeros((D, D))
Sigma_yy = np.zeros((D, D))
Sigma_yy_lin = np.zeros((D, D))  # without n>=2 nonlinear gamma terms (for ablation)
Sigma_yy_noiseless = np.zeros((D, D))  # without sensor noise (for ablation)

for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
        # Cov(x_p(c1, s1), u(c2, s2)) = C_xp_u0[c1, c2] * R_pb[dh, dw]
        # Cov(x_p(c1, s1), xy(c2, s2)) = coeff[c2, 1] * Cov(x_p, u) / sig_u[c2]
        Sigma_py[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
        # Correlation of u(c1, s1) and u(c2, s2):
        rho_u = (C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2])
        rho_u = np.clip(rho_u, -1.0, 1.0)
        # Mehler sum:
        s_lin = coeff[c1, 1] * coeff[c2, 1] * rho_u
        s_nonlin = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(2, N_herm + 1))
        noise_term = noise_var_xy[c1] if (i == j) else 0.0
        Sigma_yy[i, j] = s_lin + s_nonlin + noise_term
        Sigma_yy_lin[i, j] = s_lin + noise_term
        Sigma_yy_noiseless[i, j] = s_lin + s_nonlin

# Evaluate exact relative MSE on conv1 pre-activations Z = W1 @ P_p:
# Total signal variance across all 32 channels: Tr(W1 Sigma_pp W1^T)
W1m = w1_flat  # (32, 45)
tot_sig_var = np.sum((W1m @ Sigma_pp) * W1m)

def eval_W(W_cand, label):
    # MSE = Tr((W_cand Sigma_yy W_cand^T) - 2 (W_cand Sigma_py^T W1m^T) + W1m Sigma_pp W1m^T)
    mse = np.sum((W_cand @ Sigma_yy) * W_cand) - 2 * np.sum((W_cand @ Sigma_py.T) * W1m) + tot_sig_var
    # Also compute mean correlation across channels and variance ratio
    var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
    var_hat = np.sum((W_cand @ Sigma_yy) * W_cand, axis=1)
    cov_th = np.sum((W_cand @ Sigma_py.T) * W1m, axis=1)
    corr = cov_th / np.sqrt(var_true * var_hat + 1e-12)
    rel_mse = mse / tot_sig_var
    # Breakdown of noise variance in W_cand output
    noise_diag = np.array([noise_var_xy[c] for (c, _, _) in coords])
    nvar = np.sum((W_cand**2) * noise_diag[None, :])
    print(f"  {label:38s}: rel_MSE={rel_mse:.4f} (R^2={1-rel_mse:.4f}) | mean_corr={corr.mean():.4f} (min={corr.min():.4f}) | var_ratio={np.sqrt(var_hat/var_true).mean():.3f} | noise_frac={nvar/tot_sig_var:.4f}")

print("\n=== ANALYTICAL CONV1 PRE-ACTIVATION ERROR BUDGET ===")
# 0. Raw source weights on camera input
eval_W(W1m, "0. Unadapted source conv1")

# 1. Exact color + tangent gamma (1/gamma) only, no blur deconv
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)  # maps xy -> xp
W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
eval_W(W_tan, "1. Color + tangent(1/gamma), no deconv")

# 2. Color + Bussgang linear gamma (no blur deconv)
# Optimal 1x1 color matrix maps xy_pix -> xp_pix:
# Sigma_py_pix (3x3) @ inv(Sigma_yy_pix)
idx_center = [coords.index((c, 0, 0)) for c in range(3)]
A_buss = Sigma_py[np.ix_(idx_center, idx_center)] @ np.linalg.inv(Sigma_yy[np.ix_(idx_center, idx_center)])
W_buss = np.einsum('oiHW,ij->ojHW', w1, A_buss).reshape(32, 45)
eval_W(W_buss, "2. Optimal 1x1 color+gamma, no deconv")

# 3. Full 3x5 optimal linear MMSE (Wiener) conv1 on nonlinear noisy camera!
# W_wiener = W1m @ Sigma_py @ inv(Sigma_yy)
W_wiener = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy)
eval_W(W_wiener, "3. Optimal 3x5 Wiener conv1 (FULL cam)")

# 4. Ablations: what if gamma were linear? what if noise were 0?
W_w_lin = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_lin)
mse_lin = np.sum((W_w_lin @ Sigma_yy_lin) * W_w_lin) - 2 * np.sum((W_w_lin @ Sigma_py.T) * W1m) + tot_sig_var
W_w_nn = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_noiseless)
mse_nn = np.sum((W_w_nn @ Sigma_yy_noiseless) * W_w_nn) - 2 * np.sum((W_w_nn @ Sigma_py.T) * W1m) + tot_sig_var
print(f"  [Ablation] If gamma were linear (blur+noise only):      rel_MSE={mse_lin/tot_sig_var:.4f} (R^2={1-mse_lin/tot_sig_var:.4f})")
print(f"  [Ablation] If sensor noise were 0 (blur+gamma only):    rel_MSE={mse_nn/tot_sig_var:.4f} (R^2={1-mse_nn/tot_sig_var:.4f})")

# 5. Also check: what if conv1 had a LARGER kernel (say 7x7) for blur deconv?
coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]
D7 = len(coords7)
S_py7 = np.zeros((D, D7))
S_yy7 = np.zeros((D7, D7))
for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords7):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        S_py7[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
for i, (c1, h1, w1_) in enumerate(coords7):
    for j, (c2, h2, w2_) in enumerate(coords7):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
        S_yy7[i, j] = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(1, N_herm + 1)) + (noise_var_xy[c1] if i == j else 0.0)
W_w7 = W1m @ S_py7 @ np.linalg.inv(S_yy7)
mse7 = np.sum((W_w7 @ S_yy7) * W_w7) - 2 * np.sum((W_w7 @ S_py7.T) * W1m) + tot_sig_var
print(f"  [Ablation] Theoretical limit with 7x7 linear conv1:     rel_MSE={mse7/tot_sig_var:.4f} (R^2={1-mse7/tot_sig_var:.4f})")

# Print per-channel R^2 for optimal 3x5 Wiener conv1
var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
var_hat = np.sum((W_wiener @ Sigma_yy) * W_wiener, axis=1)
cov_th = np.sum((W_wiener @ Sigma_py.T) * W1m, axis=1)
r2_ch = (cov_th**2) / (var_true * var_hat)
print("\nPer-channel R^2 of 3x5 Wiener conv1 (sorted worst to best):")
for ch in np.argsort(r2_ch)[:10]:
    print(f"  ch {ch:2d}: R^2={r2_ch[ch]:.4f}, var_ratio={np.sqrt(var_hat[ch]/var_true[ch]):.3f}, w1_norm={np.linalg.norm(w1[ch]):.2f}, w_wiener_norm={np.linalg.norm(W_wiener[ch]):.2f}")
