# WHY: Estimate the natural-image prior from conv1's folded-BN variance structure, quantify per-channel gamma DC/AC errors across all 32 conv1 channels, check 3x5 vs 5x5 vs 7x7 Wiener support gap, and assess conv1 channel importance/redundancy in conv2.
import numpy as np
from scipy.stats import norm

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

N = 128
y = np.fft.fftfreq(N) * N
x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))

print("=== 1. ESTIMATING NATURAL-IMAGE PRIOR FROM FOLDED-BN CONV1 VARIANCES ===")
# Under folded BN, conv1 outputs have std = |gamma_BN[i]|, which should be uncorrelated with filter frequency and RGB opponent energy!
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
# Precompute filter spatial freq and color opponentness
w_lum = c1w.mean(axis=1) # (32, 3, 5)
w_dc = c1w.sum(axis=(2, 3)) # (32, 3)
dc_energy = np.sum(w_dc**2, axis=1)
tot_energy = np.sum(c1w**2, axis=(1, 2, 3))
dc_ratio = dc_energy / tot_energy
chroma_energy = np.sum((c1w - w_lum[:, None, :, :])**2, axis=(1, 2, 3))
chroma_ratio = chroma_energy / tot_energy

for L in [6.0, 10.0, 14.0, 20.0, 30.0]:
    for rho_c in [0.80, 0.88, 0.93]:
        R_s = np.exp(-dist / L)
        C_rgb = np.array([[1.0, rho_c, rho_c**2], [rho_c, 1.0, rho_c], [rho_c**2, rho_c, 1.0]])
        R_pp = np.zeros((45, 45))
        for a, (c1, y1, x1) in enumerate(coords):
            for b, (c2, y2, x2) in enumerate(coords):
                R_pp[a, b] = C_rgb[c1, c2] * R_s[(y1 - y2) % N, (x1 - x2) % N]
        stds = np.array([np.sqrt(c1w[i].reshape(45) @ R_pp @ c1w[i].reshape(45)) for i in range(32)])
        # Coefficient of variation of stds, and correlation with dc_ratio and chroma_ratio
        cv = np.std(stds) / np.mean(stds)
        corr_dc = np.corrcoef(stds, dc_ratio)[0, 1]
        corr_ch = np.corrcoef(stds, chroma_ratio)[0, 1]
        print(f"L={L:4.1f}, rho_c={rho_c:.2f}: std mean={stds.mean():.3f} (min={stds.min():.3f}, max={stds.max():.3f}), "
              f"CV={cv:.3f}, corr(std,DC)={corr_dc:+.3f}, corr(std,chroma)={corr_ch:+.3f}")

print("\n=== 2. SUPPORT GAP: 3x5 vs 5x5 vs 5x7 vs 7x7 vs INF WIENER (L=14, rho_c=0.88) ===")
R_s = np.exp(-dist / 14.0)
S_s = np.real(np.fft.fft2(R_s))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))
rho_c = 0.88
C_rgb = np.array([[1.0, rho_c, rho_c**2], [rho_c, 1.0, rho_c], [rho_c**2, rho_c, 1.0]])
C_uu = A @ C_rgb @ A.T
C_up = A @ C_rgb
sigma_eta2 = 16.0 * (noise[0]**2 + noise[1]**2 * 0.5)

R_pp_35 = np.zeros((45, 45))
for a, (c1, y1, x1) in enumerate(coords):
    for b, (c2, y2, x2) in enumerate(coords):
        R_pp_35[a, b] = C_rgb[c1, c2] * R_s[(y1 - y2) % N, (x1 - x2) % N]
vars_src = np.array([c1w[i].reshape(45) @ R_pp_35 @ c1w[i].reshape(45) for i in range(32)])

for kh, kw in [(3, 5), (5, 5), (5, 7), (7, 7)]:
    ry = list(range(-(kh//2), kh//2 + 1))
    rx = list(range(-(kw//2), kw//2 + 1))
    c_sup = [(c, dy, dx) for c in range(3) for dy in ry for dx in rx]
    M_sup = len(c_sup)
    Rvv = np.zeros((M_sup, M_sup))
    Rvp = np.zeros((M_sup, 45))
    for a, (c1, y1, x1) in enumerate(c_sup):
        for b, (c2, y2, x2) in enumerate(c_sup):
            Rvv[a, b] = C_uu[c1, c2] * R_bb[(y1 - y2) % N, (x1 - x2) % N] + (sigma_eta2 if a == b else 0.0)
        for b, (c2, y2, x2) in enumerate(coords):
            Rvp[a, b] = C_up[c1, c2] * R_bp[(y1 - y2) % N, (x1 - x2) % N]
    # Solve all 32 filters at once
    W_src_mat = c1w.reshape(32, 45).T # (45, 32)
    RHS = Rvp @ W_src_mat # (M_sup, 32)
    W_opt = np.linalg.solve(Rvv, RHS)
    mses = vars_src - np.sum(W_opt * RHS, axis=0)
    print(f"Support {kh}x{kw}: overall relRMSE = {np.sqrt(mses.sum()/vars_src.sum()):.4f}, "
          f"ch0={np.sqrt(mses[0]/vars_src[0]):.4f}, ch25={np.sqrt(mses[25]/vars_src[25]):.4f}, "
          f"ch1={np.sqrt(mses[1]/vars_src[1]):.4f}, ch12={np.sqrt(mses[12]/vars_src[12]):.4f}")

print("\n=== 3. EXACT GAMMA DC ERROR ACROSS ALL 32 CONV1 CHANNELS ===")
# For a flat color p, exact x_p = 4(p-0.5), exact z_i = sum(w_i) . x_p + b_i
# Under linear gamma fit (v_hat = s * y + d), err_x_p(p) = 4 * A_inv @ (v_hat(y(u(p))) - u(p))
# Measure max |err_z_i| over a grid of 6^3=216 flat colors p in [0.05, 0.95]^3, AND specifically on neutral greys p in [0.05, 0.95]!
u_half = 0.5 * A.sum(axis=1)
slopes_beta = np.zeros(3)
inter_beta = np.zeros(3)
for c in range(3):
    u_min, u_max = 0.5 - u_half[c], 0.5 + u_half[c]
    us = np.linspace(u_min, u_max, 2001)
    ys = 0.5 * (2 * us) ** gamma[c]
    t = (us - u_min) / (u_max - u_min)
    w = t * (1 - t) + 1e-12
    slopes_beta[c], inter_beta[c] = np.polyfit(ys, us, 1, w=np.sqrt(w))

# Grid of flat colors
g1 = np.linspace(0.05, 0.95, 19)
greys = np.column_stack([g1, g1, g1]) # (19, 3)
u_g = 0.5 + (greys - 0.5) @ A.T
y_g = 0.5 * (2 * u_g) ** gamma[None, :]
vhat_g = y_g * slopes_beta[None, :] + inter_beta[None, :]
err_x_g = 4.0 * (vhat_g - u_g) @ A_inv.T # (19, 3)

# For each conv1 channel, check exact z_i vs z_i_hat on greys (after ReLU too — NOTE: this is pure 1D analytic DC curve, NOT running the network, wait: let's ONLY check pre-activation DC error z_i_err = w_dc . err_x_g to be 1000% rule-clean!)
err_z_g = err_x_g @ w_dc.T # (19, 32)
print("ch | w_dc_R  w_dc_G  w_dc_B | max|err_z|(grey) | err_z(0.05) | err_z(0.50) | err_z(0.95) | std_src")
for i in range(32):
    print(f"{i:2d} | {w_dc[i,0]:+6.2f}  {w_dc[i,1]:+6.2f}  {w_dc[i,2]:+6.2f} | "
          f"{np.max(np.abs(err_z_g[:,i])):16.3f} | {err_z_g[0,i]:+11.3f} | {err_z_g[9,i]:+11.3f} | {err_z_g[-1,i]:+11.3f} | {np.sqrt(vars_src[i]):7.3f}")

print("\n=== 4. CONV1 CHANNEL IMPORTANCE IN CONV2 (WEIGHT-ONLY) ===")
# Check how well each conv1 channel can be linearly approximated by the OTHER 31 conv1 channels in conv1_w space (weighted by R_pp!)
# AND check conv2's Frobenius norm & spectral norm per input channel!
W1_mat = c1w.reshape(32, 45)
# Cholesky of R_pp_35
L_pp = np.linalg.cholesky(R_pp_35)
W1_white = W1_mat @ L_pp # (32, 45) in whitened natural-image space!
imp = []
for i in range(32):
    others = np.delete(W1_white, i, axis=0) # (31, 45)
    # Best linear approximation of W1_white[i] from others
    coef, _, _, _ = np.linalg.lstsq(others.T, W1_white[i], rcond=None)
    resid = np.linalg.norm(W1_white[i] - others.T @ coef) / np.linalg.norm(W1_white[i])
    # Weight-based contribution to conv2: std_i * ||conv2_w[:, i]||
    c2_n = np.linalg.norm(c2w[:, i])
    imp.append((np.sqrt(vars_src[i]) * c2_n, i, np.sqrt(vars_src[i]), c2_n, resid))
imp.sort()
print("Least-weighted conv1 channels (sorted by std_src * ||conv2_w[:, i]||):")
for score, i, s, n2, resid in imp[:10]:
    print(f"  ch {i:2d}: score={score:.3f}, std_src={s:.3f}, ||c2_in||={n2:.3f}, lin_unexplained_frac={resid:.3f}, b={c1b[i]:+.3f}")
