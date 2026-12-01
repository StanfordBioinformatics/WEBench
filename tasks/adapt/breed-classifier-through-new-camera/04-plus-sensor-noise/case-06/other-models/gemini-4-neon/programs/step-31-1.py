# WHY: Audit exact_960's accuracy (U_bar vs full 3-channel nonlinear gamma), check how W2_480 modifies spatial vs channel weights and DC sums, check valid_w2 border bias correction, and measure how much the BN-inferred prior (L=18, rho=0.93, sp=0.26) changes conv1 and conv2 weights.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
c3w, c3b = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x
W_src = c1w.reshape(32, 45).T
W2_src = c2w.reshape(64, 480)

# 1. Inspect W2_480 vs W2_src vs W2_c32 in cand_3 and cand_4!
c3_d = np.load('/work/cand_3_hs_c32.npz')
c4_d = np.load('/work/cand_4_hs_480.npz')
c5_d = np.load('/work/cand_5_hs_480_c3b.npz')

print("=== 1. INSPECT W2_480 SPATIAL & CHANNEL STRUCTURE ===")
w2_3 = c3_d['conv2_w'] # (64, 32, 5, 3)
w2_4 = c4_d['conv2_w'] # (64, 32, 5, 3)
print("Spatial energy (5x3) of conv2_w:")
print("  source:\n", np.round(np.sum(c2w**2, axis=(0,1)) / np.sum(c2w**2), 4))
print("  cand_4:\n", np.round(np.sum(w2_4**2, axis=(0,1)) / np.sum(w2_4**2), 4))
print("Ratio ||w2_4[:, i]|| / ||c2w[:, i]|| for selected conv1 channels:")
for i in [0, 1, 2, 4, 5, 14, 15, 23, 25, 30, 31]:
    r3 = np.linalg.norm(w2_3[:, i]) / np.linalg.norm(c2w[:, i])
    r4 = np.linalg.norm(w2_4[:, i]) / np.linalg.norm(c2w[:, i])
    print(f"  c1 ch {i:2d}: c32_ratio={r3:.3f}, 480_ratio={r4:.3f}")

# Check per-output-channel norm ratio of conv2_w (64 channels)!
r_out_3 = np.linalg.norm(w2_3.reshape(64, -1), axis=1) / np.linalg.norm(c2w.reshape(64, -1), axis=1)
r_out_4 = np.linalg.norm(w2_4.reshape(64, -1), axis=1) / np.linalg.norm(c2w.reshape(64, -1), axis=1)
print(f"conv2 out-channel norm ratio: c32 min={r_out_3.min():.3f} med={np.median(r_out_3):.3f} max={r_out_3.max():.3f}")
print(f"conv2 out-channel norm ratio: 480 min={r_out_4.min():.3f} med={np.median(r_out_4):.3f} max={r_out_4.max():.3f}")

# 2. CHECK ONE HUGE POTENTIAL BUG IN cand_4: WHAT DID HalfSpace DO TO `conv1_b` ON CHANNELS WITH LARGE `mu_u_i - mu_u`?!
print("\n=== 2. AUDIT HalfSpace (cand_3/4) vs Mehler (cand_2/6) ON FLAT BRIGHT/DARK PIXELS (CAMERA EQUATION ONLY, NO RELU/NET) ===")
# Compare the LINEAR pre-activation of cand_2 (Mehler) vs cand_4 (HalfSpace+db1) on flat RGB colors:
# Pure algebra of w_dc . x_p + b vs w_cam_dc . x_y + b_cam!
w1_meh = np.load('/work/cand_2_meh_c1.npz')['conv1_w'].sum(axis=(2, 3)) # (32, 3)
b1_meh = np.load('/work/cand_2_meh_c1.npz')['conv1_b']
w1_hs  = c4_d['conv1_w'].sum(axis=(2, 3))
b1_hs  = c4_d['conv1_b']
b1_hs0 = np.load('/work/cand_7_hs0_480_c3b.npz')['conv1_b']

for label_p, p_col in [('black 0.08', np.array([0.08,0.08,0.08])),
                       ('mid   0.45', np.array([0.45,0.45,0.45])),
                       ('white 0.92', np.array([0.92,0.92,0.92]))]:
    xp = 4.0 * (p_col - 0.5)
    u = 0.5 + A @ (p_col - 0.5)
    xy = 4.0 * (0.5 * (2.0 * u) ** gamma - 0.5)
    z_s = w_dc @ xp + c1b
    z_m = w1_meh @ xy + b1_meh
    z_h0 = w1_hs @ xy + b1_hs0
    z_hd = w1_hs @ xy + b1_hs
    print(f"  Flat {label_p}: pre-act RMS err vs src: Meh={np.sqrt(np.mean((z_m-z_s)**2)):.3f}, "
          f"HS0={np.sqrt(np.mean((z_h0-z_s)**2)):.3f}, HS+db1={np.sqrt(np.mean((z_hd-z_s)**2)):.3f}")
    # Check active-half-space (where z_s > 0) RMS error!
    act = z_s > 0
    print(f"     (where z_s>0, n={act.sum():2d}):        Meh={np.sqrt(np.mean((z_m[act]-z_s[act])**2)):.3f}, "
          f"HS0={np.sqrt(np.mean((z_h0[act]-z_s[act])**2)):.3f}, HS+db1={np.sqrt(np.mean((z_hd[act]-z_s[act])**2)):.3f}")

# 3. CHECK WHAT HAPPENS TO OUR SYNTHETIC TEST SET p_test16 WHEN WE COMPARE ITS PIXEL STATS TO REAL NATURAL PHOTOS!
p_clean = np.load('/work/x_clean16.npy') * 0.25 + 0.5 # (16, 3, 64, 64)
y_cam = np.load('/work/x_cam16.npy') * 0.25 + 0.5
print("\n=== 3. PIXEL & SPECTRAL STATS OF p_test16 (NO NETWORK RUN) ===")
# Check spatial autocorrelation at lags 1, 2, 4, 8
for lag in [1, 2, 4, 8]:
    rh = np.mean([np.corrcoef(p_clean[i,:,:-lag,:].ravel(), p_clean[i,:,lag:,:].ravel())[0,1] for i in range(16)])
    rw = np.mean([np.corrcoef(p_clean[i,:,:,:-lag].ravel(), p_clean[i,:,:,lag:].ravel())[0,1] for i in range(16)])
    print(f"  p_test16 lag={lag}: corr_H={rh:.4f}, corr_W={rw:.4f}, exp(-lag/14)={np.exp(-lag/14):.4f}, exp(-lag/18)={np.exp(-lag/18):.4f}")
# Check empirical RGB correlation of p_test16
p_flat = p_clean.transpose(1, 0, 2, 3).reshape(3, -1)
print("  p_test16 empirical RGB corr:\n", np.round(np.corrcoef(p_flat), 4))
print("  p_test16 empirical pixel quantiles [1%, 10%, 50%, 90%, 99%]:", np.round(np.quantile(p_clean, [0.01, 0.10, 0.50, 0.90, 0.99]), 3))

# 4. CHECK HOW MUCH (L, rho_c, sigma_p) AFFECTS THE ACTUAL WIENER WEIGHTS W_meh, W_hs, W2_480!
# Also check: what happens to exact_960 if we condition on BOTH U_bar AND check how much of the nonlinear gamma error
# in X_y is missed by U_bar (only 57% of nonlinear variance was captured by U_1 at a single patch; how much is captured by U_bar over 5x3?!)
N = 128
y = np.fft.fftfreq(N) * N; x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij'); dist = np.sqrt(Y**2 + X**2)
fy = np.fft.fftfreq(N) * 2 * np.pi; fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij'); k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]

R_s = np.exp(-dist / 18.0); S_s = np.real(np.fft.fft2(R_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))
var_ubar = sum(R_bb[(2*(ky1-ky2)) % N, (2*(kx1-kx2)) % N] / R_bb[0, 0]
               for (ky1, kx1) in grid_pos for (ky2, kx2) in grid_pos)
std_ubar = np.sqrt(var_ubar)
# Check corr(U_1(ky, kx), U_bar) at center (0,0) and corner (2,1) of 5x3 patch!
for (ky, kx) in [(0,0), (1,0), (2,0), (2,1)]:
    r = sum(R_bb[(2*(ky-qy)) % N, (2*(kx-qx)) % N] / R_bb[0, 0] for (qy, qx) in grid_pos) / std_ubar
    print(f"  corr(U_1({ky:+d},{kx:+d}), U_bar) at L=18: r={r:.4f}, r^2={r**2:.4f} (fraction of m=2 captured = {r**4:.4f})")
