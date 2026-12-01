# WHY: Recover the exact implied pixel std sigma_p from conv2_b and conv3_b folded BatchNorm, audit exact_960's mu_s vs mu_c and 1st/2nd/3rd Hermite moments of conv2 error w.r.t. luminance U_bar, and inspect b2_new - c2b and db3 magnitudes.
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

N = 128
y = np.fft.fftfreq(N) * N; x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)
fy = np.fft.fftfreq(N) * 2 * np.pi; fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))

coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])
W_src = c1w.reshape(32, 45).T
c2_dc = c2w.sum(axis=(2, 3)) # (64, 32)
c3_dc = c3w.sum(axis=(2, 3)) # (96, 64)

print("=== 1. RECOVERING TRUE TRAINING sigma_p FROM conv2_b FOLDED BATCHNORM (WEIGHT-ONLY) ===")
# Under folded BN: c2b[j] = beta2[j] - sum_i c2_dc[j, i] * mu_a1[i](sigma_p, L, rho_c)
# Check the OLS slope s where c2b ~ -s * (c2_dc @ mu_a1) and residual std(beta2)!
for L in [10.0, 14.0, 18.0]:
    R_s = np.exp(-dist / L)
    for rho_c in [0.88, 0.92, 0.95]:
        for sp in [0.20, 0.22, 0.24, 0.25, 0.27, 0.30]:
            C_rgb = (4 * sp)**2 * np.array([[1.0, rho_c, rho_c**1.8],
                                            [rho_c, 1.0, rho_c],
                                            [rho_c**1.8, rho_c, 1.0]])
            dy0 = (y_arr[:, None] - y_arr[None, :]) % N
            dx0 = (x_arr[:, None] - x_arr[None, :]) % N
            Rpp = C_rgb[c_arr[:, None], c_arr[None, :]] * R_s[dy0, dx0]
            s1 = np.sqrt(np.sum(W_src * (Rpp @ W_src), axis=0))
            mu_a1 = s1 * norm.pdf(beta1_bn / s1) + beta1_bn * norm.cdf(beta1_bn / s1)
            pred_b2 = -(c2_dc @ mu_a1)
            # OLS slope of c2b on pred_b2 (with intercept)
            slope = np.cov(c2b, pred_b2)[0, 1] / np.var(pred_b2)
            resid = c2b - pred_b2
            if L == 14.0 and rho_c == 0.92:
                print(f"  L={L:4.1f}, rho={rho_c:.2f}, sp={sp:.2f}: mean(s1)={s1.mean():.3f}, "
                      f"OLS_slope(c2b vs -W2@mu_a1)={slope:.4f}, resid mean={resid.mean():+.4f}, std={resid.std():.4f}")
            elif sp in [0.22, 0.25, 0.28] and rho_c == 0.92:
                print(f"  L={L:4.1f}, rho={rho_c:.2f}, sp={sp:.2f}: mean(s1)={s1.mean():.3f}, "
                      f"OLS_slope(c2b vs -W2@mu_a1)={slope:.4f}, resid mean={resid.mean():+.4f}, std={resid.std():.4f}")

# Check ALSO direct least-squares of c2b on -c2_dc (64 eqs for 32 unknowns mu_a1_true)!
mu_a1_ols, _, _, _ = np.linalg.lstsq(-c2_dc, c2b, rcond=None)
print(f"\nDirect OLS mu_a1 from (-c2_dc, c2b): mean={mu_a1_ols.mean():.4f}, min={mu_a1_ols.min():.4f}, max={mu_a1_ols.max():.4f}")
# Compare against model mu_a1 at L=14, rho=0.92, sp=0.25 and sp=0.28!
R_s = np.exp(-dist / 14.0)
for sp in [0.22, 0.25, 0.28]:
    C_rgb = (4 * sp)**2 * np.array([[1.0, 0.92, 0.92**1.8], [0.92, 1.0, 0.92], [0.92**1.8, 0.92, 1.0]])
    dy0 = (y_arr[:, None] - y_arr[None, :]) % N; dx0 = (x_arr[:, None] - x_arr[None, :]) % N
    Rpp = C_rgb[c_arr[:, None], c_arr[None, :]] * R_s[dy0, dx0]
    s1 = np.sqrt(np.sum(W_src * (Rpp @ W_src), axis=0))
    mu_a1 = s1 * norm.pdf(beta1_bn / s1) + beta1_bn * norm.cdf(beta1_bn / s1)
    print(f"  Model mu_a1 (sp={sp:.2f}): mean={mu_a1.mean():.4f}, corr with OLS={np.corrcoef(mu_a1, mu_a1_ols)[0,1]:.4f}, diff_rms={np.sqrt(np.mean((mu_a1-mu_a1_ols)**2)):.4f}")

# 2. INSPECT THE SAVED CANDIDATES' conv2_w, conv2_b, conv3_b DIFFERENCES AND ANALYTICAL LUMINANCE RESPONSE!
print("\n=== 2. INSPECTING CANDIDATE WEIGHTS & ANALYTICAL DC RESPONSE ON BRIGHT vs DARK ===")
cands = {
    '2_meh_c1': np.load('/work/cand_2_meh_c1.npz'),
    '3_hs_c32': np.load('/work/cand_3_hs_c32.npz'),
    '4_hs_480': np.load('/work/cand_4_hs_480.npz'),
    '5_hs_480_c3b': np.load('/work/cand_5_hs_480_c3b.npz'),
    '6_meh_480_c3b': np.load('/work/cand_6_meh_480_c3b.npz'),
}

# Check conv2_w DC sum, conv2_b shift, and correlation of (b2_new - c2b) with c2b!
for name, d in cands.items():
    db2 = d['conv2_b'] - c2b
    dw2_dc = d['conv2_w'].sum(axis=(1, 2, 3)) - c2w.sum(axis=(1, 2, 3))
    print(f"{name:15s}: mean(db2)={db2.mean():+.4f}, std(db2)={db2.std():.4f}, "
          f"corr(db2, c2b)={np.corrcoef(db2, c2b)[0,1]:+.4f}, corr(db2, -sum_w2)={np.corrcoef(db2, -c2w.sum(axis=(1,2,3)))[0,1]:+.4f}, "
          f"mean(dw2_dc)={dw2_dc.mean():+.4f}")

# 3. CHECK ANALYTICAL 1ST & 2ND HERMITE MOMENTS OF Z_cam^(1) AND Z_cam^(2) W.R.T. LUMINANCE U_bar!
# Specifically: check the EXACT analytical slope and quadratic curvature of conv2 pre-activations
# as a function of U_bar (green/luminance) for cand_2, cand_3, cand_4!
print("\n=== 3. ANALYTICAL CHECK OF CONV1 + CONV2 RESPONSE VS LUMINANCE U_bar (HERMITE MOMENTS, ZERO INPUTS) ===")
# Using our exact analytical Hermite/Mehler moments on L=14, rho_c=0.92, sp=0.25:
S_s = np.real(np.fft.fft2(R_s))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))
C_rgb = np.array([[1.0, 0.92, 0.92**1.8], [0.92, 1.0, 0.92], [0.92**1.8, 0.92, 1.0]])
C_uu = A @ C_rgb @ A.T; C_up = A @ C_rgb
mu_u = 0.5 + A @ (mu_p - 0.5)
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
std_xu = 4.0 * sigma_u

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
z1, w1_gh = hermegauss(25); w1_gh /= np.sqrt(2 * np.pi)
M_herm = 8
a_herm = np.zeros((3, M_herm)); nv = np.zeros(3)
for c in range(3):
    u_half_c = 0.5 * A[c].sum()
    u_nodes = np.clip(mu_u[c] + sigma_u[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
    s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_nodes)
    v_grid = np.clip(u_nodes[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0)
    xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
    g_u = xy_grid @ ne_w
    v_u = ((xy_grid - g_u[:, None])**2) @ ne_w
    nv[c] = np.sum(gh_w * v_u)
    f_m = 1.0
    for m in range(M_herm):
        if m > 0: f_m *= m
        cm = np.zeros(m + 1); cm[m] = 1.0
        a_herm[c, m] = np.sum(gh_w * g_u * (hermeval(gh_z, cm) / np.sqrt(f_m)))

He_z1 = np.zeros((M_herm, len(z1)))
f_m = 1.0
for m in range(M_herm):
    if m > 0: f_m *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(f_m)

# Check E[Z2_cam | U_bar = z1] - E[Z2_src | U_bar = z1] at z1 = -2.0 (very dark), 0.0 (mid), +2.0 (very bright)!
# Notice: this is PURELY the analytical conditional expectation E[Z2 | U_bar] over the Gaussian prior!
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]
var_ubar = sum(R_bb[(2*(ky1-ky2)) % N, (2*(kx1-kx2)) % N] / R_bb[0, 0]
               for (ky1, kx1) in grid_pos for (ky2, kx2) in grid_pos)
std_ubar = np.sqrt(var_ubar)
r_xy_ubar = np.zeros((15, 45)); cov_xp_ubar = np.zeros((15, 45))
for p, (ky, kx) in enumerate(grid_pos):
    r_sum = np.zeros(45); c_sum = np.zeros(45)
    for (qy, qx) in grid_pos:
        dy = (2*(ky-qy) + y_arr) % N; dx = (2*(kx-qx) + x_arr) % N
        r_sum += (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
        c_sum += C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
    r_xy_ubar[p] = r_sum / std_ubar; cov_xp_ubar[p] = c_sum / std_ubar

dy0 = (y_arr[:, None] - y_arr[None, :]) % N; dx0 = (x_arr[:, None] - x_arr[None, :]) % N
c1m = c_arr[:, None]; c2m = c_arr[None, :]
R_pp0 = C_rgb[c1m, c2m] * R_s[dy0, dx0]
rho_u0 = (C_uu[c1m, c2m] * R_bb[dy0, dx0]) / (std_xu[c1m] * std_xu[c2m])
R_yy0 = sum(np.outer(a_herm[c_arr, m], a_herm[c_arr, m]) * (rho_u0 ** m) for m in range(1, M_herm)) + np.diag(nv[c_arr])
mu_y_vec = a_herm[c_arr, 0]

# True E[Z2_src | U_bar = z1]
W2_src = c2w.reshape(64, 480)
v_src = (W_src.T @ cov_xp_ubar.T).reshape(480)
# Conditional std of each Z1_src[ch, p] given U_bar:
var_z1_src = np.repeat(np.sum(W_src * (R_pp0 @ W_src), axis=0), 15)
s_src_c = np.sqrt(np.maximum(1e-10, var_z1_src - v_src**2))
m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1)
mu_a1_src_t = s_src_c[:, None] * norm.pdf(m_src_t / s_src_c[:, None]) + m_src_t * norm.cdf(m_src_t / s_src_c[:, None])
E_z2_src_t = c2b[:, None] + W2_src @ mu_a1_src_t # (64, T)

# Compare against E[Z2_cam | U_bar = z1] for cand_2, cand_3, cand_4!
idx_dark = np.argmin(np.abs(z1 - (-2.0)))
idx_mid  = np.argmin(np.abs(z1 - 0.0))
idx_brt  = np.argmin(np.abs(z1 - (+2.0)))
print(f"Evaluating analytical E[Z2 | U_bar=z] RMS error across 64 conv2 channels at z={z1[idx_dark]:.2f} (dark), {z1[idx_mid]:.2f} (mid), {z1[idx_brt]:.2f} (bright):")
for name in ['2_meh_c1', '3_hs_c32', '4_hs_480']:
    d = cands[name]
    W1c = d['conv1_w'].reshape(32, 45).T
    b1c = d['conv1_b']
    W2c = d['conv2_w'].reshape(64, 480)
    b2c = d['conv2_b']
    b_eff = b1c + W1c.T @ mu_y_vec
    V_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        xy_m = a_herm[c_arr, m][None, :] * (r_xy_ubar ** m)
        V_m[m - 1] = (W1c.T @ xy_m.T).reshape(480)
    m_cam_t = np.repeat(b_eff, 15)[:, None] + V_m.T @ He_z1[1:]
    var_z1_cam = np.repeat(np.sum(W1c * (R_yy0 @ W1c), axis=0), 15)
    s_cam_c = np.sqrt(np.maximum(1e-10, var_z1_cam - np.sum(V_m**2, axis=0)))
    mu_a1_cam_t = s_cam_c[:, None] * norm.pdf(m_cam_t / s_cam_c[:, None]) + m_cam_t * norm.cdf(m_cam_t / s_cam_c[:, None])
    E_z2_cam_t = b2c[:, None] + W2c @ mu_a1_cam_t
    err = E_z2_cam_t - E_z2_src_t
    rms_all = np.sqrt(np.sum((err**2) * w1_gh[None, :]) / 64.0)
    print(f"  {name:12s}: RMS_dark={np.sqrt(np.mean(err[:,idx_dark]**2)):.4f}, "
          f"RMS_mid={np.sqrt(np.mean(err[:,idx_mid]**2)):.4f}, "
          f"RMS_bright={np.sqrt(np.mean(err[:,idx_brt]**2)):.4f}, RMS_total={rms_all:.4f}")
