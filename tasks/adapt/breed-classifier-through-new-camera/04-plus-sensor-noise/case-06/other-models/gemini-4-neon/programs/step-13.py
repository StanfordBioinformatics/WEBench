# WHY: Compute the exact 480x480 spatio-channel post-ReLU covariance of conv1 over conv2's 5x3 stride-2 patch to measure true conv2 pre-activation RMSE, test full 480x480 spatio-channel conv2 Wiener adaptation vs 32x32 C_full, and quantify the implied conv3_b shift.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
c3w = W['conv3_w']  # (96, 64, 3, 3)
c3b = W['conv3_b']  # (96,)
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

L_use = 14.0
rho_c_use = 0.92
sigma_p = 0.25
R_s = np.exp(-dist / L_use)
S_s = np.real(np.fft.fft2(R_s))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))

C_rgb = (4 * sigma_p)**2 * np.array([[1.0, rho_c_use, rho_c_use**1.8],
                                     [rho_c_use, 1.0, rho_c_use],
                                     [rho_c_use**1.8, rho_c_use, 1.0]])
C_uu = A @ C_rgb @ A.T
C_up = A @ C_rgb
mu_u = 0.5 + A @ (mu_p - 0.5)
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
std_xu = 4.0 * sigma_u

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
M_herm = 8

def get_hermite(mu_u_loc, sigma_u_loc):
    a_h = np.zeros((3, M_herm))
    nv = np.zeros(3)
    for c in range(3):
        u_half_c = 0.5 * A[c].sum()
        u_nodes = np.clip(mu_u_loc[c] + sigma_u_loc[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
        s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_nodes)
        v_grid = np.clip(u_nodes[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0)
        xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
        g_u = xy_grid @ ne_w
        v_u = ((xy_grid - g_u[:, None])**2) @ ne_w
        nv[c] = np.sum(gh_w * v_u)
        fact = 1.0
        for m in range(M_herm):
            if m > 0: fact *= m
            cm = np.zeros(m + 1); cm[m] = 1.0
            a_h[c, m] = np.sum(gh_w * g_u * (hermeval(gh_z, cm) / np.sqrt(fact)))
    return a_h, nv

a_herm, noise_var_y = get_hermite(mu_u, sigma_u)

# Build 45x45 single-patch matrices for conv1
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])

def build_patch_cov(shift_y, shift_x):
    # Cov between patch at (0,0) and patch at (shift_y, shift_x)
    # dy[a, b] = (y_arr[a] - (y_arr[b] + shift_y)) % N
    dy = (y_arr[:, None] - y_arr[None, :] - shift_y) % N
    dx = (x_arr[:, None] - x_arr[None, :] - shift_x) % N
    c1 = c_arr[:, None]
    c2 = c_arr[None, :]
    Rpp = C_rgb[c1, c2] * R_s[dy, dx]
    rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
    Ryy = np.zeros((45, 45))
    for m in range(1, M_herm):
        Ryy += np.outer(a_herm[c_arr, m], a_herm[c_arr, m]) * (rho_u ** m)
    # Add pixel noise where same channel AND same pixel (y1 == y2 + shift_y and x1 == x2 + shift_x)
    same = (c1 == c2) & (dy == 0) & (dx == 0)
    Ryy += same * noise_var_y[c1]
    Ryp = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
    return Rpp, Ryy, Ryp

R_pp0, R_yy0, R_yp0 = build_patch_cov(0, 0)
mu_y_vec = a_herm[c_arr, 0]

W_src = c1w.reshape(32, 45).T # (45, 32)
W_meh = np.linalg.solve(R_yy0, R_yp0 @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ mu_y_vec)

# Also build HalfSpace-Mehler W_hs, b_hs
W_hs = np.zeros((45, 32))
b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp0 @ W_src), axis=0)
stds_src = np.sqrt(vars_src)
center_u_cov = np.array([[C_up[c, c2] * R_bp[(-y2) % N, (-x2) % N] for (c2, y2, x2) in coords] for c in range(3)])
for i in range(32):
    w = W_src[:, i]
    s_i = stds_src[i]
    beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w
    mu_u_i = mu_u + 0.25 * (cov_xu_zi / s_i) * mills
    sig_u_i = np.sqrt(np.maximum(1e-4, sigma_u**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i)))
    ah_i, nv_i = get_hermite(mu_u_i, sig_u_i)
    s_loc = ah_i[:, 1] / (4.0 * sig_u_i)
    dy0 = (y_arr[:, None] - y_arr[None, :]) % N
    dx0 = (x_arr[:, None] - x_arr[None, :]) % N
    c1 = c_arr[:, None]; c2 = c_arr[None, :]
    rho_u0 = (C_uu[c1, c2] * R_bb[dy0, dx0]) / (std_xu[c1] * std_xu[c2])
    Ryy_i = s_loc[c1] * s_loc[c2] * C_uu[c1, c2] * R_bb[dy0, dx0]
    for m in range(2, M_herm):
        Ryy_i += np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
    Ryy_i += np.diag(nv_i[c_arr])
    Ryp_i = s_loc[c1] * C_up[c1, c2] * R_bp[dy0, dx0]
    w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - mu_u))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]

# Now compute the EXACT 480x480 spatio-channel post-ReLU covariances for a given (W_cam, b_cam)!
# Positions in conv2's 5x3 grid: p_idx = 0..14 -> stride-2 input coords (2*ky, 2*kx) with ky in [-2,-1,0,1,2], kx in [-1,0,1]
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]
# Conditioning variable for the 5x3 patch: center-pixel U_1(0, 0) OR average Green across the 5x3 patch!
# Even better: for ANY pair of positions (p1, p2) at relative offset (2*dy_g, 2*dx_g),
# condition on the MIDPOINT U_mid = (U_1(p1) + U_1(p2)) / sqrt(2*(1 + rho(p1,p2))), which is unit variance
# AND symmetric between p1 and p2 AND has maximal correlation with BOTH p1 and p2!!
# Check: since U_mid has equal correlation with p1 and p2, E[He_m(U_a) | U_mid = z] = (rho_{a, mid})^m * He_m(z) EXACTLY!

z1, w1_gh = hermegauss(21); w1_gh /= np.sqrt(2 * np.pi)
z2, w2_gh = hermegauss(21); w2_gh /= np.sqrt(2 * np.pi)
He_z1 = np.zeros((M_herm, len(z1)))
fact = 1.0
for m in range(M_herm):
    if m > 0: fact *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(fact)

# Vectorized bivariate normal E[ReLU(m1 + s1 U) ReLU(m2 + s2 (rho U + rem V))] over all 32x32 pairs at once!
def fast_pair_cov_block(m1_t, s1, m2_t, s2, Cov12):
    # m1_t: (32, T), m2_t: (32, T), s1: (32,), s2: (32,), Cov12: (32, 32)
    # Output: E[a1_i a2_j] of shape (32, 32)
    # Note: a1(i, t, u) = max(0, m1_t[i, t] + s1[i] * z2[u])
    a1 = np.maximum(0.0, m1_t[:, :, None] + s1[:, None, None] * z2[None, None, :]) # (32, T, U)
    a1_w = a1 * (w1_gh[None, :, None] * w2_gh[None, None, :]) # (32, T, U)
    rho = np.clip(Cov12 / np.outer(s1, s2), -0.999999, 0.999999) # (32, 32)
    rem = np.sqrt(1.0 - rho**2) # (32, 32)
    # Loop over j in 0..31 (32 iterations of vectorized (32, T, U)!)
    M = np.zeros((32, 32))
    for j in range(32):
        # m_cond[i, t, u] = m2_t[j, t] + s2[j] * rho[i, j] * z2[u]
        mc = m2_t[j, None, :, None] + (s2[j] * rho[:, j])[:, None, None] * z2[None, None, :] # (32, T, U)
        sc = (s2[j] * rem[:, j])[:, None, None] # (32, 1, 1)
        inv_sc = mc / sc
        bc = sc * norm.pdf(inv_sc) + mc * norm.cdf(inv_sc)
        M[:, j] = np.sum(a1_w * bc, axis=(1, 2))
    return M

def compute_480_covariances(W_cam, b_cam):
    # Compute all unique relative offsets (sy, sx) = (2*(ky1-ky2), 2*(kx1-kx2))
    # ky1-ky2 in -4..4, kx1-kx2 in -2..2 -> 9x5 = 45 offsets
    # Store 32x32 blocks keyed by (dy_g, dx_g)
    b_cam_eff = b_cam + W_cam.T @ mu_y_vec # mean pre-act at linear part
    # First compute marginal means mu_src, mu_cam (at offset 0,0)
    # And for each offset (dy_g, dx_g), compute E[a_src(0) a_src(d)], E[a_cam(0) a_cam(d)], E[a_src(0) a_cam(d)]!
    # Wait: E[a_src(0) a_cam(d)] is NOT symmetric in d -> -d unless we compute all 45 offsets (fast: ~0.03s each = 1.3s!)
    blocks_ss = {}
    blocks_cc = {}
    blocks_sc = {}
    mu_src = None
    mu_cam = None

    for dy_g in range(-4, 5):
        for dx_g in range(-2, 3):
            sy, sx = 2 * dy_g, 2 * dx_g
            Rpp_d, Ryy_d, Ryp_d = build_patch_cov(sy, sx)
            # Also need R_py_d = Cov(X_p(0), X_y(d)) = R_yp(-d)^T!
            _, _, Ryp_neg = build_patch_cov(-sy, -sx)
            Rpy_d = Ryp_neg.T

            # Midpoint conditioning variable U_mid = (U_1(0,0) + U_1(sy,sx)) / sqrt(2*(1 + rho_0d))
            rho_0d = R_bb[sy % N, sx % N] / R_bb[0, 0]
            denom = np.sqrt(2.0 * (1.0 + rho_0d))
            # Correlations of patch(0) and patch(d) with U_mid:
            # For patch at (0,0), pixel a=(c, y, x):
            # corr(U_a(0), U_mid) = (corr(U_a(0), U_1(0)) + corr(U_a(0), U_1(d))) / denom
            r_a0_u0 = (C_uu[c_arr, 1] * R_bb[y_arr % N, x_arr % N]) / (std_xu[c_arr] * std_xu[1])
            r_a0_ud = (C_uu[c_arr, 1] * R_bb[(y_arr - sy) % N, (x_arr - sx) % N]) / (std_xu[c_arr] * std_xu[1])
            r_a0_mid = (r_a0_u0 + r_a0_ud) / denom
            # For patch at (sy, sx), pixel b=(c, y+sy, x+sx):
            r_ad_u0 = (C_uu[c_arr, 1] * R_bb[(y_arr + sy) % N, (x_arr + sx) % N]) / (std_xu[c_arr] * std_xu[1])
            r_ad_ud = r_a0_u0
            r_ad_mid = (r_ad_u0 + r_ad_ud) / denom

            # Cov of X_p(0) and X_p(d) with U_mid:
            cxp0_u0 = C_up[1, c_arr] * R_bp[y_arr % N, x_arr % N] / std_xu[1]
            cxp0_ud = C_up[1, c_arr] * R_bp[(y_arr - sy) % N, (x_arr - sx) % N] / std_xu[1]
            cxp0_mid = (cxp0_u0 + cxp0_ud) / denom
            cxpd_u0 = C_up[1, c_arr] * R_bp[(y_arr + sy) % N, (x_arr + sx) % N] / std_xu[1]
            cxpd_mid = (cxpd_u0 + cxp0_u0) / denom

            # Conditional means given U_mid = z1:
            m_src0 = beta1_bn[:, None] + np.outer(W_src.T @ cxp0_mid, z1)
            m_srcd = beta1_bn[:, None] + np.outer(W_src.T @ cxpd_mid, z1)

            mxy0 = np.zeros((45, len(z1)))
            mxyd = np.zeros((45, len(z1)))
            cov_xy00_u = np.zeros((45, 45))
            cov_xydd_u = np.zeros((45, 45))
            cov_xy0d_u = np.zeros((45, 45))
            for m in range(1, M_herm):
                v0 = a_herm[c_arr, m] * (r_a0_mid ** m)
                vd = a_herm[c_arr, m] * (r_ad_mid ** m)
                mxy0 += np.outer(v0, He_z1[m])
                mxyd += np.outer(vd, He_z1[m])
                cov_xy00_u += np.outer(v0, v0)
                cov_xydd_u += np.outer(vd, vd)
                cov_xy0d_u += np.outer(v0, vd)
            m_cam0 = b_cam_eff[:, None] + W_cam.T @ mxy0
            m_camd = b_cam_eff[:, None] + W_cam.T @ mxyd

            # Conditional residual covariances:
            v1_0 = a_herm[c_arr, 1] * r_a0_mid
            v1_d = a_herm[c_arr, 1] * r_ad_mid

            Cs00 = W_src.T @ (R_pp0 - np.outer(cxp0_mid, cxp0_mid)) @ W_src
            Csdd = W_src.T @ (R_pp0 - np.outer(cxpd_mid, cxpd_mid)) @ W_src
            Cs0d = W_src.T @ (Rpp_d - np.outer(cxp0_mid, cxpd_mid)) @ W_src

            Cc00 = W_cam.T @ (R_yy0 - cov_xy00_u) @ W_cam
            Ccdd = W_cam.T @ (R_yy0 - cov_xydd_u) @ W_cam
            Cc0d = W_cam.T @ (Ryy_d - cov_xy0d_u) @ W_cam

            Csc0d = W_src.T @ (Rpy_d - np.outer(cxp0_mid, v1_d)) @ W_cam

            ss0 = np.sqrt(np.maximum(1e-10, np.diag(Cs00)))
            ssd = np.sqrt(np.maximum(1e-10, np.diag(Csdd)))
            sc0 = np.sqrt(np.maximum(1e-10, np.diag(Cc00)))
            scd = np.sqrt(np.maximum(1e-10, np.diag(Ccdd)))

            if dy_g == 0 and dx_g == 0:
                mu_src = (ss0[:, None] * norm.pdf(m_src0 / ss0[:, None]) + m_src0 * norm.cdf(m_src0 / ss0[:, None])) @ w1_gh
                mu_cam = (sc0[:, None] * norm.pdf(m_cam0 / sc0[:, None]) + m_cam0 * norm.cdf(m_cam0 / sc0[:, None])) @ w1_gh

            blocks_ss[(dy_g, dx_g)] = fast_pair_cov_block(m_src0, ss0, m_srcd, ssd, Cs0d)
            blocks_cc[(dy_g, dx_g)] = fast_pair_cov_block(m_cam0, sc0, m_camd, scd, Cc0d)
            blocks_sc[(dy_g, dx_g)] = fast_pair_cov_block(m_src0, ss0, m_camd, scd, Csc0d)

    # Assemble 480x480 covariance matrices (order: pos p in 0..14, ch i in 0..31 -> idx = i*15 + p to match c2w (64,32,5,3)!)
    # Wait: c2w has shape (64, 32, 5, 3), flattened as (64, 480) where index is (ch, ky, kx) = ch*15 + p!
    # Let's assemble as (32, 15, 32, 15) then reshape (480, 480)!
    S_ss = np.zeros((32, 15, 32, 15))
    S_cc = np.zeros((32, 15, 32, 15))
    S_sc = np.zeros((32, 15, 32, 15))
    mu_s_outer = np.outer(mu_src, mu_src)
    mu_c_outer = np.outer(mu_cam, mu_cam)
    mu_sc_outer = np.outer(mu_src, mu_cam)
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            d = (ky2 - ky1, kx2 - kx1) # shift from p1 to p2!
            S_ss[:, p1, :, p2] = blocks_ss[d] - mu_s_outer
            S_cc[:, p1, :, p2] = blocks_cc[d] - mu_c_outer
            S_sc[:, p1, :, p2] = blocks_sc[d] - mu_sc_outer

    S_ss = S_ss.reshape(480, 480)
    S_cc = S_cc.reshape(480, 480)
    S_sc = S_sc.reshape(480, 480)
    # Symmetrize exact numerical rounding
    S_ss = 0.5 * (S_ss + S_ss.T)
    S_cc = 0.5 * (S_cc + S_cc.T)
    return mu_src, mu_cam, S_ss, S_cc, S_sc

for label, Wc, bc in [("Mehler-Wiener", W_meh, b_meh), ("HalfSpace-Mehler", W_hs, b_hs)]:
    mu_s, mu_c, S_ss, S_cc, S_sc = compute_480_covariances(Wc, bc)
    print(f"\n=== 480x480 CONV2 ANALYSIS FOR {label} (elapsed {time.time()-t0:.1f}s) ===")
    print(f"min eig S_ss={np.linalg.eigvalsh(S_ss)[0]:.6f}, S_cc={np.linalg.eigvalsh(S_cc)[0]:.6f}")

    W2_src = c2w.reshape(64, 480) # (64, 480)
    mu_s_480 = np.repeat(mu_s, 15)
    mu_c_480 = np.repeat(mu_c, 15)

    # True conv2 pre-activation variances (using exact 480x480 spatial-channel covariance!)
    var_z2_src = np.sum((W2_src @ S_ss) * W2_src, axis=1)
    std_z2_src = np.sqrt(var_z2_src)
    # Check conv2 BN folded bias: c2b + W2_src @ mu_s_480!
    beta2_bn = c2b + W2_src @ mu_s_480
    print(f"Check conv2 true std: mean={std_z2_src.mean():.3f} (min={std_z2_src.min():.3f}, max={std_z2_src.max():.3f})")
    print(f"Check conv2 unfolded beta2 = c2b + W2@mu_s: mean={beta2_bn.mean():+.3f}, std={beta2_bn.std():.3f} (vs c2b std={c2b.std():.3f}!)")

    def eval_W2(name, W2_new, b2_new):
        # Pre-activation MSE of (W2_new A_cam + b2_new) vs (W2_src A_src + c2b)
        d_mean = (W2_new @ mu_c_480 + b2_new) - (W2_src @ mu_s_480 + c2b)
        var_err = (var_z2_src
                   - 2.0 * np.sum((W2_src @ S_sc) * W2_new, axis=1)
                   + np.sum((W2_new @ S_cc) * W2_new, axis=1))
        mse = var_err + d_mean**2
        rel = np.sqrt(mse.sum() / var_z2_src.sum())
        # Implied conv2 post-ReLU mean deficit -> conv3_b shift!
        var_est = np.sum((W2_new @ S_cc) * W2_new, axis=1)
        std_est = np.sqrt(np.maximum(1e-10, var_est))
        b2_est = W2_new @ mu_c_480 + b2_new
        mu_a2_src = std_z2_src * norm.pdf(beta2_bn / std_z2_src) + beta2_bn * norm.cdf(beta2_bn / std_z2_src)
        mu_a2_est = std_est * norm.pdf(b2_est / std_est) + b2_est * norm.cdf(b2_est / std_est)
        c3_dc = c3w.sum(axis=(2, 3)) # (96, 64)
        db3 = c3_dc @ (mu_a2_src - mu_a2_est)
        print(f"  {name:30s}: conv2 relRMSE={rel:.4f}, ||W2_new||/||W2||={np.linalg.norm(W2_new)/np.linalg.norm(W2_src):.3f}, "
              f"||db3||={np.linalg.norm(db3):.3f} (max={np.max(np.abs(db3)):.3f} vs ||c3b||={np.linalg.norm(c3b):.2f})")

    # (a) Unchanged conv2
    eval_W2("0. Unchanged conv2", W2_src, c2b)
    # (b) Mean-only conv2_b
    eval_W2("1. Mean-only conv2_b", W2_src, c2b + W2_src @ (mu_s_480 - mu_c_480))
    # (c) Pointwise 32x32 C_full (from offset (0,0) block)
    C00_cc = S_cc.reshape(32,15,32,15)[:, 7, :, 7]
    C00_sc = S_sc.reshape(32,15,32,15)[:, 7, :, 7]
    C32 = np.linalg.solve(C00_cc + 0.002 * np.eye(32), C00_sc.T).T
    d32 = mu_s - C32 @ mu_c
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    b2_c32 = c2b + np.einsum('jiyx,i->j', c2w, d32)
    eval_W2("2. Pointwise 32x32 C_full", W2_c32, b2_c32)

    # (d) Full 480x480 Spatio-Channel Wiener for conv2 (with ridge toward 0 and ridge toward C32!)
    for lam in [0.005, 0.02, 0.05, 0.10]:
        # Shrinkage toward W2_c32: min E||W A_c - W_s A_s||^2 + lam ||W - W2_c32||^2
        # => (S_cc + lam I) W^T = S_sc^T W_s^T + lam W2_c32^T
        W2_480 = np.linalg.solve(S_cc + lam * np.eye(480), S_sc.T @ W2_src.T + lam * W2_c32.T).T
        b2_480 = c2b + W2_src @ mu_s_480 - W2_480 @ mu_c_480
        eval_W2(f"3. Full 480x480 (lam={lam:.3f})", W2_480, b2_480)
