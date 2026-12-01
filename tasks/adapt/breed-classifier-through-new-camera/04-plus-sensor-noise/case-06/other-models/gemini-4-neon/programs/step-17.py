# WHY: Build and save 7 analytically derived candidate networks (from color-only baseline up to exact PSD 480x480 spatio-channel conv2 Wiener + Half-Space conv1 + conv3_b compensation) and prepare a 16-image natural-statistics test set (clean and exact camera-transformed) for EXECUTE verification.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from numpy.polynomial.hermite_e import hermegauss, hermeval

net_keys = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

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

def relu_hermite_coeffs(beta, K=32):
    beta = np.asarray(beta, dtype=np.float64)
    out = np.zeros((K + 1,) + beta.shape)
    phi = norm.pdf(beta); Phi = norm.cdf(beta)
    out[0] = phi + beta * Phi; out[1] = Phi
    He_prev2 = np.ones_like(beta); He_prev1 = beta.copy()
    sqrt_fact = 1.0
    for k in range(2, K + 1):
        sqrt_fact *= np.sqrt(k)
        if k == 2: He_cur = He_prev2
        elif k == 3: He_cur = He_prev1
        else:
            He_cur = beta * He_prev1 - (k - 3) * He_prev2
            He_prev2, He_prev1 = He_prev1, He_cur
        out[k] = ((-1.0) ** k) * phi * He_cur / sqrt_fact
    return out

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
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
z1, w1_gh = hermegauss(25); w1_gh /= np.sqrt(2 * np.pi)
M_herm = 8
He_z1 = np.zeros((M_herm, len(z1)))
fact = 1.0
for m in range(M_herm):
    if m > 0: fact *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(fact)

W_src = c1w.reshape(32, 45).T
W2_src = c2w.reshape(64, 480)
c3_dc = c3w.sum(axis=(2, 3))

# Prior: L=14.0, rho_c=0.92, sigma_p=0.25 (derived from conv1_w BN variance uniformity + natural photo stats)
L_use, rho_c_use, sigma_p = 14.0, 0.92, 0.25
R_s = np.exp(-dist / L_use)
S_s = np.real(np.fft.fft2(R_s))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))
C_rgb = (4 * sigma_p)**2 * np.array([[1.0, rho_c_use, rho_c_use**1.8],
                                     [rho_c_use, 1.0, rho_c_use],
                                     [rho_c_use**1.8, rho_c_use, 1.0]])
C_uu = A @ C_rgb @ A.T; C_up = A @ C_rgb
mu_u = 0.5 + A @ (mu_p - 0.5)
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
std_xu = 4.0 * sigma_u

def get_hermite(mu_u_loc, sigma_u_loc):
    a_h = np.zeros((3, M_herm)); nv = np.zeros(3)
    for c in range(3):
        u_half_c = 0.5 * A[c].sum()
        u_nodes = np.clip(mu_u_loc[c] + sigma_u_loc[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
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
            a_h[c, m] = np.sum(gh_w * g_u * (hermeval(gh_z, cm) / np.sqrt(f_m)))
    return a_h, nv

a_herm, noise_var_y = get_hermite(mu_u, sigma_u)
mu_y_vec = a_herm[c_arr, 0]

def build_patch_cov(sy, sx):
    dy = (y_arr[:, None] - y_arr[None, :] - sy) % N
    dx = (x_arr[:, None] - x_arr[None, :] - sx) % N
    c1 = c_arr[:, None]; c2 = c_arr[None, :]
    Rpp = C_rgb[c1, c2] * R_s[dy, dx]
    rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
    Ryy = np.zeros((45, 45))
    for m in range(1, M_herm):
        Ryy += np.outer(a_herm[c_arr, m], a_herm[c_arr, m]) * (rho_u ** m)
    same = (c1 == c2) & (dy == 0) & (dx == 0)
    Ryy += same * noise_var_y[c1]
    Ryp = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
    return Rpp, Ryy, Ryp

shift_blocks = {(dy_g, dx_g): build_patch_cov(2*dy_g, 2*dx_g)
                for dy_g in range(-4, 5) for dx_g in range(-2, 3)}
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

def exact_960(W_cam, b_cam, K_relu=32):
    Z_ss = np.zeros((32, 15, 32, 15)); Z_cc = np.zeros((32, 15, 32, 15)); Z_sc = np.zeros((32, 15, 32, 15))
    Wss_d = {}; Wcc_d = {}; Wsc_d = {}
    for d, (Rpp, Ryy, Ryp) in shift_blocks.items():
        Wss_d[d] = W_src.T @ Rpp @ W_src
        Wcc_d[d] = W_cam.T @ Ryy @ W_cam
        Wsc_d[d] = W_src.T @ shift_blocks[(-d[0], -d[1])][2].T @ W_cam
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            d = (ky2 - ky1, kx2 - kx1)
            Z_ss[:, p1, :, p2] = Wss_d[d]; Z_cc[:, p1, :, p2] = Wcc_d[d]; Z_sc[:, p1, :, p2] = Wsc_d[d]
    Z_ss = Z_ss.reshape(480, 480); Z_cc = Z_cc.reshape(480, 480); Z_sc = Z_sc.reshape(480, 480)
    b_cam_eff = b_cam + W_cam.T @ mu_y_vec
    v_src = (W_src.T @ cov_xp_ubar.T).reshape(480)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1)
    V_cam_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        xy_m = a_herm[c_arr, m][None, :] * (r_xy_ubar ** m)
        V_cam_m[m - 1] = (W_cam.T @ xy_m.T).reshape(480)
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + V_cam_m.T @ He_z1[1:]
    Z_ss_c = Z_ss - np.outer(v_src, v_src)
    Z_cc_c = Z_cc - V_cam_m.T @ V_cam_m
    Z_sc_c = Z_sc - np.outer(v_src, V_cam_m[0])
    J960 = np.block([[Z_ss_c, Z_sc_c], [Z_sc_c.T, Z_cc_c]])
    J960 = 0.5 * (J960 + J960.T)
    evals, evecs = np.linalg.eigh(J960)
    if evals[0] < 1e-10:
        J960 = (evecs * np.maximum(evals, 1e-10)) @ evecs.T
    s960 = np.sqrt(np.diag(J960))
    R960 = J960 / np.outer(s960, s960); np.fill_diagonal(R960, 1.0)
    m960_t = np.vstack([m_src_t, m_cam_t])
    beta960_t = m960_t / s960[:, None]
    C_k = relu_hermite_coeffs(beta960_t, K=K_relu)
    mu_t = s960[:, None] * C_k[0]
    mu960 = mu_t @ w1_gh
    dm = mu_t - mu960[:, None]
    Cov_between = (dm * w1_gh[None, :]) @ dm.T
    Cov_within = np.zeros((960, 960))
    Rk = R960.copy()
    for k in range(1, K_relu + 1):
        sc_k = s960[:, None] * C_k[k]
        Cov_within += ((sc_k * w1_gh[None, :]) @ sc_k.T) * Rk
        if k < K_relu: Rk = Rk * R960
    exact_var_t = (s960[:, None]**2) * ((1 + beta960_t**2) * norm.cdf(beta960_t) + beta960_t * norm.pdf(beta960_t) - C_k[0]**2)
    approx_var_t = (s960[:, None]**2) * np.sum(C_k[1:]**2, axis=0)
    Cov_within[np.diag_indices(960)] += np.maximum(0.0, (exact_var_t - approx_var_t) @ w1_gh)
    S960 = 0.5 * ((Cov_between + Cov_within) + (Cov_between + Cov_within).T)
    return mu960[:480], mu960[480:], S960[:480, :480], S960[480:, 480:], S960[:480, 480:]

def compute_delta_b1(W_cam):
    R_pp0, R_yy0, R_yp0 = shift_blocks[(0, 0)]
    vars_s = np.sum(W_src * (R_pp0 @ W_src), axis=0)
    vars_c = np.sum(W_cam * (R_yy0 @ W_cam), axis=0)
    cov_sc = np.sum(W_cam * (R_yp0 @ W_src), axis=0)
    rhos = np.clip(cov_sc / np.sqrt(vars_s * vars_c), 0.0, 0.9999)
    deltas = np.zeros(32)
    for i in range(32):
        s_src = np.sqrt(vars_s[i]); s_est = np.sqrt(vars_c[i])
        s_err = np.sqrt(max(1e-12, 1.0 - rhos[i]**2)) * s_src
        # Conditional mean of Z_src given Z_cam = u is beta1_bn[i] + (cov_sc[i]/vars_c[i]) * (u - beta1_bn[i])
        slope_g = cov_sc[i] / vars_c[i]
        u_pts = beta1_bn[i] + s_est * gh_z
        m_cond = beta1_bn[i] + slope_g * (u_pts - beta1_bn[i])
        g_pts = s_err * norm.pdf(m_cond / s_err) + m_cond * norm.cdf(m_cond / s_err)
        def f_d(d):
            r = np.maximum(0.0, u_pts + d)
            X = np.column_stack([r, np.ones_like(r)])
            coef, _, _, _ = np.linalg.lstsq(X * np.sqrt(gh_w)[:, None], g_pts * np.sqrt(gh_w), rcond=None)
            return np.sum(gh_w * (X @ coef - g_pts)**2)
        deltas[i] = minimize_scalar(f_d, bounds=(-0.3, 0.8), method='bounded').x
    return deltas

def compute_db3(W2_new, b2_new, ms, mc, Sss, Scc):
    std_s = np.sqrt(np.maximum(1e-10, np.sum((W2_src @ Sss) * W2_src, axis=1)))
    std_e = np.sqrt(np.maximum(1e-10, np.sum((W2_new @ Scc) * W2_new, axis=1)))
    m_s = c2b + W2_src @ ms
    m_e = b2_new + W2_new @ mc
    mu_a2_s = std_s * norm.pdf(m_s / std_s) + m_s * norm.cdf(m_s / std_s)
    mu_a2_e = std_e * norm.pdf(m_e / std_e) + m_e * norm.cdf(m_e / std_e)
    return c3_dc @ (mu_a2_s - mu_a2_e)

def save_cand(path, w1, b1, w2=None, b2=None, b3=None):
    d = {k: np.array(W[k], dtype=np.float64) for k in net_keys}
    d['conv1_w'] = w1.T.reshape(32, 3, 3, 5).astype(np.float64)
    d['conv1_b'] = b1.astype(np.float64)
    if w2 is not None: d['conv2_w'] = w2.reshape(64, 32, 5, 3).astype(np.float64)
    if b2 is not None: d['conv2_b'] = b2.astype(np.float64)
    if b3 is not None: d['conv3_b'] = b3.astype(np.float64)
    for k in net_keys:
        assert d[k].shape == W[k].shape and d[k].dtype == np.float64
        assert np.all(np.isfinite(d[k])) and np.max(np.abs(d[k])) <= 1e6
    np.savez(path, **d)
    print(f"Saved {path}: ||c1w||={np.linalg.norm(d['conv1_w']):.2f}, ||c2w||={np.linalg.norm(d['conv2_w']):.2f}, ||db3||={np.linalg.norm(d['conv3_b']-c3b):.3f}")

# Build conv1 variants
R_pp0, R_yy0, R_yp0 = shift_blocks[(0, 0)]
eff_slope = a_herm[:, 1] / std_xu
M_col = A_inv @ np.diag(1.0 / eff_slope)
W_col = np.einsum('kcij,cd->kdij', c1w, M_col).reshape(32, 45).T
b_col = c1b + (w_dc @ mu_x) - (W_col.T @ mu_y_vec)

W_meh = np.linalg.solve(R_yy0, R_yp0 @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ mu_y_vec)
db1_meh = compute_delta_b1(W_meh)

W_hs = np.zeros((45, 32)); b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp0 @ W_src), axis=0); stds_src = np.sqrt(vars_src)
center_u_cov = np.array([[C_up[c, c2] * R_bp[(-y2) % N, (-x2) % N] for (c2, y2, x2) in coords] for c in range(3)])
dy0 = (y_arr[:, None] - y_arr[None, :]) % N; dx0 = (x_arr[:, None] - x_arr[None, :]) % N
c1m = c_arr[:, None]; c2m = c_arr[None, :]
rho_u0 = (C_uu[c1m, c2m] * R_bb[dy0, dx0]) / (std_xu[c1m] * std_xu[c2m])
for i in range(32):
    w = W_src[:, i]; s_i = stds_src[i]; beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w
    mu_u_i = mu_u + 0.25 * (cov_xu_zi / s_i) * mills
    sig_u_i = np.sqrt(np.maximum(1e-4, sigma_u**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i)))
    ah_i, nv_i = get_hermite(mu_u_i, sig_u_i)
    s_loc = ah_i[:, 1] / (4.0 * sig_u_i)
    Ryy_i = s_loc[c1m] * s_loc[c2m] * C_uu[c1m, c2m] * R_bb[dy0, dx0]
    for m in range(2, M_herm):
        Ryy_i += np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
    Ryy_i += np.diag(nv_i[c_arr])
    Ryp_i = s_loc[c1m] * C_up[c1m, c2m] * R_bp[dy0, dx0]
    w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - mu_u))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]
db1_hs = compute_delta_b1(W_hs)

idx_c = np.arange(32) * 15 + 7

# Cand 1: Color-only + linear gamma
save_cand('/work/cand_1_col.npz', W_col, b_col)

# Cand 2: Mehler-Wiener conv1 + mean-only conv2_b
ms, mc_m, Sss, Scc_m, Ssc_m = exact_960(W_meh, b_meh)
b2_m_mean = c2b + W2_src @ (ms - mc_m)
save_cand('/work/cand_2_meh_c1.npz', W_meh, b_meh, W2_src, b2_m_mean)

# Cand 3: HalfSpace+db1 conv1 + pointwise 32x32 C_full in conv2
ms, mc_hd, Sss, Scc_hd, Ssc_hd = exact_960(W_hs, b_hs + db1_hs)
C32_hd = np.linalg.solve(Scc_hd[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc_hd[np.ix_(idx_c, idx_c)].T).T
d32_hd = ms[idx_c] - C32_hd @ mc_hd[idx_c]
W2_c32_hd = np.einsum('jiyx,ik->jkyx', c2w, C32_hd).reshape(64, 480)
b2_c32_hd = c2b + np.einsum('jiyx,i->j', c2w, d32_hd)
save_cand('/work/cand_3_hs_c32.npz', W_hs, b_hs + db1_hs, W2_c32_hd, b2_c32_hd)

# Cand 4: HalfSpace+db1 conv1 + 480x480 Wiener conv2 (lam=0.015 -> C32)
W2_480_hd = np.linalg.solve(Scc_hd + 0.015 * np.eye(480), Ssc_hd.T @ W2_src.T + 0.015 * W2_c32_hd.T).T
b2_480_hd = c2b + W2_src @ ms - W2_480_hd @ mc_hd
save_cand('/work/cand_4_hs_480.npz', W_hs, b_hs + db1_hs, W2_480_hd, b2_480_hd)

# Cand 5: Same as Cand 4 + exact conv3_b mean compensation
db3_hd = compute_db3(W2_480_hd, b2_480_hd, ms, mc_hd, Sss, Scc_hd)
save_cand('/work/cand_5_hs_480_c3b.npz', W_hs, b_hs + db1_hs, W2_480_hd, b2_480_hd, c3b + db3_hd)

# Cand 6: Global Mehler+db1 + 480x480 Wiener conv2 + conv3_b
ms, mc_md, Sss, Scc_md, Ssc_md = exact_960(W_meh, b_meh + db1_meh)
C32_md = np.linalg.solve(Scc_md[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc_md[np.ix_(idx_c, idx_c)].T).T
d32_md = ms[idx_c] - C32_md @ mc_md[idx_c]
W2_c32_md = np.einsum('jiyx,ik->jkyx', c2w, C32_md).reshape(64, 480)
W2_480_md = np.linalg.solve(Scc_md + 0.015 * np.eye(480), Ssc_md.T @ W2_src.T + 0.015 * W2_c32_md.T).T
b2_480_md = c2b + W2_src @ ms - W2_480_md @ mc_md
db3_md = compute_db3(W2_480_md, b2_480_md, ms, mc_md, Sss, Scc_md)
save_cand('/work/cand_6_meh_480_c3b.npz', W_meh, b_meh + db1_meh, W2_480_md, b2_480_md, c3b + db3_md)

# Cand 7: HalfSpace (NO db1) + 480x480 Wiener conv2 + conv3_b
ms, mc_h0, Sss, Scc_h0, Ssc_h0 = exact_960(W_hs, b_hs)
C32_h0 = np.linalg.solve(Scc_h0[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc_h0[np.ix_(idx_c, idx_c)].T).T
W2_c32_h0 = np.einsum('jiyx,ik->jkyx', c2w, C32_h0).reshape(64, 480)
W2_480_h0 = np.linalg.solve(Scc_h0 + 0.015 * np.eye(480), Ssc_h0.T @ W2_src.T + 0.015 * W2_c32_h0.T).T
b2_480_h0 = c2b + W2_src @ ms - W2_480_h0 @ mc_h0
db3_h0 = compute_db3(W2_480_h0, b2_480_h0, ms, mc_h0, Sss, Scc_h0)
save_cand('/work/cand_7_hs0_480_c3b.npz', W_hs, b_hs, W2_480_h0, b2_480_h0, c3b + db3_h0)

# Now generate 16 diverse, natural-statistics 64x64 synthetic pet-portrait-like test images
# (multi-scale 1/f^2 backgrounds + distinct foreground blobs/ears/eyes/fur textures spanning dark Bombay to bright Samoyed & all colors!)
rng = np.random.default_rng(20261129)

def make_pink_field(rng, alpha=2.2):
    # 64x64 zero-mean unit-std 1/f^alpha spatial field
    fy_ = np.fft.fftfreq(64) * 2 * np.pi
    fx_ = np.fft.fftfreq(64) * 2 * np.pi
    FY_, FX_ = np.meshgrid(fy_, fx_, indexing='ij')
    w0 = 2 * np.pi / 64.0
    amp = 1.0 / (w0**2 + FY_**2 + FX_**2)**(alpha / 4.0)
    z = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    fld = np.real(np.fft.ifft2(z * amp))
    return (fld - fld.mean()) / (fld.std() + 1e-8)

yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')

# 16 diverse breed-like color/luminance/texture archetypes:
specs = [
    # (fg_rgb, bg_rgb, fg_tex_std, mask_type, alpha)
    ([0.08, 0.08, 0.09], [0.55, 0.50, 0.42], 0.06, 'cat', 2.4),     # 0: Bombay-like (very dark!)
    ([0.92, 0.91, 0.89], [0.25, 0.35, 0.22], 0.07, 'dog', 2.4),     # 1: Samoyed-like (very bright!)
    ([0.62, 0.38, 0.22], [0.42, 0.48, 0.35], 0.12, 'cat', 2.0),     # 2: Abyssinian-like (warm orange-brown textured)
    ([0.48, 0.50, 0.54], [0.72, 0.68, 0.62], 0.08, 'cat', 2.4),     # 3: British Shorthair (blue-grey)
    ([0.82, 0.76, 0.65], [0.35, 0.30, 0.28], 0.08, 'siamese', 2.4), # 4: Siamese-like (cream + dark mask)
    ([0.75, 0.60, 0.55], [0.30, 0.32, 0.36], 0.06, 'cat', 2.6),     # 5: Sphynx-like (pinkish smooth)
    ([0.55, 0.32, 0.18], [0.65, 0.68, 0.58], 0.10, 'bicolor', 2.2), # 6: St Bernard / Basset (brown+white patches)
    ([0.72, 0.60, 0.45], [0.45, 0.52, 0.40], 0.09, 'siamese', 2.2), # 7: Pug-like (fawn + dark muzzle)
    ([0.50, 0.50, 0.52], [0.22, 0.28, 0.20], 0.14, 'dog', 1.8),     # 8: Keeshond-like (silver-grey fluffy high-freq)
    ([0.88, 0.85, 0.80], [0.60, 0.50, 0.45], 0.10, 'cat', 2.2),     # 9: Persian-like (fluffy white/cream)
    ([0.65, 0.42, 0.25], [0.20, 0.25, 0.30], 0.10, 'bicolor', 2.0), # 10: Boxer-like (fawn+white on dark bg)
    ([0.12, 0.11, 0.10], [0.18, 0.17, 0.16], 0.08, 'cat', 2.2),     # 11: Dark-on-dark Bombay stress test!
    ([0.90, 0.90, 0.90], [0.82, 0.84, 0.86], 0.06, 'dog', 2.4),     # 12: Bright-on-bright Samoyed stress test!
    ([0.38, 0.28, 0.18], [0.75, 0.72, 0.68], 0.13, 'dog', 1.9),     # 13: Dark brown dog on bright bg
    ([0.78, 0.55, 0.35], [0.35, 0.45, 0.55], 0.11, 'cat', 2.1),     # 14: Ginger cat on blue-ish bg
    ([0.45, 0.40, 0.36], [0.55, 0.60, 0.42], 0.12, 'bicolor', 2.0), # 15: Mid-tone textured bicolor
]

p_test = np.zeros((16, 3, 64, 64), dtype=np.float64)
for idx, (fg, bg, tex, mtype, alp) in enumerate(specs):
    fg = np.array(fg)[:, None, None]; bg = np.array(bg)[:, None, None]
    # Background with natural 1/f^2 variation + slight chroma variation
    bg_l = make_pink_field(rng, alpha=2.6)
    bg_c = make_pink_field(rng, alpha=2.8)
    bg_img = bg + 0.12 * bg_l[None] + 0.03 * np.array([1.0, -0.5, -0.5])[:, None, None] * bg_c[None]

    # Foreground head/body silhouette + ears/eyes
    cy = rng.uniform(-0.15, 0.15); cx = rng.uniform(-0.15, 0.15)
    rx = rng.uniform(0.38, 0.55); ry = rng.uniform(0.42, 0.58)
    head = np.exp(-(((yy - cy)/ry)**2 + ((xx - cx)/rx)**2)**2 * 3.0)
    # Ears
    ear_l = np.exp(-(((yy - (cy - 0.42))/0.22)**2 + ((xx - (cx - 0.28))/0.16)**2) * 3.0)
    ear_r = np.exp(-(((yy - (cy - 0.42))/0.22)**2 + ((xx - (cx + 0.28))/0.16)**2) * 3.0)
    mask = np.clip(head + 0.8 * ear_l + 0.8 * ear_r, 0.0, 1.0)
    # Fur texture (luminance + slight chroma)
    f_l = make_pink_field(rng, alpha=alp)
    f_c = make_pink_field(rng, alpha=alp + 0.4)
    fg_img = fg + tex * f_l[None] + 0.25 * tex * np.array([1.0, -0.4, -0.6])[:, None, None] * f_c[None]

    if mtype == 'siamese':
        # Dark central muzzle/face mask
        face = np.exp(-(((yy - (cy + 0.08))/0.22)**2 + ((xx - cx)/0.22)**2) * 2.5)
        fg_img = fg_img * (1 - 0.72 * face[None]) + 0.10 * face[None]
    elif mtype == 'bicolor':
        # White blaze/chest patch
        blaze = np.exp(-(((yy - (cy + 0.20))/0.35)**2 + ((xx - cx)/0.18)**2) * 2.5)
        fg_img = fg_img * (1 - 0.85 * blaze[None]) + 0.90 * blaze[None]

    # Eyes (dark pupils + specular catchlights)
    eye_l = np.exp(-(((yy - (cy - 0.08))/0.06)**2 + ((xx - (cx - 0.16))/0.07)**2) * 2.0)
    eye_r = np.exp(-(((yy - (cy - 0.08))/0.06)**2 + ((xx - (cx + 0.16))/0.07)**2) * 2.0)
    eyes = np.clip(eye_l + eye_r, 0.0, 1.0)
    fg_img = fg_img * (1 - 0.85 * eyes[None]) + 0.06 * eyes[None]

    img = mask[None] * fg_img + (1 - mask[None]) * bg_img
    p_test[idx] = np.clip(img, 0.0, 1.0)

# Apply EXACT camera pipeline to p_test!
def apply_camera(p_batch, rng_cam):
    # p_batch: (N, 3, 64, 64) in [0, 1]
    N_b = p_batch.shape[0]
    b = np.zeros_like(p_batch)
    # Separable 11-tap blur with reflect padding, first along H (axis 2), then along W (axis 3)
    for n in range(N_b):
        for c in range(3):
            img = p_batch[n, c]
            # Along H
            pad_h = np.pad(img, ((5, 5), (0, 0)), mode='reflect')
            tmp = sum(blur[k] * pad_h[k:k+64, :] for k in range(11))
            # Along W
            pad_w = np.pad(tmp, ((0, 0), (5, 5)), mode='reflect')
            b[n, c] = sum(blur[k] * pad_w[:, k:k+64] for k in range(11))
    # u = 0.5 + A @ (b - 0.5)
    u = 0.5 + np.einsum('cd,ndhw->nchw', A, b - 0.5)
    # Sensor noise
    e = rng_cam.standard_normal(u.shape)
    sigma_v = np.sqrt(noise[0]**2 + noise[1]**2 * u)
    v = np.clip(u + e * sigma_v, 0.0, 1.0)
    # Power-law response
    y = 0.5 * (2.0 * v) ** gamma[None, :, None, None]
    return y

y_test = apply_camera(p_test, np.random.default_rng(777))
x_clean16 = ((p_test - 0.5) / 0.25).astype(np.float64)
x_cam16 = ((y_test - 0.5) / 0.25).astype(np.float64)
np.save('/work/x_clean16.npy', x_clean16)
np.save('/work/x_cam16.npy', x_cam16)

print("\nTest set stats:")
print(f"  p_test: mean={p_test.mean(axis=(0,2,3)).round(3)}, std={p_test.std(axis=(0,2,3)).round(3)}, min={p_test.min():.3f}, max={p_test.max():.3f}")
# Check empirical adjacent-pixel correlation of p_test!
r01 = np.mean([np.corrcoef(p_test[i, :, :, :-1].ravel(), p_test[i, :, :, 1:].ravel())[0, 1] for i in range(16)])
print(f"  p_test empirical adjacent-pixel corr R(0,1) = {r01:.4f}")
print(f"  x_cam16: min={x_cam16.min():.3f}, max={x_cam16.max():.3f}")
