# WHY: Compare conv1 variants (LinearGamma, Mehler, HalfSpace, HalfSpace+delta_b1) under exact PSD 480x480 conv2 adaptation, inspect conv2_b border offset magnitudes, check sigma_p sensitivity, and compute exact analytical conv2->conv3 compensation and implied conv4_b shift.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
c3w, c3b = W['conv3_w'], W['conv3_b']
c4w, c4b = W['conv4_w'], W['conv4_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x

def relu_hermite_coeffs(beta, K=30):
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

def build_env(L_use=14.0, rho_c_use=0.92, sigma_p=0.25):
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
        Ryy_lin = np.outer(a_herm[c_arr, 1], a_herm[c_arr, 1]) * rho_u + same * noise_var_y[c1]
        Ryp = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
        return Rpp, Ryy, Ryp, Ryy_lin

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

    return dict(R_s=R_s, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_herm=a_herm,
                noise_var_y=noise_var_y, mu_y_vec=mu_y_vec, shift_blocks=shift_blocks,
                r_xy_ubar=r_xy_ubar, cov_xp_ubar=cov_xp_ubar, get_hermite=get_hermite)

def exact_960(env, W_cam, b_cam, K_relu=28):
    sb = env['shift_blocks']
    Z_ss = np.zeros((32, 15, 32, 15)); Z_cc = np.zeros((32, 15, 32, 15)); Z_sc = np.zeros((32, 15, 32, 15))
    Wss_d = {}; Wcc_d = {}; Wsc_d = {}
    for d, (Rpp, Ryy, Ryp, _) in sb.items():
        Wss_d[d] = W_src.T @ Rpp @ W_src
        Wcc_d[d] = W_cam.T @ Ryy @ W_cam
        Wsc_d[d] = W_src.T @ sb[(-d[0], -d[1])][2].T @ W_cam
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            d = (ky2 - ky1, kx2 - kx1)
            Z_ss[:, p1, :, p2] = Wss_d[d]; Z_cc[:, p1, :, p2] = Wcc_d[d]; Z_sc[:, p1, :, p2] = Wsc_d[d]
    Z_ss = Z_ss.reshape(480, 480); Z_cc = Z_cc.reshape(480, 480); Z_sc = Z_sc.reshape(480, 480)

    b_cam_eff = b_cam + W_cam.T @ env['mu_y_vec']
    v_src = (W_src.T @ env['cov_xp_ubar'].T).reshape(480)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1)
    V_cam_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        xy_m = env['a_herm'][c_arr, m][None, :] * (env['r_xy_ubar'] ** m)
        V_cam_m[m - 1] = (W_cam.T @ xy_m.T).reshape(480)
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + V_cam_m.T @ He_z1[1:]

    Z_ss_c = Z_ss - np.outer(v_src, v_src)
    Z_cc_c = Z_cc - V_cam_m.T @ V_cam_m
    Z_sc_c = Z_sc - np.outer(v_src, V_cam_m[0])
    J960 = np.block([[Z_ss_c, Z_sc_c], [Z_sc_c.T, Z_cc_c]])
    J960 = 0.5 * (J960 + J960.T)
    evals, evecs = np.linalg.eigh(J960)
    if evals[0] < 1e-10:
        evals = np.maximum(evals, 1e-10)
        J960 = (evecs * evals) @ evecs.T

    s960 = np.sqrt(np.diag(J960))
    R960 = J960 / np.outer(s960, s960)
    np.fill_diagonal(R960, 1.0)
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

env = build_env(14.0, 0.92, 0.25)
R_pp0, R_yy0, R_yp0, R_yy0_lin = env['shift_blocks'][(0, 0)]

# 1. LinearGamma-Wiener
W_lin = np.linalg.solve(R_yy0_lin, R_yp0 @ W_src)
b_lin = c1b + (w_dc @ mu_x) - (W_lin.T @ env['mu_y_vec'])

# 2. Mehler-Wiener
W_meh = np.linalg.solve(R_yy0, R_yp0 @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ env['mu_y_vec'])

# 3. HalfSpace-Mehler
W_hs = np.zeros((45, 32)); b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp0 @ W_src), axis=0); stds_src = np.sqrt(vars_src)
center_u_cov = np.array([[env['C_up'][c, c2] * env['R_bp'][(-y2) % N, (-x2) % N] for (c2, y2, x2) in coords] for c in range(3)])
dy0 = (y_arr[:, None] - y_arr[None, :]) % N; dx0 = (x_arr[:, None] - x_arr[None, :]) % N
c1m = c_arr[:, None]; c2m = c_arr[None, :]
rho_u0 = (env['C_uu'][c1m, c2m] * env['R_bb'][dy0, dx0]) / (env['std_xu'][c1m] * env['std_xu'][c2m])
for i in range(32):
    w = W_src[:, i]; s_i = stds_src[i]; beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w
    mu_u_i = env['mu_u'] + 0.25 * (cov_xu_zi / s_i) * mills
    sig_u_i = np.sqrt(np.maximum(1e-4, env['sigma_u']**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i)))
    ah_i, nv_i = env['get_hermite'](mu_u_i, sig_u_i)
    s_loc = ah_i[:, 1] / (4.0 * sig_u_i)
    Ryy_i = s_loc[c1m] * s_loc[c2m] * env['C_uu'][c1m, c2m] * env['R_bb'][dy0, dx0]
    for m in range(2, M_herm):
        Ryy_i += np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
    Ryy_i += np.diag(nv_i[c_arr])
    Ryp_i = s_loc[c1m] * env['C_up'][c1m, c2m] * env['R_bp'][dy0, dx0]
    w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - env['mu_u']))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]

# 4. Bayes delta_b1 for HalfSpace
vars_est = np.sum(W_meh * (R_yp0 @ W_src), axis=0)
rhos_m = np.sqrt(np.clip(vars_est / vars_src, 0, 1))
deltas_b1 = np.zeros(32)
for i in range(32):
    s_src = stds_src[i]; s_est = rhos_m[i] * s_src
    s_err = np.sqrt(max(1e-12, 1.0 - rhos_m[i]**2)) * s_src
    u_pts = beta1_bn[i] + s_est * gh_z
    g_pts = s_err * norm.pdf(u_pts / s_err) + u_pts * norm.cdf(u_pts / s_err)
    def f_d(d):
        r = np.maximum(0.0, u_pts + d)
        X = np.column_stack([r, np.ones_like(r)])
        coef, _, _, _ = np.linalg.lstsq(X * np.sqrt(gh_w)[:, None], g_pts * np.sqrt(gh_w), rcond=None)
        return np.sum(gh_w * (X @ coef - g_pts)**2)
    deltas_b1[i] = minimize_scalar(f_d, bounds=(-0.3, 0.8), method='bounded').x

print("=== 1. CONV1 VARIANTS PAIRED WITH 32x32 C_full AND 480x480 CONV2 WIENER ===")
idx_c = np.arange(32) * 15 + 7
best_tuple = None
for label, Wc, bc in [("LinearGamma", W_lin, b_lin),
                      ("Mehler", W_meh, b_meh),
                      ("HalfSpace", W_hs, b_hs),
                      ("HalfSpace+db1", W_hs, b_hs + deltas_b1)]:
    ms, mc, Sss, Scc, Ssc = exact_960(env, Wc, bc)
    var_s = np.sum((W2_src @ Sss) * W2_src, axis=1)
    C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
    d32 = ms[idx_c] - C32 @ mc[idx_c]
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    b2_c32 = c2b + np.einsum('jiyx,i->j', c2w, d32)
    W2_480 = np.linalg.solve(Scc + 0.015 * np.eye(480), Ssc.T @ W2_src.T + 0.015 * W2_c32.T).T
    b2_480 = c2b + W2_src @ ms - W2_480 @ mc

    r_c32 = np.sqrt(np.sum(var_s - 2*np.sum((W2_src@Ssc)*W2_c32,1) + np.sum((W2_c32@Scc)*W2_c32,1)) / var_s.sum())
    r_480 = np.sqrt(np.sum(var_s - 2*np.sum((W2_src@Ssc)*W2_480,1) + np.sum((W2_480@Scc)*W2_480,1)) / var_s.sum())
    print(f"{label:15s}: C32 relRMSE={r_c32:.4f} (||b2-c2b||={np.linalg.norm(b2_c32-c2b):.3f}) | "
          f"480 relRMSE={r_480:.4f} (||b2-c2b||={np.linalg.norm(b2_480-c2b):.3f}, max|b2-c2b|={np.max(np.abs(b2_480-c2b)):.3f})")
    if label == "HalfSpace+db1":
        best_tuple = (ms, mc, Sss, Scc, Ssc, W2_480, b2_480, W2_c32, b2_c32)

# 2. EXACT ANALYTICAL CONV2 -> CONV3 POST-RELU ANALYSIS!
print("\n=== 2. EXACT ANALYTICAL CONV2 -> CONV3 POST-RELU COMPENSATION ===")
ms, mc, Sss, Scc, Ssc, W2_480, b2_480, W2_c32, b2_c32 = best_tuple
# Compute joint 128x128 Gaussian covariance of (Z2_src, Z2_cam) at a single conv2 pixel!
Z2_ss = W2_src @ Sss @ W2_src.T # (64, 64)
Z2_cc = W2_480 @ Scc @ W2_480.T # (64, 64)
Z2_sc = W2_src @ Ssc @ W2_480.T # (64, 64)
J128 = np.block([[Z2_ss, Z2_sc], [Z2_sc.T, Z2_cc]])
J128 = 0.5 * (J128 + J128.T)
ev, evec = np.linalg.eigh(J128)
if ev[0] < 1e-10:
    J128 = (evec * np.maximum(ev, 1e-10)) @ evec.T
s128 = np.sqrt(np.diag(J128))
R128 = J128 / np.outer(s128, s128); np.fill_diagonal(R128, 1.0)
m2_src = c2b + W2_src @ ms
m2_cam = b2_480 + W2_480 @ mc
m128 = np.concatenate([m2_src, m2_cam])
beta128 = m128 / s128

C_k2 = relu_hermite_coeffs(beta128, K=30) # (31, 128)
mu2_all = s128 * C_k2[0]
mu_a2_s, mu_a2_c = mu2_all[:64], mu2_all[64:]
S128 = np.zeros((128, 128))
Rk = R128.copy()
for k in range(1, 31):
    sc_k = s128 * C_k2[k]
    S128 += np.outer(sc_k, sc_k) * Rk
    if k < 30: Rk = Rk * R128
exact_v2 = (s128**2) * ((1 + beta128**2) * norm.cdf(beta128) + beta128 * norm.pdf(beta128) - C_k2[0]**2)
approx_v2 = (s128**2) * np.sum(C_k2[1:]**2, axis=0)
S128[np.diag_indices(128)] += np.maximum(0.0, exact_v2 - approx_v2)

Sa2_ss = S128[:64, :64]; Sa2_cc = S128[64:, 64:]; Sa2_sc = S128[:64, 64:]
var_a2 = np.diag(Sa2_ss)
mse_a2_raw = np.diag(Sa2_ss + Sa2_cc - Sa2_sc - Sa2_sc.T) + (mu_a2_c - mu_a2_s)**2
mse_a2_mean = np.diag(Sa2_ss + Sa2_cc - Sa2_sc - Sa2_sc.T)
c2_diag = np.diag(Sa2_sc) / np.diag(Sa2_cc)
mse_a2_diag = var_a2 - (np.diag(Sa2_sc)**2) / np.diag(Sa2_cc)
C64 = np.linalg.solve(Sa2_cc + 0.005 * np.eye(64), Sa2_sc.T).T
d64 = mu_a2_s - C64 @ mu_a2_c
Err_a2_64 = C64 @ Sa2_cc @ C64.T - C64 @ Sa2_sc.T - Sa2_sc @ C64.T + Sa2_ss
mse_a2_64 = np.diag(Err_a2_64)

print(f"conv2 post-ReLU relRMSE:")
print(f"  Raw (no conv3_b fix): {np.sqrt(mse_a2_raw.sum()/var_a2.sum()):.4f}")
print(f"  Mean-only conv3_b   : {np.sqrt(mse_a2_mean.sum()/var_a2.sum()):.4f} (||db3||={np.linalg.norm(c3_dc @ (mu_a2_s - mu_a2_c)):.3f}, max={np.max(np.abs(c3_dc @ (mu_a2_s - mu_a2_c))):.3f})")
print(f"  Diagonal C64 -> c3  : {np.sqrt(mse_a2_diag.sum()/var_a2.sum()):.4f} (diag range=[{c2_diag.min():.3f}, {c2_diag.max():.3f}], ||db3||={np.linalg.norm(c3_dc @ (mu_a2_s - c2_diag*mu_a2_c)):.3f})")
print(f"  Full 64x64 C64 -> c3: {np.sqrt(mse_a2_64.sum()/var_a2.sum()):.4f} (||C64-I||={np.linalg.norm(C64-np.eye(64)):.3f}, ||db3||={np.linalg.norm(c3_dc @ d64):.3f})")

# Check conv3 unfolded BN bias & implied conv4_b shift!
beta3_bn = c3b + c3_dc @ mu_a2_s
print(f"Check conv3 unfolded beta3 = c3b + c3_dc @ mu_a2_s: mean={beta3_bn.mean():+.3f}, std={beta3_bn.std():.3f} (vs c3b std={c3b.std():.3f}!)")
# Approximate conv3 pre-act variance loss (independent spatial upper bound):
v3_loss = np.einsum('jiyx,ik,jkyx->j', c3w, Err_a2_64, c3w)
v3_tot = np.einsum('jiyx,ik,jkyx->j', c3w, Sa2_ss, c3w)
print(f"conv3 pre-act relRMSE (spatial-indep upper bound): {np.sqrt(v3_loss.sum()/v3_tot.sum()):.4f}")
