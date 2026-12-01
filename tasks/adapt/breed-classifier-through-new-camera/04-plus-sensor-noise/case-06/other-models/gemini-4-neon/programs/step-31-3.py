# WHY: Analytically test four weight-engineering improvements (2-layer joint deconvolution-denoising via sharper conv1 + full-noise 480x480 conv2, Beta vs clipped-Gaussian marginal, BN-inferred prior L=18/sp=0.26 vs L=14/sp=0.25, and valid_w2 border-aware conv2_b) under the exact PSD 960x960 Hermite evaluator.
import numpy as np
from scipy.stats import norm, beta as beta_dist
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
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

def relu_hermite_coeffs(b, K=28):
    b = np.asarray(b, dtype=np.float64)
    out = np.zeros((K + 1,) + b.shape)
    phi = norm.pdf(b); Phi = norm.cdf(b)
    out[0] = phi + b * Phi; out[1] = Phi
    Hp2 = np.ones_like(b); Hp1 = b.copy(); sf = 1.0
    for k in range(2, K + 1):
        sf *= np.sqrt(k)
        if k == 2: Hc = Hp2
        elif k == 3: Hc = Hp1
        else: Hc = b * Hp1 - (k - 3) * Hp2; Hp2, Hp1 = Hp1, Hc
        out[k] = ((-1.0) ** k) * phi * Hc / sf
    return out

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

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
z1, w1_gh = hermegauss(25); w1_gh /= np.sqrt(2 * np.pi)
M_herm = 8
He_z1 = np.zeros((M_herm, len(z1)))
fm = 1.0
for m in range(M_herm):
    if m > 0: fm *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(fm)

def build_env(L_use, rho_c_use, sigma_p, marginal='clip_gauss'):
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
            u_lo, u_hi = 0.5 - u_half_c, 0.5 + u_half_c
            if marginal == 'clip_gauss':
                u_nodes = np.clip(mu_u_loc[c] + sigma_u_loc[c] * gh_z, u_lo, u_hi)
            elif marginal == 'beta':
                # Map standard normal gh_z -> Beta on [u_lo, u_hi] with exact mean mu_u_loc[c] and std sigma_u_loc[c]!
                m_t = np.clip((mu_u_loc[c] - u_lo) / (u_hi - u_lo), 0.05, 0.95)
                v_t = min((sigma_u_loc[c] / (u_hi - u_lo))**2, 0.9 * m_t * (1 - m_t))
                k_ab = m_t * (1 - m_t) / v_t - 1.0
                al, be = m_t * k_ab, (1 - m_t) * k_ab
                cdf_z = np.clip(norm.cdf(gh_z), 1e-12, 1.0 - 1e-12)
                u_nodes = u_lo + (u_hi - u_lo) * beta_dist.ppf(cdf_z, al, be)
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

    a_h, nv = get_hermite(mu_u, sigma_u)
    mu_y_vec = a_h[c_arr, 0]

    def bpc(sy, sx):
        dy = (y_arr[:, None] - y_arr[None, :] - sy) % N
        dx = (x_arr[:, None] - x_arr[None, :] - sx) % N
        c1 = c_arr[:, None]; c2 = c_arr[None, :]
        Rpp = C_rgb[c1, c2] * R_s[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        Ryy_lin = np.outer(a_h[c_arr, 1], a_h[c_arr, 1]) * rho_u
        Ryy_nl = sum(np.outer(a_h[c_arr, m], a_h[c_arr, m]) * (rho_u ** m) for m in range(2, M_herm))
        same = ((c1 == c2) & (dy == 0) & (dx == 0)) * nv[c1]
        Ryy = Ryy_lin + Ryy_nl + same
        Ryp = (a_h[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
        return Rpp, Ryy, Ryp, Ryy_lin, Ryy_nl, same

    sb = {(dy_g, dx_g): bpc(2*dy_g, 2*dx_g) for dy_g in range(-4, 5) for dx_g in range(-2, 3)}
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
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, sb=sb, r_xy_ubar=r_xy_ubar, cov_xp_ubar=cov_xp_ubar,
                get_hermite=get_hermite)

def exact_960(env, W_cam, b_cam, K_relu=28):
    sb = env['sb']
    Z_ss = np.zeros((32, 15, 32, 15)); Z_cc = np.zeros((32, 15, 32, 15)); Z_sc = np.zeros((32, 15, 32, 15))
    Wss_d = {k: W_src.T @ v[0] @ W_src for k, v in sb.items()}
    Wcc_d = {k: W_cam.T @ v[1] @ W_cam for k, v in sb.items()}
    Wsc_d = {k: W_src.T @ sb[(-k[0], -k[1])][2].T @ W_cam for k in sb}
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            dk = (ky2-ky1, kx2-kx1)
            Z_ss[:, p1, :, p2] = Wss_d[dk]; Z_cc[:, p1, :, p2] = Wcc_d[dk]; Z_sc[:, p1, :, p2] = Wsc_d[dk]
    Z_ss = Z_ss.reshape(480, 480); Z_cc = Z_cc.reshape(480, 480); Z_sc = Z_sc.reshape(480, 480)
    b_cam_eff = b_cam + W_cam.T @ env['mu_y_vec']
    v_src = (W_src.T @ env['cov_xp_ubar'].T).reshape(480)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1)
    V_cam_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        xy_m = env['a_h'][c_arr, m][None, :] * (env['r_xy_ubar'] ** m)
        V_cam_m[m - 1] = (W_cam.T @ xy_m.T).reshape(480)
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + V_cam_m.T @ He_z1[1:]
    J960 = np.block([[Z_ss - np.outer(v_src, v_src), Z_sc - np.outer(v_src, V_cam_m[0])],
                     [(Z_sc - np.outer(v_src, V_cam_m[0])).T, Z_cc - V_cam_m.T @ V_cam_m]])
    J960 = 0.5 * (J960 + J960.T)
    ev, evec = np.linalg.eigh(J960)
    if ev[0] < 1e-10: J960 = (evec * np.maximum(ev, 1e-10)) @ evec.T
    s960 = np.sqrt(np.diag(J960))
    R960 = J960 / np.outer(s960, s960); np.fill_diagonal(R960, 1.0)
    m960_t = np.vstack([m_src_t, m_cam_t])
    beta960_t = m960_t / s960[:, None]
    Ck = relu_hermite_coeffs(beta960_t, K=K_relu)
    mu_t = s960[:, None] * Ck[0]; mu960 = mu_t @ w1_gh
    dm = mu_t - mu960[:, None]
    S960 = (dm * w1_gh[None, :]) @ dm.T
    Rk = R960.copy()
    for k in range(1, K_relu + 1):
        sck = s960[:, None] * Ck[k]
        S960 += ((sck * w1_gh[None, :]) @ sck.T) * Rk
        if k < K_relu: Rk = Rk * R960
    ex_v = (s960[:, None]**2) * ((1 + beta960_t**2)*norm.cdf(beta960_t) + beta960_t*norm.pdf(beta960_t) - Ck[0]**2)
    ap_v = (s960[:, None]**2) * np.sum(Ck[1:]**2, axis=0)
    S960[np.diag_indices(960)] += np.maximum(0.0, (ex_v - ap_v) @ w1_gh)
    return mu960[:480], mu960[480:], S960[:480,:480], S960[480:,480:], S960[:480,480:]

# 1. Compare Beta vs Clipped-Gaussian marginal Hermite coefficients!
env18_g = build_env(18.0, 0.93, 0.255, 'clip_gauss')
env18_b = build_env(18.0, 0.93, 0.255, 'beta')
env10_b = build_env(10.0, 0.90, 0.225, 'beta')

print("=== 1. BETA vs CLIPPED-GAUSSIAN HERMITE COEFFICIENTS (L=18, sp=0.255) ===")
for c in range(3):
    print(f"  Ch {c} clip_gauss: a0={env18_g['a_h'][c,0]:+.4f}, a1={env18_g['a_h'][c,1]:.4f}, a2={env18_g['a_h'][c,2]:+.4f}, a3={env18_g['a_h'][c,3]:+.4f}, std_n={np.sqrt(env18_g['nv'][c]):.4f}")
    print(f"  Ch {c} beta      : a0={env18_b['a_h'][c,0]:+.4f}, a1={env18_b['a_h'][c,1]:.4f}, a2={env18_b['a_h'][c,2]:+.4f}, a3={env18_b['a_h'][c,3]:+.4f}, std_n={np.sqrt(env18_b['nv'][c]):.4f}")

# 2. TEST LEVER 3: SHARPER CONV1 (tau_c1 < 1, gamma_nl in {0, 0.5, 1}) + FULL-NOISE 480x480 CONV2!
print("\n=== 2. LEVER 3: 2-LAYER JOINT DECONVOLUTION-DENOISING (conv1 tau_n, gamma_nl -> exact 480x480 conv2) ===")
Rpp0, Ryy0, Ryp0, Ryy_lin0, Ryy_nl0, Ryy_n0 = env18_b['sb'][(0, 0)]
idx_c = np.arange(32) * 15 + 7

def build_hs_conv1(env, tau_n=1.0, gamma_nl=1.0):
    Rpp0_, _, _, _, _, _ = env['sb'][(0, 0)]
    W_hs = np.zeros((45, 32)); b_hs = np.zeros(32)
    vars_src = np.sum(W_src * (Rpp0_ @ W_src), axis=0); stds_src = np.sqrt(vars_src)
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
        if gamma_nl > 0:
            for m in range(2, M_herm):
                Ryy_i += gamma_nl * np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
        Ryy_i += tau_n * np.diag(nv_i[c_arr])
        Ryp_i = s_loc[c1m] * env['C_up'][c1m, c2m] * env['R_bp'][dy0, dx0]
        w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
        W_hs[:, i] = w_i
        dx_p_i = 4.0 * (A_inv @ (mu_u_i - env['mu_u']))
        b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]
    return W_hs, b_hs

def eval_on_env(env, Wc, bc, W2c, b2c):
    ms, mc, Sss, Scc, Ssc = exact_960(env, Wc, bc)
    var_s = np.sum((W2_src @ Sss) * W2_src, axis=1)
    dm = (W2c @ mc + b2c) - (W2_src @ ms + c2b)
    ve = var_s - 2*np.sum((W2_src @ Ssc) * W2c, axis=1) + np.sum((W2c @ Scc) * W2c, axis=1)
    return np.sqrt(np.sum(ve + dm**2) / np.sum(var_s))

for mode in ['Mehler', 'HS0']:
    for tau_n in [0.3, 0.5, 0.75, 1.0]:
        for g_nl in [0.0, 1.0]:
            if mode == 'Mehler':
                Wc = np.linalg.solve(Ryy_lin0 + g_nl * Ryy_nl0 + tau_n * Ryy_n0, Ryp0 @ W_src)
                bc = c1b + (w_dc @ mu_x) - (Wc.T @ env18_b['mu_y_vec'])
            else:
                Wc, bc = build_hs_conv1(env18_b, tau_n=tau_n, gamma_nl=g_nl)
            ms, mc, Sss, Scc, Ssc = exact_960(env18_b, Wc, bc)
            C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
            W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
            W2_480 = np.linalg.solve(Scc + 0.015 * np.eye(480), Ssc.T @ W2_src.T + 0.015 * W2_c32.T).T
            b2_480 = c2b + W2_src @ ms - W2_480 @ mc
            r18 = eval_on_env(env18_b, Wc, bc, W2_480, b2_480)
            r10 = eval_on_env(env10_b, Wc, bc, W2_480, b2_480)
            print(f"  {mode:6s} tau_n={tau_n:.2f} g_nl={g_nl:.1f}: ||W1||={np.linalg.norm(Wc):5.1f} ||W2||_rel={np.linalg.norm(W2_480)/np.linalg.norm(W2_src):.3f} | "
                  f"L18_relRMSE={r18:.4f} | L10_relRMSE={r10:.4f}")
