# WHY: Implement and verify the exact 6-mask zero-padding-aware conv2 analytical objective and gradient w.r.t. (W1, b1), and build Gen-3 border-exact multi-prior joint (conv1, conv2) analytic candidates with cross-prior verification.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
net_keys = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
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

def relu_hermite_coeffs(b, K=22):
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

shift_list = [(dy_g, dx_g) for dy_g in range(-4, 5) for dx_g in range(-2, 3)]
shift_to_idx = {d: idx for idx, d in enumerate(shift_list)}
pair_to_shift = np.zeros((15, 15), dtype=int)
for p1, (ky1, kx1) in enumerate(grid_pos):
    for p2, (ky2, kx2) in enumerate(grid_pos):
        pair_to_shift[p1, p2] = shift_to_idx[(ky2 - ky1, kx2 - kx1)]
shift_pairs = [np.argwhere(pair_to_shift == s) for s in range(len(shift_list))]

# Exact spatial-average zero-padding mask matrices M2 (480x480) and v_valid (480,) over ALL 16x16=256 conv2 outputs!
M2_15 = np.zeros((15, 15))
v_valid_15 = np.zeros(15)
for oh in range(16):
    for ow in range(16):
        m = np.array([1.0 if (0 <= 2*oh + ky < 32 and 0 <= 2*ow + kx < 32) else 0.0 for (ky, kx) in grid_pos])
        v_valid_15 += m / 256.0
        M2_15 += np.outer(m, m) / 256.0
v_valid = np.tile(v_valid_15, 32) # (480,)
M2 = np.tile(M2_15, (32, 32))     # (480, 480)
Cov_m = M2 - np.outer(v_valid, v_valid) # PSD border-mask covariance!
print(f"Exact 256-pixel conv2 mask check: min eig(M2)={np.linalg.eigvalsh(M2_15)[0]:.4e}, min eig(Cov_m_15)={np.linalg.eigvalsh(M2_15 - np.outer(v_valid_15, v_valid_15))[0]:.4e}, mean(v_valid)={v_valid.mean():.4f}")

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
sm_z, sm_w = hermegauss(15); sm_w /= np.sqrt(2 * np.pi)
M_herm = 12

z1_1d, w1_1d = hermegauss(9); w1_1d /= np.sqrt(2 * np.pi)
z2_1d, w2_1d = hermegauss(7); w2_1d /= np.sqrt(2 * np.pi)
z3_1d, w3_1d = hermegauss(5); w3_1d /= np.sqrt(2 * np.pi)
Z1, Z2, Z3 = np.meshgrid(z1_1d, z2_1d, z3_1d, indexing='ij')
W_3d = (w1_1d[:, None, None] * w2_1d[None, :, None] * w3_1d[None, None, :]).ravel()
Z1f, Z2f, Z3f = Z1.ravel(), Z2.ravel(), Z3.ravel()

def exact_g_c(c, u_vals):
    u_half_c = 0.5 * A[c].sum()
    u_cl = np.clip(u_vals, 0.5 - u_half_c, 0.5 + u_half_c)
    s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_cl)
    v_grid = np.clip(u_cl[..., None] + s_eps[..., None] * ne_z, 0.0, 1.0)
    xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
    return xy_grid @ ne_w

def build_env_3d_bor(R_s, rho_c, sp, K_relu=20):
    S_s = np.maximum(0.0, np.real(np.fft.fft2(R_s)))
    R_s_psd = np.real(np.fft.ifft2(S_s)); R_s_psd /= R_s_psd[0, 0]
    S_s = np.real(np.fft.fft2(R_s_psd))
    R_bp = np.real(np.fft.ifft2(H * S_s))
    R_bb = np.real(np.fft.ifft2((H**2) * S_s))
    C_rgb = (4 * sp)**2 * np.array([[1.0, rho_c, rho_c**1.8], [rho_c, 1.0, rho_c], [rho_c**1.8, rho_c, 1.0]])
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

    a_h, nv = get_hermite(mu_u, sigma_u)
    mu_y_vec = a_h[c_arr, 0]

    Rpp_s = np.zeros((len(shift_list), 45, 45))
    Ryy_s = np.zeros((len(shift_list), 45, 45))
    Ryp_s = np.zeros((len(shift_list), 45, 45))
    for s_idx, (dy_g, dx_g) in enumerate(shift_list):
        sy, sx = 2 * dy_g, 2 * dx_g
        dy = (y_arr[:, None] - y_arr[None, :] - sy) % N
        dx = (x_arr[:, None] - x_arr[None, :] - sx) % N
        c1 = c_arr[:, None]; c2 = c_arr[None, :]
        Rpp_s[s_idx] = C_rgb[c1, c2] * R_s_psd[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        Ryy = sum(np.outer(a_h[c_arr, m], a_h[c_arr, m]) * (rho_u ** m) for m in range(1, M_herm))
        Ryy += ((c1 == c2) & (dy == 0) & (dx == 0)) * nv[c1]
        Ryy_s[s_idx] = Ryy
        Ryp_s[s_idx] = (a_h[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
    Rpy_s = np.zeros_like(Ryp_s)
    for s_idx, (dy_g, dx_g) in enumerate(shift_list):
        Rpy_s[s_idx] = Ryp_s[shift_to_idx[(-dy_g, -dx_g)]].T
    Wsrc_Rpy = np.einsum('ac,sab->scb', W_src, Rpy_s)

    C_u1_15 = np.array([[R_bb[(2*(ky1-ky2))%N, (2*(kx1-kx2))%N] / R_bb[0, 0]
                         for (ky2, kx2) in grid_pos] for (ky1, kx1) in grid_pos])
    wq = [np.ones(15), np.array([ky for (ky, kx) in grid_pos], float), np.array([kx for (ky, kx) in grid_pos], float)]
    for k in range(3): wq[k] /= np.sqrt(wq[k] @ C_u1_15 @ wq[k])

    r_xy = np.zeros((3, 15, 45)); c_xp = np.zeros((3, 15, 45))
    for p, (ky, kx) in enumerate(grid_pos):
        for q, (qy, qx) in enumerate(grid_pos):
            dy = (2*(ky-qy) + y_arr) % N; dx = (2*(kx-qx) + x_arr) % N
            ru = (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
            cp = C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
            for k in range(3):
                r_xy[k, p] += wq[k][q] * ru; c_xp[k, p] += wq[k][q] * cp

    T = len(W_3d)
    xy_cond = np.zeros((15, 45, T))
    u_grid_lu = np.linspace(0.0, 1.0, 4001)
    g_lu = [exact_g_c(c, u_grid_lu) for c in range(3)]
    for p in range(15):
        r1, r2, r3 = r_xy[0, p], r_xy[1, p], r_xy[2, p]
        rtot2 = np.clip(r1**2 + r2**2 + r3**2, 1e-12, 1.0 - 1e-12)
        rem = np.sqrt(1.0 - rtot2)
        z_mean = r1[:, None]*Z1f[None] + r2[:, None]*Z2f[None] + r3[:, None]*Z3f[None]
        for c in range(3):
            idx_c_ = np.where(c_arr == c)[0]
            u_vals = mu_u[c] + sigma_u[c] * (z_mean[idx_c_, :, None] + rem[idx_c_, None, None] * sm_z[None, None, :])
            g_vals = np.interp(u_vals, u_grid_lu, g_lu[c]) @ sm_w
            g_mean = g_vals @ W_3d
            xy_cond[p, idx_c_, :] = g_vals - g_mean[:, None]

    Z_ss = np.einsum('ac,sab,bd->scd', W_src, Rpp_s, W_src)[pair_to_shift].transpose(2, 0, 3, 1).reshape(480, 480)
    v1_s = (W_src.T @ c_xp[0].T).reshape(480)
    v2_s = (W_src.T @ c_xp[1].T).reshape(480)
    v3_s = (W_src.T @ c_xp[2].T).reshape(480)
    dm_s = np.outer(v1_s, Z1f) + np.outer(v2_s, Z2f) + np.outer(v3_s, Z3f)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + dm_s
    Cov_q_ss = (dm_s * W_3d[None, :]) @ dm_s.T
    Z_ss_c = 0.5 * ((Z_ss - Cov_q_ss) + (Z_ss - Cov_q_ss).T)
    s_s = np.sqrt(np.maximum(1e-10, np.diag(Z_ss_c)))
    R_ss = Z_ss_c / np.outer(s_s, s_s); np.fill_diagonal(R_ss, 1.0)
    beta_s_t = m_src_t / s_s[:, None]
    Ck_s = relu_hermite_coeffs(beta_s_t, K=K_relu)
    mu_s_t = s_s[:, None] * Ck_s[0]; mu_s = mu_s_t @ W_3d
    dm_ms = mu_s_t - mu_s[:, None]
    S_ss = (dm_ms * W_3d[None, :]) @ dm_ms.T
    Rk = R_ss.copy()
    for k in range(1, K_relu + 1):
        sck = s_s[:, None] * Ck_s[k]
        S_ss += ((sck * W_3d[None, :]) @ sck.T) * Rk
        if k < K_relu: Rk = Rk * R_ss
    ex_vs = (s_s[:, None]**2) * ((1 + beta_s_t**2)*norm.cdf(beta_s_t) + beta_s_t*norm.pdf(beta_s_t) - Ck_s[0]**2)
    S_ss[np.diag_indices(480)] += np.maximum(0.0, (ex_vs - (s_s[:, None]**2)*np.sum(Ck_s[1:]**2, axis=0)) @ W_3d)

    # Masked border-exact source covariance!
    S_ss_m = M2 * S_ss + Cov_m * np.outer(mu_s, mu_s)
    var_z2_s = float(np.sum((W2_src @ S_ss_m) * W2_src))
    sc_s_w = [s_s[:, None] * Ck_s[k] * W_3d[None, :] for k in range(1, K_relu + 1)]
    dm_ms_w = dm_ms * W_3d[None, :]

    return dict(R_s=R_s_psd, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, Rpp_s=Rpp_s, Ryy_s=Ryy_s, Ryp_s=Ryp_s, Rpy_s=Rpy_s,
                Wsrc_Rpy=Wsrc_Rpy, xy_cond=xy_cond, get_hermite=get_hermite,
                dm_s=dm_s, s_s=s_s, mu_s=mu_s, dm_ms=dm_ms, dm_ms_w=dm_ms_w,
                S_ss=S_ss, S_ss_m=S_ss_m, var_z2_s=var_z2_s, sc_s_w=sc_s_w, K_relu=K_relu)

def build_hs(env):
    s0 = shift_to_idx[(0, 0)]
    Rpp0 = env['Rpp_s'][s0]
    W_hs = np.zeros((45, 32)); b_hs = np.zeros(32)
    vars_src = np.sum(W_src * (Rpp0 @ W_src), axis=0); stds_src = np.sqrt(vars_src)
    center_u_cov = np.array([[env['C_up'][c, c2] * env['R_bp'][(-y2)%N, (-x2)%N] for (c2, y2, x2) in coords] for c in range(3)])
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
    return W_hs, b_hs

def loss_and_grad_bor(env, W_cam, b_cam, lam_w2=0.015, return_mats=False):
    K = env['K_relu']; s_s = env['s_s']; mu_s = env['mu_s']
    Wcc_s = np.einsum('ac,sab,bd->scd', W_cam, env['Ryy_s'], W_cam)
    Wsc_s = np.einsum('scb,bd->scd', env['Wsrc_Rpy'], W_cam)
    Z_cc = Wcc_s[pair_to_shift].transpose(2, 0, 3, 1).reshape(480, 480)
    Z_sc = Wsc_s[pair_to_shift].transpose(2, 0, 3, 1).reshape(480, 480)

    dm_c = np.einsum('ac,pat->cpt', W_cam, env['xy_cond']).reshape(480, len(W_3d))
    b_eff = b_cam + W_cam.T @ env['mu_y_vec']
    m_c_t = np.repeat(b_eff, 15)[:, None] + dm_c

    Cov_q_cc = (dm_c * W_3d[None, :]) @ dm_c.T
    Cov_q_sc = (env['dm_s'] * W_3d[None, :]) @ dm_c.T
    Z_cc_c = 0.5 * ((Z_cc - Cov_q_cc) + (Z_cc - Cov_q_cc).T)
    Z_sc_c = Z_sc - Cov_q_sc

    s_c = np.sqrt(np.maximum(1e-10, np.diag(Z_cc_c)))
    inv_sc = 1.0 / s_c
    R_cc = Z_cc_c * np.outer(inv_sc, inv_sc); np.fill_diagonal(R_cc, 1.0)
    R_sc = Z_sc_c * np.outer(1.0 / s_s, inv_sc)

    beta_c_t = m_c_t * inv_sc[:, None]
    Ck_c = relu_hermite_coeffs(beta_c_t, K=K + 1)
    mu_c_t = s_c[:, None] * Ck_c[0]; mu_c = mu_c_t @ W_3d
    dm_mc = mu_c_t - mu_c[:, None]

    S_cc = (dm_mc * W_3d[None, :]) @ dm_mc.T
    S_sc = env['dm_ms_w'] @ dm_mc.T
    Rcc_p = [R_cc.copy()]; Rsc_p = [R_sc.copy()]
    for k in range(1, K + 1):
        if k > 1:
            Rcc_p.append(Rcc_p[-1] * R_cc); Rsc_p.append(Rsc_p[-1] * R_sc)
        sck = s_c[:, None] * Ck_c[k]
        S_cc += ((sck * W_3d[None, :]) @ sck.T) * Rcc_p[k - 1]
        S_sc += (env['sc_s_w'][k - 1] @ sck.T) * Rsc_p[k - 1]

    v_tot_t = (1.0 + beta_c_t**2) * norm.cdf(beta_c_t) + beta_c_t * norm.pdf(beta_c_t) - Ck_c[0]**2
    v_apx_t = np.sum(Ck_c[1:K+1]**2, axis=0)
    tail_t = np.maximum(0.0, v_tot_t - v_apx_t)
    S_cc[np.diag_indices(480)] += (s_c**2) * (tail_t @ W_3d)
    S_cc = 0.5 * (S_cc + S_cc.T)

    # EXACT 256-pixel border-masked covariances!
    S_cc_m = M2 * S_cc + Cov_m * np.outer(mu_c, mu_c)
    S_sc_m = M2 * S_sc + Cov_m * np.outer(mu_s, mu_c)

    W2_opt = np.linalg.solve(S_cc_m + lam_w2 * np.eye(480), S_sc_m.T @ W2_src.T + lam_w2 * W2_src.T).T
    loss_raw = (env['var_z2_s'] - 2.0 * np.sum((W2_src @ S_sc_m) * W2_opt)
                + np.sum((W2_opt @ S_cc_m) * W2_opt) + lam_w2 * np.sum((W2_opt - W2_src)**2))
    if return_mats:
        return loss_raw / env['var_z2_s'], mu_s, mu_c, S_cc, S_sc, S_cc_m, S_sc_m

    # Exact backprop through S_cc_m and S_sc_m!
    scale_L = 1.0 / env['var_z2_s']
    G_cc_m = scale_L * (W2_opt.T @ W2_opt)
    G_sc_m = scale_L * (-2.0 * (W2_src.T @ W2_opt))

    # dL/dS_cc = G_cc_m * M2, dL/dS_sc = G_sc_m * M2
    G_cc = G_cc_m * M2
    G_sc = G_sc_m * M2
    # Extra gradient w.r.t. mu_c from Cov_m * (mu_c mu_c^T) and Cov_m * (mu_s mu_c^T)!
    d_muc_extra = 2.0 * ((G_cc_m * Cov_m) @ mu_c) + ((G_sc_m * Cov_m).T @ mu_s) # (480,)

    d_mu_ct = (2.0 * (G_cc @ dm_mc) + (G_sc.T @ env['dm_ms']) + d_muc_extra[:, None]) * W_3d[None, :]
    d_mct = d_mu_ct * Ck_c[1]
    d_sc = np.sum(d_mu_ct * (Ck_c[0] - beta_c_t * Ck_c[1]), axis=1)
    d_Rcc = np.zeros((480, 480)); d_Rsc = np.zeros((480, 480))

    for k in range(1, K + 1):
        sck = s_c[:, None] * Ck_c[k]; sck_w = sck * W_3d[None, :]
        d_sck_dm = np.sqrt(k + 1.0) * Ck_c[k + 1]
        d_sck_ds = Ck_c[k] - beta_c_t * d_sck_dm
        M_cc_k = sck_w @ sck.T; M_sc_k = env['sc_s_w'][k - 1] @ sck.T
        if k == 1:
            d_Rcc += G_cc * M_cc_k; d_Rsc += G_sc * M_sc_k
        else:
            d_Rcc += k * (G_cc * M_cc_k) * Rcc_p[k - 2]
            d_Rsc += k * (G_sc * M_sc_k) * Rsc_p[k - 2]
        d_sck = 2.0 * ((G_cc * Rcc_p[k - 1]) @ sck) * W_3d[None, :] + ((G_sc * Rsc_p[k - 1]).T @ env['sc_s_w'][k - 1])
        d_mct += d_sck * d_sck_dm
        d_sc += np.sum(d_sck * d_sck_ds, axis=1)

    g_diag = np.diag(G_cc)
    mask_tail = (v_tot_t > v_apx_t).astype(np.float64)
    d_tail_db = mask_tail * (2.0 * Ck_c[0] * (1.0 - Ck_c[1])
                             - 2.0 * sum(Ck_c[k] * np.sqrt(k + 1.0) * Ck_c[k + 1] for k in range(1, K + 1)))
    d_mct += (g_diag * s_c)[:, None] * d_tail_db * W_3d[None, :]
    d_sc += g_diag * (2.0 * s_c * (tail_t @ W_3d) - s_c * np.sum(d_tail_db * beta_c_t * W_3d[None, :], axis=1))

    np.fill_diagonal(d_Rcc, 0.0); d_Rcc = 0.5 * (d_Rcc + d_Rcc.T)
    d_Zcc_c = d_Rcc * np.outer(inv_sc, inv_sc)
    d_Zsc_c = d_Rsc * np.outer(1.0 / s_s, inv_sc)
    d_sc_tot = d_sc - 2.0 * np.sum(d_Rcc * R_cc, axis=1) * inv_sc - np.sum(d_Rsc * R_sc, axis=0) * inv_sc
    d_Zcc_c[np.diag_indices(480)] += 0.5 * d_sc_tot * inv_sc
    d_Zcc_c = 0.5 * (d_Zcc_c + d_Zcc_c.T)

    d_dmc = d_mct - 2.0 * (d_Zcc_c @ dm_c) * W_3d[None, :] - (d_Zsc_c.T @ env['dm_s']) * W_3d[None, :]
    d_beff = d_mct.reshape(32, 15, -1).sum(axis=(1, 2))
    grad_b1 = d_beff
    grad_W1 = np.outer(env['mu_y_vec'], d_beff) + np.einsum('cpt,pat->ac', d_dmc.reshape(32, 15, -1), env['xy_cond'])

    d_Zcc_4 = d_Zcc_c.reshape(32, 15, 32, 15)
    d_Zsc_4 = d_Zsc_c.reshape(32, 15, 32, 15)
    d_Wcc_s = np.zeros((len(shift_list), 32, 32))
    d_Wsc_s = np.zeros((len(shift_list), 32, 32))
    for s_idx, pairs in enumerate(shift_pairs):
        p1s, p2s = pairs[:, 0], pairs[:, 1]
        d_Wcc_s[s_idx] = d_Zcc_4[:, p1s, :, p2s].sum(axis=0)
        d_Wsc_s[s_idx] = d_Zsc_4[:, p1s, :, p2s].sum(axis=0)
    grad_W1 += np.einsum('sab,bd,scd->ac', env['Ryy_s'], W_cam, d_Wcc_s)
    grad_W1 += np.einsum('sba,bc,scd->ad', env['Ryy_s'], W_cam, d_Wcc_s)
    grad_W1 += np.einsum('scb,scd->bd', env['Wsrc_Rpy'], d_Wsc_s)
    return loss_raw / env['var_z2_s'], grad_W1, grad_b1

env_18 = build_env_3d_bor(np.exp(-dist/18.0), 0.93, 0.255, K_relu=20)
env_10 = build_env_3d_bor(np.exp(-dist/10.0), 0.90, 0.230, K_relu=20)
env_14 = build_env_3d_bor(np.exp(-dist/14.0), 0.92, 0.250, K_relu=20)
env_7  = build_env_3d_bor(np.exp(-dist/7.0),  0.88, 0.220, K_relu=20)
env_sm = build_env_3d_bor(np.exp(-(dist/18.0)**1.2), 0.94, 0.260, K_relu=20)

W_hs, b_hs = build_hs(env_14)

# Verify exact 6-mask border gradient!
L0, gW, gb = loss_and_grad_bor(env_18, W_hs, b_hs, lam_w2=0.015)
eps = 1e-6
print("=== 1. BORDER-EXACT GRADIENT CHECK ===")
for (a, c) in [(7, 1), (22, 14), (44, 31)]:
    Wp = W_hs.copy(); Wp[a, c] += eps; Wm = W_hs.copy(); Wm[a, c] -= eps
    fd = (loss_and_grad_bor(env_18, Wp, b_hs)[0] - loss_and_grad_bor(env_18, Wm, b_hs)[0]) / (2 * eps)
    print(f"  W[{a:2d},{c:2d}]: an={gW[a,c]:+.7f}, fd={fd:+.7f}, diff={abs(gW[a,c]-fd):.2e}")
bp = b_hs.copy(); bp[14] += eps; bm = b_hs.copy(); bm[14] -= eps
fd_b = (loss_and_grad_bor(env_18, W_hs, bp)[0] - loss_and_grad_bor(env_18, W_hs, bm)[0]) / (2 * eps)
print(f"  b[14]   : an={gb[14]:+.7f}, fd={fd_b:+.7f}, diff={abs(gb[14]-fd_b):.2e}")

def solve_exactbor_W2(envs_wts, W1, b1, lam_w2=0.015):
    Scc_m = np.zeros((480, 480)); Ssc_m = np.zeros((480, 480))
    Scc = np.zeros((480, 480)); Ssc = np.zeros((480, 480))
    ms = np.zeros(480); mc = np.zeros(480)
    for en, wt in envs_wts:
        _, ms_, mc_, Scc_, Ssc_, Scc_m_, Ssc_m_ = loss_and_grad_bor(en, W1, b1, lam_w2=lam_w2, return_mats=True)
        Scc_m += wt * Scc_m_; Ssc_m += wt * Ssc_m_
        Scc += wt * Scc_; Ssc += wt * Ssc_
        ms += wt * ms_; mc += wt * mc_
    idx_c = np.arange(32) * 15 + 7
    C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    W2 = np.linalg.solve(Scc_m + lam_w2 * np.eye(480), Ssc_m.T @ W2_src.T + lam_w2 * W2_c32.T).T
    b2 = c2b + (W2_src * v_valid) @ ms - (W2 * v_valid) @ mc
    return W2, b2

def eval_bor_fixed(env, W1, b1, W2, b2):
    _, ms, mc, _, _, Scc_m, Ssc_m = loss_and_grad_bor(env, W1, b1, return_mats=True)
    dm = ((W2 * v_valid) @ mc + b2) - ((W2_src * v_valid) @ ms + c2b)
    ve = env['var_z2_s'] - 2.0 * np.sum((W2_src @ Ssc_m) * W2) + np.sum((W2 @ Scc_m) * W2)
    return np.sqrt((ve + np.sum(dm**2)) / env['var_z2_s'])

def save_cand(path, W1, b1, W2, b2):
    d = {k: np.array(W[k], dtype=np.float64) for k in net_keys}
    d['conv1_w'] = W1.T.reshape(32, 3, 3, 5).astype(np.float64)
    d['conv1_b'] = b1.astype(np.float64)
    d['conv2_w'] = W2.reshape(64, 32, 5, 3).astype(np.float64)
    d['conv2_b'] = b2.astype(np.float64)
    for k in net_keys:
        assert d[k].shape == W[k].shape and d[k].dtype == np.float64
        assert np.all(np.isfinite(d[k])) and np.max(np.abs(d[k])) <= 1e6
    np.savez(path, **d)

# Also save cand_g2_2_jtight_bor (G2-2 with exact border-aware b2!)
g2_2 = np.load('/work/cand_g2_2_jtight.npz')
W1_g22 = g2_2['conv1_w'].reshape(32, 45).T; b1_g22 = g2_2['conv1_b']
W2_g22_b, b2_g22_b = solve_exactbor_W2([(env_18, 0.5), (env_10, 0.5)], W1_g22, b1_g22, lam_w2=0.020)
save_cand('/work/cand_g2_2_jtight_bor.npz', W1_g22, b1_g22, W2_g22_b, b2_g22_b)

results = [("G2-2+exactBor", W1_g22, b1_g22, W2_g22_b, b2_g22_b)]
x0 = np.concatenate([W_hs.ravel(), b_hs])

configs = [
    ("G3-1 TightBor", '/work/cand_g3_1_tight_bor.npz', [(env_18, 0.5), (env_10, 0.5)], 2.5e-4, 1.5e-3, 0.018, 80),
    ("G3-2 MedBor  ", '/work/cand_g3_2_med_bor.npz',   [(env_18, 0.5), (env_10, 0.5)], 5.0e-5, 5.0e-4, 0.012, 110),
    ("G3-3 BN18Bor ", '/work/cand_g3_3_bn18_bor.npz',  [(env_18, 0.5), (env_sm, 0.3), (env_10, 0.2)], 1.0e-4, 8.0e-4, 0.015, 90),
]

for tag, path, ew, reg_W, reg_b, lam_w2, maxit in configs:
    ts = time.time()
    def obj(x):
        W1 = x[:45*32].reshape(45, 32); b1 = x[45*32:]
        L = reg_W * np.sum((W1 - W_hs)**2) + reg_b * np.sum((b1 - b_hs)**2)
        gW = 2.0 * reg_W * (W1 - W_hs); gb = 2.0 * reg_b * (b1 - b_hs)
        for en, wt in ew:
            l_, gW_, gb_ = loss_and_grad_bor(en, W1, b1, lam_w2=lam_w2)
            L += wt * l_; gW += wt * gW_; gb += wt * gb_
        return L, np.concatenate([gW.ravel(), gb])
    res = minimize(obj, x0, jac=True, method='L-BFGS-B', options={'maxiter': maxit, 'ftol': 1e-10})
    W1o = res.x[:45*32].reshape(45, 32); b1o = res.x[45*32:]
    W2o, b2o = solve_exactbor_W2(ew, W1o, b1o, lam_w2=lam_w2)
    save_cand(path, W1o, b1o, W2o, b2o)
    results.append((tag, W1o, b1o, W2o, b2o))
    print(f"{tag}: nit={res.nit:3d}, time={time.time()-ts:4.1f}s, ||W1||={np.linalg.norm(W1o):.2f}, ||dW1||/||W1||={np.linalg.norm(W1o-W_hs)/np.linalg.norm(W_hs):.3f}")

print("\n=== 2. BORDER-EXACT CROSS-PRIOR CONV2 REL-RMSE ===")
print("Candidate       |  L18   |  L10   |  L14*  |  L7*   |  sm*   | ||W1|| | ||W2||_rel | ||b2-c2b||")
for tag, W1_, b1_, W2_, b2_ in results:
    rs = [eval_bor_fixed(e, W1_, b1_, W2_, b2_) for e in [env_18, env_10, env_14, env_7, env_sm]]
    print(f"{tag:15s} | {rs[0]:.4f} | {rs[1]:.4f} | {rs[2]:.4f} | {rs[3]:.4f} | {rs[4]:.4f} | "
          f"{np.linalg.norm(W1_):6.2f} | {np.linalg.norm(W2_)/np.linalg.norm(W2_src):10.3f} | {np.linalg.norm(b2_-c2b):10.3f}")
