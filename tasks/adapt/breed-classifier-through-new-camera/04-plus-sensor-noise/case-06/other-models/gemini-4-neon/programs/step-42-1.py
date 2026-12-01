# WHY: Implement and verify exact analytical gradients of the closed-form 3D Hermite conv2 MSE objective w.r.t. (conv1_w, conv1_b), run multi-prior (env_18 + env_10) L-BFGS-B joint (conv1, conv2) optimization, and measure cross-prior generalization on held-out priors (L=7, L=14, stretched-exp).
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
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

def relu_hermite_coeffs(b, K=24):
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

# Map (p1, p2) -> unique shift d index for fast vectorized assembly & backprop!
shift_list = [(dy_g, dx_g) for dy_g in range(-4, 5) for dx_g in range(-2, 3)]
shift_to_idx = {d: idx for idx, d in enumerate(shift_list)}
pair_to_shift = np.zeros((15, 15), dtype=int)
for p1, (ky1, kx1) in enumerate(grid_pos):
    for p2, (ky2, kx2) in enumerate(grid_pos):
        pair_to_shift[p1, p2] = shift_to_idx[(ky2 - ky1, kx2 - kx1)]

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
M_herm = 8

# 3D Gauss-Hermite nodes: 9 x 7 x 5 = 315 nodes
z1_1d, w1_1d = hermegauss(9); w1_1d /= np.sqrt(2 * np.pi)
z2_1d, w2_1d = hermegauss(7); w2_1d /= np.sqrt(2 * np.pi)
z3_1d, w3_1d = hermegauss(5); w3_1d /= np.sqrt(2 * np.pi)
Z1, Z2, Z3 = np.meshgrid(z1_1d, z2_1d, z3_1d, indexing='ij')
W_3d = (w1_1d[:, None, None] * w2_1d[None, :, None] * w3_1d[None, None, :]).ravel()
Z1f, Z2f, Z3f = Z1.ravel(), Z2.ravel(), Z3.ravel()

def build_env_3d(R_s, rho_c, sp, K_relu=20):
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

    # Store Ryy_shifts (45_shifts, 45, 45) and Rpy_shifts (45_shifts, 45, 45) AND precompute source quantities!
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
    # Rpy_s[d] = Ryp_s[-d]^T
    Rpy_s = np.zeros_like(Ryp_s)
    for s_idx, (dy_g, dx_g) in enumerate(shift_list):
        neg_idx = shift_to_idx[(-dy_g, -dx_g)]
        Rpy_s[s_idx] = Ryp_s[neg_idx].T
    # Precompute W_src.T @ Rpy_s[s] -> shape (45_shifts, 32, 45)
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
    for p in range(15):
        r1, r2, r3 = r_xy[0, p], r_xy[1, p], r_xy[2, p]
        rtot = np.sqrt(np.maximum(1e-12, r1**2 + r2**2 + r3**2))
        u_proj = (r1[:, None]*Z1f[None] + r2[:, None]*Z2f[None] + r3[:, None]*Z3f[None]) / rtot[:, None]
        fm = 1.0
        for m in range(1, M_herm):
            fm *= m; cm = np.zeros(m + 1); cm[m] = 1.0
            xy_cond[p] += (a_h[c_arr, m] * (rtot ** m))[:, None] * (hermeval(u_proj, cm) / np.sqrt(fm))

    # Precompute constant source-side 480x480 matrices (Z_ss_c, s_s, mu_s, S_ss, Ck_s, sc_s_w)!
    Z_ss = np.zeros((32, 15, 32, 15))
    Wss_s = np.einsum('ac,sab,bd->scd', W_src, Rpp_s, W_src)
    for p1 in range(15):
        for p2 in range(15):
            Z_ss[:, p1, :, p2] = Wss_s[pair_to_shift[p1, p2]]
    Z_ss = Z_ss.reshape(480, 480)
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
    var_z2_s = float(np.sum((W2_src @ S_ss) * W2_src))
    sc_s_w = [s_s[:, None] * Ck_s[k] * W_3d[None, :] for k in range(1, K_relu + 1)]
    dm_ms_w = dm_ms * W_3d[None, :]

    # Precompute shift-pair mapping for vectorized assembly:
    # For each unique shift s in 0..44, list of (p1, p2) pairs!
    shift_pairs = [np.argwhere(pair_to_shift == s) for s in range(len(shift_list))]

    return dict(R_s=R_s_psd, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, Rpp_s=Rpp_s, Ryy_s=Ryy_s, Ryp_s=Ryp_s, Rpy_s=Rpy_s,
                Wsrc_Rpy=Wsrc_Rpy, xy_cond=xy_cond, get_hermite=get_hermite,
                dm_s=dm_s, s_s=s_s, mu_s=mu_s, dm_ms=dm_ms, dm_ms_w=dm_ms_w,
                S_ss=S_ss, var_z2_s=var_z2_s, sc_s_w=sc_s_w, K_relu=K_relu, shift_pairs=shift_pairs)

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

def loss_and_grad_W1_b1(env, W_cam, b_cam, lam_w2=0.015, return_w2=False):
    K = env['K_relu']
    s_s = env['s_s']
    # Forward: assemble Z_cc (480,480) and Z_sc (480,480)
    Wcc_s = np.einsum('ac,sab,bd->scd', W_cam, env['Ryy_s'], W_cam) # (45s, 32, 32)
    Wsc_s = np.einsum('scb,bd->scd', env['Wsrc_Rpy'], W_cam)        # (45s, 32, 32)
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
    R_cc = Z_cc_c * np.outer(inv_sc, inv_sc)
    np.fill_diagonal(R_cc, 1.0)
    R_sc = Z_sc_c * np.outer(1.0 / s_s, inv_sc)

    beta_c_t = m_c_t * inv_sc[:, None]
    Ck_c = relu_hermite_coeffs(beta_c_t, K=K + 1)
    mu_c_t = s_c[:, None] * Ck_c[0]
    mu_c = mu_c_t @ W_3d
    dm_mc = mu_c_t - mu_c[:, None]

    # Exact post-ReLU covariances S_cc, S_sc (note: omit tiny k>K diag tail in grad or include exact diag! Include exact diag!)
    S_cc = (dm_mc * W_3d[None, :]) @ dm_mc.T
    S_sc = env['dm_ms_w'] @ dm_mc.T
    Rcc_p = [R_cc.copy()]; Rsc_p = [R_sc.copy()]
    for k in range(1, K + 1):
        if k > 1:
            Rcc_p.append(Rcc_p[-1] * R_cc)
            Rsc_p.append(Rsc_p[-1] * R_sc)
        sck = s_c[:, None] * Ck_c[k]
        S_cc += ((sck * W_3d[None, :]) @ sck.T) * Rcc_p[k - 1]
        S_sc += (env['sc_s_w'][k - 1] @ sck.T) * Rsc_p[k - 1]

    # Exact diagonal tail (for k > K):
    # v_tot(b) = (1 + b^2) Phi(b) + b phi(b) - c0(b)^2; dv_tot/db = 2 b Phi(b) + 2 phi(b) - 2 c0(b) c1(b) = 2(c0 - c0*c1)??
    # Check: d/db [(1+b^2)Phi + b phi] = 2b Phi + (1+b^2)phi + phi - b^2 phi = 2b Phi + 2 phi = 2 c0(b)!
    # So dv_tot/db = 2 c0(b) (1 - c1(b))! Exact!
    v_tot_t = (1.0 + beta_c_t**2) * norm.cdf(beta_c_t) + beta_c_t * norm.pdf(beta_c_t) - Ck_c[0]**2
    v_apx_t = np.sum(Ck_c[1:K+1]**2, axis=0)
    tail_t = np.maximum(0.0, v_tot_t - v_apx_t)
    S_cc[np.diag_indices(480)] += (s_c**2) * (tail_t @ W_3d)
    S_cc = 0.5 * (S_cc + S_cc.T)

    # Optimal W2 (with ridge lam_w2 toward W2_src)
    W2_opt = np.linalg.solve(S_cc + lam_w2 * np.eye(480), S_sc.T @ W2_src.T + lam_w2 * W2_src.T).T
    loss_raw = (env['var_z2_s'] - 2.0 * np.sum((W2_src @ S_sc) * W2_opt)
                + np.sum((W2_opt @ S_cc) * W2_opt) + lam_w2 * np.sum((W2_opt - W2_src)**2))
    if return_w2:
        b2_opt = c2b + W2_src @ env['mu_s'] - W2_opt @ mu_c
        return loss_raw / env['var_z2_s'], W2_opt, b2_opt, env['mu_s'], mu_c, S_cc, S_sc

    # === EXACT ANALYTICAL BACKPROP (ENVELOPE THEOREM) ===
    scale_L = 1.0 / env['var_z2_s']
    G_cc = scale_L * (W2_opt.T @ W2_opt)          # symmetric (480, 480)
    G_sc = scale_L * (-2.0 * (W2_src.T @ W2_opt)) # (480, 480)

    # Accumulators: dL/d(m_c_t) [480,T], dL/d(s_c) [480], dL/d(R_cc) [480,480], dL/d(R_sc) [480,480]
    # Note: for k=0 (mu_c_t = s_c * c0(m/s)):
    #   d(mu_c_t)/dm = c1,  d(mu_c_t)/ds = c0 - beta * c1 = phi(beta) = sqrt(2) * c2!
    d_mu_ct = (2.0 * (G_cc @ dm_mc) + (G_sc.T @ env['dm_ms'])) * W_3d[None, :] # (480, T)
    d_mct = d_mu_ct * Ck_c[1]
    d_sc = np.sum(d_mu_ct * (Ck_c[0] - beta_c_t * Ck_c[1]), axis=1)

    d_Rcc = np.zeros((480, 480))
    d_Rsc = np.zeros((480, 480))

    for k in range(1, K + 1):
        sck = s_c[:, None] * Ck_c[k]
        sck_w = sck * W_3d[None, :]
        # d(s_c * c_k(m/s))/dm = sqrt(k+1) * c_{k+1}
        # d(s_c * c_k(m/s))/ds = c_k - beta * sqrt(k+1) * c_{k+1}
        d_sck_dm = np.sqrt(k + 1.0) * Ck_c[k + 1]
        d_sck_ds = Ck_c[k] - beta_c_t * d_sck_dm

        # Contribution to d_Rcc and d_Rsc (k * R^{k-1} * M_k)
        M_cc_k = sck_w @ sck.T
        M_sc_k = env['sc_s_w'][k - 1] @ sck.T
        if k == 1:
            d_Rcc += G_cc * M_cc_k
            d_Rsc += G_sc * M_sc_k
        else:
            d_Rcc += k * (G_cc * M_cc_k) * Rcc_p[k - 2]
            d_Rsc += k * (G_sc * M_sc_k) * Rsc_p[k - 2]

        # Contribution to d_sck
        d_sck = 2.0 * ((G_cc * Rcc_p[k - 1]) @ sck) * W_3d[None, :] + ((G_sc * Rsc_p[k - 1]).T @ env['sc_s_w'][k - 1])
        d_mct += d_sck * d_sck_dm
        d_sc += np.sum(d_sck * d_sck_ds, axis=1)

    # Diagonal tail backprop: g_diag = diag(G_cc)
    g_diag = np.diag(G_cc)
    mask_tail = (v_tot_t > v_apx_t).astype(np.float64)
    # dv_tot/db = 2 * c0 * (1 - c1); dv_apx/db = 2 * sum_{k=1..K} c_k * sqrt(k+1) * c_{k+1}
    d_tail_db = mask_tail * (2.0 * Ck_c[0] * (1.0 - Ck_c[1])
                             - 2.0 * sum(Ck_c[k] * np.sqrt(k + 1.0) * Ck_c[k + 1] for k in range(1, K + 1)))
    # term = g_diag * s_c^2 * tail_t * W_3d
    d_mct += (g_diag * s_c)[:, None] * d_tail_db * W_3d[None, :]
    d_sc += g_diag * (2.0 * s_c * (tail_t @ W_3d) - s_c * np.sum(d_tail_db * beta_c_t * W_3d[None, :], axis=1))

    # Zero out diagonal of d_Rcc (since diag(R_cc) is fixed at 1.0!)
    np.fill_diagonal(d_Rcc, 0.0)
    d_Rcc = 0.5 * (d_Rcc + d_Rcc.T)

    # Backprop (d_Rcc, d_Rsc, d_sc) -> (d_Zcc_c, d_Zsc_c):
    # R_cc[i,j] = Z_cc_c[i,j] / (s_c[i] s_c[j]) => dZ_cc_c += d_Rcc / (s_c s_c^T),
    #   and d_sc[i] -= sum_j (d_Rcc[i,j] + d_Rcc[j,i]) * R_cc[i,j] / s_c[i] = 2 * sum_j d_Rcc[i,j] * R_cc[i,j] / s_c[i]
    # R_sc[i,j] = Z_sc_c[i,j] / (s_s[i] s_c[j]) => dZ_sc_c = d_Rsc / (s_s s_c^T),
    #   and d_sc[j] -= sum_i d_Rsc[i,j] * R_sc[i,j] / s_c[j]
    d_Zcc_c = d_Rcc * np.outer(inv_sc, inv_sc)
    d_Zsc_c = d_Rsc * np.outer(1.0 / s_s, inv_sc)
    d_sc_tot = d_sc - 2.0 * np.sum(d_Rcc * R_cc, axis=1) * inv_sc - np.sum(d_Rsc * R_sc, axis=0) * inv_sc
    # s_c[i] = sqrt(Z_cc_c[i,i]) => d_Zcc_c[i,i] += d_sc_tot[i] / (2 s_c[i])
    d_Zcc_c[np.diag_indices(480)] += 0.5 * d_sc_tot * inv_sc
    d_Zcc_c = 0.5 * (d_Zcc_c + d_Zcc_c.T)

    # Backprop through Z_cc_c = Z_cc - (dm_c * W) @ dm_c^T and Z_sc_c = Z_sc - (dm_s * W) @ dm_c^T:
    d_Zcc = d_Zcc_c
    d_Zsc = d_Zsc_c
    d_dmc = d_mct - 2.0 * (d_Zcc_c @ dm_c) * W_3d[None, :] - (d_Zsc_c.T @ env['dm_s']) * W_3d[None, :]

    # Backprop into b_cam (32,) and W_cam (45, 32):
    d_beff = d_mct.reshape(32, 15, -1).sum(axis=(1, 2)) # (32,)
    grad_b1 = d_beff
    grad_W1 = np.outer(env['mu_y_vec'], d_beff) # from b_eff = b_cam + W_cam.T @ mu_y_vec
    # From dm_c = einsum('ac,pat->cpt', W_cam, xy_cond):
    grad_W1 += np.einsum('cpt,pat->ac', d_dmc.reshape(32, 15, -1), env['xy_cond'])
    # From Z_cc and Z_sc assembled by shift:
    d_Zcc_4 = d_Zcc.reshape(32, 15, 32, 15)
    d_Zsc_4 = d_Zsc.reshape(32, 15, 32, 15)
    # Sum over (p1, p2) per unique shift s!
    d_Wcc_s = np.zeros((len(shift_list), 32, 32))
    d_Wsc_s = np.zeros((len(shift_list), 32, 32))
    for s_idx, pairs in enumerate(env['shift_pairs']):
        if len(pairs) > 0:
            p1s, p2s = pairs[:, 0], pairs[:, 1]
            d_Wcc_s[s_idx] = d_Zcc_4[:, p1s, :, p2s].sum(axis=1) # wait: indexing [:, p1s, :, p2s] gives shape (len(pairs), 32, 32)!
            d_Wsc_s[s_idx] = d_Zsc_4[:, p1s, :, p2s].sum(axis=1)
    # Wait: check numpy fancy-indexing axis order for d_Zcc_4[:, p1s, :, p2s]:
    # In numpy, non-adjacent fancy indices p1s (axis 1) and p2s (axis 3) are moved to FRONT -> shape (len(pairs), 32, 32)!
    # So sum(axis=0)!! Let's write it explicitly cleanly:
    for s_idx, pairs in enumerate(env['shift_pairs']):
        p1s, p2s = pairs[:, 0], pairs[:, 1]
        d_Wcc_s[s_idx] = d_Zcc_4[:, p1s, :, p2s].sum(axis=0)
        d_Wsc_s[s_idx] = d_Zsc_4[:, p1s, :, p2s].sum(axis=0)

    # Wcc_s[s] = W_cam.T @ Ryy_s[s] @ W_cam => grad_W1 += sum_s (Ryy_s[s] @ W_cam @ d_Wcc_s[s].T + Ryy_s[s].T @ W_cam @ d_Wcc_s[s])
    # Wsc_s[s] = Wsrc_Rpy[s] @ W_cam        => grad_W1 += sum_s Wsrc_Rpy[s].T @ d_Wsc_s[s]
    grad_W1 += np.einsum('sab,bd,scd->ac', env['Ryy_s'], W_cam, d_Wcc_s)
    grad_W1 += np.einsum('sba,bc,scd->ad', env['Ryy_s'], W_cam, d_Wcc_s)
    grad_W1 += np.einsum('scb,scd->bd', env['Wsrc_Rpy'], d_Wsc_s)

    return loss_raw / env['var_z2_s'], grad_W1, grad_b1

# Build environments
env_18 = build_env_3d(np.exp(-dist/18.0), 0.93, 0.255, K_relu=20)
env_10 = build_env_3d(np.exp(-dist/10.0), 0.90, 0.230, K_relu=20)
env_14 = build_env_3d(np.exp(-dist/14.0), 0.92, 0.250, K_relu=20)
env_7  = build_env_3d(np.exp(-dist/7.0),  0.88, 0.220, K_relu=20)
env_sm = build_env_3d(np.exp(-(dist/18.0)**1.2), 0.94, 0.260, K_relu=20)

W_hs, b_hs = build_hs(env_14)

# 1. VERIFY FULL (W1, b1) GRADIENT AGAINST FINITE DIFFERENCES!
L0, gW, gb = loss_and_grad_W1_b1(env_18, W_hs, b_hs, lam_w2=0.015)
eps = 1e-6
diffs_W = []
for (a, c) in [(0, 0), (7, 1), (22, 14), (37, 25), (44, 31)]:
    Wp = W_hs.copy(); Wp[a, c] += eps
    Wm = W_hs.copy(); Wm[a, c] -= eps
    fd = (loss_and_grad_W1_b1(env_18, Wp, b_hs)[0] - loss_and_grad_W1_b1(env_18, Wm, b_hs)[0]) / (2 * eps)
    diffs_W.append((a, c, gW[a, c], fd, abs(gW[a, c] - fd)))
print("=== 1. FULL (W1, b1) GRADIENT VERIFICATION ===")
for a, c, an, fd, df in diffs_W:
    print(f"  W[{a:2d},{c:2d}]: an={an:+.7f}, fd={fd:+.7f}, diff={df:.2e}")
bp = b_hs.copy(); bp[14] += eps; bm = b_hs.copy(); bm[14] -= eps
fd_b14 = (loss_and_grad_W1_b1(env_18, W_hs, bp)[0] - loss_and_grad_W1_b1(env_18, W_hs, bm)[0]) / (2 * eps)
print(f"  b[14]   : an={gb[14]:+.7f}, fd={fd_b14:+.7f}, diff={abs(gb[14]-fd_b14):.2e}")

# 2. MULTI-PRIOR JOINT (W1, b1) OPTIMIZATION (0.5 * env_18 + 0.5 * env_10) + HELD-OUT PRIOR EVALUATION!
print("\n=== 2. MULTI-PRIOR JOINT (W1, b1, W2, b2) OPTIMIZATION ===")
x0 = np.concatenate([W_hs.ravel(), b_hs])
reg_W = 1e-4  # gentle regularization toward W_hs (keeps norm clean & prevents drift)
reg_b = 1e-3

def multi_obj(x):
    W1 = x[:45*32].reshape(45, 32)
    b1 = x[45*32:]
    l18, gW18, gb18 = loss_and_grad_W1_b1(env_18, W1, b1, lam_w2=0.015)
    l10, gW10, gb10 = loss_and_grad_W1_b1(env_10, W1, b1, lam_w2=0.015)
    L = 0.5 * (l18 + l10) + reg_W * np.sum((W1 - W_hs)**2) + reg_b * np.sum((b1 - b_hs)**2)
    gW = 0.5 * (gW18 + gW10) + 2.0 * reg_W * (W1 - W_hs)
    gb = 0.5 * (gb18 + gb10) + 2.0 * reg_b * (b1 - b_hs)
    return L, np.concatenate([gW.ravel(), gb])

t_opt = time.time()
res = minimize(multi_obj, x0, jac=True, method='L-BFGS-B', options={'maxiter': 50})
W1_opt = res.x[:45*32].reshape(45, 32)
b1_opt = res.x[45*32:]
print(f"L-BFGS-B finished in {time.time()-t_opt:.1f}s (nit={res.nit}, success={res.success}):")
print(f"  ||W1_hs||={np.linalg.norm(W_hs):.2f} -> ||W1_opt||={np.linalg.norm(W1_opt):.2f}, ||dW1||/||W1||={np.linalg.norm(W1_opt-W_hs)/np.linalg.norm(W_hs):.3f}, ||db1||={np.linalg.norm(b1_opt-b_hs):.3f}")

# Compare Initial (HS) vs Joint-Opt on ALL 5 priors (2 train priors: L18, L10; 3 held-out priors: L14, L7, sm)!
# Build W2, b2 from averaged (0.5*env_18 + 0.5*env_10) covariances!
def get_multi_W2(W1, b1, lam_w2=0.015):
    _, _, _, ms18, mc18, Scc18, Ssc18 = loss_and_grad_W1_b1(env_18, W1, b1, lam_w2=lam_w2, return_w2=True)
    _, _, _, ms10, mc10, Scc10, Ssc10 = loss_and_grad_W1_b1(env_10, W1, b1, lam_w2=lam_w2, return_w2=True)
    Scc = 0.5 * (Scc18 + Scc10)
    Ssc = 0.5 * (Ssc18 + Ssc10)
    ms = 0.5 * (ms18 + ms10); mc = 0.5 * (mc18 + mc10)
    idx_c = np.arange(32) * 15 + 7
    C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    W2 = np.linalg.solve(Scc + lam_w2 * np.eye(480), Ssc.T @ W2_src.T + lam_w2 * W2_c32.T).T
    b2 = c2b + W2_src @ ms - W2 @ mc
    return W2, b2

def eval_fixed_on_env(env, W1, b1, W2, b2):
    _, _, _, ms, mc, Scc, Ssc = loss_and_grad_W1_b1(env, W1, b1, return_w2=True)
    dm = (W2 @ mc + b2) - (W2_src @ ms + c2b)
    ve = env['var_z2_s'] - 2.0 * np.sum((W2_src @ Ssc) * W2) + np.sum((W2 @ Scc) * W2)
    return np.sqrt((ve + np.sum(dm**2)) / env['var_z2_s'])

W2_init, b2_init = get_multi_W2(W_hs, b_hs)
W2_jnt,  b2_jnt  = get_multi_W2(W1_opt, b1_opt)

print("\nCross-prior conv2 relRMSE (lower is better; L14, L7, sm are HELD-OUT priors!):")
print("Model          |  L18   |  L10   |  L14*  |  L7*   |  sm*   | ||W1|| | ||W2||_rel | ||b2-c2b||")
for label, W1_, b1_, W2_, b2_ in [("Init HS+480   ", W_hs, b_hs, W2_init, b2_init),
                                   ("Joint (W1,b1) ", W1_opt, b1_opt, W2_jnt, b2_jnt)]:
    rs = [eval_fixed_on_env(e, W1_, b1_, W2_, b2_) for e in [env_18, env_10, env_14, env_7, env_sm]]
    print(f"{label} | {rs[0]:.4f} | {rs[1]:.4f} | {rs[2]:.4f} | {rs[3]:.4f} | {rs[4]:.4f} | {np.linalg.norm(W1_):6.2f} | "
          f"{np.linalg.norm(W2_)/np.linalg.norm(W2_src):10.3f} | {np.linalg.norm(b2_-c2b):10.3f}")
