# WHY: Analytically optimize conv1_b on the exact 3D (U_bar, U_grad_y, U_grad_x) conv2 MSE objective using the exact Hermite derivative identity, and compare candidate priors and conv1/conv2 variants for cross-prior robustness.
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

def relu_hermite_coeffs(b, K=26):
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

# Verify derivative identity c_k'(b) == sqrt(k+1) * c_{k+1}(b)
eps = 1e-6
ck_p = relu_hermite_coeffs(0.3 + eps, K=10)
ck_m = relu_hermite_coeffs(0.3 - eps, K=10)
ck_0 = relu_hermite_coeffs(0.3, K=11)
fd = (ck_p - ck_m) / (2 * eps)
an = np.sqrt(np.arange(1, 12)) * ck_0[1:]
print("Verify c_k'(b) == sqrt(k+1)*c_{k+1}(b) max err:", np.max(np.abs(fd - an)))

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
M_herm = 8

z1_1d, w1_1d = hermegauss(9); w1_1d /= np.sqrt(2 * np.pi)
z2_1d, w2_1d = hermegauss(7); w2_1d /= np.sqrt(2 * np.pi)
z3_1d, w3_1d = hermegauss(5); w3_1d /= np.sqrt(2 * np.pi)
Z1, Z2, Z3 = np.meshgrid(z1_1d, z2_1d, z3_1d, indexing='ij')
W_3d = (w1_1d[:, None, None] * w2_1d[None, :, None] * w3_1d[None, None, :]).ravel()
Z1f, Z2f, Z3f = Z1.ravel(), Z2.ravel(), Z3.ravel()

def build_env_3d(R_s, rho_c, sp):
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

    def bpc(sy, sx):
        dy = (y_arr[:, None] - y_arr[None, :] - sy) % N
        dx = (x_arr[:, None] - x_arr[None, :] - sx) % N
        c1 = c_arr[:, None]; c2 = c_arr[None, :]
        Rpp = C_rgb[c1, c2] * R_s_psd[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        Ryy = sum(np.outer(a_h[c_arr, m], a_h[c_arr, m]) * (rho_u ** m) for m in range(1, M_herm))
        Ryy += ((c1 == c2) & (dy == 0) & (dx == 0)) * nv[c1]
        Ryp = (a_h[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
        return Rpp, Ryy, Ryp

    sb = {(dy_g, dx_g): bpc(2*dy_g, 2*dx_g) for dy_g in range(-4, 5) for dx_g in range(-2, 3)}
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

    return dict(R_s=R_s_psd, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, sb=sb, c_xp=c_xp, xy_cond=xy_cond, get_hermite=get_hermite)

def build_hs(env):
    Rpp0, _, _ = env['sb'][(0, 0)]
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

# Precompute the fixed W_cam-dependent quantities so optimizing b_cam (32 params) is blazing fast!
def make_b1_optimizer(env, W_cam, K_relu=22, lam_w2=0.015):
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

    v1_s = (W_src.T @ env['c_xp'][0].T).reshape(480)
    v2_s = (W_src.T @ env['c_xp'][1].T).reshape(480)
    v3_s = (W_src.T @ env['c_xp'][2].T).reshape(480)
    dm_s = np.outer(v1_s, Z1f) + np.outer(v2_s, Z2f) + np.outer(v3_s, Z3f)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + dm_s
    dm_c = np.einsum('ac,pat->cpt', W_cam, env['xy_cond']).reshape(480, len(W_3d))

    Cov_q_ss = (dm_s * W_3d[None, :]) @ dm_s.T
    Cov_q_cc = (dm_c * W_3d[None, :]) @ dm_c.T
    Cov_q_sc = (dm_s * W_3d[None, :]) @ dm_c.T
    J960 = np.block([[Z_ss - Cov_q_ss, Z_sc - Cov_q_sc], [(Z_sc - Cov_q_sc).T, Z_cc - Cov_q_cc]])
    J960 = 0.5 * (J960 + J960.T)
    ev, evec = np.linalg.eigh(J960)
    if ev[0] < 1e-10: J960 = (evec * np.maximum(ev, 1e-10)) @ evec.T
    s960 = np.sqrt(np.diag(J960))
    s_s, s_c = s960[:480], s960[480:]
    R960 = J960 / np.outer(s960, s960); np.fill_diagonal(R960, 1.0)
    R_cc = R960[480:, 480:]; R_sc = R960[:480, 480:]

    # Precompute source-side C_k and S_ss (constant!)
    beta_s_t = m_src_t / s_s[:, None]
    Ck_s = relu_hermite_coeffs(beta_s_t, K=K_relu)
    mu_s_t = s_s[:, None] * Ck_s[0]; mu_s = mu_s_t @ W_3d
    dm_ms = mu_s_t - mu_s[:, None]
    S_ss = (dm_ms * W_3d[None, :]) @ dm_ms.T
    R_ss = R960[:480, :480]
    Rk = R_ss.copy()
    for k in range(1, K_relu + 1):
        sck = s_s[:, None] * Ck_s[k]
        S_ss += ((sck * W_3d[None, :]) @ sck.T) * Rk
        if k < K_relu: Rk = Rk * R_ss
    ex_vs = (s_s[:, None]**2) * ((1 + beta_s_t**2)*norm.cdf(beta_s_t) + beta_s_t*norm.pdf(beta_s_t) - Ck_s[0]**2)
    S_ss[np.diag_indices(480)] += np.maximum(0.0, (ex_vs - (s_s[:, None]**2)*np.sum(Ck_s[1:]**2, axis=0)) @ W_3d)
    var_z2_s = np.sum((W2_src @ S_ss) * W2_src)
    # Precompute powers R_cc**k and R_sc**k (only ~22 * 480*480 * 8B ~ 40 MB!)
    Rcc_p = [R_cc.copy()]; Rsc_p = [R_sc.copy()]
    for k in range(2, K_relu + 1):
        Rcc_p.append(Rcc_p[-1] * R_cc)
        Rsc_p.append(Rsc_p[-1] * R_sc)
    sc_s_w = [s_s[:, None] * Ck_s[k] * W_3d[None, :] for k in range(1, K_relu + 1)]
    dm_ms_w = dm_ms * W_3d[None, :]
    w_mu_y = W_cam.T @ env['mu_y_vec']

    def eval_b1_with_grad(b_cam, return_mats=False):
        b_eff = b_cam + w_mu_y
        m_c_t = np.repeat(b_eff, 15)[:, None] + dm_c # (480, T)
        beta_c_t = m_c_t / s_c[:, None]
        Ck_c = relu_hermite_coeffs(beta_c_t, K=K_relu + 1) # +1 for exact derivative!
        mu_c_t = s_c[:, None] * Ck_c[0]; mu_c = mu_c_t @ W_3d
        dm_mc = mu_c_t - mu_c[:, None]

        S_cc = (dm_mc * W_3d[None, :]) @ dm_mc.T
        S_sc = dm_ms_w @ dm_mc.T
        for k in range(1, K_relu + 1):
            sck = s_c[:, None] * Ck_c[k]
            S_cc += ((sck * W_3d[None, :]) @ sck.T) * Rcc_p[k - 1]
            S_sc += (sc_s_w[k - 1] @ sck.T) * Rsc_p[k - 1]
        ex_vc = (s_c[:, None]**2) * ((1 + beta_c_t**2)*norm.cdf(beta_c_t) + beta_c_t*norm.pdf(beta_c_t) - Ck_c[0]**2)
        ap_vc = (s_c[:, None]**2) * np.sum(Ck_c[1:K_relu+1]**2, axis=0)
        S_cc[np.diag_indices(480)] += np.maximum(0.0, (ex_vc - ap_vc) @ W_3d)
        S_cc = 0.5 * (S_cc + S_cc.T)

        # Optimal W2 for this b_cam (with ridge lam_w2 toward 0 for clean smooth objective!)
        # Actually use ridge lam_w2 toward W2_src so envelope theorem gives exact gradient!
        # L(b1, W2) = Tr(W2 S_cc W2^T - 2 W2_src S_sc W2^T + W2_src S_ss W2_src^T) + lam ||W2 - W2_src||^2
        # By envelope theorem, dL*/db1 = partial L / partial b1 at W2*!
        W2_opt = np.linalg.solve(S_cc + lam_w2 * np.eye(480), S_sc.T @ W2_src.T + lam_w2 * W2_src.T).T
        if return_mats:
            return mu_s, mu_c, S_ss, S_cc, S_sc, W2_opt
        loss = (var_z2_s - 2.0 * np.sum((W2_src @ S_sc) * W2_opt) + np.sum((W2_opt @ S_cc) * W2_opt)
                + lam_w2 * np.sum((W2_opt - W2_src)**2))
        # Exact gradient via envelope theorem:
        # dL/dS_cc = W2_opt^T @ W2_opt (480x480), dL/dS_sc = -2 * W2_src^T @ W2_opt (480x480)
        G_cc = W2_opt.T @ W2_opt
        G_sc = -2.0 * (W2_src.T @ W2_opt)
        # Backprop through S_cc and S_sc into beta_c_t (using d(s_c Ck_c[k])/dm_c_t = sqrt(k+1) * Ck_c[k+1])!
        # Note: d/dbeta (s_c * Ck_c[k]) * (1/s_c) = sqrt(k+1) * Ck_c[k+1]!
        # For k=0 (between-node term): d/dm_c_t of (dm_mc * W) @ dm_mc^T is 2 * (G_cc @ dm_mc) * W, minus mean!
        # Since sum_t W_t * (dm_mc)_t = 0, (G_cc @ dm_mc) already projects out the mean-shift!
        d_mct = 2.0 * (G_cc @ dm_mc) * (W_3d[None, :] * Ck_c[1]) # since d(mu_c_t)/dm_c_t = Ck_c[1]
        d_mct += (G_sc.T @ dm_ms) * (W_3d[None, :] * Ck_c[1])
        for k in range(1, K_relu + 1):
            sck = s_c[:, None] * Ck_c[k]
            dsck = np.sqrt(k + 1.0) * Ck_c[k + 1]
            # Term in S_cc: sum_{i,j} G_cc[i,j] Rcc_p[k-1][i,j] sum_t W_t sck[i,t] sck[j,t]
            A_cc = G_cc * Rcc_p[k - 1]
            d_mct += 2.0 * (A_cc @ sck) * (W_3d[None, :] * dsck)
            # Term in S_sc: sum_{i,j} G_sc[i,j] Rsc_p[k-1][i,j] sum_t W_t sc_s[i,t] sck[j,t]
            A_sc = G_sc * Rsc_p[k - 1]
            d_mct += (A_sc.T @ sc_s_w[k - 1]) * dsck
        # Small diagonal tail derivative ignored (<1e-4); sum over 15 positions and T nodes -> (32,)!
        grad_b1 = d_mct.reshape(32, 15, -1).sum(axis=(1, 2))
        return loss / var_z2_s, grad_b1 / var_z2_s

    return eval_b1_with_grad

env_18 = build_env_3d(np.exp(-dist/18.0), 0.93, 0.255)
env_mix = build_env_3d(0.4*np.exp(-dist/10.0) + 0.6*np.exp(-dist/24.0), 0.93, 0.255)
env_10 = build_env_3d(np.exp(-dist/10.0), 0.90, 0.225)
env_sm = build_env_3d(np.exp(-(dist/18.0)**1.2), 0.94, 0.260)

W_hs_m, b_hs_m = build_hs(env_mix)
fn_b1 = make_b1_optimizer(env_mix, W_hs_m, K_relu=22, lam_w2=0.015)

# Verify analytical gradient vs finite difference!
l0, g0 = fn_b1(b_hs_m)
g_fd = np.zeros(32)
for i in range(4):
    bp = b_hs_m.copy(); bp[i] += 1e-5
    bm = b_hs_m.copy(); bm[i] -= 1e-5
    g_fd[i] = (fn_b1(bp)[0] - fn_b1(bm)[0]) / 2e-5
print(f"Grad check (ch 0..3): an={np.round(g0[:4], 6)}, fd={np.round(g_fd[:4], 6)}, max_diff={np.max(np.abs(g0[:4]-g_fd[:4])):.2e}")

# Run L-BFGS on b1 (with tiny penalty toward b_hs_m to prevent drift)!
res = minimize(lambda b: (fn_b1(b)[0] + 0.002 * np.sum((b - b_hs_m)**2),
                          fn_b1(b)[1] + 0.004 * (b - b_hs_m)),
               b_hs_m, jac=True, method='L-BFGS-B', options={'maxiter': 40})
b_opt = res.x
print(f"b1 optimization: initial obj={l0:.6f} (rel={np.sqrt(l0):.4f}) -> opt obj={fn_b1(b_opt)[0]:.6f} (rel={np.sqrt(fn_b1(b_opt)[0]):.4f}), ||b_opt - b_hs||={np.linalg.norm(b_opt-b_hs_m):.3f}")
for i in [0, 1, 14, 15, 23, 25, 30, 31]:
    print(f"  ch {i:2d}: b_hs={b_hs_m[i]:+.3f} -> b_opt={b_opt[i]:+.3f} (diff={b_opt[i]-b_hs_m[i]:+.3f})")
