# WHY: Fit a multi-scale/stretched-exponential natural-image prior purely to the folded-BN weight locks across conv1..conv3, implement exact 3D (U_bar, U_grad_y, U_grad_x) analytical Hermite covariance, check analytical joint refinement of conv1 and conv2 on the 3D conv2 MSE objective, and save x_blur16.npy.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
c3w, c3b = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

# Save x_blur16.npy (blur-only on p_test16)
p_test = np.load('/work/x_clean16.npy') * 0.25 + 0.5
b_only = np.zeros_like(p_test)
for n in range(16):
    for c in range(3):
        img = p_test[n, c]
        pad_h = np.pad(img, ((5, 5), (0, 0)), mode='reflect')
        tmp = sum(blur[k] * pad_h[k:k+64, :] for k in range(11))
        pad_w = np.pad(tmp, ((0, 0), (5, 5)), mode='reflect')
        b_only[n, c] = sum(blur[k] * pad_w[:, k:k+64] for k in range(11))
np.save('/work/x_blur16.npy', ((b_only - 0.5) / 0.25).astype(np.float64))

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

valid_w2 = np.zeros((5, 3))
for iy, ky in enumerate([-2, -1, 0, 1, 2]):
    cnt_h = sum(1 for oh in range(16) if 0 <= 2*oh + ky < 32)
    for ix, kx in enumerate([-1, 0, 1]):
        cnt_w = sum(1 for ow in range(16) if 0 <= 2*ow + kx < 32)
        valid_w2[iy, ix] = (cnt_h / 16.0) * (cnt_w / 16.0)
c2_dc_eff = np.einsum('jiyx,yx->ji', c2w, valid_w2)
valid_w3 = np.zeros((3, 3))
for iy, ky in enumerate([-2, 0, 2]):
    cnt_h = sum(1 for oh in range(16) if 0 <= oh + ky < 16)
    for ix, kx in enumerate([-2, 0, 2]):
        cnt_w = sum(1 for ow in range(16) if 0 <= ow + kx < 16)
        valid_w3[iy, ix] = (cnt_h / 16.0) * (cnt_w / 16.0)
c3_dc_eff = np.einsum('jiyx,yx->ji', c3w, valid_w3)

# 1. Check stretched-exponential / two-scale natural image prior against ALL 4 weight-only BN locks!
print("=== 1. STRETCHED-EXP / MULTI-SCALE PRIOR VS ALL 4 WEIGHT-ONLY BN LOCKS ===")
for label, R_s, rho_c, sp in [
    ("exp(-r/14)     ", np.exp(-dist/14.0), 0.92, 0.25),
    ("exp(-r/18)     ", np.exp(-dist/18.0), 0.93, 0.26),
    ("exp(-(r/16)^0.8)", np.exp(-(dist/16.0)**0.8), 0.93, 0.255),
    ("exp(-(r/18)^1.2)", np.exp(-(dist/18.0)**1.2), 0.94, 0.265),
    ("mix 0.35e-r/7+0.65e-r/26", 0.35*np.exp(-dist/7.0)+0.65*np.exp(-dist/26.0), 0.93, 0.255),
    ("mix 0.5e-r/10+0.5e-r/25 ", 0.5*np.exp(-dist/10.0)+0.5*np.exp(-dist/25.0), 0.93, 0.255),
]:
    C_rgb = (4 * sp)**2 * np.array([[1.0, rho_c, rho_c**1.8], [rho_c, 1.0, rho_c], [rho_c**1.8, rho_c, 1.0]])
    Z_ss = np.zeros((32, 15, 32, 15))
    Wss_d = {}
    for dy_g in range(-4, 5):
        for dx_g in range(-2, 3):
            dy = (y_arr[:, None] - y_arr[None, :] - 2*dy_g) % N
            dx = (x_arr[:, None] - x_arr[None, :] - 2*dx_g) % N
            Wss_d[(dy_g, dx_g)] = W_src.T @ (C_rgb[c_arr[:, None], c_arr[None, :]] * R_s[dy, dx]) @ W_src
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            Z_ss[:, p1, :, p2] = Wss_d[(ky2-ky1, kx2-kx1)]
    Z_ss = Z_ss.reshape(480, 480)
    s1_480 = np.sqrt(np.diag(Z_ss)); s1 = s1_480[::15]
    R_480 = Z_ss / np.outer(s1_480, s1_480); np.fill_diagonal(R_480, 1.0)
    beta_480 = np.repeat(beta1_bn, 15) / s1_480
    Ck = relu_hermite_coeffs(beta_480, K=20)
    mu_a1 = (s1_480 * Ck[0])[::15]
    S_ss = np.zeros((480, 480)); Rk = R_480.copy()
    for k in range(1, 21):
        sck = s1_480 * Ck[k]; S_ss += np.outer(sck, sck) * Rk
        if k < 20: Rk = Rk * R_480
    ex_v = (s1_480**2) * ((1 + beta_480**2)*norm.cdf(beta_480) + beta_480*norm.pdf(beta_480) - Ck[0]**2)
    S_ss[np.diag_indices(480)] += np.maximum(0.0, ex_v - (s1_480**2)*np.sum(Ck[1:]**2, axis=0))
    pred_b2 = -(c2_dc_eff @ mu_a1)
    sl2 = np.cov(c2b, pred_b2)[0,1] / np.var(pred_b2); res2 = (c2b - pred_b2).std()
    s2 = np.sqrt(np.maximum(1e-10, np.sum((W2_src @ S_ss) * W2_src, axis=1)))
    m2 = c2b + c2_dc_eff @ mu_a1
    mu_a2 = s2 * norm.pdf(m2/s2) + m2 * norm.cdf(m2/s2)
    pred_b3 = -(c3_dc_eff @ mu_a2)
    sl3 = np.cov(c3b, pred_b3)[0,1] / np.var(pred_b3); res3 = (c3b - pred_b3).std()
    print(f"  {label:24s}: R01={R_s[0,1]:.4f} | c1_CV={s1.std()/s1.mean():.3f} | b2_sl={sl2:.3f}, res2={res2:.3f} | c2_CV={s2.std()/s2.mean():.3f} | b3_sl={sl3:.3f}, res3={res3:.3f}")

# 2. BUILD EXACT 3D (U_bar, U_grad_y, U_grad_x) HERMITE EVALUATOR & TEST ANALYTICAL CONV1_B & CONV1_W REFINEMENT!
print("\n=== 2. EXACT 3D (U_bar, U_grad_y, U_grad_x) HERMITE MODEL + ANALYTICAL CONV1 REFINEMENT ===")
gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
M_herm = 8

# 3D Gauss-Hermite nodes: 9 x 7 x 5 = 315 nodes (exact up to deg 17 in q1, 13 in q2, 9 in q3!)
z1_1d, w1_1d = hermegauss(9); w1_1d /= np.sqrt(2 * np.pi)
z2_1d, w2_1d = hermegauss(7); w2_1d /= np.sqrt(2 * np.pi)
z3_1d, w3_1d = hermegauss(5); w3_1d /= np.sqrt(2 * np.pi)
Z1, Z2, Z3 = np.meshgrid(z1_1d, z2_1d, z3_1d, indexing='ij')
W_3d = (w1_1d[:, None, None] * w2_1d[None, :, None] * w3_1d[None, None, :]).ravel()
Z1f, Z2f, Z3f = Z1.ravel(), Z2.ravel(), Z3.ravel()

def build_env_3d(R_s, rho_c, sp):
    S_s = np.maximum(0.0, np.real(np.fft.fft2(R_s)))
    R_s_psd = np.real(np.fft.ifft2(S_s))
    R_s_psd /= R_s_psd[0, 0]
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
    wq = [np.ones(15),
          np.array([ky for (ky, kx) in grid_pos], dtype=np.float64),
          np.array([kx for (ky, kx) in grid_pos], dtype=np.float64)]
    for k in range(3):
        wq[k] /= np.sqrt(wq[k] @ C_u1_15 @ wq[k])

    r_xy = np.zeros((3, 15, 45)); c_xp = np.zeros((3, 15, 45))
    for p, (ky, kx) in enumerate(grid_pos):
        for q, (qy, qx) in enumerate(grid_pos):
            dy = (2*(ky-qy) + y_arr) % N; dx = (2*(kx-qx) + x_arr) % N
            ru = (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
            cp = C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
            for k in range(3):
                r_xy[k, p] += wq[k][q] * ru
                c_xp[k, p] += wq[k][q] * cp

    T = len(W_3d)
    xy_cond = np.zeros((15, 45, T))
    for p in range(15):
        r1, r2, r3 = r_xy[0, p], r_xy[1, p], r_xy[2, p]
        rtot = np.sqrt(np.maximum(1e-12, r1**2 + r2**2 + r3**2))
        u_proj = (r1[:, None]*Z1f[None] + r2[:, None]*Z2f[None] + r3[:, None]*Z3f[None]) / rtot[:, None]
        fm = 1.0
        for m in range(1, M_herm):
            fm *= m
            cm = np.zeros(m + 1); cm[m] = 1.0
            xy_cond[p] += (a_h[c_arr, m] * (rtot ** m))[:, None] * (hermeval(u_proj, cm) / np.sqrt(fm))

    return dict(R_s=R_s_psd, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, sb=sb, c_xp=c_xp, xy_cond=xy_cond, get_hermite=get_hermite)

def exact_960_3d(env, W_cam, b_cam, K_relu=24):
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

    b_cam_eff = b_cam + W_cam.T @ env['mu_y_vec']
    dm_c = np.einsum('ac,pat->cpt', W_cam, env['xy_cond']).reshape(480, len(W_3d))
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + dm_c

    Cov_q_ss = (dm_s * W_3d[None, :]) @ dm_s.T
    Cov_q_cc = (dm_c * W_3d[None, :]) @ dm_c.T
    Cov_q_sc = (dm_s * W_3d[None, :]) @ dm_c.T

    J960 = np.block([[Z_ss - Cov_q_ss, Z_sc - Cov_q_sc],
                     [(Z_sc - Cov_q_sc).T, Z_cc - Cov_q_cc]])
    J960 = 0.5 * (J960 + J960.T)
    ev, evec = np.linalg.eigh(J960)
    if ev[0] < 1e-10: J960 = (evec * np.maximum(ev, 1e-10)) @ evec.T

    s960 = np.sqrt(np.diag(J960))
    R960 = J960 / np.outer(s960, s960); np.fill_diagonal(R960, 1.0)
    m960_t = np.vstack([m_src_t, m_cam_t])
    beta960_t = m960_t / s960[:, None]
    Ck = relu_hermite_coeffs(beta960_t, K=K_relu)
    mu_t = s960[:, None] * Ck[0]; mu960 = mu_t @ W_3d
    dm = mu_t - mu960[:, None]
    S960 = (dm * W_3d[None, :]) @ dm.T
    Rk = R960.copy()
    for k in range(1, K_relu + 1):
        sck = s960[:, None] * Ck[k]
        S960 += ((sck * W_3d[None, :]) @ sck.T) * Rk
        if k < K_relu: Rk = Rk * R960
    ex_v = (s960[:, None]**2) * ((1 + beta960_t**2)*norm.cdf(beta960_t) + beta960_t*norm.pdf(beta960_t) - Ck[0]**2)
    ap_v = (s960[:, None]**2) * np.sum(Ck[1:]**2, axis=0)
    S960[np.diag_indices(960)] += np.maximum(0.0, (ex_v - ap_v) @ W_3d)
    S960 = 0.5 * (S960 + S960.T)
    return mu960[:480], mu960[480:], S960[:480,:480], S960[480:,480:], S960[:480,480:]

# Build 3D env for the cleanest multi-scale prior AND for L=18!
env_mix = build_env_3d(0.4*np.exp(-dist/10.0) + 0.6*np.exp(-dist/24.0), 0.93, 0.255)
env_18  = build_env_3d(np.exp(-dist/18.0), 0.93, 0.255)
env_10  = build_env_3d(np.exp(-dist/10.0), 0.90, 0.225)
print(f"Built 3D environments in {time.time()-t0:.2f}s")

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

# Quick check of 3D exact_960_3d on env_mix and env_18, and compare optimizing conv1_b!
W_hs_m, b_hs_m = build_hs(env_mix)
t1 = time.time()
ms, mc, Sss, Scc, Ssc = exact_960_3d(env_mix, W_hs_m, b_hs_m)
print(f"Single 3D exact_960 call took {time.time()-t1:.2f}s")
idx_c = np.arange(32) * 15 + 7
C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002*np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
for lam in [0.003, 0.01, 0.03]:
    W2_480 = np.linalg.solve(Scc + lam*np.eye(480), Ssc.T @ W2_src.T + lam * W2_c32.T).T
    b2_480 = c2b + W2_src @ ms - W2_480 @ mc
    vs = np.sum((W2_src @ Sss) * W2_src, axis=1)
    r_m = np.sqrt(np.sum(vs - 2*np.sum((W2_src@Ssc)*W2_480,1) + np.sum((W2_480@Scc)*W2_480,1)) / vs.sum())
    # Cross-eval on L=18 and L=10!
    ms18, mc18, Sss18, Scc18, Ssc18 = exact_960_3d(env_18, W_hs_m, b_hs_m)
    vs18 = np.sum((W2_src @ Sss18) * W2_src, axis=1)
    dm18 = (W2_480 @ mc18 + b2_480) - (W2_src @ ms18 + c2b)
    r_18 = np.sqrt(np.sum(vs18 - 2*np.sum((W2_src@Ssc18)*W2_480,1) + np.sum((W2_480@Scc18)*W2_480,1) + dm18**2) / vs18.sum())
    ms10, mc10, Sss10, Scc10, Ssc10 = exact_960_3d(env_10, W_hs_m, b_hs_m)
    vs10 = np.sum((W2_src @ Sss10) * W2_src, axis=1)
    dm10 = (W2_480 @ mc10 + b2_480) - (W2_src @ ms10 + c2b)
    r_10 = np.sqrt(np.sum(vs10 - 2*np.sum((W2_src@Ssc10)*W2_480,1) + np.sum((W2_480@Scc10)*W2_480,1) + dm10**2) / vs10.sum())
    print(f"  3D HS_mix (lam={lam:.3f}): mix={r_m:.4f}, L18={r_18:.4f}, L10={r_10:.4f}, ||W2||_rel={np.linalg.norm(W2_480)/np.linalg.norm(W2_src):.3f}")
