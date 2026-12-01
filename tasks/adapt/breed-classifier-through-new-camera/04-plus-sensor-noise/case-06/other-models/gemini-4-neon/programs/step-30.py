# WHY: Diagnose why cand_3/4/5 shifted Sam negative and why +db3 hurt cand_5 vs cand_4 by checking conv2 pre-act/post-ReLU mean and std of cand_2, cand_3, cand_4, cand_6 under both the training-set prior (L=18, sp=0.26) and the synthetic test-set prior (L=8.5, sp=0.223), plus checking valid_w2 border effects and nonlinear U_bar error.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
c3w, c3b = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p_train = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x
W_src = c1w.reshape(32, 45).T
W2_src = c2w.reshape(64, 480)
c3_dc = c3w.sum(axis=(2, 3))

def relu_hermite_coeffs(beta, K=28):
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
f_m = 1.0
for m in range(M_herm):
    if m > 0: f_m *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(f_m)

def eval_cands_on_prior(prior_name, L_use, rho_c_use, sigma_p, mu_p_use):
    R_s = np.exp(-dist / L_use)
    S_s = np.real(np.fft.fft2(R_s))
    R_bp = np.real(np.fft.ifft2(H * S_s))
    R_bb = np.real(np.fft.ifft2((H**2) * S_s))
    C_rgb = (4 * sigma_p)**2 * np.array([[1.0, rho_c_use, rho_c_use**1.8],
                                         [rho_c_use, 1.0, rho_c_use],
                                         [rho_c_use**1.8, rho_c_use, 1.0]])
    C_uu = A @ C_rgb @ A.T; C_up = A @ C_rgb
    mu_u = 0.5 + A @ (mu_p_use - 0.5)
    sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
    std_xu = 4.0 * sigma_u
    mu_x_use = 4.0 * (mu_p_use - 0.5)
    b1_src_eff = c1b + w_dc @ mu_x_use

    a_h = np.zeros((3, M_herm)); nv = np.zeros(3)
    for c in range(3):
        u_half_c = 0.5 * A[c].sum()
        u_nodes = np.clip(mu_u[c] + sigma_u[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
        s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_nodes)
        v_grid = np.clip(u_nodes[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0)
        xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
        g_u = xy_grid @ ne_w
        v_u = ((xy_grid - g_u[:, None])**2) @ ne_w
        nv[c] = np.sum(gh_w * v_u)
        fm = 1.0
        for m in range(M_herm):
            if m > 0: fm *= m
            cm = np.zeros(m + 1); cm[m] = 1.0
            a_h[c, m] = np.sum(gh_w * g_u * (hermeval(gh_z, cm) / np.sqrt(fm)))
    mu_y_vec = a_h[c_arr, 0]

    def bpc(sy, sx):
        dy = (y_arr[:, None] - y_arr[None, :] - sy) % N
        dx = (x_arr[:, None] - x_arr[None, :] - sx) % N
        c1 = c_arr[:, None]; c2 = c_arr[None, :]
        Rpp = C_rgb[c1, c2] * R_s[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        Ryy = sum(np.outer(a_h[c_arr, m], a_h[c_arr, m]) * (rho_u ** m) for m in range(1, M_herm))
        Ryy += ((c1 == c2) & (dy == 0) & (dx == 0)) * nv[c1]
        Ryp = (a_h[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
        return Rpp, Ryy, Ryp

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

    print(f"\n=== EVALUATION ON PRIOR: {prior_name} (L={L_use}, rho={rho_c_use}, sp={sigma_p}, mu_p={np.round(mu_p_use,3)}) ===")
    for cname, fn in [('1_col', '/work/cand_1_col.npz'),
                      ('2_meh_c1', '/work/cand_2_meh_c1.npz'),
                      ('3_hs_c32', '/work/cand_3_hs_c32.npz'),
                      ('4_hs_480', '/work/cand_4_hs_480.npz'),
                      ('5_hs_480_c3b', '/work/cand_5_hs_480_c3b.npz')]:
        d = np.load(fn)
        Wc = d['conv1_w'].reshape(32, 45).T
        bc = d['conv1_b']
        W2c = d['conv2_w'].reshape(64, 480)
        b2c = d['conv2_b']
        b3c = d['conv3_b']

        # Exact 960x960
        Z_ss = np.zeros((32, 15, 32, 15)); Z_cc = np.zeros((32, 15, 32, 15)); Z_sc = np.zeros((32, 15, 32, 15))
        Wss_d = {k: W_src.T @ v[0] @ W_src for k, v in sb.items()}
        Wcc_d = {k: Wc.T @ v[1] @ Wc for k, v in sb.items()}
        Wsc_d = {k: W_src.T @ sb[(-k[0], -k[1])][2].T @ Wc for k in sb}
        for p1, (ky1, kx1) in enumerate(grid_pos):
            for p2, (ky2, kx2) in enumerate(grid_pos):
                dk = (ky2-ky1, kx2-kx1)
                Z_ss[:, p1, :, p2] = Wss_d[dk]; Z_cc[:, p1, :, p2] = Wcc_d[dk]; Z_sc[:, p1, :, p2] = Wsc_d[dk]
        Z_ss = Z_ss.reshape(480, 480); Z_cc = Z_cc.reshape(480, 480); Z_sc = Z_sc.reshape(480, 480)

        b_cam_eff = bc + Wc.T @ mu_y_vec
        v_src = (W_src.T @ cov_xp_ubar.T).reshape(480)
        m_src_t = np.repeat(b1_src_eff, 15)[:, None] + np.outer(v_src, z1)
        V_cam_m = np.zeros((M_herm - 1, 480))
        for m in range(1, M_herm):
            xy_m = a_h[c_arr, m][None, :] * (r_xy_ubar ** m)
            V_cam_m[m - 1] = (Wc.T @ xy_m.T).reshape(480)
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
        Ck = relu_hermite_coeffs(beta960_t, K=24)
        mu_t = s960[:, None] * Ck[0]; mu960 = mu_t @ w1_gh
        dm = mu_t - mu960[:, None]
        S960 = (dm * w1_gh[None, :]) @ dm.T
        Rk = R960.copy()
        for k in range(1, 25):
            sck = s960[:, None] * Ck[k]
            S960 += ((sck * w1_gh[None, :]) @ sck.T) * Rk
            if k < 24: Rk = Rk * R960
        ex_v = (s960[:, None]**2) * ((1 + beta960_t**2)*norm.cdf(beta960_t) + beta960_t*norm.pdf(beta960_t) - Ck[0]**2)
        ap_v = (s960[:, None]**2) * np.sum(Ck[1:]**2, axis=0)
        S960[np.diag_indices(960)] += np.maximum(0.0, (ex_v - ap_v) @ w1_gh)
        ms, mc = mu960[:480], mu960[480:]
        Sss, Scc, Ssc = S960[:480,:480], S960[480:,480:], S960[:480,480:]

        # conv2 stats
        var_s = np.sum((W2_src @ Sss) * W2_src, axis=1)
        var_c = np.sum((W2c @ Scc) * W2c, axis=1)
        m2_s = c2b + W2_src @ ms
        m2_c = b2c + W2c @ mc
        dm2 = m2_c - m2_s
        ve = var_s - 2*np.sum((W2_src @ Ssc) * W2c, axis=1) + var_c
        rel2 = np.sqrt(np.sum(ve + dm2**2) / np.sum(var_s))
        # conv2 post-ReLU mean shift!
        s2_s, s2_c = np.sqrt(var_s), np.sqrt(var_c)
        mu_a2_s = s2_s * norm.pdf(m2_s/s2_s) + m2_s * norm.cdf(m2_s/s2_s)
        mu_a2_c = s2_c * norm.pdf(m2_c/s2_c) + m2_c * norm.cdf(m2_c/s2_c)
        # Total conv3 pre-act mean error = (b3c - c3b) + c3_dc @ (mu_a2_c - mu_a2_s)
        err_m3 = (b3c - c3b) + c3_dc @ (mu_a2_c - mu_a2_s)
        print(f"  {cname:13s}: rel2={rel2:.4f} | mean(dm2)={dm2.mean():+.4f}, rms(dm2)={np.sqrt(np.mean(dm2**2)):.4f} | "
              f"std_ratio_z2={np.mean(s2_c/s2_s):.4f} | mean(mu_a2_c-mu_a2_s)={(mu_a2_c-mu_a2_s).mean():+.4f} | rms(err_m3)={np.sqrt(np.mean(err_m3**2)):.4f}")

eval_cands_on_prior("Real Oxford Pets (BN-inferred)", 18.0, 0.93, 0.26, mu_p_train)
eval_cands_on_prior("Synthetic p_test16", 8.5, 0.90, 0.223, np.array([0.475, 0.483, 0.433]))
