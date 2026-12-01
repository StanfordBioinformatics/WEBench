# WHY: Prepare a noise-free camera test file for EXECUTE error decomposition, upgrade the analytical 960x960 Hermite covariance to 2D (U_bar, U_grad_y) conditioning, compare the BN-inferred prior (L=18, rho=0.93, sp=0.255) and valid_w2 border-aware conv2_b, and check whether analytically optimizing conv1_b improves conv2 MSE across priors.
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

# 1. Save noise-free camera version of p_test16 for 1-pass diagnostic!
p_test = np.load('/work/x_clean16.npy') * 0.25 + 0.5
b_nf = np.zeros_like(p_test)
for n in range(16):
    for c in range(3):
        img = p_test[n, c]
        pad_h = np.pad(img, ((5, 5), (0, 0)), mode='reflect')
        tmp = sum(blur[k] * pad_h[k:k+64, :] for k in range(11))
        pad_w = np.pad(tmp, ((0, 0), (5, 5)), mode='reflect')
        b_nf[n, c] = sum(blur[k] * pad_w[:, k:k+64] for k in range(11))
u_nf = 0.5 + np.einsum('cd,ndhw->nchw', A, b_nf - 0.5)
y_nf = 0.5 * (2.0 * np.clip(u_nf, 0.0, 1.0)) ** gamma[None, :, None, None]
x_cam16_nonoise = ((y_nf - 0.5) / 0.25).astype(np.float64)
np.save('/work/x_cam16_nonoise.npy', x_cam16_nonoise)
print("Saved /work/x_cam16_nonoise.npy")

# 2. Setup exact analytical 2D (U_bar, U_grad_y) Hermite covariance!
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
M_herm = 8

# 2D Gauss-Hermite nodes for (U_bar, U_grad_y): 13 x 9 = 117 nodes!
# Note: for a Gaussian variable U_a with correlation r1 with U_bar and r2 with U_grad_y (orthogonal!),
# U_a = r1 * U_bar + r2 * U_grad_y + sqrt(1 - r1^2 - r2^2) * eps_a.
# Let r_tot = sqrt(r1^2 + r2^2), and let U_proj = (r1 * z1 + r2 * z2) / r_tot (standard normal!)
# Then EXACTLY: E[He_m(U_a) | U_bar=z1, U_grad_y=z2] = (r_tot^m) * He_m(U_proj) !!
# WHOA! ONE SINGLE LINE FOR 2D (OR ANY-D!) ORTHOGONAL CONDITIONING!!
z1_1d, w1_1d = hermegauss(15); w1_1d /= np.sqrt(2 * np.pi)
z2_1d, w2_1d = hermegauss(9);  w2_1d /= np.sqrt(2 * np.pi)
Z1_2d, Z2_2d = np.meshgrid(z1_1d, z2_1d, indexing='ij')
W_2d = np.outer(w1_1d, w2_1d).ravel() # (135,)
Z1_flat = Z1_2d.ravel()
Z2_flat = Z2_2d.ravel()

# Precompute valid_w2 exact border tap fractions
valid_w2 = np.zeros((5, 3))
for iy, ky in enumerate([-2, -1, 0, 1, 2]):
    cnt_h = sum(1 for oh in range(16) if 0 <= 2*oh + ky < 32)
    for ix, kx in enumerate([-1, 0, 1]):
        cnt_w = sum(1 for ow in range(16) if 0 <= 2*ow + kx < 32)
        valid_w2[iy, ix] = (cnt_h / 16.0) * (cnt_w / 16.0)
valid_w2_480 = np.tile(valid_w2.ravel(), 32) # (480,)

def build_env_2d(L_use, rho_c_use, sigma_p):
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

    a_h, nv = get_hermite(mu_u, sigma_u)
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

    # Two orthogonal Green patch variables:
    # q1: U_bar (weights w_q1 = +1 for all 15 positions)
    # q2: U_grad_y (weights w_q2 = ky in [-2,-1,0,1,2] for all 15 positions -> orthogonal by reflection symmetry!)
    w_q1 = np.ones(15)
    w_q2 = np.array([ky for (ky, kx) in grid_pos], dtype=np.float64)
    # 15x15 corr matrix of U_1(p)
    C_u1_15 = np.array([[R_bb[(2*(ky1-ky2))%N, (2*(kx1-kx2))%N] / R_bb[0, 0]
                         for (ky2, kx2) in grid_pos] for (ky1, kx1) in grid_pos])
    std_q1 = np.sqrt(w_q1 @ C_u1_15 @ w_q1)
    std_q2 = np.sqrt(w_q2 @ C_u1_15 @ w_q2)
    w_q1 /= std_q1; w_q2 /= std_q2

    # Compute correlations of every (pos p, pixel a) with q1 and q2!
    r1_xy = np.zeros((15, 45)); r2_xy = np.zeros((15, 45))
    c1_xp = np.zeros((15, 45)); c2_xp = np.zeros((15, 45))
    for p, (ky, kx) in enumerate(grid_pos):
        for q, (qy, qx) in enumerate(grid_pos):
            dy = (2*(ky-qy) + y_arr) % N; dx = (2*(kx-qx) + x_arr) % N
            ru = (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
            cp = C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
            r1_xy[p] += w_q1[q] * ru; r2_xy[p] += w_q2[q] * ru
            c1_xp[p] += w_q1[q] * cp; c2_xp[p] += w_q2[q] * cp

    # Precompute E[X_y(p, a) - mu_y | q1=z1, q2=z2] of shape (15, 45, T2d)!
    T = len(W_2d)
    xy_cond_2d = np.zeros((15, 45, T))
    for p in range(15):
        r1 = r1_xy[p]; r2 = r2_xy[p]
        rtot = np.sqrt(np.maximum(1e-12, r1**2 + r2**2)) # (45,)
        u_proj = (r1[:, None] * Z1_flat[None, :] + r2[:, None] * Z2_flat[None, :]) / rtot[:, None] # (45, T)
        fm = 1.0
        for m in range(1, M_herm):
            fm *= m
            cm = np.zeros(m + 1); cm[m] = 1.0
            He_m = hermeval(u_proj, cm) / np.sqrt(fm) # (45, T)
            xy_cond_2d[p] += (a_h[c_arr, m] * (rtot ** m))[:, None] * He_m

    return dict(R_s=R_s, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_h=a_h, nv=nv,
                mu_y_vec=mu_y_vec, sb=sb, r1_xy=r1_xy, r2_xy=r2_xy, c1_xp=c1_xp, c2_xp=c2_xp,
                xy_cond_2d=xy_cond_2d, get_hermite=get_hermite)

def exact_960_2d(env, W_cam, b_cam, K_relu=28):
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

    # Conditional means m_src_t (480, T), m_cam_t (480, T) given (q1, q2)!
    v1_s = (W_src.T @ env['c1_xp'].T).reshape(480)
    v2_s = (W_src.T @ env['c2_xp'].T).reshape(480)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v1_s, Z1_flat) + np.outer(v2_s, Z2_flat)

    b_cam_eff = b_cam + W_cam.T @ env['mu_y_vec']
    # m_cam_dev[ch, p, t] = sum_a W_cam[a, ch] * xy_cond_2d[p, a, t]
    m_cam_dev = np.einsum('ac,pat->cpt', W_cam, env['xy_cond_2d']).reshape(480, len(W_2d))
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + m_cam_dev

    # Exact between-(q1, q2) covariances of (Z_src, Z_cam) via quadrature (exact for polynomial degree <= 7 with 15x9 nodes!)
    dm_s = m_src_t - np.repeat(beta1_bn, 15)[:, None]
    dm_c = m_cam_dev # zero mean since xy_cond_2d has zero mean
    Cov_q_ss = (dm_s * W_2d[None, :]) @ dm_s.T
    Cov_q_cc = (dm_c * W_2d[None, :]) @ dm_c.T
    Cov_q_sc = (dm_s * W_2d[None, :]) @ dm_c.T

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
    mu_t = s960[:, None] * Ck[0]; mu960 = mu_t @ W_2d
    dm = mu_t - mu960[:, None]
    S960 = (dm * W_2d[None, :]) @ dm.T
    Rk = R960.copy()
    for k in range(1, K_relu + 1):
        sck = s960[:, None] * Ck[k]
        S960 += ((sck * W_2d[None, :]) @ sck.T) * Rk
        if k < K_relu: Rk = Rk * R960
    ex_v = (s960[:, None]**2) * ((1 + beta960_t**2)*norm.cdf(beta960_t) + beta960_t*norm.pdf(beta960_t) - Ck[0]**2)
    ap_v = (s960[:, None]**2) * np.sum(Ck[1:]**2, axis=0)
    S960[np.diag_indices(960)] += np.maximum(0.0, (ex_v - ap_v) @ W_2d)
    S960 = 0.5 * (S960 + S960.T)
    return mu960[:480], mu960[480:], S960[:480,:480], S960[480:,480:], S960[:480,480:]

env18 = build_env_2d(18.0, 0.93, 0.255)
env10 = build_env_2d(10.0, 0.90, 0.225)
print(f"Built 2D (U_bar, U_grad_y) environments in {time.time()-t0:.2f}s")

# Check fraction of nonlinear m=2 variance captured by 2D (q1, q2) vs 1D q1 at corners!
for p_idx in [7, 1, 0]: # center (0,0), top-mid (-2,0), corner (-2,-1)
    r1 = env18['r1_xy'][p_idx, 1*15+7]
    r2 = env18['r2_xy'][p_idx, 1*15+7]
    print(f"  pos {grid_pos[p_idx]}: 1D r1^4={r1**4:.4f} -> 2D (r1^2+r2^2)^2={(r1**2+r2**2)**2:.4f}")

# Build HalfSpace conv1 on env18 (L=18, rho=0.93, sp=0.255)
def build_hs_c1(env):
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

W_hs18, b_hs18 = build_hs_c1(env18)
Rpp0, Ryy0, Ryp0 = env18['sb'][(0, 0)]
W_meh18 = np.linalg.solve(Ryy0, Ryp0 @ W_src)
b_meh18 = c1b + (w_dc @ mu_x) - (W_meh18.T @ env18['mu_y_vec'])

idx_c = np.arange(32) * 15 + 7
for label, Wc, bc in [("Meh18 (2D)", W_meh18, b_meh18), ("HS18  (2D)", W_hs18, b_hs18)]:
    ms, mc, Sss, Scc, Ssc = exact_960_2d(env18, Wc, bc)
    C32 = np.linalg.solve(Scc[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), Ssc[np.ix_(idx_c, idx_c)].T).T
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    W2_480 = np.linalg.solve(Scc + 0.015 * np.eye(480), Ssc.T @ W2_src.T + 0.015 * W2_c32.T).T
    b2_int = c2b + W2_src @ ms - W2_480 @ mc
    b2_bor = c2b + (W2_src * valid_w2_480) @ ms - (W2_480 * valid_w2_480) @ mc
    var_s = np.sum((W2_src @ Sss) * W2_src, axis=1)
    r18 = np.sqrt(np.sum(var_s - 2*np.sum((W2_src@Ssc)*W2_480,1) + np.sum((W2_480@Scc)*W2_480,1)) / var_s.sum())
    # Cross-eval on env10
    ms10, mc10, Sss10, Scc10, Ssc10 = exact_960_2d(env10, Wc, bc)
    var_s10 = np.sum((W2_src @ Sss10) * W2_src, axis=1)
    dm10 = (W2_480 @ mc10 + b2_int) - (W2_src @ ms10 + c2b)
    r10 = np.sqrt(np.sum(var_s10 - 2*np.sum((W2_src@Ssc10)*W2_480,1) + np.sum((W2_480@Scc10)*W2_480,1) + dm10**2) / var_s10.sum())
    print(f"{label}: L18_rel={r18:.4f}, L10_rel={r10:.4f}, ||b2_bor - b2_int||={np.linalg.norm(b2_bor-b2_int):.4f}, ||b2_int - c2b||={np.linalg.norm(b2_int-c2b):.3f}")

# Compare cand_4 (L=14, 1D) evaluated on 2D env18 and env10!
c4 = np.load('/work/cand_4_hs_480.npz')
W1_4 = c4['conv1_w'].reshape(32, 45).T; b1_4 = c4['conv1_b']
W2_4 = c4['conv2_w'].reshape(64, 480); b2_4 = c4['conv2_b']
for en_name, en in [("L18", env18), ("L10", env10)]:
    ms_, mc_, Sss_, Scc_, Ssc_ = exact_960_2d(en, W1_4, b1_4)
    vs_ = np.sum((W2_src @ Sss_) * W2_src, axis=1)
    dm_ = (W2_4 @ mc_ + b2_4) - (W2_src @ ms_ + c2b)
    r_ = np.sqrt(np.sum(vs_ - 2*np.sum((W2_src@Ssc_)*W2_4,1) + np.sum((W2_4@Scc_)*W2_4,1) + dm_**2) / vs_.sum())
    print(f"cand_4 (L14 1D) evaluated on 2D {en_name}: rel={r_:.4f}")
