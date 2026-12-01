# WHY: Compute the exact, mathematically guaranteed-PSD 960x960 joint spatio-channel post-ReLU covariance via the closed-form Hermite/Mehler expansion of ReLU, evaluate 32x32 C_full vs 480x480 conv2 Wiener adaptation, test cross-prior robustness, and check conv3_b compensation.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
c1w = W['conv1_w']
c1b = W['conv1_b']
c2w = W['conv2_w']
c2b = W['conv2_b']
c3w = W['conv3_w']
c3b = W['conv3_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x

# First verify our closed-form Hermite expansion of ReLU(beta + Z)!
# For f(z) = max(0, beta + z):
# c_0 = phi(beta) + beta * Phi(beta)
# c_1 = Phi(beta)
# c_k = phi(beta) * (-1)^k * He_{k-2}(beta) / sqrt(k!)  for k >= 2
# Check identity: sum_{k>=0} c_k^2 == E[max(0, beta + Z)^2] = (1 + beta^2)*Phi(beta) + beta*phi(beta)!
def relu_hermite_coeffs(beta, K=20):
    # beta: arbitrary array, returns shape (K+1, *beta.shape)
    beta = np.asarray(beta, dtype=np.float64)
    out = np.zeros((K + 1,) + beta.shape)
    phi = norm.pdf(beta)
    Phi = norm.cdf(beta)
    out[0] = phi + beta * Phi
    out[1] = Phi
    # Recurrence for probabilists' Hermite He_n(x): He_0 = 1, He_1 = x, He_{n+1} = x He_n - n He_{n-1}
    # Let h_k = (-1)^k He_{k-2}(beta) / sqrt(k!)
    # Check signs: f''(z) = delta(z + beta).
    # Int f(z) He_k(z) phi(z) dz = Int f''(z) He_{k-2}(z) phi(z) dz = He_{k-2}(-beta) phi(-beta) = (-1)^{k-2} He_{k-2}(beta) phi(beta)!
    # Since (-1)^{k-2} == (-1)^k, exact!
    He_prev2 = np.ones_like(beta) # He_0
    He_prev1 = beta.copy()        # He_1
    sqrt_fact = 1.0
    for k in range(2, K + 1):
        sqrt_fact *= np.sqrt(k)
        if k == 2:
            He_cur = He_prev2
        elif k == 3:
            He_cur = He_prev1
        else:
            n = k - 3 # computing He_{n+1} = beta He_n - n He_{n-1}
            He_cur = beta * He_prev1 - n * He_prev2
            He_prev2, He_prev1 = He_prev1, He_cur
        out[k] = ((-1.0) ** k) * phi * He_cur / sqrt_fact
    return out

# Quick numerical verification of the closed-form Hermite identity!
test_b = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
ck = relu_hermite_coeffs(test_b, K=24)
exact_e2 = (1 + test_b**2) * norm.cdf(test_b) + test_b * norm.pdf(test_b)
approx_e2 = np.sum(ck**2, axis=0)
print("Verify ReLU Hermite Parseval max error (K=24):", np.max(np.abs(exact_e2 - approx_e2)))

# Also verify exact covariance vs 100-node quadrature for beta1=-0.3, beta2=0.5, rho=-0.7 and +0.8:
gz, gw = hermegauss(100); gw /= np.sqrt(2 * np.pi)
for r_test in [-0.7, 0.8]:
    c1_t = relu_hermite_coeffs(-0.3, K=24)
    c2_t = relu_hermite_coeffs(0.5, K=24)
    cov_herm = sum(c1_t[k] * c2_t[k] * (r_test**k) for k in range(1, 25))
    # Quadrature check
    a1 = np.maximum(0.0, -0.3 + gz)
    mc = 0.5 + r_test * gz
    sc = np.sqrt(1 - r_test**2)
    b_cond = sc * norm.pdf(mc / sc) + mc * norm.cdf(mc / sc)
    cov_quad = np.sum(gw * a1 * b_cond) - c1_t[0] * c2_t[0]
    print(f"  Verify bivariate ReLU cov (rho={r_test:+.1f}): herm={cov_herm:.8f}, quad={cov_quad:.8f}, diff={abs(cov_herm-cov_quad):.2e}")

# Now build full prior + camera + 960x960 exact PSD pipeline as a clean function of (L, rho_c, sigma_p)!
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

def build_prior_env(L_use=14.0, rho_c_use=0.92, sigma_p=0.25):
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

    shift_blocks = {}
    for dy_g in range(-4, 5):
        for dx_g in range(-2, 3):
            shift_blocks[(dy_g, dx_g)] = build_patch_cov(2 * dy_g, 2 * dx_g)

    var_ubar = sum(R_bb[(2*(ky1-ky2)) % N, (2*(kx1-kx2)) % N] / R_bb[0, 0]
                   for (ky1, kx1) in grid_pos for (ky2, kx2) in grid_pos)
    std_ubar = np.sqrt(var_ubar)
    r_xy_ubar = np.zeros((15, 45))
    cov_xp_ubar = np.zeros((15, 45))
    for p, (ky, kx) in enumerate(grid_pos):
        r_sum = np.zeros(45); c_sum = np.zeros(45)
        for (qy, qx) in grid_pos:
            dy = (2 * (ky - qy) + y_arr) % N
            dx = (2 * (kx - qx) + x_arr) % N
            r_sum += (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
            c_sum += C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
        r_xy_ubar[p] = r_sum / std_ubar
        cov_xp_ubar[p] = c_sum / std_ubar

    return dict(R_s=R_s, R_bp=R_bp, R_bb=R_bb, C_rgb=C_rgb, C_uu=C_uu, C_up=C_up,
                mu_u=mu_u, sigma_u=sigma_u, std_xu=std_xu, a_herm=a_herm,
                noise_var_y=noise_var_y, mu_y_vec=mu_y_vec, shift_blocks=shift_blocks,
                r_xy_ubar=r_xy_ubar, cov_xp_ubar=cov_xp_ubar, get_hermite=get_hermite)

def compute_exact_psd_960_hermite(env, W_cam, b_cam, K_relu=18):
    sb = env['shift_blocks']
    Z_ss = np.zeros((32, 15, 32, 15))
    Z_cc = np.zeros((32, 15, 32, 15))
    Z_sc = np.zeros((32, 15, 32, 15))
    Wss_d = {}; Wcc_d = {}; Wsc_d = {}
    for d, (Rpp, Ryy, Ryp) in sb.items():
        Wss_d[d] = W_src.T @ Rpp @ W_src
        Wcc_d[d] = W_cam.T @ Ryy @ W_cam
        Rpy = sb[(-d[0], -d[1])][2].T
        Wsc_d[d] = W_src.T @ Rpy @ W_cam
    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            d = (ky2 - ky1, kx2 - kx1)
            Z_ss[:, p1, :, p2] = Wss_d[d]
            Z_cc[:, p1, :, p2] = Wcc_d[d]
            Z_sc[:, p1, :, p2] = Wsc_d[d]
    Z_ss = Z_ss.reshape(480, 480); Z_cc = Z_cc.reshape(480, 480); Z_sc = Z_sc.reshape(480, 480)

    b_cam_eff = b_cam + W_cam.T @ env['mu_y_vec']
    v_src = (W_src.T @ env['cov_xp_ubar'].T).reshape(480)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1) # (480, T)

    V_cam_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        xy_m = env['a_herm'][c_arr, m][None, :] * (env['r_xy_ubar'] ** m)
        V_cam_m[m - 1] = (W_cam.T @ xy_m.T).reshape(480)
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + V_cam_m.T @ He_z1[1:] # (480, T)

    # Exact 960x960 conditional joint pre-activation covariance
    Z_ss_c = Z_ss - np.outer(v_src, v_src)
    Z_cc_c = Z_cc - V_cam_m.T @ V_cam_m
    Z_sc_c = Z_sc - np.outer(v_src, V_cam_m[0])
    J960 = np.block([[Z_ss_c, Z_sc_c], [Z_sc_c.T, Z_cc_c]])
    J960 = 0.5 * (J960 + J960.T)
    evals, evecs = np.linalg.eigh(J960)
    if evals[0] < 1e-10:
        evals = np.maximum(evals, 1e-10)
        J960 = (evecs * evals) @ evecs.T

    # Joint 960-dim standard deviations and correlation matrix R960!
    s960 = np.sqrt(np.diag(J960)) # (960,)
    R960 = J960 / np.outer(s960, s960)
    np.fill_diagonal(R960, 1.0)
    m960_t = np.vstack([m_src_t, m_cam_t]) # (960, T)
    beta960_t = m960_t / s960[:, None]     # (960, T)

    # Exact Hermite coefficients of ReLU for all (960, T) at once: shape (K+1, 960, T)
    C_k = relu_hermite_coeffs(beta960_t, K=K_relu) # (K+1, 960, T)
    # Conditional mean: mu_t[i, t] = s[i] * C_k[0, i, t]
    mu_t = s960[:, None] * C_k[0] # (960, T)
    mu960 = mu_t @ w1_gh          # (960,)
    # Law of total covariance:
    # Cov(A) = Cov_t(mu_t) + E_t[ Cov(A | U_bar = z1_t) ]
    # Part 1: between-z1 covariance (exact PSD!)
    dm = mu_t - mu960[:, None]
    Cov_between = (dm * w1_gh[None, :]) @ dm.T
    # Part 2: within-z1 covariance = sum_{k=1..K} E_t[ (s c_k)(s c_k)^T ] * (R960 ** k) + exact diagonal tail!
    # Notice E_t[(s c_k)(s c_k)^T] = (sc_k * w1) @ sc_k.T is PSD, and R960**k is PSD, so their Hadamard product is EXACTLY PSD!
    Cov_within = np.zeros((960, 960))
    Rk = R960.copy()
    for k in range(1, K_relu + 1):
        sc_k = s960[:, None] * C_k[k] # (960, T)
        Mk = (sc_k * w1_gh[None, :]) @ sc_k.T
        Cov_within += Mk * Rk
        if k < K_relu:
            Rk = Rk * R960
    # Add exact diagonal remainder for k > K_relu (guaranteed >= 0!)
    exact_var_t = (s960[:, None]**2) * ((1 + beta960_t**2) * norm.cdf(beta960_t) + beta960_t * norm.pdf(beta960_t) - C_k[0]**2)
    approx_var_t = (s960[:, None]**2) * np.sum(C_k[1:]**2, axis=0)
    diag_rem = np.maximum(0.0, (exact_var_t - approx_var_t) @ w1_gh)
    Cov_within[np.diag_indices(960)] += diag_rem

    S960 = Cov_between + Cov_within
    S960 = 0.5 * (S960 + S960.T)
    return mu960[:480], mu960[480:], S960[:480, :480], S960[480:, 480:], S960[:480, 480:]

# Build designs under main prior (L=14, rho_c=0.92, sigma_p=0.25)
env14 = build_prior_env(14.0, 0.92, 0.25)
R_pp0, R_yy0, R_yp0 = env14['shift_blocks'][(0, 0)]
W_meh = np.linalg.solve(R_yy0, R_yp0 @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ env14['mu_y_vec'])

# HalfSpace-Mehler
W_hs = np.zeros((45, 32)); b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp0 @ W_src), axis=0); stds_src = np.sqrt(vars_src)
center_u_cov = np.array([[env14['C_up'][c, c2] * env14['R_bp'][(-y2) % N, (-x2) % N] for (c2, y2, x2) in coords] for c in range(3)])
dy0 = (y_arr[:, None] - y_arr[None, :]) % N; dx0 = (x_arr[:, None] - x_arr[None, :]) % N
c1m = c_arr[:, None]; c2m = c_arr[None, :]
rho_u0 = (env14['C_uu'][c1m, c2m] * env14['R_bb'][dy0, dx0]) / (env14['std_xu'][c1m] * env14['std_xu'][c2m])
for i in range(32):
    w = W_src[:, i]; s_i = stds_src[i]; beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w
    mu_u_i = env14['mu_u'] + 0.25 * (cov_xu_zi / s_i) * mills
    sig_u_i = np.sqrt(np.maximum(1e-4, env14['sigma_u']**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i)))
    ah_i, nv_i = env14['get_hermite'](mu_u_i, sig_u_i)
    s_loc = ah_i[:, 1] / (4.0 * sig_u_i)
    Ryy_i = s_loc[c1m] * s_loc[c2m] * env14['C_uu'][c1m, c2m] * env14['R_bb'][dy0, dx0]
    for m in range(2, M_herm):
        Ryy_i += np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
    Ryy_i += np.diag(nv_i[c_arr])
    Ryp_i = s_loc[c1m] * env14['C_up'][c1m, c2m] * env14['R_bp'][dy0, dx0]
    w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - env14['mu_u']))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]

# Compute exact PSD 960x960 for Mehler and HalfSpace!
mu_s, mu_c_m, S_ss, S_cc_m, S_sc_m = compute_exact_psd_960_hermite(env14, W_meh, b_meh)
_, mu_c_h, _, S_cc_h, S_sc_h = compute_exact_psd_960_hermite(env14, W_hs, b_hs)

e_j_m = np.linalg.eigvalsh(np.block([[S_ss, S_sc_m], [S_sc_m.T, S_cc_m]]))[0]
e_j_h = np.linalg.eigvalsh(np.block([[S_ss, S_sc_h], [S_sc_h.T, S_cc_h]]))[0]
print(f"\nGUARANTEED PSD CHECK (elapsed {time.time()-t0:.2f}s): min eig S960(Mehler)={e_j_m:.3e}, S960(HalfSpace)={e_j_h:.3e}")

# Build cross-prior test environments (L=8, rho_c=0.86) and (L=22, rho_c=0.95)!
env8 = build_prior_env(8.0, 0.86, 0.25)
env22 = build_prior_env(22.0, 0.95, 0.25)
mu_s8, mu_c8, S_ss8, S_cc8, S_sc8 = compute_exact_psd_960_hermite(env8, W_hs, b_hs)
mu_s22, mu_c22, S_ss22, S_cc22, S_sc22 = compute_exact_psd_960_hermite(env22, W_hs, b_hs)

def rel_rmse_on_env(W2_new, b2_new, ms, mc, Sss, Scc, Ssc):
    var_s = np.sum((W2_src @ Sss) * W2_src, axis=1)
    dm = (W2_new @ mc + b2_new) - (W2_src @ ms + c2b)
    ve = var_s - 2.0 * np.sum((W2_src @ Ssc) * W2_new, axis=1) + np.sum((W2_new @ Scc) * W2_new, axis=1)
    return np.sqrt(np.sum(ve + dm**2) / np.sum(var_s))

print("\n=== EXACT PSD CONV2 COMPARISON + CROSS-PRIOR ROBUSTNESS (built on L=14, evaluated on L=14, L=8, L=22) ===")
idx_c = np.arange(32) * 15 + 7
C32_h = np.linalg.solve(S_cc_h[np.ix_(idx_c, idx_c)] + 0.002 * np.eye(32), S_sc_h[np.ix_(idx_c, idx_c)].T).T
d32_h = mu_s[idx_c] - C32_h @ mu_c_h[idx_c]
W2_c32_h = np.einsum('jiyx,ik->jkyx', c2w, C32_h).reshape(64, 480)
b2_c32_h = c2b + np.einsum('jiyx,i->j', c2w, d32_h)

cands = [
    ("0. HS + Unchanged conv2", W2_src, c2b),
    ("1. HS + Mean-only conv2_b", W2_src, c2b + W2_src @ (mu_s - mu_c_h)),
    ("2. HS + Pointwise 32x32 C_full", W2_c32_h, b2_c32_h),
]
for lam in [0.002, 0.01, 0.03, 0.10, 0.30]:
    W2_480 = np.linalg.solve(S_cc_h + lam * np.eye(480), S_sc_h.T @ W2_src.T + lam * W2_c32_h.T).T
    b2_480 = c2b + W2_src @ mu_s - W2_480 @ mu_c_h
    cands.append((f"3. HS + 480x480 (->C32, lam={lam})", W2_480, b2_480))
for lam in [0.01, 0.05]:
    W2_480_0 = np.linalg.solve(S_cc_h + lam * np.eye(480), S_sc_h.T @ W2_src.T).T
    b2_480_0 = c2b + W2_src @ mu_s - W2_480_0 @ mu_c_h
    cands.append((f"4. HS + 480x480 (->0,   lam={lam})", W2_480_0, b2_480_0))

var_z2_src = np.sum((W2_src @ S_ss) * W2_src, axis=1)
std_z2_src = np.sqrt(var_z2_src)
beta2_bn = c2b + W2_src @ mu_s

for name, W2n, b2n in cands:
    r14 = rel_rmse_on_env(W2n, b2n, mu_s, mu_c_h, S_ss, S_cc_h, S_sc_h)
    r8  = rel_rmse_on_env(W2n, b2n, mu_s8, mu_c8, S_ss8, S_cc8, S_sc8)
    r22 = rel_rmse_on_env(W2n, b2n, mu_s22, mu_c22, S_ss22, S_cc22, S_sc22)
    # Implied conv3_b shift on L=14
    std_e = np.sqrt(np.maximum(1e-10, np.sum((W2n @ S_cc_h) * W2n, axis=1)))
    b2_e = W2n @ mu_c_h + b2n
    mu_a2_s = std_z2_src * norm.pdf(beta2_bn / std_z2_src) + beta2_bn * norm.cdf(beta2_bn / std_z2_src)
    mu_a2_e = std_e * norm.pdf(b2_e / std_e) + b2_e * norm.cdf(b2_e / std_e)
    db3 = c3_dc @ (mu_a2_s - mu_a2_e)
    print(f"  {name:34s}: L14={r14:.4f} | L8={r8:.4f} | L22={r22:.4f} | ||W2||_rel={np.linalg.norm(W2n)/np.linalg.norm(W2_src):.3f} | ||db3||={np.linalg.norm(db3):.3f} (max={np.max(np.abs(db3)):.3f})")
