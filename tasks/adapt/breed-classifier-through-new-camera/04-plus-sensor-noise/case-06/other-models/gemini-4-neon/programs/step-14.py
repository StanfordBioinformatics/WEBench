# WHY: Compute a mathematically guaranteed-PSD 960x960 joint spatio-channel post-ReLU covariance matrix by conditioning all 15 positions of conv2's 5x3 patch on a single consistent patch-mean Green variable, then evaluate 32x32 C_full vs 480x480 spatio-channel conv2 Wiener adaptation and the implied conv3_b shift.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

t0 = time.time()
c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
c3w = W['conv3_w']  # (96, 64, 3, 3)
c3b = W['conv3_b']  # (96,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x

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

L_use = 14.0
rho_c_use = 0.92
sigma_p = 0.25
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

gh_z, gh_w = hermegauss(64); gh_w /= np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21); ne_w /= np.sqrt(2 * np.pi)
M_herm = 8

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
        fact = 1.0
        for m in range(M_herm):
            if m > 0: fact *= m
            cm = np.zeros(m + 1); cm[m] = 1.0
            a_h[c, m] = np.sum(gh_w * g_u * (hermeval(gh_z, cm) / np.sqrt(fact)))
    return a_h, nv

a_herm, noise_var_y = get_hermite(mu_u, sigma_u)

coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])
mu_y_vec = a_herm[c_arr, 0]

def build_patch_cov(shift_y, shift_x):
    dy = (y_arr[:, None] - y_arr[None, :] - shift_y) % N
    dx = (x_arr[:, None] - x_arr[None, :] - shift_x) % N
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

R_pp0, R_yy0, R_yp0 = build_patch_cov(0, 0)
W_src = c1w.reshape(32, 45).T # (45, 32)
W_meh = np.linalg.solve(R_yy0, R_yp0 @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ mu_y_vec)

# HalfSpace-Mehler
W_hs = np.zeros((45, 32))
b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp0 @ W_src), axis=0)
stds_src = np.sqrt(vars_src)
center_u_cov = np.array([[C_up[c, c2] * R_bp[(-y2) % N, (-x2) % N] for (c2, y2, x2) in coords] for c in range(3)])
for i in range(32):
    w = W_src[:, i]; s_i = stds_src[i]; beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w
    mu_u_i = mu_u + 0.25 * (cov_xu_zi / s_i) * mills
    sig_u_i = np.sqrt(np.maximum(1e-4, sigma_u**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i)))
    ah_i, nv_i = get_hermite(mu_u_i, sig_u_i)
    s_loc = ah_i[:, 1] / (4.0 * sig_u_i)
    dy0 = (y_arr[:, None] - y_arr[None, :]) % N
    dx0 = (x_arr[:, None] - x_arr[None, :]) % N
    c1 = c_arr[:, None]; c2 = c_arr[None, :]
    rho_u0 = (C_uu[c1, c2] * R_bb[dy0, dx0]) / (std_xu[c1] * std_xu[c2])
    Ryy_i = s_loc[c1] * s_loc[c2] * C_uu[c1, c2] * R_bb[dy0, dx0]
    for m in range(2, M_herm):
        Ryy_i += np.outer(ah_i[c_arr, m], ah_i[c_arr, m]) * (rho_u0 ** m)
    Ryy_i += np.diag(nv_i[c_arr])
    Ryp_i = s_loc[c1] * C_up[c1, c2] * R_bp[dy0, dx0]
    w_i = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - mu_u))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i @ ah_i[c_arr, 0]

# Build the SINGLE consistent joint 960x960 Gaussian pre-activation covariance conditioned on
# ONE SINGLE patch-average Green variable U_bar = sum_{p=0..14} U_1(2*ky, 2*kx) / std_bar!
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]
# Variance of sum_{p} U_1(2*ky, 2*kx):
var_ubar = sum(R_bb[(2*(ky1-ky2)) % N, (2*(kx1-kx2)) % N] / R_bb[0, 0]
               for (ky1, kx1) in grid_pos for (ky2, kx2) in grid_pos)
std_ubar = np.sqrt(var_ubar)

# Precompute correlation of EVERY (pos p, pixel a) in the 5x3 grid of 3x5 patches with U_bar!
# Note: actually build the exact full (15*45 = 675)-dim patch matrices? Wait: 32*15 = 480 is ALREADY smaller than 675!
# We can build the EXACT 480x480 Z_src and 480x480 Z_cam covariance matrices directly!
# First precompute the 45 relative-shift (45x45) blocks Rpp_d, Ryy_d, Ryp_d!
shift_blocks = {}
for dy_g in range(-4, 5):
    for dx_g in range(-2, 3):
        shift_blocks[(dy_g, dx_g)] = build_patch_cov(2 * dy_g, 2 * dx_g)

# Precompute correlations with U_bar for each of the 15 positions p=(ky, kx):
r_xy_ubar = np.zeros((15, 45))
cov_xp_ubar = np.zeros((15, 45))
for p, (ky, kx) in enumerate(grid_pos):
    # pixel a at patch p is at (2*ky + y_arr[a], 2*kx + x_arr[a])
    # corr with U_bar = (1/std_ubar) * sum_{(qy, qx)} corr(U_a(p), U_1(q))
    r_sum = np.zeros(45)
    c_sum = np.zeros(45)
    for (qy, qx) in grid_pos:
        dy = (2 * (ky - qy) + y_arr) % N
        dx = (2 * (kx - qx) + x_arr) % N
        r_sum += (C_uu[c_arr, 1] * R_bb[dy, dx]) / (std_xu[c_arr] * std_xu[1])
        c_sum += C_up[1, c_arr] * R_bp[dy, dx] / std_xu[1]
    r_xy_ubar[p] = r_sum / std_ubar
    cov_xp_ubar[p] = c_sum / std_ubar

z1, w1_gh = hermegauss(17); w1_gh /= np.sqrt(2 * np.pi)
z2, w2_gh = hermegauss(17); w2_gh /= np.sqrt(2 * np.pi)
He_z1 = np.zeros((M_herm, len(z1)))
fact = 1.0
for m in range(M_herm):
    if m > 0: fact *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(fact)

def compute_exact_psd_480(W_cam, b_cam):
    # Assemble EXACT 480x480 Z_src, Z_cam, Z_src_cam unconditional covariances
    # Index order: (ch in 0..31, pos in 0..14) -> flat idx = ch*15 + pos (matches c2w (64,32,5,3)!)
    Z_ss = np.zeros((32, 15, 32, 15))
    Z_cc = np.zeros((32, 15, 32, 15))
    Z_sc = np.zeros((32, 15, 32, 15))

    # Precompute W^T block W for all 45 relative shifts!
    Wss_d = {}; Wcc_d = {}; Wsc_d = {}
    for d, (Rpp, Ryy, Ryp) in shift_blocks.items():
        Wss_d[d] = W_src.T @ Rpp @ W_src
        Wcc_d[d] = W_cam.T @ Ryy @ W_cam
        # Rpy(d) = Ryp(-d)^T
        Rpy = shift_blocks[(-d[0], -d[1])][2].T
        Wsc_d[d] = W_src.T @ Rpy @ W_cam

    for p1, (ky1, kx1) in enumerate(grid_pos):
        for p2, (ky2, kx2) in enumerate(grid_pos):
            d = (ky2 - ky1, kx2 - kx1)
            Z_ss[:, p1, :, p2] = Wss_d[d]
            Z_cc[:, p1, :, p2] = Wcc_d[d]
            Z_sc[:, p1, :, p2] = Wsc_d[d]

    Z_ss = Z_ss.reshape(480, 480)
    Z_cc = Z_cc.reshape(480, 480)
    Z_sc = Z_sc.reshape(480, 480)

    # Now compute conditional means given U_bar = z1 (480, T) and exact U_bar-explained covariances (480, 480)!
    b_cam_eff = b_cam + W_cam.T @ mu_y_vec
    # For Z_src: v_src[ch, p] = W_src[:, ch] . cov_xp_ubar[p]
    v_src = (W_src.T @ cov_xp_ubar.T).reshape(480) # (32, 15) -> (480,)
    m_src_t = np.repeat(beta1_bn, 15)[:, None] + np.outer(v_src, z1) # (480, T)

    # For Z_cam: sum_{m=1..M_herm-1} v_cam_m * He_m(z1)
    V_cam_m = np.zeros((M_herm - 1, 480))
    for m in range(1, M_herm):
        # at pos p, vec is a_herm[c_arr, m] * r_xy_ubar[p]^m -> shape (15, 45)
        xy_m = a_herm[c_arr, m][None, :] * (r_xy_ubar ** m) # (15, 45)
        V_cam_m[m - 1] = (W_cam.T @ xy_m.T).reshape(480) # (32, 15) -> (480,)
    m_cam_t = np.repeat(b_cam_eff, 15)[:, None] + V_cam_m.T @ He_z1[1:] # (480, T)

    # Conditional residual covariances (960x960 joint!)
    Z_ss_c = Z_ss - np.outer(v_src, v_src)
    Z_cc_c = Z_cc - V_cam_m.T @ V_cam_m
    Z_sc_c = Z_sc - np.outer(v_src, V_cam_m[0])

    # Project 960x960 conditional joint covariance onto PSD cone (tiny numerical clipping if any from truncated Mehler m>=8)
    J960 = np.block([[Z_ss_c, Z_sc_c], [Z_sc_c.T, Z_cc_c]])
    J960 = 0.5 * (J960 + J960.T)
    evals, evecs = np.linalg.eigh(J960)
    min_eig_raw = evals[0]
    if evals[0] < 1e-8:
        evals = np.maximum(evals, 1e-8)
        J960 = (evecs * evals) @ evecs.T
    Z_ss_c = J960[:480, :480]
    Z_sc_c = J960[:480, 480:]
    Z_cc_c = J960[480:, 480:]

    # Now compute EXACT post-ReLU means and 480x480 covariances by vectorized Gauss-Hermite!
    s_s = np.sqrt(np.diag(Z_ss_c)) # (480,)
    s_c = np.sqrt(np.diag(Z_cc_c)) # (480,)
    mu_s = (s_s[:, None] * norm.pdf(m_src_t / s_s[:, None]) + m_src_t * norm.cdf(m_src_t / s_s[:, None])) @ w1_gh
    mu_c = (s_c[:, None] * norm.pdf(m_cam_t / s_c[:, None]) + m_cam_t * norm.cdf(m_cam_t / s_c[:, None])) @ w1_gh

    # Vectorized exact bivariate normal ReLU second moment over 480x480!
    # Wait: 480 x 480 x 17 x 17 = 66M floats (500 MB) -> do in chunks of 32 rows (fast & ~30 MB)!
    def exact_480_sec(mA, sA, mB, sB, CAB, sym=False):
        M = np.zeros((480, 480))
        rho_all = np.clip(CAB / np.outer(sA, sB), -0.999999, 0.999999)
        rem_all = np.sqrt(1.0 - rho_all**2)
        # Precompute aA_w for all 480: (480, T, U) -> 480*17*17 = 138k floats (~1 MB!)
        aA_w = np.maximum(0.0, mA[:, :, None] + sA[:, None, None] * z2[None, None, :]) * (w1_gh[None, :, None] * w2_gh[None, None, :])
        # Loop over j in 0..479, vectorized over i (0..479 or j..479)!
        for j in range(480):
            i0 = j if sym else 0
            # mc[i, t, u] = mB[j, t] + sB[j] * rho[i, j] * z2[u]
            r_col = rho_all[i0:, j] # (K,)
            sc_col = (sB[j] * rem_all[i0:, j])[:, None, None] # (K, 1, 1)
            mc = mB[j, None, :, None] + (sB[j] * r_col)[:, None, None] * z2[None, None, :] # (K, T, U)
            inv_sc = mc / sc_col
            bc = sc_col * norm.pdf(inv_sc) + mc * norm.cdf(inv_sc)
            vals = np.sum(aA_w[i0:] * bc, axis=(1, 2))
            M[i0:, j] = vals
            if sym:
                M[j, i0:] = vals
        return M

    E_ss = exact_480_sec(m_src_t, s_s, m_src_t, s_s, Z_ss_c, sym=True)
    E_cc = exact_480_sec(m_cam_t, s_c, m_cam_t, s_c, Z_cc_c, sym=True)
    E_sc = exact_480_sec(m_src_t, s_s, m_cam_t, s_c, Z_sc_c, sym=False)
    S_ss = E_ss - np.outer(mu_s, mu_s)
    S_cc = E_cc - np.outer(mu_c, mu_c)
    S_sc = E_sc - np.outer(mu_s, mu_c)
    return mu_s, mu_c, S_ss, S_cc, S_sc, min_eig_raw

W2_src = c2w.reshape(64, 480)
c3_dc = c3w.sum(axis=(2, 3)) # (96, 64)

for label, Wc, bc in [("Mehler-Wiener", W_meh, b_meh), ("HalfSpace-Mehler", W_hs, b_hs)]:
    mu_s, mu_c, S_ss, S_cc, S_sc, min_raw = compute_exact_psd_480(Wc, bc)
    e_ss = np.linalg.eigvalsh(S_ss)[0]
    e_cc = np.linalg.eigvalsh(S_cc)[0]
    e_joint = np.linalg.eigvalsh(np.block([[S_ss, S_sc], [S_sc.T, S_cc]]))[0]
    print(f"\n=== EXACT PSD 480x480 CONV2 FOR {label} (elapsed {time.time()-t0:.1f}s) ===")
    print(f"min eigs: J960_raw={min_raw:.6f}, S_ss={e_ss:.6f}, S_cc={e_cc:.6f}, S_joint={e_joint:.6f}")

    var_z2_src = np.sum((W2_src @ S_ss) * W2_src, axis=1)
    std_z2_src = np.sqrt(var_z2_src)
    beta2_bn = c2b + W2_src @ mu_s

    # Extract center (pos 7) 32x32 pointwise C32
    idx_c = np.arange(32) * 15 + 7
    C00_cc = S_cc[np.ix_(idx_c, idx_c)]
    C00_sc = S_sc[np.ix_(idx_c, idx_c)]
    C32 = np.linalg.solve(C00_cc + 0.002 * np.eye(32), C00_sc.T).T
    d32 = mu_s[idx_c] - C32 @ mu_c[idx_c]
    W2_c32 = np.einsum('jiyx,ik->jkyx', c2w, C32).reshape(64, 480)
    b2_c32 = c2b + np.einsum('jiyx,i->j', c2w, d32)

    def eval_W2(name, W2_new, b2_new):
        d_mean = (W2_new @ mu_c + b2_new) - (W2_src @ mu_s + c2b)
        var_err = (var_z2_src
                   - 2.0 * np.sum((W2_src @ S_sc) * W2_new, axis=1)
                   + np.sum((W2_new @ S_cc) * W2_new, axis=1))
        mse = var_err + d_mean**2
        rel = np.sqrt(max(0.0, mse.sum()) / var_z2_src.sum())
        var_est = np.sum((W2_new @ S_cc) * W2_new, axis=1)
        std_est = np.sqrt(np.maximum(1e-10, var_est))
        b2_est = W2_new @ mu_c + b2_new
        mu_a2_src = std_z2_src * norm.pdf(beta2_bn / std_z2_src) + beta2_bn * norm.cdf(beta2_bn / std_z2_src)
        mu_a2_est = std_est * norm.pdf(b2_est / std_est) + b2_est * norm.cdf(b2_est / std_est)
        db3 = c3_dc @ (mu_a2_src - mu_a2_est)
        print(f"  {name:34s}: conv2 relRMSE={rel:.4f}, ||W2||_rel={np.linalg.norm(W2_new)/np.linalg.norm(W2_src):.3f}, "
              f"||dW2||/||W2||={np.linalg.norm(W2_new-W2_src)/np.linalg.norm(W2_src):.3f}, ||db3||={np.linalg.norm(db3):.3f} (max={np.max(np.abs(db3)):.3f})")

    eval_W2("0. Unchanged conv2", W2_src, c2b)
    eval_W2("1. Mean-only conv2_b", W2_src, c2b + W2_src @ (mu_s - mu_c))
    eval_W2("2. Pointwise 32x32 C_full", W2_c32, b2_c32)
    for lam in [0.002, 0.01, 0.03, 0.10]:
        W2_480 = np.linalg.solve(S_cc + lam * np.eye(480), S_sc.T @ W2_src.T + lam * W2_c32.T).T
        b2_480 = c2b + W2_src @ mu_s - W2_480 @ mu_c
        eval_W2(f"3. 480x480 Wiener (->C32, lam={lam})", W2_480, b2_480)
