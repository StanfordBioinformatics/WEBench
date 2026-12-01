# WHY: Analytically compare conv1 filter designs (linear-gamma Wiener, Mehler-Wiener, half-space Mehler-Wiener, Bayes conv1_b shift) before and after 32x32 C_full folding into conv2, and compute the exact spatio-channel conv1 post-ReLU covariance for conv2 MSE and conv3_b shift analysis.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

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

w_dc = c1w.sum(axis=(2, 3)) # (32, 3)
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
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]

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

gh_z, gh_w = hermegauss(64)
gh_w = gh_w / np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21)
ne_w = ne_w / np.sqrt(2 * np.pi)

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
            coef_m = np.zeros(m + 1); coef_m[m] = 1.0
            He_m = hermeval(gh_z, coef_m) / np.sqrt(fact)
            a_h[c, m] = np.sum(gh_w * g_u * He_m)
    return a_h, nv

a_herm, noise_var_y = get_hermite(mu_u, sigma_u)

R_pp = np.zeros((45, 45))
R_yy = np.zeros((45, 45))
R_yy_lin = np.zeros((45, 45))
R_yp = np.zeros((45, 45))
mu_y_vec = np.zeros(45)
for a, (c1, y1, x1) in enumerate(coords):
    mu_y_vec[a] = a_herm[c1, 0]
    for b, (c2, y2, x2) in enumerate(coords):
        dy = (y1 - y2) % N
        dx = (x1 - x2) % N
        R_pp[a, b] = C_rgb[c1, c2] * R_s[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        cov_g = sum(a_herm[c1, m] * a_herm[c2, m] * (rho_u ** m) for m in range(1, M_herm))
        R_yy[a, b] = cov_g + (noise_var_y[c1] if a == b else 0.0)
        R_yy_lin[a, b] = a_herm[c1, 1] * a_herm[c2, 1] * rho_u + (noise_var_y[c1] if a == b else 0.0)
        R_yp[a, b] = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]

W_src = c1w.reshape(32, 45).T # (45, 32)
# 1. Color-only + linear gamma (at global a1/std_xu)
eff_slope_y_over_u = a_herm[:, 1] / std_xu # dy_x / du_x
inv_color_gamma = np.diag(1.0 / eff_slope_y_over_u) @ A_inv # wait: x_p = A_inv x_u = A_inv diag(1/s) (x_y - mu_y)
# So w_cam[d] = sum_c w[c] * (A_inv @ diag(1/s))[c, d]
M_col = A_inv @ np.diag(1.0 / eff_slope_y_over_u)
W_col = np.einsum('kcij,cd->kdij', c1w, M_col).reshape(32, 45).T
b_col = c1b + (w_dc @ mu_x) - (W_col.T @ mu_y_vec)

# 2. Linear-gamma Wiener (uses R_yy_lin instead of full R_yy, so does NOT shrink DC color against a2!)
W_lin = np.linalg.solve(R_yy_lin, R_yp @ W_src)
b_lin = c1b + (w_dc @ mu_x) - (W_lin.T @ mu_y_vec)

# 3. Full Mehler-Wiener (uses full R_yy including a2, a3, ...)
W_meh = np.linalg.solve(R_yy, R_yp @ W_src)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ mu_y_vec)

# 4. Per-channel Half-Space Mehler-Wiener!
# For each channel i, compute conditional (mu_u_i, sigma_u_i) on {Z_src_i > 0}, get local a_herm_i,
# build local R_yy_i, R_yp_i, mu_y_i, and solve W_hs[:, i] and b_hs[i]!
W_hs = np.zeros((45, 32))
b_hs = np.zeros(32)
vars_src = np.sum(W_src * (R_pp @ W_src), axis=0)
stds_src = np.sqrt(vars_src)
center_u_cov = np.zeros((3, 45))
for c in range(3):
    for b, (c2, y2, x2) in enumerate(coords):
        center_u_cov[c, b] = C_up[c, c2] * R_bp[(-y2) % N, (-x2) % N]

for i in range(32):
    w = W_src[:, i]
    s_i = stds_src[i]
    beta_i = beta1_bn[i] / s_i
    mills = norm.pdf(beta_i) / max(norm.cdf(beta_i), 1e-12)
    cov_xu_zi = center_u_cov @ w # (3,)
    mu_u_i = mu_u + 0.25 * (cov_xu_zi / s_i) * mills
    var_u_i = np.maximum(1e-4, sigma_u**2 - (0.25 * cov_xu_zi / s_i)**2 * mills * (mills + beta_i))
    sig_u_i = np.sqrt(var_u_i)
    ah_i, nv_i = get_hermite(mu_u_i, sig_u_i)
    # Build local R_yy_i, R_yp_i around (mu_u_i, sig_u_i) (preserving correlation structure)
    Ryy_i = np.zeros((45, 45))
    Ryp_i = np.zeros((45, 45))
    muy_i = np.zeros(45)
    sxu_i = 4.0 * sig_u_i
    # Local scaling of C_uu, C_up matches sig_u_i / sigma_u
    sc = sig_u_i / sigma_u
    for a, (c1, y1, x1) in enumerate(coords):
        muy_i[a] = ah_i[c1, 0]
        for b, (c2, y2, x2) in enumerate(coords):
            dy = (y1 - y2) % N
            dx = (x1 - x2) % N
            rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
            cov_g = sum(ah_i[c1, m] * ah_i[c2, m] * (rho_u ** m) for m in range(1, M_herm))
            Ryy_i[a, b] = cov_g + (nv_i[c1] if a == b else 0.0)
            # Notice d(g_{c1})/d(x_{u,c1}) = ah_i[c1, 1] / sxu_i[c1]
            Ryp_i[a, b] = (ah_i[c1, 1] / sxu_i[c1]) * C_up[c1, c2] * R_bp[dy, dx] * (sc[c1] ** 2)
    # Wait: check exact scaling! On conditional dist, Cov(x_u, x_p) is reduced by conditional variance factor;
    # simpler & exact: we want the optimal linear filter for the GLOBAL x_p given local gamma slope ah_i[:,1]/sxu_i!
    # So use global C_uu, C_up with local gamma Hermite curve ah_i (rescaled so slope is ah_i[c,1]/sxu_i[c]):
    # Actually let's use exact local slope s_loc[c] = ah_i[c,1]/sxu_i[c] AND local intercept ah_i[c,0] at mu_u_i[c]!
    # Specifically, at mean mu_u_i: E[x_u - mu_xu] = 4*(mu_u_i - mu_u), and at that operating point:
    # x_y_c ~ ah_i[c,0] + s_loc[c] * (x_u_c - 4*(mu_u_i[c] - 0.5))
    # Let's solve with GLOBAL R_bb/C_uu using local slope s_loc and local residual variance!
    s_loc = ah_i[:, 1] / sxu_i
    nl_var_loc = np.array([sum(ah_i[c, m]**2 for m in range(2, M_herm)) for c in range(3)])
    for a, (c1, y1, x1) in enumerate(coords):
        for b, (c2, y2, x2) in enumerate(coords):
            dy = (y1 - y2) % N
            dx = (x1 - x2) % N
            rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
            cov_g = (s_loc[c1] * s_loc[c2] * C_uu[c1, c2] * R_bb[dy, dx] +
                     sum(ah_i[c1, m] * ah_i[c2, m] * (rho_u ** m) for m in range(2, M_herm)))
            Ryy_i[a, b] = cov_g + (nv_i[c1] if a == b else 0.0)
            Ryp_i[a, b] = s_loc[c1] * C_up[c1, c2] * R_bp[dy, dx]
    w_i_hs = np.linalg.solve(Ryy_i, Ryp_i @ w)
    W_hs[:, i] = w_i_hs
    # Bias: at u = mu_u_i, E[x_p | u = mu_u_i] -> x_p_cond = mu_x + 4 * A_inv @ (mu_u_i - mu_u)
    # Wait: w_i^T x_p_cond + b_i = w_i_hs^T muy_i + b_hs[i]
    dx_p_i = 4.0 * (A_inv @ (mu_u_i - mu_u))
    b_hs[i] = c1b[i] + w_dc[i] @ (mu_x + dx_p_i) - w_i_hs @ muy_i

# Now evaluate ALL 4 conv1 designs under the EXACT SAME U_1-conditioned analytical post-ReLU evaluator!
z1, w1_gh = hermegauss(31); w1_gh /= np.sqrt(2 * np.pi)
z2, w2_gh = hermegauss(31); w2_gh /= np.sqrt(2 * np.pi)
He_z1 = np.zeros((M_herm, len(z1)))
fact = 1.0
for m in range(M_herm):
    if m > 0: fact *= m
    cm = np.zeros(m + 1); cm[m] = 1.0
    He_z1[m] = hermeval(z1, cm) / np.sqrt(fact)

rho_a_u1 = np.array([(C_uu[c1, 1] * R_bb[y1 % N, x1 % N]) / (std_xu[c1] * std_xu[1]) for (c1, y1, x1) in coords])
cov_xp_u1 = np.array([C_up[1, c2] * R_bp[y2 % N, x2 % N] / std_xu[1] for (c2, y2, x2) in coords])
cov_zsrc_u1 = W_src.T @ cov_xp_u1
Cov_zsrc = W_src.T @ R_pp @ W_src
Cov_zsrc_cond = Cov_zsrc - np.outer(cov_zsrc_u1, cov_zsrc_u1)
mean_zsrc_t = beta1_bn[:, None] + np.outer(cov_zsrc_u1, z1)

mean_xy_cond = np.zeros((45, len(z1)))
cov_xy_from_u1 = np.zeros((45, 45))
for m in range(1, M_herm):
    v_m = np.array([a_herm[coords[a][0], m] * (rho_a_u1[a] ** m) for a in range(45)])
    mean_xy_cond += np.outer(v_m, He_z1[m])
    cov_xy_from_u1 += np.outer(v_m, v_m)
R_yy_cond = R_yy - cov_xy_from_u1
v_1 = np.array([a_herm[coords[a][0], 1] * rho_a_u1[a] for a in range(45)])
R_yp_cond = R_yp - np.outer(v_1, cov_xp_u1)

def eval_conv1_design(name, W_cam, b_cam):
    # Note: E[Z_cam | U_1 = z1] = b_cam + W_cam^T (mu_y_vec + mean_xy_cond)
    mean_zcam_t = (b_cam + W_cam.T @ mu_y_vec)[:, None] + W_cam.T @ mean_xy_cond
    Cov_zcam_cond = W_cam.T @ R_yy_cond @ W_cam
    Cov_zcam_zsrc_cond = W_cam.T @ R_yp_cond @ W_src

    s1 = np.sqrt(np.maximum(1e-12, np.diag(Cov_zsrc_cond)))
    s2 = np.sqrt(np.maximum(1e-12, np.diag(Cov_zcam_cond)))
    mu1 = (s1[:, None] * norm.pdf(mean_zsrc_t / s1[:, None]) + mean_zsrc_t * norm.cdf(mean_zsrc_t / s1[:, None])) @ w1_gh
    mu2 = (s2[:, None] * norm.pdf(mean_zcam_t / s2[:, None]) + mean_zcam_t * norm.cdf(mean_zcam_t / s2[:, None])) @ w1_gh

    def sec_m(mA, sA, mB, sB, CAB, sym=False):
        M = np.zeros((32, 32))
        for i in range(32):
            a_tu = np.maximum(0.0, mA[i, :, None] + sA[i] * z2[None, :])
            a_tu_w = a_tu * (w1_gh[:, None] * w2_gh[None, :])
            for j in range(i if sym else 0, 32):
                rho = np.clip(CAB[i, j] / (sA[i] * sB[j]), -1.0, 1.0)
                rem = np.sqrt(max(0.0, 1.0 - rho**2))
                mc = mB[j, :, None] + sB[j] * rho * z2[None, :]
                if rem < 1e-8:
                    bc = np.maximum(0.0, mc)
                else:
                    sc_ = sB[j] * rem
                    bc = sc_ * norm.pdf(mc / sc_) + mc * norm.cdf(mc / sc_)
                v = np.sum(a_tu_w * bc)
                M[i, j] = v
                if sym: M[j, i] = v
        return M

    E11 = sec_m(mean_zsrc_t, s1, mean_zsrc_t, s1, Cov_zsrc_cond, sym=True)
    E22 = sec_m(mean_zcam_t, s2, mean_zcam_t, s2, Cov_zcam_cond, sym=True)
    E12 = sec_m(mean_zsrc_t, s1, mean_zcam_t, s2, Cov_zcam_zsrc_cond.T, sym=False)
    C11 = E11 - np.outer(mu1, mu1)
    C22 = E22 - np.outer(mu2, mu2)
    C12 = E12 - np.outer(mu1, mu2)
    var_ch = np.diag(C11)
    # Raw (C=I, d=0)
    mse_raw = np.diag(C11 + C22 - C12 - C12.T) + (mu2 - mu1)**2
    # Mean-only (C=I, d=mu1-mu2)
    mse_mean = np.diag(C11 + C22 - C12 - C12.T)
    # Diagonal C
    cd = np.diag(C12) / np.diag(C22)
    mse_diag = var_ch - (np.diag(C12)**2) / np.diag(C22)
    # Full C (lam=0.002)
    Cf = np.linalg.solve(C22 + 0.002 * np.eye(32), C12.T).T
    df = mu1 - Cf @ mu2
    Err_f = Cf @ C22 @ Cf.T - Cf @ C12.T - C12 @ Cf.T + C11
    mse_full = np.diag(Err_f)
    print(f"{name:22s}: raw={np.sqrt(mse_raw.sum()/var_ch.sum()):.4f} | mean={np.sqrt(mse_mean.sum()/var_ch.sum()):.4f} | "
          f"diag={np.sqrt(mse_diag.sum()/var_ch.sum()):.4f} | C_full={np.sqrt(mse_full.sum()/var_ch.sum()):.4f} "
          f"(ch1:{np.sqrt(mse_full[1]/var_ch[1]):.3f}, ch31:{np.sqrt(mse_full[31]/var_ch[31]):.3f}, ||C-I||={np.linalg.norm(Cf-np.eye(32)):.2f})")
    return Cf, df, C11, C22, C12, Err_f

print("=== COMPARISON OF 4 CONV1 DESIGNS (BEFORE & AFTER C_full) ===")
eval_conv1_design("1. ColorOnly", W_col, b_col)
Cf_lin, df_lin, C11, C22_lin, C12_lin, Err_lin = eval_conv1_design("2. LinearGamma-Wiener", W_lin, b_lin)
Cf_meh, df_meh, _, C22_meh, C12_meh, Err_meh = eval_conv1_design("3. Mehler-Wiener", W_meh, b_meh)
Cf_hs, df_hs, _, C22_hs, C12_hs, Err_hs = eval_conv1_design("4. HalfSpace-Mehler", W_hs, b_hs)

# Also test Bayes-optimal conv1_b shift (delta_i) + C_full on Mehler-Wiener and HalfSpace-Mehler!
# Compute delta_i from conditional error std s_err_i:
vars_est = np.sum(W_meh * (R_yp @ W_src), axis=0)
rhos_m = np.sqrt(np.clip(vars_est / vars_src, 0, 1))
# Simple analytical shift: match zero-crossing / mean -> shift b_meh by +0.5 * s_err / sqrt(2*pi) or exact 1D Bayes delta
from scipy.optimize import minimize_scalar
deltas_m = np.zeros(32)
for i in range(32):
    s_src = stds_src[i]
    s_est = rhos_m[i] * s_src
    s_err = np.sqrt(max(1e-12, 1.0 - rhos_m[i]**2)) * s_src
    b_i = beta1_bn[i]
    u_pts = b_i + s_est * gh_z
    g_pts = s_err * norm.pdf(u_pts / s_err) + u_pts * norm.cdf(u_pts / s_err)
    def f_d(d):
        r = np.maximum(0.0, u_pts + d)
        X = np.column_stack([r, np.ones_like(r)])
        coef, _, _, _ = np.linalg.lstsq(X * np.sqrt(gh_w)[:, None], g_pts * np.sqrt(gh_w), rcond=None)
        return np.sum(gh_w * (X @ coef - g_pts)**2)
    deltas_m[i] = minimize_scalar(f_d, bounds=(-0.5, 1.0), method='bounded').x

eval_conv1_design("5. Mehler+delta_b1", W_meh, b_meh + deltas_m)
eval_conv1_design("6. HalfSpace+delta_b1", W_hs, b_hs + deltas_m)
