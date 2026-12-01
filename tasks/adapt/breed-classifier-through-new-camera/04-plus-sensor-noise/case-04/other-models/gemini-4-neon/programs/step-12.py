# WHY: Build the exact Beta-copula Mehler covariance model for the camera and analytically evaluate conv1 and conv2 adaptation mechanisms (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

# 1. Weight-inferred natural-image prior (mu_p from conv1_b, shape from conv1_w, scale from conv2_b)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    return np.var(b2 + w2_dc @ mu_a1)

mult_opt = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real

# 2. Exact Beta-copula Hermite expansions for p (on [0,1]) and y (from u on [u_min, u_max])
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
# Cross-correlation between p_c1 and u_c2 at spatial lag 0 (before R_pb / sqrt(R_b[0,0])):
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))

row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

# Quantile transform Phi(zu) clamped safely away from 0 and 1
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1))  # Hermite coeffs of x_p = (p - 0.5)/0.25 under Beta[0,1]
coeff_y = np.zeros((3, N_herm + 1))  # Hermite coeffs of bar_xy = E_e[x_y | z_u] under Beta[u_min, u_max]
noise_var_xy = np.zeros(3)
var_xy_tot = np.zeros(3)

for c in range(3):
    # Beta for p on [0, 1]
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    a_p, b_p = mu_p[c] * ab_p, (1 - mu_p[c]) * ab_p
    p_pts = beta_dist.ppf(Phi_zu, a_p, b_p)
    xp_pts = (p_pts - 0.5) / 0.25
    for n in range(N_herm + 1):
        coeff_p[c, n] = wu @ (xp_pts * psi[n])

    # Beta for u on [u_min[c], u_max[c]]
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    a_u, b_u = m_rel * ab_u, (1 - m_rel) * ab_u
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, a_u, b_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    var_xy_tot[c] = (wu @ bar_xy2) - (wu @ bar_xy)**2
    for n in range(N_herm + 1):
        coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
print("=== BETA-COPULA HERMITE EXPANSION ===")
for c, nm in enumerate(['R', 'G', 'B']):
    print(f"  {nm}: mean_xp={coeff_p[c,0]:+.4f} (target {mu_xp[c]:+.4f}), c1_p={coeff_p[c,1]:.4f}, c2_p={coeff_p[c,2]:+.4f}, c3_p={coeff_p[c,3]:+.4f}")
    print(f"     mean_xy={coeff_y[c,0]:+.4f}, c1_y={coeff_y[c,1]:.4f}, c2_y={coeff_y[c,2]:+.4f}, c3_y={coeff_y[c,3]:+.4f}, noise_var={noise_var_xy[c]:.5f}")

# Helper to compute exact 45x45 covariances at spatial shift (sh, sw)
def get_covs_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    Spp = np.zeros((45, 45))
    Spy = np.zeros((45, 45))
    Syy = np.zeros((45, 45))
    rp, rpu, ru = rho_pp.copy(), rho_pu.copy(), rho_uu.copy()
    for n in range(1, N_herm + 1):
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * rp
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * rpu
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * ru
        rp *= rho_pp; rpu *= rho_pu; ru *= rho_uu
    # Add sensor noise when pixel (c, h1+sh, w1+sw) == (c, h2, w2)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
tot_sig1 = np.sum((W1m @ Spp0) * W1m)

# 3. Optimal 3x5 Beta-copula Wiener conv1!
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
# Mean-preserving bias: E[W1' P_y + b1'] = E[W1 P_p + b1] = beta1
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

var_z1_true = np.sum((W1m @ Spp0) * W1m, axis=1)
var_z1_hat = np.sum((W1_wien @ Syy0) * W1_wien, axis=1)
cov_z1 = np.sum((W1_wien @ Spy0.T) * W1m, axis=1)
r2_z1 = (cov_z1**2) / (var_z1_true * var_z1_hat)
mse_z1 = var_z1_true - 2 * cov_z1 + var_z1_hat
print(f"\n=== CONV1 BETA-COPULA 3x5 WIENER PERFORMANCE ===")
print(f"Total rel_MSE = {mse_z1.sum()/tot_sig1:.4f} (R^2 = {1 - mse_z1.sum()/tot_sig1:.4f})")
print(f"Mean channel corr = {np.sqrt(r2_z1).mean():.4f} (min={np.sqrt(r2_z1).min():.4f}, median={np.sqrt(r2_z1).median() if hasattr(r2_z1,'median') else np.median(np.sqrt(r2_z1)):.4f})")
print(f"Mean std_rat = {np.sqrt(var_z1_hat/var_z1_true).mean():.4f} (min={np.sqrt(var_z1_hat/var_z1_true).min():.4f})")
print("Bias shift (b1_wien - b1): min={:+.3f}, max={:+.3f}, std={:.3f}".format(
    (b1_wien - b1).min(), (b1_wien - b1).max(), (b1_wien - b1).std()))

# 4. Exact analytical CONV2 error analysis!
# Precompute ReLU Hermite coeffs helper
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1:
        He_mt[1] = -t
    for m in range(2, N_max):
        He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1):
        c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_exact_var(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

# Precompute shifted pre-act covariances for (dh2, dw2) in [-4..4] x [-2..2]
Spp_sh, Spy_sh, Syy_sh = {}, {}, {}
for dh2 in range(-4, 5):
    for dw2 in range(-2, 3):
        Spp_sh[(dh2, dw2)], Spy_sh[(dh2, dw2)], Syy_sh[(dh2, dw2)] = get_covs_shift(2 * dh2, 2 * dw2)

def eval_conv2_from_conv1(W1_cand, b1_cand, label):
    # Compute exact clean & adapted pre-act moments
    mu_z_true = b1 + W1m @ mu_Pp
    mu_z_hat = b1_cand + W1_cand @ mu_Py
    sig_true = np.sqrt(np.sum((W1m @ Spp_sh[(0, 0)]) * W1m, axis=1))
    sig_hat = np.sqrt(np.sum((W1_cand @ Syy_sh[(0, 0)]) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_z_true[k], sig_true[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_z_hat[k], sig_hat[k], 16) for k in range(32)])
    mu_a_t = H_t[:, 0]
    mu_a_h = H_h[:, 0]
    var_a_t = np.array([relu_exact_var(mu_z_true[k], sig_true[k])[1] for k in range(32)])
    var_a_h = np.array([relu_exact_var(mu_z_hat[k], sig_hat[k])[1] for k in range(32)])

    # Build 480x480 Sigma_tt, Sigma_th, Sigma_hh
    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    # Precompute 32x32 blocks per (dh2, dw2)
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Ctt = W1m @ Spp_sh[(dh2, dw2)] @ W1m.T
            Cth = W1m @ Spy_sh[(dh2, dw2)] @ W1_cand.T
            Chh = W1_cand @ Syy_sh[(dh2, dw2)] @ W1_cand.T
            rtt = np.clip(Ctt / np.outer(sig_true, sig_true), -1.0, 1.0)
            rth = np.clip(Cth / np.outer(sig_true, sig_hat), -1.0, 1.0)
            rhh = np.clip(Chh / np.outer(sig_hat, sig_hat), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            p_tt, p_th, p_hh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * p_tt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * p_th
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * p_hh
                p_tt *= rtt; p_th *= rth; p_hh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_a_t)
                np.fill_diagonal(Ahh, var_a_h)
            B_tt[(dh2, dw2)] = Att
            B_th[(dh2, dw2)] = Ath
            B_hh[(dh2, dw2)] = Ahh

    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]

    Stt_m = Stt.reshape(480, 480)
    Sth_m = Sth.reshape(480, 480)
    Shh_m = Shh.reshape(480, 480)
    mu_At = np.repeat(mu_a_t, 15)
    mu_Ah = np.repeat(mu_a_h, 15)

    # True conv2 pre-act variance
    var_z2_t = np.sum((W2m @ Stt_m) * W2m, axis=1)
    tot_z2 = var_z2_t.sum()

    def report_W2(W2c, b2c, sublabel):
        # Total MSE = covariance MSE + squared mean bias!
        cov_mse = np.sum((W2c @ Shh_m) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_m.T) * W2m, axis=1) + var_z2_t
        mean_err = (b2c + W2c @ mu_Ah) - (b2 + W2m @ mu_At)
        tot_mse = cov_mse + mean_err**2
        vh = np.sum((W2c @ Shh_m) * W2c, axis=1)
        cth = np.sum((W2c @ Sth_m.T) * W2m, axis=1)
        r = cth / np.sqrt(var_z2_t * vh + 1e-12)
        print(f"  [{sublabel:34s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (cov={cov_mse.sum()/tot_z2:.4f}, bias={np.sum(mean_err**2)/tot_z2:.4f}) | R^2={1-tot_mse.sum()/tot_z2:.4f} | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f}")

    print(f"\n=== CONV2 ANALYTICAL EVALUATION: {label} ===")
    print(f"  Post-ReLU mean shift (mu_a_hat - mu_a_true): min={(mu_a_h-mu_a_t).min():+.4f}, mean={(mu_a_h-mu_a_t).mean():+.4f}, max={(mu_a_h-mu_a_t).max():+.4f}")
    # (A) Unmodified conv2
    report_W2(W2m, b2, "A. Unmodified conv2")
    # (B) Bias-only conv2_b'
    b2_bias = b2 + W2m @ (mu_At - mu_Ah)
    report_W2(W2m, b2_bias, "B. Bias-compensated conv2_b'")
    # (C) Per-channel scalar scale s_k on conv2_w[:, k] + bias
    # Optimal s_k to match a1_true_k from a1_hat_k: s_k = Cov(a_t, a_h) / Var(a_h)
    s_ch = np.diag(B_th[(0, 0)]) / np.diag(B_hh[(0, 0)])
    W2_ch = (w2 * s_ch[None, :, None, None]).reshape(64, 480)
    b2_ch = b2 + W2m @ mu_At - W2_ch @ mu_Ah
    report_W2(W2_ch, b2_ch, "C. Per-ch scale + bias conv2'")
    # (D) Depthwise 5x3 per-channel Wiener in conv2 (32 independent 15x15 solves)
    W2_dw = np.zeros_like(w2)
    for k in range(32):
        idx_k = slice(k * 15, (k + 1) * 15)
        T_k = Sth_m[idx_k, idx_k] @ np.linalg.inv(Shh_m[idx_k, idx_k] + 1e-4 * np.eye(15))
        W2_dw[:, k] = (w2[:, k].reshape(64, 15) @ T_k).reshape(64, 5, 3)
    W2_dw_m = W2_dw.reshape(64, 480)
    b2_dw = b2 + W2m @ mu_At - W2_dw_m @ mu_Ah
    report_W2(W2_dw_m, b2_dw, "D. Depthwise 5x3 Wiener conv2'")
    # (E) Full 480x480 regularized conv2 Wiener (shrunk toward W2_ch)
    eigs_hh = np.linalg.eigvalsh(Shh_m)
    print(f"  Shh_m eigvals: min={eigs_hh.min():.5f}, p10={np.percentile(eigs_hh,10):.5f}, med={np.median(eigs_hh):.4f}, max={eigs_hh.max():.2f}")
    for lam in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
        W2_full = (W2m @ Sth_m + lam * W2_ch) @ np.linalg.inv(Shh_m + lam * np.eye(480))
        b2_full = b2 + W2m @ mu_At - W2_full @ mu_Ah
        w_diff = np.linalg.norm(W2_full - W2m) / np.linalg.norm(W2m)
        report_W2(W2_full, b2_full, f"E. Full 480x480 lam={lam:.0e} (dw={w_diff:.2f})")

# Evaluate raw Wiener conv1
eval_conv2_from_conv1(W1_wien, b1_wien, "Raw 3x5 Beta-copula Wiener conv1")

# Now ALSO evaluate Softplus-ReLU shifted conv1_b' (optimize delta_k, s_k per channel to match E[ReLU(Z)|Z_hat]!)
# For each channel k, (Z_k, Z_hat_k) has joint Gaussian with correlation rho_k, mu_k, sig_k, sig_hat_k = rho_k * sig_k.
# Wait: E[ReLU(Z_k) | Z_hat_k = z] = z * Phi(z/e) + e * phi(z/e), where e = sig_k * sqrt(1 - rho_k^2)!
# Minimize E_{z ~ N(mu_k, sig_hat_k^2)}[ (s * ReLU(z + delta) + c - Softplus_e(z))^2 ] over (s, delta, c)!
z_sp, w_sp = hermegauss(41); w_sp /= np.sqrt(2 * np.pi)
s_sp_arr = np.zeros(32)
d_sp_arr = np.zeros(32)
c_sp_arr = np.zeros(32)
for k in range(32):
    mk = beta1[k]
    sk = np.sqrt(var_z1_true[k])
    shk = np.sqrt(var_z1_hat[k])
    rk = cov_z1[k] / (sk * shk)
    ek = sk * np.sqrt(max(1.0 - rk**2, 1e-8))
    zg = mk + shk * z_sp  # points of Z_hat_k
    # Exact Bayes-optimal target E[ReLU(Z_k) | Z_hat_k = zg]
    # Note: E[Z_k | Z_hat_k = z] = mk + rk*(sk/shk)*(z - mk) = z (since shk = rk*sk for Wiener!)
    targ = zg * ndtr(zg / ek) + ek * np.exp(-0.5 * (zg / ek)**2) / np.sqrt(2 * np.pi)
    def sp_loss(p):
        d = p[0]
        r = np.maximum(zg + d, 0.0)
        # Closed-form optimal (s, c) for given delta d:
        A_sc = np.column_stack([r, np.ones_like(r)])
        Aw = A_sc * np.sqrt(w_sp)[:, None]
        bw = targ * np.sqrt(w_sp)
        sc, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        pred = A_sc @ sc
        return np.sum(w_sp * (pred - targ)**2)
    res_sp = minimize(sp_loss, [0.1 * ek], method='Nelder-Mead')
    d_opt = res_sp.x[0]
    r = np.maximum(zg + d_opt, 0.0)
    A_sc = np.column_stack([r, np.ones_like(r)])
    sc, _, _, _ = np.linalg.lstsq(A_sc * np.sqrt(w_sp)[:, None], targ * np.sqrt(w_sp), rcond=None)
    s_sp_arr[k], c_sp_arr[k] = sc[0], sc[1]
    d_sp_arr[k] = d_opt

print("\n=== SOFTPLUS-ReLU OPTIMAL PARAMETERS (32 channels) ===")
print(f"s_k:     min={s_sp_arr.min():.3f}, med={np.median(s_sp_arr):.3f}, max={s_sp_arr.max():.3f}")
print(f"delta_k: min={d_sp_arr.min():+.3f}, med={np.median(d_sp_arr):+.3f}, max={d_sp_arr.max():+.3f}")
print(f"c_k:     min={c_sp_arr.min():+.4f}, med={np.median(c_sp_arr):+.4f}, max={c_sp_arr.max():+.4f}")
for ch in [16, 31, 19, 23, 7]:
    print(f"  ch {ch:2d} (R^2={r2_z1[ch]:.3f}): s={s_sp_arr[ch]:.3f}, delta={d_sp_arr[ch]:+.3f}, c={c_sp_arr[ch]:+.4f}")

# Evaluate conv2 when conv1 uses shifted bias (b1_wien + d_sp_arr) and scaled weights (s_sp_arr * W1_wien)!
W1_sp = W1_wien * s_sp_arr[:, None]
b1_sp = (b1_wien + d_sp_arr) * s_sp_arr
eval_conv2_from_conv1(W1_sp, b1_sp, "Softplus-ReLU shifted/scaled Wiener conv1")
