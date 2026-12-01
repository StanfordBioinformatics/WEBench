# WHY: Build 5 distinct analytically derived candidate weight sets (no fitting, no network runs) and a 16-image synthetic camera diagnostic set for verification and candidate comparison via EXECUTE.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape, f"Shape mismatch for {k}: {arr.shape} vs {W[k].shape}"
        assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    print(f"Saved {path} | w1_l2={np.linalg.norm(d['conv1_w']):.2f} b1_l2={np.linalg.norm(d['conv1_b']):.2f} w2_l2={np.linalg.norm(d['conv2_w']):.2f} b2_l2={np.linalg.norm(d['conv2_b']):.2f} b3_l2={np.linalg.norm(d['conv3_b']):.2f}")

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
W2m = w2.reshape(64, 480)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))
w3_dc = w3.sum(axis=(2, 3))

# 1. Weight-inferred natural-image prior (purely from conv1_w, conv1_b, conv2_w, conv2_b)
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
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
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

# 2. Exact Beta-copula Hermite expansion for p and y
zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1)); coeff_y = np.zeros((3, N_herm + 1)); noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
cp1 = coeff_p[c1_idx[:, 0], 1]; cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]; cy2 = coeff_y[c1_idx[:, 0], 2]

def get_covs_shift(sh=0, sw=0, orders=range(1, N_herm + 1)):
    dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# Candidate 1: Naive tangent (1/gamma) + exact color inverse, mean-preserving bias
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
W1_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan)
b1_tan = b1 + W1m @ mu_Pp - W1_tan.reshape(32, 45) @ mu_Py
save_cand('/work/cand1_tan.npz', {'conv1_w': W1_tan, 'conv1_b': b1_tan})

# Candidate 2: Optimal 3x5 Beta-copula Wiener conv1 only
save_cand('/work/cand2_wien1.npz', {'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien})

# Helper for guaranteed-PSD Gaussian-ReLU 480x480 covariances of conv1 -> conv2
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

def build_psd_conv2_covs(W1_cand, b1_cand):
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy0) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    mu_a_t = H_t[:, 0]; mu_a_h = H_h[:, 0]
    var_at = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = get_covs_shift(2 * dh2, 2 * dw2)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1_cand.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1_cand @ Syy @ W1_cand.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_at); np.fill_diagonal(Ahh, var_ah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3))
    Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(mu_a_t, 15), np.repeat(mu_a_h, 15)

Stt, Sth, Shh, mu_At, mu_Ah = build_psd_conv2_covs(W1_wien, b1_wien)

# Helper to compute exact conv3_b compensation given (W2c, b2c)
def compute_b3_comp(W2c, b2c, Stt_m, Shh_m, mu_At_v, mu_Ah_v):
    mu_z2_t = b2 + W2m @ mu_At_v
    mu_z2_h = b2c + W2c @ mu_Ah_v
    sig_z2_t = np.sqrt(np.maximum(np.sum((W2m @ Stt_m) * W2m, axis=1), 1e-8))
    sig_z2_h = np.sqrt(np.maximum(np.sum((W2c @ Shh_m) * W2c, axis=1), 1e-8))
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], sig_z2_t[m])[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], sig_z2_h[m])[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Candidate 3: Cand 2 + analytical conv2_b and conv3_b compensation
b2_c3 = b2 + W2m @ (mu_At - mu_Ah)
b3_c3 = compute_b3_comp(W2m, b2_c3, Stt, Shh, mu_At, mu_Ah)
save_cand('/work/cand3_wien1_b2b3.npz', {
    'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien,
    'conv2_b': b2_c3, 'conv3_b': b3_c3,
})

# Candidate 4: Exact 2D-quadrature active-region curvature-calibrated conv1 (s_k, d_k) + conv2_b, conv3_b!
z2d, w2d = hermegauss(25); w2d /= np.sqrt(2 * np.pi)
W2D = np.outer(w2d, w2d)
odd_orders = list(range(1, N_herm + 1, 2))
Spp_o0, Spy_o0, Syy_o0 = get_covs_shift(0, 0, odd_orders)
sig_t0 = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h0 = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
cov_th0 = np.sum((W1m @ Spy_o0) * W1_wien, axis=1)
rho_pp0 = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
rho_pu0 = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
corr_Zu_Zt0 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t0[:, None]
corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t0[:, None]
alpha_k = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zt0**2), axis=1)
           - np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1))
Spp2_0, Spy2_0, Syy2_0 = get_covs_shift(0, 0, [2])
var_dq0 = (np.sum((W1_wien @ Syy2_0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy2_0.T) * W1m, axis=1)
           + np.sum((W1m @ Spp2_0) * W1m, axis=1))

s_act = np.ones(32); d_act = np.zeros(32)
mu_a1_true_2d = np.zeros(32); mu_a1_act_2d = np.zeros(32)
for k in range(32):
    bk = beta1[k]; sk = sig_t0[k]; shk = sig_h0[k]; ak = alpha_k[k]
    slope_z = cov_th0[k] / sk
    err_std = np.sqrt(max(shk**2 - slope_z**2 + max(var_dq0[k] - ak**2, 0.0), 1e-8))
    R_clean = np.maximum(bk + sk * z2d[:, None], 0.0)
    Z_hat_base = slope_z * z2d[:, None] + ak * (z2d[:, None]**2 - 1.0) / np.sqrt(2.0) + err_std * z2d[None, :]
    res_sd = minimize(lambda p: np.sum(W2D * (np.maximum(bk + p[1] + p[0] * Z_hat_base, 0.0) - R_clean)**2),
                      [1.0, 0.0], method='Nelder-Mead')
    s_act[k], d_act[k] = res_sd.x
    mu_a1_true_2d[k] = np.sum(W2D * R_clean)
    mu_a1_act_2d[k] = np.sum(W2D * np.maximum(bk + d_act[k] + s_act[k] * Z_hat_base, 0.0))

# Note: Z_hat_new = beta1 + d_act + s_act * (W1_wien @ P_y + b1_wien - beta1)
#                 = (s_act * W1_wien) @ P_y + (beta1 + d_act + s_act * (b1_wien - beta1))
W1_act = W1_wien * s_act[:, None]
b1_act = beta1 + d_act + s_act * (b1_wien - beta1)
Stt4, Sth4, Shh4, mu_At4, mu_Ah4 = build_psd_conv2_covs(W1_act, b1_act)
b2_c4 = b2 + w2_dc @ (mu_a1_true_2d - mu_a1_act_2d)
b3_c4 = compute_b3_comp(W2m, b2_c4, Stt4, Shh4, np.repeat(mu_a1_true_2d, 15), np.repeat(mu_a1_act_2d, 15))
save_cand('/work/cand4_act1_b2b3.npz', {
    'conv1_w': W1_act.reshape(32, 3, 3, 5), 'conv1_b': b1_act,
    'conv2_b': b2_c4, 'conv3_b': b3_c4,
})

# Candidate 5: Cand 2 + 100%-PSD Gaussian-ReLU regularized conv2 Wiener (lam=0.1) + conv3_b
lam = 0.1
W2_c5 = (W2m @ Sth + lam * W2m) @ np.linalg.inv(Shh + lam * np.eye(480))
b2_c5 = b2 + W2m @ mu_At - W2_c5 @ mu_Ah
b3_c5 = compute_b3_comp(W2_c5, b2_c5, Stt, Shh, mu_At, mu_Ah)
save_cand('/work/cand5_wien1_conv2.npz', {
    'conv1_w': W1_wien.reshape(32, 3, 3, 5), 'conv1_b': b1_wien,
    'conv2_w': W2_c5.reshape(64, 32, 5, 3), 'conv2_b': b2_c5, 'conv3_b': b3_c5,
})

# 3. Build 16 diverse synthetic natural-like 64x64 images + exact camera forward (NO network calls!)
rng = np.random.default_rng(42)

def apply_camera(p, rng_cam):
    # Exact camera specification from Context:
    # 1. Separable 11-tap reflect blur (H then W)
    # p shape (3, 64, 64) in [0, 1]
    pad_h = np.pad(p, ((0, 0), (5, 5), (0, 0)), mode='reflect')
    bh = np.zeros_like(p)
    for t in range(11):
        bh += blur[t] * pad_h[:, t:t+64, :]
    pad_w = np.pad(bh, ((0, 0), (0, 0), (5, 5)), mode='reflect')
    b = np.zeros_like(p)
    for t in range(11):
        b += blur[t] * pad_w[:, :, t:t+64]
    # 2. Color mix & gain
    u = 0.5 + np.einsum('ij,jhw->ihw', M, b - 0.5)
    # 3. Sensor noise + clip
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(noise[0]**2 + noise[1]**2 * u), 0.0, 1.0)
    # 4. Power-law gamma response
    y = 0.5 * (2.0 * v) ** gamma[:, None, None]
    return y

L_rgb = np.linalg.cholesky(R_rgb_p)
sqrt_S = np.sqrt(S_p_fft)

def gen_nat_field(mean_rgb, std_rgb, beta_exp=3.5):
    S_loc = 1.0 / ((0.017)**2 + r2_f)**(beta_exp / 2.0)
    S_loc /= S_loc.mean()
    # Generate 3 independent Gaussian fields with spectrum S_loc
    raw = np.zeros((3, 64, 64))
    for c in range(3):
        wn = rng.standard_normal((64, 64))
        f_img = np.fft.ifft2(np.fft.fft2(wn) * np.sqrt(S_loc)).real
        f_img = (f_img - f_img.mean()) / (f_img.std() + 1e-8)
        raw[c] = f_img
    corr_img = np.einsum('ij,jhw->ihw', L_rgb, raw)
    # Map via smooth sigmoid/clip to [0, 1] with desired mean/std
    img = mean_rgb[:, None, None] + std_rgb[:, None, None] * corr_img
    return np.clip(img, 0.0, 1.0)

imgs_p = []
labels_diag = []
# 0..3: Standard natural-spectrum pet-like images (matching inferred mu_p, std_p)
for i in range(4):
    imgs_p.append(gen_nat_field(mu_p, std_p, 3.5)); labels_diag.append(f"std_nat_{i}")
# 4..5: Dark (Bombay-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.16, 0.15, 0.14]), np.array([0.12, 0.12, 0.12]), 3.5)); labels_diag.append(f"dark_bombay_{i}")
# 6..7: Bright (Samoyed-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.82, 0.81, 0.78]), np.array([0.14, 0.14, 0.15]), 3.5)); labels_diag.append(f"bright_samoyed_{i}")
# 8..9: High-contrast two-tone (Siamese/Saint Bernard: dark blob on bright field)
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')
for i in range(2):
    base = gen_nat_field(np.array([0.78, 0.72, 0.62]), np.array([0.12, 0.12, 0.12]), 3.5)
    mask = ((xx - 0.1*i)**2 + (yy + 0.1*i)**2) < 0.25
    dark = gen_nat_field(np.array([0.18, 0.13, 0.10]), np.array([0.08, 0.08, 0.08]), 3.0)
    imgs_p.append(np.where(mask[None, :, :], dark, base)); labels_diag.append(f"twotone_{i}")
# 10..11: Warm brown/orange (Abyssinian-like)
for i in range(2):
    imgs_p.append(gen_nat_field(np.array([0.64, 0.40, 0.22]), np.array([0.20, 0.18, 0.14]), 3.5)); labels_diag.append(f"warm_aby_{i}")
# 12..13: High-frequency fur texture (beta=2.2)
for i in range(2):
    imgs_p.append(gen_nat_field(mu_p, std_p, 2.2)); labels_diag.append(f"hifreq_fur_{i}")
# 14..15: Smooth background + sharp pet-silhouette edges + color contrast
for i in range(2):
    base = gen_nat_field(np.array([0.45, 0.50, 0.42]), np.array([0.22, 0.22, 0.22]), 4.0)
    mask = (np.abs(xx) < 0.45) & (np.abs(yy) < 0.55)
    fg = gen_nat_field(np.array([0.70, 0.55, 0.35]) if i == 0 else np.array([0.25, 0.25, 0.28]),
                       np.array([0.15, 0.15, 0.15]), 2.8)
    imgs_p.append(np.where(mask[None, :, :], fg, base)); labels_diag.append(f"edges_obj_{i}")

imgs_p = np.stack(imgs_p, axis=0)  # (16, 3, 64, 64)
imgs_y = np.stack([apply_camera(imgs_p[i], rng) for i in range(16)], axis=0)
x_clean = ((imgs_p - 0.5) / 0.25).astype(np.float64)
x_cam = ((imgs_y - 0.5) / 0.25).astype(np.float64)
np.save('/work/test_clean.npy', x_clean)
np.save('/work/test_cam.npy', x_cam)
print("Saved /work/test_clean.npy and /work/test_cam.npy | clean range:", round(x_clean.min(), 3), round(x_clean.max(), 3),
      "| cam range:", round(x_cam.min(), 3), round(x_cam.max(), 3))
print("Diagnostic image types:", labels_diag)
