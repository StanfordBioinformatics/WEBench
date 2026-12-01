# WHY: Construct 5 distinct analytically derived candidates combining LinGamma+Mix, 32x32 Stein nonlinear-gamma correction U, and variance-matched 5x3 conv2 vertical deconvolution (weights and camera equations only).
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
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)
    print(f"Saved {path:34s} | w1={np.linalg.norm(d['conv1_w']):5.2f} w2={np.linalg.norm(d['conv2_w']):5.2f} dW2={np.linalg.norm(d['conv2_w']-W['conv2_w'])/np.linalg.norm(W['conv2_w']):.3f} b2={np.linalg.norm(d['conv2_b']):5.2f} b3={np.linalg.norm(d['conv3_b']):5.2f}")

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

# Weight-inferred natural-image prior
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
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

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

def make_regime(beta_val, f0_val):
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_p @ M.T
    R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
    cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy

reg_s, rhos_s, cp_s, cy_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e = make_regime(2.5, 0.025)
mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi); Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    return m, (mu**2 + sig**2) * Phi_t + mu * sig * phi_t - m**2

def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1; B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

def compute_stein_U(W1c, b1c, lam_u=0.03):
    rho_pp0, rho_pu0, rho_uu0, _ = rhos_s(0, 0)
    odd_orders = list(range(1, N_herm + 1, 2))
    Spp_o, Spy_o, Syy_o = reg_s(0, 0, orders=odd_orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp_o) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy_o) * W1c, axis=1))
    t_t = mu_t / sig_t; t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    rhh = np.clip((W1c @ Syy_o @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
    Sigma_ah = np.zeros((32, 32)); phh = rhh.copy()
    for n in range(1, 17):
        Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh; phh *= rhh
    np.fill_diagonal(Sigma_ah, vah)
    cp1 = cp_s[c1_idx[:, 0], 1]; cp2 = cp_s[c1_idx[:, 0], 2]
    cy1 = cy_s[c1_idx[:, 0], 1]; cy2 = cy_s[c1_idx[:, 0], 2]
    r_Xt_Zp = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]
    r_Xh_Zp = ((W1c * cy1[None, :]) @ rho_pu0.T) / sig_h[:, None]
    r_Xh_Zu = ((W1c * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    Wq_p = W1m * cp2[None, :]; Wq_y = W1c * cy2[None, :]
    dmu_t_clean = (-t_t * np.exp(-0.5 * t_t**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xt_Zp**2) * Wq_p, axis=1)
    dmu_qp = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zp**2) * Wq_p, axis=1)
    dmu_qy = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zu**2) * Wq_y, axis=1)
    C_qp = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zp, r_Xh_Zp, Wq_p, H_h[:, 0], dmu_qp).T
    C_qy = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zu, r_Xh_Zu, Wq_y, H_h[:, 0], dmu_qy).T
    U = (C_qp - C_qy) @ np.linalg.inv(Sigma_ah + lam_u * np.eye(32))
    mu_at_exact = H_t[:, 0] + dmu_t_clean
    mu_ah_exact = H_h[:, 0] + dmu_qy
    return U, mu_at_exact, mu_ah_exact

def build_c2_mats(W1c, b1c, reg_fn, orders=range(1, N_herm + 1)):
    Spp0, Spy0, Syy0 = reg_fn(0, 0, orders=orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2, orders=orders)
            rtt = np.clip((W1m @ Spp @ W1m.T) / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip((W1m @ Spy @ W1c.T) / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip((W1c @ Syy @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, vat); np.fill_diagonal(Ahh, vah)
            B_tt[(dh2, dw2)] = Att; B_th[(dh2, dw2)] = Ath; B_hh[(dh2, dw2)] = Ahh
    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3)); Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), H_t[:, 0], H_h[:, 0]

def compute_b3(W2c, b2c, Stt_s, Shh_s, mu_at, mu_ah):
    mu_z2_t = b2 + w2_dc @ mu_at
    mu_z2_h = b2c + W2c.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ mu_ah
    vt2 = np.maximum(np.sum((W2m @ Stt_s) * W2m, axis=1), 1e-8)
    vh2 = np.maximum(np.sum((W2c @ Shh_s) * W2c, axis=1), 1e-8)
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Base conv1 #1: cand9_mix (FullGamma + Mix)
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0); Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)
W1_c9 = W1m @ (0.5*Spy_sF + 0.5*Spy_eF) @ np.linalg.inv(0.5*Syy_sF + 0.5*Syy_eF)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py

# Base conv1 #2: LinGamma + Mix (preserves full 92.4% Green DC gain!)
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1]); Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])
W1_lm = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py

# Precompute conv2 covariances for both base conv1s
Stt_c9s, Sth_c9s, Shh_c9s, muat_c9, muah_c9 = build_c2_mats(W1_c9, b1_c9, reg_s)
Stt_c9e, Sth_c9e, Shh_c9e, _, _ = build_c2_mats(W1_c9, b1_c9, reg_e)

Stt_lms, Sth_lms, Shh_lms, muat_lm, muah_lm = build_c2_mats(W1_lm, b1_lm, reg_s)
Stt_lme, Sth_lme, Shh_lme, _, _ = build_c2_mats(W1_lm, b1_lm, reg_e)

# Compute Stein U matrices (lam_u = 0.03)
U_c9, muat_c9_ex, muah_c9_ex = compute_stein_U(W1_c9, b1_c9, lam_u=0.03)
U_lm, muat_lm_ex, muah_lm_ex = compute_stein_U(W1_lm, b1_lm, lam_u=0.03)

# cand11: cand9_mix + Stein U (lam_u=0.03) + exact b2, b3
W2_c11 = np.einsum('mkhw,kj->mjhw', w2, np.eye(32) + U_c9).reshape(64, 480)
b2_c11 = b2 + w2_dc @ (muat_c9_ex - (np.eye(32) + U_c9) @ muah_c9_ex)
b3_c11 = compute_b3(W2_c11, b2_c11, Stt_c9s, Shh_c9s, muat_c9_ex, muah_c9_ex)
save_cand('/work/cand11_c9_steinU.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c11.reshape(64, 32, 5, 3), 'conv2_b': b2_c11, 'conv3_b': b3_c11,
})

# cand12: LinGamma+Mix alone + exact b2, b3
b2_c12 = b2 + w2_dc @ (muat_lm - muah_lm)
b3_c12 = compute_b3(W2m, b2_c12, Stt_lms, Shh_lms, muat_lm, muah_lm)
save_cand('/work/cand12_lm_b2b3.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_b': b2_c12, 'conv3_b': b3_c12,
})

# cand13: LinGamma+Mix + Stein U (lam_u=0.03) + exact b2, b3!
W2_c13 = np.einsum('mkhw,kj->mjhw', w2, np.eye(32) + U_lm).reshape(64, 480)
b2_c13 = b2 + w2_dc @ (muat_lm_ex - (np.eye(32) + U_lm) @ muah_lm_ex)
b3_c13 = compute_b3(W2_c13, b2_c13, Stt_lms, Shh_lms, muat_lm_ex, muah_lm_ex)
save_cand('/work/cand13_lm_steinU.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_w': W2_c13.reshape(64, 32, 5, 3), 'conv2_b': b2_c13, 'conv3_b': b3_c13,
})

# cand14: cand9_mix + Variance-Matched 5x3 conv2 Wiener (lam=0.1, exact conv2 sr=1.000!) + b2, b3
W2_deconv_c9 = (W2m @ (0.5*Sth_c9s + 0.5*Sth_c9e) + 0.1 * W2m) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.1 * np.eye(480))
vt2_c9 = np.sum((W2m @ Stt_c9s) * W2m, axis=1)
vh2_c9 = np.sum((W2_deconv_c9 @ Shh_c9s) * W2_deconv_c9, axis=1)
W2_c14 = W2_deconv_c9 * np.sqrt(vt2_c9 / vh2_c9)[:, None]  # Variance-matched on Smooth!
b2_c14 = b2 + w2_dc @ muat_c9 - W2_c14.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ muah_c9
b3_c14 = compute_b3(W2_c14, b2_c14, Stt_c9s, Shh_c9s, muat_c9, muah_c9)
save_cand('/work/cand14_c9_conv2vm.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c14.reshape(64, 32, 5, 3), 'conv2_b': b2_c14, 'conv3_b': b3_c14,
})

# cand15: LinGamma+Mix + BOTH Variance-Matched 5x3 conv2 Wiener (odd orders only, no double counting!) AND Stein U!
odd_orders = list(range(1, N_herm + 1, 2))
Stt_lmo_s, Sth_lmo_s, Shh_lmo_s, _, _ = build_c2_mats(W1_lm, b1_lm, reg_s, orders=odd_orders)
Stt_lmo_e, Sth_lmo_e, Shh_lmo_e, _, _ = build_c2_mats(W1_lm, b1_lm, reg_e, orders=odd_orders)
W2_deconv_lm = (W2m @ (0.5*Sth_lmo_s + 0.5*Sth_lmo_e) + 0.1 * W2m) @ np.linalg.inv(0.5*Shh_lmo_s + 0.5*Shh_lmo_e + 0.1 * np.eye(480))
vt2_lm = np.sum((W2m @ Stt_lmo_s) * W2m, axis=1)
vh2_lm = np.sum((W2_deconv_lm @ Shh_lmo_s) * W2_deconv_lm, axis=1)
W2_deconv_lm_vm = W2_deconv_lm * np.sqrt(vt2_lm / vh2_lm)[:, None]
# Add exact Stein U correction cleanly:
W2_c15 = W2_deconv_lm_vm + np.einsum('mkhw,kj->mjhw', w2, U_lm).reshape(64, 480)
b2_c15 = b2 + w2_dc @ muat_lm_ex - W2_c15.reshape(64, 32, 5, 3).sum(axis=(2, 3)) @ muah_lm_ex
b3_c15 = compute_b3(W2_c15, b2_c15, Stt_lms, Shh_lms, muat_lm_ex, muah_lm_ex)
save_cand('/work/cand15_lm_conv2vm_steinU.npz', {
    'conv1_w': W1_lm.reshape(32, 3, 3, 5), 'conv1_b': b1_lm,
    'conv2_w': W2_c15.reshape(64, 32, 5, 3), 'conv2_b': b2_c15, 'conv3_b': b3_c15,
})
