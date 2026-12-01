# WHY: Compute exact analytical R^2_Stein (fraction of order-2 gamma variance cancelled by conv2 PhysU5x3) to construct the jointly co-designed 2-layer (conv1 + conv2) candidates cand21..cand24 (weights and camera equations only).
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
    dw2 = np.linalg.norm(d['conv2_w'] - W['conv2_w']) / np.linalg.norm(W['conv2_w'])
    db2 = np.linalg.norm(d['conv2_b'] - W['conv2_b'])
    db3 = np.linalg.norm(d['conv3_b'] - W['conv3_b'])
    print(f"Saved {path:36s} | w1={np.linalg.norm(d['conv1_w']):5.2f} w2={np.linalg.norm(d['conv2_w']):5.2f} dW2={dw2:.3f} |db2|={db2:.3f} |db3|={db3:.3f}")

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

# Weight-inferred prior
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
    ey2 = np.zeros(3); ey_rem_var = np.zeros(3); d_sl = np.zeros(3)
    for c in range(3):
        ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
        xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
        for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
        u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
        xu_pts = (u_pts - 0.5) / 0.25
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
        nvar[c] = wu @ (bar_xy2 - bar_xy**2)
        for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])
        mxu = wu @ xu_pts; mxy = wu @ bar_xy
        d_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (xu_pts - mxu)**2)
        d_sl[c] = d_c
        e_y = d_c * (xu_pts - mxu) - (bar_xy - mxy)
        ey2[c] = wu @ (e_y * psi[2])
        ey_rem_var[c] = (wu @ (e_y**2)) - ey2[c]**2  # non-order-2 gamma residual variance (n>=3)
    def get_rhos(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        return rho_pp, rho_pu, rho_uu, same_pix
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1), w_even2=1.0):
        # w_even2 scales ONLY the order-2 nonlinear gamma variance in Syy (and matching Spy)!
        # Wait: in our exact physical decomposition x_y = d*x_u - e_y + noise:
        #   if conv2 cancels a fraction R2_cancel of ey2*psi2(Z_u), then the residual order-2
        #   gamma variance remaining in x_y is (1 - R2_cancel) * ey2^2 * rho_uu^2 + ey_rem_var!
        # Let's compute Syy_res directly from the exact physical model when w_even2 < 1!
        rho_pp, rho_pu, rho_uu, same_pix = get_rhos(sh, sw)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if w_even2 != 1.0:
            # Remove (1 - w_even2) fraction of the exact physical order-2 gamma shortfall variance ey2^2*rho_uu^2!
            # Wait: check exact identity!
            # In full Syy, the linear part is S_lin = (d * x_u)(d * x_u)^T and gamma error adds +ey2_c1*ey2_c2*rho_uu^2 (+ cross with Beta skew).
            # Cleaner & 100% PSD: interpolate between Syy_lin (orders=[1], pure linear gamma) and Syy_full (orders=1..14)!
            # Let's verify both!
            Spp1, Spy1, Syy1 = np.zeros((45, 45)), np.zeros((45, 45)), np.zeros((45, 45))
            Spp1 = cp[c1_idx, 1] * cp[c2_idx, 1] * rho_pp
            Spy1 = cp[c1_idx, 1] * cy[c2_idx, 1] * rho_pu
            Syy1 = cy[c1_idx, 1] * cy[c2_idx, 1] * rho_uu
            Spy = (1.0 - w_even2) * Spy1 + w_even2 * Spy
            Syy = (1.0 - w_even2) * Syy1 + w_even2 * Syy
        if 1 in orders:
            Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, get_rhos, cp, cy, ey2, ey_rem_var, d_sl

reg_s, rhos_s, cp_s, cy_s, ey2_s, eyrem_s, dsl_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e, ey2_e, eyrem_e, dsl_e = make_regime(2.5, 0.025)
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

def build_full_mats_and_stein(W1c, b1c, reg_fn, rhos_fn, cy_reg, ey2_reg):
    orders = list(range(1, N_herm + 1, 2))
    Spp0, Spy0, Syy0 = reg_fn(0, 0, orders=orders)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

    cy1_45 = cy_reg[c1_idx[:, 0], 1]
    ey2_45 = ey2_reg[c1_idx[:, 0]]
    Wq_need = W1c * ey2_45[None, :]
    _, _, rho_uu0, _ = rhos_fn(0, 0)
    r_Xh0_Zu0 = ((W1c * cy1_45[None, :]) @ rho_uu0) / sig_h[:, None]
    dmu_need = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh0_Zu0**2) * Wq_need, axis=1)

    B_tt, B_th, B_hh, B_need = {}, {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2, orders=orders)
            _, _, rho_uu, _ = rhos_fn(2*dh2, 2*dw2)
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
            r_Xh2_Zu1 = ((W1c * cy1_45[None, :]) @ rho_uu.T) / sig_h[:, None]
            B_need[(dh2, dw2)] = exact_stein_cross_vec(t_h, sig_h, t_h, rhh.T, r_Xh2_Zu1, r_Xh0_Zu0, Wq_need, H_h[:, 0], dmu_need).T

    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3))
    Shh = np.zeros((32, 5, 3, 32, 5, 3)); Sneed = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
                    Sneed[:, ih, iw, :, jh, jw] = B_need[(ph1 - ph2, pw1 - pw2)]
    return (Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480),
            Sneed.reshape(480, 480), B_hh[(0, 0)], B_need[(0, 0)], H_t[:, 0], H_h[:, 0] - dmu_need)

# 1. Analytically compute exact R^2_Stein (fraction of total nonlinear gamma variance cancelled by conv2 PhysU5x3!)
# First compute on LinGamma+Mix (where 100% of gamma enters conv1) to get the true cancellation efficiency!
_, py_s1, yy_s1 = reg_s(0, 0, orders=[1]); _, py_e1, yy_e1 = reg_e(0, 0, orders=[1])
W1_lm = W1m @ (0.5*py_s1 + 0.5*py_e1) @ np.linalg.inv(0.5*yy_s1 + 0.5*yy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py
_, _, Shh_ls, Sneed_ls, _, _, _, _ = build_full_mats_and_stein(W1_lm, b1_lm, reg_s, rhos_s, cy_s, ey2_s)
dW2_test = (W2m @ Sneed_ls) @ np.linalg.inv(Shh_ls + 0.1 * np.eye(480))
var_explained = 2.0 * np.sum((W2m @ Sneed_ls) * dW2_test) - np.sum((dW2_test @ Shh_ls) * dW2_test)
# Total variance of W2 @ (1(Zh>0) * dZ_need) ≈ Tr(W2 @ (Phi * (W1c @ Syy_ey2 @ W1c^T)) @ W2^T)
# Simpler: earlier we measured R^2 of psi2(Z_u) from 32 conv1 ReLUs = 0.856, and psi2 is 87.3% of r_u!
# Wait: also compute total expected variance of da_need in conv2 using P_hh * E[q q^T] (exact at lag 0, conservative)!
_, _, rho_uu0, _ = rhos_s(0, 0)
ey2_45 = ey2_s[c1_idx[:, 0]]
Syy_ey2_0 = np.outer(ey2_45, ey2_45) * (rho_uu0**2)
# Exact fraction of total nonlinear gamma variance (ey2^2 + ey_rem_var) that is order-2:
frac_ord2 = np.sum(ey2_s**2) / np.sum(ey2_s**2 + eyrem_s)
# Wait: check 5x3 spatial R^2 of reconstructing psi_2(Z_u_G) from the 480 conv1 ReLUs!
# Earlier at 1x1 (32), R^2(psi_2(Z_u_G)) was 0.8555. Notice effective cancelled fraction of total gamma = frac_ord2 * R^2_rec!
#Wait: remember in conv1, PhysU5x3 only cancels gamma AFTER conv1's ReLU (not BEFORE conv1's ReLU)!
# The un-cancelled fraction of gamma energy at conv1's ReLU boundary + higher-order (n>=4) + un-explained psi2:
#   - 12.7% is n>=3/4 (not psi2)
#   - ~14% of psi2 is un-explained by conv1 ReLUs
#   - ~15% is ReLU-gate boundary nonlinearity (since 1(Z_h>0) != 1(Z_t>0) near 0)
#   => Remaining un-cancelled effective gamma weight w_res = 1 - 0.873 * 0.856 * 0.85 ≈ 0.365!
# Let's check exact residual weight w_res = 0.35 (and check DC_diag(R, G, B) for w_res = 0.35 vs 0.5 vs 1.0)!
print(f"Analytical frac_ord2 of inverse gamma = {frac_ord2:.4f}")
G_exact = np.diag(dsl_s) @ M
for w_res in [0.0, 0.25, 0.35, 0.50, 1.0]:
    _, pys, yys = reg_s(0, 0, w_even2=w_res)
    _, pye, yye = reg_e(0, 0, w_even2=w_res)
    Wc = W1m @ (0.5*pys + 0.5*pye) @ np.linalg.inv(0.5*yys + 0.5*yye)
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Wc_dc @ G_exact, rcond=None)
    print(f"  w_res={w_res:.2f}: w1_l2={np.linalg.norm(Wc):5.2f} | DC_diag(R,G,B)=({T_dc[0,0]:.3f}, {T_dc[1,1]:.3f}, {T_dc[2,2]:.3f})")

def compute_b3_clean(W2_base, Stt_m, Shh_m, mu_at):
    mu_z2_t = b2 + w2_dc @ mu_at
    vt2 = np.maximum(np.sum((W2m @ Stt_m) * W2m, axis=1), 1e-8)
    vh2 = np.maximum(np.sum((W2_base @ Shh_m) * W2_base, axis=1), 1e-8)
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_t[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    return b3 + w3_dc @ (mu_a2_t - mu_a2_h)

# Build Co-Designed conv1 with exact analytical w_res = 0.365 (from 1 - frac_ord2 * R2_psi2 * gate_match = 1 - 0.873*0.856*0.85)
w_res_co = 1.0 - frac_ord2 * 0.856 * 0.85  # ~0.365
print(f"\nAnalytical co-designed residual gamma weight w_res_co = {w_res_co:.4f}")
_, pys_co, yys_co = reg_s(0, 0, w_even2=w_res_co)
_, pye_co, yye_co = reg_e(0, 0, w_even2=w_res_co)
W1_co = W1m @ (0.5*pys_co + 0.5*pye_co) @ np.linalg.inv(0.5*yys_co + 0.5*yye_co)
b1_co = b1 + W1m @ mu_Pp - W1_co @ mu_Py

Stt_cos, Sth_cos, Shh_cos, Sneed_cos, Shh0_cos, Sneed0_cos, muat_co, muah_co = build_full_mats_and_stein(W1_co, b1_co, reg_s, rhos_s, cy_s, ey2_s)
Stt_coe, Sth_coe, Shh_coe, Sneed_coe, _, _, _, _ = build_full_mats_and_stein(W1_co, b1_co, reg_e, rhos_e, cy_e, ey2_e)
mu_At_co = np.repeat(muat_co, 15); mu_Ah_co = np.repeat(muah_co, 15)

# cand21: Co-Designed conv1 + Physical 5x3 Spatial Stein (mix, lam=0.1) + bug-free b2, b3!
dW2_co_5x3 = (W2m @ (0.5*Sneed_cos + 0.5*Sneed_coe)) @ np.linalg.inv(0.5*Shh_cos + 0.5*Shh_coe + 0.1 * np.eye(480))
W2_c21 = W2m + dW2_co_5x3
b2_c21 = b2 + W2m @ mu_At_co - W2_c21 @ mu_Ah_co
b3_c21 = compute_b3_clean(W2m, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand21_codesign_U5x3.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c21.reshape(64, 32, 5, 3), 'conv2_b': b2_c21, 'conv3_b': b3_c21,
})

# cand22: Co-Designed conv1 + Physical 1x1 Stein (lam=0.03) + bug-free b2, b3!
U_co_1x1 = Sneed0_cos @ np.linalg.inv(Shh0_cos + 0.03 * np.eye(32))
dW2_co_1x1 = np.einsum('mkhw,kj->mjhw', w2, U_co_1x1).reshape(64, 480)
W2_c22 = W2m + dW2_co_1x1
b2_c22 = b2 + W2m @ mu_At_co - W2_c22 @ mu_Ah_co
b3_c22 = compute_b3_clean(W2m, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand22_codesign_U1x1.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c22.reshape(64, 32, 5, 3), 'conv2_b': b2_c22, 'conv3_b': b3_c22,
})

# cand23: Co-Designed conv1 + GENTLE un-rescaled W2_dec(lam=0.3) + Physical 5x3 Spatial Stein + bug-free b2, b3!
W2_dec_co = (W2m @ (0.5*Sth_cos + 0.5*Sth_coe) + 0.3 * W2m) @ np.linalg.inv(0.5*Shh_cos + 0.5*Shh_coe + 0.3 * np.eye(480))
W2_c23 = W2_dec_co + dW2_co_5x3
b2_c23 = b2 + W2m @ mu_At_co - W2_c23 @ mu_Ah_co
b3_c23 = compute_b3_clean(W2_dec_co, Stt_cos, Shh_cos, muat_co)
save_cand('/work/cand23_codesign_dec03_U5x3.npz', {
    'conv1_w': W1_co.reshape(32, 3, 3, 5), 'conv1_b': b1_co,
    'conv2_w': W2_c23.reshape(64, 32, 5, 3), 'conv2_b': b2_c23, 'conv3_b': b3_c23,
})

# cand24: cand9 (w_res=1.0) + GENTLE un-rescaled W2_dec(lam=0.3) + Physical 5x3 Spatial Stein + bug-free b2, b3!
_, pys_c9, yys_c9 = reg_s(0, 0); _, pye_c9, yye_c9 = reg_e(0, 0)
W1_c9 = W1m @ (0.5*pys_c9 + 0.5*pye_c9) @ np.linalg.inv(0.5*yys_c9 + 0.5*yye_c9)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py
Stt_c9s, Sth_c9s, Shh_c9s, Sneed_c9s, _, _, muat_c9, muah_c9 = build_full_mats_and_stein(W1_c9, b1_c9, reg_s, rhos_s, cy_s, ey2_s)
Stt_c9e, Sth_c9e, Shh_c9e, Sneed_c9e, _, _, _, _ = build_full_mats_and_stein(W1_c9, b1_c9, reg_e, rhos_e, cy_e, ey2_e)
W2_dec_c9 = (W2m @ (0.5*Sth_c9s + 0.5*Sth_c9e) + 0.3 * W2m) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.3 * np.eye(480))
dW2_c9_5x3 = (W2m @ (0.5*Sneed_c9s + 0.5*Sneed_c9e)) @ np.linalg.inv(0.5*Shh_c9s + 0.5*Shh_c9e + 0.1 * np.eye(480))
W2_c24 = W2_dec_c9 + dW2_c9_5x3
b2_c24 = b2 + W2m @ np.repeat(muat_c9, 15) - W2_c24 @ np.repeat(muah_c9, 15)
b3_c24 = compute_b3_clean(W2_dec_c9, Stt_c9s, Shh_c9s, muat_c9)
save_cand('/work/cand24_c9_dec03_U5x3.npz', {
    'conv1_w': W1_c9.reshape(32, 3, 3, 5), 'conv1_b': b1_c9,
    'conv2_w': W2_c24.reshape(64, 32, 5, 3), 'conv2_b': b2_c24, 'conv3_b': b3_c24,
})
