# WHY: Analytically construct and compare conv1-only, bias-calibrated, active-region-adjusted, linear-conv2, and 2nd-order nonlinear-gamma-aware conv2 candidates using exact Hermite/Mehler covariances (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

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

# 1. Exact weight-inferred image prior (Model A + conv2_b scale)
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

mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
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
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

coeff_p = np.zeros((3, N_herm + 1))
coeff_y = np.zeros((3, N_herm + 1))
noise_var_xy = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    p_pts = beta_dist.ppf(Phi_zu, mu_p[c] * ab_p, (1 - mu_p[c]) * ab_p)
    xp_pts = (p_pts - 0.5) / 0.25
    for n in range(N_herm + 1):
        coeff_p[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel * ab_u, (1 - m_rel) * ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    noise_var_xy[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1):
        coeff_y[c, n] = wu @ (bar_xy * psi[n])

mu_xy = coeff_y[:, 0]
mu_Py = np.array([mu_xy[c] for (c, _, _) in coords])
mu_Pp = np.array([coeff_p[c, 0] for (c, _, _) in coords])
cp1 = coeff_p[c1_idx[:, 0], 1]
cp2 = coeff_p[c1_idx[:, 0], 2]
cy1 = coeff_y[c1_idx[:, 0], 1]
cy2 = coeff_y[c1_idx[:, 0], 2]

def get_rhos_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    return rho_pp, rho_pu, rho_uu, same_pix

def get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, orders):
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * (rho_pp**n)
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * (rho_pu**n)
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

# Full 3x5 Beta-copula Wiener conv1 (orders 1..14)
rhos0 = get_rhos_shift(0, 0)
Spp0, Spy0, Syy0 = get_covs_from_rhos(*rhos0, range(1, N_herm + 1))
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# Build exact 2nd-order nonlinear-gamma-aware post-ReLU 480x480 covariances!
# Model for clean & adapted conv1 activations:
#   a_t[k] = ReLU(Z_t_odd[k]) + Phi(t_t[k]) * q_p[k]   (where Z_t_odd uses all odd orders + Gaussian approx, q_p is order-2)
#   a_h[k] = ReLU(Z_h_odd[k]) + Phi(t_h[k]) * q_y[k]   (where Z_h_odd uses all odd orders + noise, q_y is order-2)
# Check: is Z_odd uncorrelated with q (order 2)? YES! All odd Hermite orders are orthogonal to order 2!
# Wait: what about orders 4, 6... (even >= 4)? They are tiny (<0.05% variance); let's check their size first!
print("Check even>=4 variance fraction in y:", [round(np.sum(coeff_y[c, 4::2]**2)/np.sum(coeff_y[c, 1:]**2), 5) for c in range(3)])
print("Check odd>=3  variance fraction in y:", [round(np.sum(coeff_y[c, 3::2]**2)/np.sum(coeff_y[c, 1:]**2), 5) for c in range(3)])

fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_exact_var(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

def build_quad_aware_conv2_covs(W1_cand, b1_cand, include_quad=True):
    # Separate odd orders (1,3,5,...) and order-2 (2) cleanly!
    odd_orders = list(range(1, N_herm + 1, 2))
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py

    Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
    sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy_o0) * W1_cand, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    Phi_t = ndtr(mu_t / sig_t)
    Phi_h = ndtr(mu_h / sig_h)
    c2_t = H_t[:, 2]  # exact psi_2 coefficient of ReLU(Z_t_odd)
    c2_h = H_h[:, 2]  # exact psi_2 coefficient of ReLU(Z_h_odd)

    # Also compute exact 1st-order mean correction from E[1(Z>0) * q] = (-t*phi(t)/sqrt(2)) * E[psi_2(Z_lin) * q]!
    # Using pure linear part (order 1) for correlation with Z_p / Z_u:
    rho_pp0, rho_pu0, rho_uu0, _ = rhos0
    corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]  # (32, 45)
    corr_Zu_Zh0 = ((W1_cand * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    e_psi2_qp_diag = np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1)
    e_psi2_qy_diag = np.sum(W1_cand * cy2[None, :] * (corr_Zu_Zh0**2), axis=1)
    tt_ = mu_t / sig_t; th_ = mu_h / sig_h
    dmu_t = (-tt_ * np.exp(-0.5 * tt_**2) / np.sqrt(4 * np.pi)) * e_psi2_qp_diag if include_quad else 0.0
    dmu_h = (-th_ * np.exp(-0.5 * th_**2) / np.sqrt(4 * np.pi)) * e_psi2_qy_diag if include_quad else 0.0
    mu_a_t = H_t[:, 0] + dmu_t
    mu_a_h = H_h[:, 0] + dmu_h

    var_at_odd = np.array([relu_exact_var(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah_odd = np.array([relu_exact_var(mu_h[k], sig_h[k])[1] for k in range(32)])

    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            rho_pp, rho_pu, rho_uu, same_pix = get_rhos_shift(2 * dh2, 2 * dw2)
            # Notice: rho_pp[i, j] = Corr(Z_p(s1+sh, i), Z_p(s2, j))
            #         rho_pu[i, j] = Corr(Z_p(s1+sh, i), Z_u(s2, j))
            #         rho_uu[i, j] = Corr(Z_u(s1+sh, i), Z_u(s2, j))
            Spp_o, Spy_o, Syy_o = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, odd_orders)
            Ctt = W1m @ Spp_o @ W1m.T
            Cth = W1m @ Spy_o @ W1_cand.T
            Chh = W1_cand @ Syy_o @ W1_cand.T
            rtt = np.clip(Ctt / np.outer(sig_t, sig_t), -1.0, 1.0)
            rth = np.clip(Cth / np.outer(sig_t, sig_h), -1.0, 1.0)
            rhh = np.clip(Chh / np.outer(sig_h, sig_h), -1.0, 1.0)
            Att = np.zeros((32, 32)); Ath = np.zeros((32, 32)); Ahh = np.zeros((32, 32))
            ptt, pth, phh = rtt.copy(), rth.copy(), rhh.copy()
            for n in range(1, 17):
                Att += np.outer(H_t[:, n], H_t[:, n]) * ptt
                Ath += np.outer(H_t[:, n], H_h[:, n]) * pth
                Ahh += np.outer(H_h[:, n], H_h[:, n]) * phh
                ptt *= rtt; pth *= rth; phh *= rhh
            if dh2 == 0 and dw2 == 0:
                np.fill_diagonal(Att, var_at_odd)
                np.fill_diagonal(Ahh, var_ah_odd)

            if include_quad:
                # Exact order-2 quadratic cross-terms!
                # Let psi2_Zt(s1) be (32,), q_p(s1) be (32,), psi2_Zh(s2) be (32,), q_y(s2) be (32,)
                # E[psi2(Zt(s1)[k1]) * q_y(s2)[k2]] = sum_j W1_cand[k2,j] * cy2[j] * Corr(Zt(s1)[k1], Zu(s2)[j])^2
                # where Corr(Zt(s1)[k1], Zu(s2)[j]) = ((W1m * cp1) @ rho_pu)[k1, j] / sig_t[k1]!
                r_Zt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu) / sig_t[:, None]       # (32, 45)
                r_Zt1_Zp2 = ((W1m * cp1[None, :]) @ rho_pp) / sig_t[:, None]       # (32, 45)
                # For (Zp(s1)[i], Zh(s2)[k2]): Corr(Zp(s1)[i], Zh(s2)[k2]) = sum_j rho_pu[i,j]*cy1[j]*W1_cand[k2,j]/sig_h[k2]
                r_Zp1_Zh2 = (rho_pu @ (W1_cand * cy1[None, :]).T) / sig_h[None, :] # (45, 32)
                r_Zp1_Zt2 = (rho_pp @ (W1m * cp1[None, :]).T) / sig_t[None, :]     # (45, 32)
                r_Zu1_Zh2 = (rho_uu @ (W1_cand * cy1[None, :]).T) / sig_h[None, :] # (45, 32)
                r_Zh1_Zu2 = ((W1_cand * cy1[None, :]) @ rho_uu) / sig_h[:, None]   # (32, 45)

                # Matrices M_{X, Y}[k1, k2] = E[X(s1)[k1] * Y(s2)[k2]]:
                E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_cand * cy2[None, :]).T  # (32, 32)
                E_qp_psi2Zh = (W1m * cp2[None, :]) @ (r_Zp1_Zh2**2)        # (32, 32)
                E_psi2Zt_qp = (r_Zt1_Zp2**2) @ (W1m * cp2[None, :]).T
                E_qp_psi2Zt = (W1m * cp2[None, :]) @ (r_Zp1_Zt2**2)
                E_psi2Zh_qy = (r_Zh1_Zu2**2) @ (W1_cand * cy2[None, :]).T
                E_qy_psi2Zh = (W1_cand * cy2[None, :]) @ (r_Zu1_Zh2**2)

                Spp2, Spy2, Syy2 = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, [2])
                E_qp_qp = W1m @ Spp2 @ W1m.T
                E_qp_qy = W1m @ Spy2 @ W1_cand.T
                E_qy_qy = W1_cand @ Syy2 @ W1_cand.T

                Att += (c2_t[:, None] * Phi_t[None, :]) * E_psi2Zt_qp + (Phi_t[:, None] * c2_t[None, :]) * E_qp_psi2Zt + np.outer(Phi_t, Phi_t) * E_qp_qp
                Ath += (c2_t[:, None] * Phi_h[None, :]) * E_psi2Zt_qy + (Phi_t[:, None] * c2_h[None, :]) * E_qp_psi2Zh + np.outer(Phi_t, Phi_h) * E_qp_qy
                Ahh += (c2_h[:, None] * Phi_h[None, :]) * E_psi2Zh_qy + (Phi_h[:, None] * c2_h[None, :]) * E_qy_psi2Zh + np.outer(Phi_h, Phi_h) * E_qy_qy

            B_tt[(dh2, dw2)] = Att
            B_th[(dh2, dw2)] = Ath
            B_hh[(dh2, dw2)] = Ahh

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

# Build BOTH Gaussian-only (no quad cross-terms) and Quad-aware (exact 2nd-order gamma!) covariances
Stt_q, Sth_q, Shh_q, mu_At_q, mu_Ah_q = build_quad_aware_conv2_covs(W1_wien, b1_wien, include_quad=True)
Stt_g, Sth_g, Shh_g, mu_At_g, mu_Ah_g = build_quad_aware_conv2_covs(W1_wien, b1_wien, include_quad=False)

# Verify joint PSD of the 960x960 matrix!
J_q = np.block([[Stt_q, Sth_q], [Sth_q.T, Shh_q]])
eigs_J = np.linalg.eigvalsh(J_q)
print(f"\nJoint 960x960 quad-aware cov eigvals: min={eigs_J.min():.6f}, max={eigs_J.max():.3f} (PSD check!)")

var_z2_t = np.sum((W2m @ Stt_q) * W2m, axis=1)
tot_z2 = var_z2_t.sum()

def eval_on_quad_truth(W2c, b2c, label):
    cov_mse = np.sum((W2c @ Shh_q) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_q.T) * W2m, axis=1) + var_z2_t
    mean_err = (b2c + W2c @ mu_Ah_q) - (b2 + W2m @ mu_At_q)
    tot_mse = cov_mse + mean_err**2
    vh = np.sum((W2c @ Shh_q) * W2c, axis=1)
    cth = np.sum((W2c @ Sth_q.T) * W2m, axis=1)
    r = cth / np.sqrt(var_z2_t * vh + 1e-12)
    dw = np.linalg.norm(W2c - W2m) / np.linalg.norm(W2m)
    print(f"  [{label:40s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (R^2={1-tot_mse.sum()/tot_z2:.4f}) | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f} | dw={dw:.3f}")

print("\n=== EVALUATION ON EXACT QUAD-GAMMA-AWARE CONV2 TRUTH ===")
eval_on_quad_truth(W2m, b2, "1. Unmodified conv2")
b2_bias = b2 + W2m @ (mu_At_q - mu_Ah_q)
eval_on_quad_truth(W2m, b2_bias, "2. Bias-only conv2_b'")

# Compare Linear-Gauss conv2 Wiener vs Quad-Gamma-Aware conv2 Wiener across lambda!
for lam in [1e-1, 3e-2, 1e-2]:
    W2_g = (W2m @ Sth_g + lam * W2m) @ np.linalg.inv(Shh_g + lam * np.eye(480))
    b2_g = b2 + W2m @ mu_At_g - W2_g @ mu_Ah_g
    eval_on_quad_truth(W2_g, b2_g, f"3. Gauss-ReLU conv2 Wiener lam={lam:.0e}")

    W2_q = (W2m @ Sth_q + lam * W2m) @ np.linalg.inv(Shh_q + lam * np.eye(480))
    b2_q = b2 + W2m @ mu_At_q - W2_q @ mu_Ah_q
    eval_on_quad_truth(W2_q, b2_q, f"4. QUAD-GAMMA conv2 Wiener lam={lam:.0e}")

# 5. ALSO test per-channel active-region (s_k, d_k) optimization with EXACT self-quadratic gamma curvature alpha_k!
# For each conv1 channel k:
#   Z_k = beta1[k] + sig_k * Z
#   Z_hat_raw = beta1[k] + rho_k * sig_k * Z + alpha_k * (Z^2 - 1)/sqrt(2) + sig_err_k * E
# Optimize (s_k, d_k) in Z_hat' = s_k * (Z_hat_raw - beta1[k]) + beta1[k] + d_k to minimize E[(ReLU(Z_hat') - ReLU(Z_k))^2]
# Wait: compare also to per-channel ACTIVE-REGION weight optimization where gamma is linearized at E[u | Z_k > 0]!
z2d, w2d = hermegauss(25); w2d /= np.sqrt(2 * np.pi)
Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, list(range(1, N_herm + 1, 2)))
sig_t0 = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h0 = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
cov_th0 = np.sum((W1m @ Spy_o0) * W1_wien, axis=1)
rho_k0 = cov_th0 / (sig_t0 * sig_h0)
rho_pp0, rho_pu0, rho_uu0, _ = rhos0
corr_Zu_Zt0 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t0[:, None]
corr_Zp_Zt0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t0[:, None]
alpha_k = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zt0**2), axis=1)
           - np.sum(W1m * cp2[None, :] * (corr_Zp_Zt0**2), axis=1))
Spp2_0, Spy2_0, Syy2_0 = get_covs_from_rhos(*rhos0, [2])
var_dq0 = (np.sum((W1_wien @ Syy2_0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy2_0.T) * W1m, axis=1)
           + np.sum((W1m @ Spp2_0) * W1m, axis=1))

s_act = np.ones(32); d_act = np.zeros(32)
mse_before_tot = 0.0; mse_after_tot = 0.0
for k in range(32):
    bk = beta1[k]; sk = sig_t0[k]; shk = sig_h0[k]; rk = rho_k0[k]; ak = alpha_k[k]
    # Note: raw Wiener has E[Z_hat | Z] = bk + (cov_th0[k]/sk) * Z_std + ak * psi_2(Z_std)
    # Wait: residual variance of Z_hat around that is shk^2*(1 - rk^2) + max(var_dq0[k] - ak^2, 0)
    slope_z = cov_th0[k] / sk
    err_var = max(shk**2 - slope_z**2 + max(var_dq0[k] - ak**2, 0.0), 1e-8)
    err_std = np.sqrt(err_var)
    Z_clean = bk + sk * z2d[:, None]
    R_clean = np.maximum(Z_clean, 0.0)
    Z_hat_base = slope_z * z2d[:, None] + ak * (z2d[:, None]**2 - 1.0) / np.sqrt(2.0) + err_std * z2d[None, :]
    W2D = np.outer(w2d, w2d)
    mse_b = np.sum(W2D * (np.maximum(bk + Z_hat_base, 0.0) - R_clean)**2)
    def loss_sd(p):
        s, d = p
        return np.sum(W2D * (np.maximum(bk + d + s * Z_hat_base, 0.0) - R_clean)**2)
    res_sd = minimize(loss_sd, [1.0, 0.0], method='Nelder-Mead')
    s_act[k], d_act[k] = res_sd.x
    mse_before_tot += mse_b
    mse_after_tot += res_sd.fun

print("\n=== PER-CHANNEL POST-ReLU (s_k, d_k) WITH EXACT QUADRATIC GAMMA CURVATURE ===")
print(f"Total post-ReLU conv1 MSE: before={mse_before_tot:.4f} -> after={mse_after_tot:.4f} ({100*(mse_before_tot-mse_after_tot)/mse_before_tot:.2f}% reduction)")
print("Channels with largest s_k change (ch | alpha_k | s_k | d_k):")
for ch in np.argsort(-np.abs(s_act - 1.0))[:10]:
    print(f"  ch {ch:2d}: alpha_k={alpha_k[ch]:+.4f} -> s_k={s_act[ch]:.4f}, d_k={d_act[ch]:+.4f}")
