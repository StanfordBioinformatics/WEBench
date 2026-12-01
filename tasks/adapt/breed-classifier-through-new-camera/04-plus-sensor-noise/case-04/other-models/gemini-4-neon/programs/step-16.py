# WHY: Verify the exact Stein's Lemma formula for E[ReLU(Z1)*1(Z2>0)*psi2(U)] against 2D quadrature and compute the bug-free exact 2nd-order nonlinear-gamma-aware conv2 Wiener solution.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, multivariate_normal
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

# 1. Self-test the exact Stein formula against 2D Gauss-Hermite quadrature!
def stein_relu_ind_psi2(t1, t2, rho, r1, r2):
    # Computes exact E[ReLU(t1 + X1) * 1(t2 + X2 > 0) * psi2(U)]
    # Handles scalar or broadcastable arrays!
    eps = 1e-9
    rho_c = np.clip(rho, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rho_c**2)
    phi1 = np.exp(-0.5 * t1**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2**2) / np.sqrt(2 * np.pi)
    m1 = t2 - rho_c * t1
    m2 = t1 - rho_c * t2
    Phi_m1 = ndtr(m1 / s)
    Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2 * (m2 * Phi_m2 + s * phi_m2) - rho_c * Phi_m2)
    return (r1**2 * A + 2.0 * r1 * r2 * B + r2**2 * C) / np.sqrt(2.0)

print("=== SELF-TEST: EXACT STEIN FORMULA vs 2D QUADRATURE ===")
zg, wg = hermegauss(55); wg /= np.sqrt(2 * np.pi)
W2G = np.outer(wg, wg)
X1 = zg[:, None]
for (t1, t2, rho, r1, r2) in [
    (0.0, 0.0, 0.0, 0.8, 0.3),
    (0.2, -0.3, 0.7, 0.6, 0.5),
    (-0.4, 0.5, -0.8, 0.7, -0.6),
    (0.1, -0.1, -0.999, 0.9, -0.9),
    (0.1, 0.1, 0.999, 0.9, 0.9),
    (0.0, 0.0, 0.999999, 1.0, 1.0),
    (0.0, 0.0, -0.999999, 1.0, -1.0),
]:
    X2 = rho * X1 + np.sqrt(max(1.0 - rho**2, 0.0)) * zg[None, :]
    # E[psi2(U) | X1, X2] for valid (r1, r2) with U = a*X1 + b*X2 + c*xi
    # Note: if |rho| near 1, construct valid U directly via a*X1 + b*Z_orth
    Z_orth = zg[None, :]
    a_u = r1
    b_u = (r2 - rho * r1) / np.sqrt(max(1.0 - rho**2, 1e-12)) if abs(rho) < 0.9999 else 0.0
    if a_u**2 + b_u**2 > 1.0:
        sc = 0.99 / np.sqrt(a_u**2 + b_u**2)
        a_u *= sc; b_u *= sc; r1 *= sc; r2 *= sc
    # E[psi2(U) | X1, Z_orth] = ((a*X1 + b*Z_orth)^2 - (a^2 + b^2)) / sqrt(2)
    e_psi2 = ((a_u * X1 + b_u * Z_orth)**2 - (a_u**2 + b_u**2)) / np.sqrt(2.0)
    f_val = np.maximum(t1 + X1, 0.0) * (t2 + X2 > 0.0)
    quad_val = np.sum(W2G * f_val * e_psi2)
    stein_val = stein_relu_ind_psi2(t1, t2, rho, r1, r2)
    print(f"  t=({t1:+.1f},{t2:+.1f}) rho={rho:+.4f} r=({r1:+.2f},{r2:+.2f}): quad={quad_val:+.6f}, stein={stein_val:+.6f}, err={abs(quad_val-stein_val):.2e}")

# Also test bivariate orthant probability P(t1+X1>0, t2+X2>0) via fast Plackett/Mehler sum!
# Wait: 1(t+X>0) has exact Hermite coeffs: g_0 = Phi(t), g_n = phi(t) * He_{n-1}(-t) / sqrt(n!) for n >= 1!
# Let's check accuracy of Hermite orthant P12 (N=24) + exact boundary at |rho|=1!
fact24 = np.array([math.factorial(n) for n in range(25)], dtype=float)
def ind_hc(t, N_max=24):
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    g = np.zeros(N_max + 1)
    g[0] = ndtr(t)
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(1, N_max + 1):
        g[n] = phi_t * He_mt[n - 1] / np.sqrt(fact24[n])
    return g

# 2. Now rebuild the EXACT Stein-based 2nd-order nonlinear-gamma-aware conv2 covariances!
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

def get_rhos_shift(sh=0, sw=0):
    dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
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
    if 1 in orders: Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

rhos0 = get_rhos_shift(0, 0)
Spp0, Spy0, Syy0 = get_covs_from_rhos(*rhos0, range(1, N_herm + 1))
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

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

# Helper: compute exact cross-matrix M[k1, k2] = E[ReLU(Z1[k1]) * 1(Z2[k2]>0) * q2[k2]] - E[ReLU(Z1[k1])] * E[1(Z2[k2]>0)*q2[k2]]
# where q2[k2] = sum_j W2_q[k2, j] * psi2(U_j)
# By Stein: E[ReLU(mu1+s1*X1) * 1(mu2+s2*X2>0) * q2]
#         = (s1 / sqrt(2)) * [ A * sum_j W2_q[k2,j] r1[k1,j]^2
#                            + 2*B * sum_j W2_q[k2,j] r1[k1,j] r2[k2,j]
#                            + C * sum_j W2_q[k2,j] r2[k2,j]^2 ] !!
# Notice ALL THREE SUMS OVER j ARE SIMPLE (32x45) @ (45x32) MATRIX MULTIPLIES!! FAST & EXACT!!
def exact_stein_cross(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    # t1, s1: (32,), t2: (32,), rho12: (32, 32)
    # r_X1_U: (32, 45) = Corr(X1(s1)[k1], U(s2)[j])
    # r_X2_U: (32, 45) = Corr(X2(s2)[k2], U(s2)[j])  (at zero relative shift between X2 and U!)
    # Wq2:    (32, 45) = weights of q2[k2] on psi2(U(s2)[j])
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c
    m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s)
    Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)

    # Sum over j:
    # S_r1sq[k1, k2] = sum_j r1[k1, j]^2 * Wq2[k2, j]
    S_r1sq = (r_X1_U**2) @ Wq2.T
    # S_r1r2[k1, k2] = sum_j r1[k1, j] * (r2[k2, j] * Wq2[k2, j])
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    # S_r2sq[k1, k2] = sum_j r2[k2, j]^2 * Wq2[k2, j]  (depends only on k2!)
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]

    raw_expect = (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq)
    # Subtract product of means: E[ReLU(Z1)] * E[1(Z2>0)*q2]
    return raw_expect - np.outer(mu_R1, dmu_2)

def orthant_prob(t1, t2, rho12, G1, G2):
    # Fast Mehler sum for P(t1+X1>0, t2+X2>0) = sum_{n=0}^{24} G1[:,n] G2[:,n] rho^n
    P = np.outer(G1[:, 0], G2[:, 0])
    rp = rho12.copy()
    for n in range(1, G1.shape[1]):
        P += np.outer(G1[:, n], G2[:, n]) * rp
        rp = rp * rho12
    # Exact boundary for |rho| >= 0.9999
    P = np.where(rho12 >= 0.9999, np.minimum(G1[:, 0:1], G2[:, 0:1].T), P)
    P = np.where(rho12 <= -0.9999, np.maximum(G1[:, 0:1] + G2[:, 0:1].T - 1.0, 0.0), P)
    return np.clip(P, 0.0, 1.0)

def build_exact_stein_conv2_covs(W1_cand, b1_cand):
    odd_orders = list(range(1, N_herm + 1, 2))
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1_cand + W1_cand @ mu_Py

    Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
    sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1_cand @ Syy_o0) * W1_cand, axis=1))
    t_t = mu_t / sig_t
    t_h = mu_h / sig_h
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    G_t = np.array([ind_hc(t_t[k], 24) for k in range(32)])
    G_h = np.array([ind_hc(t_h[k], 24) for k in range(32)])

    # Exact 1st-order mean shift dmu = E[1(Z>0) * q] = (-t*phi(t)/sqrt(2)) * E[psi2(X) * q]
    rho_pp0, rho_pu0, rho_uu0, _ = rhos0
    r_Xt0_Zp0 = ((W1m * cp1[None, :]) @ rho_pp0) / sig_t[:, None]
    r_Xh0_Zu0 = ((W1_cand * cy1[None, :]) @ rho_uu0) / sig_h[:, None]
    Wq_p = W1m * cp2[None, :]
    Wq_y = W1_cand * cy2[None, :]
    dmu_t = (-t_t * np.exp(-0.5 * t_t**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xt0_Zp0**2) * Wq_p, axis=1)
    dmu_h = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh0_Zu0**2) * Wq_y, axis=1)
    mu_a_t = H_t[:, 0] + dmu_t
    mu_a_h = H_h[:, 0] + dmu_h

    var_at_odd = np.array([relu_exact_var(mu_t[k], sig_t[k])[1] for k in range(32)])
    var_ah_odd = np.array([relu_exact_var(mu_h[k], sig_h[k])[1] for k in range(32)])

    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            rho_pp, rho_pu, rho_uu, same_pix = get_rhos_shift(2 * dh2, 2 * dw2)
            # Also need rho_up(sh) = Corr(Z_u(s1+sh), Z_p(s2)) = rho_pu(-sh).T!
            _, rho_pu_neg, _, _ = get_rhos_shift(-2 * dh2, -2 * dw2)
            rho_up = rho_pu_neg.T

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

            # Exact Stein cross terms:
            # 1) Cov(ReLU(Zt1), 1(Zh2>0)*qy2):
            r_Xt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu) / sig_t[:, None]
            T_Rt1_qy2 = exact_stein_cross(t_t, sig_t, t_h, rth, r_Xt1_Zu2, r_Xh0_Zu0, Wq_y, H_t[:, 0], dmu_h)
            # 2) Cov(1(Zt1>0)*qp1, ReLU(Zh2)) = transpose of Cov(ReLU(Zh2), 1(Zt1>0)*qp1)!
            #    For Zh(s2) and Zp(s1): Corr(Xh(s2)[k2], Zp(s1)[i]) = sum_j W1_cand[k2,j]*cy1[j]*Corr(Zu(s2)[j], Zp(s1)[i])/sig_h[k2]
            #    Since Corr(Zp(s1)[i], Zu(s2)[j]) = rho_pu[i, j], Corr(Zu(s2)[j], Zp(s1)[i]) = rho_pu.T[j, i]!
            r_Xh2_Zp1 = ((W1_cand * cy1[None, :]) @ rho_pu.T) / sig_h[:, None]
            T_qp1_Rh2 = exact_stein_cross(t_h, sig_h, t_t, rth.T, r_Xh2_Zp1, r_Xt0_Zp0, Wq_p, H_h[:, 0], dmu_t).T

            # Same for tt:
            r_Xt1_Zp2 = ((W1m * cp1[None, :]) @ rho_pp) / sig_t[:, None]
            r_Xt2_Zp1 = ((W1m * cp1[None, :]) @ rho_pp.T) / sig_t[:, None]
            T_Rt1_qp2 = exact_stein_cross(t_t, sig_t, t_t, rtt, r_Xt1_Zp2, r_Xt0_Zp0, Wq_p, H_t[:, 0], dmu_t)
            T_qp1_Rt2 = exact_stein_cross(t_t, sig_t, t_t, rtt.T, r_Xt2_Zp1, r_Xt0_Zp0, Wq_p, H_t[:, 0], dmu_t).T

            # Same for hh:
            r_Xh1_Zu2 = ((W1_cand * cy1[None, :]) @ rho_uu) / sig_h[:, None]
            r_Xh2_Zu1 = ((W1_cand * cy1[None, :]) @ rho_uu.T) / sig_h[:, None]
            T_Rh1_qy2 = exact_stein_cross(t_h, sig_h, t_h, rhh, r_Xh1_Zu2, r_Xh0_Zu0, Wq_y, H_h[:, 0], dmu_h)
            T_qy1_Rh2 = exact_stein_cross(t_h, sig_h, t_h, rhh.T, r_Xh2_Zu1, r_Xh0_Zu0, Wq_y, H_h[:, 0], dmu_h).T

            # Order-2 x Order-2 gate-weighted terms: P(Z1>0, Z2>0) * E[q1 q2] - dmu1 * dmu2
            Spp2, Spy2, Syy2 = get_covs_from_rhos(rho_pp, rho_pu, rho_uu, same_pix, [2])
            P_tt = orthant_prob(t_t, t_t, rtt, G_t, G_t)
            P_th = orthant_prob(t_t, t_h, rth, G_t, G_h)
            P_hh = orthant_prob(t_h, t_h, rhh, G_h, G_h)

            Att += T_Rt1_qp2 + T_qp1_Rt2 + P_tt * (W1m @ Spp2 @ W1m.T) - np.outer(dmu_t, dmu_t)
            Ath += T_Rt1_qy2 + T_qp1_Rh2 + P_th * (W1m @ Spy2 @ W1_cand.T) - np.outer(dmu_t, dmu_h)
            Ahh += T_Rh1_qy2 + T_qy1_Rh2 + P_hh * (W1_cand @ Syy2 @ W1_cand.T) - np.outer(dmu_h, dmu_h)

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

Stt_s, Sth_s, Shh_s, mu_At_s, mu_Ah_s = build_exact_stein_conv2_covs(W1_wien, b1_wien)
J_s = np.block([[Stt_s, Sth_s], [Sth_s.T, Shh_s]])
eigs_Js = np.linalg.eigvalsh(J_s)
print(f"\nExact Stein 960x960 joint cov eigvals: min={eigs_Js.min():.6f}, max={eigs_Js.max():.3f}")
# Check symmetry of Stt_s and Shh_s
print(f"Symmetry check: max|Stt-Stt.T|={np.abs(Stt_s - Stt_s.T).max():.2e}, max|Shh-Shh.T|={np.abs(Shh_s - Shh_s.T).max():.2e}")

var_z2_t = np.sum((W2m @ Stt_s) * W2m, axis=1)
tot_z2 = var_z2_t.sum()

def eval_stein(W2c, b2c, label):
    cov_mse = np.sum((W2c @ Shh_s) * W2c, axis=1) - 2 * np.sum((W2c @ Sth_s.T) * W2m, axis=1) + var_z2_t
    mean_err = (b2c + W2c @ mu_Ah_s) - (b2 + W2m @ mu_At_s)
    tot_mse = cov_mse + mean_err**2
    vh = np.sum((W2c @ Shh_s) * W2c, axis=1)
    cth = np.sum((W2c @ Sth_s.T) * W2m, axis=1)
    r = cth / np.sqrt(var_z2_t * vh + 1e-12)
    dw = np.linalg.norm(W2c - W2m) / np.linalg.norm(W2m)
    print(f"  [{label:42s}] rel_MSE={tot_mse.sum()/tot_z2:.4f} (R^2={1-tot_mse.sum()/tot_z2:.4f}) | mean_r={r.mean():.4f} | std_rat={np.sqrt(vh/var_z2_t).mean():.3f} | dw={dw:.3f}")

print("\n=== EVALUATION ON BUG-FREE EXACT STEIN CONV2 TRUTH ===")
eval_stein(W2m, b2, "1. Unmodified conv2")
eval_stein(W2m, b2 + W2m @ (mu_At_s - mu_Ah_s), "2. Bias-only conv2_b'")
for lam in [3e-1, 1e-1, 3e-2, 1e-2]:
    W2_s = (W2m @ Sth_s + lam * W2m) @ np.linalg.inv(Shh_s + lam * np.eye(480))
    b2_s = b2 + W2m @ mu_At_s - W2_s @ mu_Ah_s
    eval_stein(W2_s, b2_s, f"3. EXACT STEIN QUAD-GAMMA conv2 lam={lam:.0e}")

# Also inspect what W2_s - W2m is actually doing to ch 7 (+G) and ch 23 (-G)!
W2_s01 = (W2m @ Sth_s + 0.1 * W2m) @ np.linalg.inv(Shh_s + 0.1 * np.eye(480))
dW2 = (W2_s01 - W2m).reshape(64, 32, 5, 3)
print("\nTop 8 conv1 channels by relative weight change ||dW2[:,k]||/||W2[:,k]|| (lam=0.1):")
rel_dw = [np.linalg.norm(dW2[:, k]) / np.linalg.norm(w2[:, k]) for k in range(32)]
for k in np.argsort(-np.array(rel_dw))[:8]:
    # Check effective scalar scale factor <W2_new[:,k], W2[:,k]> / ||W2[:,k]||^2
    sc_k = np.sum(W2_s01.reshape(64, 32, 5, 3)[:, k] * w2[:, k]) / np.sum(w2[:, k]**2)
    print(f"  conv1 ch {k:2d}: rel_dW2={rel_dw[k]:.3f}, proj_scale={sc_k:.3f}")
