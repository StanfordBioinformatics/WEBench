# WHY: Audit the exact algebra and magnitudes of the 2nd-order quadratic gamma terms in conv2 to verify whether the 0.0584 -> 0.0381 jump is genuine or an indexing/approximation artifact.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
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

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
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
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0); S_p /= S_p.mean()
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

# AUDIT 1: Check symmetry & magnitude of r_Zt1_Zu2 etc. at dh2=0, dw2=0 AND dh2=1, dw2=0!
odd_orders = list(range(1, N_herm + 1, 2))
Spp_o0, Spy_o0, Syy_o0 = get_covs_from_rhos(*rhos0, odd_orders)
sig_t = np.sqrt(np.sum((W1m @ Spp_o0) * W1m, axis=1))
sig_h = np.sqrt(np.sum((W1_wien @ Syy_o0) * W1_wien, axis=1))
Spp1, Spy1, Syy1 = get_covs_from_rhos(*rhos0, [1])
sig_t1 = np.sqrt(np.sum((W1m @ Spp1) * W1m, axis=1))
sig_h1 = np.sqrt(np.sum((W1_wien @ Syy1) * W1_wien, axis=1))

print("=== AUDIT 1: CHECK SIGN/SYMMETRY OF rho_pu AND MAGNITUDES ===")
print("sig_t (odd) vs sig_t1 (order 1): ratio =", np.round((sig_t/sig_t1)[:6], 4))
print("sig_h (odd) vs sig_h1 (order 1): ratio =", np.round((sig_h/sig_h1)[:6], 4))

# WAIT A SECOND! CHECK E_psi2Zt_qy vs exact diagonal!
rho_pp0, rho_pu0, rho_uu0, _ = rhos0
# Look at line 183: r_Zt1_Zu2 = ((W1m * cp1) @ rho_pu0) / sig_t
# Wait: what is max abs value of r_Zt1_Zu2?!
r_Zt1_Zu2 = ((W1m * cp1[None, :]) @ rho_pu0) / sig_t[:, None]
r_Zp1_Zh2 = (rho_pu0 @ (W1_cand := W1_wien * cy1[None, :]).T) / sig_h[None, :]
r_Zh1_Zu2 = (W1_cand @ rho_uu0) / sig_h[:, None]
print(f"max |r_Zt1_Zu2| = {np.abs(r_Zt1_Zu2).max():.4f}, max |r_Zh1_Zu2| = {np.abs(r_Zh1_Zu2).max():.4f}")

# CHECK THE BUG!! Look at how we computed E_psi2Zt_qy in the previous script!!
# Look at: E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_wien * cy2).T
# Wait: what is the variance of W1m @ Spp2 @ W1m.T vs W1_wien @ Syy2 @ W1_wien.T?!
Spp2, Spy2, Syy2 = get_covs_from_rhos(*rhos0, [2])
E_qp_qp = W1m @ Spp2 @ W1m.T
E_qp_qy = W1m @ Spy2 @ W1_wien.T
E_qy_qy = W1_wien @ Syy2 @ W1_wien.T
E_psi2Zt_qy = (r_Zt1_Zu2**2) @ (W1_wien * cy2[None, :]).T
E_qp_psi2Zh = (W1m * cp2[None, :]) @ (r_Zp1_Zh2**2)
E_psi2Zh_qy = (r_Zh1_Zu2**2) @ (W1_wien * cy2[None, :]).T
print(f"\nTrace(E_qp_qp) = {np.trace(E_qp_qp):.4f}")
print(f"Trace(E_qy_qy) = {np.trace(E_qy_qy):.4f}")
print(f"Trace(E_qp_qy) = {np.trace(E_qp_qy):.4f}")
print(f"Frob norm(E_psi2Zt_qy) = {np.linalg.norm(E_psi2Zt_qy):.4f}")
print(f"Frob norm(E_qp_psi2Zh) = {np.linalg.norm(E_qp_psi2Zh):.4f}")
print(f"Frob norm(E_psi2Zh_qy) = {np.linalg.norm(E_psi2Zh_qy):.4f}")

# WAIT A SECOND!! CHECK THE SIGN OF E_qp_qy AND E_psi2Zt_qy FOR A SINGLE CHANNEL (e.g. ch 7 and ch 23)!!
for ch in [7, 23, 2, 16]:
    print(f"  ch {ch:2d}: E[qp^2]={E_qp_qp[ch,ch]:.4f}, E[qy^2]={E_qy_qy[ch,ch]:.4f}, E[qp*qy]={E_qp_qy[ch,ch]:+.4f} | "
          f"E[psi2Zt*qy]={E_psi2Zt_qy[ch,ch]:+.4f}, E[qp*psi2Zh]={E_qp_psi2Zh[ch,ch]:+.4f}, E[psi2Zh*qy]={E_psi2Zh_qy[ch,ch]:+.4f}")

# OH!! WAIT A SECOND!! LOOK AT E_qp_qy AND E_psi2Zt_qy vs THE ORDER-2 TERM WE ALREADY HAD!!
# Check: at dh2=0, dw2=0, compare W2m @ B_tt_odd @ W2m.T vs W2m @ B_tt_quad @ W2m.T!
# And check WHY Gauss-ReLU had 0.0584 vs Quad-Gamma 0.0381!
# Compute exact 1D/2D Monte-Carlo-FREE Gauss-Hermite check on ONE scalar variable!
# Let Z ~ N(0, 1), q_p = +0.06 * psi2(Z), q_y = -0.10 * psi2(Z).
# Compare exact Cov(ReLU(Z + q_p), ReLU(Z + q_y)) via 1D quadrature vs our formula!
print("\n=== AUDIT 2: EXACT 1D QUADRATURE CHECK OF ReLU(Z + q) FORMULA ===")
z1d, w1d = hermegauss(61); w1d /= np.sqrt(2 * np.pi)
for mu_t, qp_c, qy_c in [(0.0, +0.06, -0.10), (+0.1, +0.05, -0.13), (-0.1, -0.05, +0.16)]:
    psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
    a_t = np.maximum(mu_t + z1d + qp_c * psi2_z, 0.0)
    a_h = np.maximum(mu_t + z1d + qy_c * psi2_z, 0.0)
    mt = w1d @ a_t; mh = w1d @ a_h
    vt = w1d @ (a_t - mt)**2
    vh = w1d @ (a_h - mh)**2
    cth = w1d @ ((a_t - mt) * (a_h - mh))
    # Compare against our formula: a_t ≈ ReLU(mu + z) + Phi(mu)*qp_c*psi2_z
    Phi = ndtr(mu_t); phi = np.exp(-0.5*mu_t**2)/np.sqrt(2*np.pi)
    c2 = phi / np.sqrt(2.0)
    a_t_0 = np.maximum(mu_t + z1d, 0.0)
    m0 = w1d @ a_t_0; v0 = w1d @ (a_t_0 - m0)**2
    # Our approx formula (with Phi factor):
    vt_f = v0 + 2 * c2 * Phi * qp_c + (Phi**2) * qp_c**2
    vh_f = v0 + 2 * c2 * Phi * qy_c + (Phi**2) * qy_c**2
    cth_f = v0 + c2 * Phi * (qp_c + qy_c) + (Phi**2) * qp_c * qy_c
    # Exact 1st-order Taylor for SAME variable (ReLU(Z)*1(Z>0) = ReLU(Z) -> factor 1.0 on cross-term, factor Phi on q^2!):
    vt_ex1 = v0 + 2 * c2 * qp_c + Phi * qp_c**2
    vh_ex1 = v0 + 2 * c2 * qy_c + Phi * qy_c**2
    cth_ex1 = v0 + c2 * (qp_c + qy_c) + Phi * qp_c * qy_c
    print(f"  mu={mu_t:+.1f}, qp={qp_c:+.2f}, qy={qy_c:+.2f}:")
    print(f"    EXACT 1D quad:  vt={vt:.5f}, vh={vh:.5f}, cth={cth:.5f}, MSE={vt+vh-2*cth:.6f}")
    print(f"    Prev Phi form:  vt={vt_f:.5f}, vh={vh_f:.5f}, cth={cth_f:.5f}, MSE={vt_f+vh_f-2*cth_f:.6f}")
    print(f"    Exact 1st-ord:  vt={vt_ex1:.5f}, vh={vh_ex1:.5f}, cth={cth_ex1:.5f}, MSE={vt_ex1+vh_ex1-2*cth_ex1:.6f}")

# AUDIT 3: Check ALSO opposite-sign pair a_1 = ReLU(+Z + q_y), a_2 = ReLU(-Z - q_y)!
print("\n=== AUDIT 3: EXACT 1D QUADRATURE FOR OPPOSITE PAIR (ch 7 vs ch 23) ===")
psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
qp_c, qy_c = +0.06, -0.12
# True: a_pos = ReLU(+Z + qp), a_neg = ReLU(-Z - qp)
# Adapted: ah_pos = ReLU(+Z + qy), ah_neg = ReLU(-Z - qy)
ap = np.maximum(z1d + qp_c * psi2_z, 0.0)
an = np.maximum(-z1d - qp_c * psi2_z, 0.0)
ahp = np.maximum(z1d + qy_c * psi2_z, 0.0)
ahn = np.maximum(-z1d - qy_c * psi2_z, 0.0)
# Notice: ap - an = Z + qp_c * psi2_z!
# Can linear comb of [ahp, ahn, 1] reconstruct ap - an?!
X = np.column_stack([ahp, ahn, np.ones_like(z1d)])
y_targ = ap - an
Xw = X * np.sqrt(w1d)[:, None]; yw = y_targ * np.sqrt(w1d)
coef, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
mse_raw = w1d @ ((ahp - ahn) - y_targ)**2
mse_opt = w1d @ (X @ coef - y_targ)**2
print(f"  Target = ap - an = Z + {qp_c}*psi2(Z), raw (ahp - ahn) = Z + {qy_c}*psi2(Z):")
print(f"  Raw MSE = {mse_raw:.6f}, Optimal linear(ahp, ahn, 1) MSE = {mse_opt:.6f} ({100*(mse_raw-mse_opt)/mse_raw:.1f}% reduction!)")
print(f"  Optimal weights on [ahp, ahn, 1]: {np.round(coef, 4)} (notice ahp > 1, ahn > -1 -> adds +{0.5*(coef[0]+coef[1]):.3f}*(ahp+ahn)!)")
# Compare with what our PREVIOUS formula (with Phi=0.5 factor) predicted for Cov(ap, ahn)!!
c_ap_ahn_exact = w1d @ ((ap - w1d@ap) * (ahn - w1d@ahn))
# Under prev formula: ReLU(+Z) and ReLU(-Z) have rho=-1, so c2*c2*(-1)^2 = +c2^2;
# and cross term: c2 * Phi * (-qy_c) + Phi * c2 * (+qp_c) + Phi^2 * qp_c * (-qy_c)
c2 = 1.0 / np.sqrt(4 * np.pi)
v_ap_an_0 = w1d @ ((np.maximum(z1d,0) - 1/np.sqrt(2*np.pi)) * (np.maximum(-z1d,0) - 1/np.sqrt(2*np.pi)))
c_ap_ahn_prev = v_ap_an_0 + c2 * 0.5 * (-qy_c) + 0.5 * c2 * (+qp_c) + 0.25 * qp_c * (-qy_c)
print(f"  Cov(ap, ahn): exact={c_ap_ahn_exact:+.6f}, prev_Phi_formula={c_ap_ahn_prev:+.6f} (HUGE DIFFERENCE? {abs(c_ap_ahn_exact - c_ap_ahn_prev):.6f})")
