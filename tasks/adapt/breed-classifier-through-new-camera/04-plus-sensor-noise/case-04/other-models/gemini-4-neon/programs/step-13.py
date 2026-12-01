# WHY: Analytically quantify the 2nd-order nonlinear gamma error in conv1 and conv2 (both per-channel active-region linearization and conv2 quadratic cancellation via existing conv1 ReLU pairs) plus conv2->conv3 mean shift.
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

# 1. Weight-inferred prior (same exact Model A + conv2_b scale)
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

def get_covs_shift(sh=0, sw=0, max_order=N_herm):
    dh_s = (dh_idx + sh) % N_grid
    dw_s = (dw_idx + sw) % N_grid
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    rp, rpu, ru = rho_pp.copy(), rho_pu.copy(), rho_uu.copy()
    for n in range(1, max_order + 1):
        Spp += coeff_p[c1_idx, n] * coeff_p[c2_idx, n] * rp
        Spy += coeff_p[c1_idx, n] * coeff_y[c2_idx, n] * rpu
        Syy += coeff_y[c1_idx, n] * coeff_y[c2_idx, n] * ru
        rp *= rho_pp; rpu *= rho_pu; ru *= rho_uu
    same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
    Syy = Syy + np.where(same_pix, noise_var_xy[c1_idx], 0.0)
    return Spp, Spy, Syy

Spp0, Spy0, Syy0 = get_covs_shift(0, 0)
Spp1, Spy1, Syy1 = get_covs_shift(0, 0, max_order=1)  # linear-only Hermite
W1_wien = W1m @ Spy0 @ np.linalg.inv(Syy0)
b1_wien = b1 + W1m @ mu_Pp - W1_wien @ mu_Py

# 2. Exact 2nd-order Hermite gamma error breakdown for each conv1 channel!
# For each channel k:
#   q_y_k = sum_i W1_wien[k, i] * coeff_y[c_i, 2] * psi_2(Z_u[i])
#   q_p_k = sum_i W1m[k, i]     * coeff_p[c_i, 2] * psi_2(Z_p[i])
# Error in order-2 Hermite space: dq_k = q_y_k - q_p_k!
# Its variance is: Var(dq_k) = v_yy2 - 2*v_py2 + v_pp2, using rho^2!
rho_pp0 = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
rho_pu0 = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
rho_uu0 = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)

Spp2 = coeff_p[c1_idx, 2] * coeff_p[c2_idx, 2] * (rho_pp0**2)
Spy2 = coeff_p[c1_idx, 2] * coeff_y[c2_idx, 2] * (rho_pu0**2)
Syy2 = coeff_y[c1_idx, 2] * coeff_y[c2_idx, 2] * (rho_uu0**2)

var_dq = (np.sum((W1_wien @ Syy2) * W1_wien, axis=1)
          - 2 * np.sum((W1_wien @ Spy2.T) * W1m, axis=1)
          + np.sum((W1m @ Spp2) * W1m, axis=1))
var_tot = np.sum((W1m @ Spp0) * W1m, axis=1)
tot_mse = (np.sum((W1_wien @ Syy0) * W1_wien, axis=1)
           - 2 * np.sum((W1_wien @ Spy0.T) * W1m, axis=1)
           + var_tot)

# How much of dq_k aligns with psi_2(Z_1_k_lin) (same-channel curvature -> fixable by per-channel linearization)?
# Let Z_k_lin = sum_i W1m[k, i] * coeff_p[c_i, 1] * Z_p[i] / sig_k_lin (unit normal!).
# Corr(Z_u[j], Z_k_lin) = sum_i W1m[k, i] * coeff_p[c_i, 1] * rho_pu0[i, j] / sig_k_lin
# Corr(Z_p[j], Z_k_lin) = sum_i W1m[k, i] * coeff_p[c_i, 1] * rho_pp0[i, j] / sig_k_lin
# Then E[dq_k * psi_2(Z_k_lin)] = sum_j W1_wien[k, j]*coeff_y[c_j, 2]*Corr(Z_u[j], Z_k_lin)^2
#                                - sum_j W1m[k, j]*coeff_p[c_j, 2]*Corr(Z_p[j], Z_k_lin)^2 !
sig_k_lin = np.sqrt(np.sum((W1m @ Spp1) * W1m, axis=1))
cp1 = coeff_p[c1_idx[:, 0], 1]  # (45,)
cy2 = coeff_y[c1_idx[:, 0], 2]  # (45,)
cp2 = coeff_p[c1_idx[:, 0], 2]  # (45,)

corr_Zu_Zk = ((W1m * cp1[None, :]) @ rho_pu0) / sig_k_lin[:, None]  # (32, 45)
corr_Zp_Zk = ((W1m * cp1[None, :]) @ rho_pp0) / sig_k_lin[:, None]  # (32, 45)
align_self = (np.sum(W1_wien * cy2[None, :] * (corr_Zu_Zk**2), axis=1)
              - np.sum(W1m * cp2[None, :] * (corr_Zp_Zk**2), axis=1))

print("=== 2ND-ORDER (QUADRATIC) GAMMA ERROR BREAKDOWN ACROSS 32 CONV1 CHANNELS ===")
print(f"Total conv1 rel_MSE = {tot_mse.sum()/var_tot.sum():.4f}")
print(f"Total 2nd-order gamma rel_MSE (var_dq / var_tot) = {var_dq.sum()/var_tot.sum():.4f} ({100*var_dq.sum()/tot_mse.sum():.1f}% of total conv1 MSE)")
print(f"Portion aligned with self psi_2(Z_k)             = {np.sum(align_self**2)/var_tot.sum():.4f} ({100*np.sum(align_self**2)/var_dq.sum():.1f}% of quad gamma MSE)")
print("\nTop 12 channels by quadratic gamma error (ch | tot_rel_mse | quad_frac_of_sig | self_aligned_frac | align_sign):")
for ch in np.argsort(-var_dq)[:12]:
    print(f"  ch {ch:2d} | tot_mse/v={tot_mse[ch]/var_tot[ch]:.4f} | quad/v={var_dq[ch]/var_tot[ch]:.4f} | self_quad/v={align_self[ch]**2/var_tot[ch]:.4f} | align={align_self[ch]:+.4f} | b1={b1[ch]:+.2f}")

# 3. HOW MUCH OF dq_k (AT CONV1) IS IN THE SPAN OF ALL 32 CONV1's psi_2(Z_hat_j) (i.e. CANCELABLE BY CONV2!!)?
# Compute the 32x32 cross-covariance between dq_k and psi_2(Z_hat_j_lin) at zero shift (dh2=dw2=0)!
# Notice: Z_hat_j_lin = sum_i W1_wien[j, i] * coeff_y[c_i, 1] * Z_u[i] / sig_hj_lin (plus noise)
# Let's include noise in sig_hj_tot so Corr(Z_u[i], Z_hat_j_lin) is exact!
cy1 = coeff_y[c1_idx[:, 0], 1]
sig_hj_lin = np.sqrt(np.sum((W1_wien @ Syy1) * W1_wien, axis=1))
corr_Zu_Zh = ((W1_wien * cy1[None, :]) @ rho_uu0) / sig_hj_lin[:, None]  # (32, 45)
corr_Zp_Zh = ((W1_wien * cy1[None, :]) @ rho_pu0.T) / sig_hj_lin[:, None]  # (32, 45)
# Cov(dq_k, psi_2(Z_hat_j_lin)) -> (32, 32) matrix:
Cov_dq_psi2h = (W1_wien * cy2[None, :]) @ (corr_Zu_Zh**2).T - (W1m * cp2[None, :]) @ (corr_Zp_Zh**2).T
# Cov(psi_2(Z_hat_i_lin), psi_2(Z_hat_j_lin)) = Corr(Z_hat_i_lin, Z_hat_j_lin)^2!
C_hh_lin = W1_wien @ Syy1 @ W1_wien.T
rho_hh_lin = C_hh_lin / np.outer(sig_hj_lin, sig_hj_lin)
G_psi2 = rho_hh_lin**2
# Fraction of var_dq explainable by linear combination of psi_2(Z_hat_0..31):
explained = np.sum((Cov_dq_psi2h @ np.linalg.inv(G_psi2 + 1e-4 * np.eye(32))) * Cov_dq_psi2h, axis=1)
print(f"\nFraction of conv1 quad gamma MSE in span of {{psi_2(Z_hat_0..31)}} (same spatial pos): {explained.sum()/var_dq.sum():.3f} ({explained.sum()/var_tot.sum():.4f} of tot sig)")
print(f"  Wait: how much of dq_k is just pure global RGB brightness psi_2(Z_u)? Check top 3 eigvals of Cov(dq, dq):")
Cov_dq_dq = W1_wien @ Syy2 @ W1_wien.T - W1_wien @ Spy2.T @ W1m.T - W1m @ Spy2 @ W1_wien.T + W1m @ Spp2 @ W1m.T
evals_dq = np.linalg.eigvalsh(Cov_dq_dq)[::-1]
print("  Top 8 eigenvalues of Cov(dq, dq):", np.round(evals_dq[:8], 5), "sum=", round(evals_dq.sum(), 5))
print("  Top 3 capture {:.1f}% of all quadratic gamma variance!".format(100 * evals_dq[:3].sum() / evals_dq.sum()))

# 4. CHECK CONV2 -> CONV3 MEAN SHIFT!
# Earlier we saw at conv2 (with bias-compensated conv2_b' or full 480x480 Wiener):
#   std_rat of z2 is 0.966 to 0.974!
# Let's compute the exact E[ReLU(z2_hat)] - E[ReLU(z2_true)] and its bias impact on conv3_b!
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

# Approximate true beta2 = b2 + w2_dc @ mu_a1_true, sig_z2_true from earlier (0.888 median), std_rat ~ 0.966
sig_z1_t = np.sqrt(var_tot)
mu_a1_t = np.array([relu_hc(beta1[k], sig_z1_t[k], 2)[0] for k in range(32)])
beta2 = b2 + w2_dc @ mu_a1_t  # estimated BN beta of conv2 (mean ~ -0.06, std ~ 0.07)
# Wait: for a typical conv2 channel with sig_z2_t = 0.888 and std_rat = 0.966:
sz2_t = 0.888
sz2_h = 0.888 * 0.966
mu_a2_t = np.array([relu_hc(beta2[m], sz2_t, 2)[0] for m in range(64)])
mu_a2_h = np.array([relu_hc(beta2[m], sz2_h, 2)[0] for m in range(64)])
bias_shift_z3 = w3_dc @ (mu_a2_t - mu_a2_h)
print("\n=== CONV2 -> CONV3 POST-ReLU MEAN SHIFT ===")
print(f"mu_a2_hat - mu_a2_true: mean={(mu_a2_h - mu_a2_t).mean():+.4f}")
print(f"Implied conv3 pre-act bias error: mean={bias_shift_z3.mean():+.4f}, std={bias_shift_z3.std():.4f}, max_abs={np.abs(bias_shift_z3).max():.4f}")
