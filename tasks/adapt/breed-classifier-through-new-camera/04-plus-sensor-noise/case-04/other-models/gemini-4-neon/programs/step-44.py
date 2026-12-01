# WHY: Verify the strictly-PSD 32x32 Stein nonlinear-gamma correction matrix U against exact 1D quadrature (Audit 3), then compute and inspect U on top of both cand9_mix and LinGamma+Mix (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

# 1. SELF-TEST OF (I + U) ON EXACT 1D AUDIT 3!
# Audit 3: clean ap = ReLU(+Z + qp*psi2), an = ReLU(-Z - qp*psi2) with qp=+0.06
#          adapted ahp = ReLU(+Z + qy*psi2), ahn = ReLU(-Z - qy*psi2) with qy=-0.12
# Target error: da_need = [1(+Z>0)*(qp-qy)*psi2, 1(-Z>0)*(-(qp-qy))*psi2]
def exact_stein_cross_vec(t1, s1, t2, rho12, r_X1_U, r_X2_U, Wq2, mu_R1, dmu_2):
    # Returns Cov(ReLU(mu1 + s1*X1), 1(mu2 + s2*X2 > 0) * q2)
    eps = 1e-9
    rc = np.clip(rho12, -1.0 + eps, 1.0 - eps)
    s = np.sqrt(1.0 - rc**2)
    t1_c = t1[:, None]; t2_r = t2[None, :]
    phi1 = np.exp(-0.5 * t1_c**2) / np.sqrt(2 * np.pi)
    phi2 = np.exp(-0.5 * t2_r**2) / np.sqrt(2 * np.pi)
    m1 = t2_r - rc * t1_c; m2 = t1_c - rc * t2_r
    Phi_m1 = ndtr(m1 / s); Phi_m2 = ndtr(m2 / s)
    phi_m2 = np.exp(-0.5 * (m2 / s)**2) / np.sqrt(2 * np.pi)
    A = phi1 * Phi_m1
    B = phi2 * Phi_m2
    C = phi2 * (-t2_r * (m2 * Phi_m2 + s * phi_m2) - rc * Phi_m2)
    S_r1sq = (r_X1_U**2) @ Wq2.T
    S_r1r2 = r_X1_U @ (r_X2_U * Wq2).T
    S_r2sq = np.sum((r_X2_U**2) * Wq2, axis=1)[None, :]
    return (s1[:, None] / np.sqrt(2.0)) * (A * S_r1sq + 2.0 * B * S_r1r2 + C * S_r2sq) - np.outer(mu_R1, dmu_2)

print("=== SELF-TEST: 2-CHANNEL (I + U) ON EXACT 1D AUDIT 3 ===")
z1d, w1d = hermegauss(61); w1d /= np.sqrt(2 * np.pi)
psi2_z = (z1d**2 - 1.0) / np.sqrt(2.0)
qp_c, qy_c = +0.06, -0.12
dq = qp_c - qy_c  # +0.18
# Exact 2x2 Sigma_ah for ReLU(+Z) and ReLU(-Z) (at t=0, s=1, rho=[[1,-1],[-1,1]]):
v0 = 0.5 - 1.0 / (2 * np.pi)
c_opp = -1.0 / (2 * np.pi)
Sig_2 = np.array([[v0, c_opp], [c_opp, v0]])
# Exact Stein Cov(ReLU(Z_j), 1(Z_k>0) * dZ_need_k):
t_2 = np.array([0.0, 0.0]); s_2 = np.array([1.0, 1.0])
rho_2 = np.array([[1.0, -1.0], [-1.0, 1.0]])
r_X_U = np.array([[1.0], [-1.0]])  # Corr(X_j, Z)
Wq_2 = np.array([[+dq], [-dq]])    # dZ_need = [+dq, -dq] * psi2(Z)
mu_R_2 = np.array([1/np.sqrt(2*np.pi), 1/np.sqrt(2*np.pi)])
dmu_2 = np.array([0.0, 0.0])  # at t=0, E[1(Z>0)*psi2(Z)] = 0!
# Note: exact_stein_cross_vec returns Cov(ReLU[row=j], need[col=k]), so C_need = result.T!
C_need_2 = exact_stein_cross_vec(t_2, s_2, t_2, rho_2, r_X_U, r_X_U, Wq_2, mu_R_2, dmu_2).T
U_2 = C_need_2 @ np.linalg.inv(Sig_2)
# Check weights for target (ap - an) = [1, -1] @ (I + U_2):
w_eff = np.array([1.0, -1.0]) @ (np.eye(2) + U_2)
# Compare against exact 1D quadrature solution!
ap = np.maximum(z1d + qp_c * psi2_z, 0.0); an = np.maximum(-z1d - qp_c * psi2_z, 0.0)
ahp = np.maximum(z1d + qy_c * psi2_z, 0.0); ahn = np.maximum(-z1d - qy_c * psi2_z, 0.0)
b_eff = w1d @ ((ap - an) - (w_eff[0]*ahp + w_eff[1]*ahn))
mse_raw = w1d @ ((ahp - ahn) - (ap - an))**2
mse_stein = w1d @ (w_eff[0]*ahp + w_eff[1]*ahn + b_eff - (ap - an))**2
print(f"  Exact Stein U_2:\n{np.round(U_2, 4)}")
print(f"  Resulting weights [1, -1] @ (I + U_2): {np.round(w_eff, 4)} (compare exact 1D quad: [1.2928, -0.7389]!)")
print(f"  MSE: raw={mse_raw:.6f} -> Stein(I+U)={mse_stein:.6f} ({100*(mse_raw-mse_stein)/mse_raw:.1f}% reduction!!)")

# 2. NOW BUILD THE EXACT 32x32 STEIN NONLINEAR-GAMMA CORRECTION U FOR OUR NETWORK!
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
    return get_covs, get_rhos, cp, cy, nvar

reg_s, rhos_s, cp_s, cy_s, nvar_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, rhos_e, cp_e, cy_e, nvar_e = make_regime(2.5, 0.025)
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

def compute_stein_gamma_U(W1c, b1c, lam_u=0.05):
    # Computes the strictly-PSD 32x32 Stein nonlinear gamma correction matrix U
    # such that a1_corr = (I + U) @ a1_hat + offset cancels 1(Z_h > 0) * (q_p - q_y)!
    # Evaluated on the true dataset marginal (reg_s)!
    rho_pp0, rho_pu0, rho_uu0, _ = rhos_s(0, 0)
    odd_orders = list(range(1, N_herm + 1, 2))
    Spp_o, Spy_o, Syy_o = reg_s(0, 0, orders=odd_orders)
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp_o) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy_o) * W1c, axis=1))
    t_h = mu_h / sig_h
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

    # Strictly PSD 32x32 Sigma_ah (order-1..16 Gaussian-ReLU covariance of adapted conv1)
    rhh = np.clip((W1c @ Syy_o @ W1c.T) / np.outer(sig_h, sig_h), -1.0, 1.0)
    Sigma_ah = np.zeros((32, 32))
    phh = rhh.copy()
    for n in range(1, 17):
        Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh
        phh *= rhh
    np.fill_diagonal(Sigma_ah, vah)

    # Exact Stein cross-covariance between ReLU(Zh_j) and 1(Zh_k > 0) * (q_p_k - q_y_k)!
    # Note: q_p_k = sum_i W1m[k, i] * cp2[i] * psi2(Z_p[i])
    #       q_y_k = sum_i W1c[k, i] * cy2[i] * psi2(Z_u[i])
    cy1 = cy_s[c1_idx[:, 0], 1]; cy2 = cy_s[c1_idx[:, 0], 2]
    cp2 = cp_s[c1_idx[:, 0], 2]
    r_Xh_Zp = ((W1c * cy1[None, :]) @ rho_pu0.T) / sig_h[:, None]  # Corr(Xh[j], Zp[i])
    r_Xh_Zu = ((W1c * cy1[None, :]) @ rho_uu0) / sig_h[:, None]    # Corr(Xh[j], Zu[i])
    Wq_p = W1m * cp2[None, :]
    Wq_y = W1c * cy2[None, :]
    # Exact 1st-order mean shift E[1(Zh_k > 0) * (q_p_k - q_y_k)]:
    dmu_qp = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zp**2) * Wq_p, axis=1)
    dmu_qy = (-t_h * np.exp(-0.5 * t_h**2) / np.sqrt(4 * np.pi)) * np.sum((r_Xh_Zu**2) * Wq_y, axis=1)
    dmu_need = dmu_qp - dmu_qy

    # exact_stein_cross_vec gives [j, k] = Cov(ReLU(Zh_j), 1(Zh_k > 0) * q_k)
    C_qp = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zp, r_Xh_Zp, Wq_p, H_h[:, 0], dmu_qp).T
    C_qy = exact_stein_cross_vec(t_h, sig_h, t_h, rhh, r_Xh_Zu, r_Xh_Zu, Wq_y, H_h[:, 0], dmu_qy).T
    C_need = C_qp - C_qy  # (32, 32): [k, j] = Cov(da_need_k, a_hat_j)

    eigs_ah = np.linalg.eigvalsh(Sigma_ah)
    U = C_need @ np.linalg.inv(Sigma_ah + lam_u * np.eye(32))
    # Also compute pure-U-shape (zero-linear-leakage) version U_even by projecting out order-1?
    # First inspect U directly!
    # Compute predicted variance of da_need explained by U @ a_hat: Tr(U Sigma_ah U^T) vs Tr(C_need U^T)
    # Wait: exact Stein MSE reduction on a1 is 2*Tr(U C_need^T) - Tr(U Sigma_ah U^T)
    gain = 2.0 * np.sum(U * C_need) - np.sum((U @ Sigma_ah) * U)
    # Check weight change ||W2 @ U|| / ||W2||
    W2_4 = w2  # (64, 32, 5, 3)
    dW2 = np.einsum('mkhw,kj->mjhw', W2_4, U)
    rel_dw2 = np.linalg.norm(dW2) / np.linalg.norm(W2_4)
    return U, dmu_need, H_h[:, 0], eigs_ah.min(), gain, rel_dw2

# Test on BOTH cand9_mix (FullGamma + Mix) AND LinGamma + Mix!
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0); Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1]); Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])

W1_c9 = W1m @ (0.5*Spy_sF + 0.5*Spy_eF) @ np.linalg.inv(0.5*Syy_sF + 0.5*Syy_eF)
b1_c9 = b1 + W1m @ mu_Pp - W1_c9 @ mu_Py

W1_lm = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)
b1_lm = b1 + W1m @ mu_Pp - W1_lm @ mu_Py

print("\n=== EXACT 32x32 STEIN NONLINEAR-GAMMA CORRECTION U ===")
for nm, W1c, b1c in [("cand9 (FullGamma+Mix)", W1_c9, b1_c9), ("LinGamma+Mix", W1_lm, b1_lm)]:
    print(f"\nBase conv1: {nm}")
    for lam_u in [0.1, 0.03, 0.01]:
        U, dmu_n, mu_ah, emin, gain, rel_dw2 = compute_stein_gamma_U(W1c, b1c, lam_u=lam_u)
        print(f"  lam_u={lam_u:.2f} | Sigma_ah min_eig={emin:.5f} | ||U||_F={np.linalg.norm(U):.3f} | diag(I+U) min/max=({(1+np.diag(U)).min():.3f},{(1+np.diag(U)).max():.3f}) | rel_dW2={rel_dw2:.3f} | a1_MSE_red={gain:.4f}")
        if lam_u == 0.03:
            # Show ch 7 (+G) and ch 23 (-G) rows of (I + U)!
            for ch in [7, 23, 2, 29, 16]:
                top3 = np.argsort(-np.abs(U[ch]))[:4]
                print(f"    ch {ch:2d}: 1+U[{ch},{ch}]={1+U[ch,ch]:.3f}, top U[{ch},j]={[(int(j), round(float(U[ch,j]), 3)) for j in top3]}")
