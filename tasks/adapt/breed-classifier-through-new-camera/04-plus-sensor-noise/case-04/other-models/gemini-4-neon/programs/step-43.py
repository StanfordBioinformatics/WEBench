# WHY: Check analytically (1) whether existing 32 conv1 ReLU channels can cleanly reconstruct the nonlinear gamma residuals r_R, r_G, r_B for a rank-3 conv2_w correction, and (2) evaluate LinGamma+Mix conv1 and variance-matched conv2 vertical deconvolution (weights and camera equations only).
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
Minv = np.linalg.inv(M)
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
    def get_covs(sh=0, sw=0, orders=range(1, N_herm + 1)):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in orders:
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        if 1 in orders: Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp, cy, nvar, R_rgb_u, R_b

reg_s, cp_s, cy_s, nvar_s, R_rgb_u, R_b_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, cp_e, cy_e, nvar_e, _, _ = make_regime(2.5, 0.025)

mu_Pp = np.array([cp_s[c, 0] for (c, _, _) in coords])
mu_Py = np.array([cy_s[c, 0] for (c, _, _) in coords])

# === TEST 1: CAN EXISTING 32 CONV1 RELU CHANNELS CLEANLY RECONSTRUCT psi_2(Z_u_R), psi_2(Z_u_G), psi_2(Z_u_B)? ===
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w'].reshape(32, 45)
b1_c9 = c9['conv1_b']

Spp0, Spy0, Syy0 = reg_s(0, 0)
Spp1, Spy1, Syy1 = reg_s(0, 0, orders=[1])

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

mu_h = b1_c9 + W1_c9 @ mu_Py
sig_h = np.sqrt(np.sum((W1_c9 @ Syy0) * W1_c9, axis=1))
H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])

# Exact 32x32 covariance of a_hat_1 (at lag 0)
Chh = W1_c9 @ Syy0 @ W1_c9.T
rhh = np.clip(Chh / np.outer(sig_h, sig_h), -1.0, 1.0)
Sigma_ah = np.zeros((32, 32))
phh = rhh.copy()
for n in range(1, 17):
    Sigma_ah += np.outer(H_h[:, n], H_h[:, n]) * phh
    phh *= rhh
np.fill_diagonal(Sigma_ah, vah)

# Exact covariance of a_hat_1[0..31] with psi_2(Z_u_c(0,0)) for c in {R, G, B}!
# Cov(ReLU(Zh_k), psi_2(Z_u_c)) = H_h[k, 2] * Corr(Zh_k, Z_u_c)^2!
# Corr(Zh_k, Z_u_c(0,0)):
idx0 = [coords.index((c, 0, 0)) for c in range(3)]
rho_uu0 = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b_s[dh_idx, dw_idx] / R_b_s[0, 0]), -1.0, 1.0)
cy1_45 = cy_s[c1_idx[:, 0], 1]
corr_Zh_Zu0 = ((W1_c9 * cy1_45[None, :]) @ rho_uu0[:, idx0]) / sig_h[:, None]  # (32, 3)
Cov_ah_psi2 = H_h[:, 2:3] * (corr_Zh_Zu0**2)  # (32, 3)

# Optimal linear reconstruction of psi_2(Z_u_c) from a_hat_1[0..31] (which has unit variance Var(psi_2)=1!):
# u_c = inv(Sigma_ah) @ Cov_ah_psi2[:, c], R^2 = Cov^T inv(Sigma_ah) Cov!
print("=== TEST 1: RECONSTRUCTING psi_2(Z_u_c) FROM EXISTING 32 CONV1 RELU CHANNELS ===")
for c, nm in enumerate(['R', 'G', 'B']):
    v = Cov_ah_psi2[:, c]
    u_opt = np.linalg.solve(Sigma_ah + 1e-4 * np.eye(32), v)
    r2_rec = v @ u_opt
    # Also check how much of u_opt^T a_hat_1 is order-1 leakage vs order-2 signal!
    var_tot = u_opt @ Sigma_ah @ u_opt
    var_ord1 = u_opt @ (np.outer(H_h[:, 1], H_h[:, 1]) * rhh) @ u_opt
    print(f"  {nm}: R^2(psi_2(Z_u_{nm}) from 32 conv1 ReLUs) = {r2_rec:.4f} | ||u||={np.linalg.norm(u_opt):.2f} | ord1_leak_frac={var_ord1/(var_tot+1e-9):.3f}")
    # Also check if we average over 5x3 conv2 patch (Wait: psi_2 is low-freq, averaging 5x3 reduces high-freq noise!)

# ALSO check: what is the R^2 of reconstructing the ACTUAL 1D convex gamma residual r_G(Z_u_G)
# from ALL 32 conv1 channels at the same position? Wait: psi_2 IS 98% of r_G!
# Check the dominant channels in u_opt for G:
u_G = np.linalg.solve(Sigma_ah + 1e-3 * np.eye(32), Cov_ah_psi2[:, 1])
top_idx = np.argsort(-np.abs(u_G))[:8]
print("  Top 8 conv1 channels in u_G:", [(int(k), round(float(u_G[k]), 3)) for k in top_idx])

# === TEST 2: CHECK EXACT ORACLE-B-LIKE CONV1 OPERATORS! ===
# Why did Oracle B get 0.840 (14/16) while cand9 got 0.917 (11/16)?
# Let's check LinGamma + Mix(3.5+2.5) AND Hybrid (0.5*LinGamma + 0.5*FullGamma) + Mix!
Spp_s1, Spy_s1, Syy_s1 = reg_s(0, 0, orders=[1])
Spp_e1, Spy_e1, Syy_e1 = reg_e(0, 0, orders=[1])
Spp_sF, Spy_sF, Syy_sF = reg_s(0, 0)
Spp_eF, Spy_eF, Syy_eF = reg_e(0, 0)

# Compare 3x5 conv1 operators on Smooth AND Edge (both full nonlinear truth and linear truth):
W_c9 = W1_c9
W_lin_mix = W1m @ (0.5*Spy_s1 + 0.5*Spy_e1) @ np.linalg.inv(0.5*Syy_s1 + 0.5*Syy_e1)

# Wait: ALSO check! What does Oracle B's EXACT linear operator look like when truncated to 3x5?!
# In Oracle B:
#   Step 1: x_v_lin = dudy * (x_y - mu_xy) + mu_xu   (EXACT 1D Beta du/dy = [2.439, 2.264, 1.486]!)
#   Step 2: x_b_lin = M^{-1} x_v_lin
#   Step 3: 3x5 Wiener deconvolution of blur H + noise C_noise_b (NO fake Green-to-RB substitution!)
# Wait: compare W_lin_mix vs W_oracleB_3x5!
print("\n=== TEST 2: COMPARE cand9_mix vs LinGamma+Mix vs Pure-Linear-Deconv(3x5) ===")
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
# Exact 1D Beta du/dy (noiseless) and dy/du
d_slope = np.array([0.4059, 0.4302, 0.6710])
inv_slope = np.array([2.4390, 2.2637, 1.4857])
G_exact = np.diag(d_slope) @ M

for name, Wc in [
    ("cand9 (FullGamma + Mix)", W_c9),
    ("LinGamma + Mix(3.5+2.5)", W_lin_mix),
]:
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Wc_dc @ G_exact, rcond=None)
    # Eval on full nonlinear Smooth and Edge!
    def ev(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        r2 = 1.0 - (vt + vh - 2*cth).sum() / vt.sum()
        sr = np.mean(np.sqrt(vh / vt))
        nf = np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
        return r2, sr, nf
    r2s, srs, nfs = ev(Spp_sF, Spy_sF, Syy_sF, nvar_s)
    r2e, sre, nfe = ev(Spp_eF, Spy_eF, Syy_eF, nvar_e)
    print(f"  {name:26s} | w1_l2={np.linalg.norm(Wc):5.2f} | DC_diag=({T_dc[0,0]:.3f},{T_dc[1,1]:.3f},{T_dc[2,2]:.3f}) | Sm: R2={r2s:.4f} sr={srs:.3f} nf={nfs:.3f} | Ed: R2={r2e:.4f} sr={sre:.3f}")

# === TEST 3: ALSO CHECK EXACT 3D QUADRATURE (TRUE JOINT p -> M -> gamma!) 45x45 COVARIANCE! ===
# Wait: earlier we noticed our Beta-copula gave R_rgb_u slightly different from true M @ p!
# Let's check the actual difference in W_c9 if we use true 1D/3D exact moments vs Beta-copula!
# Wait: even more importantly, check what happens with a 3-regime mixture or stronger edge weight (e.g. DeadLeaves b=3 + Edge b=2.0)!
for label, (b1_, f1_, b2_, f2_, w2_) in [
    ("cand9: 0.5*(3.5,0.017) + 0.5*(2.5,0.025)", (3.503, 0.017, 2.5, 0.025, 0.5)),
    ("DeadLeaves alone: (3.0, 0.0098)",          (3.0, 0.0098, 3.0, 0.0098, 0.0)),
    ("DL + Edge: 0.5*(3.0,0.01) + 0.5*(2.2,0.03)", (3.0, 0.01, 2.2, 0.03, 0.5)),
    ("Pure Edge: (2.5, 0.025)",                  (2.5, 0.025, 2.5, 0.025, 0.0)),
    ("Pure b=2.2: (2.2, 0.03)",                  (2.2, 0.03, 2.2, 0.03, 0.0)),
]:
    r1, _, _, _, _, _ = make_regime(b1_, f1_)
    r2_, _, _, _, _, _ = make_regime(b2_, f2_)
    _, py1, yy1 = r1(0, 0); _, py2, yy2 = r2_(0, 0)
    Wc = W1m @ ((1-w2_)*py1 + w2_*py2) @ np.linalg.inv((1-w2_)*yy1 + w2_*yy2)
    def ev2(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        return 1.0 - (vt + vh - 2*cth).sum() / vt.sum(), np.mean(np.sqrt(vh / vt)), np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
    r2s, srs, nfs = ev2(Spp_sF, Spy_sF, Syy_sF, nvar_s)
    r2e, sre, nfe = ev2(Spp_eF, Spy_eF, Syy_eF, nvar_e)
    print(f"  {label:44s} | l2={np.linalg.norm(Wc):5.2f} | Sm: R2={r2s:.4f} sr={srs:.3f} nf={nfs:.3f} | Ed: R2={r2e:.4f} sr={sre:.3f}")
