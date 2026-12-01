# WHY: Analytically compare MMSE Wiener, Geometric-Mean (power-equalizing) Wiener, Variance-Matched Wiener, and Optimal-Transport (exact 32x32 covariance-matching) Wiener conv1 filters across smooth and high-contrast/edge image regimes (weights and camera equations only).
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
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

# Weight-inferred prior (Model A + conv2_b scale)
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

def build_camera_covs(beta_val, f0_val, rho_scale=1.0):
    # rho_scale allows testing a slightly less correlated color regime too if needed
    S_p = 1.0 / (f0_val**2 + r2_f)**(beta_val / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    # Color corr
    R_rgb_loc = (1 - rho_scale) * np.eye(3) + rho_scale * R_rgb_p
    C_rgb_loc = np.outer(std_p, std_p) * R_rgb_loc
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_loc @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
    C_p_u_sp = C_rgb_loc @ M.T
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

    rho_pp = np.clip(R_rgb_loc[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_idx == 0) & (dw_idx == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in range(1, N_herm + 1):
        Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
        Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
        Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
    Syy += np.where(same_pix, nvar[c1_idx], 0.0)
    return Spp, Spy, Syy, nvar, cp[:, 0], cy[:, 0]

# Build covariance for:
# Regime 1: Weight-inferred smooth average natural photo (beta=3.503, f0=0.01703)
Spp_s, Spy_s, Syy_s, nvar_s, mup_s, muy_s = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]))
# Regime 2: Edge/Texture active patch (beta=2.5, f0=0.025 -> sharper edges, lower local R(1) ~ 0.80)
Spp_e, Spy_e, Syy_e, nvar_e, mup_e, muy_e = build_camera_covs(2.5, 0.025)

# Matrix sqrt helper
def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-12)
    return (vecs * (vals**p)) @ vecs.T

# Build the different analytical operators from the weight-inferred Model A covariance:
# 1. Standard MMSE Wiener: W_mmse = W1 @ Spy @ inv(Syy)
W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)

# 2. Per-channel Variance-Matched Wiener: W_vm[k] = W_mmse[k] / rho_k (exact std_rat = 1.000!)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)
rho_s = np.sqrt(vh_s / vt_s)
W_vm = W_mmse / rho_s[:, None]

# 3. Geometric-Mean (Half-Variance-Matched) Wiener: W_gm[k] = W_mmse[k] / sqrt(rho_k)
W_gm = W_mmse / np.sqrt(rho_s)[:, None]

# 4. Optimal-Transport / Procrustes (EXACT 32x32 covariance match: W' Syy W'^T = W1 Spp W1^T!)
Sz_s = W1m @ Spp_s @ W1m.T
Syy_inv_half = mat_pow(Syy_s, -0.5)
Sz_half = mat_pow(Sz_s, 0.5)
B = W1m @ Spy_s @ Syy_inv_half  # (32, 45)
U_p, s_p, Vt_p = np.linalg.svd(Sz_half @ B, full_matrices=False)
W_ot = Sz_half @ (U_p @ Vt_p) @ Syy_inv_half

# 5. Pixel-level Optimal-Transport / Homomorphic-Wiener (45x45 patch covariance match: K Syy K^T = Spp, then W' = W1 @ K!)
# Notice! K_mmse = Spy @ inv(Syy) maps y_patch -> p_patch (MMSE, shrunk).
# K_ot matches ENTIRE 45x45 patch covariance Cov(K_ot P_y) = Spp, minimizing E[||K P_y - P_p||^2]!
# And K_gm = (Spp^{1/2} P Q^T Syy^{-1/2}) interpolated with K_mmse!
Spp_half = mat_pow(Spp_s, 0.5)
Bp = Spy_s @ Syy_inv_half
Up, sp_p, Vtp = np.linalg.svd(Spp_half @ Bp, full_matrices=False)
K_ot = Spp_half @ (Up @ Vtp) @ Syy_inv_half
W_patch_ot = W1m @ K_ot
# Also half-power (Geometric Mean) pixel-level filter: K_gm = (K_mmse + K_ot)/2 or geometric mean of singular values!
# Note: in whitened space, B_tilde = Spp^{-1/2} Spy Syy^{-1/2} = U_b Sigma_b V_b^T (canonical correlations!).
#   MMSE uses singular values Sigma_b; OT uses 1; Geometric-mean (power-equalizing!) uses sqrt(Sigma_b)!
Spp_inv_half = mat_pow(Spp_s, -0.5)
Ub, sig_b, Vtb = np.linalg.svd(Spp_inv_half @ Spy_s @ Syy_inv_half, full_matrices=False)
print("=== CANONICAL CORRELATIONS BETWEEN 3x5 CLEAN PATCH AND 3x5 CAMERA PATCH ===")
print("Top 15 sig_b:", np.round(sig_b[:15], 4))
print("Mid 15 sig_b:", np.round(sig_b[15:30], 4))
print("Bot 15 sig_b:", np.round(sig_b[30:], 4))

K_gm_cca = Spp_half @ (Ub * np.sqrt(sig_b)[None, :]) @ Vtb @ Syy_inv_half
W_cca_gm = W1m @ K_gm_cca

# 6. Also check: what does a 2-regime Mixture Prior (e.g. 50% smooth beta=3.5 + 50% edge/texture beta=2.5) Wiener give?!
#Wait: for a 2-regime mixture of smooth background + sharp edges/fur (with SAME overall variance),
#   Spp_mix = 0.5*Spp_s + 0.5*Spp_e, Spy_mix = 0.5*Spy_s + 0.5*Spy_e, Syy_mix = 0.5*Syy_s + 0.5*Syy_e!
W_mix_mmse = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)

# 7. Naive tangent baseline
A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)

print("\n=== ANALYTICAL EVALUATION ACROSS BOTH SMOOTH (beta=3.5) AND EDGE/TEXTURE (beta=2.5) REGIMES ===")
print(f"{'Operator':28s} | {'w_l2':5s} | {'Smooth(b=3.5): R2 / r / std / covErr / nFr':44s} | {'Edge(b=2.5): R2 / r / std / nFr':33s}")
for name, Wc in [
    ("0. Tangent 1/gamma (no dec)", W_tan),
    ("1. MMSE Wiener (b=3.5)", W_mmse),
    ("2. GeomMean Wiener (1/sqrt)", W_gm),
    ("3. VarMatch Wiener (1/rho)", W_vm),
    ("4. 32ch OT CovMatch (b=3.5)", W_ot),
    ("5. 45D CCA GeomMean (b=3.5)", W_cca_gm),
    ("6. 45D Patch OT (b=3.5)", W_patch_ot),
    ("7. Mixture MMSE (b=3.5+2.5)", W_mix_mmse),
]:
    def metrics(Spp, Spy, Syy, nvar):
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ Syy) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        mse = (vt + vh - 2 * cth).sum() / vt.sum()
        r = np.mean(cth / np.sqrt(vt * vh + 1e-12))
        srat = np.mean(np.sqrt(vh / vt))
        # Relative 32x32 covariance Frobenius mismatch ||Cov(Z_hat) - Cov(Z_true)||_F / ||Cov(Z_true)||_F
        Ct = W1m @ Spp @ W1m.T
        Ch = Wc @ Syy @ Wc.T
        cov_err = np.linalg.norm(Ch - Ct) / np.linalg.norm(Ct)
        nf = np.sum((Wc**2) * nvar[c1_idx[:, 0]][None, :]) / vt.sum()
        return 1 - mse, r, srat, cov_err, nf

    r2s, rs, srs, ces, nfs = metrics(Spp_s, Spy_s, Syy_s, nvar_s)
    r2e, re, sre, cee, nfe = metrics(Spp_e, Spy_e, Syy_e, nvar_e)
    print(f"{name:28s} | {np.linalg.norm(Wc):5.2f} | {r2s:+.3f} / {rs:.3f} / {srs:.3f} / {ces:.3f} / {nfs:.3f}      | {r2e:+.3f} / {re:.3f} / {sre:.3f} / {nfe:.3f}")

# Inspect radial frequency transfer gain |W_cand * H| / |W1| for MMSE vs OT vs Mix!
print("\n=== EFFECTIVE FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| (via 2D FFT, luminance-projected) ===")
# Compare effective filter W_eff = (W' @ M_eff) * H vs W1 where M_eff = diag(1/a_y) * M
# Simpler: project on pure spatial frequency modes for a neutral luminance wave x_p = [1,1,1]*cos(2pi f.s)!
# Response of clean W1 to luminance wave at freq f is sum_c F(W1_c)(f)
# Response of W' to camera image of luminance wave (blurred by H2d, mixed by M, scaled by gamma slope c1_y/c1_p_equiv)
# Wait: exact linear gain of camera on RGB at freq f is G_cam(f) = H2d(f) * diag(c1_y / sig_u_lin) @ M!
# Specifically, for small wave dx_p, dx_u = H2d * M @ dx_p, dx_y ≈ diag(dy_c/du_c) @ dx_u where dy/du = cy1 / (4*sig_u/sqrt(R_b))
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = (gamma * (2.0 * mu_u_0)**(gamma - 1.0))  # exact derivative dy_c/dv_c at mu_u!
G_col = np.diag(dydv) @ M  # maps dx_p -> dx_y (at DC, before H2d!)
r_grid = np.sqrt(r2_f)
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))  # (32, 3, 64, 64)
lum_w1 = np.sum(F_w1, axis=1)  # (32, 64, 64)
E_w1 = np.sum(np.abs(lum_w1)**2, axis=0)

for name, Wc in [("MMSE(b=3.5)", W_mmse), ("32ch OT(b=3.5)", W_ot), ("VarMatch(b=3.5)", W_vm), ("Mix(3.5+2.5)", W_mix_mmse), ("Tangent", W_tan)]:
    Wc_4 = Wc.reshape(32, 3, 3, 5)
    # Effective filter on clean x_p before H2d: Wc_4 @ G_col
    Weff_col = np.einsum('ocHW,cj->ojHW', Wc_4, G_col)
    F_wc = np.fft.fft2(Weff_col, s=(64, 64), axes=(2, 3))
    lum_wc = np.sum(F_wc, axis=1) * H2d[None, :, :]
    E_wc = np.sum(np.abs(lum_wc)**2, axis=0)
    ratios = []
    for lo, hi in [(0, 0.05), (0.05, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.75)]:
        mk = (r_grid >= lo) & (r_grid < hi)
        ratios.append(np.sqrt(np.sum(E_wc[mk]) / np.sum(E_w1[mk])))
    print(f"  {name:16s}: r=[0..0.05]:{ratios[0]:.3f}  [0.05..0.125]:{ratios[1]:.3f}  [0.125..0.25]:{ratios[2]:.3f}  [0.25..0.375]:{ratios[3]:.3f}  [0.375..0.75]:{ratios[4]:.3f}")
