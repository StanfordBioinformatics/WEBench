# WHY: Inspect the DC color transfer matrix and chrominance frequency transfer ratios of MMSE, 32ch OT, VarMatch, and Mixture conv1 operators (weights and camera equations only).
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

def build_camera_covs(beta_val, f0_val, orders=range(1, N_herm + 1)):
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
    rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], -1.0, 1.0)
    rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_idx, dw_idx] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
    rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_idx, dw_idx] / R_b[0, 0]), -1.0, 1.0)
    same_pix = (c1_idx == c2_idx) & (dh_idx == 0) & (dw_idx == 0)
    Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
    for n in orders:
        Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
        Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
        Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
    if 1 in orders:
        Syy += np.where(same_pix, nvar[c1_idx], 0.0)
    return Spp, Spy, Syy, cp, cy

Spp_s, Spy_s, Syy_s, cp_s, cy_s = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]))
Spp_e, Spy_e, Syy_e, _, _ = build_camera_covs(2.5, 0.025)
Spp_lin, Spy_lin, Syy_lin, _, _ = build_camera_covs(np.exp(resA.x[0]), np.exp(resA.x[1]), orders=[1])

def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    return (vecs * (np.maximum(vals, 1e-12)**p)) @ vecs.T

W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)
W_mmse_lin = W1m @ Spy_lin @ np.linalg.inv(Syy_lin)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)
W_vm = W_mmse / np.sqrt(vh_s / vt_s)[:, None]
Sz_s = W1m @ Spp_s @ W1m.T
Syy_ih = mat_pow(Syy_s, -0.5)
Sz_h = mat_pow(Sz_s, 0.5)
Up, sp, Vtp = np.linalg.svd(Sz_h @ (W1m @ Spy_s @ Syy_ih), full_matrices=False)
W_ot = Sz_h @ (Up @ Vtp) @ Syy_ih
W_mix = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)

# 1. Inspect the 32 canonical correlations of conv1's 32-dim subspace!
Sz_ih = mat_pow(Sz_s, -0.5)
sig32 = np.linalg.svd(Sz_ih @ W1m @ Spy_s @ Syy_ih, compute_uv=False)
print("=== 32 CANONICAL CORRELATIONS OF CONV1 SUBSPACE ===")
print(np.round(sig32, 4))

# 2. Inspect effective DC 3x3 color matrix!
# Compare W_cand_dc @ G_col vs W1_dc, where G_col = diag(dy/dv at mu_u) @ M (OR exact Bussgang linear slope diag(cy1/(4*sig_u/sqrt(R_b))) @ M)
# Wait: best linear gain dx_y / dx_p at DC is: K_cam_dc = diag(cy1 / (sig_u / 0.25)) @ M?
# Let's check exact derivative dy/dv at mu_u AND global linear slope cy1 / cp1!
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv_mu = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col_mu = np.diag(dydv_mu) @ M
# Also check global effective linear color gain from Spy_lin/Spp_lin at lag 0!
idx0 = [coords.index((c, 0, 0)) for c in range(3)]
G_col_buss = (Spy_s[np.ix_(idx0, idx0)].T) @ np.linalg.inv(Spp_s[np.ix_(idx0, idx0)])  # maps dx_p -> dx_y (mean linear!)
print("\nG_col_mu (tangent at mu_u):\n", np.round(G_col_mu, 4))
print("G_col_buss (Bussgang linear):\n", np.round(G_col_buss, 4))

# For each W_cand, compute W_cand_dc @ G_col_buss and solve least squares W_cand_dc @ G_col_buss ≈ W1_dc @ T_dc
# So T_dc (3x3) shows EXACTLY what the operator does to DC (R, G, B)! Ideal = Identity I_3!
print("\n=== EFFECTIVE DC 3x3 COLOR TRANSFER MATRIX T_dc (IDEAL = I_3) ===")
# Evaluate in orthonormal color basis: Lum = [1,1,1]/sqrt3, RG = [1,-1,0]/sqrt2, YB = [1,1,-2]/sqrt6
# AND Green-vs-RB = [-1,2,-1]/sqrt6!
Q_col = np.array([
    [1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(2), -1/np.sqrt(2), 0.0],
    [1/np.sqrt(6), 1/np.sqrt(6), -2/np.sqrt(6)],
])
for name, Wc in [
    ("MMSE(b=3.5, full)", W_mmse),
    ("MMSE(b=3.5, lin-only)", W_mmse_lin),
    ("VarMatch(b=3.5)", W_vm),
    ("32ch OT(b=3.5)", W_ot),
    ("Mix(3.5+2.5)", W_mix),
]:
    Wc_dc = Wc.reshape(32, 3, 3, 5).sum(axis=(2, 3))  # (32, 3)
    Eff_dc = Wc_dc @ G_col_buss  # (32, 3) -> should equal w1_dc!
    # Solve w1_dc @ T_dc ≈ Eff_dc -> T_dc = pinv(w1_dc) @ Eff_dc
    T_dc, _, _, _ = np.linalg.lstsq(w1_dc, Eff_dc, rcond=None)
    T_opp = Q_col @ T_dc @ Q_col.T  # in (Lum, R-G, Y-B) basis!
    dc_err = np.linalg.norm(Eff_dc - w1_dc) / np.linalg.norm(w1_dc)
    print(f"  {name:22s}: dc_rel_err={dc_err:.4f} | diag(Lum, R-G, Y-B)=({T_opp[0,0]:.3f}, {T_opp[1,1]:.3f}, {T_opp[2,2]:.3f}) | diag(R,G,B)=({T_dc[0,0]:.3f}, {T_dc[1,1]:.3f}, {T_dc[2,2]:.3f})")

# 3. Inspect CHROMINANCE (R-G and Y-B) vs LUMINANCE frequency transfer ratio!
print("\n=== CHROMINANCE (R-G, Y-B) FREQUENCY TRANSFER RATIO ||(W'*H)(f)|| / ||W1(f)|| ===")
r_grid = np.sqrt(r2_f)
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
for mode_name, vec in [("Lum (R+G+B)", Q_col[0]), ("Chroma1 (R-G)", Q_col[1]), ("Chroma2 (Y-B)", Q_col[2])]:
    print(f"\n  Mode: {mode_name}")
    proj_w1 = np.einsum('c,ocHW->oHW', vec, F_w1)
    E_w1 = np.sum(np.abs(proj_w1)**2, axis=0)
    for name, Wc in [("MMSE(b=3.5)", W_mmse), ("MMSE_lin(b=3.5)", W_mmse_lin), ("32ch OT(b=3.5)", W_ot), ("Mix(3.5+2.5)", W_mix)]:
        Weff = np.einsum('ocHW,cj->ojHW', Wc.reshape(32, 3, 3, 5), G_col_buss)
        F_wc = np.fft.fft2(Weff, s=(64, 64), axes=(2, 3))
        proj_wc = np.einsum('c,ocHW->oHW', vec, F_wc) * H2d[None, :, :]
        E_wc = np.sum(np.abs(proj_wc)**2, axis=0)
        ratios = []
        for lo, hi in [(0, 0.05), (0.05, 0.125), (0.125, 0.25), (0.25, 0.375)]:
            mk = (r_grid >= lo) & (r_grid < hi)
            ratios.append(np.sqrt(np.sum(E_wc[mk]) / np.sum(E_w1[mk])))
        print(f"    {name:16s}: [0..0.05]:{ratios[0]:.3f}  [0.05..0.125]:{ratios[1]:.3f}  [0.125..0.25]:{ratios[2]:.3f}  [0.25..0.375]:{ratios[3]:.3f}")
