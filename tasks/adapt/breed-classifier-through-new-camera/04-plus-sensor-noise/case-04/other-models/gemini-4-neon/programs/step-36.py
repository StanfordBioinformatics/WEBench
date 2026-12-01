# WHY: Test dead-leaves/Markov edge autocorrelation R(d)=exp(-d/L) and composite models against conv1_w/conv2_w folded-BN uniformity, inspect H vs V deconvolution asymmetry, and analyze conv2 Wiener on top of edge-aware conv1 (weights and camera equations only).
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

dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')
dist_g = np.sqrt(dh_g**2 + dw_g**2)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# 1. Compare 4 parametric spatial autocorrelation families on conv1_w BN uniformity (+ 4-fold CV):
#   (A) Power-law PSD: (f0^2 + r^2)^(-beta/2)
#   (M) Pure Dead-Leaves / 2D Exponential Markov: R(d) = exp(-d / L)
#   (M2) Stretched Exponential: R(d) = exp(-(d / L)^p) with p in (0, 2]
#   (B) Power-law + anti-aliasing / edge floor: (1-w)*PSD(beta,f0) + w*exp(-d/L2)
def fit_family(name, build_R_fn, x0_sp, x0_rgb=[0.0, 0.0, 1.7, 2.0, 1.3]):
    n_sp = len(x0_sp)
    def build_Spp(params):
        R_p = build_R_fn(params[:n_sp])
        if R_p is None: return None, None, None
        # Ensure PSD in Fourier domain
        S_p = np.fft.fft2(R_p).real
        if S_p.min() < -1e-4: return None, None, None
        S_p = np.maximum(S_p, 0.0); S_p /= S_p.mean()
        R_p = np.fft.ifft2(S_p).real
        p_rgb = params[n_sp:]
        s = np.array([1.0, np.exp(p_rgb[0]), np.exp(p_rgb[1])])
        r_rg, r_gb, r_rb = np.tanh(p_rgb[2]), np.tanh(p_rgb[3]), np.tanh(p_rgb[4])
        R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
        if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
        C_rgb = np.outer(s, s) * R_rgb
        return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

    def loss(params, idx=None):
        Spp, _, _ = build_Spp(params)
        if Spp is None: return 1e6
        Wm = W1m if idx is None else W1m[idx]
        vz = np.sum((Wm @ Spp) * Wm, axis=1)
        if np.any(vz <= 0): return 1e6
        return np.var(0.5 * np.log(vz))

    res = minimize(loss, x0_sp + x0_rgb, method='Nelder-Mead', options={'maxiter': 10000})
    Spp, C_rgb, R_p = build_Spp(res.x)
    # 4-fold CV
    cvs = []
    for fold in range(4):
        val = np.arange(fold, 32, 4); tr = np.setdiff1d(np.arange(32), val)
        rf = minimize(loss, res.x, args=(tr,), method='Nelder-Mead', options={'maxiter': 5000})
        Sf, _, _ = build_Spp(rf.x)
        cvs.append(np.std(0.5 * np.log(np.sum((W1m[val] @ Sf) * W1m[val], axis=1))))
    # Also compute exact 4-lag values and RGB corr
    sd = np.sqrt(np.diag(C_rgb))
    Rrgb = C_rgb / np.outer(sd, sd)
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_b = np.fft.ifft2(S_p * H2d**2).real
    print(f"Family {name:24s} | in-std={np.sqrt(res.fun):.4f} | CV-std={np.mean(cvs):.4f} | R(0,1)={R_p[0,1]:.4f} R(1,1)={R_p[1,1]:.4f} R(0,2)={R_p[0,2]:.4f} R(0,4)={R_p[0,4]:.4f} | Rb(0)={R_b[0,0]:.4f}")
    print(f"    sp_params={np.round(np.exp(res.x[:n_sp]), 4)} | R_rgb=(RG:{Rrgb[0,1]:.3f}, GB:{Rrgb[1,2]:.3f}, RB:{Rrgb[0,2]:.3f}) | ratio (1-R(2))/(1-R(1))={(1-R_p[0,2])/(1-R_p[0,1]+1e-9):.2f}")
    return Spp, C_rgb, R_p, res.x

def R_powerlaw(p):
    beta, f0 = np.exp(p[0]), np.exp(p[1])
    if beta > 10 or beta < 0.5: return None
    S = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S /= S.mean()
    return np.fft.ifft2(S).real

def R_exp(p):
    L = np.exp(p[0])
    if L < 0.5 or L > 200: return None
    return np.exp(-dist_g / L)

def R_stretched(p):
    L, alpha = np.exp(p[0]), 2.0 / (1.0 + np.exp(-p[1]))  # alpha in (0, 2)
    if L < 0.5 or L > 200: return None
    return np.exp(-(dist_g / L)**alpha)

def R_matern(p):
    # Matérn-nu in 2D: PSD = (kappa^2 + (2pi r)^2)^(-(nu+1)) -> identical to powerlaw with beta = 2*(nu+1)!
    # Instead test: 2D separable Markov rho^(|dh|+|dw|)
    L = np.exp(p[0])
    if L < 0.5 or L > 200: return None
    return np.exp(-(dh_g + dw_g) / L)

print("=== 1. FOLDED-BN SPATIAL AUTOCORRELATION FAMILY COMPARISON ON conv1_w ===")
Spp_pl, Crgb_pl, Rp_pl, x_pl = fit_family("PowerLaw (beta, f0)", R_powerlaw, [np.log(3.5), np.log(0.017)])
Spp_ex, Crgb_ex, Rp_ex, x_ex = fit_family("DeadLeaves exp(-d/L)", R_exp, [np.log(20.0)])
Spp_st, Crgb_st, Rp_st, x_st = fit_family("StretchedExp exp(-(d/L)^a)", R_stretched, [np.log(15.0), 0.5])
Spp_mk, Crgb_mk, Rp_mk, x_mk = fit_family("SepMarkov exp(-(|dh|+|dw|)/L)", R_matern, [np.log(25.0)])

# 2. Check H vs V deconvolution asymmetry of cand9_mix (3x5 conv1)!
print("\n=== 2. H vs V FREQUENCY TRANSFER ASYMMETRY OF conv1 (3x5 kernel!) ===")
# Load cand9_mix_b2b3 weights
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w']  # (32, 3, 3, 5)
# Compute luminance transfer along purely HORIZONTAL (fx=0, fy>0) vs purely VERTICAL (fx>0, fy=0) axes!
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col = np.diag(dydv) @ M
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
F_c9 = np.fft.fft2(np.einsum('ocHW,cj->ojHW', W1_c9, G_col), s=(64, 64), axes=(2, 3))
lum_w1 = np.sum(F_w1, axis=1)  # (32, 64, 64)
lum_c9 = np.sum(F_c9, axis=1) * H2d[None, :, :]
print("Freq f   | H_1d  | Vertical (3-tap H) ratio | Horizontal (5-tap W) ratio | Diagonal ratio")
for idx in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
    rv = np.sqrt(np.sum(np.abs(lum_c9[:, idx, 0])**2) / np.sum(np.abs(lum_w1[:, idx, 0])**2))
    rh = np.sqrt(np.sum(np.abs(lum_c9[:, 0, idx])**2) / np.sum(np.abs(lum_w1[:, 0, idx])**2))
    rd = np.sqrt(np.sum(np.abs(lum_c9[:, idx, idx])**2) / np.sum(np.abs(lum_w1[:, idx, idx])**2))
    print(f"f={freqs[idx]:.4f} | {H1d[idx]:.3f} |          {rv:.4f}          |           {rh:.4f}           |     {rd:.4f}")

# 3. Check WHAT conv2 (5x3 -> 5 vertical taps!) can improve on top of cand9_mix under the Mix(3.5+2.5) prior!
sig_z_pl = np.sqrt(np.sum((W1m @ Spp_pl) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_z_pl)
sig_z_unit = sig_z_pl * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * Crgb_pl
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
    def get_covs(sh=0, sw=0):
        dh_s = (dh_idx + sh) % N_grid; dw_s = (dw_idx + sw) % N_grid
        rho_pp = np.clip(R_rgb_p[c1_idx, c2_idx] * R_p[dh_s, dw_s], -1.0, 1.0)
        rho_pu = np.clip(R_rgb_pu[c1_idx, c2_idx] * (R_pb[dh_s, dw_s] / np.sqrt(R_b[0, 0])), -1.0, 1.0)
        rho_uu = np.clip(R_rgb_u[c1_idx, c2_idx] * (R_b[dh_s, dw_s] / R_b[0, 0]), -1.0, 1.0)
        same_pix = (c1_idx == c2_idx) & (dh_s == 0) & (dw_s == 0)
        Spp = np.zeros((45, 45)); Spy = np.zeros((45, 45)); Syy = np.zeros((45, 45))
        for n in range(1, N_herm + 1):
            Spp += cp[c1_idx, n] * cp[c2_idx, n] * (rho_pp**n)
            Spy += cp[c1_idx, n] * cy[c2_idx, n] * (rho_pu**n)
            Syy += cy[c1_idx, n] * cy[c2_idx, n] * (rho_uu**n)
        Syy += np.where(same_pix, nvar[c1_idx], 0.0)
        return Spp, Spy, Syy
    return get_covs, cp[:, 0], cy[:, 0]

reg_s, mup_s, muy_s = make_regime(np.exp(x_pl[0]), np.exp(x_pl[1]))
reg_e, _, _ = make_regime(2.5, 0.025)
mu_Pp = np.array([mup_s[c] for (c, _, _) in coords])
mu_Py = np.array([muy_s[c] for (c, _, _) in coords])

# Also test: what does DeadLeaves (R(d) = exp(-d/L) fitted to conv1_w) look like as a single-regime Wiener filter?!
S_dl = np.maximum(np.fft.fft2(Rp_ex).real, 0.0); S_dl /= S_dl.mean()
R_dl = np.fft.ifft2(S_dl).real
R_dl_b = np.fft.ifft2(S_dl * H2d**2).real
R_dl_pb = np.fft.ifft2(S_dl * H2d).real
print(f"\nDeadLeaves fitted L={np.exp(x_ex[0]):.2f}: R_dl(0,1)={R_dl[0,1]:.4f}, R_dl(0,2)={R_dl[0,2]:.4f}, R_dl_b(0,0)={R_dl_b[0,0]:.4f}")
