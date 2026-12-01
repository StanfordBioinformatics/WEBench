# WHY: Compare exact PSD families on conv1_w folded-BN uniformity, inspect H vs V deconvolution asymmetry of 3x5 conv1, and evaluate conv2 adaptation on top of cand9_mix (weights and camera equations only).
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

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def fit_psd_family(name, build_S_fn, x0_sp, x0_rgb=[0.0, 0.0, 1.7, 2.0, 1.3]):
    n_sp = len(x0_sp)
    def build_Spp(params):
        S_p = build_S_fn(params[:n_sp])
        if S_p is None: return None, None, None
        S_p = np.maximum(S_p, 1e-12); S_p /= S_p.mean()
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
    cvs = []
    for fold in range(4):
        val = np.arange(fold, 32, 4); tr = np.setdiff1d(np.arange(32), val)
        rf = minimize(loss, res.x, args=(tr,), method='Nelder-Mead', options={'maxiter': 5000})
        Sf, _, _ = build_Spp(rf.x)
        cvs.append(np.std(0.5 * np.log(np.sum((W1m[val] @ Sf) * W1m[val], axis=1))))
    sd = np.sqrt(np.diag(C_rgb)); Rrgb = C_rgb / np.outer(sd, sd)
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_b = np.fft.ifft2(S_p * H2d**2).real
    print(f"Family {name:24s} | in={np.sqrt(res.fun):.4f} | CV={np.mean(cvs):.4f} | R(0,1)={R_p[0,1]:.4f} R(1,1)={R_p[1,1]:.4f} R(0,2)={R_p[0,2]:.4f} | Rb(0)={R_b[0,0]:.4f} | ratio={(1-R_p[0,2])/(1-R_p[0,1]+1e-9):.2f}")
    print(f"    sp={np.round(np.exp(res.x[:n_sp]), 4)} | R_rgb=(RG:{Rrgb[0,1]:.3f}, GB:{Rrgb[1,2]:.3f}, RB:{Rrgb[0,2]:.3f})")
    return Spp, C_rgb, R_p, res.x

def S_powerlaw(p):
    beta, f0 = np.exp(p[0]), np.exp(p[1])
    if beta > 8 or beta < 0.5: return None
    return 1.0 / (f0**2 + r2_f)**(beta / 2.0)

def S_matern12(p):
    # Exact 2D PSD of exp(-d/L) is (f0^2 + r^2)^(-3/2) -> beta = 3.0!
    f0 = np.exp(p[0])
    return 1.0 / (f0**2 + r2_f)**1.5

def S_sepmarkov(p):
    # Exact 2D PSD of rho^(|dh|+|dw|)
    rho = 1.0 / (1.0 + np.exp(-p[0]))
    if rho > 0.999 or rho < 0.1: return None
    s1 = (1 - rho**2) / (1 + rho**2 - 2 * rho * np.cos(2 * np.pi * fx))
    s2 = (1 - rho**2) / (1 + rho**2 - 2 * rho * np.cos(2 * np.pi * fy))
    return s1 * s2

def S_2comp(p):
    # 2-component natural photo: smooth (beta=4) + sharp-edge (beta=2)
    f0_s, f0_e = np.exp(p[0]), np.exp(p[1])
    w_e = 1.0 / (1.0 + np.exp(-p[2]))
    Ss = 1.0 / (f0_s**2 + r2_f)**2.0; Ss /= Ss.mean()
    Se = 1.0 / (f0_e**2 + r2_f)**1.0; Se /= Se.mean()
    return (1 - w_e) * Ss + w_e * Se

print("=== 1. FOLDED-BN PSD FAMILY COMPARISON ON conv1_w ===")
Spp_pl, Crgb_pl, Rp_pl, x_pl = fit_psd_family("PowerLaw (beta, f0)", S_powerlaw, [np.log(3.5), np.log(0.017)])
Spp_m12, Crgb_m12, Rp_m12, x_m12 = fit_psd_family("DeadLeaves Mat-1/2(b=3)", S_matern12, [np.log(0.01)])
Spp_sm, Crgb_sm, Rp_sm, x_sm = fit_psd_family("SepMarkov rho^(|h|+|w|)", S_sepmarkov, [3.0])
Spp_2c, Crgb_2c, Rp_2c, x_2c = fit_psd_family("2-Comp (b=4 + b=2)", S_2comp, [np.log(0.02), np.log(0.05), -2.0])

# 2. H vs V frequency transfer asymmetry of cand9_mix (3x5 conv1)
print("\n=== 2. H vs V FREQUENCY TRANSFER ASYMMETRY OF cand9_mix (3x5 conv1!) ===")
c9 = np.load('/work/cand9_mix_b2b3.npz')
W1_c9 = c9['conv1_w']
mu_u_0 = 0.5 + M @ (mu_p - 0.5)
dydv = gamma * (2.0 * mu_u_0)**(gamma - 1.0)
G_col = np.diag(dydv) @ M
F_w1 = np.fft.fft2(w1, s=(64, 64), axes=(2, 3))
F_c9 = np.fft.fft2(np.einsum('ocHW,cj->ojHW', W1_c9, G_col), s=(64, 64), axes=(2, 3))
lum_w1 = np.sum(F_w1, axis=1)
lum_c9 = np.sum(F_c9, axis=1) * H2d[None, :, :]
print("Freq f   | H_1d  | Vertical (3-tap H) | Horizontal (5-tap W) | Diagonal")
for idx in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
    rv = np.sqrt(np.sum(np.abs(lum_c9[:, idx, 0])**2) / np.sum(np.abs(lum_w1[:, idx, 0])**2))
    rh = np.sqrt(np.sum(np.abs(lum_c9[:, 0, idx])**2) / np.sum(np.abs(lum_w1[:, 0, idx])**2))
    rd = np.sqrt(np.sum(np.abs(lum_c9[:, idx, idx])**2) / np.sum(np.abs(lum_w1[:, idx, idx])**2))
    print(f"f={freqs[idx]:.4f} | {H1d[idx]:.3f} |       {rv:.4f}       |        {rh:.4f}        |  {rd:.4f}")

# 3. Evaluate conv2 Wiener compensation on top of cand9_mix under BOTH smooth (b=3.5) and edge (b=2.5) priors!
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

def build_c2_mats(W1c, b1c, reg_fn):
    Spp0, Spy0, Syy0 = reg_fn(0, 0)
    mu_t = b1 + W1m @ mu_Pp; mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for dh2 in range(-4, 5):
        for dw2 in range(-2, 3):
            Spp, Spy, Syy = reg_fn(2*dh2, 2*dw2)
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
    Stt = np.zeros((32, 5, 3, 32, 5, 3)); Sth = np.zeros((32, 5, 3, 32, 5, 3)); Shh = np.zeros((32, 5, 3, 32, 5, 3))
    for ih, ph1 in enumerate(range(-2, 3)):
        for iw, pw1 in enumerate(range(-1, 2)):
            for jh, ph2 in enumerate(range(-2, 3)):
                for jw, pw2 in enumerate(range(-1, 2)):
                    Stt[:, ih, iw, :, jh, jw] = B_tt[(ph1 - ph2, pw1 - pw2)]
                    Sth[:, ih, iw, :, jh, jw] = B_th[(ph1 - ph2, pw1 - pw2)]
                    Shh[:, ih, iw, :, jh, jw] = B_hh[(ph1 - ph2, pw1 - pw2)]
    return Stt.reshape(480, 480), Sth.reshape(480, 480), Shh.reshape(480, 480), np.repeat(H_t[:, 0], 15), np.repeat(H_h[:, 0], 15)

W1_c9m = W1_c9.reshape(32, 45); b1_c9 = c9['conv1_b']
Stt_s, Sth_s, Shh_s, muAt_s, muAh_s = build_c2_mats(W1_c9m, b1_c9, reg_s)
Stt_e, Sth_e, Shh_e, muAt_e, muAh_e = build_c2_mats(W1_c9m, b1_c9, reg_e)

print("\n=== 3. CONV2 WIENER ON TOP OF cand9_mix (SMOOTH + EDGE MIXTURE) ===")
for lam in [0.3, 0.1, 0.03]:
    W2_mix = (W2m @ (0.5*Sth_s + 0.5*Sth_e) + lam * W2m) @ np.linalg.inv(0.5*Shh_s + 0.5*Shh_e + lam * np.eye(480))
    # Evaluate on BOTH smooth and edge!
    def r2_sr(W2c, Stt, Sth, Shh):
        vt = np.sum((W2m @ Stt) * W2m, axis=1)
        vh = np.sum((W2c @ Shh) * W2c, axis=1)
        cth = np.sum((W2c @ Sth.T) * W2m, axis=1)
        return 1.0 - (vt + vh - 2*cth).sum() / vt.sum(), np.mean(np.sqrt(vh/vt))
    r2s0, srs0 = r2_sr(W2m, Stt_s, Sth_s, Shh_s)
    r2e0, sre0 = r2_sr(W2m, Stt_e, Sth_e, Shh_e)
    r2s, srs = r2_sr(W2_mix, Stt_s, Sth_s, Shh_s)
    r2e, sre = r2_sr(W2_mix, Stt_e, Sth_e, Shh_e)
    dw = np.linalg.norm(W2_mix - W2m) / np.linalg.norm(W2m)
    print(f"  lam={lam:.2f} (dw={dw:.3f}): Smooth R2 {r2s0:.4f}->{r2s:.4f} (sr {srs0:.3f}->{srs:.3f}) | Edge R2 {r2e0:.4f}->{r2e:.4f} (sr {sre0:.3f}->{sre:.3f})")
