# WHY: Analytically evaluate variance-preserving, 32ch Optimal-Transport, linearized-gamma (Green-preserving), and smooth+edge mixture conv1 operators at both conv1 and conv2 (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

NET_KEYS = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b',
            'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b',
            'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']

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
    return get_covs, cp[:, 0], cy[:, 0], nvar

reg_s, mup_s, muy_s, nvar_s = make_regime(np.exp(resA.x[0]), np.exp(resA.x[1]))
reg_e, mup_e, muy_e, nvar_e = make_regime(2.5, 0.025)

mu_Pp = np.array([mup_s[c] for (c, _, _) in coords])
mu_Py = np.array([muy_s[c] for (c, _, _) in coords])

Spp_s, Spy_s, Syy_s = reg_s(0, 0)
Spp_e, Spy_e, Syy_e = reg_e(0, 0)
Spp_lin, Spy_lin, Syy_lin = reg_s(0, 0, orders=[1])

def mat_pow(A, p):
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    return (vecs * (np.maximum(vals, 1e-12)**p)) @ vecs.T

def ot32(W1_mat, Spp, Spy, Syy):
    Sz = W1_mat @ Spp @ W1_mat.T
    Syy_ih = mat_pow(Syy, -0.5)
    Sz_h = mat_pow(Sz, 0.5)
    Up, _, Vtp = np.linalg.svd(Sz_h @ (W1_mat @ Spy @ Syy_ih), full_matrices=False)
    return Sz_h @ (Up @ Vtp) @ Syy_ih

# Construct our 5 distinct new analytical conv1 operators:
W_mmse = W1m @ Spy_s @ np.linalg.inv(Syy_s)
vt_s = np.sum((W1m @ Spp_s) * W1m, axis=1)
vh_s = np.sum((W_mmse @ Syy_s) * W_mmse, axis=1)

W_c6_vm = W_mmse / np.sqrt(vh_s / vt_s)[:, None]                        # Cand 6: Variance-matched Wiener (1/rho)
W_c7_ot = ot32(W1m, Spp_s, Spy_s, Syy_s)                                # Cand 7: 32ch Optimal-Transport (exact Cov match)
W_c8_lin = W1m @ Spy_lin @ np.linalg.inv(Syy_lin)                       # Cand 8: Linearized-gamma Wiener (Green=0.94!)
W_c9_mix = W1m @ (0.5*Spy_s + 0.5*Spy_e) @ np.linalg.inv(0.5*Syy_s + 0.5*Syy_e)  # Cand 9: Smooth+Edge Mixture Wiener
W_c10_lin_ot = ot32(W1m, Spp_lin, Spy_lin, Syy_lin)                     # Cand 10: Linearized-gamma + 32ch OT!

# Precompute shifted conv2 matrices for smooth regime to get exact conv2_b, conv3_b and conv2 R^2!
fact_r = np.array([math.factorial(n) for n in range(17)], dtype=float)
def relu_hc(mu, sig, N_max=16):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t); c[1] = sig * Phi_t
    He_mt = np.zeros(N_max); He_mt[0] = 1.0
    if N_max > 1: He_mt[1] = -t
    for m in range(2, N_max): He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1): c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

def relu_moments(mu, sig):
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m = sig * (t * Phi_t + phi_t)
    e2 = (mu**2 + sig**2) * Phi_t + mu * sig * phi_t
    return m, e2 - m**2

sh_covs_s = {(dh2, dw2): reg_s(2*dh2, 2*dw2) for dh2 in range(-4, 5) for dw2 in range(-2, 3)}
sh_covs_e = {(dh2, dw2): reg_e(2*dh2, 2*dw2) for dh2 in range(-4, 5) for dw2 in range(-2, 3)}

def eval_conv2(W1c, b1c, sh_covs):
    Spp0, Spy0, Syy0 = sh_covs[(0, 0)]
    mu_t = b1 + W1m @ mu_Pp
    mu_h = b1c + W1c @ mu_Py
    sig_t = np.sqrt(np.sum((W1m @ Spp0) * W1m, axis=1))
    sig_h = np.sqrt(np.sum((W1c @ Syy0) * W1c, axis=1))
    H_t = np.array([relu_hc(mu_t[k], sig_t[k], 16) for k in range(32)])
    H_h = np.array([relu_hc(mu_h[k], sig_h[k], 16) for k in range(32)])
    mu_at = H_t[:, 0]; mu_ah = H_h[:, 0]
    vat = np.array([relu_moments(mu_t[k], sig_t[k])[1] for k in range(32)])
    vah = np.array([relu_moments(mu_h[k], sig_h[k])[1] for k in range(32)])
    B_tt, B_th, B_hh = {}, {}, {}
    for (dh2, dw2), (Spp, Spy, Syy) in sh_covs.items():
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
    Stt = Stt.reshape(480, 480); Sth = Sth.reshape(480, 480); Shh = Shh.reshape(480, 480)
    b2c = b2 + w2_dc @ (mu_at - mu_ah)
    vt2 = np.sum((W2m @ Stt) * W2m, axis=1)
    vh2 = np.sum((W2m @ Shh) * W2m, axis=1)
    cth2 = np.sum((W2m @ Sth.T) * W2m, axis=1)
    r2_2 = 1.0 - (vt2 + vh2 - 2 * cth2).sum() / vt2.sum()
    sr2 = np.mean(np.sqrt(vh2 / vt2))
    # conv3_b compensation
    mu_z2_t = b2 + w2_dc @ mu_at
    mu_z2_h = b2c + w2_dc @ mu_ah
    mu_a2_t = np.array([relu_moments(mu_z2_t[m], np.sqrt(vt2[m]))[0] for m in range(64)])
    mu_a2_h = np.array([relu_moments(mu_z2_h[m], np.sqrt(vh2[m]))[0] for m in range(64)])
    b3c = b3 + w3_dc @ (mu_a2_t - mu_a2_h)
    return r2_2, sr2, b2c, b3c

def save_cand(path, overrides):
    d = {k: np.array(W[k], dtype=np.float64) for k in NET_KEYS}
    for k, v in overrides.items():
        arr = np.array(v, dtype=np.float64)
        assert arr.shape == W[k].shape and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
        d[k] = arr
    np.savez(path, **d)

print("=== ANALYTICAL CONV2 COMPARISON (WITH EXACT b2, b3 COMPENSATION) ===")
for fname, label, Wc in [
    (None,                         "Ref: cand3 MMSE(b=3.5)   ", W_mmse),
    ('/work/cand6_vm_b2b3.npz',    "cand6: VarMatch(1/rho)   ", W_c6_vm),
    ('/work/cand7_ot32_b2b3.npz',  "cand7: 32ch OT CovMatch  ", W_c7_ot),
    ('/work/cand8_lin_b2b3.npz',   "cand8: LinGamma Wiener   ", W_c8_lin),
    ('/work/cand9_mix_b2b3.npz',   "cand9: Smooth+Edge Mix   ", W_c9_mix),
    ('/work/cand10_lin_ot.npz',    "cand10: LinGamma+32ch OT ", W_c10_lin_ot),
]:
    b1c = b1 + W1m @ mu_Pp - Wc @ mu_Py
    r2_s, sr_s, b2c, b3c = eval_conv2(Wc, b1c, sh_covs_s)
    r2_e, sr_e, _, _ = eval_conv2(Wc, b1c, sh_covs_e)
    db2 = np.linalg.norm(b2c - b2); db3 = np.linalg.norm(b3c - b3)
    print(f"  {label} | w1_l2={np.linalg.norm(Wc):5.2f} | Smooth c2: R2={r2_s:.4f} sr={sr_s:.3f} | Edge c2: R2={r2_e:.4f} sr={sr_e:.3f} | |db2|={db2:.2f} |db3|={db3:.2f}")
    if fname is not None:
        save_cand(fname, {'conv1_w': Wc.reshape(32, 3, 3, 5), 'conv1_b': b1c, 'conv2_b': b2c, 'conv3_b': b3c})
