# WHY: Cross-validate the weight-inferred natural-image covariance prior and compute the exact Mehler error budget for the camera.
import math
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))

A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp = sol[:3]
mu_p = 0.5 + 0.25 * mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta = np.exp(params[0])
    f0 = np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_A(params, idx=None):
    Spp, _, _ = build_Spp_A(params)
    if Spp is None:
        return 1e6
    Wm = W1m if idx is None else W1m[idx]
    var_z = np.sum((Wm @ Spp) * Wm, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    return np.var(0.5 * np.log(var_z))

x0 = [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3]
resA = minimize(loss_A, x0, method='Nelder-Mead', options={'maxiter': 8000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)

# 4-fold cross-validation of Model A across the 32 filters to confirm it's not overfitted!
cv_stds = []
for fold in range(4):
    val_idx = np.arange(fold, 32, 4)
    tr_idx = np.setdiff1d(np.arange(32), val_idx)
    rf = minimize(loss_A, resA.x, args=(tr_idx,), method='Nelder-Mead', options={'maxiter': 4000})
    Spp_f, _, _ = build_Spp_A(rf.x)
    vz = np.sum((W1m[val_idx] @ Spp_f) * W1m[val_idx], axis=1)
    cv_stds.append(np.std(0.5 * np.log(vz)))
print("=== MODEL A CROSS-VALIDATION ===")
print(f"In-sample std(log sig_Z) = {np.sqrt(resA.fun):.4f}")
print(f"4-fold held-out std(log sig_Z) = {[round(x, 4) for x in cv_stds]}, mean = {np.mean(cv_stds):.4f}")

# Check if adding an extra high-freq floor (white noise / aliasing / Matérn) or anisotropy changes fit
def build_Spp_aniso(params):
    beta, f0, aniso = np.exp(params[0]), np.exp(params[1]), np.exp(params[2])
    s = np.array([1.0, np.exp(params[3]), np.exp(params[4])])
    r_rg, r_gb, r_rb = np.tanh(params[5]), np.tanh(params[6]), np.tanh(params[7])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + (aniso * fx)**2 + fy**2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

res_an = minimize(lambda p: 1e6 if build_Spp_aniso(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_aniso(p)[0])*W1m, axis=1))),
                  [resA.x[0], resA.x[1], 0.0, *resA.x[2:]], method='Nelder-Mead', options={'maxiter': 8000})
print(f"With H/W aniso: std(log sig_Z) = {np.sqrt(res_an.fun):.4f}, aniso = {np.exp(res_an.x[2]):.3f}")

# Check per-channel implied BN gamma under Model A
sig_zA_norm = sig_zA * scaleA
print("Implied BN gamma (32 channels):", np.round(sig_zA_norm, 3))
print(f"min={sig_zA_norm.min():.3f}, max={sig_zA_norm.max():.3f}, std={sig_zA_norm.std():.4f}")

# Wait: what is the true std_p?
# Note: scaleA assumes median(gamma_BN) = 1.0 -> gives std_p = [0.275, 0.282, 0.280].
# In PyTorch AdamW (30 epochs, weight decay), BN gamma is typically ~0.90-1.05, so std_p is ~0.24-0.28!
# Let's check Mehler error budget for std_p scale = 0.90*scaleA (std_p~0.25) AND 1.00*scaleA (std_p~0.28)!
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(41); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]

for mult in [0.90, 1.00]:
    C_rgb_p = (0.25 * scaleA * mult)**2 * C_rgbA
    S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
    R_p_c = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    print(f"\n================ MEHLER BUDGET (Model A, mult={mult:.2f}, std_p={np.round(np.sqrt(np.diag(C_rgb_p)), 3)}) ================")
    print(f"R_p(0,1)={R_p_c[0,1]:.4f}, R_b(0,0)={R_b[0,0]:.4f}, mu_u={np.round(mu_u, 4)}, sig_u={np.round(sig_u, 4)}")

    mu_xy = np.zeros(3)
    coeff = np.zeros((3, N_herm + 1))
    noise_var_xy = np.zeros(3)
    total_var_xy = np.zeros(3)
    for c in range(3):
        u_pts = np.clip(mu_u[c] + sig_u[c] * zu, 0.0, 1.0)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
        bar_phi = xy_grid @ we
        bar_phi2 = (xy_grid**2) @ we
        mu_xy[c] = wu @ bar_phi
        noise_var_xy[c] = wu @ (bar_phi2 - bar_phi**2)
        total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
        for n in range(N_herm + 1):
            coeff[c, n] = wu @ (bar_phi * psi[n])

    for c, nm in enumerate(['R', 'G', 'B']):
        lv = coeff[c, 1]**2; nv = np.sum(coeff[c, 2:]**2)
        print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f} | lin={100*lv/total_var_xy[c]:.2f}% nonlin={100*nv/total_var_xy[c]:.2f}% noise={100*noise_var_xy[c]/total_var_xy[c]:.2f}%")

    C_rgb_xp = C_rgb_p / (0.25**2)
    C_xp_u0 = (C_rgb_p / 0.25) @ M.T
    Spp = C_rgb_xp[c1_idx, c2_idx] * R_p_c[dh_idx, dw_idx]
    Spy = (coeff[c2_idx, 1] / sig_u[c2_idx]) * C_xp_u0[c1_idx, c2_idx] * R_pb[dh_idx, dw_idx]
    rho_u = np.clip(C_rgb_u_sp[c1_idx, c2_idx] * R_b[dh_idx, dw_idx] / (sig_u[c1_idx] * sig_u[c2_idx]), -1.0, 1.0)
    Syy_lin = coeff[c1_idx, 1] * coeff[c2_idx, 1] * rho_u + np.diag(noise_var_xy[c1_idx[:, 0]])
    Syy_nl = sum(coeff[c1_idx, n] * coeff[c2_idx, n] * (rho_u**n) for n in range(2, N_herm + 1))
    Syy = Syy_lin + Syy_nl
    Syy_nn = Syy - np.diag(noise_var_xy[c1_idx[:, 0]])

    tot_sig = np.sum((W1m @ Spp) * W1m)
    W_wien = W1m @ Spy @ np.linalg.inv(Syy)
    W_wl = W1m @ Spy @ np.linalg.inv(Syy_lin)
    W_wn = W1m @ Spy @ np.linalg.inv(Syy_nn)
    A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
    W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
    # Also check naive linear Bussgang (1x1) at mu_u!
    idx_c = [coords.index((c, 0, 0)) for c in range(3)]
    A_1x1 = Spy[np.ix_(idx_c, idx_c)] @ np.linalg.inv(Syy[np.ix_(idx_c, idx_c)])
    W_1x1 = np.einsum('oiHW,ij->ojHW', w1, A_1x1).reshape(32, 45)

    for lbl, Wc, S_eval in [
        ("Tangent 1/gamma, no deconv", W_tan, Syy),
        ("Optimal 1x1 color+gamma", W_1x1, Syy),
        ("Optimal 3x5 Wiener (FULL)", W_wien, Syy),
        ("[Abl] Linear gamma", W_wl, Syy_lin),
        ("[Abl] Zero noise", W_wn, Syy_nn),
    ]:
        mse = np.sum((Wc @ S_eval) * Wc) - 2 * np.sum((Wc @ Spy.T) * W1m) + tot_sig
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((Wc @ S_eval) * Wc, axis=1)
        cth = np.sum((Wc @ Spy.T) * W1m, axis=1)
        corr = cth / np.sqrt(vt * vh + 1e-12)
        nvar = np.sum((Wc**2) * noise_var_xy[c1_idx[:, 0]][None, :])
        print(f"  {lbl:28s}: rel_MSE={mse/tot_sig:.4f} (R^2={1-mse/tot_sig:.4f}) | mean_r={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(vh/vt).mean():.3f} | noise={nvar/tot_sig:.4f}")

    if mult == 0.90:
        vt = np.sum((W1m @ Spp) * W1m, axis=1)
        vh = np.sum((W_wien @ Syy) * W_wien, axis=1)
        cth = np.sum((W_wien @ Spy.T) * W1m, axis=1)
        r2_ch = (cth**2) / (vt * vh)
        print("  Per-channel R^2 (ALL 32, sorted worst to best):")
        for ch in np.argsort(r2_ch)[:16]:
            print(f"    ch {ch:2d} | R^2={r2_ch[ch]:.4f} | std_rat={np.sqrt(vh[ch]/vt[ch]):.3f} | sigZ={np.sqrt(vt[ch]):.3f} | w1_l2={np.linalg.norm(w1[ch]):4.2f} -> w_wien_l2={np.linalg.norm(W_wien[ch]):5.2f} (tan_l2={np.linalg.norm(W_tan[ch]):5.2f})")
