# WHY: Infer the training photographs' RGB covariance and spatial PSD from conv1_w's folded-BN variance uniformity, and recompute the exact camera error budget.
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

# 1. Exact mean from conv1_b = beta_bn - w1_dc @ mu_xp
A = np.column_stack([-w1_dc, np.ones(32)])
sol, _, _, _ = np.linalg.lstsq(A, b1, rcond=None)
mu_xp = sol[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1_est = b1 + w1_dc @ mu_xp
print("=== 1. INFERRED MEAN & conv1 BN BETA ===")
print(f"mu_p  = {np.round(mu_p, 4)}, mu_xp = {np.round(mu_xp, 4)}")
print(f"beta1_est: mean={beta1_est.mean():+.4f}, std={beta1_est.std():.4f}, min={beta1_est.min():+.4f}, max={beta1_est.max():+.4f}")

# 2. Fit parametric spatial-color covariance Sigma_pp to make log(w_k^T Sigma_pp w_k) uniform!
# Note: overall scale of Sigma_pp is fixed by assuming median(gamma_bn) = 1.0 (or std_p ~ 0.25).
# Let's check BOTH the relative shape (which is scale-invariant!) AND the implied std_p if median(sig_Z)=1.0!
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]

# Precompute lag indices for fast evaluation
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# Model A: Separable color C_rgb (symmetric positive definite: s_R, s_G, s_B, rho_RG, rho_GB, rho_RB)
#          x isotropic power-law spatial PSD (f0^2 + r2)^(-beta/2)
def build_Spp_A(params):
    # params: [log_beta, log_f0, log_sG_over_sR, log_sB_over_sR, z_RG, z_GB, z_RB]
    beta = np.exp(params[0])
    f0 = np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    # ensure PSD
    eigvals = np.linalg.eigvalsh(R_rgb)
    if eigvals.min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_A(params):
    Spp, _, _ = build_Spp_A(params)
    if Spp is None:
        return 1e6
    var_z = np.sum((W1m @ Spp) * W1m, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    log_s = 0.5 * np.log(var_z)
    # Minimize variance of log(sig_Z) across the 32 filters (scale invariant!)
    return np.var(log_s)

# Also Model B: Allow different spatial PSD for luminance vs chrominance, and check anisotropy (H vs W)!
# And Model C: Generalized Gaussian / Matérn R(d) = exp(-(d/L)^p)
dh_g, dw_g = np.meshgrid(np.minimum(np.arange(64), 64 - np.arange(64)),
                         np.minimum(np.arange(64), 64 - np.arange(64)), indexing='ij')

def build_Spp_C(params):
    # params: [log_L, log_p, log_aniso, log_sG, log_sB, z_RG, z_GB, z_RB]
    L = np.exp(params[0])
    p = np.exp(params[1])
    aniso = np.exp(params[2])  # stretch factor for dh vs dw
    s = np.array([1.0, np.exp(params[3]), np.exp(params[4])])
    r_rg, r_gb, r_rb = np.tanh(params[5]), np.tanh(params[6]), np.tanh(params[7])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    dist = np.sqrt((aniso * dh_g)**2 + dw_g**2)
    R_p = np.exp(-(dist / L)**p)
    # Check PSD of R_p via FFT
    S_p = np.fft.fft2(R_p).real
    if S_p.min() < -1e-4:
        return None, None, None
    Spp = C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx]
    return Spp, C_rgb, R_p

def loss_C(params):
    Spp, _, _ = build_Spp_C(params)
    if Spp is None:
        return 1e6
    var_z = np.sum((W1m @ Spp) * W1m, axis=1)
    if np.any(var_z <= 0):
        return 1e6
    return np.var(0.5 * np.log(var_z))

resA = minimize(loss_A, [np.log(3.5), np.log(1/32), 0.0, 0.0, 1.3, 1.3, 1.1], method='Nelder-Mead', options={'maxiter': 5000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
# Rescale C_rgbA so median(sig_zA) = 1.0 (corresponding to BN gamma ~ 1.0)
scaleA = 1.0 / np.median(sig_zA)
s_xpA = scaleA * np.sqrt(np.diag(C_rgbA))
s_pA = 0.25 * s_xpA
R_rgbA = C_rgbA / np.outer(np.sqrt(np.diag(C_rgbA)), np.sqrt(np.diag(C_rgbA)))
print("\n=== 2A. FITTED POWER-LAW PSD MODEL (from conv1_w alone) ===")
print(f"std(log sig_Z) = {np.sqrt(resA.fun):.4f} (down from 0.4929!)")
print(f"beta = {np.exp(resA.x[0]):.3f}, f0 = {np.exp(resA.x[1]):.5f}")
print(f"R_p(0,1)={R_pA[0,1]:.4f}, R_p(0,2)={R_pA[0,2]:.4f}, R_p(1,1)={R_pA[1,1]:.4f}, R_p(0,4)={R_pA[0,4]:.4f}")
print(f"Implied std_p (if median BN gamma=1): R={s_pA[0]:.4f}, G={s_pA[1]:.4f}, B={s_pA[2]:.4f}")
print("Implied RGB corr matrix:\n", np.round(R_rgbA, 4))

resC = minimize(loss_C, [np.log(10.0), np.log(1.0), 0.0, 0.0, 0.0, 1.3, 1.3, 1.1], method='Nelder-Mead', options={'maxiter': 5000})
SppC, C_rgbC, R_pC = build_Spp_C(resC.x)
sig_zC = np.sqrt(np.sum((W1m @ SppC) * W1m, axis=1))
scaleC = 1.0 / np.median(sig_zC)
s_pC = 0.25 * scaleC * np.sqrt(np.diag(C_rgbC))
R_rgbC = C_rgbC / np.outer(np.sqrt(np.diag(C_rgbC)), np.sqrt(np.diag(C_rgbC)))
print("\n=== 2C. FITTED STRETCHED-EXP MODEL (from conv1_w alone) ===")
print(f"std(log sig_Z) = {np.sqrt(resC.fun):.4f}")
print(f"L = {np.exp(resC.x[0]):.3f}, p = {np.exp(resC.x[1]):.3f}, aniso(H/W) = {np.exp(resC.x[2]):.3f}")
print(f"R_p(0,1)={R_pC[0,1]:.4f}, R_p(1,0)={R_pC[1,0]:.4f}, R_p(0,2)={R_pC[0,2]:.4f}, R_p(1,1)={R_pC[1,1]:.4f}, R_p(0,4)={R_pC[0,4]:.4f}")
print(f"Implied std_p (if median BN gamma=1): R={s_pC[0]:.4f}, G={s_pC[1]:.4f}, B={s_pC[2]:.4f}")
print("Implied RGB corr matrix:\n", np.round(R_rgbC, 4))

# 3. Also check: what does conv1_w say about a 2-component (lum vs chroma) model, or direct 3x5 stationary autocorrelation?
# Wait: with 32 filters, let's check per-channel sig_zC to see if any outlier filters exist!
sig_zC_norm = sig_zC * scaleC
print("\nPer-channel implied BN gamma (model C):")
print(np.round(sig_zC_norm, 3))
print(f"min={sig_zC_norm.min():.3f}, max={sig_zC_norm.max():.3f}, mean={sig_zC_norm.mean():.3f}")

# 4. Now recompute the EXACT Mehler error budget using Model A (and Model C) with the TRUE inferred mu_p!
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(35); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

def budget_for_model(label, C_rgb_p, R_p):
    S_p = np.maximum(np.fft.fft2(R_p).real, 0.0)
    R_p_c = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    mu_u = 0.5 + M @ (mu_p - 0.5)
    C_rgb_u_sp = M @ C_rgb_p @ M.T
    sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
    print(f"\n================ MEHLER BUDGET: {label} ================")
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

    for lbl, Wc, S_eval in [
        ("Tangent 1/gamma, no deconv", W_tan, Syy),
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
        print(f"  {lbl:30s}: rel_MSE={mse/tot_sig:.4f} (R^2={1-mse/tot_sig:.4f}) | mean_r={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(vh/vt).mean():.3f} | noise={nvar/tot_sig:.4f}")

    # Per-channel worst 10 for Wiener
    vt = np.sum((W1m @ Spp) * W1m, axis=1)
    vh = np.sum((W_wien @ Syy) * W_wien, axis=1)
    cth = np.sum((W_wien @ Spy.T) * W1m, axis=1)
    r2_ch = (cth**2) / (vt * vh)
    print("  Worst 10 channels (ch | R^2 | std_rat | true_sigZ | w1_l2 -> w_wien_l2):")
    for ch in np.argsort(r2_ch)[:10]:
        print(f"    ch {ch:2d} | R^2={r2_ch[ch]:.4f} | std_rat={np.sqrt(vh[ch]/vt[ch]):.3f} | sigZ={np.sqrt(vt[ch]):.3f} | {np.linalg.norm(w1[ch]):4.2f} -> {np.linalg.norm(W_wien[ch]):5.2f}")

budget_for_model("Model A (weight-inferred power-law)", (0.25 * scaleA)**2 * C_rgbA, R_pA)
budget_for_model("Model C (weight-inferred stretched-exp)", (0.25 * scaleC)**2 * C_rgbC, R_pC)
