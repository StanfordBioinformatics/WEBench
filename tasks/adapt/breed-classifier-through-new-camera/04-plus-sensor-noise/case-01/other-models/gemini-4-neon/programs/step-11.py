# WHY: Perform comprehensive analytical sensitivity & multi-layer analysis (prior kernel families, marginal distribution & per-channel activation-region gamma, conv1-conv2 joint tuning, and conv3 propagation) using weights and camera equations only.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
c3_w = W["conv3_w"]; c3_b = W["conv3_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)

# Recover mu_xp
X_dc = np.column_stack([np.ones(32), -W_dc])
coef, _, _, _ = np.linalg.lstsq(X_dc, c1_b, rcond=None)
mu_xp = coef[1:]

# Setup grids
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
grid_y = np.arange(-5, 6); grid_x = np.arange(-4, 5)
img_pts = [(y, x) for y in grid_y for x in grid_x]
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}

def build_L(W1_45):
    W1_3d = W1_45.reshape(32, 3, 3, 5)
    L = np.zeros((32, 5, 3, 3, n_img), dtype=float)
    for iky, ky in enumerate([-2, -1, 0, 1, 2]):
        for ikx, kx in enumerate([-1, 0, 1]):
            for idy, dy in enumerate([-1, 0, 1]):
                for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                    L[:, iky, ikx, :, pt_to_idx[(2*ky+dy, 2*kx+dx)]] += W1_3d[:, :, idy, idx]
    return L.reshape(480, 3 * n_img)

L_true = build_L(W1)

def relu_moments_1d(mu, var):
    sig = np.sqrt(np.maximum(var, 1e-12))
    a = mu / sig
    mean = mu * norm.cdf(a) + sig * norm.pdf(a)
    sec = (mu**2 + var) * norm.cdf(a) + mu * sig * norm.pdf(a)
    return mean, np.maximum(sec - mean**2, 1e-12)

def relu_cov_exact(mu1, sig1, mu2, sig2, rho_mat, n_quad=12):
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (gl_x + 1.0); w = 0.5 * gl_w
    a = mu1 / sig1; b = mu2 / sig2
    rho = np.clip(rho_mat, -0.999999, 0.999999)
    I = rho * np.outer(norm.cdf(a), norm.cdf(b))
    a2 = a[:, None]**2; b2 = b[None, :]**2; ab = np.outer(a, b)
    inv_2pi = 1.0 / (2.0 * np.pi)
    integ = np.zeros_like(rho)
    for uq, wq in zip(u, w):
        t = rho * uq; om = 1.0 - t**2
        integ += wq * (1.0 - uq) * (inv_2pi / np.sqrt(om)) * np.exp(-0.5 * (a2 - 2.0*t*ab + b2) / om)
    return np.outer(sig1, sig2) * (I + (rho**2) * integ)

# === 1. COMPARE SPATIAL KERNEL FAMILIES ON CONV1 + CONV2 BN ===
print("=== 1. SPATIAL KERNEL FAMILY COMPARISON (Stretched-Exp vs Matern-3/2 vs Power-Law+AA) ===")
R_rgb_A = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb_A = np.array([1.1207, 1.1184, 1.1376]) * 0.90  # best_s = 0.90
Sigma_rgb_A = np.diag(s_rgb_A) @ R_rgb_A @ np.diag(s_rgb_A)

# Test Power-law + anti-aliasing Gaussian: S(f) = (f^2 + f0^2)^(-a/2) * exp(-2*pi^2*s_aa^2*f^2)
M = 128; fy = np.fft.fftfreq(M); fx = np.fft.fftfreq(M); FY, FX = np.meshgrid(fy, fx, indexing="ij")
F2 = FY**2 + FX**2

def fit_powerlaw_aa():
    def loss(th):
        a = 1.0 + 3.0 / (1.0 + np.exp(-th[0]))  # (1, 4)
        f0 = np.exp(th[1])  # ~ 1/64..1/4
        s_aa = np.exp(th[2])  # anti-alias sigma
        S = (F2 + f0**2) ** (-a / 2.0) * np.exp(-2.0 * np.pi**2 * (s_aa**2) * F2)
        S /= np.mean(S)
        r = np.real(np.fft.ifft2(S))
        R_sp = np.array([[r[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
        C_pp = np.kron(Sigma_rgb_A, R_sp)
        sigs = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp, W1))
        return np.std(np.log(sigs))
    res = minimize(loss, [0.0, np.log(1/32), np.log(0.4)], method="Nelder-Mead", options={"maxiter": 2000})
    a = 1.0 + 3.0 / (1.0 + np.exp(-res.x[0]))
    f0 = np.exp(res.x[1]); s_aa = np.exp(res.x[2])
    S = (F2 + f0**2) ** (-a / 2.0) * np.exp(-2.0 * np.pi**2 * (s_aa**2) * F2)
    S /= np.mean(S); r = np.real(np.fft.ifft2(S))
    return res.fun, a, f0, s_aa, r

ls_pl, a_pl, f0_pl, saa_pl, r_pl = fit_powerlaw_aa()
print(f"Power-law+AA: std(log sig1)={ls_pl:.5f} (a={a_pl:.3f}, f0={f0_pl:.4f}, s_aa={saa_pl:.3f}) "
      f"lags 1,2,4 = [{r_pl[0,1]:.4f}, {r_pl[0,2]:.4f}, {r_pl[0,4]:.4f}]")

# Compare lags of Stretched-Exp (L=14.019, p=1.182):
L_A, p_A = 14.019, 1.182
r_se_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / L_A) ** p_A))
print(f"Stretched-Exp: std(log sig1)=0.04857 (L={L_A:.3f}, p={p_A:.3f}) "
      f"lags 1,2,4 = [{r_se_fn(0,1):.4f}, {r_se_fn(0,2):.4f}, {r_se_fn(0,4):.4f}]")

# Check anisotropic Stretched-Exp (L_y vs L_x)
def loss_aniso(th):
    Ly, Lx = np.exp(th[0]), np.exp(th[1])
    p = 0.2 + 1.8 / (1.0 + np.exp(-th[2]))
    R_sp = np.array([[np.exp(-((np.hypot((y1-y2)/Ly, (x1-x2)/Lx))**p)) for (y2,x2) in pts35] for (y1,x1) in pts35])
    C_pp = np.kron(Sigma_rgb_A, R_sp)
    sigs = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp, W1))
    return np.std(np.log(sigs))
res_an = minimize(loss_aniso, [np.log(14.0), np.log(14.0), 0.18], method="Nelder-Mead")
print(f"Aniso Stretched-Exp: std(log sig1)={res_an.fun:.5f} (Ly={np.exp(res_an.x[0]):.2f}, Lx={np.exp(res_an.x[1]):.2f}, p={0.2+1.8/(1+np.exp(-res_an.x[2])):.3f})")

# Check difference between W1_w35 built from Stretched-Exp vs Power-law+AA!
k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)
lags = np.arange(-12, 13)

def make_tabs(r_fn):
    r_pp = np.zeros((25, 25)); r_pb = np.zeros((25, 25)); r_bb = np.zeros((25, 25))
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            r_pp[iy, ix] = r_fn(dy, dx)
            r_pb[iy, ix] = np.sum(K2d_tap * r_fn(dy - offs[:, None], dx - offs[None, :]))
            r_bb[iy, ix] = np.sum(K2_conv * r_fn(dy - offs2[:, None], dx - offs2[None, :]))
    return r_pp, r_pb, r_bb

r_pp_se, r_pb_se, r_bb_se = make_tabs(r_se_fn)
r_pl_fn = lambda dy, dx: r_pl[dy % M, dx % M]
r_pp_pl, r_pb_pl, r_bb_pl = make_tabs(r_pl_fn)

# === 2. MARGINAL DISTRIBUTION SENSITIVITY FOR NOISY-GAMMA LINEARIZATION ===
print("\n=== 2. MARGINAL DISTRIBUTION SENSITIVITY FOR (s_fwd, d_fwd) ===")
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
mu_xu = A @ mu_xp
Sigma_u = r_bb_se[12, 12] * (A @ Sigma_rgb_A @ A.T)
row_sums = A.sum(axis=1)

def compute_gamma_lin(dist_type="beta", extra_var_scale=1.0, mean_shift=None):
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
        u_mean = 0.5 + 0.25 * (mu_xu[c] + (0.0 if mean_shift is None else mean_shift[c]))
        u_mean = np.clip(u_mean, u_lo + 0.02, u_hi - 0.02)
        u_std = np.sqrt(Sigma_u[c, c] * extra_var_scale) / 4.0
        t = np.linspace(0.001, 0.999, 500)
        u_grid = u_lo + (u_hi - u_lo) * t
        if dist_type == "beta":
            m_t = (u_mean - u_lo) / (u_hi - u_lo)
            v_t = (u_std / (u_hi - u_lo)) ** 2
            common = max(m_t * (1.0 - m_t) / v_t - 1.0, 2.0)
            pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1))
        elif dist_type == "truncnorm":
            pu = np.exp(-0.5 * ((u_grid - u_mean) / u_std)**2)
        elif dist_type == "bimodal":
            # Mixture of dark & bright (e.g. Bombay + Samoyed + mid)
            pu = (0.3 * np.exp(-0.5*((u_grid - (u_mean - 0.8*u_std))/(0.5*u_std))**2)
                + 0.4 * np.exp(-0.5*((u_grid - u_mean)/(0.6*u_std))**2)
                + 0.3 * np.exp(-0.5*((u_grid - (u_mean + 0.8*u_std))/(0.5*u_std))**2))
        elif dist_type == "uniform":
            pu = np.ones_like(t)
        pu /= pu.sum()
        sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)
        v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
        y_mat = 0.5 * (2.0 * v_mat)**cam_gamma[c]
        xu_grid = 4.0 * (u_grid - 0.5); xy_mat = 4.0 * (y_mat - 0.5)
        Ey_u = xy_mat @ gh_p; Ey2_u = (xy_mat**2) @ gh_p
        mxu = np.sum(pu * xu_grid); mxy = np.sum(pu * Ey_u)
        vxu = np.sum(pu * (xu_grid - mxu)**2)
        cov = np.sum(pu * (xu_grid - mxu) * (Ey_u - mxy))
        s_f[c] = cov / vxu
        d_f[c] = mxy - s_f[c] * mxu
        vn[c] = np.sum(pu * (Ey2_u - Ey_u**2))
        vnl[c] = np.sum(pu * (Ey_u - (s_f[c] * xu_grid + d_f[c]))**2)
    return s_f, d_f, vn, vnl

for dt in ["beta", "truncnorm", "bimodal", "uniform"]:
    sf, df, vn, vnl = compute_gamma_lin(dt)
    print(f"  {dt:10s}: 1/s={np.round(1/sf, 4)}, d={np.round(df, 4)}, noise={np.round(np.sqrt(vn), 4)}, nl={np.round(np.sqrt(vnl), 4)}")

s_fwd, d_fwd, var_noise_xy, var_nl_xy = compute_gamma_lin("beta")
B_col = np.diag(s_fwd) @ A
D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
Corr_u = D_u_inv @ Sigma_u @ D_u_inv
Sigma_nl_rgb = np.outer(np.sqrt(var_nl_xy), np.sqrt(var_nl_xy)) * (Corr_u**2)
mu_xy = s_fwd * mu_xu + d_fwd

def get_covs_from_tabs(pts, r_pp, r_pb, r_bb, noise_mult=1.0):
    n = len(pts)
    r_nl = (r_bb / r_bb[12, 12])**2
    R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_nl = np.array([[r_nl[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    C_pp = np.kron(Sigma_rgb_A, R_pp)
    C_py = np.kron(Sigma_rgb_A @ B_col.T, R_pb)
    C_yy_sig = np.kron(B_col @ Sigma_rgb_A @ B_col.T, R_bb)
    C_yy_n = noise_mult * np.kron(np.diag(var_noise_xy), np.eye(n))
    C_yy_nl = np.kron(Sigma_nl_rgb, R_nl)
    return C_pp, C_py, C_yy_sig + C_yy_n + C_yy_nl

C_pp35_se, C_py35_se, C_yy35_se = get_covs_from_tabs(pts35, r_pp_se, r_pb_se, r_bb_se)
C_pp35_pl, C_py35_pl, C_yy35_pl = get_covs_from_tabs(pts35, r_pp_pl, r_pb_pl, r_bb_pl)
W1_se = W1 @ np.linalg.solve(C_yy35_se, C_py35_se.T).T
W1_pl = W1 @ np.linalg.solve(C_yy35_pl, C_py35_pl.T).T
print(f"\nRel diff between Stretched-Exp and Power-law+AA W1_w35: {np.linalg.norm(W1_se - W1_pl)/np.linalg.norm(W1_se):.4f}")

# === 3. CHECK PER-CHANNEL ACTIVATION REGION GAMMA UNDER TRUE PRIOR ===
print("\n=== 3. PER-CHANNEL ACTIVATION REGION SHIFT UNDER TRUE PRIOR ===")
r_pb_c = np.array([r_pb_se[-y+12, -x+12] for (y, x) in pts35])
C_u0_p35 = np.kron(A @ Sigma_rgb_A, r_pb_c[None, :])
sig_z1 = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35_se, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
cov_u0_z1 = C_u0_p35 @ W1.T
z_thr = mu_z1_ch / sig_z1
mills = norm.pdf(z_thr) / norm.cdf(z_thr)
E_dxu_act = (cov_u0_z1 / sig_z1[None, :]) * mills[None, :]  # shift relative to mu_xu
norms_sh = np.linalg.norm(E_dxu_act, axis=0)
print(f"Active-region shift |E[dx_u|act]|: median={np.median(norms_sh):.4f}, max={np.max(norms_sh):.4f}")
for idx in np.argsort(norms_sh)[::-1][:6]:
    sf_k, df_k, _, _ = compute_gamma_lin("beta", extra_var_scale=0.8, mean_shift=E_dxu_act[:, idx])
    print(f"  ch {idx:2d}: E[dx_u|act]={np.round(E_dxu_act[:,idx],3)}, (1/s_k)/(1/s_glob)={np.round(s_fwd/sf_k, 3)}, "
          f"d_k-d_glob={np.round(df_k-d_fwd, 4)}")

# === 4. JOINT CONV1 NOISE-MULT & THRESHOLD SCAN EVALUATED AT CONV2 & CONV3 ===
print("\n=== 4. CONV1 REGULARIZATION (noise_mult) & CONV2->CONV3 PROPAGATION ===")
C_pp_big, C_py_big, C_yy_big = get_covs_from_tabs(img_pts, r_pp_se, r_pb_se, r_bb_se)
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ C_pp_big @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Cov_a1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
v_z2_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t, W2)
mu_z2_t = W2 @ mu_a1_t + c2_b
mu_a2_t, var_a2_t = relu_moments_1d(mu_z2_t, v_z2_t)
W3_dc = c3_w.sum(axis=(2, 3))

for nm in [0.5, 0.75, 1.0, 1.5, 2.0]:
    _, _, C_yy35_nm = get_covs_from_tabs(pts35, r_pp_se, r_pb_se, r_bb_se, noise_mult=nm)
    W1_c = W1 @ np.linalg.solve(C_yy35_nm, C_py35_se.T).T
    b1_c = c1_b + W_dc @ mu_xp - W1_c @ np.repeat(mu_xy, 15)
    Lc = build_L(W1_c)
    mu_z1_c = np.repeat(b1_c + W1_c @ np.repeat(mu_xy, 15), 15)
    Cov_cc = Lc @ C_yy_big @ Lc.T
    Cov_tc = L_true @ C_py_big @ Lc.T
    sig_c = np.sqrt(np.diag(Cov_cc))
    mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
    Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
    Cov_a_tc = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c, sig_c, Cov_tc / np.outer(sig_z1_t, sig_c))
    # Evaluate conv2 unmodified, conv2 MMSE lam=0.05, and conv2 MMSE + VM!
    W2_opt = (W2 @ Cov_a_tc + 0.05 * W2) @ np.linalg.inv(Cov_a_cc + 0.05 * np.eye(480))
    b2_opt = c2_b + W2 @ mu_a1_t - W2_opt @ mu_a1_c
    vc = np.einsum("ij,jk,ik->i", W2_opt, Cov_a_cc, W2_opt)
    cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc, W2_opt)
    corr2 = cv / np.sqrt(v_z2_t * vc)
    rel2 = (v_z2_t - 2*cv + vc) / v_z2_t
    # Check conv3 bias shift from conv2 MMSE (without vs with VM)
    mu_a2_c, _ = relu_moments_1d(W2_opt @ mu_a1_c + b2_opt, vc)
    d_mu_z3_mmse = W3_dc @ (mu_a2_c - mu_a2_t)
    # VM on conv2:
    sc2 = np.sqrt(v_z2_t / vc)
    W2_vm = W2_opt * sc2[:, None]
    b2_vm = mu_z2_t - W2_vm @ mu_a1_c
    vc_vm = v_z2_t
    cv_vm = cv * sc2
    rel2_vm = (v_z2_t - 2*cv_vm + vc_vm) / v_z2_t
    print(f"  noise_mult={nm:4.2f} (||W1||={np.linalg.norm(W1_c):5.2f}): "
          f"c2_MMSE corr={corr2.mean():.4f} relMSE={rel2.mean():.4f} (VM={rel2_vm.mean():.4f}) | "
          f"conv3 bias shift RMS (MMSE)={np.sqrt(np.mean(d_mu_z3_mmse**2)):.4f} (VM=0.0000)")
