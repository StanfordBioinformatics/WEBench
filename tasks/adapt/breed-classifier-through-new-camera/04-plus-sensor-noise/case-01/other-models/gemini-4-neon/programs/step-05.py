# WHY: Compute analytical pre-ReLU correlation and error decomposition (blur truncation vs noise vs gamma nonlin) for conv1_w under pointwise vs 3x5 Wiener vs 15x15 Wiener inversion.
import numpy as np

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]  # (32, 3, 3, 5)
c1_b = W["conv1_b"]  # (32,)

A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)

# 1. Exact analytical 1D noisy-gamma linearization parameters (from natural prior std_b=0.21)
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)

# Natural photograph model in x_p = 4*(p - 0.5):
# Pixel std ~ 0.25 in [0,1] => std(x_p) = 1.0, var(x_p) = 1.0
# Standard natural image RGB correlation matrix:
R_rgb = np.array([
    [1.00, 0.88, 0.80],
    [0.88, 1.00, 0.90],
    [0.80, 0.90, 1.00],
], dtype=float)
Sigma_rgb = 1.0 * R_rgb  # var = 1.0 per channel in x_p space

# Natural image 2D spatial autocorrelation via 1/f^alpha PSD on a 128x128 periodic grid
# (large enough that 15x15 lags have negligible wraparound)
M = 128
fy = np.fft.fftfreq(M)
fx = np.fft.fftfreq(M)
FY, FX = np.meshgrid(fy, fx, indexing="ij")
F2 = FY**2 + FX**2

def make_spatial_acorr(alpha=2.0, f0=1.0/64.0):
    S = (F2 + f0**2) ** (-alpha / 2.0)
    S /= np.mean(S)  # so autocorrelation at lag (0,0) is 1.0
    r = np.real(np.fft.ifft2(S))  # autocorrelation r[dy, dx]
    return S, r

S_p, r_pp = make_spatial_acorr(alpha=2.0, f0=1.0/64.0)

# Blur transfer function on MxM grid
k1d = np.zeros(M)
k1d[:6] = cam_blur[5:]
k1d[-5:] = cam_blur[:5]
K1d = np.real(np.fft.fft(k1d))
K2d = np.outer(K1d, K1d)

# Autocorrelations involving blurred image b = K * p:
r_pb = np.real(np.fft.ifft2(S_p * K2d))       # Cov(p(0), b(d))
r_bb = np.real(np.fft.ifft2(S_p * (K2d**2)))  # Cov(b(0), b(d))
print(f"Blurred pixel std / Clean pixel std = {np.sqrt(r_bb[0,0]):.4f} (var ratio = {r_bb[0,0]:.4f})")
print(f"Lag-1 spatial corr clean={r_pp[0,1]:.4f}, blurred={r_bb[0,1]/r_bb[0,0]:.4f}")

# Compute exact noisy-gamma linear regression x_y = s * x_u + d + e_nl + e_noise
# using the exact implied std of x_u = A x_b:
Sigma_u = r_bb[0, 0] * (A @ Sigma_rgb @ A.T)
row_sums = A.sum(axis=1)
s_fwd = np.zeros(3)
d_fwd = np.zeros(3)
var_noise_xy = np.zeros(3)
var_nl_xy = np.zeros(3)

for c in range(3):
    u_lo = 0.5 - 0.5 * row_sums[c]
    u_hi = 0.5 + 0.5 * row_sums[c]
    std_u = np.sqrt(Sigma_u[c, c]) / 4.0
    half_span = 0.5 * row_sums[c]
    a_beta = max(1.0, (half_span**2 / std_u**2 - 1.0) / 2.0)
    t = np.linspace(0.001, 0.999, 400)
    u_grid = u_lo + (u_hi - u_lo) * t
    pu = (t**(a_beta - 1)) * ((1 - t)**(a_beta - 1))
    pu /= pu.sum()
    sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)
    v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
    y_mat = 0.5 * (2.0 * v_mat)**cam_gamma[c]
    xu_grid = 4.0 * (u_grid - 0.5)
    xy_mat = 4.0 * (y_mat - 0.5)
    Ey_u = xy_mat @ gh_p
    Ey2_u = (xy_mat**2) @ gh_p
    mean_xy = np.sum(pu * Ey_u)
    var_xu = np.sum(pu * xu_grid**2)
    cov_xu_xy = np.sum(pu * xu_grid * Ey_u)
    s_fwd[c] = cov_xu_xy / var_xu
    d_fwd[c] = mean_xy
    var_noise_xy[c] = np.sum(pu * (Ey2_u - Ey_u**2))
    var_nl_xy[c] = np.sum(pu * (Ey_u - (s_fwd[c] * xu_grid + d_fwd[c]))**2)

print("\ns_fwd (dx_y / dx_u):", np.round(s_fwd, 4), "1/s_fwd:", np.round(1/s_fwd, 4))
print("d_fwd (E[x_y]):     ", np.round(d_fwd, 4))
print("noise std in x_y:   ", np.round(np.sqrt(var_noise_xy), 4))
print("nonlin std in x_y:  ", np.round(np.sqrt(var_nl_xy), 4))

# Spatial autocorrelation of the quadratic gamma residual r_nl ~ c2 * (x_u^2 - E[x_u^2]):
# By Isserlis' theorem, for Gaussian x_u with spatial corr rho_b(d),
# Corr(x_u(0)^2, x_u(d)^2) = rho_b(d)^2 !
rho_b = r_bb / r_bb[0, 0]
r_nl_sp = rho_b**2  # exact Isserlis spatial autocorrelation of quadratic nonlinearity!
# And color correlation of x_{u,c1}^2 and x_{u,c2}^2 is Corr(x_{u,c1}, x_{u,c2})^2!
D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
Corr_u = D_u_inv @ Sigma_u @ D_u_inv
Sigma_nl_rgb = np.outer(np.sqrt(var_nl_xy), np.sqrt(var_nl_xy)) * (Corr_u**2)

# Effective linear color map from x_b to x_y: B_col = diag(s_fwd) @ A
B_col = np.diag(s_fwd) @ A
B_col_inv = np.linalg.inv(B_col)

def build_patch_covs(hy, hx, ty=3, tx=5):
    """Build C_pp (3*ty*tx), C_py (3*ty*tx x 3*hy*hx), C_yy (3*hy*hx x 3*hy*hx).
    Target patch is ty x tx centered at (0,0); observed patch is hy x hx centered at (0,0)."""
    ty_off = np.arange(-(ty//2), ty//2 + 1)
    tx_off = np.arange(-(tx//2), tx//2 + 1)
    hy_off = np.arange(-(hy//2), hy//2 + 1)
    hx_off = np.arange(-(hx//2), hx//2 + 1)
    t_pts = [(y, x) for y in ty_off for x in tx_off]
    h_pts = [(y, x) for y in hy_off for x in hx_off]
    nt, nh = len(t_pts), len(h_pts)

    # Spatial blocks
    R_pp = np.array([[r_pp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in t_pts] for (y1,x1) in t_pts])
    R_pb = np.array([[r_pb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in h_pts] for (y1,x1) in t_pts])
    R_bb = np.array([[r_bb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in h_pts] for (y1,x1) in h_pts])
    R_nl = np.array([[r_nl_sp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in h_pts] for (y1,x1) in h_pts])

    # Assemble channel-first (c, y, x) order via Kronecker product!
    C_pp = np.kron(Sigma_rgb, R_pp)
    C_py = np.kron(Sigma_rgb @ B_col.T, R_pb)
    C_yy_sig = np.kron(B_col @ Sigma_rgb @ B_col.T, R_bb)
    C_yy_noise = np.kron(np.diag(var_noise_xy), np.eye(nh))
    C_yy_nl = np.kron(Sigma_nl_rgb, R_nl)
    C_yy = C_yy_sig + C_yy_noise + C_yy_nl
    return C_pp, C_py, C_yy, C_yy_sig, C_yy_noise, C_yy_nl

C_pp, C_py35, C_yy35, C_yy35_sig, C_yy35_n, C_yy35_nl = build_patch_covs(3, 5)
_, C_py15, C_yy15, _, _, _ = build_patch_covs(15, 15)

W1 = c1_w.reshape(32, 45)  # (32, 45)

# Evaluate 4 designs analytically:
# (0) Unmodified source weights
# (1) Pointwise inverse only: w_tilde = (B_col_inv^T kron I_15) w
T_pt = np.kron(B_col_inv.T, np.eye(15))
W1_pt = W1 @ T_pt.T

# (2) 3x5 Wiener MMSE
T_w35 = np.linalg.solve(C_yy35, C_py35.T)  # (45, 45): w_tilde = T_w35 @ w
W1_w35 = W1 @ T_w35.T

# (3) 3x5 Wiener MMSE, noiseless (just blur+nonlin) vs zero-nonlin
T_w35_clean = np.linalg.solve(C_yy35_sig + 1e-6*np.eye(45), C_py35.T)
W1_w35_clean = W1 @ T_w35_clean.T

# (4) 15x15 Wiener MMSE (theoretical upper bound for ANY linear spatial filter on x_y!)
T_w15 = np.linalg.solve(C_yy15, C_py15.T)  # (675, 45)
W1_w15 = W1 @ T_w15.T

def eval_filters(name, Wt, C_py, C_yy, C_yy_n=None, C_yy_nl=None):
    v_true = np.einsum("ij,jk,ik->i", W1, C_pp, W1)
    v_est  = np.einsum("ij,jk,ik->i", Wt, C_yy, Wt)
    cov    = np.einsum("ij,jk,ik->i", W1, C_py, Wt)
    mse    = v_true - 2 * cov + v_est
    rel_mse = mse / v_true
    corr   = cov / np.sqrt(v_true * v_est)
    std_ratio = np.sqrt(v_est / v_true)
    # Also variance-matched relative MSE = 2*(1 - corr)
    vm_rel_mse = 2.0 * (1.0 - corr)
    extra = ""
    if C_yy_n is not None:
        v_n = np.einsum("ij,jk,ik->i", Wt, C_yy_n, Wt)
        v_nl = np.einsum("ij,jk,ik->i", Wt, C_yy_nl, Wt)
        extra = f" | noise/true={np.mean(v_n/v_true):.3f} nl/true={np.mean(v_nl/v_true):.3f}"
    print(f"{name:28s}: corr mean={corr.mean():.4f} (min={corr.min():.4f}, med={np.median(corr):.4f}) "
          f"| relMSE={rel_mse.mean():.4f} (VM={vm_rel_mse.mean():.4f}) "
          f"| std_rat={std_ratio.mean():.3f} [{std_ratio.min():.2f},{std_ratio.max():.2f}]"
          f"| ||W||={np.linalg.norm(Wt):.2f}{extra}")
    return corr, rel_mse, std_ratio

print("\n=== ANALYTICAL CONV1 PRE-RELU PERFORMANCE (32 CHANNELS) ===")
eval_filters("0. Source unmodified", W1, C_py35, C_yy35, C_yy35_n, C_yy35_nl)
eval_filters("1. Pointwise B_col_inv", W1_pt, C_py35, C_yy35, C_yy35_n, C_yy35_nl)
eval_filters("2. 3x5 Wiener MMSE", W1_w35, C_py35, C_yy35, C_yy35_n, C_yy35_nl)
eval_filters("3. 3x5 Unreg Deconv (eval noisy)", W1_w35_clean, C_py35, C_yy35, C_yy35_n, C_yy35_nl)
eval_filters("4. 15x15 Wiener (upper bound)", W1_w15, C_py15, C_yy15)
