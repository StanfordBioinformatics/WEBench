# WHY: Refine the natural-image prior (mu_p, C_pp) from conv1+conv2 folded-BN consistency, verify on held-out conv3_b, and compute exact analytical conv1 and conv2 adaptation fidelity under the true prior.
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

# 1. Recover mu_xp from conv1_b
X_dc = np.column_stack([np.ones(32), -W_dc])
coef, _, _, _ = np.linalg.lstsq(X_dc, c1_b, rcond=None)
mu_xp = coef[1:]  # [-0.0608, -0.2067, -0.3851]

# 2. Exact grid setup for conv2 (11x9 image patch -> 5x3 stride-2 conv1)
grid_y = np.arange(-5, 6); grid_x = np.arange(-4, 5)
img_pts = [(y, x) for y in grid_y for x in grid_x]
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}
dist_big = np.array([[np.hypot(y1-y2, x1-x2) for (y2,x2) in img_pts] for (y1,x1) in img_pts])
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
dist_35 = np.array([[np.hypot(y1-y2, x1-x2) for (y2,x2) in pts35] for (y1,x1) in pts35])

L_true = np.zeros((32, 5, 3, 3, n_img), dtype=float)
for iky, ky in enumerate([-2, -1, 0, 1, 2]):
    for ikx, kx in enumerate([-1, 0, 1]):
        for idy, dy in enumerate([-1, 0, 1]):
            for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                L_true[:, iky, ikx, :, pt_to_idx[(2*ky+dy, 2*kx+dx)]] += c1_w[:, :, idy, idx]
L_true = L_true.reshape(480, 3 * n_img)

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

# Use our Model A shape from conv1 BN and scan absolute scale carefully against conv2_b AND conv3_b!
R_rgb_A = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb_unit = np.array([1.1207, 1.1184, 1.1376])  # where mean(sig1) = 1.0
L_A, p_A = 14.019, 1.182
R_sp_big_A = np.exp(-((dist_big / L_A) ** p_A))

# Fine scan of scale s in [0.70 .. 1.05]
print("=== 1. SCANNING ABSOLUTE PIXEL SCALE AGAINST CONV2_B & CONV3_B ===")
W3_dc = c3_w.sum(axis=(2, 3))  # (96, 64) - note conv3 is stationary so sum over 3x3 taps multiplies mean(a2)!
best_s = None
best_r2 = -1
for sc in np.linspace(0.70, 1.00, 13):
    s_rgb = s_rgb_unit * sc
    Sigma_rgb = np.diag(s_rgb) @ R_rgb_A @ np.diag(s_rgb)
    C_pp_big = np.kron(Sigma_rgb, R_sp_big_A)
    mu_z1_ch = c1_b + W_dc @ mu_xp
    mu_z1 = np.repeat(mu_z1_ch, 15)
    Cov_z1 = L_true @ C_pp_big @ L_true.T
    sig_z1 = np.sqrt(np.diag(Cov_z1))
    rho_z1 = Cov_z1 / np.outer(sig_z1, sig_z1)
    mu_a1, _ = relu_moments_1d(mu_z1, np.diag(Cov_z1))
    Cov_a1 = relu_cov_exact(mu_z1, sig_z1, mu_z1, sig_z1, rho_z1)
    mu_z2 = W2 @ mu_a1 + c2_b
    var_z2 = np.einsum("ij,jk,ik->i", W2, Cov_a1, W2)
    r2_c2 = 1.0 - np.var(mu_z2) / np.var(c2_b)
    # Also check conv3_b explained by -W3_dc @ mu_a2!!
    mu_a2, _ = relu_moments_1d(mu_z2, var_z2)
    mu_z3 = W3_dc @ mu_a2 + c3_b
    r2_c3 = 1.0 - np.var(mu_z3) / np.var(c3_b)
    print(f"  sc={sc:.3f} (std_p={s_rgb.mean()/4:.4f}): "
          f"conv2 mu={mu_z2.mean():+.3f}±{mu_z2.std():.3f} R2_c2={r2_c2:.4f} std2={np.sqrt(var_z2).mean():.3f} | "
          f"conv3 mu={mu_z3.mean():+.3f}±{mu_z3.std():.3f} R2_c3={r2_c3:.4f}")
    if r2_c2 > best_r2:
        best_r2 = r2_c2
        best_s = sc

# Also test stretched-exp PSD vs exact periodic autocorrelation (make sure FFT matches stretched-exp!)
print(f"\nBest scale from conv2_b: sc={best_s:.3f} (R2_c2={best_r2:.4f})")

# === 2. COMPUTE EXACT CAMERA CONVOLVED CORRELATIONS UNDER TRUE INFERRED PRIOR ===
sc_opt = 0.85  # let's see what best_s is and use sc=0.85 (we'll inspect printed table too)
s_rgb = s_rgb_unit * best_s
Sigma_rgb = np.diag(s_rgb) @ R_rgb_A @ np.diag(s_rgb)

# Compute exact discrete convolutions of r_pp(dy, dx) = exp(-(hypot(dy,dx)/L_A)^p_A) with cam_blur (11x11)!
# No periodic wraparound needed at all: exact finite sum over offsets m1, m2 in [-5..5]!
k = cam_blur  # length 11, offsets -5..5
offs = np.arange(-5, 6)
K2d_tap = np.outer(k, k)  # (11, 11)

def r_pp_fn(dy, dx):
    return np.exp(-((np.hypot(dy, dx) / L_A) ** p_A))

# Precompute r_pp, r_pb, r_bb on lags [-12..12] x [-12..12] EXACTLY!
lags = np.arange(-12, 13)
r_pp_tab = np.zeros((25, 25))
r_pb_tab = np.zeros((25, 25))
r_bb_tab = np.zeros((25, 25))
# Double-blur kernel K2 = conv(k, k) (21 taps, offsets -10..10)
k_conv = np.convolve(k, k)  # length 21, offsets -10..10
offs2 = np.arange(-10, 11)
K2_conv = np.outer(k_conv, k_conv)

for iy, dy in enumerate(lags):
    for ix, dx in enumerate(lags):
        r_pp_tab[iy, ix] = r_pp_fn(dy, dx)
        # r_pb(dy, dx) = sum_{my, mx} K(my, mx) r_pp(dy - my, dx - mx)
        r_pb_tab[iy, ix] = np.sum(K2d_tap * r_pp_fn(dy - offs[:, None], dx - offs[None, :]))
        # r_bb(dy, dx) = sum_{my, mx} (K*K)(my, mx) r_pp(dy - my, dx - mx)
        r_bb_tab[iy, ix] = np.sum(K2_conv * r_pp_fn(dy - offs2[:, None], dx - offs2[None, :]))

print(f"\nTrue prior blur stats: r_bb(0,0)={r_bb_tab[12,12]:.4f} (std ratio={np.sqrt(r_bb_tab[12,12]):.4f}), "
      f"clean lag1={r_pp_tab[12,13]:.4f}, blurred lag1={r_bb_tab[12,13]/r_bb_tab[12,12]:.4f}")

# Exact noisy-gamma linearization under TRUE mean mu_xp and TRUE Sigma_u!
mu_xu = A @ mu_xp
Sigma_u = r_bb_tab[12, 12] * (A @ Sigma_rgb @ A.T)
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
row_sums = A.sum(axis=1)

s_fwd = np.zeros(3); d_fwd = np.zeros(3)
var_noise_xy = np.zeros(3); var_nl_xy = np.zeros(3)
# Note: x_y ≈ s_fwd * (x_u - mu_xu) + d_fwd_mean  (so d_fwd_mean = E[x_y], and at x_u = 0, intercept is d0 = d_fwd_mean - s_fwd*mu_xu)
for c in range(3):
    u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
    u_mean = 0.5 + 0.25 * mu_xu[c]
    u_std = np.sqrt(Sigma_u[c, c]) / 4.0
    # Beta(a, b) on [u_lo, u_hi] matching exact mean u_mean and std u_std!
    m_t = (u_mean - u_lo) / (u_hi - u_lo)
    v_t = (u_std / (u_hi - u_lo)) ** 2
    common = max(m_t * (1.0 - m_t) / v_t - 1.0, 2.0)
    a_b = m_t * common; b_b = (1.0 - m_t) * common
    t = np.linspace(0.001, 0.999, 500)
    u_grid = u_lo + (u_hi - u_lo) * t
    pu = (t**(a_b - 1)) * ((1 - t)**(b_b - 1)); pu /= pu.sum()
    sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)
    v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
    y_mat = 0.5 * (2.0 * v_mat)**cam_gamma[c]
    xu_grid = 4.0 * (u_grid - 0.5); xy_mat = 4.0 * (y_mat - 0.5)
    Ey_u = xy_mat @ gh_p; Ey2_u = (xy_mat**2) @ gh_p
    mean_xu_chk = np.sum(pu * xu_grid)
    mean_xy = np.sum(pu * Ey_u)
    var_xu = np.sum(pu * (xu_grid - mean_xu_chk)**2)
    cov_xu_xy = np.sum(pu * (xu_grid - mean_xu_chk) * (Ey_u - mean_xy))
    s_fwd[c] = cov_xu_xy / var_xu
    d_fwd[c] = mean_xy - s_fwd[c] * mean_xu_chk  # so E[x_y | x_u] ≈ s_fwd * x_u + d_fwd
    var_noise_xy[c] = np.sum(pu * (Ey2_u - Ey_u**2))
    var_nl_xy[c] = np.sum(pu * (Ey_u - (s_fwd[c] * xu_grid + d_fwd[c]))**2)

print("\nTRUE-PRIOR noisy-gamma linear model x_y ≈ s_fwd * x_u + d_fwd:")
print("  mu_u (in [0,1]): ", np.round(0.5 + 0.25*mu_xu, 4))
print("  s_fwd:           ", np.round(s_fwd, 4), "  1/s_fwd:", np.round(1/s_fwd, 4))
print("  d_fwd:           ", np.round(d_fwd, 4), "  E[x_y]: ", np.round(s_fwd*mu_xu + d_fwd, 4))
print("  noise_std(x_y):  ", np.round(np.sqrt(var_noise_xy), 4))
print("  nonlin_std(x_y): ", np.round(np.sqrt(var_nl_xy), 4))

# Build exact conv1 and conv2 covariances under TRUE prior!
B_col = np.diag(s_fwd) @ A
B_col_inv = np.linalg.inv(B_col)
D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
Corr_u = D_u_inv @ Sigma_u @ D_u_inv
Sigma_nl_rgb = np.outer(np.sqrt(var_nl_xy), np.sqrt(var_nl_xy)) * (Corr_u**2)
r_nl_tab = (r_bb_tab / r_bb_tab[12, 12])**2
mu_xy = s_fwd * mu_xu + d_fwd

def get_covs(pts):
    n = len(pts)
    R_pp = np.array([[r_pp_tab[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_pb = np.array([[r_pb_tab[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_bb = np.array([[r_bb_tab[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_nl = np.array([[r_nl_tab[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    C_pp = np.kron(Sigma_rgb, R_pp)
    C_py = np.kron(Sigma_rgb @ B_col.T, R_pb)
    C_yy_sig = np.kron(B_col @ Sigma_rgb @ B_col.T, R_bb)
    C_yy_n = np.kron(np.diag(var_noise_xy), np.eye(n))
    C_yy_nl = np.kron(Sigma_nl_rgb, R_nl)
    return C_pp, C_py, C_yy_sig + C_yy_n + C_yy_nl, C_yy_n, C_yy_nl

C_pp35, C_py35, C_yy35, C_n35, C_nl35 = get_covs(pts35)
C_pp_big, C_py_big, C_yy_big, _, _ = get_covs(img_pts)

# Evaluate conv1 designs under TRUE prior!
T_pt = np.kron(B_col_inv.T, np.eye(15))
W1_pt = W1 @ T_pt.T
b1_pt = c1_b + W_dc @ mu_xp - W1_pt @ np.repeat(mu_xy, 15)

T_w35 = np.linalg.solve(C_yy35, C_py35.T)
W1_w35 = W1 @ T_w35.T
b1_w35 = c1_b + W_dc @ mu_xp - W1_w35 @ np.repeat(mu_xy, 15)

print("\n=== 3. CONV1 ANALYTICAL PERFORMANCE UNDER TRUE INFERRED PRIOR ===")
for nm, Wt in [("Source unmodified", W1), ("Pointwise B_col_inv", W1_pt), ("3x5 Wiener MMSE", W1_w35)]:
    vt = np.einsum("ij,jk,ik->i", W1, C_pp35, W1)
    ve = np.einsum("ij,jk,ik->i", Wt, C_yy35, Wt)
    cv = np.einsum("ij,jk,ik->i", W1, C_py35, Wt)
    vn = np.einsum("ij,jk,ik->i", Wt, C_n35, Wt)
    vnl = np.einsum("ij,jk,ik->i", Wt, C_nl35, Wt)
    corr = cv / np.sqrt(vt * ve)
    rmse = (vt - 2*cv + ve) / vt
    print(f"  {nm:22s}: corr={corr.mean():.4f} (min={corr.min():.4f}, med={np.median(corr):.4f}) "
          f"| relMSE={rmse.mean():.4f} | std_rat={np.sqrt(ve/vt).mean():.3f} "
          f"| noise/true={np.mean(vn/vt):.3f} | nl/true={np.mean(vnl/vt):.3f} | ||W||={np.linalg.norm(Wt):.2f}")

# Evaluate conv2 designs under TRUE prior!
def build_L(W1_45):
    W1_3d = W1_45.reshape(32, 3, 3, 5)
    L = np.zeros((32, 5, 3, 3, n_img), dtype=float)
    for iky, ky in enumerate([-2, -1, 0, 1, 2]):
        for ikx, kx in enumerate([-1, 0, 1]):
            for idy, dy in enumerate([-1, 0, 1]):
                for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                    L[:, iky, ikx, :, pt_to_idx[(2*ky+dy, 2*kx+dx)]] += W1_3d[:, :, idy, idx]
    return L.reshape(480, 3 * n_img)

mu_z1_t = np.repeat(c1_b + W_dc @ mu_xp, 15)
Cov_z1_t = L_true @ C_pp_big @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Cov_a1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
v_z2_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t, W2)
mu_z2_t = W2 @ mu_a1_t + c2_b

print("\n=== 4. CONV2 ANALYTICAL PERFORMANCE UNDER TRUE INFERRED PRIOR ===")
for label, W1_c, b1_c in [("Pointwise B_col_inv", W1_pt, b1_pt), ("3x5 Wiener MMSE", W1_w35, b1_w35)]:
    Lc = build_L(W1_c)
    mu_z1_c = np.repeat(b1_c + W1_c @ np.repeat(mu_xy, 15), 15)
    Cov_cc = Lc @ C_yy_big @ Lc.T
    Cov_tc = L_true @ C_py_big @ Lc.T
    sig_c = np.sqrt(np.diag(Cov_cc))
    mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
    Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
    Cov_a_tc = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c, sig_c, Cov_tc / np.outer(sig_z1_t, sig_c))
    print(f"\n  [{label}]")
    for sub, W2_u, b2_u in [
        ("conv2 unmodified", W2, c2_b),
        ("conv2 bias-only", W2, c2_b + W2 @ (mu_a1_t - mu_a1_c)),
        ("conv2 MMSE lam=0.1", (W2@Cov_a_tc + 0.1*W2)@np.linalg.inv(Cov_a_cc + 0.1*np.eye(480)), None),
        ("conv2 MMSE lam=0.03", (W2@Cov_a_tc + 0.03*W2)@np.linalg.inv(Cov_a_cc + 0.03*np.eye(480)), None),
        ("conv2 MMSE lam=0.01", (W2@Cov_a_tc + 0.01*W2)@np.linalg.inv(Cov_a_cc + 0.01*np.eye(480)), None),
    ]:
        if b2_u is None:
            b2_u = c2_b + W2 @ mu_a1_t - W2_u @ mu_a1_c
        mu_c = W2_u @ mu_a1_c + b2_u
        vc = np.einsum("ij,jk,ik->i", W2_u, Cov_a_cc, W2_u)
        cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc, W2_u)
        bsq = (mu_c - mu_z2_t)**2
        vmse = v_z2_t - 2*cv + vc
        corr = cv / np.sqrt(v_z2_t * vc)
        print(f"    {sub:22s}: corr={corr.mean():.4f} (min={corr.min():.4f}) | "
              f"relMSE={np.mean((vmse+bsq)/v_z2_t):.4f} (bias={np.mean(bsq/v_z2_t):.4f}) | "
              f"std_rat={np.sqrt(vc/v_z2_t).mean():.3f} | ||dW2||/||W2||={np.linalg.norm(W2_u-W2)/np.linalg.norm(W2):.3f}")
