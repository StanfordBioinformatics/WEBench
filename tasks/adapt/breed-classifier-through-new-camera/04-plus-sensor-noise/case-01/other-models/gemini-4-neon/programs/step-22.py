# WHY: Refine/verify inferred BN prior across conv1+conv2+conv3, compare patch-mean vs center-pixel active-region gamma, and compute exact 576x576 analytical covariance propagation into conv3 (weights and camera equations only).
import numpy as np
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
W3 = c3_w.reshape(96, 576)
W_dc = c1_w.sum(axis=(2, 3))
W3_dc = c3_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

# Grids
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

k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)
r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / L0) ** p0))
def r_pb_fn(dy, dx): return np.sum(K2d_tap * r_pp_fn(dy - offs[:, None], dx - offs[None, :]))
def r_bb_fn(dy, dx): return np.sum(K2_conv * r_pp_fn(dy - offs2[:, None], dx - offs2[None, :]))

# Precompute tables for lags [-28..28] (covers up to lag 16 + 10 = 26 for conv3!)
MAX_LAG = 28
r_pp_tab = np.zeros((2*MAX_LAG+1, 2*MAX_LAG+1))
r_pb_tab = np.zeros((2*MAX_LAG+1, 2*MAX_LAG+1))
r_bb_tab = np.zeros((2*MAX_LAG+1, 2*MAX_LAG+1))
for dy in range(-MAX_LAG, MAX_LAG+1):
    for dx in range(-MAX_LAG, MAX_LAG+1):
        r_pp_tab[dy+MAX_LAG, dx+MAX_LAG] = r_pp_fn(dy, dx)
        r_pb_tab[dy+MAX_LAG, dx+MAX_LAG] = r_pb_fn(dy, dx)
        r_bb_tab[dy+MAX_LAG, dx+MAX_LAG] = r_bb_fn(dy, dx)
r_bb0 = r_bb_tab[MAX_LAG, MAX_LAG]
r_nl_tab = (r_bb_tab / r_bb0)**2

# Exact noisy-gamma grids
mu_xu = A @ mu_xp
Sigma_u = r_bb0 * (A @ Sigma0 @ A.T)
std_xu = np.sqrt(np.diag(Sigma_u))
Corr_u = np.diag(1/std_xu) @ Sigma_u @ np.diag(1/std_xu)

gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
u_grids, pu_base, xu_grids, Ey_u_arr, Var_y_u_arr = [], [], [], [], []
for c in range(3):
    u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
    u_mean = 0.5 + 0.25 * mu_xu[c]; u_std = std_xu[c] / 4.0
    m_t = (u_mean - u_lo) / (u_hi - u_lo); v_t = (u_std / (u_hi - u_lo))**2
    common = max(m_t * (1.0 - m_t) / v_t - 1.0, 2.0)
    t = np.linspace(0.001, 0.999, 600)
    ug = u_lo + (u_hi - u_lo) * t
    pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
    sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * ug)
    v_mat = np.clip(ug[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
    xy_mat = 4.0 * (0.5 * (2.0 * v_mat)**cam_gamma[c] - 0.5)
    Ey_u = xy_mat @ gh_p; Ey2_u = (xy_mat**2) @ gh_p
    u_grids.append(ug); pu_base.append(pu); xu_grids.append(4.0 * (ug - 0.5))
    Ey_u_arr.append(Ey_u); Var_y_u_arr.append(Ey2_u - Ey_u**2)

def gamma_lin_skew(rho_vec, alpha_thr):
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        rho = np.clip(rho_vec[c], -0.999, 0.999)
        t_std = (xu_grids[c] - mu_xu[c]) / std_xu[c]
        if abs(rho) < 1e-9:
            pw = pu_base[c]
        else:
            pw = pu_base[c] * norm.cdf((alpha_thr + rho * t_std) / np.sqrt(1.0 - rho**2))
            pw /= pw.sum()
        xu = xu_grids[c]; Ey = Ey_u_arr[c]; Vy = Var_y_u_arr[c]
        mxu = np.sum(pw * xu); mxy = np.sum(pw * Ey)
        vxu = np.sum(pw * (xu - mxu)**2)
        s_f[c] = np.sum(pw * (xu - mxu) * (Ey - mxy)) / vxu
        d_f[c] = mxy - s_f[c] * mxu
        vn[c] = np.sum(pw * Vy)
        vnl[c] = np.sum(pw * (Ey - (s_f[c] * xu + d_f[c]))**2)
    return s_f, d_f, vn, vnl

def solve_wiener_dc_constrained(C_yy, C_py, w_target, B_col):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    rhs_c = np.linalg.solve(B_col.T, D @ w_target)
    KKT = np.block([[C_yy, D.T], [D, np.zeros((3, 3))]])
    rhs = np.concatenate([C_py.T @ w_target, rhs_c])
    return np.linalg.solve(KKT, rhs)[:45]

# === 1. COMPARE CENTER-PIXEL vs PATCH-MEAN rho FOR ACTIVE-REGION GAMMA ===
R_pp35 = np.array([[r_pp_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35 = np.array([[r_pb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35 = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
C_pp35 = np.kron(Sigma0, R_pp35)
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha_ch = mu_z1_ch / sig_z1_ch

# Center-pixel correlation:
r_pb_c = np.array([r_pb_tab[-y+MAX_LAG, -x+MAX_LAG] for (y, x) in pts35])
rho_center = (np.kron(A @ Sigma0, r_pb_c[None, :]) @ W1.T) / np.outer(std_xu, sig_z1_ch)
# Patch-mean correlation: mean over 15 pixels of x_u(dy, dx)!
mean_vec15 = np.ones((1, 15)) / 15.0
var_ubar_sp = float(mean_vec15 @ R_bb35 @ mean_vec15.T)
std_ubar = np.sqrt(var_ubar_sp * np.diag(A @ Sigma0 @ A.T))
rho_pmean = (np.kron(A @ Sigma0, mean_vec15 @ R_pb35.T) @ W1.T) / np.outer(std_ubar, sig_z1_ch)
print("=== 1. CENTER-PIXEL vs PATCH-MEAN rho_u_z1 ===")
print(f"Max |rho_center - rho_pmean| = {np.max(np.abs(rho_center - rho_pmean)):.4f}, "
      f"RMS diff = {np.sqrt(np.mean((rho_center - rho_pmean)**2)):.4f}")
print(f"std_ubar / std_xu = {np.sqrt(var_ubar_sp / r_bb0):.4f}")

# Build DC-unbiased + patch-mean active-region gamma W1:
W1_ad = np.zeros_like(W1); b1_ad = np.zeros_like(c1_b)
s_ch = np.zeros((32, 3)); d_ch = np.zeros((32, 3)); vn_ch = np.zeros((32, 3)); vnl_ch = np.zeros((32, 3))
for ch in range(32):
    sf_k, df_k, vn_k, vnl_k = gamma_lin_skew(rho_pmean[:, ch], alpha_ch[ch])
    s_ch[ch] = sf_k; d_ch[ch] = df_k; vn_ch[ch] = vn_k; vnl_ch[ch] = vnl_k
    Bk = np.diag(sf_k) @ A
    Cpy_k = np.kron(Sigma0 @ Bk.T, R_pb35)
    Cyy_k = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35) + np.kron(np.diag(vn_k), np.eye(15))
    wk = solve_wiener_dc_constrained(Cyy_k, Cpy_k, W1[ch], Bk)
    W1_ad[ch] = wk
    b1_ad[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf_k * mu_xu + df_k, 15)

# === 2. EXACT 576x576 ANALYTICAL PROPAGATION INTO CONV3 (DILATION-2 3x3 GRID OF CONV2) ===
# Helper: compute 64x64 covariance block Cov(z2(0,0), z2(dy, dx)) for true-true, cam-cam, true-cam!
L_ad = build_L(W1_ad).reshape(32, 15, 3, n_img)
L_b = np.einsum("kpcn,kc,cd->kpdn", L_ad, s_ch, A).reshape(480, 3 * n_img)
L_n = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vn_ch)).reshape(480, 3 * n_img)
L_nl = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vnl_ch)).reshape(480, 3 * n_img)

mu_z1_t = np.repeat(mu_z1_ch, 15)

def get_c1_lag_covs(dy_s, dx_s):
    """Return Cov_a1_tt, Cov_a1_cc, Cov_a1_tc (480x480) between conv2-patch at (0,0) and (dy_s, dx_s)."""
    R_pp = np.array([[r_pp_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
    R_pb = np.array([[r_pb_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
    R_bb = np.array([[r_bb_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
    R_nl = (R_bb / r_bb0)**2
    Ov = np.array([[1.0 if (y1 == y2 + dy_s and x1 == x2 + dx_s) else 0.0 for (y2,x2) in img_pts] for (y1,x1) in img_pts])
    Cz_tt = L_true @ np.kron(Sigma0, R_pp) @ L_true.T
    Cz_cc = (L_b @ np.kron(Sigma0, R_bb) @ L_b.T
             + L_n @ np.kron(np.eye(3), Ov) @ L_n.T
             + L_nl @ np.kron(Corr_u**2, R_nl) @ L_nl.T)
    Cz_tc = L_true @ np.kron(Sigma0, R_pb) @ L_b.T
    return Cz_tt, Cz_cc, Cz_tc

Cz_tt0, Cz_cc0, Cz_tc0 = get_c1_lag_covs(0, 0)
sig_z1_t = np.sqrt(np.diag(Cz_tt0))
sig_z1_c = np.sqrt(np.diag(Cz_cc0))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_tt0))
mu_a1_c, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_cc0))
Ca1_tt0 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cz_tt0 / np.outer(sig_z1_t, sig_z1_t))
Ca1_cc0 = relu_cov_exact(mu_z1_t, sig_z1_c, mu_z1_t, sig_z1_c, Cz_cc0 / np.outer(sig_z1_c, sig_z1_c))
Ca1_tc0 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_c, Cz_tc0 / np.outer(sig_z1_t, sig_z1_c))

# Build two conv2 candidates: (1) pure MMSE (lam=0.1, NO VM), (2) MMSE (lam=0.1) + VM
W2_mmse = (W2 @ Ca1_tc0 + 0.1 * W2) @ np.linalg.inv(Ca1_cc0 + 0.1 * np.eye(480))
mu_z2_t = W2 @ mu_a1_t + c2_b
b2_mmse = mu_z2_t - W2_mmse @ mu_a1_c
v_z2_t = np.einsum("ij,jk,ik->i", W2, Ca1_tt0, W2)
v_z2_mmse = np.einsum("ij,jk,ik->i", W2_mmse, Ca1_cc0, W2_mmse)
sc2 = np.sqrt(v_z2_t / v_z2_mmse)
W2_vm = W2_mmse * sc2[:, None]
b2_vm = mu_z2_t - W2_vm @ mu_a1_c

# Now compute ALL unique lag pairs among conv3's 3x3 dilation-2 grid: offsets in {-8, 0, +8} x {-8, 0, +8}!
c3_pts = [(dy, dx) for dy in [-8, 0, 8] for dx in [-8, 0, 8]]  # 9 points matching conv3_w (96, 64, 3, 3) -> reshape(96, 576)
# Wait: check conv3_w flatten order: (ch in 0..63, iy in 0..2, ix in 0..2) -> idx = ch*9 + iy*3 + ix!
unique_lags = sorted(set((y1 - y2, x1 - x2) for (y1, x1) in c3_pts for (y2, x2) in c3_pts))
print(f"\nComputing {len(unique_lags)} lag blocks for conv3 exact 576x576 covariance...")

lag_blocks_tt = {}
lag_blocks_cc_m = {}
lag_blocks_tc_m = {}
for (dy_s, dx_s) in unique_lags:
    if (dy_s, dx_s) == (0, 0):
        Ca_tt, Ca_cc, Ca_tc = Ca1_tt0, Ca1_cc0, Ca1_tc0
    else:
        Cz_tt, Cz_cc, Cz_tc = get_c1_lag_covs(dy_s, dx_s)
        Ca_tt = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cz_tt / np.outer(sig_z1_t, sig_z1_t), n_quad=10)
        Ca_cc = relu_cov_exact(mu_z1_t, sig_z1_c, mu_z1_t, sig_z1_c, Cz_cc / np.outer(sig_z1_c, sig_z1_c), n_quad=10)
        Ca_tc = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_c, Cz_tc / np.outer(sig_z1_t, sig_z1_c), n_quad=10)
    lag_blocks_tt[(dy_s, dx_s)] = W2 @ Ca_tt @ W2.T
    lag_blocks_cc_m[(dy_s, dx_s)] = W2_mmse @ Ca_cc @ W2_mmse.T
    lag_blocks_tc_m[(dy_s, dx_s)] = W2 @ Ca_tc @ W2_mmse.T

# Assemble 576x576 matrices in (ch, pos) order!
Cz2_tt = np.zeros((64, 9, 64, 9))
Cz2_cc_m = np.zeros((64, 9, 64, 9))
Cz2_tc_m = np.zeros((64, 9, 64, 9))
for i, (y1, x1) in enumerate(c3_pts):
    for j, (y2, x2) in enumerate(c3_pts):
        Cz2_tt[:, i, :, j] = lag_blocks_tt[(y1-y2, x1-x2)]
        Cz2_cc_m[:, i, :, j] = lag_blocks_cc_m[(y1-y2, x1-x2)]
        Cz2_tc_m[:, i, :, j] = lag_blocks_tc_m[(y1-y2, x1-x2)]
Cz2_tt = Cz2_tt.reshape(576, 576)
Cz2_cc_m = Cz2_cc_m.reshape(576, 576)
Cz2_tc_m = Cz2_tc_m.reshape(576, 576)

# Also VM version (just scale rows/cols by repeat(sc2, 9)):
sc2_rep = np.repeat(sc2, 9)
Cz2_cc_vm = Cz2_cc_m * np.outer(sc2_rep, sc2_rep)
Cz2_tc_vm = Cz2_tc_m * sc2_rep[None, :]

# Compute conv2 post-ReLU 576x576 covariances via Price's theorem!
mu_z2_576 = np.repeat(mu_z2_t, 9)
sig2_t = np.sqrt(np.diag(Cz2_tt))
mu_a2_t_576, _ = relu_moments_1d(mu_z2_576, np.diag(Cz2_tt))
Ca2_tt = relu_cov_exact(mu_z2_576, sig2_t, mu_z2_576, sig2_t, Cz2_tt / np.outer(sig2_t, sig2_t))

v_z3_t = np.einsum("ij,jk,ik->i", W3, Ca2_tt, W3)
mu_z3_t = W3 @ mu_a2_t_576 + c3_b
print("\n=== 2. HELD-OUT CONV3 BN CHECK (USING EXACT 576x576 COV) ===")
print(f"conv3 true pre-ReLU mean: {mu_z3_t.mean():+.4f} ± {mu_z3_t.std():.4f}, "
      f"std: {np.sqrt(v_z3_t).mean():.4f}, std(log sig3): {np.std(np.log(np.sqrt(v_z3_t))):.4f}")

print("\n=== 3. CONV3 ANALYTICAL PERFORMANCE: MMSE vs VM vs CONV3 ADAPTATION ===")
for cname, Cz_cc, Cz_tc in [("conv2 MMSE (no VM)", Cz2_cc_m, Cz2_tc_m), ("conv2 MMSE + VM", Cz2_cc_vm, Cz2_tc_vm)]:
    sig2_c = np.sqrt(np.diag(Cz_cc))
    mu_a2_c_576, _ = relu_moments_1d(mu_z2_576, np.diag(Cz_cc))
    Ca2_cc = relu_cov_exact(mu_z2_576, sig2_c, mu_z2_576, sig2_c, Cz_cc / np.outer(sig2_c, sig2_c))
    Ca2_tc = relu_cov_exact(mu_z2_576, sig2_t, mu_z2_576, sig2_c, Cz_tc / np.outer(sig2_t, sig2_c))
    print(f"\n  [{cname}]")
    for sub, W3_u, b3_u in [
        ("conv3 unmod", W3, c3_b),
        ("conv3 bias-only", W3, c3_b + W3 @ (mu_a2_t_576 - mu_a2_c_576)),
        ("conv3 MMSE lam=0.3", (W3 @ Ca2_tc + 0.3 * W3) @ np.linalg.inv(Ca2_cc + 0.3 * np.eye(576)), None),
        ("conv3 MMSE lam=0.1", (W3 @ Ca2_tc + 0.1 * W3) @ np.linalg.inv(Ca2_cc + 0.1 * np.eye(576)), None),
    ]:
        if b3_u is None:
            b3_u = mu_z3_t - W3_u @ mu_a2_c_576
        mu_c = W3_u @ mu_a2_c_576 + b3_u
        vc = np.einsum("ij,jk,ik->i", W3_u, Ca2_cc, W3_u)
        cv = np.einsum("ij,jk,ik->i", W3, Ca2_tc, W3_u)
        bsq = (mu_c - mu_z3_t)**2
        vmse = v_z3_t - 2*cv + vc
        corr = cv / np.sqrt(v_z3_t * vc)
        print(f"    {sub:20s}: corr={corr.mean():.4f} (min={corr.min():.4f}) | "
              f"relMSE={np.mean((vmse+bsq)/v_z3_t):.4f} (bias={np.mean(bsq/v_z3_t):.4f}) | "
              f"std_rat={np.sqrt(vc/v_z3_t).mean():.4f} | ||dW3||/||W3||={np.linalg.norm(W3_u-W3)/np.linalg.norm(W3):.4f}")
