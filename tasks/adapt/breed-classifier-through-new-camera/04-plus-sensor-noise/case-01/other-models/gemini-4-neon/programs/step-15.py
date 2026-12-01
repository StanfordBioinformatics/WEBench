# WHY: Build 4 distinct analytically derived candidate networks (purely from weights W and camera equations) and prepare 8 synthetic clean/camera image pairs for diagnostic EXECUTE verification.
import numpy as np
from scipy.stats import norm
from scipy.ndimage import convolve1d

# --- Extract weights and camera params ---
net_keys = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

# --- 1. Folded-BN inferred natural image prior P0 ---
X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / L0) ** p0))
k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)
lags = np.arange(-12, 13)

r_pp = np.zeros((25, 25)); r_pb = np.zeros((25, 25)); r_bb = np.zeros((25, 25))
for iy, dy in enumerate(lags):
    for ix, dx in enumerate(lags):
        r_pp[iy, ix] = r_pp_fn(dy, dx)
        r_pb[iy, ix] = np.sum(K2d_tap * r_pp_fn(dy - offs[:, None], dx - offs[None, :]))
        r_bb[iy, ix] = np.sum(K2_conv * r_pp_fn(dy - offs2[:, None], dx - offs2[None, :]))
r_nl = (r_bb / r_bb[12, 12])**2

# Grids and indexing checks
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
grid_y = np.arange(-5, 6); grid_x = np.arange(-4, 5)
img_pts = [(y, x) for y in grid_y for x in grid_x]
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}

test_w1 = np.arange(32*3*3*5).reshape(32, 3, 3, 5)
for c_i in range(3):
    for p_i, (dy, dx) in enumerate(pts35):
        assert test_w1.reshape(32, 45)[0, c_i*15 + p_i] == test_w1[0, c_i, dy+1, dx+2]
test_w2 = np.arange(64*32*5*3).reshape(64, 32, 5, 3)
for ch in range(32):
    for iky in range(5):
        for ikx in range(3):
            assert test_w2.reshape(64, 480)[0, ch*15 + iky*3 + ikx] == test_w2[0, ch, iky, ikx]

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

# --- 2. Exact noisy-gamma linearization (global AND exact skew-normal per-channel activation region) ---
mu_xu = A @ mu_xp
Sigma_u = r_bb[12, 12] * (A @ Sigma0 @ A.T)
std_xu = np.sqrt(np.diag(Sigma_u))
D_u_inv = np.diag(1.0 / std_xu)
Corr_u = D_u_inv @ Sigma_u @ D_u_inv

gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)

# Precompute 1D Beta marginal grid & exact conditional moments E[x_y|u], Var(x_y|u) per channel c in {0,1,2}
u_grids, pu_base, xu_grids, Ey_u_arr, Var_y_u_arr = [], [], [], [], []
for c in range(3):
    u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
    u_mean = 0.5 + 0.25 * mu_xu[c]
    u_std = std_xu[c] / 4.0
    m_t = (u_mean - u_lo) / (u_hi - u_lo)
    v_t = (u_std / (u_hi - u_lo)) ** 2
    common = max(m_t * (1.0 - m_t) / v_t - 1.0, 2.0)
    t = np.linspace(0.001, 0.999, 600)
    ug = u_lo + (u_hi - u_lo) * t
    pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
    sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * ug)
    v_mat = np.clip(ug[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
    xy_mat = 4.0 * (0.5 * (2.0 * v_mat)**cam_gamma[c] - 0.5)
    Ey_u = xy_mat @ gh_p
    Ey2_u = (xy_mat**2) @ gh_p
    u_grids.append(ug); pu_base.append(pu); xu_grids.append(4.0 * (ug - 0.5))
    Ey_u_arr.append(Ey_u); Var_y_u_arr.append(Ey2_u - Ey_u**2)

def gamma_lin_skew(rho_vec, alpha_thr):
    """Exact linear regression of x_y on x_u under exact skew-normal activation-region density
    p(x_u | z > 0) proportional to p(x_u) * Phi((alpha_thr + rho * t) / sqrt(1 - rho^2))."""
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        rho = np.clip(rho_vec[c], -0.999, 0.999)
        t_std = (xu_grids[c] - mu_xu[c]) / std_xu[c]
        if abs(rho) < 1e-9:
            pw = pu_base[c]
        else:
            w_act = norm.cdf((alpha_thr + rho * t_std) / np.sqrt(1.0 - rho**2))
            pw = pu_base[c] * w_act
            pw /= pw.sum()
        xu = xu_grids[c]; Ey = Ey_u_arr[c]; Vy = Var_y_u_arr[c]
        mxu = np.sum(pw * xu); mxy = np.sum(pw * Ey)
        vxu = np.sum(pw * (xu - mxu)**2)
        s_f[c] = np.sum(pw * (xu - mxu) * (Ey - mxy)) / vxu
        d_f[c] = mxy - s_f[c] * mxu
        vn[c] = np.sum(pw * Vy)
        vnl[c] = np.sum(pw * (Ey - (s_f[c] * xu + d_f[c]))**2)
    return s_f, d_f, vn, vnl

s_glob, d_glob, vn_glob, vnl_glob = gamma_lin_skew(np.zeros(3), 0.0)
mu_xy_glob = s_glob * mu_xu + d_glob
print("Global gamma lin: 1/s=", np.round(1/s_glob, 4), "d=", np.round(d_glob, 4),
      "vn_std=", np.round(np.sqrt(vn_glob), 4), "vnl_std=", np.round(np.sqrt(vnl_glob), 4))

# Spatial matrices for 3x5 and 11x9
def sp_mats(pts):
    R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_nl = np.array([[r_nl[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    return R_pp, R_pb, R_bb, R_nl

R_pp35, R_pb35, R_bb35, R_nl35 = sp_mats(pts35)
R_pp_b, R_pb_b, R_bb_b, R_nl_b = sp_mats(img_pts)
C_pp35 = np.kron(Sigma0, R_pp35)
C_pp_b = np.kron(Sigma0, R_pp_b)

# True clean conv1 post-ReLU moments (480)
mu_z1_ch = c1_b + W_dc @ mu_xp
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ C_pp_b @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Cov_a1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
v_z2_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t, W2)
mu_z2_t = W2 @ mu_a1_t + c2_b

# --- 3. Build the 4 distinct analytical candidates ---
def save_cand(path, W1_45, b1_32, W2_480=None, b2_64=None):
    out = {k: np.array(W[k], dtype=np.float64) for k in net_keys}
    out["conv1_w"] = W1_45.reshape(32, 3, 3, 5).astype(np.float64)
    out["conv1_b"] = b1_32.astype(np.float64)
    if W2_480 is not None:
        out["conv2_w"] = W2_480.reshape(64, 32, 5, 3).astype(np.float64)
    if b2_64 is not None:
        out["conv2_b"] = b2_64.astype(np.float64)
    for k, v in out.items():
        assert v.dtype == np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
    np.savez(path, **out)

# Cand 1: Pointwise color+gamma only
B_glob = np.diag(s_glob) @ A
W1_pt = W1 @ np.kron(np.linalg.inv(B_glob).T, np.eye(15)).T
b1_pt = c1_b + W_dc @ mu_xp - W1_pt @ np.repeat(mu_xy_glob, 15)
save_cand("/work/cand_pt.npz", W1_pt, b1_pt)

# Cand 2: 3x5 Wiener MMSE in conv1 only
Snl_glob = np.outer(np.sqrt(vnl_glob), np.sqrt(vnl_glob)) * (Corr_u**2)
C_py35 = np.kron(Sigma0 @ B_glob.T, R_pb35)
C_yy35 = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb35) + np.kron(np.diag(vn_glob), np.eye(15)) + np.kron(Snl_glob, R_nl35)
W1_w35 = W1 @ np.linalg.solve(C_yy35, C_py35.T).T
b1_w35 = c1_b + W_dc @ mu_xp - W1_w35 @ np.repeat(mu_xy_glob, 15)
save_cand("/work/cand_w35.npz", W1_w35, b1_w35)

# Cand 3: 3x5 Wiener in conv1 + analytical conv2 MMSE (lam=0.1) + Variance-Matching
C_py_b = np.kron(Sigma0 @ B_glob.T, R_pb_b)
C_yy_b = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb_b) + np.kron(np.diag(vn_glob), np.eye(n_img)) + np.kron(Snl_glob, R_nl_b)
Lc3 = build_L(W1_w35)
mu_z1_c3 = np.repeat(b1_w35 + W1_w35 @ np.repeat(mu_xy_glob, 15), 15)
Cov_cc3 = Lc3 @ C_yy_b @ Lc3.T
Cov_tc3 = L_true @ C_py_b @ Lc3.T
sig_c3 = np.sqrt(np.diag(Cov_cc3))
mu_a1_c3, _ = relu_moments_1d(mu_z1_c3, np.diag(Cov_cc3))
Cov_a_cc3 = relu_cov_exact(mu_z1_c3, sig_c3, mu_z1_c3, sig_c3, Cov_cc3 / np.outer(sig_c3, sig_c3))
Cov_a_tc3 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c3, sig_c3, Cov_tc3 / np.outer(sig_z1_t, sig_c3))
W2_c3_raw = (W2 @ Cov_a_tc3 + 0.1 * W2) @ np.linalg.inv(Cov_a_cc3 + 0.1 * np.eye(480))
vc3 = np.einsum("ij,jk,ik->i", W2_c3_raw, Cov_a_cc3, W2_c3_raw)
sc3 = np.sqrt(v_z2_t / vc3)
W2_c3 = W2_c3_raw * sc3[:, None]
b2_c3 = mu_z2_t - W2_c3 @ mu_a1_c3
save_cand("/work/cand_w35_c2.npz", W1_w35, b1_w35, W2_c3, b2_c3)

# Cand 4: Exact skew-normal per-channel activation-region gamma + 3x5 Wiener + consistent conv2 MMSE(0.1)+VM
r_pb_c = np.array([r_pb[-y+12, -x+12] for (y, x) in pts35])
C_u0_p35 = np.kron(A @ Sigma0, r_pb_c[None, :])
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
cov_u0_z1 = C_u0_p35 @ W1.T  # (3, 32)
rho_u_z1 = cov_u0_z1 / np.outer(std_xu, sig_z1_ch)  # (3, 32)
alpha_ch = mu_z1_ch / sig_z1_ch

W1_act = np.zeros_like(W1); b1_act = np.zeros_like(c1_b)
s_ch_all = np.zeros((32, 3)); d_ch_all = np.zeros((32, 3))
vn_ch_all = np.zeros((32, 3)); vnl_ch_all = np.zeros((32, 3))

for ch in range(32):
    sf_k, df_k, vn_k, vnl_k = gamma_lin_skew(rho_u_z1[:, ch], alpha_ch[ch])
    s_ch_all[ch] = sf_k; d_ch_all[ch] = df_k; vn_ch_all[ch] = vn_k; vnl_ch_all[ch] = vnl_k
    Bk = np.diag(sf_k) @ A
    Snl_k = np.outer(np.sqrt(vnl_k), np.sqrt(vnl_k)) * (Corr_u**2)
    Cpy_k = np.kron(Sigma0 @ Bk.T, R_pb35)
    Cyy_k = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35) + np.kron(np.diag(vn_k), np.eye(15)) + np.kron(Snl_k, R_nl35)
    wk = np.linalg.solve(Cyy_k, Cpy_k.T @ W1[ch])
    W1_act[ch] = wk
    b1_act[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf_k * mu_xu + df_k, 15)

# Consistent conv2 covariance for Cand 4: each conv1 channel ch sees its own active-region B_k = diag(s_k) A, vn_k, vnl_k!
# Effective filter of channel ch acting on (x_b, noise_unit, nl_unit):
L4 = build_L(W1_act).reshape(32, 15, 3, n_img)
# Scale RGB input of channel ch by s_ch_all[ch] for signal, sqrt(vn_ch_all[ch]) for noise, sqrt(vnl_ch_all[ch]) for nl:
L4_sig = np.einsum("kpcn,cd->kpdn", L4, np.eye(3))  # wait: s_k multiplies channel c BEFORE A!
# Specifically, y_k = diag(s_k) A x_b + diag(sqrt(vn_k)) eps + diag(sqrt(vnl_k)) eta_nl
L4_b = np.einsum("kpcn,kc,cd->kpdn", L4, s_ch_all, A).reshape(480, 3 * n_img)
L4_n = np.einsum("kpcn,kc->kpcn", L4, np.sqrt(vn_ch_all)).reshape(480, 3 * n_img)
L4_nl = np.einsum("kpcn,kc->kpcn", L4, np.sqrt(vnl_ch_all)).reshape(480, 3 * n_img)

Cov_cc4 = (L4_b @ np.kron(Sigma0, R_bb_b) @ L4_b.T
           + L4_n @ L4_n.T
           + L4_nl @ np.kron(Corr_u**2, R_nl_b) @ L4_nl.T)
Cov_tc4 = L_true @ np.kron(Sigma0, R_pb_b) @ L4_b.T
sig_c4 = np.sqrt(np.diag(Cov_cc4))
# Effective mean on each channel's active-region linear model equals true mu_z1_t!
mu_z1_c4 = mu_z1_t.copy()
mu_a1_c4, _ = relu_moments_1d(mu_z1_c4, np.diag(Cov_cc4))
Cov_a_cc4 = relu_cov_exact(mu_z1_c4, sig_c4, mu_z1_c4, sig_c4, Cov_cc4 / np.outer(sig_c4, sig_c4))
Cov_a_tc4 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c4, sig_c4, Cov_tc4 / np.outer(sig_z1_t, sig_c4))
W2_c4_raw = (W2 @ Cov_a_tc4 + 0.1 * W2) @ np.linalg.inv(Cov_a_cc4 + 0.1 * np.eye(480))
vc4 = np.einsum("ij,jk,ik->i", W2_c4_raw, Cov_a_cc4, W2_c4_raw)
sc4 = np.sqrt(v_z2_t / vc4)
W2_c4 = W2_c4_raw * sc4[:, None]
b2_c4 = mu_z2_t - W2_c4 @ mu_a1_c4
save_cand("/work/cand_w35_act_c2.npz", W1_act, b1_act, W2_c4, b2_c4)

print("\nSaved 4 candidates:")
for nm, w1c, w2c in [
    ("cand_pt", W1_pt, W2),
    ("cand_w35", W1_w35, W2),
    ("cand_w35_c2", W1_w35, W2_c3),
    ("cand_w35_act_c2", W1_act, W2_c4),
]:
    print(f"  {nm:16s}: ||W1||={np.linalg.norm(w1c):6.2f}, ||dW2||/||W2||={np.linalg.norm(w2c-W2)/np.linalg.norm(W2):.4f}")
print("Skew-normal active-region gamma vnl reduction (mean vnl_ch / vnl_glob):",
      np.round(np.mean(vnl_ch_all / vnl_glob[None, :], axis=0), 3))
print("Skew-normal active-region (1/s_ch)/(1/s_glob) range:",
      np.round(np.min(s_glob[None, :]/s_ch_all, axis=0), 3), "to",
      np.round(np.max(s_glob[None, :]/s_ch_all, axis=0), 3))

# --- 4. Generate 8 diverse synthetic 64x64 natural-like test images + EXACT camera images (for EXECUTE only!) ---
rng = np.random.default_rng(2026)

def apply_exact_camera(p_img, rng_cam):
    """Exact camera from Context on p in [0,1] shape (3, 64, 64)."""
    # 1. Separable 11-tap blur with numpy.pad mode='reflect'
    b = np.empty_like(p_img)
    for c in range(3):
        # Pad height by 5 with reflect, convolve along axis 0
        tmp = np.pad(p_img[c], ((5, 5), (0, 0)), mode="reflect")
        bh = np.zeros_like(p_img[c])
        for i in range(11):
            bh += cam_blur[i] * tmp[i:i+64, :]
        # Pad width by 5 with reflect, convolve along axis 1
        tmp2 = np.pad(bh, ((0, 0), (5, 5)), mode="reflect")
        bw = np.zeros_like(p_img[c])
        for i in range(11):
            bw += cam_blur[i] * tmp2[:, i:i+64]
        b[c] = bw
    # 2. Color mix & gain: u = 0.5 + cam_gain * cam_mix (b - 0.5)
    u = 0.5 + np.einsum("ab,bhw->ahw", A, b - 0.5)
    # 3. Sensor noise
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(cam_noise[0]**2 + (cam_noise[1]**2) * u), 0.0, 1.0)
    # 4. Gamma response curve
    y = 0.5 * ((2.0 * v) ** cam_gamma[:, None, None])
    return y

# Build 64x64 Gaussian random field generator with our inferred spatial spectrum + Sigma0
N = 64
yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
dy = np.minimum(yy, N - yy); dx = np.minimum(xx, N - xx)
r_grid = np.exp(-((np.hypot(dy, dx) / L0) ** p0))
S_grid = np.maximum(np.real(np.fft.fft2(r_grid)), 0.0)
sqrt_S = np.sqrt(S_grid)
L_rgb = np.linalg.cholesky(Sigma0)

def gen_grf_image(mean_p, scale_std=1.0, add_blob=None):
    # Generate 3 independent spatial GRFs, mix with L_rgb
    z = rng.standard_normal((3, N, N))
    f = np.real(np.fft.ifft2(np.fft.fft2(z) * sqrt_S[None, :, :]))
    x = np.einsum("ab,bhw->ahw", L_rgb * scale_std, f)
    p = mean_p[:, None, None] + 0.25 * x
    if add_blob is not None:
        cy, cx, rad, col = add_blob
        dist2 = (yy - cy)**2 + (xx - cx)**2
        mask = np.exp(-0.5 * dist2 / (rad**2))
        p = p * (1.0 - 0.7*mask[None]) + np.array(col)[:, None, None] * (0.7*mask[None])
    return np.clip(p, 0.0, 1.0)

mean_p0 = 0.5 + 0.25 * mu_xp
clean_imgs = [
    gen_grf_image(mean_p0, 1.0),                                               # 0: typical GRF
    gen_grf_image(mean_p0, 1.0, add_blob=(32, 32, 16, [0.15, 0.12, 0.10])),    # 1: dark cat-like blob
    gen_grf_image(mean_p0, 1.0, add_blob=(30, 34, 18, [0.88, 0.87, 0.85])),    # 2: white dog-like blob
    gen_grf_image(np.array([0.22, 0.20, 0.18]), 0.65),                         # 3: overall dark (Bombay)
    gen_grf_image(np.array([0.78, 0.76, 0.73]), 0.65),                         # 4: overall bright (Samoyed)
    gen_grf_image(np.array([0.60, 0.42, 0.25]), 0.90, add_blob=(28, 32, 12, [0.25, 0.18, 0.12])), # 5: warm brown + dark spot
    gen_grf_image(mean_p0, 1.15, add_blob=(32, 32, 14, [0.85, 0.78, 0.68])),   # 6: cream blob + high contrast
    gen_grf_image(np.array([0.45, 0.48, 0.42]), 1.0, add_blob=(34, 28, 15, [0.55, 0.35, 0.20])),  # 7: outdoor green + brown pet
]
# Add sharp step edges to images 6 & 7 to test edge fidelity!
clean_imgs[6][:, 20:44, 24:40] = np.clip(clean_imgs[6][:, 20:44, 24:40] * 0.6 + 0.35, 0, 1)
clean_imgs[7][:, 16:48, 32:] = np.clip(clean_imgs[7][:, 16:48, 32:] * 0.75 + 0.1, 0, 1)

cam_imgs = [apply_exact_camera(p, rng) for p in clean_imgs]

x_clean = np.stack([(p - 0.5) / 0.25 for p in clean_imgs], axis=0).astype(np.float64)
x_cam = np.stack([(y - 0.5) / 0.25 for y in cam_imgs], axis=0).astype(np.float64)
np.save("/work/diag_clean.npy", x_clean)
np.save("/work/diag_cam.npy", x_cam)
np.save("/work/diag_both.npy", np.concatenate([x_clean, x_cam], axis=0))
print("\nSaved diagnostic test arrays: /work/diag_both.npy", np.concatenate([x_clean, x_cam], axis=0).shape,
      "and /work/diag_cam.npy", x_cam.shape)
