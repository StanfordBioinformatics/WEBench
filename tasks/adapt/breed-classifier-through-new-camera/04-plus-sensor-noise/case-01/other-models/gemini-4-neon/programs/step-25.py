# WHY: Build and analytically verify 4 upgraded candidate networks (DC-unbiased KKT Wiener, conv2 pure MMSE + conv3_b vs VM, two-layer joint active-region gamma in conv1+conv2, and optional conv3 MMSE) from weights and camera equations only.
import numpy as np
from scipy.stats import norm
import time

t0 = time.time()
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
c3_w = W["conv3_w"]; c3_b = W["conv3_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W3 = c3_w.reshape(96, 576)
W_dc = c1_w.sum(axis=(2, 3))
W3_dc = c3_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

# --- 1. Folded-BN inferred prior P0 ---
X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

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

def relu_cov_exact(mu1, sig1, mu2, sig2, rho_mat, n_quad=10):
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

MAX_LAG = 28
r_pp_tab = np.array([[r_pp_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_pb_tab = np.array([[r_pb_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_bb_tab = np.array([[r_bb_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_bb0 = r_bb_tab[MAX_LAG, MAX_LAG]

R_pp35 = np.array([[r_pp_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35 = np.array([[r_pb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35 = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pp_b = np.array([[r_pp_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_pb_b = np.array([[r_pb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_bb_b = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_nl_b = (R_bb_b / r_bb0)**2

# Exact noisy-gamma 1D quadrature tables
mu_xu = A @ mu_xp
Sigma_u = r_bb0 * (A @ Sigma0 @ A.T)
std_xu = np.sqrt(np.diag(Sigma_u))
Corr_u = np.diag(1/std_xu) @ Sigma_u @ np.diag(1/std_xu)

gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
pu_base, xu_grids, Ey_u_arr, Var_y_u_arr = [], [], [], []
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
    pu_base.append(pu); xu_grids.append(4.0 * (ug - 0.5))
    Ey_u_arr.append(Ey_u); Var_y_u_arr.append(Ey2_u - Ey_u**2)

def gamma_lin_weighted(weights_list):
    """weights_list: list of 3 arrays of length 600 multiplying pu_base[c]."""
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        pw = pu_base[c] * weights_list[c]
        pw /= np.sum(pw)
        xu = xu_grids[c]; Ey = Ey_u_arr[c]; Vy = Var_y_u_arr[c]
        mxu = np.sum(pw * xu); mxy = np.sum(pw * Ey)
        vxu = np.sum(pw * (xu - mxu)**2)
        s_f[c] = np.sum(pw * (xu - mxu) * (Ey - mxy)) / vxu
        d_f[c] = mxy - s_f[c] * mxu
        vn[c] = np.sum(pw * Vy)
        vnl[c] = np.sum(pw * (Ey - (s_f[c] * xu + d_f[c]))**2)
    return s_f, d_f, vn, vnl

def skew_weights(rho_vec, alpha_thr):
    ws = []
    for c in range(3):
        rho = np.clip(rho_vec[c], -0.999, 0.999)
        t_std = (xu_grids[c] - mu_xu[c]) / std_xu[c]
        if abs(rho) < 1e-9:
            ws.append(np.ones_like(t_std))
        else:
            ws.append(norm.cdf((alpha_thr + rho * t_std) / np.sqrt(1.0 - rho**2)))
    return ws

def solve_wiener_dc_constrained(C_yy, C_py, w_target, B_col):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    rhs_c = np.linalg.solve(B_col.T, D @ w_target)
    KKT = np.block([[C_yy, D.T], [D, np.zeros((3, 3))]])
    rhs = np.concatenate([C_py.T @ w_target, rhs_c])
    return np.linalg.solve(KKT, rhs)[:45]

def save_cand(path, W1_45, b1_32, W2_480=None, b2_64=None, W3_576=None, b3_96=None):
    out = {k: np.array(W[k], dtype=np.float64) for k in net_keys}
    out["conv1_w"] = W1_45.reshape(32, 3, 3, 5).astype(np.float64)
    out["conv1_b"] = b1_32.astype(np.float64)
    if W2_480 is not None: out["conv2_w"] = W2_480.reshape(64, 32, 5, 3).astype(np.float64)
    if b2_64 is not None: out["conv2_b"] = b2_64.astype(np.float64)
    if W3_576 is not None: out["conv3_w"] = W3_576.reshape(96, 64, 3, 3).astype(np.float64)
    if b3_96 is not None: out["conv3_b"] = b3_96.astype(np.float64)
    for k, v in out.items():
        assert v.dtype == np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
    np.savez(path, **out)

# --- 2. Build DC-unbiased + Patch-mean skew-normal active-region conv1 ---
C_pp35 = np.kron(Sigma0, R_pp35)
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_ch = mu_z1_ch / sig_z1_ch

mean_vec15 = np.ones((1, 15)) / 15.0
var_ubar15 = float((mean_vec15 @ R_bb35 @ mean_vec15.T).item())
std_ubar15 = np.sqrt(var_ubar15 * np.diag(A @ Sigma0 @ A.T))
rho1_pmean = (np.kron(A @ Sigma0, mean_vec15 @ R_pb35.T) @ W1.T) / np.outer(std_ubar15, sig_z1_ch)

W1_ad = np.zeros_like(W1); b1_ad = np.zeros_like(c1_b)
s_ch = np.zeros((32, 3)); d_ch = np.zeros((32, 3)); vn_ch = np.zeros((32, 3)); vnl_ch = np.zeros((32, 3))
w1_skew_list = []
for ch in range(32):
    w_sk = skew_weights(rho1_pmean[:, ch], alpha1_ch[ch])
    w1_skew_list.append(w_sk)
    sf_k, df_k, vn_k, vnl_k = gamma_lin_weighted(w_sk)
    s_ch[ch] = sf_k; d_ch[ch] = df_k; vn_ch[ch] = vn_k; vnl_ch[ch] = vnl_k
    Bk = np.diag(sf_k) @ A
    Cpy_k = np.kron(Sigma0 @ Bk.T, R_pb35)
    Cyy_k = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35) + np.kron(np.diag(vn_k), np.eye(15))
    wk = solve_wiener_dc_constrained(Cyy_k, Cpy_k, W1[ch], Bk)
    W1_ad[ch] = wk
    b1_ad[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf_k * mu_xu + df_k, 15)

# --- 3. True conv1 & conv2 moments + Stein's lemma conv2 brightness correlations ---
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ np.kron(Sigma0, R_pp_b) @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Ca1_tt0 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t), n_quad=12)
mu_z2_t = W2 @ mu_a1_t + c2_b
v_z2_t = np.einsum("ij,jk,ik->i", W2, Ca1_tt0, W2)
sig_z2_t = np.sqrt(v_z2_t)
alpha2 = mu_z2_t / sig_z2_t
mu_a2_t, _ = relu_moments_1d(mu_z2_t, v_z2_t)

# Stein's lemma rho(x_u_bar, z2)
w_mean_img = np.ones((1, n_img)) / n_img
var_ubar_b = float((w_mean_img @ R_bb_b @ w_mean_img.T).item())
std_ubar_b = np.sqrt(var_ubar_b * np.diag(A @ Sigma0 @ A.T))
Cov_ubar_z1 = np.kron(A @ Sigma0, w_mean_img @ R_pb_b.T) @ L_true.T
Cov_ubar_a1 = Cov_ubar_z1 * norm.cdf(mu_z1_t / sig_z1_t)[None, :]
rho2_ubar = (Cov_ubar_a1 @ W2.T) / np.outer(std_ubar_b, sig_z2_t)  # (3, 64)

# --- 4. Cand 5 & Cand 6 (1-layer active-region gamma in conv1 + conv2 MMSE(0.1)) ---
L_ad = build_L(W1_ad).reshape(32, 15, 3, n_img)
L_b = np.einsum("kpcn,kc,cd->kpdn", L_ad, s_ch, A).reshape(480, 3 * n_img)
L_n = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vn_ch)).reshape(480, 3 * n_img)
L_nl = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vnl_ch)).reshape(480, 3 * n_img)

Cz_cc0 = (L_b @ np.kron(Sigma0, R_bb_b) @ L_b.T
          + L_n @ L_n.T
          + L_nl @ np.kron(Corr_u**2, R_nl_b) @ L_nl.T)
Cz_tc0 = L_true @ np.kron(Sigma0, R_pb_b) @ L_b.T
sig_z1_c0 = np.sqrt(np.diag(Cz_cc0))
mu_a1_c0, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_cc0))
Ca1_cc0 = relu_cov_exact(mu_z1_t, sig_z1_c0, mu_z1_t, sig_z1_c0, Cz_cc0 / np.outer(sig_z1_c0, sig_z1_c0), n_quad=12)
Ca1_tc0 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_c0, Cz_tc0 / np.outer(sig_z1_t, sig_z1_c0), n_quad=12)

W2_mmse = (W2 @ Ca1_tc0 + 0.1 * W2) @ np.linalg.inv(Ca1_cc0 + 0.1 * np.eye(480))
b2_mmse = mu_z2_t - W2_mmse @ mu_a1_c0
v_z2_mmse = np.einsum("ij,jk,ik->i", W2_mmse, Ca1_cc0, W2_mmse)
sc2 = np.sqrt(v_z2_t / v_z2_mmse)
W2_vm = W2_mmse * sc2[:, None]
b2_vm = mu_z2_t - W2_vm @ mu_a1_c0

# Cand 5: DC-unbiased + act1 + c2 MMSE+VM
save_cand("/work/cand_dc_act_c2vm.npz", W1_ad, b1_ad, W2_vm, b2_vm)

# Cand 6: DC-unbiased + act1 + c2 pure MMSE (no VM) + exact conv3_b bias correction
mu_a2_c6, _ = relu_moments_1d(mu_z2_t, v_z2_mmse)
b3_c6 = c3_b + W3_dc @ (mu_a2_t - mu_a2_c6)
save_cand("/work/cand_dc_act_c2mmse_b3.npz", W1_ad, b1_ad, W2_mmse, b2_mmse, b3_96=b3_c6)

# --- 5. Cand 7: TWO-LAYER JOINT ACTIVE-REGION GAMMA (conv1 + conv2 joint {z1[k]>0, z2[j]>0}) + conv3_b ---
print(f"Building Cand 7 (two-layer joint active-region gamma for all 64 conv2 channels)...")
C_bb_big = np.kron(Sigma0, R_bb_b)
C_pb_big = np.kron(Sigma0, R_pb_b)
C_nl_big = np.kron(Corr_u**2, R_nl_b)
L_true_Cpb = L_true @ C_pb_big  # (480, 297) precomputed!

W2_act2 = np.zeros_like(W2)
b2_act2 = np.zeros_like(c2_b)
v_z2_act2 = np.zeros(64)
corr_z2_act2 = np.zeros(64)

# Store per-j diagonal variance ratios for diagnostic check
W1_ad_dc = W1_ad.reshape(32, 3, 15).sum(axis=2)  # (32, 3)

for j in range(64):
    w2_sk = skew_weights(rho2_ubar[:, j], alpha2[j])
    s_jk = np.zeros((32, 3)); d_jk = np.zeros((32, 3))
    vn_jk = np.zeros((32, 3)); vnl_jk = np.zeros((32, 3))
    for k_ch in range(32):
        # Joint active region: P(z1[k]>0 | u) * P(z2[j]>0 | u)
        w_joint = [w1_skew_list[k_ch][c] * w2_sk[c] for c in range(3)]
        s_jk[k_ch], d_jk[k_ch], vn_jk[k_ch], vnl_jk[k_ch] = gamma_lin_weighted(w_joint)

    Lb_j = np.einsum("kpcn,kc,cd->kpdn", L_ad, s_jk, A).reshape(480, 3 * n_img)
    Ln_j = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vn_jk)).reshape(480, 3 * n_img)
    Lnl_j = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vnl_jk)).reshape(480, 3 * n_img)

    Cz_cc_j = Lb_j @ C_bb_big @ Lb_j.T + Ln_j @ Ln_j.T + Lnl_j @ C_nl_big @ Lnl_j.T
    Cz_tc_j = L_true_Cpb @ Lb_j.T
    sig_c_j = np.sqrt(np.diag(Cz_cc_j))

    # Effective mean of z1_ad[k] under local line (s_jk, d_jk):
    d_mu_z1_ch = np.einsum("kc,kc->k", W1_ad_dc, (s_jk - s_ch) * mu_xu[None, :] + (d_jk - d_ch))
    mu_z1_c_j = np.repeat(mu_z1_ch + d_mu_z1_ch, 15)

    mu_a1_c_j, _ = relu_moments_1d(mu_z1_c_j, np.diag(Cz_cc_j))
    Ca_cc_j = relu_cov_exact(mu_z1_c_j, sig_c_j, mu_z1_c_j, sig_c_j, Cz_cc_j / np.outer(sig_c_j, sig_c_j), n_quad=8)
    Ca_tc_j = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c_j, sig_c_j, Cz_tc_j / np.outer(sig_z1_t, sig_c_j), n_quad=8)

    w2_j = np.linalg.solve(Ca_cc_j + 0.1 * np.eye(480), Ca_tc_j.T @ W2[j] + 0.1 * W2[j])
    W2_act2[j] = w2_j
    b2_act2[j] = mu_z2_t[j] - w2_j @ mu_a1_c_j
    v_z2_act2[j] = float(w2_j @ Ca_cc_j @ w2_j)
    corr_z2_act2[j] = float(W2[j] @ Ca_tc_j @ w2_j) / np.sqrt(v_z2_t[j] * v_z2_act2[j])

mu_a2_c7, _ = relu_moments_1d(mu_z2_t, v_z2_act2)
b3_c7 = c3_b + W3_dc @ (mu_a2_t - mu_a2_c7)
save_cand("/work/cand_dc_act2_c2mmse_b3.npz", W1_ad, b1_ad, W2_act2, b2_act2, b3_96=b3_c7)

# --- 6. Cand 8: Cand 7 + light conv3 MMSE (lam=0.3) using exact 576x576 conv3 covariance! ---
# Compute conv3 576x576 covariance under W2_act2 (evaluated at unconditional consistent conv1 Ca1_cc0, Ca1_tc0 for lag blocks)
c3_pts = [(dy, dx) for dy in [-8, 0, 8] for dx in [-8, 0, 8]]
unique_lags = sorted(set((y1 - y2, x1 - x2) for (y1, x1) in c3_pts for (y2, x2) in c3_pts))
lag_tt = {}; lag_cc = {}; lag_tc = {}
for (dy_s, dx_s) in unique_lags:
    if (dy_s, dx_s) == (0, 0):
        Ca_tt, Ca_cc, Ca_tc = Ca1_tt0, Ca1_cc0, Ca1_tc0
    else:
        R_pp = np.array([[r_pp_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        R_pb = np.array([[r_pb_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        R_bb = np.array([[r_bb_tab[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        R_nl = (R_bb / r_bb0)**2
        Ov = np.array([[1.0 if (y1 == y2 + dy_s and x1 == x2 + dx_s) else 0.0 for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        Cz_tt = L_true @ np.kron(Sigma0, R_pp) @ L_true.T
        Cz_cc = L_b @ np.kron(Sigma0, R_bb) @ L_b.T + L_n @ np.kron(np.eye(3), Ov) @ L_n.T + L_nl @ np.kron(Corr_u**2, R_nl) @ L_nl.T
        Cz_tc = L_true @ np.kron(Sigma0, R_pb) @ L_b.T
        Ca_tt = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cz_tt / np.outer(sig_z1_t, sig_z1_t), n_quad=8)
        Ca_cc = relu_cov_exact(mu_z1_t, sig_z1_c0, mu_z1_t, sig_z1_c0, Cz_cc / np.outer(sig_z1_c0, sig_z1_c0), n_quad=8)
        Ca_tc = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_c0, Cz_tc / np.outer(sig_z1_t, sig_z1_c0), n_quad=8)
    lag_tt[(dy_s, dx_s)] = W2 @ Ca_tt @ W2.T
    lag_cc[(dy_s, dx_s)] = W2_mmse @ Ca_cc @ W2_mmse.T
    lag_tc[(dy_s, dx_s)] = W2 @ Ca_tc @ W2_mmse.T

Cz2_tt = np.zeros((64, 9, 64, 9)); Cz2_cc = np.zeros((64, 9, 64, 9)); Cz2_tc = np.zeros((64, 9, 64, 9))
for i, (y1, x1) in enumerate(c3_pts):
    for j, (y2, x2) in enumerate(c3_pts):
        Cz2_tt[:, i, :, j] = lag_tt[(y1-y2, x1-x2)]
        Cz2_cc[:, i, :, j] = lag_cc[(y1-y2, x1-x2)]
        Cz2_tc[:, i, :, j] = lag_tc[(y1-y2, x1-x2)]
Cz2_tt = Cz2_tt.reshape(576, 576); Cz2_cc = Cz2_cc.reshape(576, 576); Cz2_tc = Cz2_tc.reshape(576, 576)

mu_z2_576 = np.repeat(mu_z2_t, 9)
sig2_t = np.sqrt(np.diag(Cz2_tt)); sig2_c = np.sqrt(np.diag(Cz2_cc))
mu_a2_t_576, _ = relu_moments_1d(mu_z2_576, np.diag(Cz2_tt))
mu_a2_c_576, _ = relu_moments_1d(mu_z2_576, np.diag(Cz2_cc))
Ca2_cc = relu_cov_exact(mu_z2_576, sig2_c, mu_z2_576, sig2_c, Cz2_cc / np.outer(sig2_c, sig2_c), n_quad=10)
Ca2_tc = relu_cov_exact(mu_z2_576, sig2_t, mu_z2_576, sig2_c, Cz2_tc / np.outer(sig2_t, sig2_c), n_quad=10)
W3_c8 = (W3 @ Ca2_tc + 0.3 * W3) @ np.linalg.inv(Ca2_cc + 0.3 * np.eye(576))
# Use exact mu_a2_c7 for b3_c8!
b3_c8 = (W3 @ mu_a2_t_576 + c3_b) - W3_c8 @ np.repeat(mu_a2_c7, 9)
save_cand("/work/cand_dc_act2_c2mmse_c3.npz", W1_ad, b1_ad, W2_act2, b2_act2, W3_c8, b3_c8)

print(f"\nDone in {time.time() - t0:.1f}s!")
print(f"Cand 5 (dc_act_c2vm)       : ||W1||={np.linalg.norm(W1_ad):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_vm-W2)/np.linalg.norm(W2):.4f}")
print(f"Cand 6 (dc_act_c2mmse_b3)  : ||W1||={np.linalg.norm(W1_ad):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_mmse-W2)/np.linalg.norm(W2):.4f}, ||db3||={np.linalg.norm(b3_c6-c3_b):.4f}")
print(f"Cand 7 (dc_act2_c2mmse_b3) : ||W1||={np.linalg.norm(W1_ad):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_act2-W2)/np.linalg.norm(W2):.4f}, "
      f"||W2_act2-W2_mmse||/||W2||={np.linalg.norm(W2_act2-W2_mmse)/np.linalg.norm(W2):.4f}, c2_corr={corr_z2_act2.mean():.4f}")
print(f"Cand 8 (dc_act2_c2mmse_c3) : ||dW3||/||W3||={np.linalg.norm(W3_c8-W3)/np.linalg.norm(W3):.4f}, ||db3||={np.linalg.norm(b3_c8-c3_b):.4f}")
# Check how W2_act2 shifted dark vs bright conv2 channels!
print("\nW2_act2 vs W2_mmse norm ratio on top dark/bright conv2 channels:")
for j in [30, 38, 34, 18, 32, 4, 54]:
    print(f"  c2 ch {j:2d} (rho={np.round(rho2_ubar[:,j],2)}): ||W2_act2[j]||/||W2_mmse[j]|| = {np.linalg.norm(W2_act2[j])/np.linalg.norm(W2_mmse[j]):.4f}, "
          f"db2 = {b2_act2[j] - b2_mmse[j]:+.4f}")
