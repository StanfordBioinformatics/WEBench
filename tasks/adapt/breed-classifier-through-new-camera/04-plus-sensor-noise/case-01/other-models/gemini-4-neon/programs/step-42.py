# WHY: Build and analytically verify 4 candidates addressing chrominance-edge & sharp-feature preservation (pointwise+act1+b2, balanced-GSM+act1+b2, balanced-GSM+act2+balanced-c2, and decoupled spatial-only+act1+b2) purely from W and camera equations.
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
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

# --- 1. Priors P0 (inferred BN smooth) and P1 (sharp colorful foreground) ---
X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

R_rgb1 = np.array([[1.0, 0.70, 0.55], [0.70, 1.0, 0.75], [0.55, 0.75, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
L1, p1 = 5.0, 0.90

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
img_pts = [(y, x) for y in range(-5, 6) for x in range(-4, 5)]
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

def make_tabs(r_fn):
    lags = np.arange(-12, 13)
    r_pp = np.array([[r_fn(dy, dx) for dx in lags] for dy in lags])
    r_pb = np.array([[np.sum(K2d_tap * r_fn(dy-offs[:,None], dx-offs[None,:])) for dx in lags] for dy in lags])
    r_bb = np.array([[np.sum(K2_conv * r_fn(dy-offs2[:,None], dx-offs2[None,:])) for dx in lags] for dy in lags])
    return r_pp, r_pb, r_bb

r_pp0, r_pb0, r_bb0 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0)))
r_pp1, r_pb1, r_bb1 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L1)**p1)))
r_bb0_0 = r_bb0[12, 12]

def sp_from_tab(pts, tab):
    return np.array([[tab[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])

R_pp35_0, R_pb35_0, R_bb35_0 = sp_from_tab(pts35, r_pp0), sp_from_tab(pts35, r_pb0), sp_from_tab(pts35, r_bb0)
R_pp35_1, R_pb35_1, R_bb35_1 = sp_from_tab(pts35, r_pp1), sp_from_tab(pts35, r_pb1), sp_from_tab(pts35, r_bb1)
R_pp_b0, R_pb_b0, R_bb_b0 = sp_from_tab(img_pts, r_pp0), sp_from_tab(img_pts, r_pb0), sp_from_tab(img_pts, r_bb0)
R_pp_b1, R_pb_b1, R_bb_b1 = sp_from_tab(img_pts, r_pp1), sp_from_tab(img_pts, r_pb1), sp_from_tab(img_pts, r_bb1)
R_nl_b0 = (R_bb_b0 / r_bb0_0)**2

# Exact noisy-gamma 1D quadrature tables
mu_xu = A @ mu_xp
Sigma_u = r_bb0_0 * (A @ Sigma0 @ A.T)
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
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        pw = pu_base[c] * weights_list[c]; pw /= np.sum(pw)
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
        ws.append(np.ones_like(t_std) if abs(rho) < 1e-9 else norm.cdf((alpha_thr + rho * t_std) / np.sqrt(1.0 - rho**2)))
    return ws

def solve_wiener_dc_constrained(C_yy, C_py, w_target, B_col):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    rhs_c = np.linalg.solve(B_col.T, D @ w_target)
    KKT = np.block([[C_yy, D.T], [D, np.zeros((3, 3))]])
    rhs = np.concatenate([C_py.T @ w_target, rhs_c])
    return np.linalg.solve(KKT, rhs)[:45]

def save_cand(path, W1_45, b1_32, W2_480=None, b2_64=None):
    out = {k: np.array(W[k], dtype=np.float64) for k in net_keys}
    out["conv1_w"] = W1_45.reshape(32, 3, 3, 5).astype(np.float64)
    out["conv1_b"] = b1_32.astype(np.float64)
    if W2_480 is not None: out["conv2_w"] = W2_480.reshape(64, 32, 5, 3).astype(np.float64)
    if b2_64 is not None: out["conv2_b"] = b2_64.astype(np.float64)
    for k, v in out.items():
        assert v.dtype == np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
    np.savez(path, **out)

# --- 2. True conv1 & conv2 moments (using P0 for BN-exact mean/bias, and Balanced 65%P0+35%P1 for conv2 covariance!) ---
C_pp35_0 = np.kron(Sigma0, R_pp35_0)
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35_0, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_ch = mu_z1_ch / sig_z1_ch

mean_vec15 = np.ones((1, 15)) / 15.0
var_ubar15 = float((mean_vec15 @ R_bb35_0 @ mean_vec15.T).item())
std_ubar15 = np.sqrt(var_ubar15 * np.diag(A @ Sigma0 @ A.T))
rho1_pmean = (np.kron(A @ Sigma0, mean_vec15 @ R_pb35_0.T) @ W1.T) / np.outer(std_ubar15, sig_z1_ch)
w1_skew_list = [skew_weights(rho1_pmean[:, ch], alpha1_ch[ch]) for ch in range(32)]

# Exact per-channel active-region gamma parameters
s_ch = np.zeros((32, 3)); d_ch = np.zeros((32, 3)); vn_ch = np.zeros((32, 3)); vnl_ch = np.zeros((32, 3))
for ch in range(32):
    s_ch[ch], d_ch[ch], vn_ch[ch], vnl_ch[ch] = gamma_lin_weighted(w1_skew_list[ch])

# True P0 conv1/conv2 moments
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t0 = L_true @ np.kron(Sigma0, R_pp_b0) @ L_true.T
sig_z1_t0 = np.sqrt(np.diag(Cov_z1_t0))
mu_a1_t0, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t0))
Ca1_tt0 = relu_cov_exact(mu_z1_t, sig_z1_t0, mu_z1_t, sig_z1_t0, Cov_z1_t0 / np.outer(sig_z1_t0, sig_z1_t0), n_quad=12)
mu_z2_t0 = W2 @ mu_a1_t0 + c2_b
v_z2_t0 = np.einsum("ij,jk,ik->i", W2, Ca1_tt0, W2)
sig_z2_t0 = np.sqrt(v_z2_t0)
alpha2 = mu_z2_t0 / sig_z2_t0

# Stein's lemma conv2 brightness correlation
w_mean_img = np.ones((1, n_img)) / n_img
var_ubar_b = float((w_mean_img @ R_bb_b0 @ w_mean_img.T).item())
std_ubar_b = np.sqrt(var_ubar_b * np.diag(A @ Sigma0 @ A.T))
Cov_ubar_a1 = (np.kron(A @ Sigma0, w_mean_img @ R_pb_b0.T) @ L_true.T) * norm.cdf(mu_z1_t / sig_z1_t0)[None, :]
rho2_ubar = (Cov_ubar_a1 @ W2.T) / np.outer(std_ubar_b, sig_z2_t0)
w2_skew_list = [skew_weights(rho2_ubar[:, j], alpha2[j]) for j in range(64)]

# Helper: compute exact conv2_b bias correction on P0 for any act1 W1!
def compute_c2_bias_only(W1_c):
    L_c = build_L(W1_c).reshape(32, 15, 3, n_img)
    Lb = np.einsum("kpcn,kc,cd->kpdn", L_c, s_ch, A).reshape(480, 3 * n_img)
    Ln = np.einsum("kpcn,kc->kpcn", L_c, np.sqrt(vn_ch)).reshape(480, 3 * n_img)
    Lnl = np.einsum("kpcn,kc->kpcn", L_c, np.sqrt(vnl_ch)).reshape(480, 3 * n_img)
    Cz_cc = Lb @ np.kron(Sigma0, R_bb_b0) @ Lb.T + Ln @ Ln.T + Lnl @ np.kron(Corr_u**2, R_nl_b0) @ Lnl.T
    mu_a1_c, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_cc))
    return c2_b + W2 @ (mu_a1_t0 - mu_a1_c)

# === CAND A: Pointwise color + act1 + conv2_b only ===
W1_pt_a1 = np.zeros_like(W1); b1_pt_a1 = np.zeros_like(c1_b)
for ch in range(32):
    Bk = np.diag(s_ch[ch]) @ A
    wk = np.kron(np.linalg.inv(Bk).T, np.eye(15)) @ W1[ch]
    W1_pt_a1[ch] = wk
    b1_pt_a1[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(s_ch[ch] * mu_xu + d_ch[ch], 15)
b2_pt_a1 = compute_c2_bias_only(W1_pt_a1)
save_cand("/work/cand_pt_act1_b2.npz", W1_pt_a1, b1_pt_a1, b2_64=b2_pt_a1)

# === CAND B: DC-unbiased Balanced-GSM (65% P0 + 35% P1) + act1 + conv2_b only ===
w_bal = 0.35
W1_bal = np.zeros_like(W1); b1_bal = np.zeros_like(c1_b)
for ch in range(32):
    Bk = np.diag(s_ch[ch]) @ A
    Cpy_0 = np.kron(Sigma0 @ Bk.T, R_pb35_0)
    Cyy_0 = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35_0) + np.kron(np.diag(vn_ch[ch]), np.eye(15))
    Cpy_1 = np.kron(Sigma1 @ Bk.T, R_pb35_1)
    Cyy_1 = np.kron(Bk @ Sigma1 @ Bk.T, R_bb35_1) + np.kron(np.diag(vn_ch[ch]), np.eye(15))
    wk = solve_wiener_dc_constrained((1-w_bal)*Cyy_0 + w_bal*Cyy_1, (1-w_bal)*Cpy_0 + w_bal*Cpy_1, W1[ch], Bk)
    W1_bal[ch] = wk
    b1_bal[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(s_ch[ch] * mu_xu + d_ch[ch], 15)
b2_bal_only = compute_c2_bias_only(W1_bal)
save_cand("/work/cand_bal_act1_b2.npz", W1_bal, b1_bal, b2_64=b2_bal_only)

# === CAND C: Balanced-GSM conv1 + Two-layer act2 & Balanced-GSM (65%P0+35%P1) conv2 MMSE(lam=0.25) + VM ===
C_pp_bal_big = (1-w_bal)*np.kron(Sigma0, R_pp_b0) + w_bal*np.kron(Sigma1, R_pp_b1)
C_pb_bal_big = (1-w_bal)*np.kron(Sigma0, R_pb_b0) + w_bal*np.kron(Sigma1, R_pb_b1)
C_bb_bal_big = (1-w_bal)*np.kron(Sigma0, R_bb_b0) + w_bal*np.kron(Sigma1, R_bb_b1)
C_nl_big = np.kron(Corr_u**2, R_nl_b0)

Cov_z1_tbal = L_true @ C_pp_bal_big @ L_true.T
sig_z1_tbal = np.sqrt(np.diag(Cov_z1_tbal))
Ca1_tt_bal = relu_cov_exact(mu_z1_t, sig_z1_tbal, mu_z1_t, sig_z1_tbal, Cov_z1_tbal / np.outer(sig_z1_tbal, sig_z1_tbal), n_quad=10)
v_z2_tbal = np.einsum("ij,jk,ik->i", W2, Ca1_tt_bal, W2)
L_true_Cpb_bal = L_true @ C_pb_bal_big

L_bal = build_L(W1_bal).reshape(32, 15, 3, n_img)
W1_bal_dc = W1_bal.reshape(32, 3, 15).sum(axis=2)
W2_cbal = np.zeros_like(W2); b2_cbal = np.zeros_like(c2_b)

for j in range(64):
    s_jk = np.zeros((32, 3)); d_jk = np.zeros((32, 3))
    vn_jk = np.zeros((32, 3)); vnl_jk = np.zeros((32, 3))
    g_jk = np.zeros(32)
    for k_ch in range(32):
        w_joint = [w1_skew_list[k_ch][c] * w2_skew_list[j][c] for c in range(3)]
        s_jk[k_ch], d_jk[k_ch], vn_jk[k_ch], vnl_jk[k_ch] = gamma_lin_weighted(w_joint)
        wk3 = W1_bal[k_ch].reshape(3, 15)
        g_jk[k_ch] = np.linalg.norm(wk3 * s_ch[k_ch][:, None]) / max(np.linalg.norm(wk3 * s_jk[k_ch][:, None]), 1e-8)

    Lb_j = np.einsum("kpcn,kc,cd->kpdn", L_bal, s_jk, A).reshape(480, 3 * n_img)
    Ln_j = np.einsum("kpcn,kc->kpcn", L_bal, np.sqrt(vn_jk)).reshape(480, 3 * n_img)
    Lnl_j = np.einsum("kpcn,kc->kpcn", L_bal, np.sqrt(vnl_jk)).reshape(480, 3 * n_img)

    Cz_cc_j = Lb_j @ C_bb_bal_big @ Lb_j.T + Ln_j @ Ln_j.T + Lnl_j @ C_nl_big @ Lnl_j.T
    Cz_tc_j = L_true_Cpb_bal @ Lb_j.T
    sig_c_j = np.sqrt(np.diag(Cz_cc_j))
    d_mu = np.einsum("kc,kc->k", W1_bal_dc, (s_jk - s_ch) * mu_xu[None, :] + (d_jk - d_ch))
    mu_z1_c_j = np.repeat(mu_z1_ch + d_mu, 15)

    Ca_cc_j = relu_cov_exact(mu_z1_c_j, sig_c_j, mu_z1_c_j, sig_c_j, Cz_cc_j / np.outer(sig_c_j, sig_c_j), n_quad=8)
    Ca_tc_j = relu_cov_exact(mu_z1_t, sig_z1_tbal, mu_z1_c_j, sig_c_j, Cz_tc_j / np.outer(sig_z1_tbal, sig_c_j), n_quad=8)

    # Gentle trust-region lam=0.25 with physically consistent act2 prior g_jk * W2[j]!
    lam_c2 = 0.25
    w2_prior_j = W2[j] * np.repeat(g_jk, 15)
    w2_j = np.linalg.solve(Ca_cc_j + lam_c2 * np.eye(480), Ca_tc_j.T @ W2[j] + lam_c2 * w2_prior_j)
    v_j = float(w2_j @ Ca_cc_j @ w2_j)
    sc_j = np.sqrt(v_z2_tbal[j] / v_j)
    W2_cbal[j] = w2_j * sc_j
    # Compute exact bias using P0 BN mean (so conv2_b stays BN-exact on natural distribution!)
    Cz_cc_p0_diag = (np.einsum("ij,jk,ik->i", Lb_j, np.kron(Sigma0, R_bb_b0), Lb_j)
                     + np.sum(Ln_j**2, axis=1)
                     + np.einsum("ij,jk,ik->i", Lnl_j, C_nl_big, Lnl_j))
    mu_a1_p0_j, _ = relu_moments_1d(mu_z1_c_j, Cz_cc_p0_diag)
    b2_cbal[j] = mu_z2_t0[j] - W2_cbal[j] @ mu_a1_p0_j

save_cand("/work/cand_bal_act2_c2bal.npz", W1_bal, b1_bal, W2_cbal, b2_cbal)

# === CAND D: Decoupled Color-Exact (act1) x Spatial-Only DC-Unbiased Balanced Wiener + conv2_b only ===
R_pb_sp = (1-w_bal)*R_pb35_0 + w_bal*R_pb35_1
R_bb_sp = (1-w_bal)*R_bb35_0 + w_bal*R_bb35_1
ones15 = np.ones((1, 15))
# Spatial NSR = mean(noise_b_var) / mean(var_p) ≈ 0.050
KKT_sp = np.block([[R_bb_sp + 0.048 * np.eye(15), ones15.T], [ones15, np.zeros((1, 1))]])
T_sp = np.zeros((15, 15))
for i in range(15):
    e = np.zeros(15); e[i] = 1.0
    T_sp[:, i] = np.linalg.solve(KKT_sp, np.concatenate([R_pb_sp.T @ e, [1.0]]))[:15]

W1_sp = np.zeros_like(W1); b1_sp = np.zeros_like(c1_b)
for ch in range(32):
    Bk = np.diag(s_ch[ch]) @ A
    wk = np.kron(np.linalg.inv(Bk).T, T_sp) @ W1[ch]
    W1_sp[ch] = wk
    b1_sp[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(s_ch[ch] * mu_xu + d_ch[ch], 15)
b2_sp_only = compute_c2_bias_only(W1_sp)
save_cand("/work/cand_spbal_act1_b2.npz", W1_sp, b1_sp, b2_64=b2_sp_only)

print(f"Built 4 new candidates in {time.time() - t0:.1f}s!")
for nm, w1c, w2c, b2c in [
    ("cand_pt_act1_b2", W1_pt_a1, W2, b2_pt_a1),
    ("cand_bal_act1_b2", W1_bal, W2, b2_bal_only),
    ("cand_bal_act2_c2bal", W1_bal, W2_cbal, b2_cbal),
    ("cand_spbal_act1_b2", W1_sp, W2, b2_sp_only),
]:
    print(f"  {nm:22s}: ||W1||={np.linalg.norm(w1c):6.2f}, ||dW2||/||W2||={np.linalg.norm(w2c-W2)/np.linalg.norm(W2):.4f}, ||db2||={np.linalg.norm(b2c-c2_b):.4f}")
