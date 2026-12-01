# WHY: Build 4 upgraded analytically derived candidates (fixed-prior act2 without/with VM, 3-layer act3 in conv3, and 15% sharp-edge GSM prior) purely from W and camera equations, and construct a diverse 16-image synthetic clean/camera test suite for EXECUTE verification.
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

# --- 1. Folded-BN inferred prior P0 + sharp-edge GSM component P1 ---
X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

R_rgb1 = np.array([[1.0, 0.85, 0.78], [0.85, 1.0, 0.86], [0.78, 0.86, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
L1, p1 = 6.0, 0.90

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

def make_tabs(r_fn, max_lag):
    r_pp = np.array([[r_fn(dy, dx) for dx in range(-max_lag, max_lag+1)] for dy in range(-max_lag, max_lag+1)])
    r_pb = np.array([[np.sum(K2d_tap * r_fn(dy - offs[:, None], dx - offs[None, :])) for dx in range(-max_lag, max_lag+1)] for dy in range(-max_lag, max_lag+1)])
    r_bb = np.array([[np.sum(K2_conv * r_fn(dy - offs2[:, None], dx - offs2[None, :])) for dx in range(-max_lag, max_lag+1)] for dy in range(-max_lag, max_lag+1)])
    return r_pp, r_pb, r_bb

MAX_LAG = 28
r_pp0, r_pb0, r_bb0 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0)), MAX_LAG)
r_pp1, r_pb1, r_bb1 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L1)**p1)), 12)
r_bb0_0 = r_bb0[MAX_LAG, MAX_LAG]

def sp_from_tab(pts, tab, ml):
    return np.array([[tab[y1-y2+ml, x1-x2+ml] for (y2,x2) in pts] for (y1,x1) in pts])

R_pp35_0 = sp_from_tab(pts35, r_pp0, MAX_LAG); R_pb35_0 = sp_from_tab(pts35, r_pb0, MAX_LAG); R_bb35_0 = sp_from_tab(pts35, r_bb0, MAX_LAG)
R_pp35_1 = sp_from_tab(pts35, r_pp1, 12);      R_pb35_1 = sp_from_tab(pts35, r_pb1, 12);      R_bb35_1 = sp_from_tab(pts35, r_bb1, 12)
R_pp_b = sp_from_tab(img_pts, r_pp0, MAX_LAG); R_pb_b = sp_from_tab(img_pts, r_pb0, MAX_LAG); R_bb_b = sp_from_tab(img_pts, r_bb0, MAX_LAG)
R_nl_b = (R_bb_b / r_bb0_0)**2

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

# --- 2. True conv1, conv2, conv3 moments + Stein's lemma brightness correlations ---
C_pp35_0 = np.kron(Sigma0, R_pp35_0)
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35_0, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_ch = mu_z1_ch / sig_z1_ch

mean_vec15 = np.ones((1, 15)) / 15.0
var_ubar15 = float((mean_vec15 @ R_bb35_0 @ mean_vec15.T).item())
std_ubar15 = np.sqrt(var_ubar15 * np.diag(A @ Sigma0 @ A.T))
rho1_pmean = (np.kron(A @ Sigma0, mean_vec15 @ R_pb35_0.T) @ W1.T) / np.outer(std_ubar15, sig_z1_ch)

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

w_mean_img = np.ones((1, n_img)) / n_img
var_ubar_b = float((w_mean_img @ R_bb_b @ w_mean_img.T).item())
std_ubar_b = np.sqrt(var_ubar_b * np.diag(A @ Sigma0 @ A.T))
Cov_ubar_a1 = (np.kron(A @ Sigma0, w_mean_img @ R_pb_b.T) @ L_true.T) * norm.cdf(mu_z1_t / sig_z1_t)[None, :]
rho2_ubar = (Cov_ubar_a1 @ W2.T) / np.outer(std_ubar_b, sig_z2_t)

# Exact conv3 Stein's lemma rho3_ubar (using exact sig_z3 from lag blocks? Quick exact diag of Cz3_t!)
c3_pts = [(dy, dx) for dy in [-8, 0, 8] for dx in [-8, 0, 8]]
R_bb_c3 = np.array([[r_bb0[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in c3_pts] for (y1,x1) in c3_pts])
std_u_c3 = np.sqrt(np.mean(R_bb_c3) * np.diag(A @ Sigma0 @ A.T))
Cov_u9_a2 = np.zeros((3, 64, 9))
for p_i, (dy_p, dx_p) in enumerate(c3_pts):
    acc = np.zeros((3, 64))
    for (dy_q, dx_q) in c3_pts:
        r_pb_vec = np.array([r_pb0[-(y + dy_p - dy_q) + MAX_LAG, -(x + dx_p - dx_q) + MAX_LAG] for (y, x) in img_pts])
        Cov_z1 = np.kron(A @ Sigma0, r_pb_vec[None, :]) @ L_true.T
        acc += (Cov_z1 * norm.cdf(mu_z1_t / sig_z1_t)[None, :]) @ W2.T * norm.cdf(alpha2)[None, :]
    Cov_u9_a2[:, :, p_i] = acc / 9.0
Cov_u9_z3 = Cov_u9_a2.reshape(3, 576) @ W3.T
mu_z3_t = W3_dc @ mu_a2_t + c3_b
# Exact sig_z3_t via unique lags of true conv2:
unique_lags = sorted(set((y1 - y2, x1 - x2) for (y1, x1) in c3_pts for (y2, x2) in c3_pts))
lag_tt = {}
for (dy_s, dx_s) in unique_lags:
    if (dy_s, dx_s) == (0, 0):
        Ca_tt = Ca1_tt0
    else:
        R_pp_l = np.array([[r_pp0[y1-(y2+dy_s)+MAX_LAG, x1-(x2+dx_s)+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        Cz_tt = L_true @ np.kron(Sigma0, R_pp_l) @ L_true.T
        Ca_tt = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cz_tt / np.outer(sig_z1_t, sig_z1_t), n_quad=8)
    lag_tt[(dy_s, dx_s)] = W2 @ Ca_tt @ W2.T
Cz2_tt = np.zeros((64, 9, 64, 9))
for i, (y1, x1) in enumerate(c3_pts):
    for j, (y2, x2) in enumerate(c3_pts):
        Cz2_tt[:, i, :, j] = lag_tt[(y1-y2, x1-x2)]
Cz2_tt = Cz2_tt.reshape(576, 576)
mu_z2_576 = np.repeat(mu_z2_t, 9); sig2_t = np.sqrt(np.diag(Cz2_tt))
Ca2_tt = relu_cov_exact(mu_z2_576, sig2_t, mu_z2_576, sig2_t, Cz2_tt / np.outer(sig2_t, sig2_t), n_quad=10)
sig_z3_t = np.sqrt(np.einsum("ij,jk,ik->i", W3, Ca2_tt, W3))
alpha3 = mu_z3_t / sig_z3_t
rho3_ubar = np.clip(Cov_u9_z3 / np.outer(std_u_c3, sig_z3_t), -0.95, 0.95)

# --- 3. Helper to build DC-unbiased act1 conv1 + fixed-prior act2 conv2 (with sharp_wt GSM option) ---
w1_skew_list = [skew_weights(rho1_pmean[:, ch], alpha1_ch[ch]) for ch in range(32)]
w2_skew_list = [skew_weights(rho2_ubar[:, j], alpha2[j]) for j in range(64)]
w3_skew_list = [skew_weights(rho3_ubar[:, m], alpha3[m]) for m in range(96)]

C_bb_big = np.kron(Sigma0, R_bb_b)
C_pb_big = np.kron(Sigma0, R_pb_b)
C_nl_big = np.kron(Corr_u**2, R_nl_b)
L_true_Cpb = L_true @ C_pb_big

def build_act2_pipeline(sharp_wt=0.0, lam_c2=0.1):
    # Step 1: conv1 DC-unbiased + act1
    W1_ad = np.zeros_like(W1); b1_ad = np.zeros_like(c1_b)
    s_ch = np.zeros((32, 3)); d_ch = np.zeros((32, 3)); vn_ch = np.zeros((32, 3)); vnl_ch = np.zeros((32, 3))
    for ch in range(32):
        sf_k, df_k, vn_k, vnl_k = gamma_lin_weighted(w1_skew_list[ch])
        s_ch[ch] = sf_k; d_ch[ch] = df_k; vn_ch[ch] = vn_k; vnl_ch[ch] = vnl_k
        Bk = np.diag(sf_k) @ A
        Cpy_0 = np.kron(Sigma0 @ Bk.T, R_pb35_0)
        Cyy_0 = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35_0) + np.kron(np.diag(vn_k), np.eye(15))
        if sharp_wt > 0.0:
            Cpy_1 = np.kron(Sigma1 @ Bk.T, R_pb35_1)
            Cyy_1 = np.kron(Bk @ Sigma1 @ Bk.T, R_bb35_1) + np.kron(np.diag(vn_k), np.eye(15))
            Cpy_k = (1.0 - sharp_wt) * Cpy_0 + sharp_wt * Cpy_1
            Cyy_k = (1.0 - sharp_wt) * Cyy_0 + sharp_wt * Cyy_1
        else:
            Cpy_k, Cyy_k = Cpy_0, Cyy_0
        wk = solve_wiener_dc_constrained(Cyy_k, Cpy_k, W1[ch], Bk)
        W1_ad[ch] = wk
        b1_ad[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf_k * mu_xu + df_k, 15)

    # Step 2: conv2 act2 with PHYSICALLY CONSISTENT trust-region prior g_{jk} * W2[j, k]!
    L_ad = build_L(W1_ad).reshape(32, 15, 3, n_img)
    W1_ad_dc = W1_ad.reshape(32, 3, 15).sum(axis=2)
    W2_mmse = np.zeros_like(W2); b2_mmse = np.zeros_like(c2_b)
    W2_vm = np.zeros_like(W2);   b2_vm = np.zeros_like(c2_b)
    v_z2_mmse = np.zeros(64);    corr_z2 = np.zeros(64)

    for j in range(64):
        s_jk = np.zeros((32, 3)); d_jk = np.zeros((32, 3))
        vn_jk = np.zeros((32, 3)); vnl_jk = np.zeros((32, 3))
        g_jk = np.zeros(32)
        for k_ch in range(32):
            w_joint = [w1_skew_list[k_ch][c] * w2_skew_list[j][c] for c in range(3)]
            s_jk[k_ch], d_jk[k_ch], vn_jk[k_ch], vnl_jk[k_ch] = gamma_lin_weighted(w_joint)
            # Physically consistent prior scale ratio g_{jk} = ||W1_ad[k]*s_k|| / ||W1_ad[k]*s_jk||
            w_k_3d = W1_ad[k_ch].reshape(3, 15)
            n_base = np.linalg.norm(w_k_3d * s_ch[k_ch][:, None])
            n_loc  = np.linalg.norm(w_k_3d * s_jk[k_ch][:, None])
            g_jk[k_ch] = n_base / max(n_loc, 1e-8)

        Lb_j = np.einsum("kpcn,kc,cd->kpdn", L_ad, s_jk, A).reshape(480, 3 * n_img)
        Ln_j = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vn_jk)).reshape(480, 3 * n_img)
        Lnl_j = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vnl_jk)).reshape(480, 3 * n_img)

        Cz_cc_j = Lb_j @ C_bb_big @ Lb_j.T + Ln_j @ Ln_j.T + Lnl_j @ C_nl_big @ Lnl_j.T
        Cz_tc_j = L_true_Cpb @ Lb_j.T
        sig_c_j = np.sqrt(np.diag(Cz_cc_j))
        d_mu_z1_ch = np.einsum("kc,kc->k", W1_ad_dc, (s_jk - s_ch) * mu_xu[None, :] + (d_jk - d_ch))
        mu_z1_c_j = np.repeat(mu_z1_ch + d_mu_z1_ch, 15)

        mu_a1_c_j, _ = relu_moments_1d(mu_z1_c_j, np.diag(Cz_cc_j))
        Ca_cc_j = relu_cov_exact(mu_z1_c_j, sig_c_j, mu_z1_c_j, sig_c_j, Cz_cc_j / np.outer(sig_c_j, sig_c_j), n_quad=8)
        Ca_tc_j = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_c_j, sig_c_j, Cz_tc_j / np.outer(sig_z1_t, sig_c_j), n_quad=8)

        # Physically consistent trust-region prior: W2_prior[j, k, :] = g_jk[k] * W2[j, k, :]!
        w2_prior_j = W2[j] * np.repeat(g_jk, 15)
        w2_j = np.linalg.solve(Ca_cc_j + lam_c2 * np.eye(480), Ca_tc_j.T @ W2[j] + lam_c2 * w2_prior_j)
        W2_mmse[j] = w2_j
        b2_mmse[j] = mu_z2_t[j] - w2_j @ mu_a1_c_j
        v_j = float(w2_j @ Ca_cc_j @ w2_j)
        v_z2_mmse[j] = v_j
        corr_z2[j] = float(W2[j] @ Ca_tc_j @ w2_j) / np.sqrt(v_z2_t[j] * v_j)

        sc_j = np.sqrt(v_z2_t[j] / v_j)
        W2_vm[j] = w2_j * sc_j
        b2_vm[j] = mu_z2_t[j] - W2_vm[j] @ mu_a1_c_j

    mu_a2_mmse, _ = relu_moments_1d(mu_z2_t, v_z2_mmse)
    b3_mmse = c3_b + W3_dc @ (mu_a2_t - mu_a2_mmse)
    return W1_ad, b1_ad, W2_mmse, b2_mmse, b3_mmse, W2_vm, b2_vm, corr_z2, v_z2_mmse

W1_0, b1_0, W2_0_m, b2_0_m, b3_0_m, W2_0_vm, b2_0_vm, corr_0, vz2_0 = build_act2_pipeline(sharp_wt=0.0)
save_cand("/work/cand_act2_fixed_mmse.npz", W1_0, b1_0, W2_0_m, b2_0_m, b3_96=b3_0_m)
save_cand("/work/cand_act2_fixed_vm.npz",   W1_0, b1_0, W2_0_vm, b2_0_vm)

# Step 3: Build 3-layer act3 on top of cand_act2_fixed_vm!
# For each conv3 ch m and conv2 ch j:
#   conv2 ch j already corrected for s_j (on P(z2[j]>0|u)); inside conv3 ch m, joint active region has s_mj!
#   Scale W3[m, j, :, :] by g_mj = mean(s_j / s_mj) (weighted by RGB energy of conv2 ch j)
s_c2 = np.array([gamma_lin_weighted(w2_skew_list[j])[0] for j in range(64)])  # (64, 3)
W3_act3 = c3_w.copy()
for m in range(96):
    for j in range(64):
        w_joint23 = [w2_skew_list[j][c] * w3_skew_list[m][c] for c in range(3)]
        s_mj, _, _, _ = gamma_lin_weighted(w_joint23)
        g_mj = float(np.mean(s_c2[j] / s_mj))
        W3_act3[m, j, :, :] *= g_mj
# Note: on conv3 ch m's active region, scaled W3_act3[m, j] * a2_cam[j] ≈ W3[m, j] * a2_true[j],
# so b3 stays at c3_b (exact on active region)!
save_cand("/work/cand_act3_vm.npz", W1_0, b1_0, W2_0_vm, b2_0_vm, W3_576=W3_act3.reshape(96, 576), b3_96=c3_b)

# Step 4: GSM 15% sharp-edge prior + fixed-prior act2 + VM
W1_g, b1_g, _, _, _, W2_g_vm, b2_g_vm, corr_g, _ = build_act2_pipeline(sharp_wt=0.15)
save_cand("/work/cand_gsm_act2_vm.npz", W1_g, b1_g, W2_g_vm, b2_g_vm)

print(f"Built 4 new candidates in {time.time() - t0:.1f}s!")
print(f"  cand_act2_fixed_mmse: ||W1||={np.linalg.norm(W1_0):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_0_m-W2)/np.linalg.norm(W2):.4f}, c2_corr={corr_0.mean():.4f}")
print(f"  cand_act2_fixed_vm  : ||W1||={np.linalg.norm(W1_0):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_0_vm-W2)/np.linalg.norm(W2):.4f}")
print(f"  cand_act3_vm        : ||dW3||/||W3||={np.linalg.norm(W3_act3-c3_w)/np.linalg.norm(c3_w):.4f}")
print(f"  cand_gsm_act2_vm    : ||W1||={np.linalg.norm(W1_g):.2f}, ||dW2||/||W2||={np.linalg.norm(W2_g_vm-W2)/np.linalg.norm(W2):.4f}, c2_corr={corr_g.mean():.4f}")

# Check W2_0_m norm ratio vs old Cand 7 on dark/bright conv2 channels!
c7_old = np.load("/work/cand_dc_act2_c2mmse_b3.npz")["conv2_w"].reshape(64, 480)
c6_old = np.load("/work/cand_dc_act_c2mmse_b3.npz")["conv2_w"].reshape(64, 480)
print("\nFixed-prior act2 vs old act2 (norm ratio relative to act1 W2_mmse):")
for j in [30, 38, 34, 18, 32, 4, 54]:
    print(f"  c2 ch {j:2d} (rho={np.round(rho2_ubar[:,j],2)}): old={np.linalg.norm(c7_old[j])/np.linalg.norm(c6_old[j]):.4f} "
          f"-> fixed={np.linalg.norm(W2_0_m[j])/np.linalg.norm(c6_old[j]):.4f} (vm={np.linalg.norm(W2_0_vm[j])/np.linalg.norm(c6_old[j]):.4f})")
print("Top conv3 act3 norm ratios:")
for m in [77, 67, 16, 87, 90, 55, 4]:
    print(f"  c3 ch {m:2d} (rho={np.round(rho3_ubar[:,m],2)}): ||W3_act3[m]||/||W3[m]|| = {np.linalg.norm(W3_act3[m])/np.linalg.norm(c3_w[m]):.4f}")

# --- 4. Build richer, realistic, multi-scale 16-image diagnostic suite (for EXECUTE only!) ---
rng = np.random.default_rng(777)
N = 64
yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
dy = np.minimum(yy, N - yy); dx = np.minimum(xx, N - xx)
sqrt_S0 = np.sqrt(np.maximum(np.real(np.fft.fft2(np.exp(-((np.hypot(dy, dx)/L0)**p0)))), 0.0))
sqrt_S1 = np.sqrt(np.maximum(np.real(np.fft.fft2(np.exp(-((np.hypot(dy, dx)/4.0)**0.85)))), 0.0))
L_rgb0 = np.linalg.cholesky(Sigma0)

def apply_exact_camera(p_img, rng_cam):
    b = np.empty_like(p_img)
    for c in range(3):
        tmp = np.pad(p_img[c], ((5, 5), (0, 0)), mode="reflect")
        bh = sum(cam_blur[i] * tmp[i:i+64, :] for i in range(11))
        tmp2 = np.pad(bh, ((0, 0), (5, 5)), mode="reflect")
        b[c] = sum(cam_blur[i] * tmp2[:, i:i+64] for i in range(11))
    u = 0.5 + np.einsum("ab,bhw->ahw", A, b - 0.5)
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(cam_noise[0]**2 + (cam_noise[1]**2) * u), 0.0, 1.0)
    return 0.5 * ((2.0 * v) ** cam_gamma[:, None, None])

def make_pet_scene(bg_col, fg_col, ear_col=None, eye_col=None, spots=0, fur_tex=0.06, sharp_edge=True, dark_mask=False):
    # Background with natural 1/f texture
    z = rng.standard_normal((3, N, N))
    bg = np.array(bg_col)[:, None, None] + 0.14 * np.einsum("ab,bhw->ahw", L_rgb0, np.real(np.fft.ifft2(np.fft.fft2(z)*sqrt_S0)))
    # Foreground pet head + body (ellipse + triangles for ears + eyes + nose + fine fur texture)
    cy, cx = 34 + rng.integers(-4, 5), 32 + rng.integers(-4, 5)
    ry, rx = 18 + rng.integers(-3, 4), 16 + rng.integers(-3, 4)
    r_ell = ((yy - cy)/ry)**2 + ((xx - cx)/rx)**2
    fg_mask = (1.0 / (1.0 + np.exp(6.0*(r_ell - 1.0)))) if sharp_edge else np.exp(-0.8*r_ell)
    # Add two ears
    for sgn in [-1, 1]:
        ey, ex = cy - int(0.85*ry), cx + sgn * int(0.65*rx)
        r_ear = ((yy - ey)/8.0)**2 + ((xx - ex)/5.5)**2
        ear_m = 1.0 / (1.0 + np.exp(6.0*(r_ear - 1.0)))
        fg_mask = np.maximum(fg_mask, ear_m)
    # Fine oriented fur texture inside foreground
    zf = rng.standard_normal((3, N, N))
    fur = fur_tex * np.einsum("ab,bhw->ahw", L_rgb0, np.real(np.fft.ifft2(np.fft.fft2(zf)*sqrt_S1)))
    fg = np.array(fg_col)[:, None, None] + fur
    img = bg * (1.0 - fg_mask[None]) + fg * fg_mask[None]
    # Optional dark mask (Pug/Siamese/Boxer face)
    if dark_mask:
        r_m = ((yy - (cy+3))/9.0)**2 + ((xx - cx)/10.0)**2
        mm = 1.0 / (1.0 + np.exp(4.0*(r_m - 1.0)))
        ec = np.array(ear_col if ear_col is not None else [0.15, 0.12, 0.10])
        img = img * (1.0 - 0.8*mm[None]) + ec[:, None, None] * (0.8*mm[None])
    # Optional spots/patches (Saint Bernard / Basset / Boxer)
    for _ in range(spots):
        sy, sx = cy + rng.integers(-12, 13), cx + rng.integers(-12, 13)
        sr = rng.uniform(4.0, 9.0)
        sm = 1.0 / (1.0 + np.exp(5.0*(((yy-sy)**2+(xx-sx)**2)/(sr**2) - 1.0)))
        scol = np.array(ear_col if ear_col is not None else [0.25, 0.18, 0.12])
        img = img * (1.0 - sm[None]*fg_mask[None]) + scol[:, None, None] * (sm[None]*fg_mask[None])
    # Crisp eyes & nose
    ecol = np.array(eye_col if eye_col is not None else [0.06, 0.05, 0.05])
    for sgn in [-1, 1]:
        em = np.exp(-0.5*(((yy - (cy-3))**2 + (xx - (cx + sgn*6))**2) / (2.0**2)))
        img = img * (1.0 - 0.9*em[None]) + ecol[:, None, None] * (0.9*em[None])
    nm = np.exp(-0.5*(((yy - (cy+4))**2 + (xx - cx)**2) / (2.5**2)))
    img = img * (1.0 - 0.85*nm[None]) + np.array([0.08, 0.06, 0.06])[:, None, None] * (0.85*nm[None])
    return np.clip(img, 0.0, 1.0)

scenes = [
    ("0:Abyssinian-like", make_pet_scene([0.45,0.50,0.38], [0.65,0.40,0.22], [0.35,0.20,0.10], [0.60,0.70,0.20], fur_tex=0.09)),
    ("1:Basset-like",     make_pet_scene([0.38,0.48,0.30], [0.85,0.82,0.78], [0.48,0.28,0.14], spots=4, fur_tex=0.06)),
    ("2:Bombay-like",     make_pet_scene([0.55,0.50,0.45], [0.10,0.10,0.11], eye_col=[0.85,0.68,0.15], fur_tex=0.04)),
    ("3:Bombay-darkbg",   make_pet_scene([0.22,0.20,0.18], [0.08,0.08,0.09], eye_col=[0.80,0.70,0.18], fur_tex=0.03)),
    ("4:Boxer-like",      make_pet_scene([0.42,0.52,0.35], [0.68,0.44,0.24], [0.18,0.14,0.12], spots=1, dark_mask=True, fur_tex=0.05)),
    ("5:BritShort-like",  make_pet_scene([0.62,0.60,0.58], [0.42,0.44,0.48], eye_col=[0.85,0.55,0.12], fur_tex=0.05)),
    ("6:Keeshond-like",   make_pet_scene([0.35,0.45,0.28], [0.55,0.54,0.52], [0.16,0.15,0.14], spots=3, dark_mask=True, fur_tex=0.12)),
    ("7:Persian-like",    make_pet_scene([0.35,0.30,0.28], [0.88,0.84,0.80], eye_col=[0.30,0.55,0.75], fur_tex=0.08, sharp_edge=False)),
    ("8:Pug-like",        make_pet_scene([0.52,0.48,0.42], [0.76,0.66,0.50], [0.14,0.12,0.10], dark_mask=True, fur_tex=0.04)),
    ("9:StBernard-like",  make_pet_scene([0.70,0.75,0.80], [0.88,0.86,0.84], [0.46,0.25,0.14], spots=5, fur_tex=0.08)),
    ("10:Samoyed-like",   make_pet_scene([0.32,0.48,0.26], [0.92,0.91,0.90], fur_tex=0.07)),
    ("11:Samoyed-snow",   make_pet_scene([0.80,0.83,0.88], [0.93,0.92,0.90], fur_tex=0.06)),
    ("12:Siamese-like",   make_pet_scene([0.48,0.44,0.40], [0.84,0.78,0.68], [0.20,0.15,0.12], eye_col=[0.25,0.60,0.90], dark_mask=True, fur_tex=0.04)),
    ("13:Sphynx-like",    make_pet_scene([0.38,0.36,0.35], [0.76,0.64,0.60], [0.58,0.48,0.46], eye_col=[0.45,0.72,0.35], fur_tex=0.03)),
    ("14:HighFreqStripes",make_pet_scene([0.50,0.48,0.44], [0.62,0.46,0.30], [0.18,0.14,0.10], spots=6, fur_tex=0.14)),
    ("15:HighContrast",   make_pet_scene([0.15,0.22,0.14], [0.86,0.82,0.74], [0.12,0.10,0.10], spots=4, fur_tex=0.10)),
]

clean16 = [s[1] for s in scenes]
cam16 = [apply_exact_camera(p, rng) for p in clean16]
x_clean16 = np.stack([(p - 0.5) / 0.25 for p in clean16], axis=0).astype(np.float64)
x_cam16   = np.stack([(y - 0.5) / 0.25 for y in cam16],   axis=0).astype(np.float64)
np.save("/work/diag16_clean.npy", x_clean16)
np.save("/work/diag16_cam.npy",   x_cam16)
print(f"\nSaved 16-image pet-like diagnostic suite: clean {x_clean16.shape}, cam {x_cam16.shape}")
print("Clean16 RGB mean:", np.round(np.mean(clean16, axis=(0,2,3)), 4),
      "std:", np.round(np.std(clean16, axis=(0,2,3)), 4))
