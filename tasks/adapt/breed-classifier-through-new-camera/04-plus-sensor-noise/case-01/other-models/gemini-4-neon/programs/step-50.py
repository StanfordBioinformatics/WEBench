# WHY: Check rho1 under P0 vs Balanced (65% P0 + 35% P1) vs P1 for low-DC edge channels, and build 4 clean ablation candidates on top of our winning bal35+noW2 design (purely from W and camera equations).
import numpy as np
from scipy.stats import norm

net_keys = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
]
cam_mix = W["cam_mix"]; cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]; cam_blur = W["cam_blur"]; cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
W1 = c1_w.reshape(32, 45); W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix; row_sums = A.sum(axis=1)

mu_xp = np.linalg.lstsq(np.column_stack([np.ones(32), -W_dc]), c1_b, rcond=None)[0][1:]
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
R_nl_b0 = (R_bb_b0 / r_bb0_0)**2

# === 1. COMPARE rho1 UNDER P0 vs BALANCED (65%P0+35%P1) vs P1 ===
w_bal = 0.35
C_pp35_0 = np.kron(Sigma0, R_pp35_0)
C_pp35_1 = np.kron(Sigma1, R_pp35_1)
C_pp35_bal = (1-w_bal)*C_pp35_0 + w_bal*C_pp35_1

mean15 = np.ones((1, 15)) / 15.0
def get_rho1(C_pp35, Sigma_a, R_pb_a, R_bb_a, C_pp35_b=None, Sigma_b=None, R_pb_b=None, R_bb_b=None, w=0.0):
    sig_z = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
    v_u = (1-w)*float((mean15 @ R_bb_a @ mean15.T).item()) * np.diag(A @ Sigma_a @ A.T)
    c_uz = (1-w)*(np.kron(A @ Sigma_a, mean15 @ R_pb_a.T) @ W1.T)
    if w > 0:
        v_u += w * float((mean15 @ R_bb_b @ mean15.T).item()) * np.diag(A @ Sigma_b @ A.T)
        c_uz += w * (np.kron(A @ Sigma_b, mean15 @ R_pb_b.T) @ W1.T)
    return c_uz / np.outer(np.sqrt(v_u), sig_z), sig_z

rho1_p0, sig1_p0 = get_rho1(C_pp35_0, Sigma0, R_pb35_0, R_bb35_0)
rho1_bal, sig1_bal = get_rho1(C_pp35_bal, Sigma0, R_pb35_0, R_bb35_0, C_pp35_1, Sigma1, R_pb35_1, R_bb35_1, w=w_bal)
rho1_p1, sig1_p1 = get_rho1(C_pp35_1, Sigma1, R_pb35_1, R_bb35_1)

dc_frac = np.array([np.sum(np.broadcast_to(c1_w[i].mean(axis=(1,2), keepdims=True), (3,3,5))**2)/np.sum(c1_w[i]**2) for i in range(32)])
print("=== 1. COMPARISON OF rho1(B) UNDER P0 vs BALANCED(35%P1) vs P1 ===")
for ch in [28, 21, 6, 30, 0, 19, 22, 24, 13, 29, 25, 26]:
    print(f"  ch {ch:2d} (DC={dc_frac[ch]:.2f}): rho_P0={rho1_p0[2,ch]:+.3f} -> rho_bal={rho1_bal[2,ch]:+.3f} -> rho_P1={rho1_p1[2,ch]:+.3f} "
          f"| sig_bal/sig_p0={sig1_bal[ch]/sig1_p0[ch]:.2f}")

# === 2. BUILD EXACT NOISY-GAMMA TABLES ===
mu_xu = A @ mu_xp
Sigma_u = r_bb0_0 * (A @ Sigma0 @ A.T)
std_xu = np.sqrt(np.diag(Sigma_u))
Corr_u = np.diag(1/std_xu) @ Sigma_u @ np.diag(1/std_xu)

gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
pu_base, xu_grids, Ey_u_arr, Var_y_u_arr, loc_s_arr = [], [], [], [], []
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
    loc_s_arr.append(cam_gamma[c] * (2.0 * ug)**(cam_gamma[c] - 1.0))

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

# True P0 conv1 & conv2 moments
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_p0 = mu_z1_ch / sig1_p0
alpha1_bal = mu_z1_ch / sig1_bal
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t0 = L_true @ np.kron(Sigma0, R_pp_b0) @ L_true.T
sig_z1_t0 = np.sqrt(np.diag(Cov_z1_t0))
mu_a1_t0, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t0))
Ca1_tt0 = relu_cov_exact(mu_z1_t, sig_z1_t0, mu_z1_t, sig_z1_t0, Cov_z1_t0 / np.outer(sig_z1_t0, sig_z1_t0), n_quad=12)
mu_z2_t0 = W2 @ mu_a1_t0 + c2_b
sig_z2_t0 = np.sqrt(np.einsum("ij,jk,ik->i", W2, Ca1_tt0, W2))
alpha2 = mu_z2_t0 / sig_z2_t0

# Stein's lemma conv2 brightness correlation (using balanced prior for rho2 too!)
w_mean_img = np.ones((1, n_img)) / n_img
var_ubar_b = float((w_mean_img @ R_bb_b0 @ w_mean_img.T).item())
std_ubar_b = np.sqrt(var_ubar_b * np.diag(A @ Sigma0 @ A.T))
Cov_ubar_a1 = (np.kron(A @ Sigma0, w_mean_img @ R_pb_b0.T) @ L_true.T) * norm.cdf(mu_z1_t / sig_z1_t0)[None, :]
rho2_ubar = (Cov_ubar_a1 @ W2.T) / np.outer(std_ubar_b, sig_z2_t0)
w2_skew_list = [skew_weights(rho2_ubar[:, j], alpha2[j]) for j in range(64)]

def build_bal_c1(rho_use, alpha_use, w_act=1.0, w_mix=0.35):
    s_g, d_g, vn_g, vnl_g = gamma_lin_weighted([np.ones(600)]*3)
    W1_o = np.zeros_like(W1); b1_o = np.zeros_like(c1_b)
    s_all = np.zeros((32, 3)); d_all = np.zeros((32, 3)); vn_all = np.zeros((32, 3)); vnl_all = np.zeros((32, 3))
    w1_sks = []
    for ch in range(32):
        w_sk = skew_weights(rho_use[:, ch], alpha_use[ch]) if w_act > 0 else [np.ones(600)]*3
        w1_sks.append(w_sk)
        sf_a, df_a, vn_a, vnl_a = gamma_lin_weighted(w_sk)
        sf = (1-w_act)*s_g + w_act*sf_a
        df = (1-w_act)*d_g + w_act*df_a
        vn = (1-w_act)*vn_g + w_act*vn_a
        vnl = (1-w_act)*vnl_g + w_act*vnl_a
        s_all[ch] = sf; d_all[ch] = df; vn_all[ch] = vn; vnl_all[ch] = vnl
        Bk = np.diag(sf) @ A
        Cpy_0 = np.kron(Sigma0 @ Bk.T, R_pb35_0)
        Cyy_0 = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35_0) + np.kron(np.diag(vn), np.eye(15))
        Cpy_1 = np.kron(Sigma1 @ Bk.T, R_pb35_1)
        Cyy_1 = np.kron(Bk @ Sigma1 @ Bk.T, R_bb35_1) + np.kron(np.diag(vn), np.eye(15))
        wk = solve_wiener_dc_constrained((1-w_mix)*Cyy_0 + w_mix*Cyy_1, (1-w_mix)*Cpy_0 + w_mix*Cpy_1, W1[ch], Bk)
        W1_o[ch] = wk
        b1_o[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf * mu_xu + df, 15)
    # Exact conv2_b bias correction on P0
    L_c = build_L(W1_o).reshape(32, 15, 3, n_img)
    Lb = np.einsum("kpcn,kc,cd->kpdn", L_c, s_all, A).reshape(480, 3 * n_img)
    Ln = np.einsum("kpcn,kc->kpcn", L_c, np.sqrt(vn_all)).reshape(480, 3 * n_img)
    Lnl = np.einsum("kpcn,kc->kpcn", L_c, np.sqrt(vnl_all)).reshape(480, 3 * n_img)
    Cz_cc = Lb @ np.kron(Sigma0, R_bb_b0) @ Lb.T + Ln @ Ln.T + Lnl @ np.kron(Corr_u**2, R_nl_b0) @ Lnl.T
    mu_a1_c, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_cc))
    b2_bc = c2_b + W2 @ (mu_a1_t0 - mu_a1_c)
    return W1_o, b1_o, b2_bc, s_all, d_all, w1_sks

# Build 4 SUPER CLEAN ablation candidates on top of B (bal35 + noW2):
# 1) E: Global gamma (w_act=0.0) + bal35 + conv2_b only (isolates whether act1 helps or hurts bal35 on diag16!)
W1_E, b1_E, b2_E, _, _, _ = build_bal_c1(rho1_bal, alpha1_bal, w_act=0.0, w_mix=0.35)
save_cand("/work/cand_bal35_glob_b2.npz", W1_E, b1_E, b2_64=b2_E)

# 2) F: Balanced-prior rho1_bal act1 (w_act=1.0) + bal35 + conv2_b only (fixes low-DC edge over-extrapolation!)
W1_F, b1_F, b2_F, s_F, d_F, w1_sk_F = build_bal_c1(rho1_bal, alpha1_bal, w_act=1.0, w_mix=0.35)
save_cand("/work/cand_bal35_act1bal_b2.npz", W1_F, b1_F, b2_64=b2_F)

# 3) G: Pure diagonal act2 scaling in conv2 (NO cross-channel mixing!! W2[j,k] *= g_jk!) on top of F!
W2_G = c2_w.copy()
for j in range(64):
    for k_ch in range(32):
        w_joint = [w1_sk_F[k_ch][c] * w2_skew_list[j][c] for c in range(3)]
        s_jk, _, _, _ = gamma_lin_weighted(w_joint)
        wk3 = W1_F[k_ch].reshape(3, 15)
        g_jk = np.linalg.norm(wk3 * s_F[k_ch][:, None]) / max(np.linalg.norm(wk3 * s_jk[:, None]), 1e-8)
        W2_G[j, k_ch, :, :] *= g_jk
# Note: on conv2 ch j's active region, scaled W2_G[j,k]*a1_cam ≈ W2[j,k]*a1_true, so b2 stays at b2_F!
save_cand("/work/cand_bal35_act1bal_diag2.npz", W1_F, b1_F, W2_480=W2_G.reshape(64, 480), b2_64=b2_F)

# 4) H: Balanced-prior rho1_bal act1 + bal35 + NO conv2_b modification at all (c2_b unmodified — tests b2 effect!)
save_cand("/work/cand_bal35_act1bal_nob2.npz", W1_F, b1_F)

print("\n=== 2. SAVED 4 CLEAN ABLATION CANDIDATES ===")
print(f"  E (bal35_glob_b2)       : ||W1||={np.linalg.norm(W1_E):.2f}, ||db1||={np.linalg.norm(b1_E-c1_b):.3f}, ||db2||={np.linalg.norm(b2_E-c2_b):.4f}")
print(f"  F (bal35_act1bal_b2)    : ||W1||={np.linalg.norm(W1_F):.2f}, ||b1_F-b1_E||={np.linalg.norm(b1_F-b1_E):.3f}, ||db2||={np.linalg.norm(b2_F-c2_b):.4f}")
print(f"  G (bal35_act1bal_diag2) : ||dW2||/||W2||={np.linalg.norm(W2_G-c2_w)/np.linalg.norm(c2_w):.4f} (PURE diagonal, zero cross-ch mixing!)")
print(f"  H (bal35_act1bal_nob2)  : ||db2||=0.0000")
print("Check ch 28, 19, 21, 22, 24 bias shift (F - E) vs old (B - E):")
c_B = np.load("/work/cand_bal_act1_b2.npz")
for ch in [28, 19, 21, 6, 22, 24, 13, 25]:
    print(f"  ch {ch:2d} (DC={dc_frac[ch]:.2f}): old(B-E)={c_B['conv1_b'][ch]-b1_E[ch]:+.3f} -> new(F-E)={b1_F[ch]-b1_E[ch]:+.3f}")
