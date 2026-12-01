# WHY: Diagnose b2_F (variance mismatch + 2D nonlinear ReLU mean shift), compute exact balanced-prior rho2_bal/rho3_bal and exact covariance-weighted diagonal act2/act3 scalings, and build 3 clean analytical candidates (I, J, K) purely from W and camera equations.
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
cam_mix = W["cam_mix"]; cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]; cam_blur = W["cam_blur"]; cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
c3_w = W["conv3_w"]; c3_b = W["conv3_b"]
W1 = c1_w.reshape(32, 45); W2 = c2_w.reshape(64, 480); W3 = c3_w.reshape(96, 576)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix; row_sums = A.sum(axis=1)

# --- 1. Folded-BN prior P0 & sharp-colorful foreground P1 (fixed w_bal=0.35) ---
mu_xp = np.linalg.lstsq(np.column_stack([np.ones(32), -W_dc]), c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

R_rgb1 = np.array([[1.0, 0.70, 0.55], [0.70, 1.0, 0.75], [0.55, 0.75, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
L1, p1 = 5.0, 0.90
w_bal = 0.35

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

def make_tabs(r_fn, ml):
    lags = np.arange(-ml, ml+1)
    r_pp = np.array([[r_fn(dy, dx) for dx in lags] for dy in lags])
    r_pb = np.array([[np.sum(K2d_tap * r_fn(dy-offs[:,None], dx-offs[None,:])) for dx in lags] for dy in lags])
    r_bb = np.array([[np.sum(K2_conv * r_fn(dy-offs2[:,None], dx-offs2[None,:])) for dx in lags] for dy in lags])
    return r_pp, r_pb, r_bb

ML = 28
r_pp0, r_pb0, r_bb0 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0)), ML)
r_pp1, r_pb1, r_bb1 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L1)**p1)), ML)
r_bb0_0 = r_bb0[ML, ML]

def sp_from_tab(pts, tab):
    return np.array([[tab[y1-y2+ML, x1-x2+ML] for (y2,x2) in pts] for (y1,x1) in pts])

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

# --- 2. Balanced-prior rho1, rho2, rho3 ---
C_pp35_0 = np.kron(Sigma0, R_pp35_0); C_pp35_1 = np.kron(Sigma1, R_pp35_1)
C_pp35_bal = (1-w_bal)*C_pp35_0 + w_bal*C_pp35_1
C_pp_bal_b = (1-w_bal)*np.kron(Sigma0, R_pp_b0) + w_bal*np.kron(Sigma1, R_pp_b1)
C_uu35_bal = (1-w_bal)*np.kron(A@Sigma0@A.T, R_bb35_0) + w_bal*np.kron(A@Sigma1@A.T, R_bb35_1)

mean15 = np.ones((1, 15)) / 15.0
sig1_bal = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35_bal, W1))
v_u15_bal = ((1-w_bal)*float((mean15@R_bb35_0@mean15.T).item())*np.diag(A@Sigma0@A.T)
             + w_bal*float((mean15@R_bb35_1@mean15.T).item())*np.diag(A@Sigma1@A.T))
c_u15_z1 = ((1-w_bal)*(np.kron(A@Sigma0, mean15@R_pb35_0.T)@W1.T)
            + w_bal*(np.kron(A@Sigma1, mean15@R_pb35_1.T)@W1.T))
rho1_bal = c_u15_z1 / np.outer(np.sqrt(v_u15_bal), sig1_bal)
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_bal = mu_z1_ch / sig1_bal

# Build conv1 (W1_F, b1_F)
w1_sk = [skew_weights(rho1_bal[:, ch], alpha1_bal[ch]) for ch in range(32)]
W1_F = np.zeros_like(W1); b1_F = np.zeros_like(c1_b)
s_F = np.zeros((32, 3)); d_F = np.zeros((32, 3)); vn_F = np.zeros((32, 3)); vnl_F = np.zeros((32, 3))
for ch in range(32):
    sf, df, vn, vnl = gamma_lin_weighted(w1_sk[ch])
    s_F[ch] = sf; d_F[ch] = df; vn_F[ch] = vn; vnl_F[ch] = vnl
    Bk = np.diag(sf) @ A
    Cpy_k = (1-w_bal)*np.kron(Sigma0@Bk.T, R_pb35_0) + w_bal*np.kron(Sigma1@Bk.T, R_pb35_1)
    Cyy_k = (1-w_bal)*np.kron(Bk@Sigma0@Bk.T, R_bb35_0) + w_bal*np.kron(Bk@Sigma1@Bk.T, R_bb35_1) + np.kron(np.diag(vn), np.eye(15))
    wk = solve_wiener_dc_constrained(Cyy_k, Cpy_k, W1[ch], Bk)
    W1_F[ch] = wk
    b1_F[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf * mu_xu + df, 15)

# === DIAGNOSTIC: WHY DID b2_F HURT F vs H?! ===
print("=== 1. DIAGNOSE W1_F VARIANCE RATIO ON P0 vs BALANCED vs P1 ===")
mu_z1_t = np.repeat(mu_z1_ch, 15)
for pname, Cpp_e, Sig_e, Rbb_e in [("P0:Smooth", C_pp35_0, Sigma0, R_bb35_0),
                                    ("Balanced", C_pp35_bal, None, None),
                                    ("P1:SharpCol", C_pp35_1, Sigma1, R_bb35_1)]:
    vt = np.einsum("ij,jk,ik->i", W1, Cpp_e, W1)
    ve = np.zeros(32)
    for ch in range(32):
        Bk = np.diag(s_F[ch]) @ A
        if Sig_e is not None:
            Cyy_e = np.kron(Bk@Sig_e@Bk.T, Rbb_e) + np.kron(np.diag(vn_F[ch]), np.eye(15))
        else:
            Cyy_e = (1-w_bal)*np.kron(Bk@Sigma0@Bk.T, R_bb35_0) + w_bal*np.kron(Bk@Sigma1@Bk.T, R_bb35_1) + np.kron(np.diag(vn_F[ch]), np.eye(15))
        ve[ch] = float(W1_F[ch] @ Cyy_e @ W1_F[ch])
    sr = np.sqrt(ve / vt)
    mu_t, _ = relu_moments_1d(mu_z1_ch, vt)
    mu_c, _ = relu_moments_1d(mu_z1_ch, ve)
    db2 = W2 @ np.repeat(mu_t - mu_c, 15)
    print(f"  {pname:12s}: std_rat mean={sr.mean():.4f} [{sr.min():.3f}, {sr.max():.3f}], "
          f"mean(mu_t-mu_c)={np.mean(mu_t-mu_c):+.4f}, ||db2||={np.linalg.norm(db2):.4f}")

# Now compute balanced-prior rho2_bal and rho3_bal!
Cz1_t_bal = L_true @ C_pp_bal_b @ L_true.T
sig_z1_t_bal = np.sqrt(np.diag(Cz1_t_bal))
mu_a1_t_bal, _ = relu_moments_1d(mu_z1_t, np.diag(Cz1_t_bal))
Ca1_tt_bal = relu_cov_exact(mu_z1_t, sig_z1_t_bal, mu_z1_t, sig_z1_t_bal, Cz1_t_bal / np.outer(sig_z1_t_bal, sig_z1_t_bal), n_quad=10)
mu_z2_t_bal = W2 @ mu_a1_t_bal + c2_b
sig_z2_t_bal = np.sqrt(np.einsum("ij,jk,ik->i", W2, Ca1_tt_bal, W2))
alpha2_bal = mu_z2_t_bal / sig_z2_t_bal

w_mean_img = np.ones((1, n_img)) / n_img
v_u_img_bal = ((1-w_bal)*float((w_mean_img@R_bb_b0@w_mean_img.T).item())*np.diag(A@Sigma0@A.T)
               + w_bal*float((w_mean_img@R_bb_b1@w_mean_img.T).item())*np.diag(A@Sigma1@A.T))
Cov_u_z1_bal = ((1-w_bal)*(np.kron(A@Sigma0, w_mean_img@R_pb_b0.T)@L_true.T)
                + w_bal*(np.kron(A@Sigma1, w_mean_img@R_pb_b1.T)@L_true.T))
Cov_u_a1_bal = Cov_u_z1_bal * norm.cdf(mu_z1_t / sig_z1_t_bal)[None, :]
rho2_bal = np.clip((Cov_u_a1_bal @ W2.T) / np.outer(np.sqrt(v_u_img_bal), sig_z2_t_bal), -0.95, 0.95)
w2_sk = [skew_weights(rho2_bal[:, j], alpha2_bal[j]) for j in range(64)]

# Compute exact balanced-prior rho3_bal!
c3_pts = [(dy, dx) for dy in [-8, 0, 8] for dx in [-8, 0, 8]]
R_bb_c3_0 = sp_from_tab(c3_pts, r_bb0); R_bb_c3_1 = sp_from_tab(c3_pts, r_bb1)
v_u_c3_bal = (1-w_bal)*np.mean(R_bb_c3_0)*np.diag(A@Sigma0@A.T) + w_bal*np.mean(R_bb_c3_1)*np.diag(A@Sigma1@A.T)
Cov_u9_a2 = np.zeros((3, 64, 9))
for p_i, (dy_p, dx_p) in enumerate(c3_pts):
    acc = np.zeros((3, 64))
    for (dy_q, dx_q) in c3_pts:
        r0 = np.array([r_pb0[-(y+dy_p-dy_q)+ML, -(x+dx_p-dx_q)+ML] for (y, x) in img_pts])
        r1 = np.array([r_pb1[-(y+dy_p-dy_q)+ML, -(x+dx_p-dx_q)+ML] for (y, x) in img_pts])
        Cz1 = (1-w_bal)*(np.kron(A@Sigma0, r0[None, :])@L_true.T) + w_bal*(np.kron(A@Sigma1, r1[None, :])@L_true.T)
        acc += (Cz1 * norm.cdf(mu_z1_t / sig_z1_t_bal)[None, :]) @ W2.T * norm.cdf(alpha2_bal)[None, :]
    Cov_u9_a2[:, :, p_i] = acc / 9.0
Cov_u9_z3 = Cov_u9_a2.reshape(3, 576) @ W3.T
# Exact sig_z3_t_bal via unique lags:
unique_lags = sorted(set((y1-y2, x1-x2) for (y1,x1) in c3_pts for (y2,x2) in c3_pts))
lag_tt = {}
for (dy_s, dx_s) in unique_lags:
    if (dy_s, dx_s) == (0, 0):
        Ca_tt = Ca1_tt_bal
    else:
        Rp0 = np.array([[r_pp0[y1-(y2+dy_s)+ML, x1-(x2+dx_s)+ML] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        Rp1 = np.array([[r_pp1[y1-(y2+dy_s)+ML, x1-(x2+dx_s)+ML] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
        Cz_tt = L_true @ ((1-w_bal)*np.kron(Sigma0, Rp0) + w_bal*np.kron(Sigma1, Rp1)) @ L_true.T
        Ca_tt = relu_cov_exact(mu_z1_t, sig_z1_t_bal, mu_z1_t, sig_z1_t_bal, Cz_tt / np.outer(sig_z1_t_bal, sig_z1_t_bal), n_quad=8)
    lag_tt[(dy_s, dx_s)] = W2 @ Ca_tt @ W2.T
Cz2_tt = np.zeros((64, 9, 64, 9))
for i, (y1, x1) in enumerate(c3_pts):
    for j, (y2, x2) in enumerate(c3_pts):
        Cz2_tt[:, i, :, j] = lag_tt[(y1-y2, x1-x2)]
Cz2_tt = Cz2_tt.reshape(576, 576)
mu_z2_576 = np.repeat(mu_z2_t_bal, 9); sig2_t = np.sqrt(np.diag(Cz2_tt))
Ca2_tt = relu_cov_exact(mu_z2_576, sig2_t, mu_z2_576, sig2_t, Cz2_tt / np.outer(sig2_t, sig2_t), n_quad=10)
sig_z3_t_bal = np.sqrt(np.einsum("ij,jk,ik->i", W3, Ca2_tt, W3))
mu_a2_t_bal, _ = relu_moments_1d(mu_z2_t_bal, sig_z2_t_bal**2)
mu_z3_t_bal = c3_w.sum(axis=(2,3)) @ mu_a2_t_bal + c3_b
alpha3_bal = mu_z3_t_bal / sig_z3_t_bal
rho3_bal = np.clip(Cov_u9_z3 / np.outer(np.sqrt(v_u_c3_bal), sig_z3_t_bal), -0.95, 0.95)
w3_sk = [skew_weights(rho3_bal[:, m], alpha3_bal[m]) for m in range(96)]

# --- 3. Build EXACT covariance-weighted pure diagonal act2 (W2_I) and act3 (W3_J) ---
W2_I = c2_w.copy()
g_jk_mat = np.zeros((64, 32))
for j in range(64):
    for k_ch in range(32):
        w_joint = [w1_sk[k_ch][c] * w2_sk[j][c] for c in range(3)]
        s_jk, _, _, _ = gamma_lin_weighted(w_joint)
        # Exact covariance-weighted RMS ratio in x_u space:
        # sqrt( (w_k*s_k)^T C_uu (w_k*s_k) / (w_k*s_jk)^T C_uu (w_k*s_jk) )
        wk_sk  = (W1_F[k_ch].reshape(3, 15) * s_F[k_ch][:, None]).reshape(45)
        wk_sjk = (W1_F[k_ch].reshape(3, 15) * s_jk[:, None]).reshape(45)
        v_base = float(wk_sk @ C_uu35_bal @ wk_sk)
        v_loc  = float(wk_sjk @ C_uu35_bal @ wk_sjk)
        g_jk = np.sqrt(v_base / max(v_loc, 1e-12))
        g_jk_mat[j, k_ch] = g_jk
        W2_I[j, k_ch, :, :] *= g_jk

# Pure diagonal act3 on conv3_w:
# Each conv2 channel j already adapted to s_c2[j]; inside conv3 channel m, joint active region has s_mj!
s_c2 = np.array([gamma_lin_weighted(w2_sk[j])[0] for j in range(64)])
W3_J = c3_w.copy()
for m in range(96):
    for j in range(64):
        w_joint23 = [w2_sk[j][c] * w3_sk[m][c] for c in range(3)]
        s_mj, _, _, _ = gamma_lin_weighted(w_joint23)
        g_mj = float(np.mean(s_c2[j] / s_mj))
        W3_J[m, j, :, :] *= g_mj

# Also compute Candidate K: Cand J + exact balanced-prior + 2D nonlinear-gamma conv2_b bias correction!
# Compute exact 2D nonlinear-gamma ReLU mean shift for each conv1 channel ch (using its actual rho1_bal and s_F[ch], d_F[ch]):
nl_mean_shift = np.zeros(32)
gh2_x, gh2_w = np.polynomial.hermite.hermgauss(21)
gh2_z = np.sqrt(2.0) * gh2_x; gh2_p = gh2_w / np.sqrt(np.pi)
for ch in range(32):
    # Effective channel-averaged rho, s, d across R,G,B weighted by DC/channel energy of W1[ch]
    c_e = np.sum(c1_w[ch]**2, axis=(1, 2)); c_e /= np.sum(c_e)
    shifts_c = np.zeros(3)
    for c in range(3):
        rho_c = np.clip(rho1_bal[c, ch], -0.99, 0.99)
        b_c = np.sqrt(1.0 - rho_c**2)
        xu = xu_grids[c]; pu = pu_base[c]; Ey = Ey_u_arr[c]; ls = loc_s_arr[c]
        mx = np.sum(pu * xu); sx = np.sqrt(np.sum(pu * (xu - mx)**2))
        ts = (xu - mx) / sx
        zt0 = rho_c * ts[:, None] + b_c * gh2_z[None, :] + alpha1_bal[ch]
        xu_hat = (Ey - d_F[ch, c]) / s_F[ch, c]
        zt1 = rho_c * (xu_hat[:, None] - mx) / sx + b_c * (ls[:, None] / s_F[ch, c]) * gh2_z[None, :] + alpha1_bal[ch]
        mu0 = np.sum(pu[:, None] * gh2_p[None, :] * np.maximum(zt0, 0.0))
        mu1 = np.sum(pu[:, None] * gh2_p[None, :] * np.maximum(zt1, 0.0))
        shifts_c[c] = (mu1 - mu0) * sig1_bal[ch]
    nl_mean_shift[ch] = float(c_e @ shifts_c)

# Variance shift on balanced prior:
vt_bal = np.einsum("ij,jk,ik->i", W1, C_pp35_bal, W1)
ve_bal = np.zeros(32)
for ch in range(32):
    Bk = np.diag(s_F[ch]) @ A
    Cyy_e = (1-w_bal)*np.kron(Bk@Sigma0@Bk.T, R_bb35_0) + w_bal*np.kron(Bk@Sigma1@Bk.T, R_bb35_1) + np.kron(np.diag(vn_F[ch]), np.eye(15))
    ve_bal[ch] = float(W1_F[ch] @ Cyy_e @ W1_F[ch])
mu_t_bal, _ = relu_moments_1d(mu_z1_ch, vt_bal)
mu_c_bal, _ = relu_moments_1d(mu_z1_ch, ve_bal)
# Total shift of camera conv1 mean relative to clean: (mu_c_bal - mu_t_bal) + nl_mean_shift!
total_a1_shift = (mu_c_bal - mu_t_bal) + nl_mean_shift
b2_K = c2_b - W2_I.reshape(64, 480) @ np.repeat(total_a1_shift, 15)

save_cand("/work/cand_bal_diag2_nob2.npz",  W1_F, b1_F, W2_480=W2_I.reshape(64, 480))
save_cand("/work/cand_bal_diag23_nob2.npz", W1_F, b1_F, W2_480=W2_I.reshape(64, 480), W3_576=W3_J.reshape(96, 576))
save_cand("/work/cand_bal_diag23_nlb2.npz", W1_F, b1_F, W2_480=W2_I.reshape(64, 480), b2_64=b2_K, W3_576=W3_J.reshape(96, 576))

print(f"\n=== 2. BUILT 3 CLEAN FINAL-TIER CANDIDATES IN {time.time()-t0:.1f}s ===")
print(f"  I (bal_diag2_nob2)  : ||dW2||/||W2||={np.linalg.norm(W2_I-c2_w)/np.linalg.norm(c2_w):.4f}, ||db2||=0.0000")
print(f"  J (bal_diag23_nob2) : ||dW2||/||W2||={np.linalg.norm(W2_I-c2_w)/np.linalg.norm(c2_w):.4f}, ||dW3||/||W3||={np.linalg.norm(W3_J-c3_w)/np.linalg.norm(c3_w):.4f}, ||db2||=0.0000")
print(f"  K (bal_diag23_nlb2) : ||db2||={np.linalg.norm(b2_K-c2_b):.4f} (var_shift={np.linalg.norm(mu_c_bal-mu_t_bal):.4f}, nl_shift={np.linalg.norm(nl_mean_shift):.4f}, combined={np.linalg.norm(total_a1_shift):.4f})")
print(f"  Compare g_jk_exact vs Frobenius (G): max diff={np.max(np.abs(W2_I - np.load('/work/cand_bal35_act1bal_diag2.npz')['conv2_w'])):.4f}")
