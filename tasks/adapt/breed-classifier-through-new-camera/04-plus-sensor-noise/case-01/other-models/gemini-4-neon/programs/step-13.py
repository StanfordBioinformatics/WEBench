# WHY: Analytically evaluate (1) per-channel activation-region gamma linearization across P0..P3 and (2) conv2->ReLU->conv3 spatial correlation and variance/bias propagation, using weights and camera equations only.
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
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
row_sums = A.sum(axis=1)

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]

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
lags = np.arange(-12, 13)
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)

def gamma_lin_for_moments(mu_xu_vec, var_xu_vec):
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
        u_mean = np.clip(0.5 + 0.25 * mu_xu_vec[c], u_lo + 0.02, u_hi - 0.02)
        u_std = np.sqrt(max(var_xu_vec[c], 1e-4)) / 4.0
        m_t = (u_mean - u_lo) / (u_hi - u_lo)
        v_t = (u_std / (u_hi - u_lo)) ** 2
        common = max(m_t * (1.0 - m_t) / v_t - 1.0, 2.0)
        t = np.linspace(0.001, 0.999, 400)
        u_grid = u_lo + (u_hi - u_lo) * t
        pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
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

def make_prior(name, r_fn, Sigma_rgb, mu_x):
    r_pp = np.zeros((25, 25)); r_pb = np.zeros((25, 25)); r_bb = np.zeros((25, 25))
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            r_pp[iy, ix] = r_fn(dy, dx)
            r_pb[iy, ix] = np.sum(K2d_tap * r_fn(dy - offs[:, None], dx - offs[None, :]))
            r_bb[iy, ix] = np.sum(K2_conv * r_fn(dy - offs2[:, None], dx - offs2[None, :]))
    mu_xu = A @ mu_x
    Sigma_u = r_bb[12, 12] * (A @ Sigma_rgb @ A.T)
    s_f, d_f, vn, vnl = gamma_lin_for_moments(mu_xu, np.diag(Sigma_u))
    B_col = np.diag(s_f) @ A
    D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
    Corr_u = D_u_inv @ Sigma_u @ D_u_inv
    Sigma_nl_rgb = np.outer(np.sqrt(vnl), np.sqrt(vnl)) * (Corr_u**2)
    r_nl = (r_bb / r_bb[12, 12])**2
    mu_xy = s_f * mu_xu + d_f
    def covs(pts, s_use=None, vn_use=None, vnl_use=None, nm=1.0):
        n = len(pts)
        sf_ = s_f if s_use is None else s_use
        vn_ = vn if vn_use is None else vn_use
        vnl_ = vnl if vnl_use is None else vnl_use
        Bc = np.diag(sf_) @ A
        Snl = np.outer(np.sqrt(vnl_), np.sqrt(vnl_)) * (Corr_u**2)
        R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_nl = np.array([[r_nl[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        C_pp = np.kron(Sigma_rgb, R_pp)
        C_py = np.kron(Sigma_rgb @ Bc.T, R_pb)
        C_yy = (np.kron(Bc @ Sigma_rgb @ Bc.T, R_bb)
                + nm * np.kron(np.diag(vn_), np.eye(n))
                + np.kron(Snl, R_nl))
        return C_pp, C_py, C_yy
    C_pp35, C_py35, C_yy35 = covs(pts35)
    C_pp_b, C_py_b, C_yy_b = covs(img_pts)
    mu_z1_t = np.repeat(c1_b + W_dc @ mu_x, 15)
    Cov_z1_t = L_true @ C_pp_b @ L_true.T
    sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
    mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
    Cov_a1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
    v_z2_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t, W2)
    mu_z2_t = W2 @ mu_a1_t + c2_b
    return dict(name=name, r_pp=r_pp, r_pb=r_pb, r_bb=r_bb, Sigma_rgb=Sigma_rgb, Sigma_u=Sigma_u,
                mu_x=mu_x, mu_xu=mu_xu, mu_xy=mu_xy, s_f=s_f, d_f=d_f, B_col=B_col, covs=covs,
                C_pp35=C_pp35, C_py35=C_py35, C_yy35=C_yy35,
                C_pp_b=C_pp_b, C_py_b=C_py_b, C_yy_b=C_yy_b,
                mu_z1_t=mu_z1_t, sig_z1_t=sig_z1_t, mu_a1_t=mu_a1_t, Cov_a1_t=Cov_a1_t,
                v_z2_t=v_z2_t, mu_z2_t=mu_z2_t)

R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
P0 = make_prior("P0:Inferred", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0, mu_xp)
R_rgb1 = np.array([[1.0, 0.82, 0.72], [0.82, 1.0, 0.84], [0.72, 0.84, 1.0]])
P1 = make_prior("P1:SharpEdge", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/6.0)**0.90)), np.diag(s_rgb0)@R_rgb1@np.diag(s_rgb0), mu_xp)
P2 = make_prior("P2:DarkBreed", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0*0.7, np.array([-0.9, -1.0, -1.0]))
P3 = make_prior("P3:BrightBreed", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0*0.7, np.array([+0.9, +0.9, +0.85]))

# === 1. BUILD PER-CHANNEL ACTIVATION-REGION GAMMA W1 (with blend weight w_act in [0, 0.5, 1.0]) ===
r_pb_c = np.array([P0["r_pb"][-y+12, -x+12] for (y, x) in pts35])
C_u0_p35 = np.kron(A @ Sigma0, r_pb_c[None, :])
sig_z1 = np.sqrt(np.einsum("ij,jk,ik->i", W1, P0["C_pp35"], W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
cov_u0_z1 = C_u0_p35 @ W1.T  # (3, 32)
alpha_k = mu_z1_ch / sig_z1
lam_k = norm.pdf(alpha_k) / norm.cdf(alpha_k)
delta_k = lam_k * (lam_k + alpha_k)

def build_per_ch_w1(w_act=1.0, nm=1.0):
    W1_out = np.zeros_like(W1)
    b1_out = np.zeros_like(c1_b)
    for ch in range(32):
        # Exact conditional mean and variance of x_u given z_ch > 0:
        d_mu = w_act * (cov_u0_z1[:, ch] / sig_z1[ch]) * lam_k[ch]
        var_red = w_act * delta_k[ch] * (cov_u0_z1[:, ch]**2) / (sig_z1[ch]**2)
        var_u_k = np.maximum(np.diag(P0["Sigma_u"]) - var_red, 0.05)
        sf_k, df_k, vn_k, vnl_k = gamma_lin_for_moments(P0["mu_xu"] + d_mu, var_u_k)
        _, Cpy_k, Cyy_k = P0["covs"](pts35, s_use=sf_k, vn_use=vn_k, vnl_use=vnl_k, nm=nm)
        wk = np.linalg.solve(Cyy_k, Cpy_k.T @ W1[ch])
        W1_out[ch] = wk
        # Bias: on active region, x_y ≈ sf_k * x_u + df_k => at x_p = mu_xp, x_y_lin = sf_k*mu_xu + df_k
        xy_lin_at_mu = sf_k * P0["mu_xu"] + df_k
        b1_out[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(xy_lin_at_mu, 15)
    return W1_out, b1_out

print("=== 1. PER-CHANNEL ACTIVATION-REGION GAMMA COMPARISON ON P0..P3 ===")
for w_act in [0.0, 0.5, 1.0]:
    W1_a, b1_a = build_per_ch_w1(w_act=w_act, nm=1.0)
    # Build conv2 MMSE (lam=0.1) on P0:
    Lc = build_L(W1_a)
    mu_z1_c = np.repeat(b1_a + W1_a @ np.repeat(P0["mu_xy"], 15), 15)
    Cov_cc = Lc @ P0["C_yy_b"] @ Lc.T; Cov_tc = L_true @ P0["C_py_b"] @ Lc.T
    sig_c = np.sqrt(np.diag(Cov_cc))
    mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
    Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
    Cov_a_tc = relu_cov_exact(P0["mu_z1_t"], P0["sig_z1_t"], mu_z1_c, sig_c, Cov_tc / np.outer(P0["sig_z1_t"], sig_c))
    W2_a = (W2 @ Cov_a_tc + 0.1 * W2) @ np.linalg.inv(Cov_a_cc + 0.1 * np.eye(480))
    b2_a = c2_b + W2 @ P0["mu_a1_t"] - W2_a @ mu_a1_c

    # Evaluate on P0, P1, P2, P3 (note: linear-eval on P2/P3 ALREADY uses P2/P3's local s_f, d_f!)
    res_str = []
    for P in [P0, P1, P2, P3]:
        mu_z1_p = np.repeat(b1_a + W1_a @ np.repeat(P["mu_xy"], 15), 15)
        Cov_cc_p = Lc @ P["C_yy_b"] @ Lc.T; Cov_tc_p = L_true @ P["C_py_b"] @ Lc.T
        sig_p = np.sqrt(np.diag(Cov_cc_p))
        mu_a1_p, _ = relu_moments_1d(mu_z1_p, np.diag(Cov_cc_p))
        Cov_a_cc_p = relu_cov_exact(mu_z1_p, sig_p, mu_z1_p, sig_p, Cov_cc_p / np.outer(sig_p, sig_p))
        Cov_a_tc_p = relu_cov_exact(P["mu_z1_t"], P["sig_z1_t"], mu_z1_p, sig_p, Cov_tc_p / np.outer(P["sig_z1_t"], sig_p))
        # Check BOTH conv2 unmodified AND conv2 adapted!
        mu_c = W2_a @ mu_a1_p + b2_a
        vc = np.einsum("ij,jk,ik->i", W2_a, Cov_a_cc_p, W2_a)
        cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc_p, W2_a)
        rm = np.mean((P["v_z2_t"] - 2*cv + vc + (mu_c - P["mu_z2_t"])**2) / P["v_z2_t"])
        cr = np.mean(cv / np.sqrt(P["v_z2_t"] * vc))
        res_str.append(f"{rm:.4f}({cr:.4f})")
    print(f"  w_act={w_act:.1f} (c1+c2 MMSE0.1): " + " | ".join(res_str))
    # Also check conv2 unmodified!
    res_str2 = []
    for P in [P0, P1, P2, P3]:
        mu_z1_p = np.repeat(b1_a + W1_a @ np.repeat(P["mu_xy"], 15), 15)
        Cov_cc_p = Lc @ P["C_yy_b"] @ Lc.T; Cov_tc_p = L_true @ P["C_py_b"] @ Lc.T
        sig_p = np.sqrt(np.diag(Cov_cc_p))
        mu_a1_p, _ = relu_moments_1d(mu_z1_p, np.diag(Cov_cc_p))
        Cov_a_cc_p = relu_cov_exact(mu_z1_p, sig_p, mu_z1_p, sig_p, Cov_cc_p / np.outer(sig_p, sig_p))
        Cov_a_tc_p = relu_cov_exact(P["mu_z1_t"], P["sig_z1_t"], mu_z1_p, sig_p, Cov_tc_p / np.outer(P["sig_z1_t"], sig_p))
        mu_c = W2 @ mu_a1_p + c2_b
        vc = np.einsum("ij,jk,ik->i", W2, Cov_a_cc_p, W2)
        cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc_p, W2)
        rm = np.mean((P["v_z2_t"] - 2*cv + vc + (mu_c - P["mu_z2_t"])**2) / P["v_z2_t"])
        cr = np.mean(cv / np.sqrt(P["v_z2_t"] * vc))
        res_str2.append(f"{rm:.4f}({cr:.4f})")
    print(f"  w_act={w_act:.1f} (c1 only)     : " + " | ".join(res_str2))

# === 2. CHECK CONV2 -> CONV3 VARIANCE & BIAS PROPAGATION (AT LAG 8 PIXELS) ===
print("\n=== 2. CHECK CONV2 LAG-8 SPATIAL CORRELATION & CONV3 VARIANCE RATIO ===")
# Compare true vs adapted conv2 pre-ReLU correlation between two conv2 outputs separated by (dy=8, dx=0) in image space!
# Image pts needed for two conv2 centers at (0,0) and (8,0): y in [-5..13] (19), x in [-4..4] (9) = 171 pts
# Actually even easier: check at lag (8,0) directly!
W1_0, b1_0 = build_per_ch_w1(w_act=0.0, nm=1.0)
Lc0 = build_L(W1_0)
mu_z1_c0 = np.repeat(b1_0 + W1_0 @ np.repeat(P0["mu_xy"], 15), 15)
Cov_cc0 = Lc0 @ P0["C_yy_b"] @ Lc0.T; Cov_tc0 = L_true @ P0["C_py_b"] @ Lc0.T
sig_c0 = np.sqrt(np.diag(Cov_cc0))
mu_a1_c0, _ = relu_moments_1d(mu_z1_c0, np.diag(Cov_cc0))
Cov_a_cc0 = relu_cov_exact(mu_z1_c0, sig_c0, mu_z1_c0, sig_c0, Cov_cc0 / np.outer(sig_c0, sig_c0))
Cov_a_tc0 = relu_cov_exact(P0["mu_z1_t"], P0["sig_z1_t"], mu_z1_c0, sig_c0, Cov_tc0 / np.outer(P0["sig_z1_t"], sig_c0))
W2_0 = (W2 @ Cov_a_tc0 + 0.1 * W2) @ np.linalg.inv(Cov_a_cc0 + 0.1 * np.eye(480))
b2_0 = c2_b + W2 @ P0["mu_a1_t"] - W2_0 @ mu_a1_c0

# Check lag (0, 8) (i.e. conv3 horizontal dilation=2 neighbor):
# Compute cross-cov between image patch centered at (0,0) and image patch centered at (0,8)
r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182))
def r_pb_fn(dy, dx): return np.sum(K2d_tap * r_pp_fn(dy - offs[:, None], dx - offs[None, :]))
def r_bb_fn(dy, dx): return np.sum(K2_conv * r_pp_fn(dy - offs2[:, None], dx - offs2[None, :]))

R_pp_lag8 = np.array([[r_pp_fn(y1 - y2, x1 - (x2 + 8)) for (y2, x2) in img_pts] for (y1, x1) in img_pts])
R_bb_lag8 = np.array([[r_bb_fn(y1 - y2, x1 - (x2 + 8)) for (y2, x2) in img_pts] for (y1, x1) in img_pts])
# Note: sensor noise is zero at lag 8 except overlapping pixels (only x=4 with x=-4 => dist 8, 1 col overlap)
ov_lag8 = np.array([[1.0 if (y1 == y2 and x1 == x2 + 8) else 0.0 for (y2, x2) in img_pts] for (y1, x1) in img_pts])
r_nl_lag8 = (R_bb_lag8 / P0["r_bb"][12, 12])**2
C_pp_lag8 = np.kron(Sigma0, R_pp_lag8)
_, _, vn0, vnl0 = gamma_lin_for_moments(P0["mu_xu"], np.diag(P0["Sigma_u"]))
D_u_inv = np.diag(1.0 / np.sqrt(np.diag(P0["Sigma_u"])))
Corr_u = D_u_inv @ P0["Sigma_u"] @ D_u_inv
Snl0 = np.outer(np.sqrt(vnl0), np.sqrt(vnl0)) * (Corr_u**2)
C_yy_lag8 = np.kron(P0["B_col"] @ Sigma0 @ P0["B_col"].T, R_bb_lag8) + np.kron(np.diag(vn0), ov_lag8) + np.kron(Snl0, r_nl_lag8)

Cov_z1_t_l8 = L_true @ C_pp_lag8 @ L_true.T
Cov_z1_c_l8 = Lc0 @ C_yy_lag8 @ Lc0.T
Cov_a1_t_l8 = relu_cov_exact(P0["mu_z1_t"], P0["sig_z1_t"], P0["mu_z1_t"], P0["sig_z1_t"], Cov_z1_t_l8 / np.outer(P0["sig_z1_t"], P0["sig_z1_t"]))
Cov_a1_c_l8 = relu_cov_exact(mu_z1_c0, sig_c0, mu_z1_c0, sig_c0, Cov_z1_c_l8 / np.outer(sig_c0, sig_c0))

# Lag-8 autocorrelation of conv2 pre-ReLU (64 channels):
lag8_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t_l8, W2) / P0["v_z2_t"]
vc0 = np.einsum("ij,jk,ik->i", W2_0, Cov_a_cc0, W2_0)
lag8_c = np.einsum("ij,jk,ik->i", W2_0, Cov_a1_c_l8, W2_0) / vc0
print(f"conv2 lag-8pix autocorr: true mean={lag8_t.mean():.4f}, adapted mean={lag8_c.mean():.4f}, diff={np.mean(lag8_c - lag8_t):+.4f}")
print(f"conv2 std_rat (MMSE0.1): mean={np.sqrt(vc0 / P0['v_z2_t']).mean():.4f}, min={np.sqrt(vc0 / P0['v_z2_t']).min():.4f}, max={np.sqrt(vc0 / P0['v_z2_t']).max():.4f}")
