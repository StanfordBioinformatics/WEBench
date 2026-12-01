# WHY: Analytically test (1) removing Snl / adding exact DC-unbiased Wiener constraint (especially on saturated-color P4:WarmBrown), (2) conv2 MMSE vs VM and conv3 bias/variance propagation, and (3) RGB chrominance sensitivity in the BN prior.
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
W3_dc = c3_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

# Grids & helpers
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

def make_tabs(r_fn):
    r_pp = np.zeros((25, 25)); r_pb = np.zeros((25, 25)); r_bb = np.zeros((25, 25))
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            r_pp[iy, ix] = r_fn(dy, dx)
            r_pb[iy, ix] = np.sum(K2d_tap * r_fn(dy - offs[:, None], dx - offs[None, :]))
            r_bb[iy, ix] = np.sum(K2_conv * r_fn(dy - offs2[:, None], dx - offs2[None, :]))
    return r_pp, r_pb, r_bb

r_pp0, r_pb0, r_bb0 = make_tabs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0)))
r_nl0 = (r_bb0 / r_bb0[12, 12])**2

def sp_mats(pts, r_pp, r_pb, r_bb):
    r_nl = (r_bb / r_bb[12, 12])**2
    R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    R_nl = np.array([[r_nl[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
    return R_pp, R_pb, R_bb, R_nl

R_pp35, R_pb35, R_bb35, R_nl35 = sp_mats(pts35, r_pp0, r_pb0, r_bb0)
R_pp_b, R_pb_b, R_bb_b, R_nl_b = sp_mats(img_pts, r_pp0, r_pb0, r_bb0)

# Precompute P0 gamma grids
mu_xu = A @ mu_xp
Sigma_u = r_bb0[12, 12] * (A @ Sigma0 @ A.T)
std_xu = np.sqrt(np.diag(Sigma_u))
Corr_u = np.diag(1/std_xu) @ Sigma_u @ np.diag(1/std_xu)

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

s_glob, d_glob, vn_glob, vnl_glob = gamma_lin_skew(np.zeros(3), 0.0)
B_glob = np.diag(s_glob) @ A

# === 1. COMPARE DC MATRIX M_dc: (a) with Snl, (b) without Snl, (c) DC-unbiased KKT Wiener! ===
def solve_wiener_dc_constrained(C_yy, C_py, w_target, B_col):
    """Solve min_w w^T C_yy w - 2 w_target^T C_py w  s.t.  D w = B_col^{-T} (D w_target),
    where D (3x45) sums the 15 spatial taps of each RGB channel."""
    D = np.kron(np.eye(3), np.ones((1, 15)))  # (3, 45)
    rhs_c = np.linalg.solve(B_col.T, D @ w_target)  # (3,)
    # KKT system: [[C_yy, D^T], [D, 0]] [w; lam] = [C_py^T w_target; rhs_c]
    KKT = np.block([[C_yy, D.T], [D, np.zeros((3, 3))]])
    rhs = np.concatenate([C_py.T @ w_target, rhs_c])
    sol = np.linalg.solve(KKT, rhs)
    return sol[:45]

C_pp35 = np.kron(Sigma0, R_pp35)
C_py35 = np.kron(Sigma0 @ B_glob.T, R_pb35)
C_yy35_sig = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb35)
C_yy35_n = np.kron(np.diag(vn_glob), np.eye(15))
Snl_glob = np.outer(np.sqrt(vnl_glob), np.sqrt(vnl_glob)) * (Corr_u**2)
C_yy35_nl = np.kron(Snl_glob, R_nl35)
C_yy35_full = C_yy35_sig + C_yy35_n + C_yy35_nl
C_yy35_no_nl = C_yy35_sig + C_yy35_n

W1_with_nl = W1 @ np.linalg.solve(C_yy35_full, C_py35.T).T
W1_no_nl = W1 @ np.linalg.solve(C_yy35_no_nl, C_py35.T).T
W1_dc_con = np.array([solve_wiener_dc_constrained(C_yy35_no_nl, C_py35, W1[k], B_glob) for k in range(32)])

C_b = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
C_b /= np.linalg.norm(C_b, axis=1, keepdims=True)

print("=== 1. COMPARISON OF (a) WITH Snl, (b) NO Snl, (c) DC-UNBIASED WIENER ===")
for nm, Wt in [("With Snl (old)", W1_with_nl), ("No Snl (vn only)", W1_no_nl), ("DC-unbiased KKT", W1_dc_con)]:
    W_eff_dc = Wt.reshape(32, 3, 15).sum(axis=2) @ B_glob
    M_dc, _, _, _ = np.linalg.lstsq(W_dc, W_eff_dc, rcond=None)
    M_lc = np.diag(C_b @ M_dc @ C_b.T)
    # Eval relMSE on P0 (true C_yy35_full) and on noise-only C_yy35_no_nl:
    vt = np.einsum("ij,jk,ik->i", W1, C_pp35, W1)
    ve = np.einsum("ij,jk,ik->i", Wt, C_yy35_full, Wt)
    cv = np.einsum("ij,jk,ik->i", W1, C_py35, Wt)
    vn_e = np.einsum("ij,jk,ik->i", Wt, C_yy35_n, Wt)
    corr = cv / np.sqrt(vt * ve)
    rm = (vt - 2*cv + ve) / vt
    print(f"  {nm:18s}: M_dc(L,RG,YB)={np.round(M_lc,4)} | corr={corr.mean():.4f} relMSE={rm.mean():.4f} "
          f"| noise/true={np.mean(vn_e/vt):.4f} | ||W1||={np.linalg.norm(Wt):.2f}")

# === 2. CHECK SATURATED COLOR (P4: WarmBrown mu=[+0.4, -0.3, -1.0]) + P0, P1, P2, P3 ===
# Also check exact RGB-whitened / higher-chroma Sigma0 for Wiener vs DC-unbiased!
print("\n=== 2. CHECK ERROR ON SATURATED COLOR SHIFT dx_p = [+0.8, -0.2, -1.0] (WarmBrown coat) ===")
# Pure operator check: on a constant color offset dx_p, relative bias || (W_eff_dc - W_dc) @ dx_p || / || W_dc @ dx_p ||
dx_brown = np.array([+0.8, -0.2, -1.0])
dx_red   = np.array([+1.0, -0.5, -0.5])
for nm, Wt in [("With Snl (old)", W1_with_nl), ("No Snl (vn only)", W1_no_nl), ("DC-unbiased KKT", W1_dc_con)]:
    W_eff_dc = Wt.reshape(32, 3, 15).sum(axis=2) @ B_glob
    e_br = np.linalg.norm((W_eff_dc - W_dc) @ dx_brown) / np.linalg.norm(W_dc @ dx_brown)
    e_rd = np.linalg.norm((W_eff_dc - W_dc) @ dx_red) / np.linalg.norm(W_dc @ dx_red)
    print(f"  {nm:18s}: WarmBrown DC rel err={e_br:.4f}, Red-Green DC rel err={e_rd:.4f}")

# === 3. CHECK CONV2 + CONV3 BIAS & VARIANCE FOR DC-UNBIASED + ACT GAMMA ===
# Also check what sc4 (VM scale factor) was in cand_w35_act_c2!
r_pb_c = np.array([r_pb0[-y+12, -x+12] for (y, x) in pts35])
C_u0_p35 = np.kron(A @ Sigma0, r_pb_c[None, :])
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
cov_u0_z1 = C_u0_p35 @ W1.T
rho_u_z1 = cov_u0_z1 / np.outer(std_xu, sig_z1_ch)
alpha_ch = mu_z1_ch / sig_z1_ch

# Build DC-unbiased + active-region gamma W1 (no Snl in C_yy!)
W1_act_dc = np.zeros_like(W1); b1_act_dc = np.zeros_like(c1_b)
s_ch_all = np.zeros((32, 3)); d_ch_all = np.zeros((32, 3))
vn_ch_all = np.zeros((32, 3)); vnl_ch_all = np.zeros((32, 3))
for ch in range(32):
    sf_k, df_k, vn_k, vnl_k = gamma_lin_skew(rho_u_z1[:, ch], alpha_ch[ch])
    s_ch_all[ch] = sf_k; d_ch_all[ch] = df_k; vn_ch_all[ch] = vn_k; vnl_ch_all[ch] = vnl_k
    Bk = np.diag(sf_k) @ A
    Cpy_k = np.kron(Sigma0 @ Bk.T, R_pb35)
    Cyy_k = np.kron(Bk @ Sigma0 @ Bk.T, R_bb35) + np.kron(np.diag(vn_k), np.eye(15))
    wk = solve_wiener_dc_constrained(Cyy_k, Cpy_k, W1[ch], Bk)
    W1_act_dc[ch] = wk
    b1_act_dc[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ np.repeat(sf_k * mu_xu + df_k, 15)

print(f"\n=== 3. DC-UNBIASED + ACTIVE-REGION GAMMA W1 STATS ===")
print(f"||W1_act_dc|| = {np.linalg.norm(W1_act_dc):.3f} (vs old W1_act = 16.10)")
# Check conv2 consistent covariance & VM scale factor & conv3 bias shift!
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ np.kron(Sigma0, R_pp_b) @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Cov_a1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
v_z2_t = np.einsum("ij,jk,ik->i", W2, Cov_a1_t, W2)
mu_z2_t = W2 @ mu_a1_t + c2_b
mu_a2_t, _ = relu_moments_1d(mu_z2_t, v_z2_t)

L_ad = build_L(W1_act_dc).reshape(32, 15, 3, n_img)
L_b = np.einsum("kpcn,kc,cd->kpdn", L_ad, s_ch_all, A).reshape(480, 3 * n_img)
L_n = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vn_ch_all)).reshape(480, 3 * n_img)
L_nl = np.einsum("kpcn,kc->kpcn", L_ad, np.sqrt(vnl_ch_all)).reshape(480, 3 * n_img)

Cov_cc = (L_b @ np.kron(Sigma0, R_bb_b) @ L_b.T
          + L_n @ L_n.T
          + L_nl @ np.kron(Corr_u**2, R_nl_b) @ L_nl.T)
Cov_tc = L_true @ np.kron(Sigma0, R_pb_b) @ L_b.T
sig_c = np.sqrt(np.diag(Cov_cc))
mu_a1_c, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_cc))
Cov_a_cc = relu_cov_exact(mu_z1_t, sig_c, mu_z1_t, sig_c, Cov_cc / np.outer(sig_c, sig_c))
Cov_a_tc = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_c, Cov_tc / np.outer(sig_z1_t, sig_c))

for lam in [0.3, 0.1, 0.03]:
    W2_o = (W2 @ Cov_a_tc + lam * W2) @ np.linalg.inv(Cov_a_cc + lam * np.eye(480))
    b2_o = mu_z2_t - W2_o @ mu_a1_c
    vc = np.einsum("ij,jk,ik->i", W2_o, Cov_a_cc, W2_o)
    cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc, W2_o)
    corr2 = cv / np.sqrt(v_z2_t * vc)
    rm2 = (v_z2_t - 2*cv + vc) / v_z2_t
    sc2 = np.sqrt(v_z2_t / vc)
    mu_a2_o, _ = relu_moments_1d(mu_z2_t, vc)
    d_b3 = W3_dc @ (mu_a2_t - mu_a2_o)
    print(f"  lam={lam:4.2f}: c2 corr={corr2.mean():.4f} (min={corr2.min():.4f}), relMSE={rm2.mean():.4f}, "
          f"std_rat={np.mean(1/sc2):.4f}, ||dW2||/||W2||={np.linalg.norm(W2_o-W2)/np.linalg.norm(W2):.4f}, "
          f"c3_bias_rms={np.sqrt(np.mean(d_b3**2)):.4f}")
