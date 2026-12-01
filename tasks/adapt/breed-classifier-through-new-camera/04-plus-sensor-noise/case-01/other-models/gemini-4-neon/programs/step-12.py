# WHY: Analytically test cross-prior robustness of conv1 and conv2 adaptations, inspect what dW2 changes, check conv2->conv3 variance propagation, and inspect per-channel activation-region gamma linearization.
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
row_sums = A.sum(axis=1)

def make_prior(name, r_fn, Sigma_rgb, mu_x):
    r_pp = np.zeros((25, 25)); r_pb = np.zeros((25, 25)); r_bb = np.zeros((25, 25))
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            r_pp[iy, ix] = r_fn(dy, dx)
            r_pb[iy, ix] = np.sum(K2d_tap * r_fn(dy - offs[:, None], dx - offs[None, :]))
            r_bb[iy, ix] = np.sum(K2_conv * r_fn(dy - offs2[:, None], dx - offs2[None, :]))
    mu_xu = A @ mu_x
    Sigma_u = r_bb[12, 12] * (A @ Sigma_rgb @ A.T)
    s_f = np.zeros(3); d_f = np.zeros(3); vn = np.zeros(3); vnl = np.zeros(3)
    for c in range(3):
        u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
        u_mean = np.clip(0.5 + 0.25 * mu_xu[c], u_lo + 0.03, u_hi - 0.03)
        u_std = np.sqrt(Sigma_u[c, c]) / 4.0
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
    B_col = np.diag(s_f) @ A
    D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
    Corr_u = D_u_inv @ Sigma_u @ D_u_inv
    Sigma_nl_rgb = np.outer(np.sqrt(vnl), np.sqrt(vnl)) * (Corr_u**2)
    r_nl = (r_bb / r_bb[12, 12])**2
    mu_xy = s_f * mu_xu + d_f

    def covs(pts, nm=1.0):
        n = len(pts)
        R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_nl = np.array([[r_nl[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        C_pp = np.kron(Sigma_rgb, R_pp)
        C_py = np.kron(Sigma_rgb @ B_col.T, R_pb)
        C_yy = (np.kron(B_col @ Sigma_rgb @ B_col.T, R_bb)
                + nm * np.kron(np.diag(vn), np.eye(n))
                + np.kron(Sigma_nl_rgb, R_nl))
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
    return dict(name=name, mu_x=mu_x, mu_xy=mu_xy, s_f=s_f, d_f=d_f, B_col=B_col, covs=covs,
                C_pp35=C_pp35, C_py35=C_py35, C_yy35=C_yy35,
                C_pp_b=C_pp_b, C_py_b=C_py_b, C_yy_b=C_yy_b,
                mu_z1_t=mu_z1_t, sig_z1_t=sig_z1_t, mu_a1_t=mu_a1_t, Cov_a1_t=Cov_a1_t,
                v_z2_t=v_z2_t, mu_z2_t=mu_z2_t)

# Build 4 priors:
# P0: Inferred BN prior (L=14.019, p=1.182, rho=0.95, sc=0.90)
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
P0 = make_prior("P0:Inferred", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0, mu_xp)

# P1: Rougher / sharp-edge prior (L=6.0, p=0.9, lower RGB corr 0.82)
R_rgb1 = np.array([[1.0, 0.82, 0.72], [0.82, 1.0, 0.84], [0.72, 0.84, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
P1 = make_prior("P1:SharpEdge", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/6.0)**0.90)), Sigma1, mu_xp)

# P2: Dark breed prior (Bombay: mean p ~ 0.25 => mu_x ~ -1.0, narrower std)
P2 = make_prior("P2:DarkBreed", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0 * 0.7, np.array([-0.9, -1.0, -1.0]))

# P3: Bright breed prior (Samoyed: mean p ~ 0.75 => mu_x ~ +1.0, narrower std)
P3 = make_prior("P3:BrightBreed", lambda dy, dx: np.exp(-((np.hypot(dy, dx)/14.019)**1.182)), Sigma0 * 0.7, np.array([+0.9, +0.9, +0.85]))

# Build candidates strictly from P0!
def build_cands_from_P0():
    cands = []
    B_inv = np.linalg.inv(P0["B_col"])
    T_pt = np.kron(B_inv.T, np.eye(15))
    W1_pt = W1 @ T_pt.T
    b1_pt = c1_b + W_dc @ P0["mu_x"] - W1_pt @ np.repeat(P0["mu_xy"], 15)
    cands.append(("A: Pointwise c1 only", W1_pt, b1_pt, W2, c2_b))

    for nm in [1.0, 0.6]:
        _, _, Cyy35 = P0["covs"](pts35, nm=nm)
        W1_w = W1 @ np.linalg.solve(Cyy35, P0["C_py35"].T).T
        b1_w = c1_b + W_dc @ P0["mu_x"] - W1_w @ np.repeat(P0["mu_xy"], 15)
        Lc = build_L(W1_w)
        mu_z1_c = np.repeat(b1_w + W1_w @ np.repeat(P0["mu_xy"], 15), 15)
        Cov_cc = Lc @ P0["C_yy_b"] @ Lc.T
        Cov_tc = L_true @ P0["C_py_b"] @ Lc.T
        sig_c = np.sqrt(np.diag(Cov_cc))
        mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
        Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
        Cov_a_tc = relu_cov_exact(P0["mu_z1_t"], P0["sig_z1_t"], mu_z1_c, sig_c, Cov_tc / np.outer(P0["sig_z1_t"], sig_c))

        if nm == 1.0:
            cands.append(("B: W35(nm=1) c2 unmod", W1_w, b1_w, W2, c2_b))
            b2_bc = c2_b + W2 @ (P0["mu_a1_t"] - mu_a1_c)
            cands.append(("C: W35(nm=1) c2 bias", W1_w, b1_w, W2, b2_bc))
            for lam in [0.3, 0.1, 0.03]:
                W2_o = (W2 @ Cov_a_tc + lam * W2) @ np.linalg.inv(Cov_a_cc + lam * np.eye(480))
                b2_o = c2_b + W2 @ P0["mu_a1_t"] - W2_o @ mu_a1_c
                cands.append((f"D: W35(1) c2 MMSE l={lam}", W1_w, b1_w, W2_o, b2_o))
                # Also VM version for lam=0.1:
                if lam == 0.1:
                    vc = np.einsum("ij,jk,ik->i", W2_o, Cov_a_cc, W2_o)
                    sc2 = np.sqrt(P0["v_z2_t"] / vc)
                    W2_vm = W2_o * sc2[:, None]
                    b2_vm = P0["mu_z2_t"] - W2_vm @ mu_a1_c
                    cands.append(("E: W35(1) c2 MMSE0.1+VM", W1_w, b1_w, W2_vm, b2_vm))
        else:
            W2_o = (W2 @ Cov_a_tc + 0.1 * W2) @ np.linalg.inv(Cov_a_cc + 0.1 * np.eye(480))
            b2_o = c2_b + W2 @ P0["mu_a1_t"] - W2_o @ mu_a1_c
            vc = np.einsum("ij,jk,ik->i", W2_o, Cov_a_cc, W2_o)
            sc2 = np.sqrt(P0["v_z2_t"] / vc)
            W2_vm = W2_o * sc2[:, None]
            b2_vm = P0["mu_z2_t"] - W2_vm @ mu_a1_c
            cands.append(("F: W35(0.6) c2 MMSE0.1+VM", W1_w, b1_w, W2_vm, b2_vm))
    return cands

cands = build_cands_from_P0()
priors = [P0, P1, P2, P3]

def eval_on_prior(W1_c, b1_c, W2_c, b2_c, P):
    Lc = build_L(W1_c)
    mu_z1_c = np.repeat(b1_c + W1_c @ np.repeat(P["mu_xy"], 15), 15)
    Cov_cc = Lc @ P["C_yy_b"] @ Lc.T
    Cov_tc = L_true @ P["C_py_b"] @ Lc.T
    sig_c = np.sqrt(np.diag(Cov_cc))
    mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
    Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
    Cov_a_tc = relu_cov_exact(P["mu_z1_t"], P["sig_z1_t"], mu_z1_c, sig_c, Cov_tc / np.outer(P["sig_z1_t"], sig_c))
    mu_c = W2_c @ mu_a1_c + b2_c
    vc = np.einsum("ij,jk,ik->i", W2_c, Cov_a_cc, W2_c)
    cv = np.einsum("ij,jk,ik->i", W2, Cov_a_tc, W2_c)
    bsq = (mu_c - P["mu_z2_t"])**2
    vmse = P["v_z2_t"] - 2*cv + vc
    rel_mse = np.mean((vmse + bsq) / P["v_z2_t"])
    corr = np.mean(cv / np.sqrt(P["v_z2_t"] * vc))
    return rel_mse, corr

print("=== CROSS-PRIOR ROBUSTNESS TABLE (conv2 relMSE / corr) ===")
hdr = f"{'Candidate':26s} | " + " | ".join(f"{P['name']:15s}" for P in priors)
print(hdr)
print("-" * len(hdr))
for nm, W1_c, b1_c, W2_c, b2_c in cands:
    row = [f"{nm:26s}"]
    for P in priors:
        rm, cr = eval_on_prior(W1_c, b1_c, W2_c, b2_c, P)
        row.append(f"{rm:.4f} ({cr:.4f})")
    print(" | ".join(row))

# === INSPECT WHAT dW2 = W2_opt - W2 ACTUALLY DOES ===
print("\n=== INSPECT STRUCTURE OF dW2 FOR D: W35(1) c2 MMSE l=0.1 ===")
W2_d = [c[3] for c in cands if c[0] == "D: W35(1) c2 MMSE l=0.1"][0]
dW2 = (W2_d - W2).reshape(64, 32, 5, 3)
print("||dW2|| / ||W2||:", np.linalg.norm(dW2) / np.linalg.norm(W2))
# Compare diagonal (same conv1 ch) vs off-diagonal (cross conv1 ch) contribution of the linear map M = (Cov_a_tc + lam I)(Cov_a_cc + lam I)^{-1}
W1_w = [c[1] for c in cands if c[0] == "D: W35(1) c2 MMSE l=0.1"][0]
b1_w = [c[2] for c in cands if c[0] == "D: W35(1) c2 MMSE l=0.1"][0]
Lc = build_L(W1_w)
mu_z1_c = np.repeat(b1_w + W1_w @ np.repeat(P0["mu_xy"], 15), 15)
Cov_cc = Lc @ P0["C_yy_b"] @ Lc.T; Cov_tc = L_true @ P0["C_py_b"] @ Lc.T
sig_c = np.sqrt(np.diag(Cov_cc))
mu_a1_c, _ = relu_moments_1d(mu_z1_c, np.diag(Cov_cc))
Cov_a_cc = relu_cov_exact(mu_z1_c, sig_c, mu_z1_c, sig_c, Cov_cc / np.outer(sig_c, sig_c))
Cov_a_tc = relu_cov_exact(P0["mu_z1_t"], P0["sig_z1_t"], mu_z1_c, sig_c, Cov_tc / np.outer(P0["sig_z1_t"], sig_c))
M_map = (Cov_a_tc + 0.1 * np.eye(480)) @ np.linalg.inv(Cov_a_cc + 0.1 * np.eye(480))  # W2_o = W2 @ M_map
dM = M_map - np.eye(480)
dM_blocks = dM.reshape(32, 15, 32, 15)
diag_ch_e = sum(np.sum(dM_blocks[i, :, i, :]**2) for i in range(32))
tot_dM_e = np.sum(dM**2)
print(f"dM energy in same-channel (spatial deconv/scale): {diag_ch_e/tot_dM_e:.3f}, cross-channel: {1 - diag_ch_e/tot_dM_e:.3f}")
# Average 5x3 spatial operator on center pixel (ky=0, kx=0 => idx 7 in 5x3) for same-channel:
avg_sp_center = np.mean([M_map.reshape(32, 15, 32, 15)[i, 7, i, :].reshape(5, 3) for i in range(32)], axis=0)
print("Average same-channel 5x3 spatial kernel of M_map at center (2,1):\n", np.round(avg_sp_center, 4))
