# WHY: Compute exact Stein's-lemma activation-region brightness/color shifts for all 64 conv2 channels, check DC color preservation through conv2, and check 2D weighting for mixed DC+edge gamma linearization (weights and camera equations only).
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
row_sums = A.sum(axis=1)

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

lags = np.arange(-12, 13)
r_pp = np.array([[r_pp_fn(dy, dx) for dx in lags] for dy in lags])
r_pb = np.array([[r_pb_fn(dy, dx) for dx in lags] for dy in lags])
r_bb = np.array([[r_bb_fn(dy, dx) for dx in lags] for dy in lags])
r_bb0 = r_bb[12, 12]

R_pp_b = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_pb_b = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_bb_b = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
C_pp_b = np.kron(Sigma0, R_pp_b)

mu_z1_ch = c1_b + W_dc @ mu_xp
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ C_pp_b @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
alpha1 = mu_z1_t / sig_z1_t
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Ca1_t = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t))
mu_z2_t = W2 @ mu_a1_t + c2_b
sig_z2_t = np.sqrt(np.einsum("ij,jk,ik->i", W2, Ca1_t, W2))
alpha2 = mu_z2_t / sig_z2_t

# === 1. EXACT STEIN'S LEMMA Cov(x_u_bar, z_2) FOR ALL 64 CONV2 CHANNELS ===
# Let x_u_bar be the mean of x_u over the 11x9 conv2 receptive field (dim 3)
w_mean_img = np.ones((1, n_img)) / n_img
var_ubar_b = float((w_mean_img @ R_bb_b @ w_mean_img.T).item())
Sigma_ubar = var_ubar_b * (A @ Sigma0 @ A.T)
std_ubar = np.sqrt(np.diag(Sigma_ubar))
# Cov(x_u_bar, x_p_big) = kron(A @ Sigma0, w_mean_img @ R_pb_b.T)  (3, 297)
C_ubar_pbig = np.kron(A @ Sigma0, w_mean_img @ R_pb_b.T)
# Cov(x_u_bar, z_1) = C_ubar_pbig @ L_true.T  (3, 480)
Cov_ubar_z1 = C_ubar_pbig @ L_true.T
# By Stein's lemma (EXACT for jointly Gaussian x_u_bar, z_1!):
# Cov(x_u_bar, ReLU(z_1)) = Cov(x_u_bar, z_1) * Phi(alpha1)
Cov_ubar_a1 = Cov_ubar_z1 * norm.cdf(alpha1)[None, :]  # (3, 480)
# Cov(x_u_bar, z_2) = Cov_ubar_a1 @ W2.T  (3, 64)
Cov_ubar_z2 = Cov_ubar_a1 @ W2.T
rho_ubar_z2 = Cov_ubar_z2 / np.outer(std_ubar, sig_z2_t)  # (3, 64)

# Expected shift E[dx_u_bar | z_2^{(j)} > 0]
mills2 = norm.pdf(alpha2) / norm.cdf(alpha2)
E_dxu_c2 = (Cov_ubar_z2 / sig_z2_t[None, :]) * mills2[None, :]  # (3, 64)
norms_c2 = np.linalg.norm(E_dxu_c2, axis=0)

print("=== 1. CONV2 ACTIVATION-REGION BRIGHTNESS/COLOR SHIFTS (64 CHANNELS) ===")
print(f"std_ubar / std_xu(single pixel) = {np.sqrt(var_ubar_b / r_bb0):.4f}")
print(f"|rho(x_u_bar, z2)| max={np.max(np.abs(rho_ubar_z2)):.4f}, median(row_max)={np.median(np.max(np.abs(rho_ubar_z2), axis=0)):.4f}")
print(f"|E[dx_u_bar | z2 > 0]| median={np.median(norms_c2):.4f}, p75={np.percentile(norms_c2,75):.4f}, max={np.max(norms_c2):.4f}")
print("\nTop 12 conv2 channels by |E[dx_u_bar | z2 > 0]|:")
mu_xu = A @ mu_xp
for j in np.argsort(norms_c2)[::-1][:12]:
    u_act = np.clip(0.5 + 0.25*(mu_xu + E_dxu_c2[:, j]), 0.05, 0.95)
    u_0 = 0.5 + 0.25*mu_xu
    s_rat = (u_act / u_0) ** (cam_gamma - 1.0)
    print(f"  c2 ch {j:2d}: rho={np.round(rho_ubar_z2[:,j], 3)}, E[dx_u|z2>0]={np.round(E_dxu_c2[:,j], 3)}, "
          f"local_dy_du/glob={np.round(s_rat, 3)}")

# === 2. CHECK 2D ANALYTICAL WEIGHTING OF SKEW-NORMAL GAMMA (MIXED DC + EDGE) ===
# Suppose z = a * x_u + b * z_edge + c, where x_u ~ Beta(mu, std) and z_edge ~ N(0, 1) independent!
# Compare (1) P(z > 0 | x_u) weighting vs (2) E[ReLU(z) | x_u] weighting vs (3) exact optimal (s_opt, d_opt)
# minimizing E[(ReLU(a*(x_y - d)/s + b*z_edge + c) - ReLU(a*x_u + b*z_edge + c))^2] (pure 2D scalar integral, NO network!)
print("\n=== 2. 2D SCALAR MIXED DC+EDGE GAMMA-RELU OPTIMALITY CHECK (Channel B) ===")
c = 2
u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
u_mean = 0.5 + 0.25 * mu_xu[c]; u_std = np.sqrt(r_bb0 * (A @ Sigma0 @ A.T)[c, c]) / 4.0
m_t = (u_mean - u_lo) / (u_hi - u_lo); v_t = (u_std / (u_hi - u_lo))**2
common = m_t * (1 - m_t) / v_t - 1.0
t = np.linspace(0.001, 0.999, 400)
ug = u_lo + (u_hi - u_lo) * t
pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
xu = 4.0 * (ug - 0.5)
mxu = np.sum(pu * xu); sxu = np.sqrt(np.sum(pu * (xu - mxu)**2))
t_std = (xu - mxu) / sxu
xy0 = 4.0 * (0.5 * (2.0 * ug)**cam_gamma[c] - 0.5)  # noiseless nonlinear gamma

# Quadrature over independent edge component z_e ~ N(0, 1)
gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
ze = np.sqrt(2.0) * gh_x; pze = gh_w / np.sqrt(np.pi)

for rho_test, alpha_test, label in [(-0.85, -0.3, "Dark strong (rho=-0.85)"),
                                    (-0.50, -0.1, "Dark mid    (rho=-0.50)"),
                                    (+0.85, +0.0, "Bright str  (rho=+0.85)"),
                                    (+0.50, +0.0, "Bright mid  (rho=+0.50)")]:
    # z_true(u, ze) = rho * t_std(u) + sqrt(1 - rho^2) * ze + alpha
    a_c = rho_test / sxu
    b_c = np.sqrt(1.0 - rho_test**2)
    z_true = rho_test * t_std[:, None] + b_c * ze[None, :] + alpha_test
    a_true = np.maximum(z_true, 0.0)
    var_a = np.sum(pu[:, None] * pze[None, :] * (a_true - np.sum(pu[:, None]*pze[None,:]*a_true))**2)

    def eval_sd(s_v, d_v):
        xu_hat = (xy0 - d_v) / s_v
        zt = a_c * (xu_hat[:, None] - mxu) + b_c * ze[None, :] + alpha_test
        at = np.maximum(zt, 0.0)
        return np.sum(pu[:, None] * pze[None, :] * (at - a_true)**2) / var_a

    # (0) Global regression
    s_g = np.sum(pu * (xu - mxu) * (xy0 - np.sum(pu*xy0))) / (sxu**2)
    d_g = np.sum(pu * xy0) - s_g * mxu
    # (1) P(z > 0 | x_u) weighting (our gamma_lin_skew!)
    w1 = norm.cdf((alpha_test + rho_test * t_std) / b_c)
    p1 = pu * w1; p1 /= p1.sum()
    m1x = np.sum(p1 * xu); m1y = np.sum(p1 * xy0)
    s1 = np.sum(p1 * (xu - m1x) * (xy0 - m1y)) / np.sum(p1 * (xu - m1x)**2)
    d1 = m1y - s1 * m1x
    # (2) E[ReLU(z) | x_u] weighting (weights strongly-active regions more!)
    u_arg = (alpha_test + rho_test * t_std) / b_c
    w2 = b_c * (u_arg * norm.cdf(u_arg) + norm.pdf(u_arg))
    p2 = pu * w2; p2 /= p2.sum()
    m2x = np.sum(p2 * xu); m2y = np.sum(p2 * xy0)
    s2 = np.sum(p2 * (xu - m2x) * (xy0 - m2y)) / np.sum(p2 * (xu - m2x)**2)
    d2 = m2y - s2 * m2x
    print(f"  {label:24s}: glob={eval_sd(s_g,d_g):.5f} | P(z>0)={eval_sd(s1,d1):.5f} | E[ReLU]wt={eval_sd(s2,d2):.5f}")
