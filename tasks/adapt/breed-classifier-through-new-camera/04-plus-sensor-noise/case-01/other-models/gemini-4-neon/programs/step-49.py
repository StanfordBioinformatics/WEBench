# WHY: Compute exact 2D nonlinear-gamma post-ReLU mean shift and MSE for w_act in {0.0, 0.5, 1.0} using the actual (rho, alpha) values of conv1 channels (pure 2D scalar camera-equation integral, no network execution).
import numpy as np
from scipy.stats import norm

cam_mix = W["cam_mix"]; cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]; cam_blur = W["cam_blur"]; cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
W1 = c1_w.reshape(32, 45); W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix; row_sums = A.sum(axis=1)

mu_xp = np.linalg.lstsq(np.column_stack([np.ones(32), -W_dc]), c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)
r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0))
R_pp35 = np.array([[r_pp_fn(y1-y2, x1-x2) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35 = np.array([[np.sum(K2d_tap * r_pp_fn(y1-y2-offs[:,None], x1-x2-offs[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35 = np.array([[np.sum(K2_conv * r_pp_fn(y1-y2-offs2[:,None], x1-x2-offs2[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])

C_pp35 = np.kron(Sigma0, R_pp35)
sig_z1_ch = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
mu_z1_ch = c1_b + W_dc @ mu_xp
alpha1_ch = mu_z1_ch / sig_z1_ch

mean_vec15 = np.ones((1, 15)) / 15.0
var_ubar15 = float((mean_vec15 @ R_bb35 @ mean_vec15.T).item())
std_ubar15 = np.sqrt(var_ubar15 * np.diag(A @ Sigma0 @ A.T))
rho1 = (np.kron(A @ Sigma0, mean_vec15 @ R_pb35.T) @ W1.T) / np.outer(std_ubar15, sig_z1_ch)

print("=== 1. ACTUAL (rho1, alpha1) OF TOP DARK/BRIGHT CONV1 CHANNELS ===")
for ch in [19, 28, 21, 6, 0, 14, 22, 24, 13, 29, 25, 26]:
    print(f"  ch {ch:2d}: alpha={alpha1_ch[ch]:+.3f}, rho1(R,G,B)={np.round(rho1[:, ch], 3)}")

# === 2. EXACT 2D NONLINEAR-GAMMA CHECK ON CHANNEL B (including noise & edge component!) ===
# Note: In our conv1_w formula, we scaled the ENTIRE 45-dim filter W1[ch] by 1/s_ch (BOTH DC AND AC EDGE!),
# NOT just the DC component!
# CHECK THAT!! Earlier in our 2D test, we wrote:
#   zt = a_c * (xu_hat - mxu) + b_c * ze + alpha  <-- WE DID NOT SCALE ze BY (dy/du)/s_ch!!
# WHOA!! ON THE REAL CAMERA, LOCAL EDGE CONTRAST IS ALSO MULTIPLIED BY dy/du(u)!!
# So the TRUE camera signal is:
#   z_tilde(u, ze) = rho * (xy(u) - d_k)/(s_k * sxu) + sqrt(1-rho^2) * (dy_du(u)/s_k) * ze + alpha !!
# CHECK BOTH: (1) DC error AND (2) AC edge gain error (dy_du(u) / s_k)!!
c = 2
mu_xu = A @ mu_xp
std_xu = np.sqrt(R_bb35[0,0] * np.diag(A @ Sigma0 @ A.T))
u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
u_mean = 0.5 + 0.25 * mu_xu[c]; u_std = std_xu[c] / 4.0
m_t = (u_mean - u_lo) / (u_hi - u_lo); v_t = (u_std / (u_hi - u_lo))**2
common = m_t * (1 - m_t) / v_t - 1.0
t = np.linspace(0.001, 0.999, 500)
ug = u_lo + (u_hi - u_lo) * t
pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
xu = 4.0 * (ug - 0.5)
mxu = np.sum(pu * xu); sxu = np.sqrt(np.sum(pu * (xu - mxu)**2))
t_std = (xu - mxu) / sxu

# Exact noisy-gamma E[xy|u] and local slope dy/du(u)
gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * ug)
v_mat = np.clip(ug[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
xy_mat = 4.0 * (0.5 * (2.0 * v_mat)**cam_gamma[c] - 0.5)
Ey_u = xy_mat @ gh_p
# Local derivative d(xy)/d(xu) = cam_gamma * (2u)^(cam_gamma - 1)
loc_s = cam_gamma[c] * (2.0 * ug)**(cam_gamma[c] - 1.0)

def get_sd(rho_val, alpha_val):
    if abs(rho_val) < 1e-9:
        pw = pu
    else:
        pw = pu * norm.cdf((alpha_val + rho_val * t_std) / np.sqrt(1.0 - rho_val**2))
        pw /= pw.sum()
    mx = np.sum(pw * xu); my = np.sum(pw * Ey_u)
    s_v = np.sum(pw * (xu - mx) * (Ey_u - my)) / np.sum(pw * (xu - mx)**2)
    d_v = my - s_v * mx
    return s_v, d_v

s_g, d_g = get_sd(0.0, 0.0)

print("\n=== 2. EXACT 2D NONLINEAR-GAMMA POST-ReLU MSE & MEAN BIAS (INCLUDING EDGE GAIN dy_du(u)/s_k!) ===")
for rho_t, alpha_t, nm in [(-0.85, -0.05, "Dark ch19/28 (-0.85)"),
                           (-0.55, -0.05, "Dark mid     (-0.55)"),
                           (+0.85, -0.05, "Bright ch22  (+0.85)"),
                           (+0.55, -0.05, "Bright mid   (+0.55)")]:
    b_c = np.sqrt(1.0 - rho_t**2)
    z_true = rho_t * t_std[:, None] + b_c * gh_z[None, :] + alpha_t
    a_true = np.maximum(z_true, 0.0)
    mu_at = np.sum(pu[:, None] * gh_p[None, :] * a_true)
    var_at = np.sum(pu[:, None] * gh_p[None, :] * (a_true - mu_at)**2)

    s_a, d_a = get_sd(rho_t, alpha_t)
    print(f"\n  [{nm}] s_glob={s_g:.4f} d_glob={d_g:+.4f} | s_act={s_a:.4f} d_act={d_a:+.4f}")
    for w_act in [0.0, 0.5, 1.0]:
        s_u = (1-w_act)*s_g + w_act*s_a
        d_u = (1-w_act)*d_g + w_act*d_a
        # Exact 2D camera response (DC nonlinear gamma + local AC slope modulation loc_s / s_u):
        xu_hat = (Ey_u - d_u) / s_u
        zt = rho_t * (xu_hat[:, None] - mxu) / sxu + b_c * (loc_s[:, None] / s_u) * gh_z[None, :] + alpha_t
        at = np.maximum(zt, 0.0)
        mu_ac = np.sum(pu[:, None] * gh_p[None, :] * at)
        mse = np.sum(pu[:, None] * gh_p[None, :] * (at - a_true)**2)
        # Also evaluate on dark half (t_std < -0.5) and bright half (t_std > +0.5)
        m_dark = (t_std < -0.5); m_br = (t_std > 0.5)
        mse_d = np.sum(pu[m_dark, None] * gh_p[None, :] * (at[m_dark] - a_true[m_dark])**2) / np.sum(pu[m_dark])
        mse_b = np.sum(pu[m_br, None] * gh_p[None, :] * (at[m_br] - a_true[m_br])**2) / np.sum(pu[m_br])
        print(f"    w_act={w_act:.1f}: relMSE={mse/var_at:.5f}, mean_bias={mu_ac-mu_at:+.5f}, "
              f"darkMSE={mse_d/var_at:.5f}, brightMSE={mse_b/var_at:.5f}")
