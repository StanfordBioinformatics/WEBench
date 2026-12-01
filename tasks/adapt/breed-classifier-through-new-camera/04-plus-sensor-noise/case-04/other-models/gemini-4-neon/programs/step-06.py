# WHY: Compute exact closed-form conditional operating points of each conv1 channel on its active half-space {Z_k > 0} and analyze the impact on nonlinear gamma error (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)

# Natural image field model (beta=2.8, f0=1/32 -> R(1) ~ 0.84, realistic 64x64 natural photo)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

beta = 2.8
f0 = 1.0 / 32.0
S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
S_p /= S_p.mean()
R_p = np.fft.ifft2(S_p).real
R_b = np.fft.ifft2(S_p * H2d**2).real
R_pb = np.fft.ifft2(S_p * H2d).real
print(f"Natural image prior: R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_b(0,0)={R_b[0,0]:.4f}")

std_p = 0.24
rho_rgb = 0.85
C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
C_rgb_xp = C_rgb_p / (0.25**2)
C_xp_u0 = (C_rgb_p / 0.25) @ M.T
C_rgb_u0 = M @ C_rgb_p @ M.T

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)

Sigma_pp = np.zeros((D, D))
Sigma_pu = np.zeros((D, D))
Sigma_uu = np.zeros((D, D))
for i, (c1, h1, w1_) in enumerate(coords):
    for j, (c2, h2, w2_) in enumerate(coords):
        dh = (h1 - h2) % N_grid
        dw = (w1_ - w2_) % N_grid
        Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
        Sigma_pu[i, j] = C_xp_u0[c1, c2] * R_pb[dh, dw]
        Sigma_uu[i, j] = C_rgb_u0[c1, c2] * R_b[dh, dw]

# Compute per-channel Z_k stats and conditional mean of u(s,c) given Z_k > 0
print("\n=== PER-CHANNEL ACTIVE-REGION OPERATING POINTS (conditioned on Z_k > 0) ===")
print("ch |  b1   | sig_Z | P(Z>0) | E[u_R|+] E[u_G|+] E[u_B|+] | tap_uG_min..max | g'(E[u_G|+])/g'(0.5)")

# Helper: exact derivative dg/dy at u (in standardized coords, dx_v/dx_y = (1/gamma)*(2u)^(1-gamma))
def slope_at_u(u, c):
    u_c = np.clip(u, 0.01, 0.99)
    return (1.0 / gamma[c]) * (2.0 * u_c)**(1.0 - gamma[c])

for ch in range(32):
    wk = W1m[ch]
    bk = b1[ch]
    var_z = wk @ Sigma_pp @ wk
    sig_z = np.sqrt(var_z)
    alpha = -bk / sig_z  # threshold in standard normal Z_std > alpha
    p_act = 1.0 - ndtr(alpha)
    phi_a = np.exp(-0.5 * alpha**2) / np.sqrt(2 * np.pi)
    lam = phi_a / max(p_act, 1e-12)
    # E[u | Z_k > 0] = 0.5 + lam * (Sigma_pu.T @ wk) / sig_z
    mu_u = 0.5 + lam * (Sigma_pu.T @ wk) / sig_z  # (45,) -> (3, 3, 5)
    mu_u_3 = mu_u.reshape(3, 3, 5)
    mean_rgb = mu_u_3.mean(axis=(1, 2))
    g_ratio = slope_at_u(mean_rgb[1], 1) / slope_at_u(0.5, 1)
    if ch in [1, 2, 3, 4, 7, 11, 13, 16, 19, 22, 23, 25, 29, 31]:
        print(f"{ch:2d} | {bk:+.2f} | {sig_z:5.2f} | {p_act:6.3f} |  {mean_rgb[0]:.3f}    {mean_rgb[1]:.3f}    {mean_rgb[2]:.3f}  |  {mu_u_3[1].min():.3f}..{mu_u_3[1].max():.3f}   | {g_ratio:.3f}")

# Now also compute exact 1D/2D camera error for extreme dark vs bright uniform RGB images
print("\n=== EXTREME BRIGHTNESS / COLOR ERROR OF AFFINE VS EXACT GAMMA ===")
Minv = np.linalg.inv(M)
# Global Bussgang affine map from beta=2.8
zu, wu = hermegauss(35); wu /= np.sqrt(2*np.pi)
ze, we = hermegauss(15); we /= np.sqrt(2*np.pi)
sig_u0 = np.sqrt(np.diag(Sigma_uu)[0::15])
a_buss = np.zeros(3)
c_buss = np.zeros(3)
for c in range(3):
    u_pts = np.clip(0.5 + sig_u0[c] * zu, 0.0, 1.0)
    xv_pts = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    bar_xy2 = (xy_grid**2) @ we
    m_xy = wu @ bar_xy
    v_xy = (wu @ bar_xy2) - m_xy**2
    cov_v_xy = wu @ (xv_pts * (bar_xy - m_xy))
    a_buss[c] = cov_v_xy / v_xy
    c_buss[c] = -a_buss[c] * m_xy

print("Global Bussgang affine x_v ≈ a*x_y + c:")
for c, nm in enumerate(['R', 'G', 'B']):
    print(f"  {nm}: a={a_buss[c]:.4f} (1/gamma={1/gamma[c]:.4f}), c={c_buss[c]:+.4f}")

print("\nReconstructed p_hat from global Bussgang affine on solid color p (noiseless):")
for name, p_rgb in [
    ("Black (Bombay)  ", np.array([0.08, 0.08, 0.08])),
    ("Dark Grey       ", np.array([0.20, 0.20, 0.20])),
    ("Mid Grey        ", np.array([0.50, 0.50, 0.50])),
    ("Light Grey      ", np.array([0.80, 0.80, 0.80])),
    ("White (Samoyed) ", np.array([0.92, 0.92, 0.92])),
    ("Warm Brown (Aby)", np.array([0.65, 0.35, 0.18])),
    ("Cream (Siamese) ", np.array([0.85, 0.78, 0.65])),
    ("Dark Brown      ", np.array([0.25, 0.15, 0.08])),
]:
    u_rgb = 0.5 + M @ (p_rgb - 0.5)
    y_rgb = 0.5 * (2.0 * u_rgb)**gamma
    xy_rgb = (y_rgb - 0.5) / 0.25
    xv_hat = a_buss * xy_rgb + c_buss
    xp_hat = Minv @ xv_hat
    p_hat = 0.5 + 0.25 * xp_hat
    err = p_hat - p_rgb
    print(f"  {name}: p=({p_rgb[0]:.2f},{p_rgb[1]:.2f},{p_rgb[2]:.2f}) -> p_hat=({p_hat[0]:+.2f},{p_hat[1]:+.2f},{p_hat[2]:+.2f}) | err=({err[0]:+.3f},{err[1]:+.3f},{err[2]:+.3f})")
