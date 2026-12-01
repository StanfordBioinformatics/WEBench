# WHY: Inspect the full 3x3 DC transfer matrix T_dc of MMSE(full) vs MMSE(lin-only) to diagnose the Green-channel collapse (0.480 vs 0.940) and compare exact camera-inversion designs.
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)
w1_dc = w1.sum(axis=(2, 3))
w2_dc = w2.sum(axis=(2, 3))

A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]; mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4: return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2_f)**(beta / 2.0); S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA
mult_opt = minimize(lambda x: np.var(b2 + w2_dc @ (beta1 * ndtr(beta1/(x[0]*sig_z_unit)) + (x[0]*sig_z_unit) * np.exp(-0.5*(beta1/(x[0]*sig_z_unit))**2)/np.sqrt(2*np.pi))),
                    [0.88], method='Nelder-Mead').x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
std_p = np.sqrt(np.diag(C_rgb_p))
R_rgb_p = C_rgb_p / np.outer(std_p, std_p)

S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p = np.fft.ifft2(S_p_fft).real
R_b = np.fft.ifft2(S_p_fft * H2d**2).real
R_pb = np.fft.ifft2(S_p_fft * H2d).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
R_rgb_u = C_rgb_u_sp / np.outer(np.sqrt(np.diag(C_rgb_u_sp)), np.sqrt(np.diag(C_rgb_u_sp)))
C_p_u_sp = C_rgb_p @ M.T
R_rgb_pu = C_p_u_sp / np.outer(std_p, np.sqrt(np.diag(C_rgb_u_sp)))
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
N_herm = 14
He = np.zeros((N_herm + 1, len(zu))); He[0] = 1.0; He[1] = zu
for n in range(2, N_herm + 1): He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

cp = np.zeros((3, N_herm + 1)); cy = np.zeros((3, N_herm + 1)); nvar = np.zeros(3)
for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    for n in range(N_herm + 1): cp[c, n] = wu @ (xp_pts * psi[n])
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we; bar_xy2 = (xy_grid**2) @ we
    nvar[c] = wu @ (bar_xy2 - bar_xy**2)
    for n in range(N_herm + 1): cy[c, n] = wu @ (bar_xy * psi[n])

# CHECK 1: Compare EXACT 3x3 covariance of (x_p, x_u) vs Beta-copula Hermite sum!
C_xp_exact = C_rgb_p / 0.25**2
C_pu_exact = (C_rgb_p / 0.25) @ M.T * (1.0)  # lag 0 without blur
# Wait: with blur, Cov(x_p, x_u) = (C_rgb_p / 0.25) @ M.T / 0.25 * R_pb[0,0] = C_xp_exact @ M.T * R_pb[0,0]
# Compare Cov(x_p, x_y) in Beta-copula vs EXACT Gaussian-linear Cov(x_p, x_y)!
rho_pp0 = R_rgb_p
rho_pu0 = R_rgb_pu * (R_pb[0, 0] / np.sqrt(R_b[0, 0]))
rho_uu0 = R_rgb_u

Spp_3_full = sum(np.outer(cp[:, n], cp[:, n]) * (rho_pp0**n) for n in range(1, N_herm + 1))
Spy_3_full = sum(np.outer(cp[:, n], cy[:, n]) * (rho_pu0**n) for n in range(1, N_herm + 1))
Syy_3_full = sum(np.outer(cy[:, n], cy[:, n]) * (rho_uu0**n) for n in range(1, N_herm + 1))

Spp_3_lin = np.outer(cp[:, 1], cp[:, 1]) * rho_pp0
Spy_3_lin = np.outer(cp[:, 1], cy[:, 1]) * rho_pu0
Syy_3_lin = np.outer(cy[:, 1], cy[:, 1]) * rho_uu0

print("=== CHECK 1: 3x3 PIXEL COVARIANCE & LINEAR SLOPE MATRIX ===")
# True exact linear slope of y_c vs u_c (noiseless):
# For Beta u_c, optimal scalar slope a_c = Cov(x_u_c, x_y_c) / Var_noiseless(x_y_c)
# Let's compute exact scalar slopes dy/du AND exact linear color matrix G_exact = diag(d_c) @ M!
d_slope = np.zeros(3)  # maps x_u -> x_y (least squares in 1D)
inv_slope = np.zeros(3)  # maps x_y -> x_u (least squares in 1D, noiseless!)
for c in range(3):
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy @ we
    mxu = wu @ xu; mxy = wu @ bar_xy
    cov_uy = wu @ ((xu - mxu) * (bar_xy - mxy))
    vu = wu @ (xu - mxu)**2
    vy = wu @ (bar_xy - mxy)**2
    d_slope[c] = cov_uy / vu
    inv_slope[c] = cov_uy / vy
print("1D Beta exact slope dy/du:", np.round(d_slope, 4))
print("1D Beta exact inv slope du/dy (noiseless):", np.round(inv_slope, 4), "vs 1/d_slope:", np.round(1/d_slope, 4))
print("Compare to 1/gamma:", np.round(1/gamma, 4))

# NOW LOOK AT Spy_3_full @ inv(Syy_3_full) vs inv(M) @ diag(inv_slope)!!
K_3_full = Spy_3_full @ np.linalg.inv(Syy_3_full)
K_3_lin = Spy_3_lin @ np.linalg.inv(Syy_3_lin)
K_3_exact = np.linalg.inv(M) @ np.diag(inv_slope)
print("\nExact color+1D-gamma inverse K_3_exact = M^{-1} diag(du/dy):\n", np.round(K_3_exact, 4))
print("\nBeta-copula lin-only K_3_lin = Spy_3_lin @ inv(Syy_3_lin) (note R_pb/sqrt(R_b) factor!):\n", np.round(K_3_lin, 4))
print("\nBeta-copula FULL (n=1..14) K_3_full = Spy_3_full @ inv(Syy_3_full):\n", np.round(K_3_full, 4))

# CHECK! Multiply each by G_exact = diag(d_slope) @ M!
G_exact = np.diag(d_slope) @ M
print("\nK_3_exact @ G_exact (should be ~I):\n", np.round(K_3_exact @ G_exact, 4))
print("\nK_3_lin   @ G_exact:\n", np.round(K_3_lin @ G_exact, 4))
print("\nK_3_full  @ G_exact (LOOK AT THIS MATRIX!!):\n", np.round(K_3_full @ G_exact, 4))

# ALSO CHECK: What happened in the FULL 45x45 MMSE(full) vs MMSE(lin-only) vs EXACT 3D Monte-Carlo-FREE / Direct-3D camera covariance?!
# WAIT A SECOND! Why did K_3_full @ G_exact destroy Green?!
# Look at Spp_3_full, Spy_3_full, Syy_3_full eigenvalues!!
print("\nEigenvalues of Spp_3_full:", np.round(np.linalg.eigvalsh(Spp_3_full), 5))
print("Eigenvalues of Syy_3_full:", np.round(np.linalg.eigvalsh(Syy_3_full), 5))
print("Eigenvalues of Syy_3_lin :", np.round(np.linalg.eigvalsh(Syy_3_lin), 5))
# Check: What is the correlation matrix implied by Spp_3_full vs R_rgb_p?
sd_s = np.sqrt(np.diag(Spp_3_full))
print("Actual RGB corr of Spp_3_full:\n", np.round(Spp_3_full / np.outer(sd_s, sd_s), 5))
print("Target R_rgb_p:\n", np.round(R_rgb_p, 5))

# CHECK: Compare exact 3D Gauss-Hermite (NO copula mismatch!) for p -> u = 0.5 + M(p-0.5) -> y = gamma(u+e)!
# Wait: for a 3D Gaussian RGB vector p ~ N(mu_p, C_rgb_p) clipped to [0,1], we can integrate over 3D Gauss-Hermite (11^3 = 1331 points!)
# Pure numerical quadrature of the camera equations (ZERO network!!)!
z3, w3 = hermegauss(11); w3 /= np.sqrt(2 * np.pi)
L_p = np.linalg.cholesky(C_rgb_p)
# Build 11^3 grid
g0, g1, g2 = np.meshgrid(z3, z3, z3, indexing='ij')
Z3 = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)  # (1331, 3)
W3 = (w3[:, None, None] * w3[None, :, None] * w3[None, None, :]).ravel()
P3 = np.clip(mu_p[None, :] + Z3 @ L_p.T, 0.0, 1.0)
U3 = 0.5 + (P3 - 0.5) @ M.T  # EXACT linear mix of clipped p!
# Expected y given U3 (over 1D noise e):
XP3 = (P3 - 0.5) / 0.25
XY3 = np.zeros_like(U3)
NV3 = np.zeros(3)
for c in range(3):
    se = np.sqrt(noise[0]**2 + noise[1]**2 * U3[:, c])
    vg = np.clip(U3[:, c:c+1] + se[:, None] * ze[None, :], 0.0, 1.0)
    xyg = (0.5 * (2.0 * vg)**gamma[c] - 0.5) / 0.25
    bar = xyg @ we; bar2 = (xyg**2) @ we
    XY3[:, c] = bar
    NV3[c] = W3 @ (bar2 - bar**2)
mp3 = W3 @ XP3; my3 = W3 @ XY3
Spp3_true = ((XP3 - mp3).T * W3) @ (XP3 - mp3)
Spy3_true = ((XP3 - mp3).T * W3) @ (XY3 - my3)
Syy3_true = ((XY3 - my3).T * W3) @ (XY3 - my3)
K3_true = Spy3_true @ np.linalg.inv(Syy3_true)
print("\n=== TRUE 3D CAMERA QUADRATURE (EXACT p -> u=0.5+M(p-0.5) -> y=gamma(u+e)) ===")
print("True K3_true = Spy3_true @ inv(Syy3_true) (noiseless):\n", np.round(K3_true, 4))
print("True K3_true @ G_exact (LOOK AT THIS vs K_3_full @ G_exact!!):\n", np.round(K3_true @ G_exact, 4))
print("True K3_true (WITH noise NV3) @ G_exact:\n", np.round((Spy3_true @ np.linalg.inv(Syy3_true + np.diag(NV3))) @ G_exact, 4))
print("True mu_xy:", np.round(my3, 4), "vs Beta-copula mu_xy:", np.round(cy[:, 0], 4))
print("True noise_var_xy:", np.round(NV3, 5), "vs Beta-copula:", np.round(nvar, 5))
