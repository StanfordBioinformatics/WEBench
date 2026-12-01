# WHY: Audit the exact magnitude and sign of our Beta-copula quadratic gamma target (Wq_p - Wq_y) vs the exact physical inverse-gamma residual r_cam(y) across intensities, and diagnose the bright-image overshoot (weights and camera equations only).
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
Minv = np.linalg.inv(M)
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

# 1. Exact check on 3D camera quadrature: what is the TRUE 2nd-order Hermite coefficient of
#    (x_p - K_dc @ (x_y - mu_xy) - mu_xp) vs what Beta-copula (cp2 - K_dc @ cy2) claimed?!
# Remember: in a true linear camera (gamma = [1,1,1]), x_p - M^{-1} x_u = 0 IDENTICALLY!
# Let's check what Beta-copula (cp2 - M^{-1} cu2) gives for a LINEAR camera (gamma = [1,1,1])!!
S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_b = np.fft.ifft2(S_p * H2d**2).real
mu_u = 0.5 + M @ (mu_p - 0.5)
C_rgb_u_sp = M @ C_rgb_p @ M.T
sig_u = np.sqrt(np.diag(C_rgb_u_sp) * R_b[0, 0])
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums; u_max = 0.5 + 0.5 * row_sums

zu, wu = hermegauss(61); wu /= np.sqrt(2 * np.pi)
ze, we = hermegauss(17); we /= np.sqrt(2 * np.pi)
psi2 = (zu**2 - 1.0) / np.sqrt(2.0)
Phi_zu = np.clip(ndtr(zu), 1e-12, 1.0 - 1e-12)

cp1 = np.zeros(3); cp2 = np.zeros(3)
cu1 = np.zeros(3); cu2 = np.zeros(3)
cy1 = np.zeros(3); cy2 = np.zeros(3)
cy_gam_only_2 = np.zeros(3)

for c in range(3):
    ab_p = mu_p[c] * (1 - mu_p[c]) / (std_p[c]**2) - 1.0
    xp_pts = (beta_dist.ppf(Phi_zu, mu_p[c]*ab_p, (1-mu_p[c])*ab_p) - 0.5) / 0.25
    cp1[c] = wu @ (xp_pts * zu); cp2[c] = wu @ (xp_pts * psi2)

    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu_pts = (u_pts - 0.5) / 0.25
    cu1[c] = wu @ (xu_pts * zu); cu2[c] = wu @ (xu_pts * psi2)

    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    cy1[c] = wu @ (bar_xy * zu); cy2[c] = wu @ (bar_xy * psi2)

    # Pure gamma curvature: regress xu_pts onto [1, bar_xy], then project residual r_u = xu - (a*bar_xy + c) onto psi2!
    # r_u(z) = xu(z) - a_c * bar_xy(z) - c_c is the EXACT physical inverse-gamma residual in x_u space!!
    mxu = wu @ xu_pts; mxy = wu @ bar_xy
    a_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (bar_xy - mxy)**2)
    r_u = (xu_pts - mxu) - a_c * (bar_xy - mxy)
    cy_gam_only_2[c] = wu @ (r_u * psi2)

print("=== AUDIT: FAKE BETA-COPULA SKEWNESS ARTIFACT vs TRUE PHYSICAL GAMMA RESIDUAL ===")
print("1. Linear-camera sanity check (should be ZERO!): cp2 - M^{-1} cu2 =", np.round(cp2 - Minv @ cu2, 4))
print("   cp2 (p Beta skewness):       ", np.round(cp2, 4))
print("   M^{-1} cu2 (u Beta skewness):", np.round(Minv @ cu2, 4))
print("   LOOK AT BLUE: cp2[B]=+0.1104 vs (M^{-1} cu2)[B]=+0.0725 -> FAKE +0.038 BLUE CURVATURE EVEN WITH GAMMA=1!!")

# 2. Compare TRUE physical residual in x_p space: M^{-1} @ r_u vs Beta-copula (cp2 - W1c_dc @ cy2)!
c9 = np.load('/work/cand9_mix_b2b3.npz')
c11 = np.load('/work/cand11_c9_steinU.npz')
c12 = np.load('/work/cand12_lm_b2b3.npz')
c13 = np.load('/work/cand13_lm_steinU.npz')

W1_c9_dc = c9['conv1_w'].sum(axis=(2, 3))
W1_c12_dc = c12['conv1_w'].sum(axis=(2, 3))

# For a solid neutral grey image p = [t, t, t], compare EXACT clean DC pre-act vs cand9 DC pre-act vs cand11!
# Wait: pure camera equation check on DC vector (no network run, just comparing 3-element RGB vectors!)
# Let's check in RGB space: exact x_p = [(t-0.5)/0.25]*3, exact x_y = (0.5*(2*(0.5+M(p-0.5)))^gamma - 0.5)/0.25!
# What is the EXACT residual in x_u: r_u_exact(u) = x_u - (a_c * x_y + c_c)?
print("\n2. TRUE physical gamma quadratic coeff in x_u (r_u projected on psi2):", np.round(cy_gam_only_2, 4))
print("   Mapped to x_p via M^{-1} @ r_u_2:                                 ", np.round(Minv @ cy_gam_only_2, 4))
print("   Compare to what Beta-copula (cp2 - M^{-1}*(du/dy)*cy2) used:      ", np.round(cp2 - Minv @ (np.array([2.439, 2.264, 1.486]) * cy2), 4))
print("   RATIO (Beta-copula / True physical) per channel (R, G, B):        ",
      np.round((cp2 - Minv @ (np.array([2.439, 2.264, 1.486]) * cy2)) / (Minv @ cy_gam_only_2), 3))

# 3. ALSO check the exact variance & norm of cand11's W2_c11 vs W2 on solid white vs solid black vs neutral!
# Look at what U_c9 did to mean(a1) on bright vs dark:
# Remember: when we added U_c9 in cand11, we computed:
#   b2_c11 = b2 + w2_dc @ (muat_c9_ex - (I + U_c9) @ muah_c9_ex)
#   b3_c11 = compute_b3(W2_c11, b2_c11, Stt_c9s, Shh_c9s, ...)  <-- CHECK b3_c11 - b3!!
print("\n3. CHECK BIAS SHIFTS IN cand9, cand11, cand12, cand13, cand14, cand15:")
for nm, d in [('cand9 ', c9), ('cand11', c11), ('cand12', c12), ('cand13', c13),
              ('cand14', np.load('/work/cand14_c9_conv2vm.npz')),
              ('cand15', np.load('/work/cand15_lm_conv2vm_steinU.npz'))]:
    db2 = d['conv2_b'] - W['conv2_b']
    db3 = d['conv3_b'] - W['conv3_b']
    print(f"  {nm}: db2 mean={db2.mean():+.4f} std={db2.std():.4f} l2={np.linalg.norm(db2):.3f} | db3 mean={db3.mean():+.4f} std={db3.std():.4f} l2={np.linalg.norm(db3):.3f}")

# 4. CHECK 3D EXACT CAMERA QUADRATURE FOR TRUE QUAD RESIDUAL OF (x_p - K_dc @ x_y)!!
# Use exact 3D Beta-copula or exact 3D clipped Gaussian p -> u = 0.5 + M(p - 0.5) -> y = gamma(u+e)!
# WAIT A SECOND! Look at why r_u = x_u - (a * x_y + c) IS EXACT EVEN FOR ANY DISTRIBUTION OF p!!
# Because x_u = M x_b = M (H * x_p) IS AN EXACT LINEAR FUNCTION OF x_p!
# So:  x_b = M^{-1} x_u = M^{-1} (a * x_y + c) + M^{-1} r_u(x_y)  IDENTICALLY FOR EVERY PIXEL!!
# NO Beta-skewness mismatch between p and u AT ALL!!
# Let's verify how accurate the 2nd-order Hermite approximation r_u(Z_u) ≈ cy_gam_only_2 * psi2(Z_u) is!
print("\n4. ACCURACY OF 1-TERM QUADRATIC APPROXIMATION r_u ≈ c2 * psi2(Z_u) FOR EXACT INVERSE GAMMA:")
for c, nm in enumerate(['R', 'G', 'B']):
    m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
    v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
    ab_u = m_rel * (1 - m_rel) / v_rel - 1.0
    u_pts = u_min[c] + (u_max[c] - u_min[c]) * beta_dist.ppf(Phi_zu, m_rel*ab_u, (1-m_rel)*ab_u)
    xu_pts = (u_pts - 0.5) / 0.25
    sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
    v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
    xy_grid = (0.5 * (2.0 * v_grid)**gamma[c] - 0.5) / 0.25
    bar_xy = xy_grid @ we
    mxu = wu @ xu_pts; mxy = wu @ bar_xy
    a_c = (wu @ ((xu_pts - mxu) * (bar_xy - mxy))) / (wu @ (bar_xy - mxy)**2)
    r_u = (xu_pts - mxu) - a_c * (bar_xy - mxy)
    r2_var = wu @ (r_u**2)
    c2_r = wu @ (r_u * psi2)
    psi3 = (zu**3 - 3*zu) / np.sqrt(6.0)
    c3_r = wu @ (r_u * psi3)
    print(f"  {nm}: std(r_u)={np.sqrt(r2_var):.4f} | psi2 captures {100*c2_r**2/r2_var:.1f}% (c2={c2_r:+.4f}), psi3 captures {100*c3_r**2/r2_var:.1f}% (c3={c3_r:+.4f})")
