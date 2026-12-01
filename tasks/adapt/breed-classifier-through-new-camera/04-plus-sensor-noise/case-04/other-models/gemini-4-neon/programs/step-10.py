# WHY: Infer exact std_p from conv2 folded-BN bias/weight relationship, inspect deeper layer BN statistics, and compute exact bounded-[0,1] gamma Hermite statistics.
import math
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss

w1, b1 = W['conv1_w'], W['conv1_b']
w2, b2 = W['conv2_w'], W['conv2_b']
w3, b3 = W['conv3_w'], W['conv3_b']
w4, b4 = W['conv4_w'], W['conv4_b']
w5, b5 = W['conv5_w'], W['conv5_b']
w6, b6 = W['conv6_w'], W['conv6_b']

M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
blur = W['cam_blur']

# 1. Re-extract mu_xp and beta1 from conv1
w1_dc = w1.sum(axis=(2, 3))
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp  # E[z1_k] = beta1_k (since z1 = w1*x_p + b1, E[x_p] = mu_xp)

# Re-fit Model A relative shape (same as before)
N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])
W1m = w1.reshape(32, 45)

def build_Spp_A(params):
    beta, f0 = np.exp(params[0]), np.exp(params[1])
    s = np.array([1.0, np.exp(params[2]), np.exp(params[3])])
    r_rg, r_gb, r_rb = np.tanh(params[4]), np.tanh(params[5]), np.tanh(params[6])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None, None, None
    C_rgb = np.outer(s, s) * R_rgb
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    return C_rgb[c1_idx, c2_idx] * R_p[dh_idx, dw_idx], C_rgb, R_p

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 8000})
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA  # median = 1.0 -> corresponds to std_p = [0.275, 0.282, 0.280]

# 2. Check conv2_b vs -w2_dc @ E[ReLU(z1)] as a function of mult (where sig_z = mult * sig_z_unit)!
# Remember: b2 = beta2_bn - w2_dc @ mu_a1!
# Wait: E[ReLU(N(mu, sig^2))] = mu * Phi(mu/sig) + sig * phi(mu/sig)
w2_dc = w2.sum(axis=(2, 3))  # (64, 32)
print("=== 1. CONV2 FOLDED-BN SCALE INFERENCE (b2 = beta2 - w2_dc @ mu_a1) ===")
print("mult | std_p_mean | R^2(b2 vs -w2_dc@mu_a1) | slope_fit | intercept(beta2_mean) | resid_std")
for mult in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2]:
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    pred = -(w2_dc @ mu_a1)
    # Check both direct residual (b2 - pred) and best linear fit (slope * pred + intercept)
    A2 = np.column_stack([pred, np.ones(64)])
    c2, _, _, _ = np.linalg.lstsq(A2, b2, rcond=None)
    fit = A2 @ c2
    r2_val = 1.0 - np.sum((b2 - fit)**2) / np.sum((b2 - b2.mean())**2)
    resid_direct = b2 - pred
    std_pm = 0.25 * scaleA * mult * np.mean(np.sqrt(np.diag(C_rgbA)))
    print(f"{mult:4.2f} |   {std_pm:.4f}   |         {r2_val:.4f}          |   {c2[0]:+.4f}  |        {c2[1]:+.4f}         | direct={resid_direct.std():.4f}, fit={(b2-fit).std():.4f}")

# Also check deeper layers: b_l vs -w_l_dc @ ones!
print("\n=== 2. DEEPER LAYERS BIAS vs -SUM(W) CORRELATION ===")
for nm, w, b in [('conv2', w2, b2), ('conv3', w3, b3), ('conv4', w4, b4), ('conv5', w5, b5), ('conv6', w6, b6)]:
    s = -w.sum(axis=(1, 2, 3))
    c = np.corrcoef(s, b)[0, 1]
    sl, ic = np.polyfit(s, b, 1)
    print(f"  {nm}: corr(-sum_w, b) = {c:+.4f}, slope(~mean_act) = {sl:.4f}, intercept(~beta_bn) = {ic:+.4f}, std(b)={b.std():.4f}")

# 3. Check physical bounded [0,1] marginal (Beta distribution matching mu_p, std_p) vs Gaussian for u and gamma!
# Let's take std_p around the inferred scale (say mult=0.85 -> std_p ~ 0.237, or mult=0.90 -> 0.251)
print("\n=== 3. BOUNDED PHYSICAL MARGINAL (Beta on [0,1]) VS GAUSSIAN FOR GAMMA ===")
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)
S_p = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_b = np.fft.ifft2(S_p * H2d**2).real
print(f"Blur variance retention R_b(0,0) = {R_b[0,0]:.4f}")

from scipy.stats import beta as beta_dist
# For a physical image p in [0,1], u_c = 0.5 + sum_j M_cj (b_j - 0.5) lies in [u_min[c], u_max[c]].
# Let's model u_c on [u_min[c], u_max[c]] by a scaled Beta distribution matching exact mean mu_u[c] and std sig_u[c]!
row_sums = M.sum(axis=1)
u_min = 0.5 - 0.5 * row_sums
u_max = 0.5 + 0.5 * row_sums

ze, we = hermegauss(15); we /= np.sqrt(2 * np.pi)
zu, wu = hermegauss(41); wu /= np.sqrt(2 * np.pi)
u_fine = np.linspace(1e-4, 1 - 1e-4, 2000)

for mult in [0.85, 0.90]:
    C_rgb_p = (0.25 * scaleA * mult)**2 * C_rgbA
    mu_u = 0.5 + M @ (mu_p - 0.5)
    sig_u = np.sqrt(np.diag(M @ C_rgb_p @ M.T) * R_b[0, 0])
    print(f"\n--- mult={mult:.2f} (std_p={np.round(np.sqrt(np.diag(C_rgb_p)), 3)}, sig_u={np.round(sig_u, 4)}) ---")
    for c, nm in enumerate(['R', 'G', 'B']):
        # A. Clipped Gaussian on [u_min, u_max]
        ug = np.clip(mu_u[c] + sig_u[c] * zu, u_min[c], u_max[c])
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * ug)
        vg = np.clip(ug[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        xyg = (0.5 * (2.0 * vg)**gamma[c] - 0.5) / 0.25
        bar_g = xyg @ we; bar_g2 = (xyg**2) @ we
        m_g = wu @ bar_g; v_g = (wu @ bar_g2) - m_g**2; nv_g = wu @ (bar_g2 - bar_g**2)
        xu_g = (ug - 0.5) / 0.25
        cov_g = wu @ ((xu_g - wu @ xu_g) * (bar_g - m_g))
        slope_g = cov_g / (v_g - nv_g)  # noiseless linear slope xu/xy
        r2_lin_g = (cov_g**2) / (np.sum(wu * (xu_g - wu @ xu_g)**2) * (v_g - nv_g))

        # B. Scaled Beta on [u_min, u_max] matching (mu_u[c], sig_u[c])
        m_rel = (mu_u[c] - u_min[c]) / (u_max[c] - u_min[c])
        v_rel = (sig_u[c] / (u_max[c] - u_min[c]))**2
        # Beta(a, b): mean = a/(a+b) = m_rel, var = m*(1-m)/(a+b+1) = v_rel
        ab = m_rel * (1 - m_rel) / v_rel - 1.0
        a_b, b_b = m_rel * ab, (1 - m_rel) * ab
        pdf = beta_dist.pdf(u_fine, a_b, b_b)
        wb = pdf / pdf.sum()
        ub = u_min[c] + (u_max[c] - u_min[c]) * u_fine
        sig_eb = np.sqrt(noise[0]**2 + noise[1]**2 * ub)
        vb = np.clip(ub[:, None] + sig_eb[:, None] * ze[None, :], 0.0, 1.0)
        xyb = (0.5 * (2.0 * vb)**gamma[c] - 0.5) / 0.25
        bar_b = xyb @ we; bar_b2 = (xyb**2) @ we
        m_b = wb @ bar_b; v_b = (wb @ bar_b2) - m_b**2; nv_b = wb @ (bar_b2 - bar_b**2)
        xu_b = (ub - 0.5) / 0.25
        cov_b = wb @ ((xu_b - wb @ xu_b) * (bar_b - m_b))
        slope_b = cov_b / (v_b - nv_b)
        r2_lin_b = (cov_b**2) / (np.sum(wb * (xu_b - wb @ xu_b)**2) * (v_b - nv_b))

        print(f"  {nm} (Beta a={a_b:.2f}, b={b_b:.2f}):")
        print(f"    Gauss[u_min,u_max]: mean_xy={m_g:+.4f}, slope={slope_g:.4f}, lin_R2={r2_lin_g:.4f} (nl={100*(1-r2_lin_g):.2f}%), noise%={100*nv_g/v_g:.2f}%")
        print(f"    Beta [u_min,u_max]: mean_xy={m_b:+.4f}, slope={slope_b:.4f}, lin_R2={r2_lin_b:.4f} (nl={100*(1-r2_lin_b):.2f}%), noise%={100*nv_b/v_b:.2f}%")
