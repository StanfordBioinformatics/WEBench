# WHY: Pin down exact std_p from conv2_b, verify analytical post-ReLU conv1 covariance against conv2_w BN uniformity, and test lum/chroma spatial PSD separation (weights and camera equations only).
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist, norm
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

# 1. Exact mu_xp and beta1 from conv1
A1 = np.column_stack([-w1_dc, np.ones(32)])
sol1, _, _, _ = np.linalg.lstsq(A1, b1, rcond=None)
mu_xp = sol1[:3]
mu_p = 0.5 + 0.25 * mu_xp
beta1 = b1 + w1_dc @ mu_xp

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
dh_idx = np.array([[(coords[i][1] - coords[j][1]) % N_grid for j in range(45)] for i in range(45)])
dw_idx = np.array([[(coords[i][2] - coords[j][2]) % N_grid for j in range(45)] for i in range(45)])
c1_idx = np.array([[coords[i][0] for j in range(45)] for i in range(45)])
c2_idx = np.array([[coords[j][0] for j in range(45)] for i in range(45)])

# 2. Fit Model A (separable color x spatial) AND Model B (separate lum vs chroma spatial PSD)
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

# Model B: Eigendecompose C_rgb into Lum (v0 ~ [1,1,1]/sqrt3) and 2 Chroma modes with separate beta_chr!
def build_Spp_B(params):
    beta_l, f0_l, beta_c, f0_c = np.exp(params[0]), np.exp(params[1]), np.exp(params[2]), np.exp(params[3])
    s = np.array([1.0, np.exp(params[4]), np.exp(params[5])])
    r_rg, r_gb, r_rb = np.tanh(params[6]), np.tanh(params[7]), np.tanh(params[8])
    R_rgb = np.array([[1.0, r_rg, r_rb], [r_rg, 1.0, r_gb], [r_rb, r_gb, 1.0]])
    if np.linalg.eigvalsh(R_rgb).min() <= 1e-4:
        return None
    C_rgb = np.outer(s, s) * R_rgb
    evals, evecs = np.linalg.eigh(C_rgb)  # ascending; largest is luminance (index 2)
    C_lum = evals[2] * np.outer(evecs[:, 2], evecs[:, 2])
    C_chr = evals[0] * np.outer(evecs[:, 0], evecs[:, 0]) + evals[1] * np.outer(evecs[:, 1], evecs[:, 1])
    Sl = 1.0 / (f0_l**2 + r2)**(beta_l / 2.0); Sl /= Sl.mean()
    Sc = 1.0 / (f0_c**2 + r2)**(beta_c / 2.0); Sc /= Sc.mean()
    Rl = np.fft.ifft2(Sl).real
    Rc = np.fft.ifft2(Sc).real
    return C_lum[c1_idx, c2_idx] * Rl[dh_idx, dw_idx] + C_chr[c1_idx, c2_idx] * Rc[dh_idx, dw_idx]

resA = minimize(lambda p: 1e6 if build_Spp_A(p)[0] is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_A(p)[0])*W1m, axis=1))),
                [np.log(3.5), np.log(0.017), 0.0, 0.0, 1.7, 2.0, 1.3], method='Nelder-Mead', options={'maxiter': 10000})
resB = minimize(lambda p: 1e6 if build_Spp_B(p) is None else np.var(0.5*np.log(np.sum((W1m @ build_Spp_B(p))*W1m, axis=1))),
                [resA.x[0], resA.x[1], resA.x[0], resA.x[1], *resA.x[2:]], method='Nelder-Mead', options={'maxiter': 10000})

print("=== MODEL A vs MODEL B (separate lum/chroma PSD) ===")
print(f"Model A std(log sig_Z) = {np.sqrt(resA.fun):.4f} (beta={np.exp(resA.x[0]):.3f}, f0={np.exp(resA.x[1]):.5f})")
print(f"Model B std(log sig_Z) = {np.sqrt(resB.fun):.4f} (beta_l={np.exp(resB.x[0]):.3f}, f0_l={np.exp(resB.x[1]):.5f}, beta_c={np.exp(resB.x[2]):.3f}, f0_c={np.exp(resB.x[3]):.5f})")

# 4-fold CV for Model B
cvB = []
for fold in range(4):
    val_idx = np.arange(fold, 32, 4)
    tr_idx = np.setdiff1d(np.arange(32), val_idx)
    rf = minimize(lambda p: 1e6 if build_Spp_B(p) is None else np.var(0.5*np.log(np.sum((W1m[tr_idx] @ build_Spp_B(p))*W1m[tr_idx], axis=1))),
                  resB.x, method='Nelder-Mead', options={'maxiter': 5000})
    S_f = build_Spp_B(rf.x)
    cvB.append(np.std(0.5 * np.log(np.sum((W1m[val_idx] @ S_f) * W1m[val_idx], axis=1))))
print(f"Model B 4-fold CV std(log sig_Z) = {[round(x, 4) for x in cvB]}, mean = {np.mean(cvB):.4f}")

# 3. Pin down exact mult from conv2_b (where slope=1.000 and direct resid_std is minimized)
SppA, C_rgbA, R_pA = build_Spp_A(resA.x)
sig_zA = np.sqrt(np.sum((W1m @ SppA) * W1m, axis=1))
scaleA = 1.0 / np.median(sig_zA)
sig_z_unit = sig_zA * scaleA

def b2_resid(mult):
    sz = mult * sig_z_unit
    t = beta1 / sz
    mu_a1 = beta1 * ndtr(t) + sz * np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    pred = -(w2_dc @ mu_a1)
    # b2 = pred + beta2_bn; beta2_bn has mean ~ -0.06
    return np.var(b2 - pred)

res_m = minimize(lambda x: b2_resid(x[0]), [0.88], method='Nelder-Mead')
mult_opt = res_m.x[0]
C_rgb_p = (0.25 * scaleA * mult_opt)**2 * C_rgbA
C_rgb_xp = C_rgb_p / (0.25**2)
std_p_opt = np.sqrt(np.diag(C_rgb_p))
print(f"\n=== EXACT PINNED SCALE FROM conv2_b ===")
print(f"mult_opt = {mult_opt:.4f} -> std_p = {np.round(std_p_opt, 4)}, direct resid_std = {np.sqrt(res_m.fun):.4f}")

# 4. DOUBLE CHECK: Compute exact analytical 480x480 covariance of clean ReLU(z1) on the 5x3 conv2 patch,
# and check Var(conv2_w[m] * ReLU(z1)) across all 64 conv2 channels!
# Notice: conv1 has stride 2, conv2 has kernel 5x3 -> spatial offsets in conv1 output are (dh2, dw2) in [-2..2]x[-1..1],
# which correspond to pixel offsets (2*dh2, 2*dw2) in input image!
# First compute exact pre-activation cross-covariance Cov(z1_k1(0,0), z1_k2(dh2, dw2)) for dh2 in -4..4, dw2 in -2..2!
print("\n=== DOUBLE CHECK: ANALYTICAL conv2 FOLDED-BN VARIANCE UNIFORMITY ===")
# Exact formula for Cov(ReLU(U), ReLU(V)) where U ~ N(m1, s1^2), V ~ N(m2, s2^2), corr = rho!
# Wait: E[ReLU(U)*ReLU(V)] can be computed super accurately via Mehler's formula on 1D Hermite expansion of ReLU(m + s*z)!!
# Let's check! For ReLU(m + s*z), Hermite coefficients h_n(m/s) are EXACT CLOSED FORM:
#   h_0 = s * (t*Phi(t) + phi(t)), t = m/s
#   h_1 = s * Phi(t)
#   h_n = s * phi(t) * (-1)^n * He_{n-2}(t) / sqrt(n!)  for n >= 2 !!
# Let's verify this closed-form Hermite identity against quadrature first!
z_q, w_q = hermegauss(51); w_q /= np.sqrt(2 * np.pi)
N_h_relu = 16
He_q = np.zeros((N_h_relu + 1, len(z_q)))
He_q[0] = 1.0; He_q[1] = z_q
for n in range(2, N_h_relu + 1):
    He_q[n] = z_q * He_q[n-1] - (n - 1) * He_q[n-2]
fact_r = np.array([math.factorial(n) for n in range(N_h_relu + 1)], dtype=float)
psi_q = He_q / np.sqrt(fact_r)[:, None]

def relu_hermite_coeffs(mu, sig, N_max=16):
    # Returns c[0..N_max] such that ReLU(mu + sig*z) = sum_{n=0}^{N_max} c[n] * psi_n(z)
    # where psi_n = He_n / sqrt(n!) is orthonormal!
    t = mu / sig
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    c = np.zeros(N_max + 1)
    c[0] = sig * (t * Phi_t + phi_t)
    c[1] = sig * Phi_t
    # For n >= 2: <ReLU(t+z), He_n(z)> = phi(t) * He_{n-2}(-t) = phi(t) * (-1)^n * He_{n-2}(t)
    # Let's compute He_m(-t) directly:
    He_mt = np.zeros(N_max)
    He_mt[0] = 1.0
    if N_max > 1:
        He_mt[1] = -t
    for m in range(2, N_max):
        He_mt[m] = (-t) * He_mt[m-1] - (m - 1) * He_mt[m-2]
    for n in range(2, N_max + 1):
        c[n] = sig * phi_t * He_mt[n - 2] / np.sqrt(fact_r[n])
    return c

# Quick self-test of relu_hermite_coeffs at mu=-0.2, sig=1.1, rho=0.7
c_test = relu_hermite_coeffs(-0.2, 1.1, 16)
# Compare sum_{n=1}^16 c_n^2 against exact Var(ReLU(N(-0.2, 1.1^2)))
t0 = -0.2 / 1.1
m0 = 1.1 * (t0 * ndtr(t0) + np.exp(-0.5 * t0**2) / np.sqrt(2*np.pi))
e2_0 = (0.2**2 + 1.1**2) * ndtr(t0) + (-0.2) * 1.1 * np.exp(-0.5 * t0**2) / np.sqrt(2*np.pi)
var_exact = e2_0 - m0**2
var_herm = np.sum(c_test[1:]**2)
print(f"ReLU Hermite self-test (N=16): exact_var={var_exact:.6f}, herm_var={var_herm:.6f}, rel_err={abs(var_exact-var_herm)/var_exact:.2e}")

# Compute exact clean pre-activation cov Cov(z1_k1(h1,w1), z1_k2(h2,w2)) for conv2's 5x3 patch!
# conv2 patch positions: k in 0..31, ph in -2..2, pw in -1..1 -> 480 dims
# Wait: spatial shift in pixel coords is (2*(ph1-ph2), 2*(pw1-pw2))
S_p_fft = np.maximum(np.fft.fft2(R_pA).real, 0.0)
R_p_c = np.fft.ifft2(S_p_fft).real

# Compute W1 @ Sigma_pp(shift) @ W1^T for every unique shift (2*dh2, 2*dw2) with dh2 in -4..4, dw2 in -2..2!
# Even faster: precompute for shift (sh, sw):
cov_z1_shift = {}
for dh2 in range(-4, 5):
    for dw2 in range(-2, 3):
        sh, sw = 2 * dh2, 2 * dw2
        dh_s = (dh_idx + sh) % N_grid
        dw_s = (dw_idx + sw) % N_grid
        Spp_s = C_rgb_xp[c1_idx, c2_idx] * R_p_c[dh_s, dw_s]
        cov_z1_shift[(dh2, dw2)] = W1m @ Spp_s @ W1m.T  # (32, 32)

sig_z1 = np.sqrt(np.diag(cov_z1_shift[(0, 0)]))
# Precompute Hermite coefficients for all 32 clean conv1 channels
H_c1 = np.array([relu_hermite_coeffs(beta1[k], sig_z1[k], 16) for k in range(32)])  # (32, 17)
# Exact variance correction for diagonal (rho=1) since finite N=16 misses 0.01% of corner
var_a1_exact = np.zeros(32)
for k in range(32):
    t = beta1[k] / sig_z1[k]
    phi_t = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
    Phi_t = ndtr(t)
    m_k = sig_z1[k] * (t * Phi_t + phi_t)
    e2_k = (beta1[k]**2 + sig_z1[k]**2) * Phi_t + beta1[k] * sig_z1[k] * phi_t
    var_a1_exact[k] = e2_k - m_k**2

# Build 480x480 covariance of clean a1 on conv2's 5x3 patch (order: k, ph, pw matching w2 shape (64, 32, 5, 3))
pos2 = [(k, ph, pw) for k in range(32) for ph in range(-2, 3) for pw in range(-1, 2)]
# Build via block-vectorized loop over (ph1, pw1, ph2, pw2)
Sigma_a1 = np.zeros((32, 5, 3, 32, 5, 3))
for i_h, ph1 in enumerate(range(-2, 3)):
    for i_w, pw1 in enumerate(range(-1, 2)):
        for j_h, ph2 in enumerate(range(-2, 3)):
            for j_w, pw2 in enumerate(range(-1, 2)):
                C_z = cov_z1_shift[(ph1 - ph2, pw1 - pw2)]  # (32, 32)
                rho = np.clip(C_z / np.outer(sig_z1, sig_z1), -1.0, 1.0)
                # Mehler sum over n=1..16:
                C_a = np.zeros((32, 32))
                rho_pow = rho.copy()
                for n in range(1, 17):
                    C_a += np.outer(H_c1[:, n], H_c1[:, n]) * rho_pow
                    rho_pow = rho_pow * rho
                if ph1 == ph2 and pw1 == pw2:
                    np.fill_diagonal(C_a, var_a1_exact)
                Sigma_a1[:, i_h, i_w, :, j_h, j_w] = C_a

Sigma_a1_mat = Sigma_a1.reshape(480, 480)
W2m = w2.reshape(64, 480)
var_z2 = np.sum((W2m @ Sigma_a1_mat) * W2m, axis=1)
sig_z2 = np.sqrt(np.maximum(var_z2, 1e-12))
print(f"Analytical conv2 pre-act sig_z2 across 64 channels:")
print(f"  min={sig_z2.min():.3f}, median={np.median(sig_z2):.3f}, max={sig_z2.max():.3f}, std(log sig_z2)={np.std(np.log(sig_z2)):.4f}")
print(f"  Compare to raw w2 L2 norm: min={np.linalg.norm(W2m,axis=1).min():.3f}, max={np.linalg.norm(W2m,axis=1).max():.3f}, std(log norm)={np.std(np.log(np.linalg.norm(W2m,axis=1))):.4f}")
