# WHY: Infer and cross-verify the true natural-image mean and spatial-color covariance (mu_p, C_pp) from the folded-BatchNorm weight structure of conv1 (32 ch) and conv2 (64 ch), using weights only.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

c1_w = W["conv1_w"]  # (32, 3, 3, 5)
c1_b = W["conv1_b"]  # (32,)
c2_w = W["conv2_w"]  # (64, 32, 5, 3)
c2_b = W["conv2_b"]  # (64,)
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)

# 1. Exact mean color from conv1_b vs W_dc (check residuals too!)
W_dc = c1_w.sum(axis=(2, 3))  # (32, 3)
X_dc = np.column_stack([np.ones(32), -W_dc])
coef, _, _, _ = np.linalg.lstsq(X_dc, c1_b, rcond=None)
beta1_est = c1_b + W_dc @ coef[1:]  # estimated BN beta_1
mu_xp_est = coef[1:]
print("=== 1. FOLDED-BN MEAN INFERENCE FROM CONV1 ===")
print(f"mu_xp = {np.round(mu_xp_est, 4)} (p_mean = {np.round(0.5 + 0.25*mu_xp_est, 4)})")
print(f"Implied BN beta1: mean={beta1_est.mean():+.4f}, std={beta1_est.std():.4f}, "
      f"range=[{beta1_est.min():+.4f}, {beta1_est.max():+.4f}]")

# 2. Fit low-DOF parametric C_pp = kron(Sigma_rgb, R_sp) to minimize std(log(sqrt(w_k^T C_pp w_k)))
# Try two clean physical spatial correlation models:
#   Model A: Stretched exponential r(d) = exp(-(d / L)^p) (only 2 spatial params: L, p!)
#   Model B: Power-law + anti-alias Gaussian rolloff: S(f) = (f^2 + f0^2)^(-a/2) * exp(-2*pi^2 * s_aa^2 * f^2)
#   Model C: Different spatial scale for luminance vs chrominance! (L_lum, p_lum, L_chr, p_chr)
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
dy_mat = np.array([[abs(y1 - y2) for (y2, x2) in pts35] for (y1, x1) in pts35], dtype=float)
dx_mat = np.array([[abs(x1 - x2) for (y2, x2) in pts35] for (y1, x1) in pts35], dtype=float)
dist_mat = np.sqrt(dy_mat**2 + dx_mat**2)

def make_Sigma_rgb(params):
    # params: [log_sR, log_sG, log_sB, atanh_rRG, atanh_rGB, atanh_rRB]
    s = np.exp(params[:3])
    # Cholesky parameterization for guaranteed PSD:
    # Easier: use s_R, s_G, s_B and correlations via Cholesky of correlation matrix
    c12 = np.tanh(params[3])
    c13 = np.tanh(params[4])
    c23_raw = np.tanh(params[5])
    # Build valid 3x3 correlation matrix via Cholesky:
    L = np.array([
        [1.0, 0.0, 0.0],
        [c12, np.sqrt(max(1.0 - c12**2, 1e-6)), 0.0],
        [c13, c23_raw * np.sqrt(max(1.0 - c13**2, 1e-6)),
         np.sqrt(max((1.0 - c13**2)*(1.0 - c23_raw**2), 1e-6))]
    ])
    R = L @ L.T
    return np.diag(s) @ R @ np.diag(s), R, s

# Model A: Stretched exponential r(d) = exp(-(d / L)^p), 6 RGB + 2 spatial = 8 params (scale fixed so mean sig=1)
def loss_modelA(theta):
    # theta[0..5] = RGB (with log_sG fixed=0 since overall scale is determined by mean(sig)=1? Wait: we WANT absolute scale too!)
    Sigma_rgb, R_rgb, s_rgb = make_Sigma_rgb(theta[:6])
    L = np.exp(theta[6])
    p = 0.2 + 1.8 / (1.0 + np.exp(-theta[7]))  # p in (0.2, 2.0)
    R_sp = np.exp(-((dist_mat / L) ** p))
    # Verify PSD (stretched exp for p<=2 in 2D is Bochner-valid PSD!)
    C_pp = np.kron(Sigma_rgb, R_sp)
    v = np.einsum("ij,jk,ik->i", W1, C_pp, W1)
    if np.any(v <= 0):
        return 1e6
    sigs = np.sqrt(v)
    # Note: minimize std(log sigs) only (scale-invariant) first, or check absolute scale!
    return np.std(np.log(sigs))

resA = minimize(loss_modelA, [0.0, 0.0, 0.0, 1.5, 1.3, 0.5, 2.5, 0.0], method="Nelder-Mead",
                options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-6})
# Rescale so mean(sigs) = 1.0 (since BN gamma is initialized at 1.0!)
Sigma_rgb_A, R_rgb_A, s_rgb_A = make_Sigma_rgb(resA.x[:6])
L_A = np.exp(resA.x[6])
p_A = 0.2 + 1.8 / (1.0 + np.exp(-resA.x[7]))
R_sp_A = np.exp(-((dist_mat / L_A) ** p_A))
C_pp_A = np.kron(Sigma_rgb_A, R_sp_A)
sigs_A = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp_A, W1))
scale_A = 1.0 / np.mean(sigs_A)
Sigma_rgb_A *= scale_A**2
s_rgb_A *= scale_A
C_pp_A *= scale_A**2
sigs_A *= scale_A

print("\n=== 2. MODEL A (STRETCHED EXP + RGB COV) FIT TO CONV1 BN ===")
print(f"std(log sig1) = {resA.fun:.5f} (range [{sigs_A.min():.3f}, {sigs_A.max():.3f}])")
print(f"Spatial: L={L_A:.3f}, p={p_A:.3f} -> lag1={np.exp(-(1/L_A)**p_A):.4f}, lag2={np.exp(-(2/L_A)**p_A):.4f}, lag4={np.exp(-(4/L_A)**p_A):.4f}")
print(f"RGB stds (in x_p space, assuming mean gamma_BN=1): {np.round(s_rgb_A, 4)} (in [0,1]: {np.round(s_rgb_A/4, 4)})")
print("RGB corr matrix:\n", np.round(R_rgb_A, 4))
print("Eigenvalues of R_sp_A (min):", np.linalg.eigvalsh(R_sp_A).min())

# Model C: Allow separate spatial correlation for Luminance vs Chrominance!
C_basis = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], dtype=float)
C_basis /= np.linalg.norm(C_basis, axis=1, keepdims=True)
def loss_modelC(theta):
    # Diagonal in rotated RGB or full Sigma_rgb + separate L_lum, p_lum, L_chr, p_chr
    Sigma_rgb, _, _ = make_Sigma_rgb(theta[:6])
    # Project Sigma_rgb into Lum (0) and Chroma (1,2) blocks
    S_lc = C_basis @ Sigma_rgb @ C_basis.T
    L_l = np.exp(theta[6]); p_l = 0.2 + 1.8 / (1.0 + np.exp(-theta[7]))
    L_c = np.exp(theta[8]); p_c = 0.2 + 1.8 / (1.0 + np.exp(-theta[9]))
    Rl = np.exp(-((dist_mat / L_l) ** p_l))
    Rc = np.exp(-((dist_mat / L_c) ** p_c))
    # Build C_pp in L/C space: Lum gets Rl, Chroma gets Rc, cross gets sqrt(Rl*Rc)
    Rlc = np.sqrt(Rl * Rc)
    C_lc = np.zeros((45, 45))
    for i in range(3):
        for j in range(3):
            R_ij = Rl if (i == 0 and j == 0) else (Rc if (i > 0 and j > 0) else Rlc)
            C_lc[i*15:(i+1)*15, j*15:(j+1)*15] = S_lc[i, j] * R_ij
    U = np.kron(C_basis.T, np.eye(15))
    C_pp = U @ C_lc @ U.T
    v = np.einsum("ij,jk,ik->i", W1, C_pp, W1)
    if np.any(v <= 0):
        return 1e6
    return np.std(np.log(np.sqrt(v)))

resC = minimize(loss_modelC, list(resA.x) + [resA.x[6], resA.x[7]], method="Nelder-Mead",
                options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-6})
print(f"\nModel C (separate Lum/Chroma spatial): std(log sig1) = {resC.fun:.5f} "
      f"(L_lum={np.exp(resC.x[6]):.2f}, p_lum={0.2+1.8/(1+np.exp(-resC.x[7])):.3f}, "
      f"L_chr={np.exp(resC.x[8]):.2f}, p_chr={0.2+1.8/(1+np.exp(-resC.x[9])):.3f})")

# === 3. ZERO-SHOT CROSS-CHECK ON ALL 64 CHANNELS OF CONV2!! ===
# Compute conv2 pre-ReLU mean and std under Model A (with mu_xp_est) vs our old (alpha=2, mu=0) prior!
grid_y = np.arange(-5, 6); grid_x = np.arange(-4, 5)
img_pts = [(y, x) for y in grid_y for x in grid_x]
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}
dist_big = np.array([[np.hypot(y1-y2, x1-x2) for (y2,x2) in img_pts] for (y1,x1) in img_pts])

L_true = np.zeros((32, 5, 3, 3, n_img), dtype=float)
for iky, ky in enumerate([-2, -1, 0, 1, 2]):
    for ikx, kx in enumerate([-1, 0, 1]):
        for idy, dy in enumerate([-1, 0, 1]):
            for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                L_true[:, iky, ikx, :, pt_to_idx[(2*ky+dy, 2*kx+dx)]] += c1_w[:, :, idy, idx]
L_true = L_true.reshape(480, 3 * n_img)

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

def check_conv2_bn(label, Sigma_rgb, R_sp_big, mu_xp):
    C_pp_big = np.kron(Sigma_rgb, R_sp_big)
    mu_z1_ch = c1_b + W_dc @ mu_xp
    mu_z1 = np.repeat(mu_z1_ch, 15)
    Cov_z1 = L_true @ C_pp_big @ L_true.T
    sig_z1 = np.sqrt(np.diag(Cov_z1))
    rho_z1 = Cov_z1 / np.outer(sig_z1, sig_z1)
    mu_a1, _ = relu_moments_1d(mu_z1, np.diag(Cov_z1))
    Cov_a1 = relu_cov_exact(mu_z1, sig_z1, mu_z1, sig_z1, rho_z1)
    mu_z2 = W2 @ mu_a1 + c2_b
    sig_z2 = np.sqrt(np.einsum("ij,jk,ik->i", W2, Cov_a1, W2))
    print(f"\n=== CONV2 BN CROSS-CHECK: {label} ===")
    print(f"  conv2 pre-ReLU mean: mean={mu_z2.mean():+.4f}, std={mu_z2.std():.4f}, range=[{mu_z2.min():+.3f}, {mu_z2.max():+.3f}]")
    print(f"  conv2 pre-ReLU std : mean={sig_z2.mean():.4f}, std(log)={np.std(np.log(sig_z2)):.4f}, range=[{sig_z2.min():.3f}, {sig_z2.max():.3f}]")
    # Compare raw c2_b spread vs compensated mu_z2 spread!
    print(f"  (vs raw conv2_b:     mean={c2_b.mean():+.4f}, std={c2_b.std():.4f}, range=[{c2_b.min():+.3f}, {c2_b.max():+.3f}])")
    print(f"  R^2 of c2_b explained by -W2 @ mu_a1: {1.0 - np.var(mu_z2)/np.var(c2_b):.4f}")

# Check Model A at overall scale=1.0 and a couple nearby scales (to pin down true global std of x_p!)
R_sp_big_A = np.exp(-((dist_big / L_A) ** p_A))
for sc in [0.85, 1.0, 1.15]:
    check_conv2_bn(f"Model A (scale={sc:.2f}, std_p={np.mean(s_rgb_A)*sc/4:.3f})", Sigma_rgb_A * sc**2, R_sp_big_A, mu_xp_est)

# Compare against our old alpha=2.0, mu=0 prior
M = 128; fy = np.fft.fftfreq(M); fx = np.fft.fftfreq(M); FY, FX = np.meshgrid(fy, fx, indexing="ij")
S_old = (FY**2 + FX**2 + (1/64)**2)**(-1.0); S_old /= np.mean(S_old); r_old = np.real(np.fft.ifft2(S_old))
R_sp_big_old = np.array([[r_old[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_rgb_old = np.array([[1.0, 0.88, 0.80], [0.88, 1.0, 0.90], [0.80, 0.90, 1.0]])
check_conv2_bn("Old prior (alpha=2.0, mu=0)", R_rgb_old, R_sp_big_old, np.zeros(3))
