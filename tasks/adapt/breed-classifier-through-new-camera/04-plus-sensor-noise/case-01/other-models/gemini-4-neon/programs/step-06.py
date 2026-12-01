# WHY: Compute (1) gamma linearization errors across dark/mid/bright tones, (2) per-channel activation-region gamma linearization for conv1 from weights only, and (3) exact analytical bivariate-normal post-ReLU covariance to evaluate conv1-only vs conv1+conv2 adaptation.
import numpy as np
from scipy.special import erf
from scipy.stats import norm

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]  # (32, 3, 3, 5)
c1_b = W["conv1_b"]  # (32,)
c2_w = W["conv2_w"]  # (64, 32, 5, 3)
c2_b = W["conv2_b"]  # (64,)

A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)

# === 1. Check linear inverse error on dark/mid/bright/colored uniform patches ===
# Using our UNB natural parameters from earlier: s_fwd=[0.4527, 0.6279, 0.5784], d_fwd=[-0.0120, -0.0250, -0.0261]
s_fwd = np.array([0.4527, 0.6279, 0.5784])
d_fwd = np.array([-0.0120, -0.0250, -0.0261])

print("=== 1. UNIFORM PATCH LINEAR INVERSION ERRORS (p in [0,1] -> x_p in [-2,2]) ===")
test_colors = [
    ("Black (Bombay) 0.10", [0.10, 0.10, 0.10]),
    ("Dark grey      0.20", [0.20, 0.20, 0.20]),
    ("Mid-dark       0.35", [0.35, 0.35, 0.35]),
    ("Mid-grey       0.50", [0.50, 0.50, 0.50]),
    ("Mid-bright     0.65", [0.65, 0.65, 0.65]),
    ("Bright         0.80", [0.80, 0.80, 0.80]),
    ("White (Samoyed)0.90", [0.90, 0.90, 0.90]),
    ("Warm brown(Aby)    ", [0.60, 0.35, 0.20]),
    ("Cream (Siamese)    ", [0.85, 0.80, 0.70]),
]
for label, p_rgb in test_colors:
    p = np.array(p_rgb)
    xp = 4.0 * (p - 0.5)
    u = 0.5 + A @ (p - 0.5)
    y = 0.5 * (2.0 * u) ** cam_gamma
    xy = 4.0 * (y - 0.5)
    # Linear inversion
    xu_hat = (xy - d_fwd) / s_fwd
    xp_hat = A_inv @ xu_hat
    p_hat = 0.5 + 0.25 * xp_hat
    # Local effective contrast gain: (d x_p_hat / d x_p) = A_inv @ diag(1/s_fwd) @ diag(dy/du) @ A
    dy_du = cam_gamma * (2.0 * u) ** (cam_gamma - 1.0)
    J_eff = A_inv @ np.diag(dy_du / s_fwd) @ A
    print(f"  {label}: p={np.round(p,2)} -> p_hat={np.round(p_hat,3)} (err={np.round(p_hat-p,3)}), "
          f"local_gain_diag={np.round(np.diag(J_eff),2)}")

# === 2. Per-channel activation-region conditional mean E[x_u | z_k > 0] ===
print("\n=== 2. PER-CHANNEL ACTIVATION REGION SHIFT E[x_u | z_k > 0] ===")
R_rgb = np.array([[1.0, 0.88, 0.80], [0.88, 1.0, 0.90], [0.80, 0.90, 1.0]])
Sigma_rgb = 1.0 * R_rgb
M = 128
fy = np.fft.fftfreq(M); fx = np.fft.fftfreq(M)
FY, FX = np.meshgrid(fy, fx, indexing="ij")
S_p = (FY**2 + FX**2 + (1.0/64.0)**2)**(-1.0)
S_p /= np.mean(S_p)
r_pp = np.real(np.fft.ifft2(S_p))
k1d = np.zeros(M); k1d[:6] = cam_blur[5:]; k1d[-5:] = cam_blur[:5]
K2d = np.outer(np.real(np.fft.fft(k1d)), np.real(np.fft.fft(k1d)))
r_pb = np.real(np.fft.ifft2(S_p * K2d))
r_bb = np.real(np.fft.ifft2(S_p * K2d**2))

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
R_pp35 = np.array([[r_pp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
C_pp35 = np.kron(Sigma_rgb, R_pp35)
# Cross-cov between center pixel x_u(0,0) (dim 3) and 3x5 patch x_p (dim 45)
r_pb_center = np.array([r_pb[(-y)%M, (-x)%M] for (y, x) in pts35])  # (15,)
C_u0_p35 = np.kron(A @ Sigma_rgb, r_pb_center[None, :])  # (3, 45)

W1 = c1_w.reshape(32, 45)
sig_z1 = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp35, W1))
cov_u0_z1 = C_u0_p35 @ W1.T  # (3, 32)
# E[x_u(0) | z_k > 0] = (cov_u0_z1[:, k] / sig_z1[k]) * phi(b_k/sig_z1[k]) / Phi(b_k/sig_z1[k])
z_thr = c1_b / sig_z1
mills = norm.pdf(z_thr) / norm.cdf(z_thr)  # E[Z | Z > -z_thr] for Z ~ N(0,1)
E_xu_active = (cov_u0_z1 / sig_z1[None, :]) * mills[None, :]  # (3, 32)
print("Channels with largest |E[x_u | z_k > 0]| (max norm across R,G,B):")
norms_shift = np.linalg.norm(E_xu_active, axis=0)
for idx in np.argsort(norms_shift)[::-1][:10]:
    u_act = 0.5 + 0.25 * E_xu_active[:, idx]
    local_s = cam_gamma * (2.0 * u_act)**(cam_gamma - 1.0)
    print(f"  ch {idx:2d}: sig_z={sig_z1[idx]:.3f}, b={c1_b[idx]:+.3f}, P(active)={norm.cdf(z_thr[idx]):.2f}, "
          f"E[x_u|act]={np.round(E_xu_active[:,idx],3)}, local_s/s_fwd={np.round(local_s/s_fwd, 3)}")

print(f"Median |E[x_u | act]| norm: {np.median(norms_shift):.4f}, max: {np.max(norms_shift):.4f}")

# === 3. Exact bivariate normal ReLU second moment formula ===
def relu_moments_gaussian(mu, var):
    """Exact E[ReLU(Z)] and Var(ReLU(Z)) for Z ~ N(mu, var)."""
    sig = np.sqrt(np.maximum(var, 1e-12))
    a = mu / sig
    phi = norm.pdf(a)
    Phi = norm.cdf(a)
    mean = mu * Phi + sig * phi
    sec = (mu**2 + var) * Phi + mu * sig * phi
    return mean, np.maximum(sec - mean**2, 1e-12)

def relu_cross_cov_matrix(mu1, sig1, mu2, sig2, rho_mat, n_quad=16):
    """Exact Cov(ReLU(X_i), ReLU(Y_j)) for jointly Gaussian X_i ~ N(mu1_i, sig1_i^2),
    Y_j ~ N(mu2_j, sig2_j^2) with correlation rho_mat[i, j].
    Uses Price's theorem: d/drho E[ReLU(X) ReLU(Y)] = sig1 * sig2 * P(X>0, Y>0; rho),
    integrated via Gauss-Legendre quadrature over t in [0, rho]!
    Wait: even faster! For t in [0, rho], P(X>0, Y>0; t) = Phi_2(a, b; t),
    and d/dt Phi_2(a, b; t) = phi_2(a, b; t) (exact bivariate normal PDF!).
    Integrating by parts:
      Cov(ReLU(X), ReLU(Y)) = sig1 * sig2 * int_0^rho Phi_2(a, b; t) dt
                            = sig1 * sig2 * [ rho * Phi_2(a, b; 0) + int_0^rho (rho - t) * phi_2(a, b; t) dt ]!
    CHECK THIS IDENTITY!!
    At t=0: Cov = 0.
    d/drho [ rho * Phi(a)*Phi(b) + int_0^rho (rho - t) phi_2(a, b; t) dt ]
      = Phi(a)*Phi(b) + int_0^rho phi_2(a, b; t) dt = Phi_2(a, b; rho)!!
    EXACT! NO bivariate CDF needed — ONLY elementary exp() via 16-pt Gauss-Legendre!!"""
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    # Map [-1, 1] -> [0, 1]: u = 0.5*(gl_x + 1), w = 0.5*gl_w
    u = 0.5 * (gl_x + 1.0)
    w = 0.5 * gl_w

    a = mu1 / sig1  # (N1,)
    b = mu2 / sig2  # (N2,)
    Phi_a = norm.cdf(a)
    Phi_b = norm.cdf(b)

    rho = np.clip(rho_mat, -0.999999, 0.999999)
    # Base term: rho * Phi(a) * Phi(b)
    I = rho * np.outer(Phi_a, Phi_b)
    # Integral: int_0^rho (rho - t) phi_2(a, b; t) dt = rho^2 * sum_q w_q * (1 - u_q) * phi_2(a, b; rho * u_q)
    a2 = a[:, None]**2
    b2 = b[None, :]**2
    ab = np.outer(a, b)
    inv_2pi = 1.0 / (2.0 * np.pi)
    integ = np.zeros_like(rho)
    for uq, wq in zip(u, w):
        t = rho * uq
        om_t2 = 1.0 - t**2
        phi2 = inv_2pi / np.sqrt(om_t2) * np.exp(-0.5 * (a2 - 2.0 * t * ab + b2) / om_t2)
        integ += wq * (1.0 - uq) * phi2
    I += (rho**2) * integ
    return np.outer(sig1, sig2) * I

# Quick sanity check on Price's theorem identity for rho -> 1 (variance):
m_test, v_test = relu_moments_gaussian(np.array([-0.5, 0.0, 0.5]), np.array([1.0, 2.0, 0.5]))
C_test = relu_cross_cov_matrix(np.array([-0.5, 0.0, 0.5]), np.sqrt([1.0, 2.0, 0.5]),
                               np.array([-0.5, 0.0, 0.5]), np.sqrt([1.0, 2.0, 0.5]), np.eye(3))
print("\nPrice's theorem sanity check max diff:", np.max(np.abs(np.diag(C_test) - v_test)))
