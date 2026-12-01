# WHY: Compute exact analytical post-ReLU 480x480 covariance of conv1's 5x3 stride-2 patch and evaluate analytical conv2 pre-ReLU fidelity for conv1-only vs conv1+conv2 adaptations.
import numpy as np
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

# Natural image analytical prior
R_rgb = np.array([[1.00, 0.88, 0.80], [0.88, 1.00, 0.90], [0.80, 0.90, 1.00]], dtype=float)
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
rho_b = r_bb / r_bb[0, 0]
r_nl_sp = rho_b**2

# Noisy gamma linear parameters (natural prior, exact Gauss-Hermite)
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
Sigma_u = r_bb[0, 0] * (A @ Sigma_rgb @ A.T)
row_sums = A.sum(axis=1)
s_fwd = np.zeros(3); d_fwd = np.zeros(3); var_noise_xy = np.zeros(3); var_nl_xy = np.zeros(3)
for c in range(3):
    u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
    std_u = np.sqrt(Sigma_u[c, c]) / 4.0
    a_beta = max(1.0, ((0.5 * row_sums[c])**2 / std_u**2 - 1.0) / 2.0)
    t = np.linspace(0.001, 0.999, 400)
    u_grid = u_lo + (u_hi - u_lo) * t
    pu = (t**(a_beta - 1)) * ((1 - t)**(a_beta - 1)); pu /= pu.sum()
    sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)
    v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
    y_mat = 0.5 * (2.0 * v_mat)**cam_gamma[c]
    xu_grid = 4.0 * (u_grid - 0.5); xy_mat = 4.0 * (y_mat - 0.5)
    Ey_u = xy_mat @ gh_p; Ey2_u = (xy_mat**2) @ gh_p
    mean_xy = np.sum(pu * Ey_u); var_xu = np.sum(pu * xu_grid**2)
    cov_xu_xy = np.sum(pu * xu_grid * Ey_u)
    s_fwd[c] = cov_xu_xy / var_xu
    d_fwd[c] = mean_xy
    var_noise_xy[c] = np.sum(pu * (Ey2_u - Ey_u**2))
    var_nl_xy[c] = np.sum(pu * (Ey_u - (s_fwd[c] * xu_grid + d_fwd[c]))**2)

D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
Corr_u = D_u_inv @ Sigma_u @ D_u_inv
Sigma_nl_rgb = np.outer(np.sqrt(var_nl_xy), np.sqrt(var_nl_xy)) * (Corr_u**2)
B_col = np.diag(s_fwd) @ A
B_col_inv = np.linalg.inv(B_col)

# Build 3x5 patch covariances for conv1
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
R_pp35 = np.array([[r_pp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35 = np.array([[r_pb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35 = np.array([[r_bb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_nl35 = np.array([[r_nl_sp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
C_pp35 = np.kron(Sigma_rgb, R_pp35)
C_py35 = np.kron(Sigma_rgb @ B_col.T, R_pb35)
C_yy35 = np.kron(B_col @ Sigma_rgb @ B_col.T, R_bb35) + np.kron(np.diag(var_noise_xy), np.eye(15)) + np.kron(Sigma_nl_rgb, R_nl35)

W1 = c1_w.reshape(32, 45)
T_pt = np.kron(B_col_inv.T, np.eye(15))
W1_pt = W1 @ T_pt.T
b1_pt = c1_b - W1_pt @ np.repeat(d_fwd, 15)

T_w35 = np.linalg.solve(C_yy35, C_py35.T)
W1_w35 = W1 @ T_w35.T
b1_w35 = c1_b - W1_w35 @ np.repeat(d_fwd, 15)

# Variance-matched 3x5 Wiener
v_true1 = np.einsum("ij,jk,ik->i", W1, C_pp35, W1)
v_w35_1 = np.einsum("ij,jk,ik->i", W1_w35, C_yy35, W1_w35)
vm_scale = np.sqrt(v_true1 / v_w35_1)
W1_w35_vm = W1_w35 * vm_scale[:, None]
b1_w35_vm = c1_b - W1_w35_vm @ np.repeat(d_fwd, 15)

# Now compute EXACT 480x480 pre-ReLU covariances for the 5x3 stride-2 conv1 grid!
# conv2_w has shape (64, 32, 5, 3), flattened in (c, ky, kx) order where ky in [-2..2], kx in [-1..1]
# Stride-2 image center of (ky, kx) is (2*ky, 2*kx).
# The 3x5 conv1 patch around (2*ky, 2*kx) covers image coords (2*ky + dy, 2*kx + dx).
# Note: all 15 patches lie inside image coords y in [-5..5] (11 rows), x in [-4..4] (9 cols) = 99 pixels!
grid_y = np.arange(-5, 6)  # 11
grid_x = np.arange(-4, 5)  # 9
img_pts = [(y, x) for y in grid_y for x in grid_x]  # 99 spatial points
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}

# Build 99x99 spatial covariances, then 297x297 (3*99) image covariances!
R_pp_big = np.array([[r_pp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_pb_big = np.array([[r_pb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_bb_big = np.array([[r_bb[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_nl_big = np.array([[r_nl_sp[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in img_pts] for (y1,x1) in img_pts])

C_pp_big = np.kron(Sigma_rgb, R_pp_big)  # (297, 297)
C_py_big = np.kron(Sigma_rgb @ B_col.T, R_pb_big)
C_yy_big = (np.kron(B_col @ Sigma_rgb @ B_col.T, R_bb_big)
            + np.kron(np.diag(var_noise_xy), np.eye(n_img))
            + np.kron(Sigma_nl_rgb, R_nl_big))

def build_conv1_grid_operator(W1_45):
    """Build linear matrix L of shape (480, 297) mapping 3x11x9 image patch -> 32x5x3 conv1 pre-ReLU grid."""
    # Output order: (ch in 0..31, ky in -2..2, kx in -1..1) matching c2_w.reshape(64, 480)
    W1_3d = W1_45.reshape(32, 3, 3, 5)
    L = np.zeros((32, 5, 3, 3, n_img), dtype=float)
    for iky, ky in enumerate([-2, -1, 0, 1, 2]):
        for ikx, kx in enumerate([-1, 0, 1]):
            for idy, dy in enumerate([-1, 0, 1]):
                for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                    pidx = pt_to_idx[(2*ky + dy, 2*kx + dx)]
                    L[:, iky, ikx, :, pidx] += W1_3d[:, :, idy, idx]
    return L.reshape(480, 3 * n_img)

def relu_moments_1d(mu, var):
    sig = np.sqrt(np.maximum(var, 1e-12))
    a = mu / sig
    phi = norm.pdf(a); Phi = norm.cdf(a)
    mean = mu * Phi + sig * phi
    sec = (mu**2 + var) * Phi + mu * sig * phi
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
        t = rho * uq
        om = 1.0 - t**2
        integ += wq * (1.0 - uq) * (inv_2pi / np.sqrt(om)) * np.exp(-0.5 * (a2 - 2.0*t*ab + b2) / om)
    return np.outer(sig1, sig2) * (I + (rho**2) * integ)

# True clean conv1 post-ReLU moments (480,) and (480, 480)
L_true = build_conv1_grid_operator(W1)
mu_z_true = np.repeat(c1_b, 15)  # E[x_p] = 0
Cov_z_true = L_true @ C_pp_big @ L_true.T
sig_z_true = np.sqrt(np.diag(Cov_z_true))
rho_z_true = Cov_z_true / np.outer(sig_z_true, sig_z_true)
mu_a_true, _ = relu_moments_1d(mu_z_true, np.diag(Cov_z_true))
Cov_a_true = relu_cov_exact(mu_z_true, sig_z_true, mu_z_true, sig_z_true, rho_z_true)

W2 = c2_w.reshape(64, 480)
v_z2_true = np.einsum("ij,jk,ik->i", W2, Cov_a_true, W2)
mu_z2_true = W2 @ mu_a_true + c2_b

print("True conv2 pre-ReLU stats: mean range=[%.2f, %.2f], std range=[%.2f, %.2f], med_std=%.2f" % (
    mu_z2_true.min(), mu_z2_true.max(), np.sqrt(v_z2_true).min(), np.sqrt(v_z2_true).max(), np.median(np.sqrt(v_z2_true))))

def eval_conv2(label, W1_cand, b1_cand, adapt_c2_lambdas=None):
    L_c = build_conv1_grid_operator(W1_cand)
    # Effective mean of z1_tilde = b1_cand + W1_cand @ E[x_y]
    mu_z_c_ch = b1_cand + W1_cand @ np.repeat(d_fwd, 15)
    mu_z_c = np.repeat(mu_z_c_ch, 15)
    Cov_z_cc = L_c @ C_yy_big @ L_c.T
    Cov_z_tc = L_true @ C_py_big @ L_c.T
    sig_z_c = np.sqrt(np.diag(Cov_z_cc))
    rho_cc = Cov_z_cc / np.outer(sig_z_c, sig_z_c)
    rho_tc = Cov_z_tc / np.outer(sig_z_true, sig_z_c)
    mu_a_c, _ = relu_moments_1d(mu_z_c, np.diag(Cov_z_cc))
    Cov_a_cc = relu_cov_exact(mu_z_c, sig_z_c, mu_z_c, sig_z_c, rho_cc)
    Cov_a_tc = relu_cov_exact(mu_z_true, sig_z_true, mu_z_c, sig_z_c, rho_tc)

    def report(sublabel, W2_use, b2_use):
        mu_c = W2_use @ mu_a_c + b2_use
        v_c = np.einsum("ij,jk,ik->i", W2_use, Cov_a_cc, W2_use)
        cov_tc = np.einsum("ij,jk,ik->i", W2, Cov_a_tc, W2_use)
        bias_sq = (mu_c - mu_z2_true)**2
        var_mse = v_z2_true - 2*cov_tc + v_c
        tot_rel_mse = (var_mse + bias_sq) / v_z2_true
        corr = cov_tc / np.sqrt(v_z2_true * v_c)
        std_rat = np.sqrt(v_c / v_z2_true)
        print(f"  {sublabel:34s}: corr={corr.mean():.4f} (min={corr.min():.4f}) | "
              f"relMSE={tot_rel_mse.mean():.4f} (bias={np.mean(bias_sq/v_z2_true):.4f}, var={np.mean(var_mse/v_z2_true):.4f}) | "
              f"std_rat={std_rat.mean():.3f} | ||dW2||/||W2||={np.linalg.norm(W2_use-W2)/np.linalg.norm(W2):.3f}")

    print(f"\n--- {label} ---")
    report("conv2 unmodified", W2, c2_b)
    # Bias-only correction in conv2
    b2_bc = c2_b + W2 @ (mu_a_true - mu_a_c)
    report("conv2 bias-corrected only", W2, b2_bc)

    if adapt_c2_lambdas is not None:
        # Per-channel scale + bias in conv2 (1 scalar per conv1 channel)
        # Optimal scale s_c minimizing E[(s_c a1_c - a1_true)^2]
        # Using diag blocks of Cov_a_tc / Cov_a_cc per channel:
        s_ch = np.zeros(32)
        for ch in range(32):
            sl = slice(ch*15, (ch+1)*15)
            s_ch[ch] = np.trace(Cov_a_tc[sl, sl]) / np.trace(Cov_a_cc[sl, sl])
        W2_sc = W2 * np.repeat(s_ch, 15)[None, :]
        b2_sc = c2_b + W2 @ mu_a_true - W2_sc @ mu_a_c
        report("conv2 per-ch scale + bias", W2_sc, b2_sc)

        for lam in adapt_c2_lambdas:
            # Trust-region MMSE: min E[||W2_t a_c - W2 a_t||^2] + lam ||W2_t - W2||_F^2
            W2_opt = (W2 @ Cov_a_tc + lam * W2) @ np.linalg.inv(Cov_a_cc + lam * np.eye(480))
            b2_opt = c2_b + W2 @ mu_a_true - W2_opt @ mu_a_c
            report(f"conv2 full MMSE (lam={lam:.3g})", W2_opt, b2_opt)

eval_conv2("0. Source unmodified", W1, c1_b)
eval_conv2("1. Pointwise B_col_inv", W1_pt, b1_pt, adapt_c2_lambdas=[0.05, 0.01])
eval_conv2("2. 3x5 Wiener MMSE", W1_w35, b1_w35, adapt_c2_lambdas=[0.1, 0.03, 0.01, 0.003, 0.001])
eval_conv2("3. 3x5 Wiener Variance-Matched", W1_w35_vm, b1_w35_vm, adapt_c2_lambdas=[0.1, 0.03, 0.01, 0.003])
