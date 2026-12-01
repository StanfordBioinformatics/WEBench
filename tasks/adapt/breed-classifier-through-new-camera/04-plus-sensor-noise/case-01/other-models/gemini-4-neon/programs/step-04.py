# WHY: Inspect layers conv2..fc2 and analytically quantify (1) noisy gamma inversion and (2) 3x5 Wiener deconvolution fidelity on conv1_w from weights and camera equations only.
import numpy as np
from scipy.special import erf

print("=== 1. INSPECT CONV2..FC2 STRUCTURE ===")
for name in ["conv2", "conv3", "conv4", "conv5", "conv6", "fc1", "fc2"]:
    w = W[name + "_w"]
    b = W[name + "_b"]
    mat = w.reshape(w.shape[0], -1)
    s = np.linalg.svd(mat, compute_uv=False)
    print(f"{name:6s} w={str(w.shape):16s} s_max={s[0]:.3f} s_med={np.median(s):.3f} s_min={s[-1]:.3f} "
          f"rank99={np.sum(np.cumsum(s**2)/np.sum(s**2) < 0.99)+1}/{len(s)} "
          f"b_range=[{b.min():+.2f},{b.max():+.2f}]")

# Check conv2 spatial energy along 5x3
c2_w = W["conv2_w"]  # (64, 32, 5, 3)
print("\nconv2 spatial energy along H (5):", np.round(np.sum(c2_w**2, axis=(0,1,3))/np.sum(c2_w**2), 3))
print("conv2 spatial energy along W (3):", np.round(np.sum(c2_w**2, axis=(0,1,2))/np.sum(c2_w**2), 3))

# Check fc2_w and fc2_b
print("\nfc2_b:", np.round(W["fc2_b"], 4))
print("fc2_w row norms:", np.round(np.linalg.norm(W["fc2_w"], axis=1), 4))

print("\n=== 2. EXACT NUMERICAL ANALYSIS OF NOISY GAMMA STAGE u -> v -> y ===")
cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_noise = W["cam_noise"]
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)

# Analyze 1D scalar channel u -> v = clip(u + e*sig(u), 0, 1) -> y = 0.5*(2v)^gamma
# Under several analytical priors for natural photograph pixel p in [0, 1]:
# Note: b = blur(p) has narrower variance than p!
# For p ~ Beta(a, a) on [0,1] (mean 0.5):
#   a=1: Uniform[0,1], std(p)=0.289 (in x: 1.155)
#   a=1.5: std(p)=0.250 (in x: 1.000) -- typical natural image marginal!
#   a=2.0: std(p)=0.224 (in x: 0.894)
# After sigma=1.0 blur on 1/f^2 natural image, std(b) ~ 0.85 * std(p) ~ 0.21-0.24
# And u_c - 0.5 = sum_j A_{cj} (b_j - 0.5). Since R,G,B are strongly correlated (rho ~ 0.85-0.9),
# std(u_c) ≈ (row_sum_c) * std(b) (slightly less due to imperfect RGB correlation).
row_sums = A.sum(axis=1)
# Compute exact conditional moments E[y|u], E[y^2|u], E[u|y] by Gauss-Hermite quadrature!
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)

for prior_name, std_b in [("broad (std_b=0.25)", 0.25), ("natural (std_b=0.21)", 0.21), ("narrow (std_b=0.17)", 0.17)]:
    print(f"\n--- Prior: {prior_name} ---")
    alphas = np.zeros(3)
    betas = np.zeros(3)
    noise_x_vars = np.zeros(3)
    for c, cn in enumerate(["R", "G", "B"]):
        # Analytical Beta(a, a) prior for u_c mapped to [u_min, u_max] or truncated Gaussian on [u_min, u_max]
        u_lo = 0.5 - 0.5 * row_sums[c]
        u_hi = 0.5 + 0.5 * row_sums[c]
        # Effective std of u_c assuming RGB corr = 0.85:
        R_rgb = np.array([[1.0, 0.88, 0.80], [0.88, 1.0, 0.90], [0.80, 0.90, 1.0]])
        std_u = std_b * np.sqrt(A[c] @ R_rgb @ A[c])
        # Use a clean Beta distribution on [u_lo, u_hi] matching mean 0.5 and std_u
        half_span = 0.5 * row_sums[c]
        # For Beta(a, a) on [-h, h], var = h^2 / (2a + 1) => a = (h^2 / var - 1) / 2
        a_beta = max(1.0, (half_span**2 / std_u**2 - 1.0) / 2.0)
        # Quadrature over u in (u_lo, u_hi)
        t = np.linspace(0.001, 0.999, 400)
        du = (u_hi - u_lo) * (t[1] - t[0])
        u_grid = u_lo + (u_hi - u_lo) * t
        pu = (t**(a_beta - 1)) * ((1 - t)**(a_beta - 1))
        pu /= pu.sum()
        # Exact moments via Gauss-Hermite over sensor noise e
        sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)  # (400,)
        v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)  # (400, 31)
        y_mat = 0.5 * (2.0 * v_mat)**cam_gamma[c]  # (400, 31)
        # In x-space: x_u = 4(u - 0.5), x_y = 4(y - 0.5)
        xu_grid = 4.0 * (u_grid - 0.5)
        xy_mat = 4.0 * (y_mat - 0.5)
        # E[x_y], E[x_y^2], E[x_u * x_y], E[x_u^2], E[Var(x_y | u)]
        Ey_given_u = xy_mat @ gh_p
        Ey2_given_u = (xy_mat**2) @ gh_p
        Var_y_given_u = Ey2_given_u - Ey_given_u**2

        mean_xy = np.sum(pu * Ey_given_u)
        var_xy = np.sum(pu * Ey2_given_u) - mean_xy**2
        cov_xu_xy = np.sum(pu * xu_grid * Ey_given_u)  # mean_xu = 0
        var_xu = np.sum(pu * xu_grid**2)
        mean_var_y_given_u = np.sum(pu * Var_y_given_u)

        # 1) Best affine fit x_u_hat = alpha * x_y + beta (MMSE)
        alpha_mmse = cov_xu_xy / var_xy
        beta_mmse = -alpha_mmse * mean_xy
        mse_mmse = var_xu - cov_xu_xy**2 / var_xy

        # 2) Unbiased linear regression of x_y on x_u: x_y = s * x_u + d + resid
        #    Inverted: x_u_hat_unb = (x_y - d) / s
        s_fwd = cov_xu_xy / var_xu
        d_fwd = mean_xy
        alpha_unb = 1.0 / s_fwd
        beta_unb = -d_fwd / s_fwd
        # Variance of residual r = x_u_hat_unb - x_u = (x_y - d - s*x_u)/s
        # Decompose into (a) gamma nonlinearity residual and (b) sensor noise
        nonlin_var_xy = np.sum(pu * (Ey_given_u - (s_fwd * xu_grid + d_fwd))**2)
        nonlin_std_xu = np.sqrt(nonlin_var_xy) / s_fwd
        noise_std_xu = np.sqrt(mean_var_y_given_u) / s_fwd
        tot_err_unb = np.sqrt(nonlin_std_xu**2 + noise_std_xu**2)
        print(f"  {cn} (std_xu={np.sqrt(var_xu):.3f}, a={a_beta:.2f}): "
              f"UNB alpha={alpha_unb:.4f} beta={beta_unb:+.4f} "
              f"(nonlin_std={nonlin_std_xu:.4f}, noise_std={noise_std_xu:.4f}, tot={tot_err_unb:.4f}) | "
              f"MMSE alpha={alpha_mmse:.4f} beta={beta_mmse:+.4f} (rmse={np.sqrt(mse_mmse):.4f})")
