# WHY: Inspect conv1_b residuals and deeper-layer structure, compute exact Mehler-Wiener conv1 at the true dataset mean mu_p, compare global vs half-space linearization, and analytically test how well existing conv1 ReLU channels span the quadratic Green gamma residual.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3)) # (32, 3)
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x
print("=== 1. CONV1 UNFOLDED BN SHIFT beta1 = c1b + w_dc @ mu_x ===")
print(f"mu_p = {np.round(mu_p, 4)}, mu_x = {np.round(mu_x, 4)}")
print(f"beta1_bn: mean={beta1_bn.mean():+.4f}, std={beta1_bn.std():.4f}, min={beta1_bn.min():+.4f}, max={beta1_bn.max():+.4f}")

# Check conv2..conv6 biases vs DC sums of their weights!
print("\n=== 2. DEEPER LAYERS STRUCTURAL CHECK ===")
for name_w, name_b in [('conv2_w','conv2_b'), ('conv3_w','conv3_b'), ('conv4_w','conv4_b'), ('conv5_w','conv5_b'), ('conv6_w','conv6_b')]:
    ww = W[name_w]
    bb = W[name_b]
    dc_sum = ww.sum(axis=(1, 2, 3))
    corr_b_dc = np.corrcoef(bb, -dc_sum)[0, 1]
    print(f"{name_w:8s}: shape={str(ww.shape):16s} b_mean={bb.mean():+.3f} b_std={bb.std():.3f} corr(b, -sum_w)={corr_b_dc:+.4f}")

# Check conv4 (residual block with 4 groups): weight norms per group
c4w = W['conv4_w']
for grp in range(4):
    g_w = c4w[grp*24:(grp+1)*24]
    print(f"  conv4 group {grp}: norm={np.linalg.norm(g_w):.3f}, mean_b={W['conv4_b'][grp*24:(grp+1)*24].mean():+.3f}")

# Check fc2_w class similarities & norms
fc2w = W['fc2_w']
breeds = ['Abyssinian','BassetHound','Bombay','Boxer','BritShort','Keeshond','Persian','Pug','StBernard','Samoyed','Siamese','Sphynx']
print("\nfc2_w norms & biases by breed:")
for idx, br in enumerate(breeds):
    print(f"  {idx:2d} {br:12s}: ||w||={np.linalg.norm(fc2w[idx]):.3f}, b={W['fc2_b'][idx]:+.4f}")

# 3. EXACT MEHLER-WIENER AT TRUE mu_p = [0.4827, 0.4447, 0.4006]
print("\n=== 3. EXACT MEHLER-WIENER AT TRUE mu_p ===")
N = 128
y = np.fft.fftfreq(N) * N
x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]

# Use realistic natural image prior: L=14, p_exp=1.0, rho_c=0.92, sigma_p=0.25 (so var(x_p) = 1.0)
L_use = 14.0
rho_c_use = 0.92
sigma_p = 0.25
R_s = np.exp(-dist / L_use)
S_s = np.real(np.fft.fft2(R_s))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))

C_rgb = (4 * sigma_p)**2 * np.array([[1.0, rho_c_use, rho_c_use**1.8],
                                     [rho_c_use, 1.0, rho_c_use],
                                     [rho_c_use**1.8, rho_c_use, 1.0]])
C_uu = A @ C_rgb @ A.T
C_up = A @ C_rgb

# True mean of u at mu_p:
mu_u = 0.5 + A @ (mu_p - 0.5)
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
print(f"mu_u = {np.round(mu_u, 4)}, sigma_u = {np.round(sigma_u, 4)}")

gh_z, gh_w = hermegauss(64)
gh_w = gh_w / np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21)
ne_w = ne_w / np.sqrt(2 * np.pi)

M_herm = 8
def compute_mehler_moments(mu_u_loc, sigma_u_loc):
    a_herm = np.zeros((3, M_herm))
    noise_var_y = np.zeros(3)
    for c in range(3):
        u_half_c = 0.5 * A[c].sum()
        u_nodes = np.clip(mu_u_loc[c] + sigma_u_loc[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
        s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_nodes)
        v_grid = np.clip(u_nodes[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0)
        xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
        g_u = xy_grid @ ne_w
        v_u = ((xy_grid - g_u[:, None])**2) @ ne_w
        noise_var_y[c] = np.sum(gh_w * v_u)
        fact = 1.0
        for m in range(M_herm):
            if m > 0: fact *= m
            coef_m = np.zeros(m + 1); coef_m[m] = 1.0
            He_m = hermeval(gh_z, coef_m) / np.sqrt(fact)
            a_herm[c, m] = np.sum(gh_w * g_u * He_m)
    return a_herm, noise_var_y

a_herm, noise_var_y = compute_mehler_moments(mu_u, sigma_u)
for c in range(3):
    print(f"  Ch {c}: E[x_y]={a_herm[c,0]:+.4f}, a1={a_herm[c,1]:.4f} (eff_dy/du={a_herm[c,1]/(4*sigma_u[c]):.4f}), "
          f"a2={a_herm[c,2]:+.4f}, std_noise_xy={np.sqrt(noise_var_y[c]):.4f}")

R_pp = np.zeros((45, 45))
R_yy = np.zeros((45, 45))
R_yp = np.zeros((45, 45))
mu_y_vec = np.zeros(45)
std_xu = 4.0 * sigma_u
for a, (c1, y1, x1) in enumerate(coords):
    mu_y_vec[a] = a_herm[c1, 0]
    for b, (c2, y2, x2) in enumerate(coords):
        dy = (y1 - y2) % N
        dx = (x1 - x2) % N
        R_pp[a, b] = C_rgb[c1, c2] * R_s[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        cov_g = sum(a_herm[c1, m] * a_herm[c2, m] * (rho_u ** m) for m in range(1, M_herm))
        R_yy[a, b] = cov_g + (noise_var_y[c1] if a == b else 0.0)
        R_yp[a, b] = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]

W_src_mat = c1w.reshape(32, 45).T
W_mehler = np.linalg.solve(R_yy, R_yp @ W_src_mat) # (45, 32)
b_mehler = c1b + (w_dc @ mu_x) - (W_mehler.T @ mu_y_vec)

# Check DC gain preservation of Mehler-Wiener vs naive color-only A_inv * diag(1/eff_slope)!
W_m_dc = W_mehler.reshape(3, 15, 32).sum(axis=1).T # (32, 3)
# Compare on neutral grey p in [0.05, 0.95] (PURE 1D DC formula comparison of the camera map!)
g1 = np.linspace(0.05, 0.95, 19)
greys = np.column_stack([g1, g1, g1])
x_p_g = 4.0 * (greys - 0.5)
u_g = 0.5 + (greys - 0.5) @ A.T
x_y_g = 4.0 * (0.5 * (2 * u_g) ** gamma[None, :] - 0.5)

# Pre-activation DC response of source vs Mehler-Wiener on neutral greys:
z_src_dc = x_p_g @ w_dc.T + c1b[None, :]
z_meh_dc = x_y_g @ W_m_dc.T + b_mehler[None, :]
err_meh_dc = z_meh_dc - z_src_dc
print("\nMehler-Wiener DC pre-activation error on neutral greys [0.05, 0.50, 0.95] for worst channels:")
for i in [1, 31, 23, 8, 5, 9, 24, 21, 14, 15, 30, 0]:
    print(f"  ch {i:2d}: err(0.05)={err_meh_dc[0,i]:+.3f}, err(0.50)={err_meh_dc[9,i]:+.3f}, err(0.95)={err_meh_dc[-1,i]:+.3f} "
          f"| z_src(0.05)={z_src_dc[0,i]:+.2f}, z_src(0.50)={z_src_dc[9,i]:+.2f}, z_src(0.95)={z_src_dc[-1,i]:+.2f}")

# 4. ANALYTICAL CHECK: HOW WELL DO EXISTING 32 CONV1 RELU CHANNELS SPAN He_2(Z_u1)?!
# Pure closed-form analytical covariance of ReLU(b_k + s_k U_k) using exact Gaussian bivariate integral (2D Gauss-Hermite or exact arc-cosine)!
print("\n=== 4. ANALYTICAL SPAN OF QUADRATIC GREEN GAMMA RESIDUAL He_2(Z_u1) BY EXISTING 32 CONV1 CHANNELS ===")
# Using true centered pre-act: Z_k = beta1_bn[k] + s_k * U_k, where U_k ~ N(0,1),
# covariance matrix of U_k is C_U[j, k] = (w_j^T R_pp w_k) / (s_j s_k)
Cov_Z = W_src_mat.T @ R_pp @ W_src_mat # (32, 32)
s_z = np.sqrt(np.diag(Cov_Z))
Corr_Z = Cov_Z / np.outer(s_z, s_z)
# Correlation of each Z_k with center-pixel u_1 (Green):
# center pixel u_1 index in coords: c=1, dy=0, dx=0 -> idx = 1*15 + 7 = 22
# Cov(x_u1, Z_k) = (R_vp @ w_k)[22] -> compute directly:
c1_center = 1 * 15 + 7
cov_u1_Z = np.array([sum(C_up[1, c2] * R_bp[(-y2) % N, (-x2) % N] * c1w[k, c2, y2+1, x2+2]
                         for c2 in range(3) for y2 in [-1,0,1] for x2 in [-2,-1,0,1,2])
                     for k in range(32)])
r_u1 = cov_u1_Z / (std_xu[1] * s_z) # correlation of each conv1 pre-act with u_1!
print("Top |r_u1| channels (Corr(Z_k, u_1)):")
order = np.argsort(np.abs(r_u1))[::-1]
for k in order[:12]:
    print(f"  ch {k:2d}: r_u1={r_u1[k]:+.4f}, r_u1^2={r_u1[k]**2:.4f}, beta1={beta1_bn[k]:+.3f}, s_z={s_z[k]:.3f}")

# Analytical exact covariance of ReLU(beta_j + s_j U_j) and ReLU(beta_k + s_k U_k) via fast 1D-conditioned Gauss-Hermite!
# Wait: for two standard normals U_j, U_k with corr rho:
# U_k = rho * U_j + sqrt(1-rho^2) * V, V indep N(0,1)
# E[ReLU(b_j + s_j U_j) * ReLU(b_k + s_k U_k)] = E_{U_j}[ ReLU(b_j + s_j U_j) * E_V[ReLU(b_k + s_k rho U_j + s_k sqrt(1-rho^2) V)] ]
# That's a 1D exact Gauss-Hermite integral!
mu_a = s_z * norm.pdf(beta1_bn / s_z) + beta1_bn * norm.cdf(beta1_bn / s_z)
Cov_a = np.zeros((32, 32))
for j in range(32):
    uj = gh_z
    aj = np.maximum(0.0, beta1_bn[j] + s_z[j] * uj)
    for k in range(j, 32):
        rho = np.clip(Corr_Z[j, k], -1.0, 1.0)
        rem = np.sqrt(max(0.0, 1.0 - rho**2))
        if rem < 1e-10:
            ak_cond = np.maximum(0.0, beta1_bn[k] + s_z[k] * np.sign(rho) * uj)
        else:
            m_k = beta1_bn[k] + s_z[k] * rho * uj
            sig_k = s_z[k] * rem
            ak_cond = sig_k * norm.pdf(m_k / sig_k) + m_k * norm.cdf(m_k / sig_k)
        cov_jk = np.sum(gh_w * aj * ak_cond) - mu_a[j] * mu_a[k]
        Cov_a[j, k] = Cov_a[k, j] = cov_jk

# Exact analytical covariance of a_k with He_2(Z_u1)/sqrt(2) (which has unit variance!):
# By Stein's lemma: E[ReLU(beta_k + s_k U_k) * He_2(Z_u1)/sqrt(2)] = s_k * r_u1[k]^2 * phi(beta_k / s_k) / sqrt(2)
cov_a_he2 = s_z * (r_u1**2) * norm.pdf(beta1_bn / s_z) / np.sqrt(2.0)
# Solve optimal linear combination alpha = Cov_a^{-1} cov_a_he2!
alpha_he2 = np.linalg.solve(Cov_a + 1e-6 * np.eye(32), cov_a_he2)
r2_he2 = float(cov_a_he2 @ alpha_he2)
print(f"\nANALYTICAL R^2 of reconstructing He_2(Z_u1) from existing 32 conv1 ReLU outputs = {r2_he2:.4f} (corr = {np.sqrt(max(0, r2_he2)):.4f})!")
print(f"||alpha_he2|| = {np.linalg.norm(alpha_he2):.3f}, top 6 weights:")
for k in np.argsort(np.abs(alpha_he2))[::-1][:6]:
    print(f"  ch {k:2d}: alpha={alpha_he2[k]:+.3f} (r_u1={r_u1[k]:+.3f})")
