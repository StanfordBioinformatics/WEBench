# WHY: Compute exact analytical post-ReLU covariances via Gauss-Hermite integration over the camera's nonlinear gamma equation to derive the optimal (C, d) transformation for conv2, compare against diagonal Bayes compensation and half-space Mehler-Wiener, and check downstream conv3_b shift.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
c3w = W['conv3_w']  # (96, 64, 3, 3)
c3b = W['conv3_b']  # (96,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

# Recover dataset mean mu_p purely from conv1_w, conv1_b
w_dc = c1w.sum(axis=(2, 3)) # (32, 3)
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x

# Natural image prior (L=14, rho_c=0.92, sigma_p=0.25)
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

mu_u = 0.5 + A @ (mu_p - 0.5)
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0
std_xu = 4.0 * sigma_u

gh_z, gh_w = hermegauss(64)
gh_w = gh_w / np.sqrt(2 * np.pi)
ne_z, ne_w = hermegauss(21)
ne_w = ne_w / np.sqrt(2 * np.pi)

M_herm = 8
a_herm = np.zeros((3, M_herm))
noise_var_y = np.zeros(3)
g_u_funcs = []  # store conditional mean g_c(u) on gh_z nodes

for c in range(3):
    u_half_c = 0.5 * A[c].sum()
    u_nodes = np.clip(mu_u[c] + sigma_u[c] * gh_z, 0.5 - u_half_c, 0.5 + u_half_c)
    s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_nodes)
    v_grid = np.clip(u_nodes[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0)
    xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5)
    g_u = xy_grid @ ne_w
    v_u = ((xy_grid - g_u[:, None])**2) @ ne_w
    noise_var_y[c] = np.sum(gh_w * v_u)
    g_u_funcs.append(g_u)
    fact = 1.0
    for m in range(M_herm):
        if m > 0: fact *= m
        coef_m = np.zeros(m + 1); coef_m[m] = 1.0
        He_m = hermeval(gh_z, coef_m) / np.sqrt(fact)
        a_herm[c, m] = np.sum(gh_w * g_u * He_m)

# Build exact 45x45 R_pp, R_yy, R_yp
R_pp = np.zeros((45, 45))
R_yy = np.zeros((45, 45))
R_yp = np.zeros((45, 45))
R_yy_lin = np.zeros((45, 45)) # purely m=1 + noise part (linear Gaussian part of X_y!)
mu_y_vec = np.zeros(45)

for a, (c1, y1, x1) in enumerate(coords):
    mu_y_vec[a] = a_herm[c1, 0]
    for b, (c2, y2, x2) in enumerate(coords):
        dy = (y1 - y2) % N
        dx = (x1 - x2) % N
        R_pp[a, b] = C_rgb[c1, c2] * R_s[dy, dx]
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        cov_g = sum(a_herm[c1, m] * a_herm[c2, m] * (rho_u ** m) for m in range(1, M_herm))
        R_yy[a, b] = cov_g + (noise_var_y[c1] if a == b else 0.0)
        R_yy_lin[a, b] = a_herm[c1, 1] * a_herm[c2, 1] * rho_u + (noise_var_y[c1] if a == b else 0.0)
        R_yp[a, b] = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]

W_src = c1w.reshape(32, 45).T # (45, 32)
W_meh = np.linalg.solve(R_yy, R_yp @ W_src) # (45, 32)
b_meh = c1b + (w_dc @ mu_x) - (W_meh.T @ mu_y_vec)

# Now decompose Z_cam = W_meh^T (X_y - mu_y) + beta1_bn into:
#   (1) Linear Gaussian part Z_cam_lin (jointly Gaussian with Z_src and center U_1!)
#   (2) Nonlinear gamma residual delta_cam(U_1), which is dominated by channel 1's nonlinear part g_1(u_1) - (a_{1,0} + a_{1,1} U_1),
#       plus small contributions from ch 0 and ch 2 via their correlation with U_1!
# Wait: for a 3x5 patch, u_c(dy, dx) is strongly correlated with center U_1 (r ~ 0.90-0.98)!
# Compute the EXACT analytical nonlinear residual as a 1D function of center U_1:
#   E[ X_y[a] - (mu_y[a] + a1*rho_{a,u1}*U_1) | U_1 = z ]
#   Wait: by Mehler/conditional expectation of He_m(U_a) given U_1 = z:
#   E[ He_m(U_a) | U_1 = z ] = (rho_{a, u1})^m * He_m(z) !!
# OH!! THAT'S EXACT!! Look at that exact theorem:
#   E[ X_y[a] | U_1 = z ] = a_{c,0} + sum_{m>=1} a_{c,m} * (rho_{a, u1})^m * He_m(z) / sqrt(m!) !!
# And the nonlinear part (m >= 2) conditioned on U_1 = z is EXACTLY:
#   nl_a(z) = sum_{m=2}^{M_herm-1} a_{c,m} * (rho_{a, u1})^m * He_m(z) / sqrt(m!) !
# AND the conditional variance of X_y[a] given U_1 = z is:
#   R_{yy|u1}[a, b] = R_yy[a, b] - sum_{m=1}^{M_herm-1} a_{c1,m} a_{c2,m} (rho_{a,u1} rho_{b,u1})^m !
# Wait: check that! That captures 100% of the exact nonlinear curve of ALL 3 channels (0, 1, 2) conditioned on the dominant luminance/Green variable U_1!

# Compute rho_{a, u1} for all a in 0..44 (center pixel c=1, dy=0, dx=0):
rho_a_u1 = np.zeros(45)
rho_p_u1 = np.zeros(45)
for a, (c1, y1, x1) in enumerate(coords):
    dy = y1 % N
    dx = x1 % N
    rho_a_u1[a] = (C_uu[c1, 1] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[1])
    rho_p_u1[a] = (C_up[1, c1] * R_bp[dy, dx]) / (std_xu[1] * np.sqrt(C_rgb[c1, c1]))

# Use 31-node Gauss-Hermite for outer integral over U_1, and 31-node for inner bivariate normal!
z1, w1 = hermegauss(31)
w1 = w1 / np.sqrt(2 * np.pi)
z2, w2 = hermegauss(31)
w2 = w2 / np.sqrt(2 * np.pi)

# Precompute He_m(z1) / sqrt(m!) for m = 0..M_herm-1
He_z1 = np.zeros((M_herm, len(z1)))
fact = 1.0
for m in range(M_herm):
    if m > 0: fact *= m
    coef_m = np.zeros(m + 1); coef_m[m] = 1.0
    He_z1[m] = hermeval(z1, coef_m) / np.sqrt(fact)

# Conditional mean of Z_src given U_1 = z1:
# Cov(Z_src, U_1) = W_src.T @ cov_xp_u1, where cov_xp_u1[b] = C_up[1, c2] * R_bp[y2, x2] / std_xu[1]
cov_xp_u1 = np.array([C_up[1, c2] * R_bp[y2 % N, x2 % N] / std_xu[1] for (c2, y2, x2) in coords])
cov_zsrc_u1 = W_src.T @ cov_xp_u1 # (32,)
# Exact conditional covariance of Z_src given U_1:
Cov_zsrc = W_src.T @ R_pp @ W_src # (32, 32)
Cov_zsrc_cond = Cov_zsrc - np.outer(cov_zsrc_u1, cov_zsrc_u1) # (32, 32)

# Conditional mean of X_y - mu_y given U_1 = z1 (exact Mehler expansion m = 1..M_herm-1):
# mean_xy_cond[a, t] = sum_{m=1}^{M-1} a_{c,m} * rho_a_u1[a]^m * He_m(z1[t]) / sqrt(m!)
mean_xy_cond = np.zeros((45, len(z1)))
cov_xy_from_u1 = np.zeros((45, 45))
for m in range(1, M_herm):
    v_m = np.array([a_herm[coords[a][0], m] * (rho_a_u1[a] ** m) for a in range(45)])
    mean_xy_cond += np.outer(v_m, He_z1[m])
    cov_xy_from_u1 += np.outer(v_m, v_m)
# Residual covariance of X_y orthogonal to U_1:
R_yy_cond = R_yy - cov_xy_from_u1
# Residual cross-covariance of X_y and X_p orthogonal to U_1 (only m=1 has nonzero cross-cov with U_1!):
v_1 = np.array([a_herm[coords[a][0], 1] * rho_a_u1[a] for a in range(45)])
R_yp_cond = R_yp - np.outer(v_1, cov_xp_u1)

# Check PSD of conditional residual joint covariance for (Z_cam, Z_src) given U_1!
Cov_zcam_cond = W_meh.T @ R_yy_cond @ W_meh
Cov_zcam_zsrc_cond = W_meh.T @ R_yp_cond @ W_src
J_cond = np.block([[Cov_zcam_cond, Cov_zcam_zsrc_cond], [Cov_zcam_zsrc_cond.T, Cov_zsrc_cond]])
eigs_jc = np.linalg.eigvalsh(J_cond)
print(f"Conditional joint (Z_cam, Z_src | U_1) min/max eig: {eigs_jc[0]:.6f} / {eigs_jc[-1]:.4f}")

# Check how much of the nonlinear (m>=2) variance of Z_cam is captured by U_1!
v_nl_tot = np.diag(W_meh.T @ (R_yy - R_yy_lin) @ W_meh)
cov_xy_nl_u1 = cov_xy_from_u1 - np.outer(v_1, v_1)
v_nl_u1 = np.diag(W_meh.T @ cov_xy_nl_u1 @ W_meh)
print(f"Fraction of nonlinear gamma variance in Z_cam captured by U_1: {v_nl_u1.sum()/v_nl_tot.sum():.4f} (worst ch1: {v_nl_u1[1]/v_nl_tot[1]:.4f})")

# Now compute EXACT analytical post-ReLU moments (mu_src, mu_cam, Cov_src, Cov_cam, Cov_src_cam)
# by integrating bivariate-normal ReLU moments over U_1 = z1!
def compute_post_relu_moments(mean_z1_t, mean_z2_t, Cov11, Cov22, Cov12):
    # mean_z1_t: (32, T), mean_z2_t: (32, T)
    # Cov11, Cov22, Cov12: (32, 32)
    T = mean_z1_t.shape[1]
    s1 = np.sqrt(np.maximum(1e-12, np.diag(Cov11))) # (32,)
    s2 = np.sqrt(np.maximum(1e-12, np.diag(Cov22))) # (32,)
    # Means: E[ReLU(m + s Z)]
    # E_t [ s1 * phi(m1/s1) + m1 * Phi(m1/s1) ]
    mu1_t = s1[:, None] * norm.pdf(mean_z1_t / s1[:, None]) + mean_z1_t * norm.cdf(mean_z1_t / s1[:, None])
    mu2_t = s2[:, None] * norm.pdf(mean_z2_t / s2[:, None]) + mean_z2_t * norm.cdf(mean_z2_t / s2[:, None])
    mu1 = mu1_t @ w1
    mu2 = mu2_t @ w1

    # Second moments E[a_i b_j] = sum_t w1[t] * E[ReLU(m1_i(t) + s1_i U) * ReLU(m2_j(t) + s2_j (rho U + sqrt(1-rho^2) V))]
    def sec_moment(mA_t, sA, mB_t, sB, CovAB, sym=False):
        M = np.zeros((32, 32))
        # Vectorize over (t, z2)!
        # For each i, a_i(t, u) = max(0, mA_t[i, t] + sA[i] * z2[u]) -> shape (T, U)
        for i in range(32):
            a_tu = np.maximum(0.0, mA_t[i, :, None] + sA[i] * z2[None, :]) # (T, U)
            a_tu_w = a_tu * (w1[:, None] * w2[None, :]) # (T, U)
            j_start = i if sym else 0
            for j in range(j_start, 32):
                rho = np.clip(CovAB[i, j] / (sA[i] * sB[j]), -1.0, 1.0)
                rem = np.sqrt(max(0.0, 1.0 - rho**2))
                m_cond = mB_t[j, :, None] + sB[j] * rho * z2[None, :] # (T, U)
                if rem < 1e-8:
                    b_cond = np.maximum(0.0, m_cond)
                else:
                    sig_c = sB[j] * rem
                    b_cond = sig_c * norm.pdf(m_cond / sig_c) + m_cond * norm.cdf(m_cond / sig_c)
                val = np.sum(a_tu_w * b_cond)
                M[i, j] = val
                if sym:
                    M[j, i] = val
        return M

    E11 = sec_moment(mean_z1_t, s1, mean_z1_t, s1, Cov11, sym=True)
    E22 = sec_moment(mean_z2_t, s2, mean_z2_t, s2, Cov22, sym=True)
    E12 = sec_moment(mean_z1_t, s1, mean_z2_t, s2, Cov12, sym=False)
    return mu1, mu2, E11 - np.outer(mu1, mu1), E22 - np.outer(mu2, mu2), E12 - np.outer(mu1, mu2)

mean_zsrc_t = beta1_bn[:, None] + np.outer(cov_zsrc_u1, z1) # (32, T)
mean_zcam_t = beta1_bn[:, None] + W_meh.T @ mean_xy_cond    # (32, T)

mu_src, mu_cam, Cov_src, Cov_cam, Cov_src_cam = compute_post_relu_moments(
    mean_zsrc_t, mean_zcam_t, Cov_zsrc_cond, Cov_zcam_cond, Cov_zcam_zsrc_cond.T)

# Compare post-ReLU MSE of:
# (0) Identity C=I, d=0 (raw Mehler-Wiener)
# (1) Mean-only C=I, d = mu_src - mu_cam
# (2) Diagonal C = diag(c_ii), d = mu_src - C mu_cam
# (3) Full 32x32 C = Cov_src_cam @ inv(Cov_cam), d = mu_src - C mu_cam (also with ridge!)
# Also weight by conv2_w channel norms!
w2_norm2 = np.sum(c2w**2, axis=(0, 2, 3)) # (32,)
def eval_Cd(label, C_mat, d_vec):
    # MSE_i = (C Cov_cam C^T - 2 C Cov_cam_src + Cov_src)[i, i] + (C mu_cam + d - mu_src)^2
    Err_cov = C_mat @ Cov_cam @ C_mat.T - C_mat @ Cov_src_cam.T - Cov_src_cam @ C_mat.T + Cov_src
    err_mean = C_mat @ mu_cam + d_vec - mu_src
    mse_ch = np.diag(Err_cov) + err_mean**2
    var_ch = np.diag(Cov_src)
    rel_unw = np.sqrt(mse_ch.sum() / var_ch.sum())
    rel_w2 = np.sqrt(np.sum(w2_norm2 * mse_ch) / np.sum(w2_norm2 * var_ch))
    # Also compute conv2 pre-activation variance preservation & mean error!
    # Wait: conv2 DC bias error is c2_dc @ err_mean
    print(f"{label:32s}: relRMSE={rel_unw:.4f} (w2-wt={rel_w2:.4f}), ch0={np.sqrt(mse_ch[0]/var_ch[0]):.3f}, "
          f"ch1={np.sqrt(mse_ch[1]/var_ch[1]):.3f}, ch23={np.sqrt(mse_ch[23]/var_ch[23]):.3f}, "
          f"ch31={np.sqrt(mse_ch[31]/var_ch[31]):.3f}, ||C-I||_F={np.linalg.norm(C_mat-np.eye(32)):.3f}, ||d||={np.linalg.norm(d_vec):.3f}")
    return Err_cov

eval_Cd("0. Raw Mehler (C=I, d=0)", np.eye(32), np.zeros(32))
eval_Cd("1. Mean-only (C=I, d=d_mu)", np.eye(32), mu_src - mu_cam)
c_diag = np.diag(Cov_src_cam) / np.diag(Cov_cam)
eval_Cd("2. Diagonal Bayes (C=diag)", np.diag(c_diag), mu_src - c_diag * mu_cam)
for lam in [0.0, 0.005, 0.02, 0.05]:
    C_full = np.linalg.solve(Cov_cam + lam * np.eye(32), Cov_src_cam.T).T
    d_full = mu_src - C_full @ mu_cam
    Err_cov = eval_Cd(f"3. Full 32x32 C (lam={lam})", C_full, d_full)

# Inspect what Full C (lam=0.005) does to ch 1, ch 31, ch 23, ch 0!
C_full = np.linalg.solve(Cov_cam + 0.005 * np.eye(32), Cov_src_cam.T).T
print("\nInspecting top off-diagonal entries of C_full (lam=0.005) for ch 1, ch 31, ch 23, ch 0:")
for ch in [1, 31, 23, 0]:
    row = C_full[ch].copy()
    diag_v = row[ch]
    row[ch] = 0.0
    top = np.argsort(np.abs(row))[::-1][:5]
    print(f"  ch {ch:2d} (diag={diag_v:.3f}): " + ", ".join(f"ch{k}:{C_full[ch,k]:+.3f}" for k in top))

# Check conv2 -> conv3 variance shrinkage and implied conv3_b shift!
# Under C_full, the remaining error covariance in conv1 post-ReLU is Err_cov_full.
# Approximate conv2 pre-act variance loss (ignoring spatial cross-corr of conv1 error, conservative lower bound):
Err_cov_full = C_full @ Cov_cam @ C_full.T - C_full @ Cov_src_cam.T - Cov_src_cam @ C_full.T + Cov_src
# For each conv2 channel j, Var_loss_j ~ sum_{y,x} w2[j,:,y,x]^T Err_cov_full w2[j,:,y,x]
# and Var_tot_j ~ sum_{y,x} w2[j,:,y,x]^T Cov_src w2[j,:,y,x] (actually spatial corr increases Var_tot more than Var_loss, so ratio is conservative!)
var_loss_c2 = np.einsum('jiyx,ik,jkyx->j', c2w, Err_cov_full, c2w)
var_tot_c2 = np.einsum('jiyx,ik,jkyx->j', c2w, Cov_src, c2w)
frac_loss_c2 = var_loss_c2 / var_tot_c2
print(f"\nEstimated conv2 pre-act relative MSE (upper bound, indep spatial): mean={np.sqrt(frac_loss_c2).mean():.4f}, median={np.sqrt(np.median(frac_loss_c2)):.4f}, max={np.sqrt(frac_loss_c2.max()):.4f}")
